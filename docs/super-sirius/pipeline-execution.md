# Pipeline Execution

This document explains how Sirius executes queries on the GPU through its pipeline execution framework. It covers physical operators, pipeline construction, task creation, and the GPU executor.

> **Note:** This document evolved from `docs/onboarding-docs/pipeline-execution.md` and expands on the original with full coverage of the pipeline executor, GPU executor, task scheduling, OOM handling, and error recovery.

## Overview

Sirius translates a DuckDB physical plan into a graph of **pipelines**. Each pipeline is an ordered list of operators:

```
operators[0] --> operators[1] --> ... --> operators[N-1]
   (source)                                  (sink)
```

- `source` is an alias for `operators[0]` — the first operator in the list
- `sink` is an alias for the last operator — it also has a `sink()` method called after the execute loop
- `operators` contains **all** operators, including source and sink (unlike DuckDB where source/sink are separate from the operators list)

Each operator's `execute()` entry point is called in sequence by `compute_task()`. After the loop, the sink's `sink()` method is called via `publish_output()` to push results to downstream ports.

Pipelines are connected through **ports** on operators. When a sink pushes output into ports, a **task creator** monitors data availability and creates `gpu_pipeline_task` objects. These tasks are scheduled on the `gpu_pipeline_executor`, which manages GPU memory, CUDA streams, and a thread pool.

```
Pipeline 1                  Pipeline 2        Pipeline 3
[HASH_GROUP_BY]  --repo(FULL)--->  [PARTITION]  --repo(FULL)--->  [MERGE_GROUP_BY]
                   port "default"                 port "default"
                 (data_repository)              (data_repository)
```

For example, in a GROUP BY query after pipeline splitting (see [Physical Plan Generation](physical-plan-generation.md#hash_group_by)):
- Pipeline 1 performs partial aggregation, pushing results into a data repository with `FULL` barrier
- Pipeline 2 partitions the partial aggregates
- Pipeline 3 merges partitioned results into the final output

## Physical Operators

**File:** `src/op/sirius_physical_operator.hpp`, `src/op/sirius_physical_operator.cpp`

See [Operators](operators.md) for the complete operator reference.

### Execution Model

After pipeline finalization, `source` and `sink` are simply aliases for the first and last operator in the `operators` list. During execution:

- `execute(input_data, stream)` — called on **every** operator in the pipeline by `compute_task()`
- `sink(output_data, stream)` — called on the **last** operator by `publish_output()` to push results to downstream ports

See [Operators](operators.md) for the complete operator reference.

### Delivery metadata

Before invoking `execute()`, the GPU task stamps `delivery_metadata` onto the actual
input, after any deferred-column materialization. The metadata contains the original
task ID and retry count; rescheduling retains the original ID, including zero.
The retry count describes the attempt and is not part of the deduplication key.
A replacement payload need not propagate metadata: the executor stamps each operator
invocation and overwrites any metadata inherited from an upstream task.

Parquet COPY requires this metadata and keys its query-local session by original task
ID. Two tasks may consume the same shared physical batch and still count as separate
deliveries. No query ID or separate contextual execution method is needed. Delivery
metadata does not change physical batch identity, scan receipts, or row ordering.

### Ports

Ports pass data **between pipelines**. Each port is an input buffer on an operator:

```cpp
struct port {
    MemoryBarrierType type;              // PIPELINE, PARTIAL, or FULL
    cucascade::shared_data_repository* repo;
    shared_ptr<sirius_pipeline> src_pipeline;
    shared_ptr<sirius_pipeline> dest_pipeline;
};
```

- **`PIPELINE` barrier** (streaming): downstream consumes batches as they arrive
- **`PARTIAL` barrier**: downstream can consume incrementally but respects pipeline boundaries
- **`FULL` barrier**: downstream waits for upstream to complete entirely

When a sink's `sink()` method produces output, it pushes each batch into downstream ports via `next_port_after_sink`.

## Tasks

### Class Hierarchy

```
parallel::itask                          // base: local_state + global_state + execute(stream)
  └── sirius_pipeline_itask              // adds compute_task() / publish_output() split
        └── gpu_pipeline_task            // concrete: executes a pipeline on GPU
```

### `gpu_pipeline_task`

**File:** `src/pipeline/gpu_pipeline_task.hpp`, `src/pipeline/gpu_pipeline_task.cpp`

**State classes:**
- `gpu_pipeline_task_global_state` — holds the `sirius_pipeline` to execute
- `gpu_pipeline_task_local_state` — holds input `data_batch` vector, memory reservation, `_start_operator_index` (for OOM resume), `retry_count`

**`compute_task(stream)`** iterates through **all** operators in the pipeline (source through sink inclusive), calling `execute()` on each with delivery metadata on the input:
```cpp
auto operators = pipeline->get_operators();  // includes source and sink
for (size_t i = start_index; i < operators.size(); i++) {
    operator_input_output_data = run_one_operator(operators[i], input, stream, ...);
}
return operator_input_output_data;
```

On OOM at any operator, throws `oom_reschedule_exception` with the current operator index for later resumption.

**`publish_output(batches, stream)`** then calls the sink's `sink()` method to push results to downstream ports:
```cpp
pipeline->get_sink()->sink(output_data, stream);
```

**`execute(stream)`** handles the full flow:
1. Lock each input batch and convert to GPU if needed (`lock_and_prepare_batch`)
2. Call `compute_task()` (iterates all operators' `execute()`)
3. Call `publish_output()` (calls sink's `sink()` to push to downstream ports)
4. Processing handles released automatically on scope exit

The **destructor** calls `pipeline->mark_task_completed()` to update pipeline completion tracking.
Completing the last task finalizes the pipeline's operators, which can throw. The destructor
cannot propagate that, so it reports the exception to the query's completion handler: the query
fails and the process keeps running.

**`get_output_consumers()`** returns the first operator of each parent pipeline — these downstream operators are scheduled next by the GPU executor.

## Per-task-device contract under SCHED-RR

This section is the authoritative per-task-device contract every operator MUST honor when reading a memory space from one of its input batches under multi-GPU execution.

`SCHED-RR` is retained as the established name of this per-task-device contract. It no longer names the scheduler's matching algorithm; current task dispatch uses the [ready-device matching policy](#ready-device-matching-policy) described below.

### Why this contract exists

**Pre-Phase-14 history.** Before Phase 14 (`feat/sched-rr-distribution`) landed, the task scheduler stored its per-GPU executors in a `std::unordered_map<int, std::unique_ptr<gpu_pipeline_executor>>`. The code path in `task_scheduler::management_eventloop` that picked a default GPU for a preference-less task did so via:

```cpp
int target_device_id = _gpu_executors.begin()->first;
```

That `begin()` is hash-bucket-ordered — but for any single process it returns the *same* GPU on every call. Every preference-less source-pipeline task (metadata scan, parquet scan with no locality hint) piled onto whichever GPU happened to live in the first hash bucket. The implicit-and-undocumented contract was: "default GPU is `_gpu_executors.begin()->first`."

**Phase 14 change (superseded).** Phase 14 briefly replaced the `unordered_map` with a `std::map` and drove preference-less dispatch from an atomic round-robin counter. Both are gone: the scheduler again stores executors in an `unordered_map` and distributes preference-less tasks by pull signal, not by counter. See [Ready-device matching policy](#ready-device-matching-policy) for current behavior. What matters for the contract is unchanged — preference-less source-pipeline tasks can land on more than one GPU within a single query.

**The hazard this exposes.** Several operators read `valid_batches[0]->get_memory_space()` (or an equivalent expression on a single input batch) as the authoritative target memory space, then perform their concat/merge/sort directly on that space. Before multi-GPU distribution, this was *accidentally* safe — every batch in the input vector was already on the implicit "default GPU" because every upstream task was dispatched to that same default. With preference-less tasks claimable by multiple ready GPUs, that accident is gone. If an operator reads `batches[0]->get_memory_space()` without a guarantee that *all* batches in the input vector are colocated on that space, it can silently produce wrong results, mis-allocate, or skip data on the other GPU.

The fix is not to patch every read site to detect cross-GPU input. The fix is the upstream contract below: every operator's input batches are colocated by the task scheduler **before** the operator's `execute()` runs, so reading `batches[0]->get_memory_space()` is a SAFE alias for the task's reservation device.

### The contract

> **Every operator's input batches MUST arrive on the task's reservation device.** Operators MUST NOT use `batches[0]->get_memory_space()` as the authoritative target memory space; that read is acceptable only as an alias for `target_space` *after* `prepare_for_processing` has run upstream. New operators that read `get_memory_space()` from a batch they did not themselves construct MUST add an `INVARIANT` comment naming the upstream enforcement path (see "For new operator authors" below).

This is a four-layer contract: the scheduler picks `target_space`, the task layer enforces it, the per-batch lock protocol implements it, and the operator layer relies on the postcondition. Each layer is shown below with the source line where it lives.

### How the contract is enforced

**Layer 1 — `gpu_pipeline_task::execute` captures `target_space` from the task's reservation.**

`src/pipeline/gpu_pipeline_task.cpp` (`release_reservation()`):

```cpp
auto reservation = local_state.release_reservation();
if (!reservation) { throw std::runtime_error("GPU pipeline task requires a memory reservation"); }
const auto* requested_memory_space =
  reservation != nullptr ? &reservation->get_memory_space() : nullptr;
```

The reservation was attached by the GPU executor's manager loop (see [GPU Pipeline Executor](#gpu-pipeline-executor) above) on the scheduler-selected device. `requested_memory_space` is the authoritative target for every input batch this task will touch.

**Layer 2 — `gpu_pipeline_task::execute` calls `prepare_for_processing` on the operator-data input.**

This is the gate. `compute_task(stream)` — which iterates the pipeline's operators and calls each one's `execute()` — does not run until `prepare_for_processing(requested_memory_space, stream)` has returned. Every batch is available read-only on `requested_memory_space` by the time any operator sees it.

**Layer 3 — `pipelineable_operator_data::prepare_for_processing` walks each batch and locks-or-clones it.**

`src/op/sirius_physical_operator.cpp` — the method returns `void` and stores the resulting accessors in `_read_only_data_batches`.

Every batch is fed through `lock_and_prepare_batch`. There is no early-exit short-circuit — partial colocation is not possible; a batch that cannot be locked throws `sirius::internal_exception`. `_data_batches[i]` is always the batch behind accessor *i*: when a batch is cloned to another GPU, the clone replaces `_data_batches[i]` in place and the original ID is recorded in `_replaced_batch_ids`, so `original_batch_ids()` still identifies the logical input.

**Layer 4 — `lock_and_prepare_batch` does the actual clone/conversion.**

`src/pipeline/batch_lock_utils.hpp`. It returns either a lock on the existing batch (`lock_to_existing_batch`) or a new batch with a lock on it (`lock_to_new_batch`), or `std::nullopt` on failure.

If the batch is already on `target_space`, it is locked in place under a shared (read) lock. If it lives on a *different GPU*, it is **cloned** into the target space under the same shared lock (`read_accessor.clone_to<...>`) — the source batch is never exclusively locked and never mutated, so concurrent readers on its home GPU proceed unhindered (see [Multi-GPU Architecture](multi-gpu-architecture.md)). Host/disk-resident batches are converted via `mut_accessor.convert_to<...>` (an upgrade, not a clone). The cross-GPU route goes through `cucascade::convert_gpu_to_gpu` (peer-DMA on server hardware, automatic host-staging on consumer hardware whose chipset misreports peer-access support). For HOST-targeted conversions the helper first attempts a caller-owned reservation (`make_reservation_or_null`) and passes it to the reservation-taking `convert_to` overload, using the conversion path described in [Memory Management](memory-management.md). Materialized result collection also attempts a HOST reservation, but this baseline falls back to conversion without one if the reservation is unavailable; that conversion may OOM. Mandatory reservation-backed collection is introduced by the later memory-progress PR (#2001).

**Postcondition.** When `prepare_for_processing` returns, every input accessor references data on `requested_memory_space`. Therefore the per-operator expression `batches[0].get_memory_space() == target_space` holds at every audited read site. Operators that walk every batch and adopt the first non-null batch's space (e.g. `sirius_physical_sort_sample.cpp`, `sirius_physical_merge_sort.cpp`, `sirius_physical_table_scan.cpp`) are safe by the same postcondition.

### Ready-device matching policy

The contract above is necessary because a preference-less task may execute on any ready GPU. The scheduler uses pull signals so tasks remain in its downgrade-visible queue until an executor has reserved a worker thread.

**Ready-device tracking.** Each `gpu_pipeline_executor` publishes `device_ready` only after reserving a worker slot. The management thread records those device IDs and removes one after dispatching a task to it.

```cpp
if (evt->kind == task_request_kind::device_ready) {
  _ready_devices.emplace_back(evt->device_id);
}
```

`schedule()` pushes directly into the task queue and also publishes `task_available`. The queue push wakes a matcher waiting for work while a device is already ready; the channel event wakes it when it is waiting for a device signal.

**Per-device match.** The scheduler visits ready GPUs in signal order. It compares the first
pinned task for each GPU with the first unbound task. The lower priority value wins, with ties
going to the pinned task. If an unbound task outranks pinned work on this GPU, the scheduler
sends it to the first remaining ready GPU with no pinned work, if one exists. It then considers
the original GPU again. This lets both tasks run concurrently without delaying higher-priority
unbound work when only one GPU is ready.

Retry backoff sleeps in the worker
before resubmission, rather than attaching a deadline to a queued task. A device preference remains binding;
another GPU cannot claim that task. The creator confines tasks to their query's admitted GPU set.
There is no equal-share or round-robin guarantee.

A ready-device credit is consumed only when the executor accepts dispatch. Refusing a canceled
task leaves that worker capacity available for another query.

`test/cpp/operator/test_task_scheduler_routing.cpp` checks CUDA device IDs and verifies that a
pinned task can run alongside higher-priority unbound work in either ready order.

### Migration note (Phase 14)

> **The pre-Phase-14 "default GPU is `_gpu_executors.begin()->first`" behavior is gone.** Any operator that hardcodes single-GPU assumptions, defaults to GPU 0, or uses `batches[0]->get_memory_space()` without going through the lock protocol upstream is now WRONG under multi-GPU distribution. Phase 15 (cross-GPU operator-colocation audit) verified all 11 known sites; new operators MUST follow the same pattern.

If you are reading older operator code that says "all batches are expected to share the same space in practice" or similar unverified-assumption phrasing, that comment predates the contract and should be replaced with the verified `INVARIANT` comment shown below — the original phrasing is exactly the wording the Phase 15 audit removed from `top_n.cpp` (see [empirical evidence](#empirical-evidence) below).

### Empirical evidence

Two pieces of evidence corroborate that the contract holds for every currently-shipping operator:

- **Phase 14 ship-validation** — `[mgpu]` 12/13 PASS, `[TPC-H][parquet]` 22/22 PASS, `[integration][TPC-H]` 48/48 PASS (71608 assertions). The single `[mgpu]` fail is the Phase-12-territory `physical_order - small sort stays single-GPU` `vector::_M_range_check`, fixed on `fix/order-small-sort-rangecheck` and unrelated to operator colocation.
- **Phase 15 Wave 1 audit** — All 11 operator sites that read `valid_batches[0]->get_memory_space()` (or equivalent) are classified `SAFE` based on upstream-trace through `gpu_pipeline_task::execute -> pipelineable_operator_data::prepare_for_processing -> lock_and_prepare_batch`. The per-site classification table and justification were recorded in the Phase 15 audit log.

### For new operator authors

When you write a new `sirius_physical_operator` subclass that calls `get_memory_space()` on any input batch your operator did not itself construct, add an `INVARIANT` comment immediately above the call naming the upstream enforcement path. The audited form (see `src/op/sirius_physical_top_n.cpp`) is:

```cpp
// INVARIANT: all input batches arrive on target_space via
// gpu_pipeline_task::execute -> pipelineable_operator_data::prepare_for_processing
// -> lock_and_prepare_batch.
// See docs/super-sirius/pipeline-execution.md "Per-task-device contract under SCHED-RR".
cucascade::memory::memory_space* space = input_batches[0].get_memory_space();
```

This makes the upstream-protection assumption explicit and reviewable. The comment is mandatory for any code touching `get_memory_space()` on a batch the operator did not itself construct. If your operator constructs an output batch (e.g. by calling `make_data_batch(table, mem_space, writer_stream)`), reads on *that* output are out of scope — the operator chose its own `mem_space` and is the authority for it.

If you cannot satisfy the contract — for example, your operator legitimately needs to consume input batches from multiple GPUs without going through `pipelineable_operator_data` — then you must explicitly call `lock_and_prepare_batch` per batch yourself, or use `cucascade::convert_gpu_to_gpu` to colocate before reading. Do not assume `batches[0]`'s space is authoritative.

## Pipeline Executor

**File:** `src/pipeline/task_scheduler.hpp`, `src/pipeline/task_scheduler.cpp`

The `task_scheduler` is the top-level GPU-pipeline orchestrator. It owns the shared pipeline-task
queue, one `gpu_pipeline_executor` per active GPU, and the management thread that matches queued
tasks to ready devices. Scan execution is reached through `task_creator`; there is no scan
sub-executor or scan-priority queue owned here.

### Key Methods

| Method | Purpose |
|--------|---------|
| `start()` | Starts every GPU executor, then launches the management thread |
| `stop()` | Interrupts/closes scheduler channels, joins the management thread, then stops GPU executors |
| `start_query(query)` | Schedules `query.get_scan_operators().front()` through `task_creator` |
| `terminate_query(handler, exception)` | Reports an error to that query's completion handler |
| `validate_query_complete(query_id)` | Checks execution queues after the owner settles publication; does not wait |
| `discard_query_tasks(query_id)` | Disposes of queued scheduler/pool work; the owner waits for work leases |

### Management Event Loop

`management_eventloop()` is a pull-signal matcher on a dedicated thread. GPU executors publish
`device_ready` when a worker is available; `schedule()` publishes `task_available` after adding a
task. Ready devices remain recorded until a compatible task arrives:

```
while running:
    1. Collect device_ready events; block on the request channel only when no device is ready
    2. If the task queue is empty, ask the task creator to look ahead, then wait for a queue push
       (schedule_lookahead(first ready device) — speculatively warms up a
       not-yet-activated scan; no-op unless strategy is `lookahead`)
    3. For each ready device, select a compatible queued task:
       pop the lower-valued head of the exact-preference and unbound buckets
       (exact preference on a tie)
       if unbound work wins over pinned work, use a ready GPU with no pinned work if available
    4. Dispatch and consume only the accepting executor's readiness
```

Tasks stay in the top-level queue until a ready device can accept them, preserving visibility to
the downgrade machinery. A live preferred device is binding because the task may reference
device-local data.

### Initial Scan Scheduling

`start_query()` schedules exactly the first operator in `query.get_scan_operators()`. Subsequent
work is exposed by task hints and completion-driven downstream scheduling — plus, under the
`lookahead` task-creator strategy, the
[empty-queue look-ahead](optimizations.md#task-creator-look-ahead-pr-1174).
There is no `schedule_next_scan_tasks()` or `_priority_scans` walk.

An `EXCHANGE_SOURCE` without a child is a startup candidate: all batches and the end of
stream may have arrived before the query starts. A paired exchange instead starts from
the local producer below its `EXCHANGE_SINK`.

### Dynamic-filter independence

The scheduler is filter-agnostic: it does not inspect hash joins or reorder queued work to advance
dynamic-filter publication. Immediate probes remain strictly ordered by synchronous build-CONCAT
publication in the join pipeline. An accumulated multi-partition filter is published inside the
elected build PARTITION task, before its deposit. Work requiring that deposit or build completion
observes the publication outcome; already-runnable CONCAT/probe work may see an earlier snapshot.
A scan reached transitively through an intervening join has no
such edge and samples whatever complete filters are visible at its reader and post-decode
checkpoints.

Issue [#1124](https://github.com/sirius-db/sirius/issues/1124) measured the former build-subtree
preference. It provided no coverage benefit while costing wall time and run-to-run variance, so it
was removed. See
[Transitive scan targets and publication timing](dynamic-filters.md#transitive-scan-targets-and-publication-timing)
for the consumer semantics.

## GPU Pipeline Executor

**File:** `src/pipeline/gpu_pipeline_executor.hpp`, `src/pipeline/gpu_pipeline_executor.cpp`

One `gpu_pipeline_executor` exists per GPU device. It manages a thread pool for executing GPU pipeline tasks.

### Executor Class Hierarchy

`gpu_pipeline_executor` inherits from `itask_executor`, which provides shared infrastructure: thread pool, task queue, `_running` flag, and `start/stop/schedule/drain_and_wait` lifecycle methods. Subclasses implement `manager_loop()` (required) and optional hooks `get_per_thread_init`, `on_start`, `on_stop`.

Concurrency is managed via `exec::bounded_thread_pool`, which uses a two-phase `reserve() -> pool.dispatch(slot, fn)` model with RAII slot release.

The task creator, GPU pipeline executors and downgrade executors each use their own pool.
Each pool dequeues work in FIFO order. When a task arrives, the pool wakes the worker that
most recently went idle, if one is available. This lets a chain of short tasks reuse the
same worker. The worker checks the shared queue again when it wakes because another worker
may have taken the task or cancellation may have removed it.

### Components

| Component | Type | Purpose |
|-----------|------|---------|
| `_thread_pool` | `exec::bounded_thread_pool` | Worker threads (default: 4), each pinned to GPU device, with slot-based concurrency control |
| `_task_queue` | `interruptible_mpmc<itask>` | Thread-safe queue for incoming tasks |
| `_manager_thread` | `std::thread` | Runs `manager_loop()` |
| `_stream_pool` | `exclusive_stream_pool` | Pool of CUDA streams, one per worker |
| `_memory_space` | `memory_space*` | GPU memory for making reservations |
| `_task_request_publisher` | `publisher<task_request>` | Channel to signal pipeline executor |
| `_task_creator` | `task_creator*` | For scheduling downstream consumer tasks |
| `_completion_handler` | `completion_handler*` | For signaling query completion (the epilogue's copy; query-terminal pipelines hold one too) |

### Manager Loop

```
while running:
    1. thread_pool.reserve()              -- block until a worker slot is available (RAII)
    2. task_request_publisher.send()      -- tell pipeline executor we can accept work
    3. task_queue.pop()                   -- block until a task is available
    4. clamp request to get_max_memory()  -- bound the history-based estimate by the space limit
    5. memory_space.make_reservation()    -- reserve GPU memory for the task
    6. task.set_reservation(reservation)  -- attach reservation to task
    7. stream_pool.acquire_stream()       -- get a CUDA stream
    8. thread_pool.dispatch(slot, lambda): -- dispatch to worker (slot released on completion)
         a. task.execute(stream)
         b. On OOM: retry (see below)
         c. On success: check query completion
         d. Schedule downstream consumers via task_creator
         e. Or: completion_handler.mark_completed()
```

The reservation request size comes from the task's memory-history estimate (`peak_memory_estimate + bytes_to_materialize_input`). Before reserving, the manager loop clamps this request to the memory space's reservation limit (`memory_space::get_max_memory()`). The estimate can extrapolate far past GPU capacity — a small input that once drove a near-capacity peak yields a large `peak/estimated` ratio. An unclamped over-limit request would receive only a partial reservation from `make_reservation()`, while the predicate-based downgrade that follows requires reserving the **full** requested size, which the space can never grant — livelocking the task through the OOM-reschedule loop until the retry cap trips. Clamping to `get_max_memory()` loses no reservable memory (`make_reservation()` already caps there) and keeps both the reservation and the downgrade target achievable; per-batch overflow during execution is still handled by the OOM-reschedule + tiering path.

### Downstream Scheduling

After a task completes:

1. Check whether `pipeline->is_query_terminal()` and the pipeline is finished. Terminal sinks
   are `RESULT_COLLECTOR`, `STREAMING_SINK`, `ARROW_RESULT_COLLECTOR`, `COPY_TO_FILE`, and a
   plan-root `EXCHANGE_SINK`. A sink under an `EXCHANGE_SOURCE` must still notify its consumer.
2. If complete: `completion_handler->mark_completed()`
3. Otherwise, retrieve `output_consumers` — first operators of parent pipelines — and call `task_creator->schedule(consumer)` for each

The completion check happens **before** scheduling downstream tasks to prevent scheduling tasks that reference already-destroyed operators.

This epilogue is the usual signaller, but not the only one — see the completion contract below.

### Completion Contract

`sirius_pipeline::update_pipeline_status()` owns the transition to `pipeline_finished`. A
query-terminal pipeline signals completion there because task-creator, streaming-source, and
parent-cascade paths can finish a pipeline without returning through the GPU epilogue.

`sirius_engine::execute()` creates the handler and future, then passes the handler through
`SiriusContext::create_query()` to `task_creator::prepare_for_query()`. Terminal pipelines hold it
as a `std::weak_ptr`, preventing retired pipelines from retaining a handler.
The pipeline obtains a strong reference under `_status_mutex` and calls `mark_completed()` only
after releasing the lock and finishing all pipeline access.

`pipeline_finished` is set only after the operators are finalized, so the lock-free
`is_pipeline_finished()` never reports a pipeline whose finalize is still running or has failed.
If `finalize_operator()` throws, the pipeline records the failure under `_status_mutex` and
rethrows to its caller, which reports the error. The pipeline then stays unfinished: it is not
finalized again, it never signals completion, and no downstream pipeline can treat its input as
complete and finish the query in its place.

A plan-root `EXCHANGE_SINK` has no paired source to report a failed stream. If `close()` throws, the sink attempts to abort the exchange and close the remaining targets, then rethrows the first close error to fail the sender's execution. Successful completion ends only that execution; it does not mean remote transfers have drained or the query attempt has ended.

An exhausted LIMIT is the one case where a terminal pipeline finishes without waiting for its
upstream pipelines, so success can be signalled while an upstream finalize is still running. The
handler accepts only the first signal and drops the later error. The pipeline keeps the
exception (`finalize_error()`), and `sirius_engine::execute()` calls
`rethrow_finalize_failure()` on the query's pipelines after `retire_query_work()` has waited for
all work, so the query fails instead of returning its result.

A query that has already failed drops a later finalize error the same way, and the handler's
error callback, which marks the runtime unavailable after a fatal device error, never sees it.
So when a failed or cancelled query retires its work, `sirius_engine::quiesce_plan_users()`
passes every recorded finalize failure to `query_lifecycle_registry::report_failure()` through
`report_finalize_failures()`.

The GPU epilogue also keeps its completion signal. Duplicate signals are safe because
`completion_handler` accepts only the first one. After the future resolves,
`SiriusContext::retire_query_work(query_id, completed)` closes publication, joins scan producers,
validates execution queues, discards redundant creator hints, and waits for work leases before
operators can be destroyed.

### Task Request Flow

GPU executors communicate with the pipeline executor via `exec::channel<task_request>`:

```
gpu_executor → task_request_publisher.send() → task_scheduler.management_eventloop()
             ← task_queue.push()              ← task_creator.schedule()
```

## Completion Handler

**File:** `src/pipeline/completion_handler.hpp`

Thread-safe signaling for query completion using promise/future:

| Method | Behavior |
|--------|----------|
| `mark_completed()` | Atomically sets promise value (first caller wins via CAS) |
| `report_error(exception)` | Atomically sets exception on promise (first caller wins) |
| `get_awaitable()` | Returns the future for blocking |
| `is_completed()` / `has_error()` | Atomic status checks |

All methods are idempotent: the GPU epilogue and terminal pipeline may signal the same completion,
and only the first call takes effect.

## Reschedule Handling (OOM and CUDA launch failures)

**File:** `src/pipeline/oom_reschedule_exception.hpp`

Retryable execution failures are modeled as a small exception hierarchy: `task_reschedule_exception` is the base, with two subclasses —

- `oom_reschedule_exception` — a GPU operator ran out of memory. Carries `intermediate_data` (partial results computed so far) and `_resume_operator_index` (which operator to resume from). A GPU OOM during preparation or the operator loop raises the retry reservation floor to at least twice the current reservation. A GPU OOM while restoring deferred columns at the sink leaves the floor unchanged. Both paths record the failure unless the input opts out of memory history. A CUDA call of the compression codec or of an expression JIT sink that reports the device out of memory throws `rmm::out_of_memory` as well (`simpatico::throw_if_cuda_error`, `simpatico::throw_if_cu_error`), so the task handles it as a GPU OOM. When a cross-GPU copy runs out of the pinned HOST memory it stages through (`memory::host_staging_out_of_memory`, from `memory::enqueue_device_copy`) while the task prepares its input, runs an operator or restores deferred columns, the task throws its subclass `host_staging_reschedule_exception`. It is rescheduled the same way, but the floor and the history are left unchanged, because a larger GPU reservation would not help.
- `cuda_launch_reschedule_exception` — a transient CUDA kernel-launch failure. `gpu_pipeline_task` translates retryable `thrust::system_error` codes (`cudaErrorLaunchOutOfResources` / `cudaErrorInvalidValue`, seen from concurrent PDL launches in `cudf::hash_partition`) into this exception rather than failing the query.

The GPU executor catches the **base** `task_reschedule_exception` and:

1. Checks if the completion handler already has an error (skip if so)
2. Increments `retry_count`; past the retry cap it reports the error and the query fails
3. Releases the read-only locks on the intermediate data, so it can be downgraded while queued
4. Creates a new rescheduled task via `create_rescheduled_task()`, inheriting the retry reservation floor and device pin
5. Sleeps a fixed backoff
6. Resubmits the new task through `task_creator::reschedule()`, so it acquires a fresh reservation

The cap and backoff live in `gpu_pipeline_executor::process_task`.

After step 3, on a GPU OOM only, the executor calls `operator_data::shrink_for_retry()` on the input. An input that makes its next attempt smaller is retried with the reservation floor it had before that OOM. A `host_staging_reschedule_exception` does not ask the input. See [Shrink Before Retry](memory-management.md#shrink-before-retry).

## Error Handling and Draining

**File:** `src/sirius_context.cpp` — `retire_query_work(query_id, mode)`

The runtime owner closes the query's publication gate, waits for admitted publishers, and joins
its scan producers. It then discards that query's creator/scheduler queues and queued pool work.
GPU staging tasks stay with their managers so accepted handoffs return readiness normally.
The owner waits for the query's work leases before releasing its resources. Other queries keep
running; per-query retirement does not stop shared pools or managers.

Successful completion validates execution queues before the work barrier rather than silently
dropping unfinished execution tasks. See [Query lifetime and retirement](query-lifecycle.md).

## Key Files

| File | Purpose |
|------|---------|
| `src/pipeline/task_scheduler.hpp` | Top-level executor |
| `src/pipeline/task_scheduler.cpp` | Event loop, query lifecycle |
| `src/pipeline/gpu_pipeline_executor.hpp` | Per-GPU executor |
| `src/pipeline/gpu_pipeline_executor.cpp` | Manager loop, OOM handling |
| `src/pipeline/gpu_pipeline_task.hpp` | GPU task class |
| `src/pipeline/gpu_pipeline_task.cpp` | Task execution |
| `src/pipeline/completion_handler.hpp` | Promise/future completion |
| `src/pipeline/oom_reschedule_exception.hpp` | OOM retry mechanism |
| `src/pipeline/sirius_pipeline.hpp` | Pipeline structure |
| `src/pipeline/sirius_pipeline_itask.hpp` | Task interface |
| `src/pipeline/task_request.hpp` | Executor↔pipeline request |
| `src/exec/bounded_thread_pool.hpp` | Slot-based thread pool with RAII concurrency control |
| `src/parallel/task_executor.hpp` | `itask_executor` base class for all executors |
