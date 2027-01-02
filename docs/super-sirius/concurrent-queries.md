# Concurrent SQL queries

## Configuration and scope

Use separate DuckDB connections sharing one DatabaseInstance. Configure the admission limit at
startup, then run normal SQL:

```yaml
sirius:
  max_concurrent_queries: 4
  executor:
    scan_manager:
      memory_prefetcher:
        enable: true
```

The default is **1**. A permit covers query initialization, execution and resource retirement.
Additional queries wait in a cancellable FIFO queue. A materialized result owns its returned
buffers and does not keep the permit after execution finishes.

This is a per-runtime limit, not a process-wide limit shared between independent
DatabaseInstances.

Keep the default per-thread reservation tracking mode. The runtime rejects
`per_stream_reservation: true` when the limit exceeds one or a host requests shared admission,
even for a single slot. Conversions may change streams, and a per-stream tracker reset cannot safely race allocation
on another user's stream.

Each [FFI fragment](streaming-fragments.md#embedder-api-siriusfficontext-plus-fragment)
has its own connection. Independent builds serialize with each other and direct Substrait
transactions. Independent executions hold one permit each through retirement. A host using
[shared admission through the FFI](streaming-fragments.md#shared-admission-through-the-ffi)
prepares on private connections and explicitly activates each execution against the same
logical slot. Nested execution windows fail explicitly.
Independent DatabaseInstances sharing the process GPU allocator also require a separate ownership
contract. Multiple connections to one DatabaseInstance use the shared runtime described here.

## Sharing one admission across local fragments

A C++ or Rust host can explicitly reserve one slot per query attempt on one runtime.
The first request follows the same FIFO rules as an ordinary query. Only a handle issued by
its live owner can authorize more planning or execution on that slot. The runtime rejects
duplicate queued or active keys. Reusing a key after release cannot revive an old handle.

Each execution has its own window ID, lifecycle, repositories and retirement. The counters
`active_queries`, `queued_queries` and `completed_queries` measure logical admissions. A planning
guard also counts toward `planners`. Use the lifecycle registry to count open execution windows.
The owner keeps its slot between arrivals, including gaps with no open window.

Pending maintenance blocks new owners. An admitted attempt may continue planning and executing
while maintenance waits, just as an existing writer can continue. Maintenance can only enter
after all owners have sealed and the last planning guard or execution window has retired.
A handle by itself holds no resources that block maintenance. A guarded writer cannot use
a shared handle to enter a window.

The host chooses the members, the amount of work, the deadline and when to cancel peers.
It can supply a stop token and a steady-clock deadline on the first admission request.
A host learning an earlier deadline later may supply a runtime-local
`make_shared_deadline(end)` bound on that same request and call `tighten(earlier)`.
The effective deadline is the minimum of both limits. It applies in the FIFO, at window
publication and on running-window interrupt checks. Tightening wakes the FIFO without
requeueing. An expired idle admission is reclaimed on observation. The host decides
which arrivals may change this bound. Omitting both limits leaves the attempt untimed.

Withdrawal records a stop even if the FIFO thread is asleep. A later withdrawal cannot
replace a deadline that has already expired. Continuation and publication both recheck the
member's own cancellation as well as the attempt. A member withdrawn before the
attempt expires keeps its cancellation reason even if the owner has already retired.
Stopping one member leaves live siblings eligible.
The runtime tracks active attempts and the number of outstanding guards and windows. It does not keep a fragment
roster, choose a timeout or decide which failure should stop the other fragments.
A logical slot does not bound the number of windows, GPU bytes or retained results. Existing
worker limits, memory reservations and spill still apply. This contract does not guarantee
progress under memory pressure or across runtimes. See the [fragment host example](streaming-fragments.md#sharing-admission).

## Admission, planning and maintenance

For eligible work, the engine compares admission order, execution rank, window ID and local
pipeline rank in that order, with smaller values first. An ordinary query uses its own FIFO
ticket for both admission order and window ID. A shared attempt keeps its original admission
ticket across gaps between windows. Each child inherits that order and receives a distinct
window ID. Execution rank is zero for all windows. Within one logical query, windows therefore
retain FIFO order and each window retains its local pipeline ordering.

If A is admitted before B and windows open in the order A1, B, A2, a ready GPU picks A2
ahead of B when both have eligible tasks. The scheduler does not wait for A2 to arrive or
preempt work already dispatched to B. Cancellation, events, repository ownership and
retirement still use the individual window ID. A new attempt gets a fresh admission ticket
even if its host reuses the same key.

Repository spill visits windows in reverse scheduling order. In the example above it tries
B, then A2, then A1. If B is closing or has too little eligible data, the sweep continues
into A's windows. Within one admission, equal execution ranks preserve the previous
newest-window-first sweep. [Local repository order](memory-management.md#candidate-selection-strategy)
still applies separately within each window.

For each ready GPU, the scheduler compares pinned and unbound tasks by priority.
A pinned task wins a tie.
When an unbound task wins over pinned work, the [matcher](pipeline-execution.md#ready-device-matching-policy)
can route it to another ready GPU with no pinned work so both queries make progress.
Running kernels are not preempted. Blocking GPU reservation and synchronous downgrade
waits retain reserved worker capacity in this baseline. The later memory-progress PR (#2001)
introduces worker release during reservation retries. Equal GPU shares are not promised.
IDs fail explicitly at the 31-bit scheduling limit rather than wrapping.

The shared scan metadata/coalescing pool uses the same window order among queued tasks
eligible for a worker's domain. Within each window, the dispatcher preserves FIFO order
within each pending work class (metadata or coalescing) and alternates classes when both
have work. Workers return to the shared queue after each task. Running tasks finish without
preemption. A window can wait while higher-priority windows keep supplying eligible work.
Admission permits concurrent execution without guaranteeing equal shares of metadata workers
or bounded metadata startup latency.

Planning takes shared access and stable configuration/pin snapshots. Pin/unpin, cache reset and
resource-changing index operations take exclusive maintenance access. ANN operations remain
conservative maintenance users. Pending maintenance blocks new queries and independent planning.
An admitted attempt can continue with its shared handle until the host seals it. Existing
queries retire before maintenance begins. Update-producing statements retain a writer
permit from pin validation through statement completion, preventing pin changes during the update.
Maintenance waits for those writers in the same cancellable admission queue. An existing writer's
GPU execution or planning can pass pending maintenance and unrelated queries blocked behind it,
so the writer can finish; GPU execution still obeys the configured concurrency limit. New writers
wait behind maintenance. Requesting maintenance from inside a guarded writer statement is rejected
because it would wait for its own writer permit. Maintenance never waits while retaining an
execution permit that it needs to drain. Internal pin queries reuse the outer maintenance ownership.

Operator/expression/compression SET values are connection-local overrides of YAML defaults.
Execution snapshots operator options once before final physical planning. RESET restores the
registered default. GLOBAL writes to query settings are rejected. Hardware decompression is
startup-only; shared logging updates serialize separately.

## Lifetime, errors and memory progress

See [Query lifetime and retirement](query-lifecycle.md) for the publication/lease protocol.
A submission guard covers permission through queue insertion. A work lease follows queued,
in-hand and running work through callbacks and CUDA completion. Spill workers borrow the actual
victim query; cancellation does not clear another query's repositories or downgrade requests.

Ordinary operator errors, cancellation, initialization failures and exhausted recoverable OOM
retries retire only the affected query. Queued requests poll interruption every 20 ms. Executing
queries poll completion/interruption/health every 25 ms. Already-submitted kernels must finish
before their buffers can be released; cancellation does not preempt them.

GPU reservations retain the existing blocking wait and synchronous downgrade path at this
point in the stack. Memory pressure can delay dispatch and query retirement; prompt cancellation
or a timeout while blocked on a reservation is not guaranteed. Operator OOM/batch-contention
retries remain separately bounded. HOST result collection retains its existing unreserved
fallback when a reservation is unavailable.

The final memory-progress PR (#2001) adds nonblocking GPU reservation retries, a configurable
retry budget and reservation-backed HOST result collection. Compare the benchmark-runner PR
(#2015) with that final PR to measure these changes, using an external process timeout for the
baseline and recording failures/timeouts as well as throughput.

Illegal device access, device assertion, launch failure/timeout, uncorrectable ECC and destroyed
CUDA contexts latch shared GPU-runtime unavailability. Existing owners stop/retire and later GPU
admission is refused. CPU execution can continue where normal fallback rules permit. A failed
mandatory cleanup likewise latches unavailability and retains possibly borrowed resources.
Clearing a sticky CUDA error does not restore health; restart is required. Physical device-fault
recovery is not established by ordinary error-injection tests.

## Pins, cache and prefetch

Pin publication installs a complete generation: data, placement, compression description, MVCC
facts, uniqueness proofs and late-materialization handle. Re-pin builds privately; failure leaves
the previous entry usable. Readers hold entry snapshots and query-local visibility masks. SQL pin
replacement and cache reset remain exclusive maintenance operations.

Metadata production and asynchronous Parquet/Iceberg coalescing share the metadata worker pool. Coordination and preparation retirement depend on the attempt's sources and [preparation configuration](configuration.md#siriusexecutorscan_managerpreparation):

| Attempt | Coordination | Preparation retirement |
|---|---|---|
| Synchronous-only metadata sources | Query owner; no additional coordinator thread. | The owner drains preparation. |
| Asynchronous Parquet/Iceberg, provider or native-reader sources, `coordinator_workers > 0` (default `1`) | Workers shared by the scan manager, started lazily. | Wait for the registration's final step and any in-flight stop notification to return. |
| Asynchronous Parquet/Iceberg, provider or native-reader sources, `coordinator_workers: 0` | One dedicated coordinator thread per attempt. | Join that attempt's coordinator thread. |

The default of one coordinator worker limits thread overhead and matches the default admission limit of one concurrent query. It is a starting configuration, not a measured throughput optimum; more workers can be configured, and dedicated mode remains available for comparison.

The additional preparation-thread budget per scan manager accounts for lazy startup:

| Mode | Additional threads |
|---|---|
| Shared coordinator pool | `W_started + N_started` |
| Dedicated coordinators | `R + N_started` |

`W_started` is zero before the coordinator pool starts, then `coordinator_workers` (default 1). `N_started` is zero before the first native reservation starts its pool, then `native_reader_workers` (default 2). Both pools retain their workers until manager shutdown. `R` counts attempts with asynchronous coalescing or reader sources whose dedicated coordinator threads have started but not exited. Only synchronous-only metadata attempts add no coordinator threads. There are no separate timer or retirement threads; query-owner, metadata and I/O threads are outside this additional budget. `max_native_readers` limits reader slots, not threads.

Preparation retirement completes before the query slot is released. Shared coordinator workers are joined when the scan manager stops. The query owner remains available for statement-bound provider work through drain; native readers use a separate shared executor. Asynchronous coalescing occupies metadata workers and shares admission with metadata reads; blocked reads can delay coalescing. Provider calls run in their declared reader domain. See the [thread budgets and scheduling limits](configuration.md#metadata-worker-numa-placement-and-asynchronous-parquet-preparation).

I/O readahead shares runtime backend budgets across queries. Demand reads borrow immediately and block further speculation until their debt is repaid. Canceling one subscriber releases its interest without invalidating another subscriber's bytes. Cache pressure permits a bounded eviction attempt before abandoning speculative work.

GPU memory prefetch selects from the query's admitted GPU set, checks each device's headroom and
uses real reservations. Runtime-owned exclusive stream leases cover prefetch, pin materialization
and dynamic-filter publication/replication. Idle prefetch workers hold no stream. Batch locks and
conversion fences publish residency before task creation uses it for device affinity.

Queries may share GPUs and span their configured GPU prefix. Dedicated/disjoint device allocation,
equal-share scheduling and multi-GPU late materialization are separate optimizations. Actual
multi-GPU concurrency, peer-copy fallback and spill qualification must run on a multi-GPU host.
The implementation journal records which hardware and tests were available for this branch.

## Diagnostics

C++ runtime diagnostics are available without enabling telemetry:

- `SiriusContext::admission_counts()` reports queued/admitted queries, planning, writers and maintenance
  occupancy, completion count and the most recent queue/admission/completion timestamps.
- `get_query_lifecycle_registry().diagnostics()` returns live query IDs with submission/work and
  memory-wait counts, admission/retirement/first-memory-wait timestamps and first-error text. It
  also retains the last 128 retired records, with completion timestamps and no resource owners.
- `completed_count()` is the cumulative retired-owner count, independent of bounded history.
- Window logs include instance, connection, window and query identity. Batch telemetry retires
  placements and port mappings by query ID; `records_for_query()` exposes their current counts.

Timestamps use `steady_clock` for interval measurement. These are diagnostic snapshots, not
permission to publish work or release resources.
