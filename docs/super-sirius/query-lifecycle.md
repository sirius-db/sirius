# Query lifetime and retirement

The shared lifecycle registry has one control block per query. Its gate decides whether new
work can be published or resources borrowed. Unknown IDs refuse both operations.

## Opening an independently admitted query

An internal synchronous caller can open one query on an initialized runtime.

```cpp
auto permit = duckdb::SiriusContext::AdmittedQuery::acquire(runtime, interrupted);
auto active = std::move(permit).open("fragment");
{
  sirius::sirius_engine engine(active, {operator_options});
  engine.initialize(std::move(plan));
  engine.execute();
}
auto retired = std::move(active).finish();
auto keys_released = retired.lease_release().keys_released;
```

Admission reserves a slot. The move-only permit can be handed to the execution owner or
dropped unused. Even before open, it counts toward the active-query limit, blocks exclusive
maintenance such as `pin_table`, and delays runtime shutdown, which waits for idle without a
timeout. The runtime does not poll cancellation while a permit is parked. Open, transfer, or
release it before waiting for work that needs its capacity. Opening consumes it and registers
one independently admitted query. With a single slot, a downstream fragment
waiting for an upstream fragment can hold the only permit the upstream fragment needs to
start. Use this standalone window for independent executions. An internal host can
[share admission across dependent fragments](streaming-fragments.md#sharing-admission).

The runtime outlives the window and its workers. The caller supplies one interruption predicate.
The admission thread polls it while waiting, and the execution owner and scan-preparation
workers can poll it concurrently. Its captures must stay valid through retirement. The predicate
must be thread-safe, nonblocking and nonthrowing. The scan-preparation publication gate
and explicit coordinator user stop raise `sirius::query_interrupted`. Native `ActiveQuery`
callers retain that type for this migrated path. Other cancellation producers still raise
`duckdb::InterruptException`. DuckDB execution translates the Sirius type to a DuckDB interrupt.

`sirius::exec::cancel_token` (`exec/cancel_token.hpp`) supplies such a predicate: pass
`token.interrupt_predicate()` to `acquire()`, keep a copy of the token, and call `cancel()`
from any thread. Copies share cancellation state, and the predicate retains it through
retirement. `StandaloneQueryScope` also accepts an optional token after its admission-kind
argument; either the token or the connection's interrupt then interrupts the window.

Opening creates the query's completion handler, enqueue gate, repositories and task-creator
entry. A failed open rolls back the registrations for that
ID. Finishing consumes the active query, retires work, removes the completion registration,
and releases the permit. Admission and active ownership can move between synchronized threads.
Workers may read the ID and report failures concurrently while the active owner stays in place.
Join those callers and destroy the native engine before finishing the active window. The retired
value holds the released-key count and an optional failure. A successful query has no failure.
The first terminal result wins, and a later fatal device report still closes runtime admission. A cleanup exception produces no retired value and marks
the runtime unavailable. Dropping an active query runs the mandatory cleanup backstop.
DuckDB's `StandaloneQueryScope` supplies the connection association, options, checkpoint guard
and interruption check to this same lifecycle.

## Ownership and handles

| Object | Responsibility |
|---|---|
| Engine | Builds the physical plan, starts execution and obtains the logical result |
| Lifecycle control | Retains the physical plan independently of engine destruction until retirement |
| `submission_guard` | Counts a publisher through queue insertion or abandonment |
| `work_lease` | Counts asynchronous resource use through queue removal, dispatch, callbacks and destruction |
| Runtime query registries | Own creator state, repositories and scan providers until their users retire |

Handles are movable and non-copyable. Queue removal transfers a handle without dropping its
count. The registry map mutex protects membership; a separate per-query mutex protects the
gate and accounting. Neither mutex is held during work, queue insertion or resource destruction.

`accepts_work()` is an advisory snapshot. It cannot authorize a later queue push. Publishers use
`try_begin_submission()` and retain the guard through insertion. `take_work_lease()` transfers
the guard's work claim into a request or task; the guard then accounts only for publication.
Runtime components require a registry reference at construction, including standalone test
fixtures. The registry must outlive their workers and queues; there is no ungated mode.

`pipeline::begin_submission()` shares admission/unknown-ID diagnostics across creators,
schedulers, executors and spill returns. Its task overload attaches the first work lease while
preserving an existing one. The caller owns rejected tasks and declares its guard before the
owned task so disposal (including callbacks) precedes publication release. Completion-handler
lookup occurs only for an unknown ID, avoiding extra creator-state locking on accepted work.

Creator requests keep their lease through hint traversal and the creation worker. Execution
tasks keep theirs through scheduler routing, executor dispatch, retries and destruction. The
GPU and creator workers transfer their existing lease into an ordered callable owner before
dispatch. That owner releases the lease after the callable and all captures are destroyed, including
when a GPU worker destroys its task before scheduling consumers. Logical completion only signals
the query owner; workers never join creator work or wait for their own query to retire. A rejected handoff leaves the caller's existing claim intact through
disposal. Queue drains detach under their mutex and destroy outside it.

Submission failure must be reported before disposing of a GPU task: its destructor updates pipeline
completion and can otherwise publish success before an outer catch reports the error. Scheduler and
executor handoffs catch exceptions while still owning the task. Bounded-pool dispatch allocates its
queue entry before moving the slot or callable; the leased submission adapter reports failures before
releasing either possible callable owner. Error diagnostics use `log_noexcept()` at the GPU and pool
exception boundaries so logging cannot replace the original failure or terminate a worker.

Tier-1 spilling acquires a borrow for the actual victim query before inspecting its repositories.
Each dispatched candidate receives its own lease. A manager snapshot alone does not pin every
query, and shared ownership of a repository manager alone does not protect repositories being
cleared. Tier-2 extraction carries the task's existing lease through conversion and return.

Scan producers use their scoped dispatcher join: `quiesce(query_id)` stops producers while
retaining providers and buffers for downstream consumers. This is separate from task accounting.

## Retirement

Before submitting GPU work, the engine retains completion startup ownership through query
creation and scan preparation startup. Startup records any exception before releasing that
ownership. Normal GPU EOS and preparation retirement cannot publish success while it is held,
including when a failed cached-worker wrap releases the last external preparation user.

Logical completion may precede the final callback. `SiriusContext::retire_query_work()` is the
shared coordinator used by engine completion/error handling, engine destruction and execution
window cleanup. It keeps ownership intact while settling borrowers. The private
`release_query_state()` phase runs only after successful retirement, during window cleanup.
Retirement must finish before resources are released:

1. Close Q's publication/borrow gate and wait for admitted publishers.
2. Stop Q's scan/prefetch producers, retaining their buffers.
3. On cancellation, drain Q's creator and scheduler queues and queued executor worker-pool work.
   Leave accepted GPU staging tasks for their managers to consume and discard before memory
   preparation: removing them directly would consume readiness without allowing the manager to
   announce it again. On success, validate empty execution queues without dropping execution
   work. Redundant creator hints may be discarded. Leave other queries' workers running.
4. Wait for Q's work leases, including in-hand tasks, completion callbacks and spill victims.
5. Release Q's repositories and scan state, then its retained plan and remaining telemetry.
   Scan state borrows plan operators; its drain runs once while they are alive, and later
   retirement calls preserve that completed barrier without revisiting the operators.
6. Close the registry entry; the surrounding execution scope releases admission.

Only the runtime owner performs the publication and work barriers. Scheduler/executor methods
validate or discard queues; they do not join workers. Creator `reset()` only releases state and
rejects registered queries whose gate is open or whose accounting is still live. Shutdown
`reset_all()` explicitly disposes of leftover creator requests after producers and workers stop.
Successful completion validation runs before the work barrier so queued execution tasks cannot
be silently discarded or cause a wait on work that cannot progress. A validation failure follows
the owner's cancellation path. Repeated retirement calls from the engine/destructor/window
backstops remain safe; they use the same ordering without a separate retired flag.

Scan state remains reachable until preparation drains. The query owner services provider close; external retirement callers request stop and wait without holding the registry or execution mutex. Release scan resources only after that barrier, including on an error path.

Manager shutdown must not race new preparation. Drain query states and return their native-reader leases, join native workers, then stop the metadata pool. Resetting one query leaves shared workers available to other queries.

| Preparation outcome | Cleanup and replay |
|---|---|
| Read or execution failure, cleanup succeeds | Preserve the original error and apply the normal CPU replay policy. |
| Source close fails | Finish retirement, do not retry close, disable CPU replay and mark the runtime unavailable. Preserve any earlier query error, including during stack unwinding. |

An existing lease does not authorize new task publication after closure. Handoffs to the creator,
scheduler and GPU staging queues, including retry and spill return, need a submission guard.
Internal dispatch from a manager into its bounded worker pool transfers an already-held claim;
it may finish after the pool cancellation sweep. The final lease barrier covers that work.
No worker waits for its own lease.

Bounded pool slots count execution capacity only. Query IDs on queued callables identify work
for `discard_queued(query_id)`; they do not count running work. There is no pool `slot.attach()`,
per-query counter, or per-query wait. Idle manager reservations cannot delay query retirement,
and a queue sweep makes no claim that manager-held/running work has finished. Global pool joins
remain necessary for shutdown and operations whose workers borrow local stack state.
Scan dispatcher joins retain their separate producer-cancellation role.

The engine retires asynchronous users before member destruction. The registry retains the plan
as a backstop if cleanup cannot prove quiescence. Such a cleanup failure marks the runtime
unavailable and preserves the registered state for shutdown, rather than freeing borrowed
resources. Ordinary query errors and initialization failures do not by themselves poison the
runtime. Initialization rolls back only the new query's registrations.

`close()` and `release_resources()` reject live accounting. `clear()` is reserved for shutdown
after workers stop and queues drain. Resource destructors run outside registry locks. Query IDs
must not be reused for delayed work.

`retain_resources()` requires registration and a non-null owner, and can keep a physical plan
alive independently of its engine. Queries without resources omit this call. The stored
`shared_ptr<void>` retains ownership only: the registry never casts or dereferences it, and
conversion from `shared_ptr<T>` preserves the original control block and deleter.
`release_resources()` requires a quiescing, idle
query. `close()` refuses live accounting and closes an idle query's gate before
removal. `clear()` closes all gates and checks all entries before removing any;
it is intended for shutdown after producers and workers stop. Repeated cleanup
of unknown IDs is harmless.

If `clear()` finds outstanding submissions or work, it throws without removing any entries or
releasing their resources. Every existing query remains quiescing, so no new work can enter.
Teardown is incomplete: the caller must settle outstanding users before retrying `clear()`;
the failed attempt does not reopen gates or partially retire idle queries.

Resource destructors run outside registry locks and may reenter the registry.
Shared control blocks keep accounting storage alive if handles outlive the
registry; this does not replace the runtime owner's obligation to retire users.
Only explicitly counted users are covered by the work barrier.

## Validation and scope

Registry tests cover publication races, in-hand leases, move accounting, exceptions, duplicate
registration and retained resources. Scheduler tests hold a task after removing it from the
production queue and prove retirement waits for its disposal. Queue tests exercise reentrant
destructors. SQL lifecycle tests cover cleanup and subsequent queries.

Bounded admission, maintenance, settings and memory progress are described in
[Concurrent queries](concurrent-queries.md). The implementation journal records tested scenarios
and the remaining hardware qualification gates. Query diagnostics retain bounded metadata after
retirement without retaining query resources. Fatal shared-device failures close publication
and refuse later registration; ordinary query errors remain query-local.

Report exceptions through `query_lifecycle_registry::report_failure()` before converting them
to DuckDB error results. Classification uses CUDA status codes from Sirius, cuDF and CCCL
exceptions, and Thrust system errors whose category is CUDA.
The installed RMM version lacks a status accessor, so its typed CUDA/allocation exceptions use
the status field emitted by RMM's CUDA-check macros. Arbitrary exception text is never evidence
of device failure, and reporting does not probe or clear the calling thread's CUDA error state.
Fatal-device health remains distinct from the mandatory-cleanup failure latch in `SiriusContext`.

Workers report their query ID before publishing runtime failure, so the query's first error is
recorded before a health poll can report unavailability. The registry also retains the first fatal
CUDA status and message for failures without an owner, such as prefetch. That diagnostic is
published before the failed-health flag and included in runtime-unavailable errors. It survives
query retirement without retaining the original exception or its resources. Later failures do not
replace it or overwrite a query's earlier error. Retired submission/work counts are zero because
they describe outstanding activity, not lifetime totals.

## GPU completion and shutdown

| Condition | Required behavior |
|---|---|
| A task reports `unjoined_gpu_work` | Close GPU admission for every query, and retain the task's buffers and streams while the runtime remains alive. With the default per-thread reservation tracking the task's reservation stays with its GPU worker thread, so it is released no later than when the workers stop, before the shutdown waits. |
| A query's resources are retained | The registry keeps the engine's plan root. A result collector owns the prepared statement whose operator tree it executes, so operator-owned resources (for example hash-join build tables) stay alive with it; a COPY sink is the root of its own tree. The DuckDB collections a plan owns (VALUES rows, collector results) use `THROW_ERROR_AFTER_DATABASE_CLOSES`, so a tree retained past database close no longer returns blocks to the closed buffer manager. |
| Query cleanup follows unconfirmed completion | The query that reported it keeps its registered resources and checkpoint keys and does not replay on the CPU; its error names the stage, CUDA status and any earlier error. Every other in-flight query stops with a runtime-unavailable error, releases its own state and may replay. A failure that cannot be attributed to a registered query (a shutdown wait, the memory prefetcher) retains every query's resources. Drained host-work counts do not establish GPU completion. |
| A task waits to convert a batch in place while a retained input holds its read lock | The wait observes the query's stop, so the task fails and returns its work lease instead of blocking retirement. |
| Runtime shutdown follows unconfirmed completion | Still run every shutdown wait: the earlier failure does not finish work already submitted to other GPUs. Preserve the first recorded failure and complete the existing ordered teardown, including restoring the cuDF pinned resource. |
| A shutdown wait or device switch fails | Record and log the failure with the target device and CUDA status, then continue with the remaining devices and ordered teardown. A failed switch is never credited as a wait on its target. Runtime destruction still releases the backing resources. |

Resource retention across runtime destruction requires separate runtime ownership. The asynchronous frees that output, batch and stream destructors submit afterwards are joined when the memory manager is destroyed: it synchronizes each managed GPU before releasing its pools.
