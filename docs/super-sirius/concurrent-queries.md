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

Keep the default per-thread reservation tracking mode. `per_stream_reservation: true` is rejected
when the limit exceeds one: conversions may change streams, and the underlying per-stream tracker
reset cannot safely race allocation on another user's stream.

FFI fragments follow this contract. Each `sirius::ffi::Fragment` has its own connection, so the
fragments of one Context are built and run at the same time, up to the admission limit (see
[Concurrent fragments](streaming-fragments.md#concurrent-fragments)). Building a fragment takes
shared planning access and does not retain a query admission permit. Running one holds a permit
through execution and retirement, also while it waits for the senders of an exchange input, and
nested execution windows on one connection fail explicitly. The fragments of one
[query group](streaming-fragments.md#query-groups) share one permit instead, which the group
holds from its first member's admission until it ends.
Independent DatabaseInstances sharing the process GPU allocator require a separate ownership
contract. Multiple connections to one DatabaseInstance use the shared runtime described here.

## Admission, planning and maintenance

Queries receive scheduling IDs from their arrival tickets. Within each device-preference bucket,
tasks favor older queries. A ready GPU takes an exact-device task before considering unbound
tasks. Running kernels are not preempted. Blocking GPU reservation and synchronous downgrade
waits retain reserved worker capacity in this baseline. The later memory-progress PR (#2001)
introduces worker release during reservation retries. Equal GPU shares are not promised.
IDs fail explicitly at the 31-bit scheduling limit rather than wrapping.

The shared scan metadata/coalescing pool uses strict query-age priority among queued tasks
eligible for a worker's domain: older queries' tasks run before newer queries' tasks. Within
each query, the dispatcher preserves FIFO order within each pending work class (metadata or
coalescing) and alternates classes when both have work. Overall enqueue order across classes
is not preserved. Workers return to the shared queue after each task; running tasks are not
preempted. Consequently, a newly admitted query's
metadata work can wait while older queries continue supplying work to that pool. Admission permits
concurrent execution but does not guarantee an equal share of metadata workers or bounded metadata
startup latency for each query.

Planning takes shared access and stable configuration/pin snapshots. Pin/unpin, cache reset and
resource-changing index operations take exclusive maintenance access. ANN operations remain
conservative maintenance users. Once maintenance is waiting, new query/planning admissions stop;
existing queries retire before maintenance begins. Update-producing statements retain a writer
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
