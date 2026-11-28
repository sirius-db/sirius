# Memory Management

This document covers the memory tier hierarchy, reservation system, downgrade executor, and pinned host memory management.

## Memory Tier Hierarchy

Super Sirius uses cuCascade for tiered memory management across three tiers:

```
┌──────────────────────────┐
│  GPU Memory (Tier 0)     │  Fast, limited (~24GB typical)
│  Primary computation     │  Used by pipeline tasks
├──────────────────────────┤
│  Host Pinned (Tier 1)    │  Medium speed, larger (>100GB)
│  Pinned pools per NUMA   │  Used for caching, GPU↔CPU transfer
├──────────────────────────┤
│  Disk (Tier 2)           │  Slow, unlimited (~1TB default)
│  Spill files on mount    │  Last resort for extreme pressure
└──────────────────────────┘
```

Each tier has configurable thresholds:

| Parameter | GPU | Host | Purpose |
|-----------|-----|------|---------|
| `reservation_limit_fraction` | 1.0 | 1.0 | Max fraction reservable |
| `downgrade_trigger_fraction` | 0.8 | 0.9 | When to start downgrading |
| `downgrade_stop_fraction` | 0.6 | 0.8 | When to stop downgrading; configuration requires `0 < stop < trigger <= 1` |

## cuCascade Integration

**File:** `src/memory/sirius_memory_reservation_manager.hpp`

`sirius_memory_reservation_manager` inherits from `cucascade::memory::memory_reservation_manager`. It:

- Initializes all GPU memory spaces and sets cuDF device resources
- Wraps cuDF device resources and saves/restores them to prevent dangling references
- Bridges Sirius' task execution with cuCascade's tiered memory management
- On destruction, restores previous cuDF resources to avoid crashes during cleanup

`sirius_memory_reservation_manager` also owns the `host-or` helper threads (`host_or_workers`, `src/memory/host_or.hpp`), which share a bitwise OR over pinned host memory with the thread that submits it; accumulated dynamic-filter publication is their user. The constructor starts them only when its GPU spaces form two or more [islands](../glossary.md#i) (`sirius::memory::peer_islands`) and the thread budget is above 1. The budget, `host_or_workers::thread_budget`, is a quarter of the CPUs the constructing thread may run on, at least 1 and at most 8; it counts the submitting thread, so the manager starts one helper fewer than the budget. The helpers inherit the constructing thread's CPUs: `SiriusContext::initialize` constructs the manager while it holds its startup affinity, so in the engine they run on the worker startup CPUs. They are stopped and joined when the manager is destroyed. `sirius_memory_reservation_manager::host_or_workers_of(space)` returns the workers of the manager that owns a GPU space, or null when that manager created none.

### Memory Space Configuration

From `sirius_config`:

**GPU Memory Space:**
```cpp
device_id;                      // GPU device number
reservation_limit_fraction = 1.0;
downgrade_trigger_fraction = 0.8;
downgrade_stop_fraction = 0.6;
```

**Host Memory Space:**
```cpp
numa_id;                        // NUMA node affinity
reservation_limit_fraction = 1.0;
downgrade_trigger_fraction = 0.9;
downgrade_stop_fraction = 0.8;
block_size = 1MiB;              // cuCascade block size
pool_size = 128;                // blocks per pool
initial_number_pools;           // auto: 10% of NUMA RAM, capped by host capacity,
                              // rounded down to whole pools; explicit count overrides
```

**Disk Memory Space:**
```cpp
disk_id;
mount_paths;                    // directories for spill files
memory_capacity = 1TB;          // total spill capacity
```

## Parquet scan working sets

Index estimates use the input rows in selected row groups, before reader filtering. A cuDF row index is UINT64 (8 B/row); a source index is INT32 (4 B/row), omitted for a single reader source. Estimates allow both pre-filter and filtered index columns to coexist.

Iceberg scans without virtual columns use interval deletion before query predicates when deletes are present. They add no internal row/source index workspace and have no alternative position peak selected at split emission.

A data file with applicable Iceberg equality deletes adds the probe workspace to each selected row group: 9 B/row for the join indices, the compaction's gather map and the BOOL8 mask, plus one decoded copy for the compacted batch. Groups are probed one after another, so the allowance does not grow with their number; virtual scans add only the per-row part because they already budget a filter copy. The delete tables themselves are not part of this estimate (see [Equality deletes](scan.md#equality-deletes)).

Virtual scans already budget their output columns, reader indices and selection/cast scratch; deletion adds only missing index allowances and delete storage. Source costs are conservative before coalescing, so virtual estimates may retain a source allowance for a single-file split. Filename estimates include characters, offsets and construction buffers. Arithmetic saturates on overflow. These are buffer estimates, not an exact bound on all cuDF decoder scratch.

File/split preparation charges retain the same additive row-group estimate from registration through consumption. Batch fill and execution omit the deletion-position allowance when the split's selected row groups contain no deletes. If groups with and without deletes share a filtered split, its position allowance covers every input row. Plain Parquet and Iceberg reader-mode virtual scans reserve one combined reader result rather than per-row-group table concatenation.

Virtual scans eligible for reader-position deletion capture their dynamic-filter snapshot when the split is emitted. Admission
checks the same snapshot and static reader translation as decode, on the target GPU. Without a
usable reader predicate, the execution estimate excludes the internal position workspace and
decode retains interval deletion; filters published later cannot enable positions for that split.
User-requested virtual columns retain their own workspace. Pipeline memory history and retry
floors still apply independently; this removes the position estimate, not other measured peaks.

Canonical lineage is opt-in: identity and interval selections use host metadata;
a device selection retains an INT64 ordinal column (8 B/row), with additional
copy/sort scratch during validation. `lineage_conversion_workspace_bytes()` and
`shared_materialization_workspace_bytes()` estimate extra working space; they do
not reserve memory and currently have no production callers. An adapter using them
must account for its complete working set according to the API contract. Default
Parquet/Iceberg scans do not reserve canonical-lineage scratch.

Metadata-only scans reserve synthesized columns and temporary buffers, but no compressed data or data prefetch. Typed empty virtual columns allocate no scalar buffers. The coalescer and execution task use the same read mode for their estimates.

## Memory Reservations

Pipeline tasks acquire memory reservations before execution to prevent GPU OOM:

1. GPU executor's `manager_loop()` calls `memory_space.make_reservation(estimated_size)`
2. The reservation is attached to the task's local state via `set_reservation()`
3. During execution, operators allocate within the reservation
4. Reservations are released when the task completes

Dynamic-filter construction leases persistent per-GPU accumulator storage (Bloom arrays, exact-key staging buffers, and bound slots) under exact non-blocking initialization leases on an untracked creator thread. Publication runs inside the elected PARTITION or BUILD_FILTER task: its bounded Bloom merge scratch and the root's exact IN-lists and zone maps use that task's allocator, reservation accounting, and recorded peak, and that task's no-history estimate includes them (`dynamic_filter_publication_session::task_scratch_bound`). Each exact IN-list or zone map is built only when the task's unused reservation plus unreserved capacity (`memory_space::get_available_memory`) covers its upper bound; otherwise, or on `rmm::out_of_memory`, that filter alone is dropped. Replicas on other GPUs take their own `scoped_replica_reservation`. The existing ignore-limit policy can admit Bloom scratch beyond the reservation against global capacity; a safely recoverable refusal skips the optional filters. After build tasks and retries drain, the construction site's finalizer closes construction before releasing retained storage and completed wrappers without crediting a task tracker; hash-join finalization repeats this cleanup as a backstop. Input batches may spill and re-upgrade with stable original identity; accumulator storage cannot spill. See [Dynamic Filters](dynamic-filters.md#build-filter-construction).

### `reservation_aware_resource_adaptor`

Wraps RMM device memory resource. On each allocation:
- Checks if the reservation has sufficient capacity
- If exhausted → fails gracefully, triggering `oom_reschedule_exception`
- Enables predictable memory usage per task

### Caller reservations for HOST conversions

Conversions that land data on the HOST tier draw down a caller-owned reservation instead of double-committing host capacity: the caller obtains a reservation with `make_reservation_or_null(size)` and passes it to the reservation-taking `convert_to`/`clone_to` overloads, so the converter's allocation is charged against capacity the caller already holds. If the reservation cannot be made, the call falls back — with a warning — to the `memory_space*` overload (no reservation; the converter may OOM). Call sites: `lock_or_prepare_batch` in `src/pipeline/batch_lock_utils.hpp` and the materialized result collector (`src/op/sirius_physical_result_collector.cpp`). The `memory_space*` overloads remain the path for GPU/DISK targets and viability probes.

## Downgrade Executor

**File:** `src/downgrade/downgrade_executor.hpp`, `src/downgrade/downgrade_executor.cpp`

One `downgrade_executor` per memory space monitors pressure and moves data to lower tiers.

### Thread Model

- **Processing thread**: dequeues `downgrade_request` objects sequentially from an `interruptible_mpmc` queue
- **Monitor thread** (if `monitor_period > 0`): each cycle, if the memory space reports `should_downgrade_memory()`, it applies a **stateless viability gate** (`has_viable_downgrade_target()`) before enqueuing. A request is only fired when a lower tier could plausibly accept the data:
  - A configured DISK tier is always a viable target.
  - Without DISK, only a GPU source has a lower tier (HOST). Viability is confirmed by probing each HOST space with a chunk-sized `make_reservation_or_null` (released immediately) — the ground truth for whether downgraded data can actually land, since HOST capacity reflects both live reservations and already-stored downgraded data.
  - If no target is viable (e.g. idle GPU batches whose only lower tier is a full HOST with no DISK configured), the monitor **backs off** for that cycle without enqueuing, warning once per stall episode. The gate is re-evaluated every cycle with no latched state, so the monitor resumes automatically the instant HOST frees space or GPU pressure drops.
- **Worker thread pool** (`exec::bounded_thread_pool`): executes actual data movement concurrently

The monitor sleeps on an interruptible condition-variable wait rather than a plain sleep, so `stop()` wakes it immediately instead of blocking shutdown for up to a full `monitor_period`.

The monitor is not on the correctness-critical path: the pipeline executor drives downgrade on demand via `request_downgrade()` independently, so monitor back-off can never wedge a query. Monitor-issued requests are fire-and-forget.

### Downgrade Request Pattern

The downgrade executor uses a request-based model with tiered candidate fetching:

1. Caller invokes `request_downgrade(predicate)` which constructs a `downgrade_request` and pushes it onto the MPMC queue. Returns `std::future<size_t>`.
2. The processing thread dequeues requests **sequentially** (to avoid contention between concurrent requests competing for the same batches).
3. For each request, the processing loop fetches candidates lazily in tiered order:
   - **Tier 1 (data repositories):** Creates a `convertible_data_batch_provider` per repository and fetches idle batches resident in the executor's source space one at a time
   - **Tier 2 (task_scheduler queue):** Creates a `convertible_gpu_pipeline_task_provider` to extract tasks with convertible data batches from the pipeline-level task queue. Only the task's batches in the executor's source space are moved; inputs it holds in other spaces are left to that space's executor
4. Each candidate is dispatched to the `bounded_thread_pool` and converted via `convertible_data::convert()`. The `predicate` is evaluated both **before dispatching each candidate** (a request that is already satisfied — e.g. the caller's reservation landed, or the running query freed memory — spills nothing) and after each conversion. If it returns `true`, no new candidates are dispatched (in-flight conversions finish naturally). The promise resolves with total bytes freed.

**Byte-targeted requests** (`downgrade_request::target_bytes`, set by monitor requests and `request_free_memory`) additionally stop dispatching once the *planned* bytes (freed + in-flight) cover the target, bounding overshoot to less than one batch regardless of pool width, and right-size the final pick per repository (`spill_policy.hpp`: smallest candidate that still covers the remaining deficit, ties in policy order). Together these keep a marginal overflow from evicting a whole extra multi-GB partition — the q9-class partition-spill cliff, where +0.1% of input rows doubled the spilled set and its host round-trips.

**Monitor spill sizing:** crossing the *trigger* threshold starts a monitor-issued request sized to reach the *stop* threshold. The request also observes live pressure and stops once usage reaches that threshold, preserving the trigger→stop hysteresis band.

**Pipeline integration:** When `gpu_pipeline_executor` gets a partial memory reservation (shortfall), it issues a single `request_downgrade(predicate)` where the predicate attempts `make_reservation_or_null(bytes_needed)`. The downgrade stops as soon as the reservation succeeds -- single request, no over-freeing.

### Memory Admission of Early Probe Activation

Early Probe Activation (see [Task Creator](task-creator.md#early-probe-activation)) lets probe-side output queue in repositories before a join's hash tables exist. That output is ordinary data: its tasks take reservations and its idle batches are the first spill candidates. What it must not do is occupy the memory the build still needs. So a join is activated early only if, with the build's needs set aside, every GPU of the query stays at or below the usage at which spilling stops:

```
used(g)   = capacity(g) - available(g)                      live reservations + resident data
stop(g)   = downgrade_stop_fraction(g) * capacity(g)        from the space's configuration
need(p)   = bytes(p) + max(bytes(p), rows(p) * 16)          for a build partition p
demand(g) = sum of need(p) over the partitions placed on g  (an unpinned partition counts on every GPU)

admitted  <=>  used(g) + demand(g) <= stop(g)  for every GPU g
```

`demand` is the Build-Progress Demand. The whole band between the stop and trigger thresholds (20% of capacity with the defaults 0.6 and 0.8) then remains for early probe output before ordinary downgrading even starts; beyond it the existing reservation and downgrade rules apply unchanged. The rule is the same for joins with and without a Publication Plan and uses no estimate of the probe side.

**Where `need(p)` comes from.** It follows a build partition from its landing to its hash table:

1. The partition's batches land on the GPU: `bytes(p)`.
2. The build CONCAT writes them into one table of the same size and then releases them: `2 x bytes(p)` while it runs, `bytes(p)` afterwards.
3. The join builds its hash table over that table. cuDF's join tables cost a fixed number of bytes per build row whatever the row width, `BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW` = 16 (`src/sirius_config.hpp`): `bytes(p) + rows(p) x 16`.

`need(p)` is the larger of steps 2 and 3. A build of one 4-byte key per row needs five times its bytes, a build of 32 bytes per row one and a half times. This is the cost model that selects BUILD_PROBE (`compute_hash_join_partition_strategy`), with the same constant, applied to the bytes and rows really routed to each partition instead of to an average per GPU, so an uneven hash split is counted. The demand is never below that model. What the model leaves out is left out here too: the slots cuDF adds when it rounds a hash table's capacity (measured: up to 1 KiB on a table of a few rows), and a key column that the join restores from a compressed carrier and keeps beside its hash table.

**Where the bytes and rows come from.** The build PARTITION keeps a routing record (`sirius_physical_partition::routing_record`): when a task deposits its output, it adds each batch's rows and bytes to the partition the batch is routed to, before the batch becomes visible downstream. After Build Layout Completion the record is final, so the demand is a fixed number per join: it does not depend on when the join is asked, on whether the build CONCAT has claimed a batch, on a batch having been moved to host memory, or on a lock held on a batch. Memory Admission reads no batch and no repository. A routed batch whose size could not be read is recorded as the largest size, which no GPU admits.

The bytes are the batch's `landed_size_in_bytes()`: its decoded size (`get_uncompressed_data_size_in_bytes()`) with every STRING column counted with 64-bit offsets. cuCascade gives a STRING column 64-bit offsets when it brings a batch back from host memory or disk, so a batch that was spilled before its CONCAT comes back four bytes per row and STRING column larger than it left. The record counts that size from the start.

**Residency is not read.** Every routed byte is charged its landing, whether or not it is on its GPU now. A build batch waiting for its CONCAT is idle repository data, the first thing the downgrade executor moves to host memory, so its residency at the moment of the reading says nothing about where it is when its CONCAT runs. Bytes that are on the GPU at the reading are also part of `used(g)`, so the rule counts them twice: for a build that never leaves the GPU it is too strict by the build bytes GPU g holds at that moment. No hash table is built while a join can still be activated early, so no byte has to be dropped from the sum.

The other inputs are the join's partition placement and each GPU space's `get_available_memory()`; the capacity and the stop threshold come from Sirius's configuration of the space because cuCascade does not expose them (`get_max_memory()` is the reservation limit, not the capacity). If a query runs on a GPU that has no memory space or no configuration, no join of that query is activated early.

Memory Admission is decided once per join, by one reading at the first request that finds every other condition true. A refusal is final: the join is closed with verdict `memory_refused` and starts its probe side by Ordinary Probe Activation. There is no timer and no memory-release notification; the demand no longer changes, so reading the rule again could only wait for other work to release memory. An activation is not revoked.

**A failed query.** A pipeline also counts as finished when its query fails, for example after a build PARTITION task ran out of memory for good, and that task has deposited nothing. Build Layout Completion therefore requires that every input the build PARTITION's tasks claimed has been routed (`routing_record::input_routed()`). Otherwise the join stays at `build_layout_pending` and is never activated early, instead of being admitted for a build that looks empty.

The `[early_probe]` log line (see [Task Creator](task-creator.md#early-probe-activation)) reports the reading on the GPU that decided it, the one with the least `stop(g) - used(g) - demand(g)`: its device ID, its `demand(g)`, and its `stop(g) - used(g)`, which is negative when that GPU is already above its stop threshold. The join was admitted exactly when the demand on that line does not exceed the room on it.

The rule bounds the build only. It does not reserve anything: two joins evaluated at the same moment are each admitted against the same free memory, and the early probe output itself is limited by the ordinary reservation and downgrade rules alone.

### Spill Copy Granularity

**Files:** `src/data/spill_chunked_converters.hpp`, `src/data/spill_chunked_converters.cpp`, `src/data/chunked_spill_copy.hpp`

The builtin cucascade fast converter submits an entire batch's GPU→HOST copies as one monolithic batched call followed by one blocking synchronize (18–28 GB single submissions observed on q9-class partition spills). At context initialization Sirius replaces it with a chunked converter (`executor.downgrade.copy_chunk_bytes`, default 1 GiB; 0 keeps the builtin) that produces a byte-identical `host_data_representation` but flushes copies every ~chunk while the column tree is still being walked — overlapping each chunk's DMA with the next chunk's prep — and wraps each conversion in an NVTX range. The HOST→GPU restore direction deliberately stays on the builtin converter (it runs on instrumented pipeline threads and reconstructs from the self-describing `column_metadata`).

### Spill Compression

**Files:** `src/compression/spill_compression.hpp`, `src/compression/spill_compression.cpp`, `src/compression/compressed_disk_representation.hpp`, `src/compression/compression_converters.cpp`, `src/data/convertible_data_batch.hpp`

With `compression.enable_spill_compression` on, `convertible_data_batch::convert` first offers a GPU batch of at least `spill_min_batch_bytes` to the Simpatico converters when it moves to the HOST or DISK tier, and falls back to the uncompressed converters when they decline or fail, so the feature can only change how a batch is stored, never whether it spills:

| From | To | Converter |
|------|----|-----------|
| `gpu_table_representation` | `compressed_host_representation` | encode on the device, stage the payload in pinned host blocks |
| `gpu_table_representation` | `compressed_disk_representation` | encode on the device, write an `.hpln` file under the disk space's mount path through its I/O backend |
| `compressed_host_representation` | `compressed_disk_representation` | write the pinned header and payload as an `.hpln` file through the I/O backend (no decode) |
| `compressed_disk_representation` | `gpu_table_representation` | read the header, then each compressed buffer straight into device memory, through the I/O backend; decode |

The compressed host representation decodes with the converter `pin_table` already uses. Each column's plan follows from its type and a prefix sample: fixed-width columns up to 8 GiB are bitpacked (bitpack's encode scratch holds a column at full width as 2^31 32-bit words at most; larger ones are stored as is). Integer-valued columns up to 64 bits (integers, decimals, chrono types) copy a 64K-row prefix to the host and estimate the size of bitpack, delta → bitpack and delta → rle → bitpack from per-1024-value-chunk bit widths; a delta plan is used when it is estimated at least 10% smaller, which is the case for sorted join and group keys, especially those with repeats. The choice is made per batch, not cached: it costs about a millisecond per column. Strings are dictionary-encoded when a sample has few distinct values and otherwise split into ans-coded chars and delta → bitpack offsets, anything else is stored as is. The encode allocates from the GPU pool the batch is being evicted from, so it runs under a reservation of `spill_encode_reserve_fraction` of the batch's size, attached to the allocation tracker for the encode's duration. Under per-thread tracking the reservation covers the column-parallel encode on the stream pool; under per-stream tracking it covers only the downgrade stream, so the encode runs on that stream alone. The batch spills uncompressed when the reservation is not grantable, when every column's plan stores it as is (the encode would only copy the batch), or when the compressed form exceeds `spill_max_compressed_fraction` of the batch. A spilled compressed batch reports its compressed size from `get_size_in_bytes()`, so code that sizes GPU work from waiting batches (the PARTITION operator's partition count, CONCAT's `concat_batch_bytes` grouping) uses `get_uncompressed_data_size_in_bytes()`, the size the task will decode to. Decoding back to the GPU reserves the batch's uncompressed size, and a decode that runs out of device memory or streams throws `rmm::out_of_memory`, which the executor reschedules like any other OOM.

### Candidate Selection Strategy

Candidates are fetched lazily via `convertible_data_provider` implementations:

1. **Data repositories** are iterated in repository manager order. Within each repository, `convertible_data_batch_provider` iterates partitions back-to-front, then batches back-to-front, filtering for idle batches in the source memory space.
2. **Pipeline task queue** is inspected via `convertible_gpu_pipeline_task_provider`, which uses `mutable_pop_if` to temporarily extract tasks with matching data batches. A queued task can hold inputs in several spaces (inputs that were only partly spilled, a build batch shared from another GPU); only the batches still in the source space are converted, and the request is credited with the bytes that actually moved. Tasks are returned to the queue via RAII on all code paths.

Candidates are converted individually via `convertible_data::convert()`, which handles state locking, memory reservation, tier conversion, and failure rollback atomically per batch. A task is not a unit of rollback: its batches convert one at a time, and if a later batch throws, the ones already moved stay at the target but the request is credited nothing for the task, since the exception discards the running totals. Credited bytes are the batches' sizes in the source space, not what they occupy at the target (a batch spilled compressed is credited at its uncompressed GPU size).

## Memory Consumption History

**File:** `src/pipeline/pipeline_memory_history.hpp`

Each GPU pipeline maintains a `pipeline_memory_history` — a thread-safe ring buffer of up to 64 `task_memory_record` entries, each recording:
- `estimated_bytes` — pre-execution estimation basis (input data size)
- `peak_memory_bytes` — actual peak allocation observed during execution
- `output_bytes` — output size, or `nullopt` if the task OOM'd

### Recording

- `record(rec)` — on successful task completion
- `record_on_failure(estimated_bytes, peak)` — on OOM; keeps the **higher** peak for repeated failures with the same input size, so each retry reserves more

### Estimation

`estimate_peak_memory(estimated_bytes)` computes a weighted average of historical `peak/estimated` ratios. Records with similar estimation bases are weighted higher using a log-ratio distance function: `weight = 1 / (1 + |log(rec_est / new_est)|)`.

### Integration

`gpu_pipeline_task::get_estimated_reservation_size_info(target_space)` uses `estimate_peak_memory()` for the reservation, adding `_bytes_to_materialize_input` — the bytes needed to materialize inputs into the task's target memory space (HOST/disk upgrades plus cross-GPU clones) — and subtracting it from recorded peak to keep operator history clean of materialization overhead.

Materialization allocations are charged to the task's reservation through the default per-thread allocation tracking, so a compressed decode may use several of the thread's streams. With the non-default `per_stream_reservation: true`, allocations are charged by stream instead: converter allocations made on internal pool streams bypass the task's reservation and are only checked against space capacity, and a compressed decode runs on the task's stream alone. Frees are charged to the freeing thread or stream.

A cached scan input (a resident `scan_operator_input`) is sized by a dedicated branch before the pipelineable-input walk: it contributes its uncompressed GPU footprint when the cached batch is not already GPU-resident (since `prepare_for_processing()` uploads HOST-cached batches before execution), and zero when it is. Resident classification is deliberately unchanged by this sizing — a HOST cache hit must not be treated as a fresh read, which would apply the fresh-read decode heuristic instead.

Without history, a resident scan split is sized by `sirius_gpu_scan_operator::no_history_peak_memory_estimate` from its working set (`scan_operator_input::get_estimated_working_set_size_in_bytes`). A resident split that can reach the scan's dynamic-filter checkpoint reserves twice its batch bytes, covering the membership masks and one gather of the survivors, whether or not decompression pushdown is enabled. `scan_operator_input::cached_checkpoint_possible` decides this for both the estimate and execution: the scan has a consumer with `consumer_config::cached_placement` enabled, its ingestible can describe a cached view (only resident Parquet can), and the split has neither a visibility mask nor a stolen table. Execution tries the transfer first: `prepare_for_processing` steals a transferable table it converts (a compressed or HOST-tier chunk with no mask and no pending static filter), and execute transfers a carrier-converting one unless its transfer refuses it (for example, the scan defers columns to late materialization or its output repeats a column). A split that defers columns is never stolen, because rowid substitution allocates after the take. It keeps its decoded table in the cached batch while the output copies the columns it keeps, so wherever the estimate would assume a steal, it adds that copy back: up to the forecast compacted bytes when the decode is forecast to compact, otherwise the full batch. Any split carrying a deferral also reserves its 8-byte rowid column, one per reported survivor or per row of its origin. The estimate runs before `prepare_for_processing` and cannot tell whether a transfer will take the table, so a resident split that will transfer may also get twice its batch bytes until the pipeline has history. A split whose decode is forecast to compact keeps the forecast envelope, because the checkpoint can then see only the compacted table, after a refused carrier-converting transfer. Decode bindings play no part: a deferring scan, whose decode consumer is null, and a permuted or duplicate output layout still reach the checkpoint. Normalizing the selected rows to the planned carriers stays covered by the resident conversion estimate. The checkpoint adds no separate floor: once the pipeline has history, the learned peak replaces this estimate, and an underestimate is retried under the raised OOM retry floor. Checked retirement of the checkpoint's GPU work makes that retry safe, although capacity limits or retry exhaustion can still fail the query.

## Memory Pool Defragmentation

**File:** `src/memory/defragmenter_oom_policy.hpp`, `src/memory/defragmenter_oom_policy.cpp`

`defragmenter_oom_policy` implements `cucascade::memory::oom_handling_policy`:

On allocation failure:
1. Check CUDA pool fragmentation via `cudaMemPoolGetAttribute()` (reserved vs. used)
2. If `reserved > used + (10× requested bytes)`: pool is fragmented
3. Trim pool with `cudaMemPoolTrimTo()` to release free blocks to driver
4. Retry allocation
5. If still fails: rethrow original exception

## Pinned Host Memory

**File:** referenced in `src/sirius_context.hpp`

`small_pinned_host_memory_resource` provides fast host memory allocation:

- Obtains blocks on demand from shared fixed-size HOST pools (default: 1 MiB blocks, 128 blocks per pool).
- With high-level configuration and an omitted `initial_number_pools`, initial HOST pools target 10% of each backing NUMA node's RAM, capped by host capacity and rounded down to whole pools. Set `initial_number_pools: 4` to retain four initial pools explicitly.
- Automatic NUMA node affinity
- Used for GPU↔CPU transfers and scan caching
- Configured via `sirius.yaml` (see [Configuration](configuration.md))

## Stream-Ordering Discipline

Device memory is freed stream-ordered (RMM async pool), and the pool may rebind the virtual
address immediately after the free executes. Batches are handed off event-ordered, not
host-synced, and read locks are host-scoped: a consumer can enqueue kernels and drop its lock
with device work still in flight. The invariant that keeps this safe:

> No owner of device memory may die (free, pool return, or dealloc-stream rebind) until every
> stream that may still read or write that memory is ordered before the free.

Three mechanisms carry it:

1. **Writer ordering before conversion reads.** `convertible_data_batch::convert` retains its stricter publication contract: a GPU batch without a writer event is rejected before rebinding or conversion. Owning `make_data_batch` helpers use `gpu_table_representation::make_written_on`, where a null stream means the actual default stream on the producing device; view helpers explicitly record it too. The direct chunked spill converter independently calls `wait_for_writer` before planning string offsets or copying bytes. At the cuCascade representation boundary, unknown writers synchronize the source device, while known writers order an event on the reader stream. Pinned views with unknown provenance retain that conservative behavior. View-backed `release_table(stream)` waits for its copy before releasing the backing owner; owned release only orders the writer.
2. **Reader events at intra-operator ownership handoffs.** The scan's `owning_table_view` records
   a reader event for zero-copy views whose owner can be replaced before control returns to the
   pipeline task (`record_reader_event`, cuCascade #184). `try_to_mutable()` then refuses, and
   `to_mutable()` waits, until those reads complete, so no downgrade can rebind or free the batch
   under an in-flight reader.
3. **Quiesce before task-owned owner death.** The pipeline task synchronizes its stream after every
   operator `execute()` and again after `publish_output`. Its exception handlers synchronize while
   the corresponding inputs and outputs are still alive, before rethrowing lets them unwind. This
   also ensures cross-task state freed by `finalize_operator` is not freed under a straggling sink
   enqueue.

Suspected violations show up as torn GPU→HOST conversions, scribbled string or selection
geometry, or wild-pointer MMU faults, almost always under concurrency plus memory pressure.
`bench/sf1000-repro/run.sh` accepts `SANITIZER=memcheck` to run the workload under
compute-sanitizer; `verify-memcheck-sf1.sh` does so for the concurrent workload against an
SF1-sized pressure config.

## Key Files

| File | Purpose |
|------|---------|
| `src/memory/sirius_memory_reservation_manager.hpp` | Memory manager, tier configuration |
| `src/downgrade/downgrade_executor.hpp` | Downgrade executor interface |
| `src/downgrade/downgrade_executor.cpp` | Processing loop, tiered candidate fetching |
| `src/memory/defragmenter_oom_policy.hpp` | Pool defragmentation policy |
| `src/memory/defragmenter_oom_policy.cpp` | Fragmentation detection and trimming |
| `src/pipeline/pipeline_memory_history.hpp` | Per-pipeline memory consumption history |
