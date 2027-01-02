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
│  Disk (Tier 2)           │  Slow, limited by filesystem space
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
memory_capacity = 1TB;          // reservation / in-flight conversion bound, not a stored-file quota
```

### DISK I/O and ownership

Raw spills and compressed `.hpln` spills use the same per-space
`std::shared_ptr<cucascade::io::ioctx>`. Unless a context is supplied through the C++ API,
`cucascade::resolve_disk_io_context(space)` adopts a default on first conversion. That
default is process-shared but cached only through a weak pointer: live
spaces and in-flight conversions hold strong references, not a static owning singleton or
a separate reactor pool per mount. An unused DISK space starts no I/O workers.

Sirius defaults both `sirius.memory.disk.allow_gds` and `sirius.space.disk[].allow_gds`
to `false`. Spills use the shared **io_uring** context without opening the cuFile driver.
Set `allow_gds: true` to let a space select the shared **cuFile** context when the
driver serves its mount through GDS. Other mounts still use io_uring. Both need a usable
io_uring (the cuFile context serves host I/O through an io_uring reactor of its own), and
the factory fails when the process cannot create a ring. cuFile compatibility
mode alone is not real GDS. The cuCascade DISK factory supports `automatic`, `uring`, and
`cufile`. These DISK contexts are independent of the scan backend; the removed kvikIO
backend is not supported for reads or writes.

A uring factory context owns private staging rather than borrowing Sirius's HOST allocator
(64 MiB of portable pinned staging per reactor). A cuFile one stages device reads and writes
in the lane slots of a registered GPU arena per GPU, which the default context takes when it
starts at the first spill. A file cuFile cannot register is the exception: each lane that
serves one allocates a 1 MiB pinned host bounce buffer on first use and keeps it (see
[cuFile requirements and failures](configuration.md#scan_managercufile--local-cufile-reads-iocufileconfighpp)).
On Sirius's GPUs, Sirius tries to
reserve it at startup before the GPU memory pools when a space allows GDS on a GDS mount (a
failure there only logs a warning); when the context cannot be built at the first spill,
the space spills through io_uring instead (see
[cuFile arena memory](configuration.md#scan_managercufile--local-cufile-reads-iocufileconfighpp)).
Destruction stops/drains reactor
workers before releasing their staging. The weak default cache does not prolong that
lifetime; spill representations and contexts must still be released before CUDA/RMM global
teardown, including in debug builds. Each conversion retains its context, file object and
source/destination owners until all submitted work completes, draining futures on errors
before buffers or partial-file guards can unwind.

The raw HOST/GPU↔DISK converters use one file object and one vectored request per table,
and remain synchronous to their callers. The raw file layout, mount paths, file-removal
ownership and downgrade/reservation policy are unchanged. Spill reads use cache-unaware
I/O; factory DISK contexts do not arm `fs_cache`. The scan manager's contexts, backend,
reactor counts and cache configuration are independent and are not shared with DISK by
default. No new YAML settings or backend registration are needed; see
[Disk Memory](configuration.md#disk-memory-siriusmemorydisk).

## Parquet scan working sets

Index estimates use the input rows in selected row groups, before reader filtering. A cuDF row index is UINT64 (8 B/row); a source index is INT32 (4 B/row), omitted for a single reader source. Estimates allow both pre-filter and filtered index columns to coexist.

Iceberg scans without virtual columns use interval deletion before query predicates when deletes are present. They add no internal row/source index workspace and have no alternative position peak selected at split emission.

A data file with applicable Iceberg equality deletes adds the probe workspace to each selected row group: 9 B/row for the join indices, the compaction's gather map and the BOOL8 mask, plus one decoded copy for the compacted batch. Groups are probed one after another into one mask and the batch is compacted once, so the allowance does not grow with their number; virtual scans add only the per-row part because they already budget a filter copy. The delete tables themselves are not part of this estimate (see [Equality deletes](scan.md#equality-deletes)).

Virtual scans already budget their output columns, reader indices and selection/cast scratch; deletion adds only missing index allowances and delete storage. Source costs are conservative before coalescing, so virtual estimates may retain a source allowance for a single-file split. Filename estimates include characters, offsets and construction buffers. An Iceberg row-lineage column is charged five times its 8 B/row output while it is assembled: the per-row file value, the INT64 positions, their sum and a stored column can coexist with it. Arithmetic saturates on overflow. These are buffer estimates, not an exact bound on all cuDF decoder scratch.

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

## Optional GPU task admission

Set `SIRIUS_GPU_TASK_BUDGET_PERCENT` in each worker's environment before starting the
GPU executors. A value from 1 through 100 limits the sum of estimated reservation
sizes for tasks in flight on each GPU to that percentage of its reservation limit.
An unset, zero or invalid value disables the policy.

For example, at 30% on a GPU with a 180 GB reservation limit, two 27 GB tasks
can run together, or eight 6 GB tasks if the pool has eight threads. One task
larger than 54 GB can run alone. The budget is shared across queries on that GPU.

The manager waits before requesting a reservation from cuCascade. It checks for
cancellation and shutdown while waiting and refreshes the estimate once the task
fits. Completing or discarding the callback returns its charge. This policy can
reduce competition with exchange and spill operations, but estimates can differ
from actual allocations. A waiting task also delays dispatch of later tasks on
the same GPU. Existing reservation, spill and retry policies still apply.

## Memory Reservations

Pipeline tasks acquire memory reservations before execution to prevent GPU OOM:

1. GPU executor's `manager_loop()` calls `memory_space.make_reservation(estimated_size)`
2. The reservation is attached to the task's local state via `set_reservation()`
3. During execution, operators allocate within the reservation
4. Reservations are released when the task completes

Multi-partition dynamic filters allocate persistent per-GPU Bloom arrays under exact non-blocking initialization leases (`held_gpu_memory::try_charge_exact`, [below](#memory-an-operator-holds-across-tasks)) on an untracked creator thread. Publication runs inside the final PARTITION task: its bounded scratch uses that task's allocator, reservation accounting, and recorded peak. The existing ignore-limit policy can admit scratch beyond the reservation against global capacity; a safely recoverable refusal skips the optional filter. After build tasks and retries drain, the eligible build PARTITION finalizer closes accumulation before releasing retained arrays and completed wrappers without crediting a task tracker; hash-join finalization repeats this cleanup as a fallback. Input batches may spill and re-upgrade with stable original identity; the raw Bloom arrays cannot spill. See [Dynamic Filters](dynamic-filters.md#multi-partition-build-accumulation).

### `reservation_aware_resource_adaptor`

Wraps RMM device memory resource. On each allocation:
- Checks if the reservation has sufficient capacity
- If exhausted → fails gracefully, triggering `oom_reschedule_exception`
- Enables predictable memory usage per task

### Memory an operator holds across tasks

**File:** `src/memory/held_gpu_memory.hpp`

A task's reservation is released when the task ends. Memory a task leaves behind for later tasks, such as a join's hash table, would therefore be charged to the task that allocates it and counted in its recorded peak, which sizes later reservations. Freed inside a later task, it would be credited to that task's reservation, which never held it, so the space's total stays high until that task ends.

`held_gpu_memory` gives such memory two kinds of scope, one to allocate under a lease and one to free, built on cuCascade's `override_reservation`:

- `try_charge(space, bytes, stream)`: while the scope lives, the thread's allocations are charged to a lease of `bytes` taken from `space`, not to the running task. The lease is an estimate with a soft limit: allocations past it are still made and counted in the space's total. They come out of the space's free capacity, which the running task's unused reservation counts against, so they can fail where the same allocation charged to the task would not. When the scope ends, the unused part of the lease is released, and what is still allocated stays counted and is owned by no reservation. A refused lease returns no scope, and the caller allocates as before, charged to its task. A lease charges only what the space's allocator hands out, so the caller passes that allocator to calls that would otherwise take the current device resource.
- `try_charge_exact(space, bytes, stream)`: the same scope for memory whose size is known before it is allocated and that the caller can do without. The lease is a hard limit: an allocation past it throws `rmm::out_of_memory`, and a failed allocation is not retried after defragmenting.
- `uncharged(space, stream)`: while the scope lives, the thread's frees are credited to no reservation, so the bytes leave the total at once. This is right for memory allocated either way, once the task that allocated it has ended.

The hash join is the first user. A BUILD_PROBE slot's table (`hash_join`, `distinct_hash_join` or `filtered_join`), a kept build's match bits and table, a streamed RIGHT join's match flags or counts, and the group filter a correlated MARK builds on first use are allocated under a lease of `config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW` bytes per build row, the size cuDF's tables were measured at, plus a bit per row for a kept build's match bits, and a byte per row for a streamed RIGHT join's match flags or eight for its counts. They are allocated from the allocator of the build's space, whatever device resource is current. A correlated MARK's BUILD_PROBE slot also keeps a filter over the build rows with a NULL IN key, leased by their count, and a copy of their group keys, which is not sized. A build that runs out of memory under a granted lease runs once more charged to its task. The emit task of a kept build or of a streamed RIGHT join and `on_finalize_operator` free them uncharged; a join that is destroyed without being finalized, as after a failed query, frees them as before. A refused or outgrown lease is logged at info level. A key column stored in a narrower type is copied in the join's key type for the build and kept with the table. The copies take a lease of their own, sized from the key types and the row count. It is asked for before the table is built, while the bytes of the table's lease are held, so a space with room for one of the two leases keeps it for the table and the build task is charged for the copies. A build that fails frees its copies at once, a leased copy uncharged and one the task was charged for credited to that task. Otherwise they are freed uncharged with the rest.

Dynamic filters take exact leases: for the Bloom arrays a multi-partition build accumulates into, and for the copy of a published filter on each other GPU. A refused lease skips the optional filter or that copy. The Bloom arrays are freed `uncharged`, so a creation that fails part-way on a task's thread credits that task with nothing. For the rest the filter code guards where this memory is freed itself and does not use `uncharged` (see [Dynamic Filters](dynamic-filters.md#multi-partition-build-accumulation)).

With the non-default `per_stream_reservation: true` the hash join does not use the scopes, so its kept memory is charged to the build task and credited to whichever reservation a free lands on. A scope there would follow one stream, which tasks can share, and a free is keyed by the stream the memory was allocated on.

### Caller reservations for HOST conversions

Conversions that land data on the HOST tier draw down a caller-owned reservation instead of double-committing host capacity: the caller obtains a reservation with `make_reservation_or_null(size)` and passes it to the reservation-taking `convert_to`/`clone_to` overloads, so the converter's allocation is charged against capacity the caller already holds. If the reservation cannot be made, the call falls back — with a warning — to the `memory_space*` overload (no reservation; the converter may OOM). Call sites: `lock_or_prepare_batch` in `src/pipeline/batch_lock_utils.hpp` and the materialized result collector (`src/op/sirius_physical_result_collector.cpp`). The `memory_space*` overloads remain the path for GPU/DISK targets and viability probes.

### Shrink Before Retry

**Files:** `src/op/sirius_physical_operator.hpp`, `src/pipeline/gpu_pipeline_executor.cpp`, `src/pipeline/gpu_pipeline_task.hpp`

The **retry reservation floor** sets a minimum for the next attempt's memory estimate.
The executor caps the request at the memory space's limit and can proceed with a partial grant.
The actual reservation can therefore be smaller than the floor.

A GPU OOM during input preparation or the operator loop sets the floor to the largest of its
previous value, twice the current reservation, live allocations plus the failed request, and
1 MiB. An unknown request size counts as 1 MiB. A GPU OOM while restoring deferred columns
at the sink leaves the floor unchanged.

`operator_data::shrink_for_retry()` lets a task input reduce its own working set instead. The GPU
pipeline executor's reschedule path calls it on the input that will be retried, when the task ran
out of GPU memory. It is not called for a CUDA launch failure, nor when a copy from another GPU
ran out of pinned HOST staging (`host_staging_reschedule_exception`, from prepare, an operator or
a restore of deferred columns): the task's GPU memory was not short then, and its floor is left
alone too.

- A pipelineable input's read-only locks are released before the call, so an override may lock,
  spill or drop its batches.
- When it returns `true`, the rescheduled task inherits the floor as it was before this OOM
  (`inherit_retry_reservation_floor_before_last_oom()`). The normal estimate can still be higher.
- When it returns `false`, the rescheduled task inherits the current floor, including any increase.
- The retry count increments either way, so the retry limit bounds a run of shrinks.

The default returns `false`, and no task input in the tree overrides it.

## Downgrade Executor

**File:** `src/downgrade/downgrade_executor.hpp`, `src/downgrade/downgrade_executor.cpp`

One `downgrade_executor` per memory space monitors pressure and moves data to lower tiers.

### Thread Model

- **Processing thread**: dequeues `downgrade_request` objects sequentially from an `interruptible_mpmc` queue
- **Monitor thread** (if `monitor_period > 0`): each cycle, if the memory space reports `should_downgrade_memory()`, it applies a **stateless viability gate** (`has_viable_downgrade_target()`) before enqueuing. A request is only fired when a lower tier could plausibly accept the data:
  - A configured DISK tier is always a viable target.
  - Without DISK, only a GPU source has a lower tier (HOST). Viability is confirmed by probing each HOST space with a chunk-sized `make_reservation_or_null` (released immediately) — the ground truth for whether downgraded data can actually land, since HOST capacity reflects both live reservations and already-stored downgraded data.
  - If no target is viable (e.g. idle GPU batches whose only lower tier is a full HOST with no DISK configured), the monitor **backs off** for that cycle without enqueuing, warning once per stall episode. The gate is re-evaluated every cycle with no latched state, so the monitor resumes automatically the instant HOST frees space or GPU pressure drops.
  - On a GPU executor a monitor request spills only idle repository batches, never the inputs of queued tasks (see Tier 2 below). If that cannot reach the stop threshold, the remaining shortfall is left to demand requests.
  - A HOST-source request that passes the gate but frees nothing (cache overflow pinned or loading, or pressure from memory no request can move, such as a reservation or IO staging, with or without DISK) delays the next one: the wait starts at `monitor_period` and doubles up to `max(monitor_period, 1 s)`, warning once per stall episode, and resets as soon as a request frees memory.
- **Worker thread pool** (`exec::bounded_thread_pool`): executes actual data movement concurrently

The monitor sleeps on an interruptible condition-variable wait rather than a plain sleep, so `stop()` wakes it immediately instead of blocking shutdown for up to a full `monitor_period`.

The monitor is not on the correctness-critical path: the pipeline executor drives downgrade on demand via `request_downgrade()` independently, so monitor back-off can never wedge a query. Monitor-issued requests are fire-and-forget.

### Downgrade Request Pattern

The downgrade executor uses a request-based model with tiered candidate fetching:

1. Caller invokes `request_downgrade(predicate)` which constructs a `downgrade_request` and pushes it onto the MPMC queue. Returns `std::future<size_t>`.
2. The processing thread dequeues requests **sequentially** (to avoid contention between concurrent requests competing for the same batches).
3. For each request, the processing loop fetches candidates lazily in tiered order:
   - **Tier 1 (data repositories):** Creates a `convertible_data_batch_provider` per repository, visiting repositories in the query's spill order (see [Candidate Selection Strategy](#candidate-selection-strategy)), and fetches idle batches resident in the executor's source space one at a time
   - **Tier 2 (task_scheduler queue):** Creates a `convertible_gpu_pipeline_task_provider` to extract tasks with convertible data batches from the pipeline-level task queue. Only the task's batches in the executor's source space are moved; inputs it holds in other spaces are left to that space's executor. A GPU executor skips this tier for monitor requests: a queued task runs next, so spilling its inputs to reach the monitor's stop threshold usually just brings them back a few milliseconds later. Demand requests, which a pipeline is blocked on, still use it
4. Each candidate is dispatched to the `bounded_thread_pool` and converted via `convertible_data::convert()`. The `predicate` is evaluated both **before dispatching each candidate** (a request that is already satisfied — e.g. the caller's reservation landed, or the running query freed memory — spills nothing) and after each conversion. If it returns `true`, no new candidates are dispatched (in-flight conversions finish naturally). The promise resolves with total bytes freed.

**Byte-targeted requests** (`downgrade_request::target_bytes`, set by monitor requests and `request_free_memory`) additionally stop dispatching once the *planned* bytes (freed + in-flight) cover the target, bounding overshoot to less than one batch regardless of pool width, and right-size the final pick per repository (`spill_policy.hpp`: smallest candidate that still covers the remaining deficit, ties in policy order). Together these keep a marginal overflow from evicting a whole extra multi-GB partition — the q9-class partition-spill cliff, where +0.1% of input rows doubled the spilled set and its host round-trips.

**Monitor spill sizing:** crossing the *trigger* threshold starts a monitor-issued request sized to reach the *stop* threshold. The request also observes live pressure and stops once usage reaches that threshold, preserving the trigger→stop hysteresis band.

**Pipeline integration:** When `gpu_pipeline_executor` gets a partial memory reservation (shortfall), it issues a single `request_downgrade(predicate)` where the predicate attempts `make_reservation_or_null(bytes_needed)`. The downgrade stops as soon as the reservation succeeds -- single request, no over-freeing.

### Spill Copy Granularity

**Files:** `src/data/spill_chunked_converters.hpp`, `src/data/spill_chunked_converters.cpp`, `src/data/chunked_spill_copy.hpp`

The builtin cucascade fast converter submits an entire batch's GPU→HOST copies as one monolithic batched call followed by one blocking synchronize (18–28 GB single submissions observed on q9-class partition spills). At context initialization Sirius replaces it with a chunked converter (`executor.downgrade.copy_chunk_bytes`, default 1 GiB; 0 keeps the builtin) that produces a byte-identical `host_data_representation` but flushes copies every ~chunk while the column tree is still being walked — overlapping each chunk's DMA with the next chunk's prep — and wraps each conversion in an NVTX range. The HOST→GPU restore direction deliberately stays on the builtin converter (it runs on instrumented pipeline threads and reconstructs from the self-describing `column_metadata`).

### Spill Compression

**Files:** `src/compression/spill_compression.hpp`, `src/compression/spill_compression.cpp`, `src/compression/compressed_disk_representation.hpp`, `src/compression/compression_converters.cpp`, `src/compression/compressed_payload_sources.cpp`, `src/compression/compressed_row_range_readers.cpp`, `src/data/convertible_data_batch.hpp`, `src/data/spill_io_stats.hpp`

With `compression.enable_spill_compression` on, `convertible_data_batch::convert` first offers a GPU batch of at least `spill_min_batch_bytes` to the Simpatico converters when it moves to the HOST or DISK tier, and falls back to the uncompressed converters when they decline or fail, so the feature can only change how a batch is stored, never whether it spills:

| From | To | Converter |
|------|----|-----------|
| `gpu_table_representation` | `compressed_host_representation` | encode on the device, stage the payload in pinned host blocks |
| `gpu_table_representation` | `compressed_disk_representation` | encode on the device; one `mixed_writev_async` writes the host header and device payloads to `.hpln` through the target DISK space's ioctx |
| `compressed_host_representation` | `compressed_disk_representation` | one `host_writev_async` writes the header and pinned payload blocks through the same per-space ioctx (no decode or device work) |
| `compressed_disk_representation` | `gpu_table_representation` | open once through the source DISK space's ioctx; read the header with cache-unaware host I/O, then read the whole payload into one device buffer with a single vectored request, fill the leaf buffers from it device to device, free it and decode |

The `.hpln` header/payload byte layout is unchanged, including unaligned boundaries; no
padding or relocation is introduced. Writers prepare all slices before submitting, await
completion and validate the exact byte total. Readers validate header and payload read
counts before decoding; device I/O honors the caller's stream and GPU binding. The
context, file object and encoded/pinned/device buffers stay alive until submitted work
drains, including on failure. Clones still share one immutable `.hpln` file, removed only
after the last owner is destroyed. Compression gates, uncompressed fallback and retryable
OOM decoding are unchanged.

The compressed host representation decodes with the converter `pin_table` already uses. Each column's plan follows from its type and a prefix sample: fixed-width columns up to 8 GiB are bitpacked (bitpack's encode scratch holds a column at full width as 2^31 32-bit words at most; larger ones are stored as is). Integer-valued columns up to 64 bits (integers, decimals, chrono types) copy a 64K-row prefix to the host and estimate the size of bitpack, delta → bitpack and delta → rle → bitpack from per-1024-value-chunk bit widths; a delta plan is used when it is estimated at least 10% smaller, which is the case for sorted join and group keys, especially those with repeats. Strings are dictionary-encoded when a sample has few distinct values and its values average more than one byte (the dictionary encode needs about 20 bytes of scratch per row), and otherwise split into ans-coded chars and delta → bitpack offsets, anything else is stored as is. Choosing a plan costs about a millisecond per column, so under per-thread tracking a plan is cached for its column's position in batches of the same column types and reused for up to 16 batches, while it compresses about as well as it did when chosen. Strings whose sample averages one byte or less always take ans alone, whatever plan the cache holds. The encode allocates from the GPU pool the batch is being evicted from, so it runs under a reservation of `spill_encode_reserve_fraction` of the bytes it encodes (1.5 by default: the encode's peak, output included, is about 0.7–1.1x of a multi-column batch and up to about 2.9x of a batch of one string column), attached to the allocation tracker for the encode's duration. Under per-thread tracking the reservation covers the column-parallel encode on the stream pool; under per-stream tracking it covers only the downgrade stream, so the encode runs on that stream alone. The batch spills uncompressed when the reservation is not grantable, when every column's plan stores it as is (the encode would only copy the batch), or, for a batch whose columns are not released as they encode, when the compressed form exceeds `spill_max_compressed_fraction` of the batch. A spilled compressed batch reports its compressed size from `get_size_in_bytes()`, so code that sizes GPU work from waiting batches (the PARTITION operator's partition count, CONCAT's `concat_batch_bytes` grouping) uses `get_uncompressed_data_size_in_bytes()`, the size the task will decode to. Under per-thread tracking and for a batch that owns its table, each column is freed as soon as it is encoded, smallest first so that the largest columns encode once the rest of the batch is gone; the frees run on a thread with no reservation attached, since a free is charged to the calling thread's reservation. Such a batch reserves each column's share of the headroom as the column starts, so the columns encoding at once are as many as the headroom allows, and it encodes only if its largest column's share can be reserved before the release, waiting up to 20 ms for the columns of other spills to return theirs. It has no uncompressed form to fall back to, so it stays compressed whatever its ratio, and a column whose encode fails, that gets no share, or that encodes larger than it is, is stored as is in its own buffers, which needs no GPU memory beyond a copy of its null mask. Only the downgrade's own spill, which holds the batch exclusively, may release it (`scoped_spill_release::run` takes the batch's `mutable_data_batch`, and its grant ends when `run` returns), and it installs the result itself rather than through `convert_to`, whose completion probe would read the emptied batch of a failed spill; the registered converters, which `clone_to` and readers of a read-only batch also use, leave their source intact. A released batch's columns are staged one after another into a single pinned allocation of the batch's size, claimed before the release and trimmed afterwards; a spill to disk creates its file before the release too. If the spill still fails after the release (a CUDA error, a failed disk write), the batch's table is rebuilt from the columns not yet freed, the encoded ones still on the device and the staged ones, and the batch spills uncompressed. A batch whose table cannot be rebuilt, or whose rebuilt table cannot be installed, holds a `lost_spill_representation`, made before the release, which fails the query that reads it. Decoding back to the GPU reserves the batch's uncompressed size, and a decode that runs out of device memory or streams throws `rmm::out_of_memory`, which the executor reschedules like any other OOM.

**Reading a compressed batch back.** The disk-to-GPU converter (`decompress_disk_to_gpu`) reads
the payload as one vectored request cut into 32 MiB slices, which spread over the I/O reactors,
in place of one request and one wait per leaf buffer, and frees that copy before the decode, so
the conversion's peak does not change. When the copy cannot be allocated, the buffers are read
one by one.

The row-range readers (`src/compression/compressed_row_range_readers.cpp`), which the windowed
merge refills its windows through (see [Row-Range Readers](#row-range-readers)), do the same for
a small batch: on the first read of a reader state the payload of a host or disk batch of at most
`spill_read_cache_max_bytes` (64 MiB) is copied to the device once (`load_resident_payload`,
`src/compression/compressed_payload_sources.cpp`), and every decode cursor then reads it in
place, as it does for a device-resident batch. Without the copy each refill stages what it needs
of every column separately: a host-to-device copy per buffer for a host batch, a file read and a
wait per buffer for a disk batch. The copy is allocated on the read's stream from the read's
scratch resource (for the merge, the allocator of the task's GPU space, which charges the task)
and is dropped with the decode cursors: when the batch is read to the end, or with the reader
state, which the merger drops when a task's `run()` returns. A small payload is therefore copied
once per task that reads the batch. It is not part of `estimate_reader_state_bytes`. A larger payload is read range by range, since a task that
consumes a fraction of a large run would otherwise copy all of it once per task; so is a payload
whose copy cannot be allocated.

A compressed host or disk batch of at most two merge windows of rows, which decodes to at most
`spill_whole_decode_max_bytes` (256 MiB), is not read through the readers at all:
`windowed_merger` converts it to the GPU tier with the batch decode above and windows it by
zero-copy slices, as it does for any GPU-resident run. Its first two refills would decode every
row into the window buffer anyway, the batch decode costs one payload fetch and one pass per
column where a decode cursor per column waits for the device several times, and the decoded batch
is no larger than the two slots of the window buffer the task reserved for the run. These
conversions are counted in `fallback_conversions` of `[merge_sort][stats]` and as reloads in
`[spill_io]`.

**Counters.** The downgrade executor's request lines count the bytes a downgrade frees in the
tier it relieves, which for a batch stored compressed is not what reaches the host pool or the
disk. `sirius::spill::io_stats` (`src/data/spill_io_stats.hpp`) counts both directions in
stored bytes: batches moved to host and to disk (source and stored bytes, so a compressed file
counts as its file size, and the time the stores took), GPU batches stored compressed (input
and output bytes), attempts to fall back to an uncompressed write (no headroom, a busy
allocation tracker, too small a saving, a failed encode, a failed store of the compressed
form), what the encodes reserved and their peak demand, batches the exchange received
into host memory, whole batches converted back to the GPU from host and from disk (stored
and decoded bytes), and the compressed payloads a row-range reader copied whole to the device.
`SiriusContext` resets the counters at the end of each execution window
(a query, a `pin_table`, a streaming fragment), even when cleanup fails. It formats and logs
one `[spill_io]` line only when INFO is enabled and at least one counter is nonzero. The
counters are process-wide. When queries overlap or database instances share a process, each
line includes traffic from all of them since the previous window ended. The counters cover
the conversions of `convertible_data_batch::convert`, the conversion to the GPU in
`lock_and_prepare_batch`, the exchange's landings in host memory (`incoming_batch::seal`), the
copies to the GPU an all-gather makes of the tables it holds off the GPU
(`pending_all_gather::tables`) and the windowed merge's whole-batch conversions
(`convert_run_batch_to_gpu`). A scan's decode of pinned data, the memory prefetcher and the
conversion to a HOST space in `lock_and_prepare_batch` are not counted, and neither are the row
ranges the windowed merge reads where a run lies, which are in its own statistics
(`refill_bytes_*` of `[merge_sort][stats]`).

What the fields of the line mean:

- `to_host_*` and `to_disk_*` are the stores of the downgrade path. The executor's
  `request done` lines count what a downgrade frees in the tier it relieves, so their byte
  sums compare with `to_host_source_bytes` and `to_disk_source_bytes`, as long as every
  conversion succeeded: a queued task whose conversion throws part-way is credited nothing by
  the executor, and the batches it had already moved are counted here. The batch counts
  compare only for batches spilled from a data repository. A queued pipeline task is one batch
  per target tier in the executor's lines, however many of its batches moved, and one per batch
  here.
- `exchange_to_host_*` are the batches a distributed worker received into host memory because
  no GPU reservation was free. No downgrade stored them.
- `from_host_*` counts every host batch that `lock_and_prepare_batch`, an all-gather or the
  windowed merge's whole-batch conversion brings to the GPU. That is the read-back of `to_host_*` and `exchange_to_host_*`, and also host
  batches that nothing counted when they were made (a vector search result, a scan's batch
  held in host memory, the conversion to a HOST space in `lock_and_prepare_batch`).
  `from_host_batches` can therefore exceed `to_host_batches` plus `exchange_to_host_batches`.
- `to_host_stored_bytes` is the data size of the stored representation. The host pool holds
  more, because it rounds every batch up to whole blocks
  (`fixed_size_host_memory_resource::get_block_size()`).
- `to_host_micros` and `to_disk_micros` time every store, compressed or not, with an attempt at
  compression that was given up. `compress_micros` is their part for batches stored compressed.
- `uncompressed_fallback_bytes` counts the source bytes each time Sirius falls back to an
  uncompressed write. If that write fails and the retry also falls back, the same batch
  counts twice. Use `to_host_stored_bytes` and `to_disk_stored_bytes` for bytes successfully
  stored in each tier.
- `encode_failed` counts the attempts in which the encoder threw. `compressed_store_failed`
  counts the batches that encoded and whose compressed form could not be stored: the host
  blocks, the copy to them or the file write failed. Each is counted where it happens, and the
  batch then takes the uncompressed path, like one the encoder declined.
- `encodes` counts every attempt that got a reservation, including declines and failures.
  `encode_reserved_bytes` sums the reservations. `encode_peak_demand_bytes` sums the peak
  demand of each attempt. cuCascade measures live bytes plus the next allocation request
  before it knows whether the request will succeed. A rejected request can therefore raise
  the peak and count the attempt in `encodes_over_reservation` even if actual GPU usage
  stayed within the reservation. Setting `compression.spill_encode_reserve_fraction` to
  zero disables reservations and leaves these four counters at zero.
- `payload_host_*` and `payload_disk_*` count the compressed payloads a row-range reader copied
  whole to the device, and their bytes. The rows read from such a copy are not in `from_host_*`
  or `from_disk_*`.

### Candidate Selection Strategy

Candidates are fetched lazily via `convertible_data_provider` implementations:

1. **Data repositories** are iterated newest query first and, within a query, latest-needed first. When a query starts executing (after `task_creator::prepare_for_query` assigns the scheduler priorities, before the scheduler starts), `sirius_engine` installs a spill order (`pipeline::make_spill_order`, stored next to the query's manager in the `data_repository_manager_registry`). It ranks each repository by when its consumer pipeline runs. Once a consumer has created a task (queued or running), its inputs rank -1 (in use). A consumer without a task ranks at the latest scheduler priority among its unfinished producers behind FULL or PARTIAL barriers, or -1 if there are none: the planner feeds a join through PARTIAL CONCAT ports, so counting only FULL ports would rank most joins as in use. PIPELINE inputs, which are consumed as they arrive, and a UNION's PARTIAL arms, which it drains in turn, do not gate their consumer. A join whose inputs have not been produced yet therefore spills before the input of a pipeline whose only producer is about to finish, and a join with a task keeps its inputs. Consumers that wait on a partition exchange's other inputs (a probe partition sized by the build side, or a dense-count join) are not gated on those producers. The rank follows the dispatch order rather than task durations, so it only approximates when a consumer runs. Each sweep computes a consumer's rank once for all of its repositories. Ties go in descending `(operator_id, port_id)`; a query without a spill order keeps the repository manager's ascending order. A port's downgrade priority, 0 unless its operator sets one, comes before the rank (see [Input Residency and Downgrade Priority](#input-residency-and-downgrade-priority)). Within each repository, `convertible_data_batch_provider` iterates partitions back-to-front, then batches back-to-front, filtering for idle batches in the source memory space.
2. **Pipeline task queue** is inspected via `convertible_gpu_pipeline_task_provider`, which uses `mutable_pop_if` to temporarily extract tasks with matching data batches. A queued task can hold inputs in several spaces (inputs that were only partly spilled, a build batch shared from another GPU); only the batches still in the source space are converted, and the request is credited with the bytes that actually moved. Tasks are returned to the queue via RAII on all code paths. GPU executors inspect the queue only for demand requests; monitor requests stop after the repositories.

Candidates are converted individually via `convertible_data::convert()`, which handles state locking, memory reservation, tier conversion, and failure rollback atomically per batch. A task is not a unit of rollback: its batches convert one at a time, and if a later batch throws, the ones already moved stay at the target but the request is credited nothing for the task, since the exception discards the running totals. Credited bytes are the batches' sizes in the source space, not what they occupy at the target (a batch spilled compressed is credited at its uncompressed GPU size).

## Input Residency and Downgrade Priority

**Files:** `src/op/sirius_physical_operator.hpp`, `src/pipeline/repository_wiring_materializer.cpp`, `src/pipeline/batch_lock_utils.hpp`

An operator declares how the task machinery treats the batches waiting on one of its input ports
by overriding `input_residency_policy(port_id)`, which returns a `port_residency_policy`:

| Field | Default | Effect |
|-------|---------|--------|
| `materialize_inputs_on_gpu` | `true` | `false`: a task input built from this port is not converted to the GPU in `prepare_for_processing()`. Each batch is read-locked in its current tier and memory space (`lock_batch_in_place`), and the input adds nothing to `bytes_to_materialize_input`. The operator reads the batches itself. |
| `downgrade_priority` | 0 | Place of the port's repository in the downgrade sweep within one query: a higher value is spilled earlier. |

The policy is read once per port, when `materialize_repository_wiring()` creates the port's
repository, and stored in `port::residency`. No code in the task, the task creator or the
downgrade executor names an operator type.

- **Default task input.** The base `get_next_task_input_data()` sets
  `set_materialize_on_gpu()` from the ports that contributed a batch. The input skips GPU
  materialization only when every contributing port opted out, and never when the operator
  restores deferred columns (a late-materialization port directive), since the restore reads GPU
  tables. An operator that builds its own input sets the flag itself, and must leave it on when
  it carries a port directive: the restore fails the task with an error that names the operator
  if a batch of its input is not a GPU table. A row-preserving replacement
  (`with_batches_preserving_rows`) keeps the flag, which `adopt_row_identity` copies.
- **Batches left in place.** The operator receives batches in any tier and on any GPU. A batch
  that lies in the task's own GPU space is treated as a materialized input is: the task's stream
  is ordered after the batch's writer, and the batch's deallocation is rebound to that stream. A
  batch anywhere else is only locked, and whatever reads it orders itself after the writer.
- **Downgrade sweep.** `pipeline::make_spill_order` reads the priority from the port and puts it
  before the rank described under [Candidate Selection Strategy](#candidate-selection-strategy).
  Within one query, a repository with a higher priority is visited before every repository with a
  lower one; the rank, then descending `(operator_id, port_id)`, orders repositories of equal
  priority. A query whose ports are all at 0 is swept exactly as it is without the field. The
  sweep still goes newest query first, so a priority never reorders repositories across queries,
  and the downgrade executor only applies the order it is given.

DISCARD_SINK returns `{.materialize_inputs_on_gpu = false}` (the order check turns
materialization back on): it only counts its input, so a spilled batch is not read back. It
leaves the downgrade priority at 0. MERGE_SORT also reads its input where it lies and sets
downgrade priority 100, so its waiting runs spill before ordinary inputs.

## Windowed Merge Memory

**Files:** `src/op/merge/merge_config.cpp`, `src/op/merge/windowed_merge_input.cpp`, `src/op/merge/windowed_merge.cu`, `src/data/sirius_row_range_reader_registry.hpp`

The windowed route of MERGE_SORT (see
[Operators](operators.md#sirius_physical_merge_sort--merge_sort)) bounds a merge task's GPU
memory by its windows, not by the partition.

### Window reservations

`windowed_merge_input` is not a `pipelineable_operator_data`: nothing is uploaded for it and its
`bytes_to_materialize_input` is 0. Its `get_estimated_size_in_bytes()` is
`merge::estimate_task_bytes()` plus `merge::estimate_reader_state_bytes()`, and
`sirius_physical_merge_sort::no_history_peak_memory_estimate()` returns that same value for a
`WINDOWED_MERGE` input, so the reservation and the memory-history basis are the task's window
working set. The executor asks for the estimate on its own GPU
(`get_estimated_working_set_size_in_bytes(device_id)`), because the batches a task converts depend
on where it runs (see *Batches on another GPU* below):

```
slot = n × (w − ws) + cols × (n / 8 + 64)     // fixed-width rows of one window + a validity mask per column
     + 1.25 × n × (ws + str_cols)             // STRING chars: each column's width + 1, plus 25% slack
     + str_cols × (4 × (n + 1) + 64)          // per STRING column: int32 offsets and the chars minimum

estimate_task_bytes = 2 × (k − g) × slot                // two slots per run read through a window buffer
                    + 2 × (output_target_bytes + r × w) // accumulated rounds + the concatenated chunk
                    + 8 × r + (r / 2048 + 2) × (4 + 12 × k)  // gather map and tile co-ranks of one merge
                    + fallback bytes                    // batches that may be converted whole
                    + cross-GPU bytes                   // batches on another GPU than the task's

estimate_reader_state_bytes = c × (cols × 16 × (n + 2048)  // decode scratch per fetched column
                                   + str_cols × 2 MiB)     // offsets scratch per STRING column
```

`k` is the number of runs the task reads and `g` how many of them need no new window buffer: runs
whose remaining batches are all uncompressed GPU tables on the task's device (they are windowed in
place; a compressed batch on the GPU is read into a window buffer like a host or disk batch), less
one, and runs whose buffers the partition's kept merger already holds. `n` is `window_rows`, `r`
the rows of one round (`round_rows`), `w` the estimated row width of the fetched columns, `ws` the
part of it that belongs to STRING columns (offsets go to 8 bytes when the chars could pass 2 GiB),
`cols` the number of fetched columns and `str_cols` how many of them are STRING.

Once the pipeline has history, the reservation still stays at or above this working set
(`gpu_pipeline_task::get_estimated_reservation_size_info()`): the history of a merge pipeline
mixes tasks that reuse the windows of a kept merger with tasks that allocate them and with
one-shot partitions, so its estimate can fall below what a task's input knows it allocates.

**Runs sliced in place.** A run on the GPU when its task is planned stays in the repository, which
is spilled first, so it can be on another tier by the time the task locks it. The estimate
therefore keeps the window buffers of one such run as a spare. If more of them moved, the task
allocates their buffers beyond its reservation, which succeeds while the device has room. If it
runs out of memory instead, its first retry keeps its sizes and reserves for every run
(`windowed_merge_input::shrink_for_retry()` resets the in-place count; counted as a *recharge*,
not a shrink); only a further OOM halves the sizes. A batch is read-locked for as long as a task
reads it, so it cannot move during a round.

**Rounds and output.** A round emits at most `r = max(n, output_target_bytes / w)` rows, so one
round can fill the task's chunk; a round that a batch boundary of a run cuts short is followed by
another, so a task's output stays below `output_target_bytes + r × w`, and concatenating the
rounds doubles that for a moment. With rounds sized from the output, `r × w` is about the output
target, so this term reaches four times the target. The rounds of a task become one cuDF table,
so each round is also asked for no more rows than that table has left: 2^31 - 1 rows in all, one
less when a STRING column is fetched. A task whose rows are too narrow to reach the byte target
first ends at that row count, and the next task continues.

**Reader state and fallback.** `c` is the number of runs that hold a Simpatico-compressed batch:
a compressed run is read through one decode cursor per fetched column, which keeps its scratch
between refills. The dictionary keys a cursor also keeps depend on the data and are not
estimated. The fallback term adds, per run, its largest batch that may be converted whole: one
whose representation has no registered reader, whose compressed header says a fetched column
cannot be decoded by chunk, or that a tier move holds locked when the task is planned. A batch
that its reader refuses only at read time (see [Row-Range Readers](#row-range-readers)) is
converted too, but is not in the estimate. The term counts one batch per run. A converted batch
stays on the GPU until the task commits, so a task that finishes such a batch and converts the
next one of the same run holds both, and only one of them is in the estimate. A retry halves the
windows and the output target, not the size of a conversion.

**Batches on another GPU.** No row-range reader reads across devices: the GPU reader and the
reader of a compressed device batch both refuse a source on another GPU than the task's stream,
and the merger then converts the whole batch to the task's GPU. The size of that conversion is
the batch's, not the window's, so shrinking the windows does not lower it. The task input
therefore carries, per run and GPU, the largest GPU-tier batch the run has there
(`windowed_merge_input::set_gpu_batches()`), and the estimate for a device adds, per run, the
largest such batch on any other device. Without a device the estimate is the one of the GPU the
operator sent the task to.

The arithmetic saturates. `n` and `output_target_bytes` are the task's current values, so the
estimate drops after a shrink (below). See [Sort Merge](configuration.md#sort-merge) for how `n`,
the round rows and the output target are derived.

**Shrink for retry.** `windowed_merge_input` overrides `operator_data::shrink_for_retry()` (see
[Shrink Before Retry](#shrink-before-retry)). A task that left window buffers out of its estimate
for runs sliced in place answers its first OOM with the recharge above and returns `true`.
Otherwise each call halves `window_rows` down to 1024 rows and `output_target_bytes` down to
16 MiB, sizes the round again, and returns `false` once both are at their floors. From then on a
further OOM raises the retry reservation floor like any other task's. The shrunk sizes hold for
the later tasks of the same pass of the partition, which continue the task's merger; the next pass
starts from the derived sizes again.

**Window buffers outlive a task.** The partition keeps its merger between tasks, so the window
buffers of its non-GPU runs (two slots per such run) stay allocated on the GPU while no task of
the partition is in flight, outside any task reservation. The reader state of a run does not
outlive a task: it owns a share of the batch's backing store (the pinned payload of a compressed
host batch, a device blob, a small payload's device copy), which a downgrade of the run between
two tasks could not free while the merger held it. `windowed_merger::run()` drops every reader
state when it returns, and the first refill of the next task builds it again. The next task's
estimate does not count the buffers the kept merger already holds. They are freed when the partition finishes, when a task fails (an OOM retry starts from
empty windows), when the merger is rebuilt, and when the operator is finalized.

### Runs stay spillable

MERGE_SORT's input port asks for its runs to be left where they lie and spilled first:
`input_residency_policy()` returns
`{.materialize_inputs_on_gpu = false, .downgrade_priority = 100}` unless `sort_merge_mode` is
`one_shot` (see
[Input Residency and Downgrade Priority](#input-residency-and-downgrade-priority)).
`pipeline::make_spill_order` orders the downgrade sweep by that priority, so the port's
repository comes before the query's repositories of lower priority: sorted runs wait for a whole
merge and are read back by row range, so they are the cheapest batches of the query to spill. A
partition that takes the one-shot route in `auto` or `windowed` mode sets
`set_materialize_on_gpu(true)` on its own input.

The runs of a windowed partition stay in the operator's input repository for the whole merge:

- The task input carries batch ids and cursors. A `gpu_pipeline_task` subscribes the batches of
  a pipelineable input, and the repository sweep skips subscribed batches; a windowed task
  subscribes none, so its runs remain tier-1 downgrade candidates while tasks are queued and
  running.
- A batch is popped, and so freed, only when a task that read it to the end commits. The kept
  merger drops its reference to such a batch first (`rebase_consumed()`); it holds references to
  the unread batches between tasks, which does not stop them from being spilled.
- Intermediate runs written by a fan-in pass are added to the same repository and spill like the
  original runs.
- Final-pass output chunks go to the downstream repository, where they can be spilled while they
  wait for their consumer.

### Row-Range Readers

`sirius::row_range_reader_registry` is the process-wide accessor of cuCascade's
`row_range_reader_registry`, initialized with cuCascade's builtin readers and the Simpatico
compressed readers when the Sirius context is initialized. A reader appends rows
`[row_begin, row_begin + k)` of the requested columns of a batch to caller-owned device buffers,
without materializing the batch on the GPU. The reader contract is in
`cucascade/include/cucascade/data/row_range_read.hpp`.

| Representation | Reader |
|----------------|--------|
| `gpu_table_representation` | yes (the source must be on the device of the stream) |
| `host_data_representation` | yes |
| `disk_data_representation` | yes, through the source memory space's I/O backend |
| `host_data_packed_representation` | no |
| `compressed_device_representation`, `compressed_host_representation`, `compressed_disk_representation` (Simpatico) | yes, by decoding the 1024-row chunks that cover the rows (`src/compression/compressed_row_range_readers.hpp`); a projection or filtered view, a device batch without a table or on another GPU than the stream, or a column plan that is not chunk-decodable throws `row_range_unsupported_error` |

Readers serve fixed-width and STRING columns. EMPTY, LIST, STRUCT and DICTIONARY32 columns throw
`row_range_unsupported_error`. A batch with no reader, or whose reader throws that error, is
converted once to the GPU by the merge (the convert-once fallback).

**Per-refill locking and stream order.** The merger takes a read lock on a batch it reads through
a reader only for the duration of one refill (`cucascade::read_rows_into`). The registry orders
the task's stream after the batch's writer before the reader runs: it waits on the
representation's writer event, and synchronizes the source's device for a GPU-tier source that
has none. `read_rows_into` then records a reader event for a GPU or a HOST batch: a HOST read
leaves copies out of the batch's pinned blocks on the task's stream, and until they have run
`try_to_mutable()` refuses and `to_mutable()` waits, as for a GPU batch. Between refills the batch
is not locked and can be downgraded. Whatever tier the next refill's lock observes is the tier it reads: a different
representation resets the reader state, and a batch that has arrived as an uncompressed table in
the task's GPU memory space is windowed in place from then on, after
`gpu_table_representation::wait_for_writer(stream)` has ordered the task's stream after its
writer. A batch windowed in place stays read-locked until the task has finished it or returns,
and releasing the lock records a reader event on the task's stream, so the batch becomes spillable
again at the task boundary at the latest.

A coalescing ORDER_BY that holds its producer back sets downgrade priority -50 on its input port
and leaves materialization on: a sort task reads its whole group back, so unsorted input is
spilled after every input at the default priority. The hold-back bounds that input before it has
to be spilled: the producer gets no further task once the unsorted input waiting reaches
`sort_run_limits::max_backlog_bytes`, twice what the sorts running at once on every GPU may hold
as input (see [Input backlog](task-creator.md#input-backlog) and
[ORDER_BY](operators.md#sirius_physical_order--order_by)). SORT_SAMPLE bounds the sorted runs
waiting to be partitioned the same way and sets no priority.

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

### Exclusion

The history assumes a task's peak scales with the size of its input. A task for which that does not hold stays out of it: its input returns true from `operator_data::exclude_from_memory_history()`. Such a task is sized by its operators' `no_history_peak_memory_estimate()` each time it runs, its peak is recorded with `peak_eligible = false` and so is left out of later estimates, and a failed attempt records nothing (the retry floor still raises the next reservation). Its output still counts in the pipeline's totals. SORT_SAMPLE's boundary task is the one user: it holds the key rows of the whole input on the GPU while its input is one batch.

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
   enqueue. If one of these waits fails, completion is unconfirmed: the task retains those owners
   instead of destroying them (see
   [GPU completion and shutdown](query-lifecycle.md#gpu-completion-and-shutdown)).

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
| `src/memory/held_gpu_memory.hpp` | Scopes for GPU memory an operator holds across tasks |
| `src/pipeline/pipeline_memory_history.hpp` | Per-pipeline memory consumption history |
| `src/op/merge/merge_config.cpp` | Windowed merge sizing, `estimate_task_bytes()` |
| `src/data/sirius_row_range_reader_registry.hpp` | Row-range reader registry accessor |
