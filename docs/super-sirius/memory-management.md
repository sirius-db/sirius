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
| `reservation_limit_fraction` | 0.9 | 0.9 | Max fraction reservable |
| `downgrade_trigger_fraction` | 1.0 | 0.8 | When to start downgrading |
| `downgrade_stop_fraction` | 0.7 | 0.7 | When to stop downgrading |

## cuCascade Integration

**File:** `src/include/memory/sirius_memory_reservation_manager.hpp`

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
reservation_limit_fraction = 0.9;
downgrade_trigger_fraction = 1.0;
downgrade_stop_fraction = 0.7;
```

**Host Memory Space:**
```cpp
numa_id;                        // NUMA node affinity
reservation_limit_fraction = 0.9;
downgrade_trigger_fraction = 0.8;
downgrade_stop_fraction = 0.7;
block_size = 64MB;              // cuCascade block size
pool_size = 1024;               // blocks per pool
```

**Disk Memory Space:**
```cpp
disk_id;
mount_paths;                    // directories for spill files
memory_capacity = 1TB;          // total spill capacity
```

## Memory Reservations

Pipeline tasks acquire memory reservations before execution to prevent GPU OOM:

1. GPU executor's `manager_loop()` calls `memory_space.make_reservation(estimated_size)`
2. The reservation is attached to the task's local state via `set_reservation()`
3. During execution, operators allocate within the reservation
4. Reservations are released when the task completes

### `reservation_aware_resource_adaptor`

Wraps RMM device memory resource. On each allocation:
- Checks if the reservation has sufficient capacity
- If exhausted → fails gracefully, triggering `oom_reschedule_exception`
- Enables predictable memory usage per task

## Downgrade Executor

**File:** `src/include/downgrade/downgrade_executor.hpp`, `src/downgrade/downgrade_executor.cpp`

One `downgrade_executor` per memory space monitors pressure and moves data to lower tiers.

### Thread Model

- **Processing thread**: dequeues `downgrade_request` objects sequentially from an `interruptible_mpmc` queue
- **Monitor thread** (if `monitor_period > 0`): each cycle, if the memory space reports `should_downgrade_memory()`, it applies a **stateless viability gate** (`has_viable_downgrade_target()`) before enqueuing. A request is only fired when a lower tier could plausibly accept the data:
  - A configured DISK tier is always a viable target.
  - Without DISK, only a GPU source has a lower tier (HOST). Viability is confirmed by probing each HOST space with a chunk-sized `make_reservation_or_null` (released immediately) — the ground truth for whether downgraded data can actually land, since HOST capacity reflects both live reservations and already-stored downgraded data.
  - If no target is viable (e.g. idle GPU batches whose only lower tier is a full HOST with no DISK configured), the monitor **backs off** for that cycle without enqueuing, warning once per stall episode. The gate is re-evaluated every cycle with no latched state, so the monitor resumes automatically the instant HOST frees space or GPU pressure drops.
- **Worker thread pool** (`exec::bounded_thread_pool`): executes actual data movement concurrently

The monitor is not on the correctness-critical path: the pipeline executor drives downgrade on demand via `request_downgrade()` independently, so monitor back-off can never wedge a query. Monitor-issued requests are fire-and-forget.

### Downgrade Request Pattern

The downgrade executor uses a request-based model with tiered candidate fetching:

1. Caller invokes `request_downgrade(predicate)` which constructs a `downgrade_request` and pushes it onto the MPMC queue. Returns `std::future<size_t>`.
2. The processing thread dequeues requests **sequentially** (to avoid contention between concurrent requests competing for the same batches).
3. For each request, the processing loop fetches candidates lazily in tiered order:
   - **Tier 1 (data repositories):** Creates a `convertible_data_batch_provider` per repository and fetches idle GPU-resident batches one at a time
   - **Tier 2 (task_scheduler queue):** Creates a `convertible_gpu_pipeline_task_provider` to extract tasks with convertible data batches from the pipeline-level task queue
4. Each candidate is dispatched to the `bounded_thread_pool` and converted via `convertible_data::convert()`. After each conversion, the `predicate` is evaluated. If it returns `true`, no new candidates are dispatched (in-flight conversions finish naturally). The promise resolves with total bytes freed.

**Pipeline integration:** When `gpu_pipeline_executor` gets a partial memory reservation (shortfall), it issues a single `request_downgrade(predicate)` where the predicate attempts `make_reservation_or_null(bytes_needed)`. The downgrade stops as soon as the reservation succeeds -- single request, no over-freeing.

### Candidate Selection Strategy

Candidates are fetched lazily via `convertible_data_provider` implementations:

1. **Data repositories** are iterated in repository manager order. Within each repository, `convertible_data_batch_provider` iterates partitions back-to-front, then batches back-to-front, filtering for idle batches in the source memory space.
2. **Pipeline task queue** is inspected via `convertible_gpu_pipeline_task_provider`, which uses `mutable_pop_if` to temporarily extract tasks with matching data batches. Tasks are returned to the queue via RAII on all code paths.

Candidates are converted individually via `convertible_data::convert()`, which handles state locking, memory reservation, tier conversion, and failure rollback atomically.

## Memory Consumption History

**File:** `src/include/pipeline/pipeline_memory_history.hpp`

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

`gpu_pipeline_task::get_estimated_reservation_size_info(target_space)` uses `estimate_peak_memory()` for the reservation, adding `_bytes_to_materialize_input` — the bytes needed to materialize inputs into the task's target memory space (HOST/disk upgrades plus cross-GPU clones) — and subtracting it from recorded peak to keep operator history clean of materialization overhead. Materialization allocations are charged to the task's reservation through the default per-thread allocation tracking; with the non-default `track_per_stream_reservation: true`, converter allocations made on internal pool streams bypass the task's reservation and are only checked against space capacity.

## Memory Pool Defragmentation

**File:** `src/include/memory/defragmenter_oom_policy.hpp`, `src/memory/defragmenter_oom_policy.cpp`

`defragmenter_oom_policy` implements `cucascade::memory::oom_handling_policy`:

On allocation failure:
1. Check CUDA pool fragmentation via `cudaMemPoolGetAttribute()` (reserved vs. used)
2. If `reserved > used + (10× requested bytes)`: pool is fragmented
3. Trim pool with `cudaMemPoolTrimTo()` to release free blocks to driver
4. Retry allocation
5. If still fails: rethrow original exception

## Pinned Host Memory

**File:** referenced in `src/include/sirius_context.hpp`

`small_pinned_host_memory_resource` provides fast host memory allocation:

- Fixed-size block pools: 64MB blocks, 1024 blocks per pool
- Automatic NUMA node affinity
- Used for GPU↔CPU transfers and scan caching
- Configured via `sirius.yaml` (see [Configuration](configuration.md))

## PARTITION_COALESCE memory

These rules apply only to a PARTITION side frozen to `partition_execution_mode::COALESCE`. That
needs `enable_partition_coalesce` (default OFF) and hash routing into a non-concat_all CONCAT. See
[Operators](operators.md#execution-mode-regular-vs-partition_coalesce). `REGULAR` sides follow the rest of this page.

### Group bound

The group target is the following CONCAT's `get_concat_batch_bytes()`, which comes from
`operator_params::concat_batch_bytes`. It is read once at the freeze point, so PARTITION and CONCAT
share one value, and the same value is CONCAT's sized-batch forwarding threshold. The live limit,
`get_coalesce_group_limit_bytes()`, starts at the target and only ever shrinks. A group of at most
the target bounds the extra memory a COALESCE task needs. A group is also bounded by
Σ rows ≤ `cudf::size_type` max and by a single memory space (tier + device). A batch at or above the
target is claimed alone.

Because a group holds at most one target of input and is split n ways, with uniformly distributed
keys each of the n output batches is only about target/n bytes. Those outputs are below CONCAT's
sized-batch threshold, so CONCAT still concatenates them. Sized-batch forwarding (and the copy it
saves) therefore mainly applies to skewed or otherwise large destinations, and to inputs that are
already sized batches.

### Reservation estimate

`no_history_peak_memory_estimate` estimates only the allocations beyond the resident inputs. The
task reservation already adds `bytes_to_materialize_input` on top.

| Mode | Estimate (`bytes` = group input) |
|---|---|
| REGULAR | 0 if n = 1, else `2×bytes` |
| COALESCE | `2×bytes`: the reordered tables (≈ bytes, plus cast keys) plus the outputs (≈ bytes) |

The estimate is conservative, because the reordered side shrinks column by column while the outputs
grow. A side keeps one mode for the whole query, and the COALESCE ratio matches REGULAR's, so the
per-pipeline [memory history](#memory-consumption-history) stays coherent.

### Early release of private columns

`gpu_partition_impl::hash_partition_coalesce` owns its reordered (hash-partitioned) copy of each
input. Once all n destinations have copied or concatenated column *c*, it resets the k reordered
*c*-columns, without a `stream.synchronize()`. This is safe because GPU-tier deallocation is
stream-ordered. The cuCascade `reservation_aware_resource_adaptor` passes the free straight through
to `rmm::mr::cuda_async_memory_resource`, which calls `cudaFreeAsync` on the task stream. The block
cannot be reused by another stream until that stream's earlier kernels are done. The precondition
is that the reordered columns are only read on the task stream. If a custom GPU memory resource
that is not stream-ordered is ever configured, this needs rechecking. The byte accounting is
decremented at host time, so the budget can run ahead of the pool. At worst that is an OOM, which
goes to the normal OOM path, not a corruption.

Peak above the resident inputs is roughly the shrinking reordered columns plus the growing outputs
plus workspace. One dominant column limits the saving.

### OOM: halve the limit, keep the mode

When a COALESCE `execute` catches `rmm::out_of_memory`, it:

1. halves `_coalesce_group_limit_bytes` with an atomic CAS loop (floor 1 byte, so a single batch is
   always claimable);
2. increments `oom_shrinks` in `get_coalesce_stats()`;
3. rethrows.

The existing reschedule path then retries the **same** input with a history-raised reservation,
which may trigger downgrade or spill. Later claims form smaller groups. The frozen
`partition_execution_mode` never changes.

### Inputs are immutable

Coalescing never moves from, mutates or frees storage owned by an input `data_batch`. Inputs are
`read_only_data_batch` views, every output is a new task-owned batch, and the early release only
touches PARTITION's private reordered columns. Inputs therefore stay valid for observers, spilling
and retries.

## Key Files

| File | Purpose |
|------|---------|
| `src/include/memory/sirius_memory_reservation_manager.hpp` | Memory manager, tier configuration |
| `src/include/downgrade/downgrade_executor.hpp` | Downgrade executor interface |
| `src/downgrade/downgrade_executor.cpp` | Processing loop, tiered candidate fetching |
| `src/include/memory/defragmenter_oom_policy.hpp` | Pool defragmentation policy |
| `src/memory/defragmenter_oom_policy.cpp` | Fragmentation detection and trimming |
| `src/include/pipeline/pipeline_memory_history.hpp` | Per-pipeline memory consumption history |
