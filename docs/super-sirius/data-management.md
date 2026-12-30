# Data Management

This document covers data batches, data repositories, ports, barrier semantics, and data format conversion.

## Data Batch Lifecycle

A data batch flows through the system in these stages:

```
1. Scan Phase:     scan_task creates data_batch (idle) with host/parquet representation
2. Repository:     idle batch stored in shared_data_repository
3. Consumption:    task_creator calls pop_next_data_batch(); batch is still idle
4. Preparation:    prepare_for_processing() acquires read_only_data_batch handles,
                   converting to GPU memory space if needed (lock_and_prepare_batch)
5. Execution:      GPU task reads data through read_only_data_batch accessors
6. Output:         operators produce new idle batches, pushed to downstream repositories
7. Downgrade:      if GPU memory pressure, downgrade executor upgrades to mutable,
                   converts representation to HOST, releases back to idle
8. Cleanup:        batch destroyed when shared_ptr ref count reaches zero
```

### Owned vs. view-backed GPU batches

A `gpu_table_representation` holds its data in one of two forms:

- **Owned** — a `std::unique_ptr<cudf::table>`. Built via `sirius::make_data_batch(table, space, stream)`. This is the common case (operators that allocate new output columns).
- **View-backed (`owning_table_view`)** — a non-owning `cudf::table_view` plus a type-erased (`std::any`) *owner* that keeps the viewed device memory alive. Built via `sirius::make_data_batch_from_view(view, owner, alloc_size, space, stream)`. Used to expose existing columns without copying.

The owner can be any copy-constructible object that keeps the memory alive — e.g. a `read_only_data_batch` lock on a source batch (so the source stays alive and read-only-pinned for the view's lifetime), a `shared_ptr<cudf::table>`, or a composite of both. Producers of view-backed batches include the pinned-table scan path and the PROJECTION operator's zero-copy passthrough paths (see [operators](operators.md)). Downstream code is agnostic: `get_table_view()` works for both forms, and `release_table()` materializes a view-backed batch into an owned table on demand.

### Batch State Machine

Each `data_batch` (from cuCascade) uses a 3-class reader-writer locking model. Data is only
accessible through RAII accessor objects — the idle `shared_ptr<data_batch>` grants no data access.

```
idle ←→ read_only      (shared lock; multiple concurrent readers)
idle ←→ mutable_locked (exclusive lock; one writer, no readers)
read_only ←→ mutable_locked (upgrade/downgrade)
```

- **`idle`**: No active locks. Available for locking, cloning, or tier movement.
- **`read_only`**: One or more `read_only_data_batch` shared locks active. Concurrent reads allowed.
- **`mutable_locked`**: One `mutable_data_batch` exclusive lock active. Data can be read and mutated.

Key methods on `data_batch`:
- `batch->to_read_only()` — blocking shared lock → `read_only_data_batch`
- `batch->to_mutable()` — blocking exclusive lock → `mutable_data_batch`
- `batch->try_to_read_only()` / `try_to_mutable()` — non-blocking variants returning `std::optional`
- `data_batch::to_idle(std::move(accessor))` — release lock, return `shared_ptr<data_batch>`
- `data_batch::readonly_to_mutable(std::move(ro))` — upgrade shared → exclusive
- `data_batch::mutable_to_readonly(std::move(mut))` — downgrade exclusive → shared

### Batch properties

With `enable_batch_properties` (off by default), a batch can carry what is known about its rows
in cuCascade's `data_batch` properties slot: a `sirius::data::batch_properties`
(`src/data/batch_properties.hpp`). It is given when the batch is made (`make_data_batch`) and read
with `properties_of` or `ordering_of`. It survives spilling and clones, since it belongs to the
batch rather than to a representation.

| Field | Claim |
|---|---|
| `keys` | The rows are sorted ascending on these columns. The leading key is null-free, fixed-width and not floating-point. |
| `leading_unique` | No two rows share a leading key value. |
| `stream_bounds` | Bounds on the leading key over every batch of the stream, such as a whole pinned table. |
| `determined` | Columns whose value is a function of the leading key across the stream. |
| `column_bounds` | Bounds on each integer, `DATE`, timestamp or `DECIMAL` column's non-NULL values (unscaled for decimals). They need not be tight. |

Every claim is about the rows the batch holds, by column position. An operator that keeps all or
some of a batch's rows keeps what still holds and drops the rest:

- **Sources.** A pinned table gives its pin's order proof and zone maps. A Parquet scan takes
  column bounds from its files' footers (`plan_scan_column_bounds`). For a join or group key on
  which its row groups are clustered (`plan_scan_key_orders`), it checks each batch on the GPU and
  stamps the order only when the batch is sorted. It claims the files in key order, so batches of
  several files stay sorted. Only columns the scan returns as the files store them qualify: not a
  Hive partition column, and nothing of a scan that merges or remaps the files' columns
  (`union_by_name`, an explicit `schema`, `FIELD_ID`).
- **Carriers.** `FILTER` and `PROJECTION` keep the claims on the columns they keep
  (`remap_properties`). `PARTITION` keeps the bounds, and keeps the order only for a stable
  partition. The probe side of a hash join keeps its bounds, and its order for a distinct hash
  join. A group-by output is ordered and unique on its keys when it took the sorted path.
- **Users.** The sorted group-by skips its per-batch order check. The merge of grouped partials
  regroups only the keys where partials meet. A partition that feeds that merge routes by key
  range. A `SUM` or `AVG` with no plan-time bound takes the batch's bounds instead of measuring
  them.

`batch_properties_verify` checks, on the GPU, every claim an operator relies on, and fails the
query with the operator's name when one is wrong (`verify_properties`). It is meant for tests.

## Data Repositories

Data repositories are thread-safe containers managed by a `shared_data_repository_manager`:

- Keyed by `(operator_id, port_id)` pairs — unique *within one query*, not across queries
- Support partitioned storage (multiple partitions per repository)
- Provide `add_data_batch()` for producers and `pop_next_data_batch()` for consumers (non-blocking; returns `nullptr` if empty)
- Track total size and per-partition sizes
- Registered in the query's `shared_data_repository_manager` for downgrade candidate selection; the `data_repository_manager_registry` also holds the query's spill order, which orders that selection (see [Memory Management](memory-management.md#candidate-selection-strategy))

### Logical batch positions

A repository has a uniform batch mode (`UNKNOWN`, `UNORDERED`, or `ORDERED`). The first
successful insertion establishes the mode, and draining does not reset it. Positioned and
unpositioned insertion cannot be mixed. Positions are unique among resident entries within a
partition and may have gaps. They are logical sequence numbers, independent of batch IDs,
physical arrival order, and the repository partition index.

Plain `get_`/`pop_` methods return only the batch pointer and intentionally discard position metadata.
Their `_with_position` variants return the batch and its optional position; order-preserving
consumers use those variants. FIFO pops still use arrival order.
`get_positions()` is only a complete input snapshot after **all
producers have finished**, and consumers must coordinate to avoid invalidating that snapshot.

`pipelineable_operator_data::get_position()` describes the logical destination of a unit of
work. A multi-batch merge input can carry one destination position. Positioned publication
requires one output batch; publishing several batches at the same position is an error.
`partitioned_operator_data` and late-materialization replacement inputs retain this metadata.
Operators that reorder rows or combine unrelated sequences explicitly discard it.

### Query-scoped repository managers

**Files:** `src/data/data_repository_manager_registry.hpp`, `src/query_id.hpp`

Each in-flight query owns its own `shared_data_repository_manager`. The `sirius::data::data_repository_manager_registry` (held by `SiriusContext`) maps `query_id_t` → `shared_ptr<shared_data_repository_manager>`; managers are held by `shared_ptr` because a downgrade worker may still be sweeping a manager when its query ends. The registry exposes `get_all()` (a snapshot) for downgrade candidate selection, and the downgrade executor takes the registry — not a single manager — so it can sweep every active query.

`query_id_t` is a strongly-typed id minted when the shared execution window opens for a native or DuckDB caller. It drives repository ownership and cleanup scope, scheduling priority (`query_priority_bits`), and log correlation. Operator ids are assigned per plan by `pipeline::assign_operator_ids`, which combined with the per-query manager makes `(operator_id, port_id)` collisions across concurrent queries impossible.

## Port System

**File:** `src/op/sirius_physical_operator.hpp`

Ports connect pipelines by routing data from one operator's output to another's input:

```cpp
struct port {
    MemoryBarrierType type;                    // PIPELINE, PARTIAL, or FULL
    cucascade::shared_data_repository* repo;   // holds queued data_batch objects
    shared_ptr<sirius_pipeline> src_pipeline;  // pipeline producing data
    shared_ptr<sirius_pipeline> dest_pipeline; // pipeline consuming data
};
```

### Barrier Semantics

| Barrier | Behavior | When Used |
|---------|----------|-----------|
| `FULL` | Downstream waits until upstream pipeline is **completely finished** before consuming any data | Hash join build side — entire hash table must be built before probing |
| `PARTIAL` | Downstream can consume data **incrementally** as it arrives, but respects pipeline boundaries | CONCAT after PARTITION in streaming joins (INNER); HASH_GROUP_BY into its fanout PARTITION, when that partition has runtime size estimation enabled |
| `PIPELINE` | No synchronization — data flows **immediately** | Within a single pipeline |

### Runtime data size estimation

`estimate_port_total_input_bytes(op, port_id)` projects how many bytes will *ultimately* arrive at
an input port by chaining measured upstream pipeline ratios.

With estimation enabled, a grouped aggregation's `PARTITION` uses a `PARTIAL` ingress and fixes its
partition count from the projected total. The disabled path and the
`PARTITION → MERGE_GROUP_BY` edge remain `FULL`.

See [Data Size Estimation](data-size-estimation.md) for the full design.

### `push_data_batch()`

When a sink's `sink()` method produces output batches, the default implementation pushes each batch to downstream operators:

```cpp
for (auto& batch : output_batches) {
    for (auto& [next_op, port_id] : next_port_after_sink) {
        next_op->push_data_batch(port_id, batch);
    }
}
```

`push_data_batch()` calls the receiving operator's `on_input_batch_pushed(port_id, batch)` hook inside the pushing task, before the batch becomes poppable. The hook must not block or touch device memory. The default does nothing; the build PARTITION of a join that accumulates dynamic filters records each arrival in its `build_arrival_ledger` (see [Dynamic Filters](dynamic-filters.md#multi-partition-build-accumulation)).

`next_port_after_sink` is configured when repository wiring is materialized: the pipeline converter emits pure-data `repository_wiring` descriptors at plan time, and `pipeline::materialize_repository_wiring(wirings, *repo_manager)` creates the repositories and calls `source_op->add_next_port_after_sink({next_op, port_id})` at query setup (see [Multi-GPU Architecture](multi-gpu-architecture.md) for the two-phase split).

### Port Names

Operators access their ports by string name:
- `"default"` — primary input (most operators)
- `"build"` — build-side input (hash join only)

## Operator Data Containers

### `operator_data`

Minimal empty base class. Provides a generic extension point for any type of operator data — signaling objects, metadata-only data, or non-batch representations can derive from `operator_data` without being forced into the batch model.

### `input_free_operator_data`

Used by GPU_VALUES and zero-input ungrouped aggregate finalization. It owns no batches and captures the reserved GPU memory space during `prepare_for_processing()`. Its estimated byte basis accounts for output allocation. An empty relation may finish with zero batches; operators that must produce an empty-input result schedule work explicitly. There is no universal requirement for an operator to emit a batch.

### `pipelineable_operator_data`

Extends `operator_data` with batch-based data flow. Holds the batches and, once prepared, read locks on them:
- `_data_batches` — `std::vector<shared_ptr<data_batch>>`, always present
- `_read_only_data_batches` — optional `std::vector<read_only_data_batch>` (shared-locked accessors)

Invariant: once prepared, `_data_batches[i]` is the batch behind accessor `_read_only_data_batches[i]`.

Key methods:
- `get_data_batches()` — returns `_data_batches`.
- `read_only_batch_view(transient)` borrows the prepared read handles. For unprepared input, it stores temporary locks in the caller's empty vector. Keep the locks alive while using the view.
- `get_read_only_batches()` returns owning handles. Copying a handle acquires another shared lock, so use the view when the calling thread already holds the lock.
- `prepare_for_processing(memory_space*, stream)` — **void**, throws on failure. Calls `lock_and_prepare_batch()` for each batch (clones/converts to the target memory space if needed, then acquires a shared lock) and stores the locks in `_read_only_data_batches`. A cross-GPU clone replaces `_data_batches[i]` in place, and the original ID is recorded in `_replaced_batch_ids`. Called by the GPU pipeline executor before `execute()`.
- `remove_read_only_lock()` — drops `_read_only_data_batches`; `_data_batches` keeps the data alive.
- `original_batch_ids()` — the IDs of the non-null input batches in input order, as constructed. Preparation may replace a batch with a cross-GPU clone that has a new ID, and a retry reuses the same object, so these IDs identify the logical inputs across both (used by multi-partition dynamic filters). Only a replacement records an ID; other batches answer with their current ID.
- A certified dynamic-filter input may spill and re-upgrade before contribution. Only its original ID, exact row count, and active key types must match; payload child layouts may change during conversion.
- Created by `get_next_task_input_data()` from port pops.
- Passed through the operator chain during `execute()`.

### `partitioned_operator_data`

Extends `pipelineable_operator_data` with a partition index (`get_partition_idx()`). Used by partition-aware operators (CONCAT, HASH_JOIN, MERGE_GROUP_BY, DENSE_COUNT_JOIN) to track which partition the data belongs to. Constructing it with an index takes the exchange's `partition_placement`, and a partition pinned to a GPU becomes the data's preferred device, so the task creator runs every task of a partition on one GPU. Data with no index carries no preference and is placed by locality.

### Class Hierarchy

```
operator_data                       (empty generic base)
  ├── input_free_operator_data       (reservation space, no batches)
  └── pipelineable_operator_data    (batch vector + data flow methods)
       └── partitioned_operator_data (adds partition_idx)
```

## Data Format Conversion

### `converter_registry`

**File:** `src/data/sirius_converter_registry.hpp`

Global singleton for converting between data representations:
- Registers builtin cuCascade converters, Sirius's compression converters and the chunked spill converters
- Thread-safe initialization via mutex
- Used by:
  - Downgrade tasks: GPU representation → HOST representation
  - GPU pipeline tasks: HOST representation → GPU representation (`lock_and_prepare_batch`)

### Conversion Examples

| From | To | When |
|------|----|------|
| `host_data_representation` | GPU `cudf::table` | GPU task input preparation |
| GPU `cudf::table` | `host_data_representation` | Downgrade executor |

## Key Files

| File | Purpose |
|------|---------|
| `src/op/sirius_physical_operator.hpp` | Port struct, barrier types, push_data_batch, source-total hooks |
| `src/op/sirius_physical_operator.cpp` | Default sink/push implementation |
| `src/pipeline/data_size_estimator.hpp` | Runtime projection of total bytes arriving at a port |
| `src/pipeline/pipeline_memory_history.hpp` | Per-pipeline task history; peak-memory estimate and output/input ratio |
| `src/data/sirius_converter_registry.hpp` | Format conversion registry |
| `src/memory/multiple_blocks_allocation_accessor.hpp` | Multi-block allocation cursor |
