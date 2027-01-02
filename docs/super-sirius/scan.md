#Scan Subsystem

This document covers the scan subsystem end-to-end: how data enters Super Sirius from storage through the unified GPU scan operator and its per-format `gpu_ingestible` sources, the scan manager that produces and balances scan splits, pinned-table caching, GPU decode of DuckDB-native storage, and the cuCascade IO layer underneath.

## Overview

The GPU scan path is a single unified source operator, `sirius_gpu_scan_operator` (physical type `GPU_SCAN`). It carries no format-specific code: it pulls pre-built splits off a `split_connector` and delegates per-split materialization to an installed **`gpu_ingestible`**. One `gpu_ingestible` implementation exists per source format:

| Format | Ingestible | Per-table bind data | Source |
|--------|-----------|---------------------|--------|
| Parquet (local or object-store) | `parquet_gpu_ingestible` | `parquet_ingestible_table_info` | `cudf::io::read_parquet` over row-group slices |
| DuckDB-native `.duckdb` tables | `duckdb_native_gpu_ingestible` | `duckdb_native_ingestible_table_info` | GPU decode of per-row-group storage segments |

The physical plan generator rewrites a supported `TABLE_SCAN` into a `GPU_SCAN` source (`certify_table_scan`): it lowers the bind data into the appropriate `ingestible_table_info`, calls the free `make_ingestible(...)` factory to build the `gpu_ingestible`, constructs the operator carrying it, and replaces the `TABLE_SCAN` in the plan tree, so the scan stays the source of its pipeline. When a dynamic-filter channel is wired to the scan, a `DYNAMIC_FILTER` operator sits directly above it (see [Dynamic Filters](dynamic-filters.md)). No separate metadata pipeline is created.

A caller without a DuckDB binding builds the same Parquet source from an owned description: `planner::make_bound_parquet_scan` takes the files, their byte ranges, the declared columns and the output order, and returns the `GPU_SCAN` leaf. See [Bound Parquet scan](#bound-parquet-scan).

A [Lake Scan Request](lake-scan.md) records a host's selection for a snapshot. Its builder
returns an internal declaration, not a scan operator. `lake::declare_scans` installs a batch
on one connection. On that connection `sirius_lake_scan(BIGINT)` reads an installed ID:
the planner lowers it to a local Parquet `GPU_SCAN`, or to typed empty `GPU_VALUES` if the
request has no files. Neither path uses pinned rows or permits CPU replay.

Before a query runs, `sirius_scan_manager::prepare_for_query` walks the plan's `GPU_SCAN` operators. For each it either (a) matches a pinned-table cache entry and serves the scan from cached batches, or (b) builds a `split_provider` over the operator's ingestible. Scan workers prepare metadata while `preparation_coordinator` coalesces ready inputs, balances each batch onto a GPU, and publishes splits to each operator's `split_connector`.

Data reaches the GPU through cuCascade's IO layer (`cucascade::io::ioctx` / `cucascade::io::datasource`, with the pinned-memory `fs_cache` under `cache.mode: cucs`) — see [IO Layer (cuCascade io)](#io-layer-cucascade-io). The scan path consumes that layer: each split carries prefetch hints, and the read for a split goes through the `ioctx` its backend resolves to. The target device travels with the request.

## Scan contracts

Before transparent GPU execution, Sirius checks that its scans read the same bound inputs as DuckDB's original plan. Each fresh split is checked against the scan consuming it. Native scans hold checkpoint protection until cleanup, and CPU fallback requires permitted sources and successful cleanup.

See [Scan Contracts](scan-contracts-design.md) for the checks, fallback rules, and limitations.

## Scan Operator

### `sirius_gpu_scan_operator` — `GPU_SCAN`
**File:** `src/op/scan/sirius_gpu_scan_operator.hpp`, `src/op/scan/sirius_gpu_scan_operator.cpp`

The single GPU scan source operator. It owns:

- a `std::shared_ptr<gpu_ingestible>` — the installed per-format source, built by the physical plan generator and parked on the operator;
- a `std::shared_ptr<split_connector>` — the blocking queue the scan manager pushes splits into.

        **Source interface.*
      *As a pipeline source the operator exposes `get_next_task_hint()` / `all_ports_empty()` (
  both keyed off `split_connector::is_closed()`)and `get_next_task_input_data()`,
  which blocks inside `split_connector::get_next_split()` until a split arrives
    or the connector is closed and drained.Each pulled split is a `scan_operator_input`; on dequeue the operator issues an immediate prefetch hint for the split's byte ranges.

**Execution.** `execute(input_data, stream)` runs one split:

1. `gpu_ingestible::materialize_table(split, stream)` produces a `filtered_table` — the materialized `cudf::table` (wrapped in an `owning_table_view`), the retained legacy `filter_state`, and an optional execution record. Migrated Parquet/Iceberg producers report completed work in that record.
2. A legacy `ROW_FILTERED_AND_PROJECTED` result is released directly. Migrated results pass through `gpu_ingestible::post_filter_and_project(...)`, which validates the record and executes only pending work, including skipping assembly when already complete. The internal resident Parquet checkpoint can instead combine the residual with membership masks before one projected gather; its placement flag is true by default (see [Dynamic Filters](dynamic-filters.md#resident-parquet-checkpoint)).
3. If the plan carries a compressed-materialization physical sidecar, exact runtime bounds verify wider-to-narrower casts for columns containing non-null values before the table is normalized to that complete physical schema. Such a sidecar exists only for scans the pinned cache serves with pin-time-narrowed columns (the plan-time residency gate), or for fresh Parquet and DuckDB-native scans whose VARCHAR outputs are [dictionary carriers](optimizations.md#dictionary-carrier); other fresh unpinned scans carry no sidecar and skip normalization entirely. A dictionary carrier the source returned as strings (a filtered Parquet read, a non-`DICT_FSST` native segment) passes as the carrier's STRING form, and a carrier whose keys exceed the 512 KiB cap is decoded. A resident cached input without an override is restored to the native schema when its stored numeric carrier is narrow. Fresh feature-off scans retain their existing natural shape and types. See [Compressed Materialization](compressed-materialization.md) for the narrowing/restoration rules and [Compressed Pinning](compressed-pinning.md) for Simpatico-compressed pinned chunks.
4. The result is wrapped in a `data_batch` tagged with the split's target `memory_space` and returned as a `pipelineable_operator_data` for the downstream pipeline.

The operator handles two split shapes transparently, both delivered as `scan_operator_input`: a **fresh read** (the input carries a `scan_info`, materialized via the ingestible) and a **pinned-cache hit** (the input carries a resident `data_batch`, filtered when required and normalized to the planned carrier schema). The operator never sees the source format directly.

Before execution, a resident split is converted or decompressed to a plain GPU table when necessary. An unmasked split with no filtering ahead of it — unfiltered, or decode-row-filtered by the pushdown decode — may detach that per-query table: a split needing no carrier cast transfers it directly to the output, while a carrier-casting split keeps the wrapper as the retained source of a transactional steal in which execute builds every replacement column before committing the take, so an OOM mid-cast leaves the split rematerializable. Because the transactional steal bypasses `post_filter_and_project`, a decode-row-filtered split takes it only when the planned column layout says its output is a leading identity (no partition synthesis or output reordering) and the decoded batch is exactly the output width. A compressed pin's filtered decode reaches that width by omitting slots marked filter-only after it has applied the whole filter. A width match alone cannot prove the layout, since filter-only slots can offset synthesized output columns. Masked or still-to-be-filtered splits retain the wrapper view, which preserves the source for copy-based filtering.

`no_history_peak_memory_estimate()` uses the larger of stored and working-set bytes for resident inputs that need no carrier conversion. For a known conversion it adds the exact destination bytes to the working set. The named maximum carrier expansion (8) is used only when a converting destination cannot be sized. A resident input with a physical sidecar but no reported conversion reserves the working set plus stored bytes as a source-bounded floor. For fresh reads the estimate remains 8 times the projected-column estimate plus decoded filter-only column buffers. The projected-column estimate remains the execution-history basis, and history-based reservations are clamped to the known decoded column-buffer footprint. A resident split that can reach the resident Parquet checkpoint (`scan_operator_input::cached_checkpoint_possible`) reports a working set of twice its batch bytes, for the membership masks and one gather, whether or not decompression pushdown is enabled, unless its decode is forecast to compact. The splits of other ingestibles never reach it and keep their estimate; a split whose table a transfer will take may also report twice its batch bytes, because the estimate runs before `prepare_for_processing` (see [Memory Management](memory-management.md#integration)).

> `sirius_physical_table_scan` (`TABLE_SCAN`) remains only as the plan-time carrier that `certify_table_scan` replaces; the read path for parquet and DuckDB-native tables runs entirely through `GPU_SCAN`.

## gpu_ingestible

**Files:** `src/op/scan/gpu_ingestible.hpp`, `gpu_ingestible_types.hpp`, `src/op/scan/gpu_ingestible.cpp`;
implementations `parquet_gpu_ingestible.cpp`, `duckdb_native_gpu_ingestible.cpp`
                                                  .

`gpu_ingestible` is the abstract source of cuDF tables — one implementation per data format.It is**
                                                    composed twice** : by the `split_provider` (
                                                                         metadata - side,
                                                                         to enumerate work) and
                                                by the `sirius_gpu_scan_operator` (
                                                  execution - side, to materialize each split)
                                                      .It inherits `enable_shared_from_this` so the
                                                    provider can borrow it non
                                                    - owningly while the operator holds the single
                                                      owning `shared_ptr`.

                                                      ## #Interface

| Method | Role |
|--------|------|
| `has_processed_all_metadata()` | Thread-safe snapshot: is all metadata enumerated? Typically an atomic cursor vs. a precomputed total. |
| `make_preparation_sources(resolve)` | Register one or more lanes with independent coalescers and a shared scan output. The default wraps `make_preparation_source(resolve)`; see [preparation contracts](scan-contracts-design.md#execution-and-ownership). |
| `try_claim_split(resolve)` | Return an owning metadata job, pending, or exhausted. Pending leaves the cursor unchanged. |
| `next_split_provider(resolve)` | Atomically claim the next metadata unit and return a callable that produces its `scan_info`(s); `resolve` maps each file path to its ioctx. Null when nothing left to claim. |
| `create_batch_coalescer()` | Build the format's `batch_coalescer`, which bundles per-unit metadata into right-sized data-batch splits. |
| `materialize_table(split, stream)` | Produce the `filtered_table` for one split (dispatches to `materialize_metadata_to_table` for a fresh read, or wraps the resident batch for a cache hit). |
| `materialize_metadata_to_table(info, mem_space, stream)` | Issue the read/decode for one split into a `cudf::table`. `mem_space` names the destination: its allocator is where the decoded columns land. It does not select an ioctx. |
| `post_filter_and_project(table, mem_space, stream)` | Apply a pending post-decode filter and/or projection to output layout. |
| `can_serve_cached_view()` | Plan-static: whether `view_layout` can describe any resident batch of the scan. Only plain Parquet with an all-data output layout answers true; the base implementation answers false, which keeps the scan's splits out of the resident checkpoint and its reservation envelope. |
| `view_layout(table, elided)` | Optional owned host mapping and residual for the resident checkpoint. Exact Parquet data layouts opt in; the base implementation declines. |
| `table_info()` | The per-table bind data (`ingestible_table_info`). |
| `materialized_column_order()` | Storage indices from the planned column layout, in the order `materialize_table` emits them. The pinned-cache path serves columns in this order so a cached batch matches a fresh read. |
| `output_prefix_width()` | A view of the planned layout's output prefix. A compressed pin's filtered decode may omit trailing filter-only slots after applying the scan's whole filter. Nullopt makes no promise; zero-output scans have no output prefix. |

Claiming a task and executing it are separate steps. Claiming returns a job that owns the resources needed for execution or disposal; reader calls and I/O belong inside that job, where they run in the assigned execution domain.

- Asynchronous preparation calls `try_claim_split()`. Its default implementation wraps `next_split_provider()` when the next metadata task is immediately available.
- Override `try_claim_split()` if claiming may need to wait or must transfer a resource permit into the job. Return pending when work is temporarily unavailable, and exhausted only when no more work remains.
- Synchronous pinning calls `next_split_provider()` directly and drives the task without the asynchronous coordinator.

Both paths pass `preparation_stop_token` to the task so it can distinguish normal completion, execution failure and user cancellation.

### Bind data vs. split descriptors

Two polymorphic carriers separate per-table from per-split state (`gpu_ingestible_types.hpp`):

- **`ingestible_table_info`** — built once by the physical plan generator from the DuckDB binding, or by `make_bound_parquet_scan` from its description, and parked on the operator. Exposes `column_names()` and `file_paths()` (used for pinned-cache matching). Implementations: `parquet_ingestible_table_info`, `duckdb_native_ingestible_table_info`.
- **`scan_info`** — one per emitted split. Carries the per-split read description and optional prefetch `fadvise_entries()` (acted on only when the bound datasource's context has an `fs_cache`; `fadvise` does nothing otherwise), projected-column estimate, and decoded column-buffer estimate. Implementations: `parquet_split_info` (the data-batch split), `parquet_file_scan_info` (the per-file metadata unit), `duckdb_native_scan_info`.

### `filtered_table` / `filter_state`

`materialize_table` returns a `filtered_table` = an `owning_table_view` plus a `filter_state` tag recording how much filter+projection the materialize step already absorbed:

| State | Meaning |
|-------|---------|
| `UNFILTERED` | No filter applied (e.g. a pinned table, or duckdb-native which always filters post-decode). |
| `ROWGROUP_FILTERED` | Row groups pruned by statistics only. |
| `ROW_FILTERED` | The reader applied the row-level filter (parquet reader-side pushdown). |
| `ROW_FILTERED_AND_PROJECTED` | Fully assembled to output layout (parquet hive-partition path, or a per-query-cached table). |

The operator skips `post_filter_and_project` for a legacy `ROW_FILTERED_AND_PROJECTED` result, when a permitted table transfer succeeds, or when the enabled resident checkpoint supplies the projected output. An authoritative execution record is validated by the shared consumer even when its producer already assembled the output.

Required scan predicates, including `IS NOT NULL` introduced by DuckDB's string-predicate
rewrites, belong to the scan's row-level evaluator. Native reads and pinned batches retain
them through materialization and evaluate them before dropping filter-only columns. An empty
`projection_ids` means all `column_ids` are read; an explicit projection is extended with
filter-only columns while recording the output boundary before the append. The parquet scan plan
assigns each reader data slot an output, filter-only, or row-count-carrier role. A slot read by
both output and filter is an output; duplicate outputs share its slot. Hive and parquet virtual
outputs remain in the output layout. A count-style scan with a filter uses its filter column to
carry the row count; a column-less scan may add a dedicated carrier. The native scan uses the
same recorded boundary for its materialized order and output projection.

Parquet (and the Iceberg adapter) also retains NULL predicates in the residual. Null-count
statistics can prune whole row groups, but mixed groups still need row filtering. NULL tests
never enter cuDF's min/max statistics expression; a partial reader pushdown cannot claim the
whole predicate was applied. Numeric decode-range analysis likewise retains the residual when
it cannot represent required NULL rejection. Advisory `OPTIONAL_FILTER`s and hive partition
predicates already enforced by DuckDB's file selection remain omitted.

### Factories

There is no factory class. Each implementation provides a free `make_ingestible(std::unique_ptr<...table_info>)` overload (defined in its `.cpp`); the physical plan generator calls the right overload by the concrete `table_info` type it built.

### Parquet ingestible

`parquet_gpu_ingestible` prunes files using supported `filename`/`file_index` predicates, then uses footer statistics to select row groups and batch compatible files. Plain Parquet virtual-column scans use one cuDF read per split. cuDF preserves original row positions through filtering; Sirius maps reader-local source indexes back to bound file identities. Partial pushdown reports the stable IDs of complete conjuncts actually executed, and shared filtering evaluates the remaining conjuncts.

The source-pruning helper evaluates these shapes on the bound `filename` (VARCHAR) or `file_index` (UBIGINT):

- Same-type constant comparisons: `=`, `!=`, `<`, `<=`, `>`, `>=`.
- Constant `IN` lists and `IS NULL` / `IS NOT NULL`.
- `AND` / `OR` combinations of these predicates.

Expression comparisons require the column reference on the left and the constant on the right; `BETWEEN` is handled only when lowered to supported comparisons. Only a definite false or SQL NULL result eliminates a file. Unsupported shapes, including `LIKE`, `NOT IN`, casts, and collation expressions, return unknown and conservatively retain files unless another conjunct rules them out. DuckDB may prune filename predicates earlier when selecting the bound file list, independently of this helper. Virtual predicates remain in the residual, and `file_row_number` is not used for source pruning.

Plain Parquet virtual-only queries with no physical value dependency or potential dynamic filter can synthesize rows from footer counts without a data read. See [scan_plan](#scan_plan) for column layout and carrier selection.

### Column names of a plain Parquet scan

A plain Parquet scan without a declared schema or a field-ID mapping looks the statistics of its data columns up by name and, when it has a reader projection, names the columns to the reader. Without a reader projection, cuDF reads in file order; an explicit projection uses its column names, even if it includes every data column. A scan DuckDB bound uses the names DuckDB gave the columns; a pinned table keeps the file's own names. Two shapes of a file make a name select another field. A scan that reads a data column of such a file refuses the file with `parquet_type_unqualified` before its reader uses a statistic of the file or decodes a row; a statement is then replayed on the CPU where that is allowed, and a pin of decoded rows fails. A scan of virtual columns alone that makes its rows from the footer's counts reads no data column and is not refused.

- **Root names that are equal when case is not compared.** DuckDB renames the later ones — `X` after `x` becomes `X_1` — and the file can hold another root of that name.
- **A name the scan reads that is also the dotted path of a nested field**, such as `a.b` beside a struct `a` with a child `b`. The cuDF reader names nested fields by such paths and takes the first field whose path equals the name.

A pin with `tier='parquet'` keeps a file's bytes, not decoded rows, and is not checked; a scan that reads those bytes is. A scan whose `schema` argument identifies its columns by name is not taken by the GPU path: the argument maps each column onto the file's column of that name, and the scan would read the files by the names the schema gives.

These checks are about names, not about positions or field IDs. Without a reader projection cuDF decodes the columns in the file's order, and such a read is still refused for a file of one of the two shapes above. What is not checked is that the file holds the scan's columns in that order, nor, for a `schema` argument that identifies columns by field ID, that a name the scan reads belongs to the column with that ID.

A bound Parquet scan and a Lake scan declare the file's own names. Each checks its declaration
instead, including columns the query does not project.

### Bound Parquet scan

`planner::make_bound_parquet_scan` (`src/planner/bound_parquet_scan.hpp`) builds a `parquet_gpu_ingestible` scan from a `bound_parquet_scan` instead of a DuckDB table scan. It needs no `ClientContext`.

| Part of the description | Meaning |
|---|---|
| `files` | Absolute local paths, each named once: all byte ranges of a file go into its one entry. A range `(start, length)` covers the bytes `[start, start + length)`; its length is positive, its end does not overflow, and the ranges of a file do not overlap. A file without ranges is read whole. A row group belongs to the range that contains its start offset. |
| `columns` | The declared read schema: at least one column, each with a type and a non-empty top-level name that no other column has. BOOLEAN, the eight integer types, FLOAT, DOUBLE and VARCHAR are accepted. |
| `output` | At least one position in `columns`, in output order; no position twice. |

The caller supplies the plan's read-view registry, a scan node id that is unique in it, and the scan's provenance; `standalone_scan_contract_provenance()` gives the provenance of a plan built outside an execution window.

- **Construction opens no file.** It validates the description, registers the scan's contract with a `supported` verdict and returns the leaf. A malformed description throws `sirius::invalid_input_exception`; a type or path outside the supported set throws `sirius::not_implemented_exception`. In both cases the registry is unchanged. A description without files returns a typed empty source and registers nothing.
- **The declaration is checked at open.** Before a file contributes a split, every declared column must be exactly one top-level field of that name whose decoded type, logical annotation included, equals the declared type. This holds for columns that are not output, for a file without row groups, and for byte ranges that select no row group. A file that contradicts the declaration fails the scan with `parquet_type_unqualified`; a compatible file without selected rows reads as typed empty. The declared type must also be stored as the Parquet format stores it — its physical type, with that type's annotation or none — so a field of the Null logical type, or an `INT64` field annotated as a date, satisfies no declared type. A declared name that is also the dotted path of a nested field (a column `a.b` beside a struct `a` with a field `b`) is refused, whichever of the two comes first in the file.
- **Columns are always resolved by name.** The scan never takes the file's own column order, so extra and reordered file columns do not change its output. Pandas metadata in the file does not add its index columns to the read.
- **No rows come from a pinned table.** A pin is matched by file set and column names; it knows neither the scan's byte ranges nor a declared type.

A byte range must lie inside its file: one that ends past the end of the file fails the scan when the file is opened. For a malformed column name, output entry, file path, or byte range, validation reports the entry's position without printing the file path.

The contract rules of a bound scan are in [Scan Contracts](scan-contracts-design.md#verdict-at-planning).

### DuckDB-native ingestible

`duckdb_native_gpu_ingestible` (`duckdb_native_gpu_ingestible.{
  hpp, cpp}`) prepares its serial walk plan during execution preparation under a shared checkpoint lease (`prepare_duckdb_native_walk`: partition statistics, projected-type viability gate, and filter-stat row-group pruning — a non-viable query throws through the runtime fallback policy before any per-segment IO). See [Native checkpoint lease](scan-contracts-design.md#native-checkpoint-lease) for its lifetime and effect on checkpoints. It slices the table's row groups into fixed internal ranges of eight groups. `next_split_provider` hands out one range per claim; each metadata task walks that range and emits a `duckdb_native_scan_info`. `materialize_metadata_to_table` decodes the range's storage segments into a `cudf::table` (always `UNFILTERED`); filter evaluation and projection to output arity happen in `post_filter_and_project`.

### Iceberg ingestible

`iceberg_gpu_ingestible` composes `parquet_scan_core` and supplies schema mapping and delete preparation. Matching schemas retain the existing reader and pruning; eligible evolved files use `iceberg_flat_v1` mapping before deletion and residual filtering. Virtual-column scans use one cuDF read per split, separating reader indices from physical fields before mapping and output assembly.

Positional deletes and deletion vectors identify original rows **within a data file**. On qualified virtual-column scans, safe reader comparisons or AST-capable dynamic filters can run before deletion using cuDF's original UINT64 row indices. Virtual columns reuse those indices; source indices are needed only for multiple sources, and paths remain per source. The GPU delete operation validates source/range bindings and releases hidden positions before gathering survivors. A filename-only query may need additional row indices for delete matching after reader filtering.

**Position deletes.** A Parquet position delete or deletion vector applies to the data file it
names when that file is a data file of the snapshot, its data sequence number is at most the
delete's, and it is stored in the delete's partition: the same spec ID and the same partition
tuple. Floating-point partition values compare by their bits, so `-0.0` and `0.0` are two
partitions. A value compares across the types a promoted column leaves in older and newer
manifests: an int as a long, a float as a double, a decimal as one of more digits and the same
scale. The value of a `day` transform compares as its number of days since 1970-01-01,
whether a manifest writes it as a date or as an int: the specification has readers accept both.
An unpartitioned spec is one partition, so its deletes apply to its own data files only.
A name that is no data file of the snapshot is ignored, whatever scanned path it fits by suffix,
and a name that is one means that file, also after file pruning and when another data file has
a matching path suffix. A name is a data file's when it equals the path the manifest writes for
that file, character for character, as the specification compares them and DuckDB's reader does:
a name that differs by a `file:` scheme names no data file. That path and a scanned path are
then compared in one function (`names_data_file`), as the inventory lists data files, without a
`file:` scheme.

Without virtual columns, scans carrying deletes suppress reader filtering and use interval deletion before query predicates. They add no internal position columns, alternative position budget or position-filter snapshot. Scans without deletes retain their existing reader filtering. Bulk/hybrid, mapped, Hive and unsafe-type routes retain their existing restrictions. Virtual scans preserve unsafe-expression evaluation even with empty delete sets. Without reader selection, deletion uses the existing interval mapping and rejects filtered rows without positions. See [working-set accounting](memory-management.md#parquet-scan-working-sets).

Row mapping is a **list of runs, not one offset**. `build_batch_layout` emits one `batch_row_run` per (file, row group), because splits span files and pruning leaves gaps; the decoded row count must equal the sum of run rows or it throws.

#### Equality deletes

An equality delete removes rows by key **value**, so it is applied as an anti join on the decoded batch, right after positional deletes and before the query predicate.

```text
plan gate      inventory (iceberg_metadata)  -> live EQUALITY_DELETES present?
               delete manifests (read_avro)  -> equality_ids, sizes and partition of each delete file
               manifests (read_avro)         -> recorded bounds of the keys, when there are any
               applicable delete files per data file, key field IDs to bound columns,
               file format / backend / type / budget limits
lowering       append missing key columns to the scan as DELETE_KEY columns
               read key columns of each delete file by field ID, normalize types, build groups;
               copy each group's keys to the other GPUs the query can be admitted to
execution      coalescer keeps data files with different applicable groups in separate batches
               a batch probes the groups built on the GPU it runs on
               decode -> field mapping -> positional deletes -> equality deletes -> residual -> projection
```

**Applicability.** A delete file applies to a data file with a strictly lower data sequence number in the same partition (spec and partition tuple); a delete stored under a spec that does not partition applies to every data file. Tuples compare across the types a promoted column or a `day` transform leaves in manifests, as they do for position deletes. The inventory supplies each file's inherited `data_sequence_number` and the manifest that lists it; `manifest_sequence_number` is not used, because rewriting a manifest changes it. `read_equality_plan` reads the delete manifests with `read_avro` for `equality_ids`, record counts, file sizes and partition tuples, and the data manifests only when a delete is partition-scoped or the key bounds need them (below). Data manifests written under format version 1, which have no `content` field, are read. A manifest whose live entries differ from the inventory's declines the scan. The table path is not resolved again (see the table identity note below). A partition-scoped delete stored under a floating-point partition value of zero declines the scan: DuckDB's Iceberg reader takes `-0.0` and `+0.0` for one partition, while the spec compares their bit patterns.

**Key bounds.** The planner can remove a delete file from a data file's list when their
manifest ranges are disjoint for any equality key. NULL keys compare equal, so the null count
for that key must be recorded as zero in at least one file. The planner uses bounds with a
compatible encoding and compares only ASCII string bounds because writers may order other
strings differently. A delete file left on no list is neither charged nor opened. A data file
still probes a group whenever any file from that group remains on its list.

The planner reads delete bounds with the delete entries. When a delete has usable bounds, the
planner reads the data bounds alongside partition metadata or, for unpartitioned deletes, in a
final manifest query. Bounds are optional. All manifest queries open filenames literally, but
bounds pruning conservatively requires absolute names without glob characters, a leading `~`
or backslashes. The planner keeps sequence and partition applicability when names fall outside
that subset or the bounds query fails or returns entries that disagree with the inventory.
Reads that supply required delete and partition metadata must still succeed. The
[operator parameters](configuration.md#operator-parameters) cap retained bytes, comparisons per
scan, and the length of each bound. Once the comparison budget runs out, remaining pairs stay
on their lists.

**Keys are `equality_ids`, matched by field ID.** A delete file may store whole rows; only the columns named by the manifest entry's `equality_ids` are read and compared. They are located in the delete file's footer by field ID, so a renamed key still matches, and are normalized to the bound key type (`INT32` to `INT64` is the one accepted difference). NULL keys compare equal, as the spec requires.

**Key columns need not be selected.** The lowering appends every key the query does not already read to the scan's `column_ids` and `projection_ids` without changing `projected_output_count`, so `build_scan_plan` gives them the `DELETE_KEY` role and the output projection drops them. `DELETE_KEY` is separate from `FILTER_ONLY` because a filter-only column may be replaced by a predicate's BOOL8 answer, and a key must keep its values. Only the ingestible's bind data is widened; the scan node, its output types and the DuckDB plan are unchanged.

**Groups and batches.** Delete files that share their keys and their scope -- the data files they apply to by sequence number and partition, whatever the key bounds ruled out -- are concatenated, deduplicated and built into one `cudf::distinct_hash_join`; a data file is probed against each group that has a file on its list. Data files with the same groups share one group list, whichever files of those groups the key bounds left on their lists, and the coalescer ends a batch when the next file's group list differs (`parquet_file_scan_info::visibility_class`), so a batch has a single answer. The groups of a batch probe it one after another and mark their matches in one mask; the batch is then compacted once, and not copied when no row matched. A scanned file that the equality plan does not list is refused rather than treated as having no deletes.

**Where delete files are read from.** A delete file on the local file system opens on the scan manager's local context. One under `s3://` is read through the REST backend, on the planning thread, with the S3 configuration the statement resolved for its path, as for a data file. Whether a backend serves a remote file is decided at the plan gate from its URI and the registered backends, before a context is built or an object opened; any other remote URI declines the scan (`iceberg_equality_remote`). A delete file that is not Parquet declines it too (`iceberg_equality_file_format`): the format comes from the inventory. Both checks cover the delete files on a data file's list. A live delete on none, such as one older than every data file or one the key bounds rule out for all of them, is never opened, so neither its URI nor its format declines the scan. A file that cannot be opened fails the load, which follows the query's fallback policy; it is never read as "no deletes". As for a local delete file, the bytes the reader stages on the host are not charged to a reservation; the statement's byte ceiling bounds the files they come from.

**Ceilings.** Planning limits rows per delete file and rows and file bytes per statement. Every GPU the query can be admitted to holds the tables of a statement, so the ceilings bound each device. Before decoding keys, the reader checks the file size and Parquet row counts against the manifest entries used for those charges. A separate ceiling limits the number of delete files on a data file's list. A scan or statement above a ceiling is declined (`iceberg_equality_budget`).

**Allocation and lifetime.** Lowering builds the group tables once on each GPU the query can be admitted to, with a stream and allocator from that GPU's memory space. Those are the first `topology.gpus_per_query` of the configured GPUs, or all of them: admission takes that prefix and may shorten it further once the plan is complete, at which point the tables on the GPUs it leaves out are released. A scan's batches are spread over the admitted GPUs, and a batch must not depend on reaching another device's memory. The first of them reads and decodes the delete files, as a single GPU does. Each other one receives a group's distinct keys in one buffer, copied with `memory::enqueue_device_copy` (a peer copy where the pools allow it, host staging otherwise), and builds its own hash table over them, so the files are read and decoded once. A batch probes the tables of the device it runs on, and one that finds none there fails instead of passing through. The tables count against their space's capacity and remain resident until the scan is released. They have no build reservation or spill path. If a read or an allocation fails on any device during planning, Sirius releases the tables of every device and follows the query's fallback policy. Equality deletes use eager preparation, including when the same scan has deletion vectors.

**Delete discovery** (`iceberg_metadata_reader.{
  hpp, cpp}`) delegates manifest parsing to DuckDB's `iceberg` and `avro` extensions. `iceberg_metadata()` covers everything except the three V3 deletion-vector fields (`content_offset`, `content_size_in_bytes`, `referenced_data_file`) and the partition an entry is stored under. For a snapshot with position deletes, `iceberg_manifests()` supplies each manifest's spec ID from the manifest list, in the transaction that read the entries (a list that does not name a manifest of those entries is another table's and declines the scan), and `read_avro` queries supply the tuples on every statement: one per spec over the manifests that list a position delete (those that hold a deletion vector apart), and one per spec over the data manifests of a spec under which a position delete is stored with a partition tuple. Each manifest is given to `read_avro` as a file to open by its name (`{'filename': ...}`); given as a string, a name with `[`, `*` or `?` is a pattern and may open another file. A query binds its manifests by name to the union of their columns, so tuples of one spec that name different fields decline the scan and a field written in two types is read in one both cast to. DuckDB has no such type for a date and an int, the two ways a `day` value is written: that query fails, and each of its manifests is read by a query of its own, on a new connection. Results are memoized per query, keyed on transaction id plus table path plus snapshot, because one query reads delete data more than once — `iceberg_scan` is not serializable, so the plan is generated twice. `read_deletion_vector` (`puffin_reader.cpp`) validates the Puffin container's leading and trailing magic before seeking to a blob offset inside it, then checks the deletion-vector blob's own magic and CRC-32.

Parquet position-delete files share `parquet_delete_reader` for local and remote reads. Once the reader obtains a file's metadata, it checks subsequent attempts against the same size, modification time, version tag and available local device and inode identifiers. Remote reads retain the filesystem's access and consistency rules. Reading a fixed object version requires a caller-supplied identity check and backend enforcement.

Each scan reads position-delete files in batches. [`iceberg_position_delete_max_files`](configuration.md#operator-parameters) defaults to 16. DuckDB's thread count and open-file allowance can reduce the batch size. A file failure leaves the other reads in its batch running. Successful batches are appended in manifest order. Positions for each data file are sorted only if needed.

After the batch releases its handles, the reader handles failures in manifest order. It retries a file once, serially, only for a direct `EMFILE` or `ENFILE` error. Subsequent batches read one file at a time. A failed retry or any other error aborts the load. This includes errors aggregated by DuckDB, which can report only the first of several block failures.

Eligible deletion-vector inputs are prepared per file during execution; positional-delete files and scans without a bounded reservation keep eager loading. See [Preparation and publication](scan-contracts-design.md#preparation-and-publication) for admission and lifetime rules.

#### Deferred Puffin ownership and bounds

The deferred Puffin route keeps each allocation with the component that owns its lifetime:

| State | Owner | Bound and accounting |
|-------|-------|----------------------|
| Footer text and yyjson parser pool | The DV unit's `preparation_ledger` permit | The lowering envelope proves `footer bytes + parser pool`; `charging_allocator` charges it once as temporary memory and releases it when the read finishes. |
| Puffin blob bytes | The same DV unit permit | The manifest content size is checked against the real footer boundary before allocation; the charged blob is bounded by the unit envelope. Held in blocks (`allocate_blocks`). |
| Decoded deletion positions | The `iceberg_delete_set` retained result | `record_count` and `kMaxDeletionVectorPositions` bound the retained `int64_t` positions; `allocate_retained_blocks` transfers ownership from the permit to the result exactly once. Held in blocks. |
| REST request state, transport staging, footer stash, and backend cache | The opened `ioctx`/`sirius_datasource` | These allocations belong to the IO backend's configured connection/cache limits and are released with the datasource or ioctx. They are not charged again to the DV decode permit. |
| Descriptor and manifest control state | `iceberg_dv_preparation` and its query admission | The inventory/envelope bounds are established during planning; cancellation and route refusal destroy the provisional admission and descriptors. |

The host pool hands out blocks of `memory.host.block_size` (1 MiB by default) and does not keep two of them adjacent once it has been used. The two buffers that grow with the table therefore take their memory as blocks that need not be adjacent (`charged_blocks`), with the same charge as one buffer of that size: the blob, which the reader parses across block boundaries, and the decoded positions, which consumers read through `block_span`. A deletion vector above 131,072 positions (8 bytes each) is the common case that needs a second block. The footer text with its parser pool, the descriptor arena and Arrow import buffers still take one contiguous allocation, which fails above one block unless the pool returns neighbours. A failed arena allocation selects the eager route at planning (`arena_allocation`).

The datasource fills caller-owned charged buffers directly, one vectored read for a blob held in several blocks, so the deferred path does not add an uncharged temporary copy. A statement may receive more than one permit when the grant and limits allow it; each DV unit owns its permit and charged buffers independently. Cancellation releases that unit's permit and temporary allocations while other permitted units continue, so serialization is not used as a substitute for a bound. The IOctx-scoped metadata/cache retention budget remains tied to the cuCascade ownership decision in #2108.

**Failures throw; they never degrade to empty delete data.** An empty result is indistinguishable from "this table has no deletes", so swallowing a read error would turn *could not read the deletes* into *there are none* and return rows the table logically removed.

Puffin outcome classification is site-specific. Ordinary parser short/error results at the footer or
blob magic remain `iceberg_delete_corrupt` with the parser's original message. Backend read errors,
including an opened-object version change, are terminal `reader_io` at the charged scan wrapper;
the version-change counter is recorded before that classification. Cancellation, allocation
failures, and typed planning refusals retain their own outcomes.

**Catalog tables.** A table of an attached Iceberg REST catalog (`SELECT ... FROM catalog.schema.table`) binds to the same `iceberg_scan` without a path argument. Its callbacks are compared with the registered `iceberg_scan` like any other scan's. Sirius then accepts the scan info that scan carries only when it is the extension's scan-info type and the binding is one the extension reports as a catalog table. It does not read the info: the table, the snapshot and the files all come from the binding. Delete discovery then addresses the table by its quoted qualified name, so `iceberg_metadata()` resolves it through the catalog. The catalog client and the `s3` secret type come from DuckDB's httpfs extension, which must be installed and loaded; `s3://` bytes still go through `sirius_httpfs` and stay GPU-only. Credentials the catalog vends are used as described under [Authorization](#s3--object-store-backend).

**Table identity on the delete lookup.** The same path or catalog name can point to another table with the same snapshot ID between binding the scan and looking up deletes. Sirius passes the bound table UUID as `expected_table_uuid` and the selected snapshot ID as `snapshot_from_id` to `iceberg_metadata()`. The Iceberg extension verifies the UUID against the metadata it uses to list the entries. A mismatch, an expired snapshot, or an extension that lacks [UUID verification](https://github.com/duckdb/duckdb-iceberg/pull/1729) causes Sirius to decline the GPU scan. The usual [CPU replay policy](scan-contracts-design.md#cpu-replay-policy) applies.

The internal connection can see database macros. Sirius uses `system.main.` for metadata
readers, casts and scalar functions, including those that construct manifest file lists and
extract partition fields. Otherwise a macro could bypass the UUID check or redirect a manifest
read and change which deletes apply. User SQL follows DuckDB's usual name resolution.

The catalog lookup runs on a connection of its own. A catalog credential only the statement's transaction can see fails that lookup, which declines the scan.

**Row lineage.** Iceberg V3 exposes `_row_id` and `_last_updated_sequence_number` as virtual columns
on the GPU. The scan uses stored values when present. Otherwise, it derives `_row_id` from the
file's first row ID plus the original row position and takes `_last_updated_sequence_number`
from the file's data sequence number. Files without lineage return NULL for both columns.
Filters on these columns run after the scan computes their values.

Known unsupported bindings **decline at plan time** (`sirius_plan_get.cpp`); file-schema checks and admitted deletion-vector reads run during metadata preparation. Execution-time failures stop and drain the query before the [CPU replay policy](scan-contracts-design.md#cpu-replay-policy) is applied.

Currently declined:

- **Missing or inconsistent snapshot identity.** For both path and catalog scans, Sirius requires the table UUID, snapshot ID and schema ID from the binding and compares them on rebind. An explicit `snapshot_from_id` must match the bound snapshot ID. An empty catalog table or a scan that reads uncommitted changes may lack a committed snapshot.
- **Equality deletes outside the supported shape.** A scan is declined when its manifests cannot be read or contradict the inventory, or a partition-scoped delete is stored under a floating-point zero (`iceberg_equality_plan_unproven`); when a key is not a top-level `BOOLEAN`, `INTEGER`, `BIGINT`, `DATE`, `TIMESTAMP`, `TIMESTAMP_NS` or `VARCHAR` column of the bound schema (`iceberg_equality_key_unsupported`); when a ceiling is exceeded (`iceberg_equality_budget`); or when an equality-delete file that applies to a data file has a remote URI no backend reads (`iceberg_equality_remote`) or is not Parquet (`iceberg_equality_file_format`). The spec also allows the other primitive key types except `float` and `double`, struct members, and keys the table has since dropped. See [Equality deletes](#equality-deletes).
- **`snapshot_from_timestamp` and `version`.** The delete path resolves only by `snapshot_from_id`, so these would read one snapshot's data against another's deletes.
- **`allow_moved_paths = true`.** It rewrites every data-file path to `<table_path>/data/<name>`, while delete discovery calls `iceberg_metadata()` without the flag and keeps the manifests' original paths; the two would not match and the deletes would be dropped.
- **Schema changes outside `iceberg_flat_v1`**, including nested transformations, date/timestamp or decimal evolution, files lacking complete field IDs, and missing columns whose partition-constant semantics cannot be proved. Existing matching-schema support for these types is unchanged.
- **A deletion vector whose Puffin footer descriptor contradicts its manifest entry**, or whose decoded position count contradicts the entry's `record_count`.
- **Unproven row lineage** (`iceberg_row_lineage`). The scan declines when required lineage
  metadata is missing or inconsistent, or when it cannot read the stored lineage safely.
- **Unproven position-delete applicability** (`iceberg_position_order`). The scan declines when
  sequence, file identity, or partition metadata cannot establish which files a delete applies to.

Any code opening its own `Connection` on this path must bracket it with `SiriusContext::InternalQueryGuard` on **that connection's** context — the bracket is per-connection, so a caller's guard does not cover a connection it opens.

**Flat schema evolution.** The adapter exports field IDs, types and typed initial defaults from the trusted DuckDB binding. Boolean, integer, floating-point and string fields support renaming, reordering, deletion, addition, and same-name drop/re-add; permitted promotions are INT32 to INT64 and FLOAT32 to FLOAT64. A per-file immutable mapper selects physical columns by ID and normalizes to the bound schema before deletes, filters and output projection. Absent columns use the bound initial default, including typed NULL, never a retired same-name column or the write default.

Missing-column defaults require proof that partition metadata cannot override them. During lowering, one `LIMIT 0` Avro schema query per distinct data manifest checks for an empty partition record; nonempty or unavailable schemas do not grant this proof. No data-file footer sweep is added. Files with present fields can still map without this proof. This deliberately leaves identity-partition reconstruction outside the profile.

Mapped files disable reader/statistics/null-count pruning and apply residual predicates after normalization. They use per-file reader options, so coalescing ends at their file boundary; row groups within a file still batch normally. Conversion/default buffers are included in the working-set estimate. If every requested field is absent, one physical column carries row count. Unsupported mappings fail before decoding and follow the existing late-failure policy. These choices preserve correctness but add manifest-header work and may reduce pruning/coalescing efficiency; performance acceptance is separate.

## owning_table_view

**File:** `src/op/scan/owning_table_view.hpp`

`owning_table_view` is the handle the scan path threads tables through. It exposes a `cudf::table_view` while owning the data behind it, regardless of whether that data is a fully-materialized `cudf::table` or a view into some other type-erased owner. It is in one of three states: an owned `cudf::table`, a type-erased owner + column selection, or empty.

Column manipulations — `reorder_columns`, `drop_columns`, `select_columns` — are pure index manipulations over a stored selection: they never allocate device memory. An owned table is first demoted into a view (a `unique_ptr` move, not a copy) and the selection permuted/subset in place. Only `materialize` and `release` (the view -> table transition) may allocate, and even then, when the underlying owner can surrender its columns (the `no_alloc_materializable` concept — e.g. a `cudf::table`), the surviving column buffers are *moved* out rather than copied.

This is what lets the dominant scan paths — `SELECT *`, identity layouts, reader-side-pushdown reads — flow the reader output through projection/reorder to the output batch with no extra GPU copy.

## scan_plan

**File:** `src/op/scan/scan_plan.hpp`, `src/op/scan/scan_plan.cpp`

`scan_plan` is the canonical description of what a parquet scan reads, how it assembles output, and how filters map between index spaces. The `parquet_gpu_ingestible` builds it once in its constructor and shares it (immutably)
with every emitted split.

```cpp
struct scan_plan {
  std::vector<data_column>           data_columns;       // columns read from parquet, in batch order (D)
  std::vector<partition_column>      partition_columns;  // hive-injected columns (name, type, primary index)
  std::vector<output_entry>          output_layout;      // one entry per output column, in DuckDB order
  std::vector<std::optional<size_t>> batch_position_by_column_id;  // C -> M map
  std::unordered_set<size_t>         partition_primary_indices;    // for filter-skip
  std::optional<size_t>              carrier_batch_index;          // D index of a column-less scan's row-count carrier
};
```

The scan plan distinguishes four column positions:

- **P** — position in DuckDB's full schema.
- **C** — position in `column_ids`.
- **D** — physical data position, after removing cuDF's optional source/row index columns.
- **M** — D followed by synthesized virtual columns.

`batch_position_by_column_id` maps C to M. In `output_layout`, `DATA(k)` selects M[k] and `PARTITION(k)` selects a Hive partition value. Reader filters may reference only the physical D prefix. Output assembly moves unique columns, copies repeated selections, and drops filter-only columns.

A query without physical output may read an unused **row-count carrier**, since a zero-column cuDF table cannot preserve cardinality. Ordinary count/partition-only scans and Iceberg keep their existing carrier selection. Plain Parquet virtual-column scans choose a narrow carrier from each file and normalize this unused column to INT8; when no better candidate is known, the existing fallback remains.

Eligible metadata-only scans synthesize the carrier and virtual columns, including nested-only files that need no physical carrier. Their empty physical projection still validates footer identity and encryption evidence. Registered dynamic-filter producers prevent this mode even before publication. Join construction registers producers before semantic lineage is collected; scan lowering then removes unused channels with no producers, matching lineage's carrier-free layout decision. Direct ingestible callers may register producers later, so any non-null channel they supply prevents metadata-only reads. `set_column_names({})` is never passed to cuDF.

Sirius keeps `file_index` as the zero-based index in the original bound file list. When `file_index` is projected, DuckDB may instead renumber files after a runtime join filter on a Hive partition column or the legacy `filename=true` column. DuckDB defines this as the index in the final scanned file set and [confirmed that its behavior is intentional](https://github.com/duckdb/duckdb/issues/26044#issuecomment-6265829648). This is an existing compatibility difference: ordinary CPU/GPU differential tests still apply, while the runtime-pruning regression asserts each engine's documented numbering separately.

When file-level predicates eliminate every plain Parquet file, the ingestible has no metadata tasks or splits. SQL lowering reuses the typed empty `GPU_VALUES` source used for `EMPTY_RESULT`, with the exact bound output schema (including nested child types) and any propagated physical carriers. Execution performs no path resolution, datasource open, or footer parsing for eliminated files; binding may already have accessed a file to establish its schema. The empty input still runs downstream operators, so ungrouped aggregates emit their SQL identities (`COUNT(*) = 0`, `SUM = NULL`) and joins preserve empty-side semantics. This path does not apply to Iceberg. Footer/row-group pruning remains separate: it validates physical input and retains one typed empty split when every row group is eliminated.

## Column Mapping

Parquet column-chunk order is not guaranteed to match DuckDB's logical column order. `parquet_gpu_ingestible` builds a name-based DuckDB->parquet mapping via `parquet_schema_mapping::leaf_indices_for_column(schema, column_name)`, which walks the parquet schema's `path_in_schema` using the exact bound column name.

For nested types (`STRUCT`, `LIST`, `MAP`), one DuckDB column maps to multiple parquet leaf chunks; the mapping returns all leaves under the top-level column name. The cuDF parquet reader, given a top-level column name, materializes the nested `cudf::column` natively without post-read reassembly. MAP-annotated groups are recognized in the schema walk (`parquet_helpers.cpp`), consuming the `key_value` repeated group and mapping to `duckdb::LogicalType::MAP`. Nested columns can be scanned and projected through to the result, but not *operated on* — a nested column in WHERE, GROUP BY, or JOIN ON is rejected during plan generation (see [Physical Plan Generation](physical-plan-generation.md)).

## Scan Manager

**Files:** `src/scan_manager/sirius_scan_manager.hpp`, `src/scan_manager/sirius_scan_manager.cpp`; `split_provider.{
  hpp, cpp}`, `split_connector.{
  hpp, cpp}`, `load_balancing_scan_batch_coalescer.{
  hpp, cpp}`, `balancing_strategy.hpp`, `round_robin_strategy.{
  hpp, cpp}`, `config.hpp`.

`sirius_scan_manager` prepares scan-side state before a query runs and drives metadata production for every `GPU_SCAN` source. It owns a configurable thread pool, the cuCascade io registry and the contexts built from it — the default `cucascade::io::ioctx` (uring for `backend: native`; cuFile for `backend: cufile`; Sirius's own `gds_ioctx` for `backend: gds`, which is single-GPU only) plus contexts built on first use for other schemes, such as REST for `s3://` — the `fs_cache` of each context that has one, and the registry of pinned-table entries. It runs alongside the GPU pipeline executors and is independent of the data-repository machinery used between intermediate operators.

### Components

| Component | File | Role |
|-----------|------|------|
| `sirius_scan_manager` | `scan_manager/sirius_scan_manager.{hpp,cpp}` | Owns the shared thread pool, ioctx, cache, and pinned-table registry; `prepare_for_query` registers per-query providers; `start_metadata_processing` arms preparation |
| `split_provider` | `scan_manager/split_provider.{hpp,cpp}` | Binds a `gpu_ingestible` to its I/O resolver and returns its preparation sources |
| `load_balancing_scan_batch_coalescer` | `scan_manager/load_balancing_scan_batch_coalescer.{hpp,cpp}` | Registers per-scan coalescing, placement and publication with the coordinator; drains cached providers on workers |
| `preparation_coordinator` | `scan_manager/preparation_coordinator.{hpp,cpp}` | Bounds pending work and validates publication; uses the manager coordinator pool for Parquet/Iceberg and reader attempts; synchronous-only metadata attempts retain query-owner coordination, with dedicated threads available via `coordinator_workers: 0` |
| `batch_coalescer` | `op/scan/batch_coalescer.hpp` (impls in the ingestibles) | Bundles per-unit `scan_info`s into right-sized data-batch splits |
| `balancing_strategy` / `round_robin_strategy` | `scan_manager/balancing_strategy.hpp`, `round_robin_strategy.{
  hpp, cpp}` | Picks the target GPU for each split and stamps `preferred_device_id` on it |
| `split_connector` | `scan_manager/split_connector.{
  hpp, cpp}` | Lock-protected blocking queue between the producer (sequencer) and the operator |
| `cache_entry_info` / `pinned_entry` | `scan_manager/sirius_scan_manager.hpp` | Pinned-table identity + column layout, and the cached batches (see [Pinned Tables](#pinned-tables)) |

### Lifecycle

1. **Plan stage.** During pipeline conversion the bind data is lowered into an `ingestible_table_info`, `make_ingestible(...)` builds the `gpu_ingestible`, and a `sirius_gpu_scan_operator` carrying it is inserted as the pipeline source. The operator constructs its own (empty) `split_connector`.
2. **Per-query preparation.** `prepare_for_query(query, pruning, allocated_gpu_ids)` creates state keyed by the query id, builds a `round_robin_strategy` over the query's admitted GPU ids and a fresh `load_balancing_scan_batch_coalescer`, then walks the query's `GPU_SCAN` operators in order. The admitted set is passed in by `SiriusContext::create_query`, which reads it back off `task_creator` after `sirius_engine::initialize_internal` installed it — so scan placement, partition pins and `pipeline_build_context` all draw on one list (see [configuration.md](configuration.md) for `topology.gpus_per_query`). For each it `register_pipeline`s a sequencer slot (which builds the ingestible's `batch_coalescer` and captures the operator's connector). Then either:
   - **Cache hit** — `try_assign_cached_entries` finds a pinned entry whose identity and columns can serve the scan; it attaches a `databatch_provider` to the slot and skips disk reading entirely; or
   - **Cache miss** — a `split_provider` is built over the operator's ingestible and stored with that query's scan entry.
3. **Execution.** Preparation starts after GPU consumers are ready. Parquet/Iceberg coalescing runs asynchronously on NUMA-assigned metadata workers. These attempts, and attempts with query-owner or native-reader sources, use the manager's shared coordinator pool by default; `coordinator_workers: 0` selects a dedicated thread per attempt. All drivers use the same control steps to schedule coalescing and validate ready inputs, select a GPU, and publish batches to each operator's connector. Later scans can progress before earlier scans close. See [execution domains and ownership](scan-contracts-design.md#execution-and-ownership).
4. **Teardown.** The coordinator closes each connector after all of its preparation lanes settle. Preparation errors are reported through the query completion handler, which preserves the first error. Once closed and drained, the operator's `all_ports_empty()` returns true and `get_next_task_hint()` returns `nullopt`. Success requires both preparation and GPU work to drain. Failure or interruption stops new preparation and publication and drains workers and consumers before resources are released. `quiesce(query_id)` drains that query's preparation and waits for its final control step to return, while retaining its providers; after execution work retires, `reset(query_id)` releases that query's state without stopping the shared pool.

Preparation payloads are finally released outside the publication gate and live unit mutex.
Out-of-lock unit cleanup and failure reporting remain counted until physical disposal
finishes. Control steps are serialized, and teardown drains metadata, query-owner and
native-reader work. An explicit unit retirement may dispose of detached owners concurrently
with unrelated source work. The final quiescence check waits for that retirement credit.
Lookahead counters measure scheduling occupancy and can settle before detached owners
are destroyed. Release callbacks may make bounded,
nonthrowing gate observations or notifications, but must not synchronously drain or destroy
their own coordinator. Stop closes admission immediately; the control driver cancels units
and discards pending work in bounded slices. It stops the per-query dispatcher shared by
preparation and cached scan work.
Pending jobs are discarded without running their computation; their captures are released
outside the gate and remain accounted until disposal completes. Other queries retain their
own dispatchers. After preparation becomes quiescent, late stop notifications leave the
retired dispatcher untouched; query work leases still protect the remaining execution users.
Explicit unit retirement returns registry membership, not a physical
byte reservation. External ready snapshots, provider caches and published consumer inputs
keep their existing ownership; preparation quiescence does not invalidate them.

The normal C++ suite includes `[preparation_cleanup]`. Linux allocation-refusal
tests are hidden and require the existing test-only interposer explicitly:

```bash
pixi run cmake --build --preset release --target sirius_host_allocation_fault
pixi run env LD_PRELOAD="$PWD/build/release/libsirius_host_allocation_fault.so" \
  build/release/test/cpp/sirius_unittest '[preparation_allocation_fault]'
```

This interposer checks ordinary `operator new` on the armed thread, not all native,
aligned, device or process allocations.

### split_provider

`split_provider` borrows the operator-owned `gpu_ingestible` and supplies its I/O resolver to `make_preparation_sources()`. The coordinator claims owning jobs and runs them in their assigned execution domains. Synchronous pinning calls the ingestible task directly; it does not start a coordinator. Both paths use `preparation_stop_token`.

### load_balancing_scan_batch_coalescer

Each `GPU_SCAN` has a slot holding its coalescer, placement strategy, readahead state and connector. `register_coordinator_source()` supplies these to the coordinator, which prepares live inputs and publishes validated batches. Cached scans use `prepare_cached_workers()` to drain their `databatch_provider` on workers under the same publication gate.

### Device balancing

`balancing_strategy` decouples *which GPU a split runs on* from *how splits are produced*. `round_robin_strategy` hands out devices from the query's admitted GPU id set via a single shared atomic cursor, spreading splits evenly across those GPUs and continuously across the whole scan stage. The chosen device is recorded on the split via `set_preferred_device_id`; the task creator reads it back when it builds the `gpu_pipeline_task` so the scheduler dispatches to that GPU. (Cached/resident inputs carry no balancer-assigned device; the task creator derives their device from the chunk's resident `memory_space` for NUMA/host-pin locality — see the memory-management doc.)

### split_connector

A lock-protected queue of pre-built splits. The producer (sequencer) enqueues via a friended `push_split` and calls `close(exception?)` when done. The consumer pulls via `get_next_split()`, which blocks until a split is available or the connector is closed and drained: returns `nullopt` when drained, the next split otherwise, or rethrows the producer's stored exception once the queue is empty.

### Configuration

`scan_manager_config` (`config.hpp`) tunes the thread pool, the IO backend selector (`backend`), the uring/REST reactor counts (`uring_n_reactors` / `rest_n_reactors`, one worker thread each), cuCascade's per-backend and cache configs, and object-store credentials. `to_io_config()` converts it into the `cucascade::io::io_config` the io registry is built from. See [Configuration](configuration.md#scan-manager--io-configuration).

### Shared scan I/O capacity

`shared_scan_budget` accounts for active reads across query readahead managers. A split that uses several backends reserves them atomically. Demand reads never wait for speculative capacity: they accrue debt that prevents further speculation on those backends until the reads finish. Nonempty speculative requests retain global oldest-query priority; backend-scoped priority is deferred to the performance work following the concurrency benchmark baseline.

The readahead manager coordinates the local gatekeeper credit and shared backend ticket through one per-split ownership record. It publishes speculative ownership before preparing or issuing I/O. A demand read joining that attempt reuses its credits; if demand wins first, speculation is abandoned. Successful prefetch of the entire split releases both credits at completion and remembers coverage until disposal. I/O success and coverage are reported separately: each requested chunk must either be filled by that prefetch or already resident with a sufficient extent. A chunk skipped because another read owns it leaves coverage incomplete even if every submitted prefetch read succeeds. Failed, abandoned, or partial prefetch transfers the existing credits to an overlapping demand read, which returns them at disposal. Without an overlapping reader, those credits return immediately. Disposal does not release an in-flight prefetch's credits early: its callback retains the shared ticket even if the manager is destroyed.

Each backend's limit stays fixed while it has active tickets or waiting requests. Conflicting limits are rejected, and entries are removed after their last user leaves. Waiting is cancellation-aware; ticket destruction releases capacity even after the budget facade has been destroyed. Empty requests consume no capacity and do not queue.

Readahead preparation makes an initial attempt, retries with synchronous eviction, and permits one further eviction-assisted attempt after a 10 ms backoff. Speculation holds no credits during backoff; if demand has joined, the credits transfer to that reader instead. A retry checks cancellation and whether demand has overtaken the split before preparing it. Persistent pressure records one `skipped_memory_pressure` outcome for the candidate; `memory_retries` counts preparations actually retried. Demand I/O remains available when speculation is abandoned.

## Pinned Tables

**Files:** `src/pin_table.hpp`, `src/pin_table.cpp`; pinned-entry storage + cache matching in `src/scan_manager/sirius_scan_manager.hpp` and `src/scan_manager/sirius_scan_manager.cpp`; zone-map capture and pruning in `src/scan_manager/pinned_chunk_stats.hpp` and `src/scan_manager/pinned_chunk_stats.cpp`; MVCC reconciliation in `src/op/scan/duckdb_mvcc_visibility.cpp`, `src/scan_manager/mvcc_mask_job.cpp`, `src/op/scan/duckdb_insert_delta.cpp`, and `src/scan_manager/insert_delta_job.cpp` (with their headers).

The `pin_table` table function preloads data for later scans. It supports parquet and DuckDB sources, with the tiers described below.

```sql
CALL pin_table('/path/to/lineitem.parquet',
               name = 'lineitem',
               tier = 'gpu',
               cols = ['l_orderkey', 'l_quantity', 'l_extendedprice', 'l_shipdate']);

-- A duckdb-native base table can be pinned too:
CALL pin_table(format = 'duckdb', name = 'my_table', tier = 'host');

SELECT SUM(l_extendedprice * l_quantity)
  FROM read_parquet('/path/to/lineitem.parquet')
  WHERE l_shipdate >= DATE '1994-01-01';

CALL unpin_table('lineitem');
```

`format` is `parquet` or `duckdb`, resolved at bind time from an explicit parameter or inferred from the path extension. `tier` is `gpu` (columns in GPU device memory), `host` (columns in pinned host memory) or `parquet` (parquet sources only: caches undecoded column-chunk ranges for the selected columns, or all columns when `cols` is omitted; cache hits avoid fetching those ranges, but scans still decode them; requires `scan_manager.cache.mode: cucs`).

A `parquet` pin's residency is best-effort. The pin holds a live cache subscription, so the
evictor and idle reclaim leave its chunks alone with `eviction: lru` and
`eviction_threshold_fraction: 1.0` (the pin warns when either setting would let the evictor
take them). Under HOST memory pressure, though, a HOST downgrade executor's forced reclaim takes
subscribed chunks above the prefetch reservation regardless of those settings (see
[HOST downgrade reclaim](#host-downgrade-reclaim)). The pin stays registered, and later scans
re-read the reclaimed ranges from storage. Use `tier => 'host'` or `'gpu'` when the data must stay
resident.

### Materializing a pin

Materialized Parquet pins on `gpu` or `host` may add `unique_cols => ['column_name']` to declare columns independently unique for the dynamic-filter usefulness gate. A list of several names declares each column separately; it does not declare a composite key. Names must belong to the pinned columns, are normalized to schema spelling, and repeated names are deduplicated. NULL list entries and nonempty declarations for native DuckDB sources or undecoded `tier='parquet'` are rejected. Omitted or empty lists preserve existing behavior. These declarations are hints, separate from measured late-materialization uniqueness proofs; false declarations may cost filtering performance but cannot select a distinct join or remove duplicate result rows.

Pinning drives the source's `gpu_ingestible` to completion (`materialize_all_batches` / `materialize_pin_to_host` in `pin_table.cpp`):

- **Shared range step:** zone-map statistics, when enabled, are captured from the unnarrowed decoded
  table first. With `enable_compressed_materialization`, a separate exact min/max reduction then
  selects the narrowest signed, unsigned, same-scale DECIMAL, or DATE epoch-day carrier
  independently for each eligible column in that batch. The logical column-type vector is retained
  whenever either zone-map capture or narrowing needs it; it is cleared only when both features are
  disabled. See [Pin-time narrowing](compressed-materialization.md#pin-time-narrowing) for the full
  narrowing pass and its pin-cache invariants.
- **Simpatico compression:** with `CALL pin_table(..., compression => true)`, pinned chunks can additionally be stored compressed on either tier instead of (or after) narrowing — see [Compressed Pinning](compressed-pinning.md) for tier choice, plan selection, and measured results.
- **GPU tier** (`materialize_all_batches`): each resulting batch is stored as a GPU-resident `cudf::table`, round-robining placement across the GPU memory spaces. Placement is deterministic so re-pinning the same source yields identical per-chunk placement (required by the merge path below).
- **HOST tier** (`materialize_pin_to_host`): each resulting batch is converted on its round-robin GPU to a `host_data_representation` that preserves carrier type and decimal scale on that GPU's NUMA-local host space, then the GPU table is freed before the next batch. Peak GPU residency is therefore ~one batch, so a host pin never needs the whole table to fit in GPU memory.

Pinned scans preserve these chunk boundaries. Host-affinity task placement rotates independently among the GPUs of each host NUMA domain; a shared counter across domains would repeatedly select the same local GPU for alternating host spaces. When a query is admitted onto a subset, the rotation covers only the admitted GPUs of that domain, so the chunks a pinned scan holds on one domain spread evenly over that domain's admitted GPUs. Each admitted set has its own counter per domain, so queries admitted to different subsets do not disturb each other's rotation. A chunk on a domain with no admitted GPU gets no locality preference; the task creator places it like any other unpreferred task. A GPU-tier chunk that is resident on a GPU outside the admitted set is given to the admitted GPUs in rotation (`resident_gpu_placement`). The rotation balances the moved chunks as a whole: the admitted GPUs each take the same number of them, to within one. It does not balance each excluded GPU's chunks. With excluded owners alternating `2, 3, 2, 3` over admitted GPUs `0, 1`, the chunks of GPU 2 all go to GPU 0 and the chunks of GPU 3 all go to GPU 1. It does not balance each query either: queries admitted to the same set share one cursor, so the moved chunks of one of two concurrent queries can land unevenly.

### Storage and matching

Each pinned table is a `pinned_entry` keyed by name in the scan manager. It holds a
`cache_entry_info` (the cache identity + column layout) plus the cached batches:
`data_batches_by_column` (one chunk vector per column) for the GPU tier, or `host_chunks` (one
`host_data_representation` per batch, sliced by column at scan time) for the HOST tier. Its
`column_storage` sidecar records each chunk-column's pin-time native mapping, stored carrier, and
narrowing marker. It also carries a `pinned_zone_maps` sidecar — the pin-time per-column, per-chunk
min/max statistics, absent when capture was disabled (see [Zone maps](#zone-maps)).

`cache_entry_info` captures format identity — the resolved parquet **file set**, or the DuckDB
**catalog.schema.table plus the table's catalog object id and row-group collection identity** — plus the cached columns (by storage
index) and their names. `can_serve_with_columns(other)` returns a gather projection when this entry
can serve a scan: same format, same identity, and a **column superset** of the scan's request. A
Parquet pin never serves a DuckDB scan or vice versa. DuckDB cache serving additionally requires
every projected column's current native cuDF mapping to equal the mapping recorded at pin time; a
mismatch is a clean cache miss rather than a conversion of stale data under a new type.

The object id is the DuckDB identity's **incarnation** half. `DROP TABLE t; CREATE TABLE t (...)`
rebuilds a different table under the same qualified name, and neither the name, the column layout
nor the chunk shape tells the two apart. DuckDB gives newly created tables distinct object ids,
but preserves the id across `ALTER TABLE`. An ALTER that rewrites column values or layout replaces
the table's row-group collection, even for `ALTER COLUMN a TYPE INTEGER USING a + 100`. The cache
therefore also records a weak reference to that collection and requires it to match. An expired
reference cannot match newly allocated storage at the same address, and does not retain the old
table's memory. INSERT and DELETE preserve the collection; existing MVCC checks still govern them.
A scan of a recreated or storage-rewritten table misses the pin, as does a re-pin merge or ANN index
lookup against the old storage. Metadata-only ALTER operations that preserve storage are not
invalidated by this storage check. Whether a miss may fall through to a fresh disk-native read
depends on the table itself: that path
is MVCC-blind and reads only the checkpointed image, so the scan declines at plan time into the
transparent CPU fallback whenever the table has diverged from that image — uncheckpointed rows (the
pin's checkpoint suppression keeps them that way, leaving the dropped table's image on disk),
deleted rows the image still carries, or in-memory update chains. A `CHECKPOINT` after the recreate
folds appends and deletes into the image, and the superseded pin becomes an ordinary clean miss
served by a fresh read; a checkpoint taken *before* the recreate proves nothing. Either way
`CALL unpin_table(...)` then `pin_table` again to cache the new table.

Prepared `sirius_knn_search` statements also resolve the qualified table name in the executing
transaction's catalog before accessing the pin or ANN cache. If its catalog/storage identity
differs from the bound identity, execution fails with an instruction to re-pin and prepare again.
Refreshing only the cache key would leave the prepared output types and vector dimension stale.
A dropped table fails catalog lookup. This check applies to both exact and ANN searches.

ANN indexes additionally record a weak reference to the pin snapshot used for their build.
Unpinning, replacing a pin, or merging a re-pin invalidates that match. This matters even when
DML preserves the table's catalog/storage identity: new vectors or row positions in a new pin
must not be searched with the old index. ANN searches reject the stale index and request a rebuild
with `sirius_create_ann_index`; `use_index => false` can search the current pin immediately.
The stale index remains cached until it is rebuilt, explicitly dropped, or the cache is cleared.

During `prepare_for_query`, `try_assign_cached_entries` matches each `GPU_SCAN` operator's `table_info` against the pinned entries. On a hit it builds a `cached_databatch_provider` over the matched entry, ordering columns by the ingestible's `materialized_column_order()` so a cached batch is laid out identically to a fresh disk read and `post_filter_and_project` resolves the same columns on both paths. The provider emits one cached chunk as one resident split and bypasses the fresh-read coalescer. Each split carries whether its selected columns are actually narrow, and `GPU_SCAN` normalizes that chunk to the query's planned physical schema (or the native logical schema when there is no override) before downstream operators can combine batches.

### Re-pin semantics

Usefulness declarations are published atomically with each pin's data and metadata. A replacement starts with only its incoming declarations. A same-source, same-row-count GPU merge preserves prior declarations and adds validated declarations for incoming cached columns, including retained columns. Omitting `unique_cols` on a merge does not revoke earlier hints; unpin and pin again to clear them. Existing query owners keep their previous immutable generation.

For the GPU tier, `insert_pinned_entry` merges into an existing entry when that entry reads the **same source** (`same_source_as`: same table incarnation and storage, or same file set) and the row count matches — adding only columns not already cached, with per-chunk memory-space placement required to match — and replaces it otherwise. The identity half of that test is what stops a pin name reused across a `DROP`/`CREATE` from fusing two unrelated tables into one entry: an equally-sized different table passes every chunk-shape guard the merge applies. The HOST tier always replaces, since each host chunk already holds every column.

### MVCC under concurrent DML (duckdb pins)

A duckdb-format pin caches the table's **checkpointed prefix**: physical rows `[0, n_cache)` in on-disk order. `pin_table` refuses tables where that prefix is not stable — rows with in-flight update chains, or committed-but-uncheckpointed appends ("run CHECKPOINT before pinning"). After the pin, inserts and deletes remain supported; each query reconciles the cached prefix with the table's current state during `prepare_for_query`, against that query's own transaction snapshot:

- **Deletes** — a per-entry mask job walks the row groups covering the prefix with the query's transaction and builds a bit-packed keep-mask (cuDF validity convention) in pinned host memory, fanned out across scan-manager threads. Chunks with no invisible rows skip masking entirely; masked chunks apply the bitmask on device right after the resident batch materializes. A checkpoint that reshapes the row groups under a live pin makes the capture throw rather than serve drifted positions.
- **Inserts** — physical rows `[n_cache, N_total)` form the query's **insert delta**. Membership is positional; reading branches per segment: `TRANSIENT` segments (small appends, always `UNCOMPRESSED`) are copied into cuda-pinned staging at prepare time, releasing the DuckDB block pins before serving starts, while `PERSISTENT` segments (bulk appends flushed by `MergeStorage`, compressed like a checkpoint) keep their block references and decode through the normal file-read lane. Row groups the snapshot proves all-invisible are skipped whole; partially visible ones stage fully and carry a keep-mask like deleted base chunks. The delta is bundled to roughly the scan batch size, captured once per entry per query (a self-join stages one copy), and served as ordinary duckdb-native scan splits after the resident chunks — decoded on the GPU even for host-tier entries. Fixed-size `ARRAY` columns are served too: the capture walks the array-level validity plus the child element data and validity trees, staging their transient child bytes like any other column.
- **Updates** — DuckDB update chains version values in place, which the pinned cache cannot represent. Before executing an `UPDATE`, `MERGE ... UPDATE`, or `INSERT ... ON CONFLICT DO UPDATE`, Sirius checks the target against the shared pin registry and returns an error if it is pinned. This check runs for every connection and for prepared statements at execution time. Run `CALL unpin_table(...)` before updating the table.

States the delta cannot represent decline at plan time into the transparent CPU fallback: the querying transaction's own uncommitted rows (`LocalStorage`), rowid-only projections, and string columns whose statistics no longer fit the GPU string-decode limits. A manual checkpoint while a pin is live changes the database checkpoint generation; the next query refuses that pin and falls back or errors until it is unpinned and pinned again. The delta is re-captured and re-staged on every query, so a pinned table under sustained insert churn pays that cost until the next checkpoint + re-pin; delta splits also carry no zone maps, so filter pruning never drops them.

### Zone maps

By default, `pin_table` automatically captures per-chunk min/max statistics and cached scans use
them to skip chunks that cannot match a pushed-down filter. An advanced YAML escape hatch,
`sirius.operator_params.enable_pinned_zone_map_pruning`, can disable both capture and pruning for
a benchmark or diagnosis envelope. The direct DuckDB session override is test-only.

**Capture and types.** Both pin tiers run one `cudf::minmax` reduction per supported column and
chunk before the data is stored on the GPU or converted to HOST memory. Supported types are
signed and unsigned integers through 64 bits, `DATE` decoded as days, and `TIMESTAMP` decoded as
microseconds. Other or physically mismatched types, empty or all-null column chunks, and
results without valid bounds have no usable statistics and are never pruned. CUDA failures
abort the pin.

**Pruning.** During query preparation, static pushed-down table filters are checked against the
statistics with DuckDB's `CheckStatistics`. Supported filters include typed comparisons, `IN`,
`IS NULL`, `IS NOT NULL`, and safe `AND`/`OR` combinations. Missing statistics, unsupported
filters, type mismatches, and runtime dynamic filters keep the chunk. Surviving chunks still pass
through the normal GPU filter; pruning a HOST-tier chunk also avoids its H2D copy.

**Sentinel chunk.** If every chunk is proven empty, chunk 0 is still served so the scan can signal
pipeline completion; the normal GPU filter then removes its rows.

**Statless entries and re-pinning.** Disabling the option before pinning skips the extra GPU work
and creates an entry without zone maps. Turning the option on later does not retrofit statistics.
A HOST re-pin replaces the entry. A column-major GPU merge also builds a replacement generation
privately, sharing the existing data columns and copying their metadata before appending new
columns. To restore statistics, the re-pin must cover every cached column and pass the normal
merge-alignment checks; a strict subset cannot restore statistics. Unpinning and then re-pinning
all required columns is the safest recovery. Merging a new GPU column while capture is disabled
drops the replacement generation's zone maps.

Data and metadata are published together under the pin-registry lock. A failure before
publication leaves the previous entry intact. SQL pin operations require exclusive maintenance;
the direct column-merge API also rejects a merge while readers retain the existing entry.

## Batch Coalescing

When many small files (or row-group ranges) each yield a tiny GPU batch, per-task scheduling and kernel-launch overhead dominates. Coalescing is a responsibility of each `gpu_ingestible`, exposed through the `batch_coalescer` interface (`op/scan/batch_coalescer.hpp`): as the metadata side emits per-unit `scan_info`s, the sequencer feeds each one to the coalescer via `push()` (which may buffer and return zero or more ready batches) and `flush()` (remaining buffered batches at end of input).

- **`parquet_batch_coalescer`** (in `parquet_scan_core.cpp`): accumulates each file's pruned row groups into `parquet_split_info` batches sized to `approximate_batch_size` decoded column-buffer bytes, including filter-only columns. A single large file fills multiple batches; several small files bundle into one batch — but only when they share identical hive-partition values and the same pushdown decision (a mismatch on either forces a flush). It also seals a batch before it would exceed `cudf::size_type` rows. The downstream `cudf::io::read_parquet` reads all bundled slices in one invocation, including virtual-column scans. Different delete-position demands on virtual scans also separate batches.
- **`duckdb_native_batch_coalescer`** (in `duckdb_native_gpu_ingestible.cpp`): accumulates row-group ranges up to `approximate_batch_size` decoded bytes, and additionally seals a batch before any VARCHAR column's accumulated bytes would cross the cuDF int32 string-offset threshold.

The coalescer runs inside the per-query sequencer (`load_balancing_scan_batch_coalescer`), so coalescing, device balancing, and prefetch hinting happen at one place per emitted batch.

## DuckDB-Native Decode

**Files:** `src/op/scan/duckdb_native_decoder.hpp`, `src/op/scan/duckdb_native_decoder.cpp`, `src/cuda/scan/gpu_native_decode.cuh`, `src/cuda/scan/gpu_decode_strings.cuh`, `src/cuda/scan/*.cu`, `src/cuda/scan/strings/*.cu`

The GPU DuckDB-native scan reads a table stored in DuckDB's own `.db` block format and decodes each projected column's on-disk segments directly on the GPU into a `cudf::table`, without going through Parquet. `decode_duckdb_native_split()` takes the row-group metadata for a split, stages the segment bytes on device, and dispatches per-column decode.

Fixed-size DuckDB `ARRAY` columns with supported fixed-width children decode as cuDF `LIST` columns. An empty or fully pruned split preserves that nested schema with an empty `LIST` column; variable-length `LIST` and `STRUCT` remain unsupported.

### Segment runs and codec dispatch

A DuckDB column inside a row group is a sequence of *segments*, each compressed with one codec. The decoder groups a column's segments into **codec runs** — maximal spans of segments sharing one codec — and a per-codec kernel consumes a whole run in one launch (the run is the batching unit). A column with mixed codecs produces multiple runs. Codec metadata (bitpacking width, dictionary references, FSST symbol tables, ALP parameters) lives inside the segment bytes; each codec kernel parses its own headers on device, so the dispatcher itself does no parsing and no I/O.

Decode splits into two entry points sharing the same run/segment descriptors:

- **Fixed-width columns** — `gpu_decode_table()` (`gpu_native_decode.cuh`). Codecs: `UNCOMPRESSED`, `CONSTANT`, `RLE`, `BITPACKING`. Floating-point columns additionally decode DuckDB's `ALP`/`ALPRD` adaptive-lossless codecs. The dispatcher synchronizes the stream once before returning so columns come back with `null_count` populated.
- **Varchar columns** — `gpu_decode_strings_column()` (`gpu_decode_strings.cuh`). Codecs: `UNCOMPRESSED`, `DICTIONARY`, `FSST`, `DICT_FSST`. The per-segment max-string-length stat captured during the metadata walk sizes the cuDF chars buffer up front, so the string path runs async modulo at most one host sync (the chars-buffer read-back, which only fires when that upper bound is unknown or pathological). A column planned as a dictionary carrier goes through `gpu_decode_strings_dictionary_column()` instead when every run is `DICT_FSST` with no `FSST_ONLY` segment: it emits one deduplicated keys column for all segments plus INT32 codes, never materializing the rows' strings. It returns null when a run uses another codec, so the caller takes the string path, and decodes to strings from the state it already prepared a column with an `FSST_ONLY` segment, with no keys (every row NULL), or whose keys exceed the carrier cap; a segment dictionary larger than the cap skips building the keys. On every `DICT_FSST` read, whether or not the column is carried, dictionary entry lengths past the segment's dictionary region and row indices past its dictionary throw; the string path reads its index check back once per column with `DICT_FSST` segments.

Each string codec lives in its own translation unit under `src/cuda/scan/strings/` (`uncompressed.cu`, `dictionary.cu`, `fsst.cu`, `dict_fsst.cu`) over shared device primitives in `src/cuda/scan/detail/` and `src/cuda/scan/strings/`; the fixed-width codecs live in `src/cuda/scan/` (`gpu_decode_bitpacking.cu`, `gpu_decode_rle.cu`, `gpu_decode_alp.cu`, `gpu_native_decode.cu`).

### Validity and rowid

Validity (null) masks decode from `UNCOMPRESSED` and `CONSTANT` codecs on device. `CONSTANT` validity is uniform, all-valid or all-NULL, and the segment stats tell which (`constant_validity_is_all_null`). `EMPTY` validity means the data codec covers validity itself. `ROARING`-compressed validity is host-decoded to a plain bitmap before the GPU sees it (DuckDB's roaring scan state drives the reads), then staged like any other host-produced segment. `CONSTANT` data segments likewise materialize their single value on the host. Synthetic `rowid` columns carry no on-disk storage; the decoder fills them from each row group's absolute first-row index.

### Viability gate

The metadata walk (below) rejects any codec or type the decoder cannot handle and falls the query back to DuckDB CPU before staging. The decoder's own `throw`s on unsupported codecs/types are a defensive backstop, not the primary gate. Unsupported cases include 128-bit (`HUGEINT`/`DECIMAL128`) and nested (`STRUCT`/`LIST`) types — with the exception of `ARRAY` (fixed-size lists, mapped to cuDF `LIST`), which the native path decodes when the element type is fixed-width (a VARCHAR or nested element falls back) — plus two independent varchar refusals: a column that may contain a *single* string at or above DuckDB's overflow-block limit (`StringUncompressed::GetStringBlockLimit`, 4 KB at the default block size — such strings live in overflow blocks behind a `BIG_STRING_MARKER` the GPU decoder cannot follow), and a column whose *summed* max-string-length upper bound would overflow cuDF's int32 string-offset limit. An absent max-string-length statistic is itself a refusal, since overflow strings cannot be ruled out. The overflow-block check is applied at three layers — plan time (`sirius_plan_get.cpp`, from `StringStats::MaxStringLength`, giving the cleanest CPU fallback), the serial prepare phase, and per-segment during the range walk.

## DuckDB-Native Metadata Walk

**Files:** `src/op/scan/duckdb_native_metadata.hpp`, `src/op/scan/duckdb_native_metadata.cpp`, `src/op/scan/duckdb_native_decoder.hpp`

Before decode, the scan walks DuckDB's storage metadata to learn, per row group, which segments each projected column occupies, what codec each uses, and how many decoded bytes the row group will cost. The walk is two-phase so the thread-unsafe parts run once and the expensive per-segment parsing runs concurrently.

### Phase 1 — `prepare_duckdb_native_walk()` (serial)

Runs once during execution preparation under a shared checkpoint lease. This work stays on the query thread because `ClientContext`/`LocalStorage` are not thread-safe:

- Reads `PartitionStatistics` for every row group (the source of each row group's absolute first-row index and row count, used both for rowid synthesis and decoded-byte budgeting).
- Gates the projected types: an exhaustive type switch refuses 128-bit and nested types up front — except fixed-size `ARRAY` with a supported fixed-width element, which is admitted and decodes as cuDF `LIST` — so an unsupported projection becomes a clean CPU fallback before any per-segment IO.
- Marks row groups that pushed-down filter statistics prove empty (see **Row Group Pruning**).

The result is a `duckdb_native_walk_plan` carrying per-row-group row starts/counts, the block size, the pruned-row-group bitmap, and the inputs the range walks need. A non-viable plan (unsupported type, invalid partition `row_start`, or the varchar overflow-block refusal) refuses the whole native-scan path.

### Phase 2 — `walk_duckdb_native_row_group_range()` (concurrent)

The row-group range `[0, n_row_groups)` is sliced into fixed internal chunks of eight row groups, and each chunk is walked independently on a scan-manager thread. For each surviving row group in its range, a range walk:

- Walks each projected column's **typed segment trees** directly — reading `block_id`, block offset, compression enum, per-segment row counts, the validity child's segments, and (for varchar) the per-segment max-string-length stat as typed fields. It does not build or re-parse the per-segment string blobs that DuckDB's generic `GetColumnSegmentInfo` would produce.
- Refuses on the first unsupported segment codec or an absent/over-threshold varchar stat, partially filling the range (which the caller then discards in favor of CPU fallback).
- Derives each segment's on-disk byte size from the sorted `(block_id, block_offset)` delta to the next segment — an upper bound, since codec headers self-bound the actual reads, so any overshoot only inflates staging/H2D bytes, never correctness.
- Sorts each column's segments by row start (so codec runs coalesce) and computes the row group's decoded-byte budget and per-column varchar char count.

Stats-pruned row groups are skipped before any segment metadata is requested. The per-row-group results (`duckdb_row_group_metadata`) feed the batch coalescer, which bundles row groups into decode-sized splits.

## Row Group Pruning

Both GPU scan formats drop row groups that a pushed-down filter proves cannot contain a matching row, before those row groups are read or decoded. Pinned tables get the same treatment at chunk granularity — see [Zone maps](#zone-maps).

### Parquet path

When filter pushdown is enabled and the `gpu_expression_translator` successfully converts DuckDB `TableFilterSet` filters into a cuDF AST, three mechanisms activate inside `parquet_gpu_ingestible`:

1. **Row group statistics pruning:** during the per-file metadata task, `filter_row_groups_with_stats()` runs against each fetched footer; row groups whose Parquet column min/max statistics cannot match the filter are dropped before any read is scheduled. Pure hive-partition filters are dropped during plan construction since hive columns aren't in the parquet file.

   Only the stats-safe part of the predicate is handed to the stats filter. `is_unsafe_for_stats_filter()` rejects any expression containing a null test, and a bare column reference used directly as the predicate (`WHERE flag`) — both fault inside cuDF's statistics rewrite rather than merely mis-pruning. `conjuncts_without()` keeps only the safe top-level AND conjuncts (so `v IS NULL AND id > 3000` still prunes on `id`); a compound conjunct containing anything unsafe is dropped whole. Dropping conjuncts is sound: it can only retain extra row groups, and the full predicate is still applied at read/post-decode time.

2. **Null-count pruning:** a second statistics pass prunes on `null_count`: an `IS NULL` predicate drops row groups with `null_count == 0`, and `IS NOT NULL` drops row groups where every row is null (`null_count == rg.num_rows`); an absent `null_count` stat keeps the row group. The predicates come straight from the `TableFilterSet` (not the converted AST — see the translation-path note below), only from conjunctive positions, and only for scalar leaf columns (nested/legacy-repeated schemas are skipped).

3. **Reader-level filter pushdown:** the cuDF AST is set on `parquet_reader_options` via `set_filter()`, so cuDF applies the filter inside `read_parquet`. When the reader applies the row filter, `materialize_table` reports `ROW_FILTERED` (or `ROW_FILTERED_AND_PROJECTED` once hive partitions are assembled), so the scan operator skips a redundant post-decode filter.

   `NOT IN` translates to inequalities joined by `NULL_LOGICAL_AND`, preserving SQL NULL semantics. It must not become `NOT` over an OR of equalities: the reader rewrites those equalities to Bloom membership probes, whose positive answers only mean a row group may contain a value. Negating those answers can discard mixed groups that also contain rows satisfying `NOT IN`.

Independently of pushdown, a hash join's dynamic filter can carry the smallest and largest build key. A plain Parquet scan drops the row groups whose footer statistics lie outside that range, when a split is planned (read-ahead hints) and again when it is decoded. See [Key ranges](dynamic-filters.md#key-ranges).

Reader-side pushdown is a per-split decision: an FLBA-decimal safety probe can disable it for a file, in which case the cached DuckDB filter expression is evaluated through `expression_evaluator` on the decoded batch in `post_filter_and_project`.

Ordinary Parquet virtual-column scans use cuDF's source and row index columns to preserve identity during reader filtering. Static `filename`/`file_index` filters can discard whole sources before footer work; row-group statistics pruning remains separate. See [Iceberg ingestible](#iceberg-ingestible) for deletion ordering.

**Filter translation path:** `TableFilterSet` -> `convert_table_filters_to_expression()` (skips `OPTIONAL_FILTER` and partition-column filters) -> `gpu_expression_translator` -> cuDF AST tree. Ordinary scans also skip top-level `IS_NOT_NULL`; virtual-column scans retain it in the residual predicate evaluated after decoding. Null-count pruning collects null-test predicates directly from the original `TableFilterSet`, independently of expression translation.

### DuckDB-native path

The DuckDB-native scan prunes row groups using DuckDB's own statistics machinery rather than Parquet footer stats. During the serial prepare phase of the metadata walk (`mark_row_groups_pruned_by_filter_stats`), for each row group and each pushed-down `TableFilter`, the scan calls DuckDB's `TableFilter::CheckStatistics` against that row group's per-column statistics (obtained from its `PartitionRowGroup` handle). A row group is pruned the moment any filter returns `FILTER_ALWAYS_FALSE`.

This runs entirely from `PartitionRowGroup` statistics — no segment metadata is needed — so a pruned row group is skipped **before its segments are walked, staged, copied to the GPU, or decoded**. If every row group is pruned, the scan stays on the GPU path: the coalescer emits one schema-correct 0-row split, so the pipeline completes with an empty result.

Only statically-known DuckDB `TableFilter`s participate in this DuckDB-native metadata walk. DuckDB `DYNAMIC_FILTER` entries are excluded because Sirius runtime dynamic filters use a separate `sirius_dynamic_filter_set` channel and their own scan-consumer paths — the parquet reader's `set_filter` and the post-decode `DYNAMIC_FILTER` operator (the duckdb-native scan consumes post-decode only) — described in [Dynamic Filters](dynamic-filters.md); they are not translated through this static `TableFilterSet` path. This metadata separation does not imply one universal execution order: the producing join's immediate probe scan starts after build-port publication, while a base scan reached transitively through an intervening join may materialize early splits before publication and samples the channel at its per-split checkpoints. See [Transitive scan targets and publication timing](dynamic-filters.md#transitive-scan-targets-and-publication-timing). The payoff from the static statistics walk is data-clustering-dependent — it costs almost nothing when statistics cannot help and is multiplicative when the table is ordered such that a filter eliminates most row groups.

## IO Layer (cuCascade io)

**Files:** Sirius glue in `src/io/` (`path_utils.{hpp,cpp}`, `ioctx_resolver.hpp`, `parquet_helpers.{hpp,cpp}`, `s3/sirius_httpfs.{hpp,cpp}`) and `src/scan_manager/` (`sirius_scan_manager.cpp`, `uring_gauges_sampler.{hpp,cpp}`); the io library itself is cuCascade's, under `cucascade/include/cucascade/io/` plus `cucascade/include/cucascade/cudf/datasource.hpp`

Sirius does not build its own IO stack. The `cudf::io::datasource` implementation, the backends (local io_uring, native REST/S3 over io_uring, cuFile), the pinned file cache and the path→backend registry come from the io library of the cuCascade submodule (`cucascade::io`, built in-tree with `CUCASCADE_BUILD_IO=ON` and linked as `cuCascade::cucascade_io`; the `cudf::io::datasource` bridge itself lives in the cudf layer, `cuCascade::cucascade_cudf`). Sirius code names these types explicitly (`cucascade::io::ioctx`, `cucascade::io::datasource`, ...); `sirius::io` holds only the glue listed above. This section covers how Sirius uses the layer. For its internals — the reactors, per-backend behaviour, the cache's state machine — the reference is the doc comments in cuCascade's headers under `cucascade/include/cucascade/io/` (in the `cucascade/` submodule); the REST transport is described in cuCascade's `docs/io/rest-transport.md`. The scan path only reads; DISK spill writes (see [DISK I/O and ownership](memory-management.md#disk-io-and-ownership)) use the same layer's write API through separate per-space contexts.

### Architecture

Header paths below are relative to `cucascade/include/cucascade/`.

| Component | Header | Role |
|-----------|--------|------|
| `cucascade::io::datasource` | `cudf/datasource.hpp` | `cudf::io::datasource` implementation bound to one context and one opened `io_object`. Routes each read through the context's `fs_cache` when it has one, otherwise straight to the context. Also carries the per-scan `cache_handle` that `fadvise` registers. |
| `ioctx` | `io/io_context.hpp` | Abstract backend context, shared by every scan and every GPU. Owns the optional `fs_cache` (`initialize_cache`) and an always-present `metadata_store`; exposes host and device reads over one prepared-slice backend hook (`mixed_readv_async_io`); `start()` / `shutdown()` start and stop its reactors. |
| `templated_ioctx<Reactor>` | `io/templated_ioctx.hpp` | The context over a backend reactor (uring, REST). Owns the pool of reactors. `next_reactor` picks at most two of them for a read; the read's slices are split by bytes into one grouped request per picked reactor, all sharing one `grouped_coordinator`, and each is pushed onto its reactor's queue. |
| `io_context_registry` | `io/datasource_factory.hpp` | Path→backend registry, built from `scan_manager_config::to_io_config()`. Registers uring and cuFile (local regular files), and REST (`s3://`), with no catch-all. `lookup_path` resolves a path to a backend type: `backend: native` uses uring locally, `backend: cufile` uses cuFile locally and keeps REST for `s3://`, and unclaimed paths return no backend; `make_ioctx(type)` builds a context and returns null when the backend's factory fails or declines (for example REST with an unconfigured object store). |
| `cache::fs_cache` | `io/cache/fs_cache.hpp` | Pinned-memory chunk cache that replaced Sirius's `prefetching_cache`: lock-free per-chunk state machine, caller-driven prefetch and a background evictor. Serves partial reads and populates itself on read. Built only under `cache.mode: cucs` on supporting backends (uring and REST, not cuFile). |
| `cache::metadata_store` | `io/cache/metadata_store.hpp` | Per-ioctx identity/profile metadata cache: one entry per exact path and parser profile, carrying the opened object's identity (a strong ETag for REST objects, `{device, inode, size, ctime_ns}` from the local descriptor, an open-local handle otherwise). Reuse requires the same identity; same-identity registration keeps the first value. `invalidate(path, profile)` drops one profile. Always present, independent of the `fs_cache`; Sirius parks parsed parquet footers here to avoid repeated parsing. |
| `semi_future` / `try_t` / `completion_controller` | `exec/` | Async primitives the io layer is built on. Sirius's same-name headers re-export `cucascade::exec`; `thread_pool.hpp` and `scoped_dispatcher.hpp` keep Sirius's priority queues and dispatch-failure handling. |

### Reactor model

The uring and REST contexts are `templated_ioctx`s over a pool of *reactors*. A reactor is one worker thread plus its own backend state and request queue: for uring, one io_uring ring, 64 MiB of pinned staging in whole host blocks (at most 64 slots, at least one block) and a two-tier priority queue; for REST, an io_uring ring driving up to `rest.max_connections` (default 128 with kTLS loaded, 64 without) keep-alive HTTP/1.1 connections, kTLS or user-space TLS for HTTPS endpoints, and a two-tier queue. There is no shared queue across reactors. The cuFile context has one reactor per GPU, each with its
own lane threads; see [Local cuFile Reads](#local-cufile-reads). The reactors of a REST pool share one non-copyable `rest_reactor::reactor_context` (configuration, authorizer, staging resource), held by `shared_ptr`.

- `ioctx::start()` starts each reactor in turn — allocating its staging and launching its worker thread — so a failure such as a pinned staging allocation propagates out of `start()`. `uring_n_reactors` read reactors spread over the GPUs (default 2 below 32 CPU hardware threads, 4 otherwise), plus a write reactor per GPU started by its first write, serve uring and `rest_n_reactors` serve REST (per routed REST context, i.e. per distinct resolved object-store configuration, shared by all GPUs; unnamed, clamp(T/6, 8, 16) without kTLS and clamp(T/6, 4, 16) with it, or with kTLS one per steered NIC IRQ CPU (at least 4) when there are fewer than 16; `0` sizes each pool from the egress NIC's queue IRQs and pins each reactor to one IRQ CPU when the IRQs are steered to a strict subset of the NIC node's cores — see [`rest_n_reactors`](configuration.md#scan-manager--io-configuration)).
- **Routing.** `next_reactor` takes the next starting point of a rotating counter, ranks the reactors by `queued_bytes()` (approximate bytes not yet expanded into physical operations) and returns the least backlogged two (for REST, the least backlogged `rest.fan_out`, default 2); rotation breaks ties so synchronous reads do not stick to reactor zero. A multi-slice read is balanced by bytes across the reactors returned (whole slices), a single-slice read goes to the first.
- **Per-reactor loop.** A uring reactor takes one request off its queue at a time (high tier first, see below) and works through it in order. Each loop pass it expands at most `slices_per_pass` slices of that request into physical operations, submits them, then waits for completions (a 20 ms poll tick when nothing completes). A future resolves, and its callbacks run, on the reactor thread that completed the request's last operation.
- **Failure.** A reactor whose loop hits a fatal error closes its admission and fails its in-flight, active and queued requests with that error; it is not restarted, and later requests routed to it are failed as canceled. The other reactors keep serving, but `next_reactor` does not skip the dead one (its near-zero backlog makes it a likely pick), so a share of reads keeps failing until the process restarts. Sirius neither detects nor restarts a dead reactor.

**Read priority.** Every read API (`ioctx`, `fs_cache`, and the datasource's `*_read_ranges_async`) takes an `io_priority` — `automatic` (the default), `high` or `low` — that picks the uring reactor queue tier. `automatic` resolves by call shape: device reads and single-range host reads (what an executor thread is blocked on) go `high`; multi-range host reads (`host_readv_async_io`, `host_read_ranges_async`, so the DuckDB-native decoder's column-chunk reads) and the `fs_cache` readahead prefetches go `low`. A uring reactor's queue is two lock-free moodycamel queues sharing one lightweight semaphore (`cucascade::io::tiered_blocking_queue`): the worker always takes a high request before a low one, and when a high request arrives while a low one is active it parks the low request at the next slice boundary, runs the high one, then resumes the parked request before taking any other low request. Physical reads already planned for the parked slice still complete first, so a high read waits behind at most one slice of low work plus what is already in flight. REST reactors take high requests before low ones from the same two-tier queue but do not park an active request.

**Uring range batching.** Because a local uring read does not prefer bulk I/O (`prefers_bulk_io() == false`), `mixed_readv_async_io` splits a host-only multi-slice read into queue entries of at most `uring.range_batch_slices` slices (default 8) after balancing it across the two selected reactors; all entries share one coordinator, so the caller still sees one future. Reads with a device slice are never split.

### Sirius wiring

- **Configuration.** `scan_manager_config` embeds cuCascade's config structs (`uring`, `rest`, `cufile`, `cache`, `object_store`); `to_io_config()` copies them and the reactor counts into the `cucascade::io::io_config` the registry is built from, maps `backend` (`native` / `cufile`) onto cuCascade's enum, and applies the cache mode. `uring.slices_per_pass` defaults to 4 in both Sirius's `scan_manager_config` and cuCascade's config. `uring_n_reactors` falls back to 4, but `sirius_config` replaces an unset count with the hardware-derived one above. `uring.n_max_concurrent_scans` is 0 in both as well, but `sirius_config` re-defaults it when it resolves a configuration: to the pipeline pool size for uring (an explicit 0 keeps the local readahead off) and to max(8, 2x the pool) for REST. `backend: kvikio` and the `scan_manager.kvikio` block are rejected with an error to use `native`, not loaded as aliases.
- **Contexts.** The scan manager owns the registry. Its constructor builds and starts the default context — uring for `backend: native`, cuFile for `backend: cufile` — and throws if that fails. Contexts for other backends, such as REST for `s3://`, are built on first use (`ioctx_for_type` / `ioctx_for_path`), started, and then shared by every query and GPU. Each context gets its `fs_cache` when it is built (`init_cache_for`) when `cache.mode` is `cucs` and the backend can use one. cuFile cannot, so it does not run scan readahead even if `cache.mode: cucs` or a positive readahead budget is configured.
- **Backend failures.** cuCascade's logging is compiled out and its registry reports a throwing factory only as a null context, so Sirius derives the likely cause itself (`explain_ioctx_failure`): for REST, the empty `object_store` fields (a WARN, since REST is then disabled by configuration); for uring, a missing HOST-tier memory space or an invalid `uring.*` setting; for optional cuFile contexts, build support and exposed `cufile.*` read settings. The mandatory local cuFile context instead uses the public config constructor directly, preserving its actual exception text rather than losing it in the registry's noexcept factory. A context built on first use whose factory fails is reported once and its backend then resolves to no context; a `start()` failure is logged and propagated, not cached; the next lookup rebuilds the context. For the default context the cause goes into the thrown exception; explicitly selecting cuFile does not silently switch to an unrelated backend after initialization failure. A requested `fs_cache` that cuCascade declined to build is reported with a WARN.
- **Opening files.** Every Sirius open goes through `sirius::io::open_datasource(io_ctx, path[, hint])` (`src/io/path_utils.hpp`). It normalizes the path with Sirius's own `strip_file_scheme`, which parses a `file:` URI with DuckDB's `Path` (strips the scheme, folds `.`, `..` and empty segments, percent-decodes; any other path comes back byte-identical), and then calls `cucascade::io::open_datasource`. The `fs_cache` generations key on object identity, and the `metadata_store` keys on normalized path and parser profile while checking that identity, so normalization avoids path aliases in the metadata index. cuCascade's own `strip_file_scheme` strips the scheme and percent-decodes but does not fold segments.
- **`[uring_gauges]` sampler.** When the default context is a `uring_ioctx`, the scan manager owns a `uring_gauges_sampler` (`src/scan_manager/uring_gauges_sampler.hpp`): a thread named `uring_gauges` that wakes every 250 ms and, only while the log sink accepts DEBUG, polls `uring_ioctx::reactor_gauges()` and logs one line per non-idle reactor — `[uring_gauges] reactor=… inflight=… max_inflight=… pending_ops=… active_slices=… queued_requests=… queued_low=… queued_MiB=… started=… preemptions=… MiB_s=…`, then the high-tier (`hq_*`) and low-tier (`lq_*`) queue-delay windows: count, sum and max in ms, and the non-empty log2-µs histogram buckets. Above DEBUG it costs a timed wakeup and does not reset the reactors' gauge windows. The scan manager stops it in `stop()`, before the contexts are released. REST contexts have no gauges. The default context's startup DEBUG line reports `n_reactors`, `slices_per_pass` and `range_batch_slices`.

### Read path

A scan resolves each file to a context — `split_provider` receives `ioctx_for_path` as a `sirius::io::ioctx_resolver` (`src/io/ioctx_resolver.hpp`) — and opens it with `sirius::io::open_datasource`. The backend creates an `io_object` (a local file's descriptors; for S3 a HEAD, or a suffix GET under the footer-probe hint) and `cucascade::io::open_datasource` wraps it in a `cucascade::io::datasource` bound to the context. Each cuDF read on the datasource forwards to the context:

- With an `fs_cache`, `host_read` / `device_read` ask the cache to classify every requested chunk. Resident pieces are copied from pinned host chunks, loadable pieces become cache-backed `prepared_io_slice`s, and gaps become ordinary prepared slices; the mixed batch is then dispatched through the context's asynchronous backend hook.
- Without one, the read becomes prepared slices directly. That is the case under `cache.mode: none` (uring reads with `O_DIRECT`), under `cache.mode: os` (uring reads buffered through the OS page cache), and always for cuFile (cuFile registers the file's `O_DIRECT` descriptor when the filesystem gives one, whatever the cache mode). For native reads under `os` the readahead stays enabled by configuration, but it has no pinned cache to fill: `fadvise` does nothing on a context without an `fs_cache`.

One `grouped_coordinator` owns the future of a logical read across all its grouped requests and physical operations. The future resolves, or reports the first error, only after every published operation has settled. A cache fill publishes its chunks when its own operation completes, so a later failure does not discard completed cache data.

### Backends

| Backend | Context | Scheme | Notes |
|---------|---------|--------|-------|
| io_uring | `uring::uring_ioctx` (a `templated_ioctx<uring_reactor>`) | local files | `uring_n_reactors` read reactors spread over the GPUs and one lazily started write reactor per GPU, each one worker thread pinned to the GPU's NUMA node with one ring and a 64 MiB pinned staging budget. A reactor chooses 256 KiB–16 MiB operations; compatible operations use `O_DIRECT`, with buffered fallback for unsupported or misaligned remainders (and buffered reads throughout under `cache.mode: os`). |
| REST / object store | `rest::rest_ioctx` (a `templated_ioctx<rest_reactor>`) | `s3://` | `rest_n_reactors` reactors (`0` = NIC-sized), each one worker thread with its own io_uring ring and up to `rest.max_connections` HTTP/1.1 connections; physical GETs of 4–16 MiB by default (`rest.min_segment_bytes` / `rest.max_segment_bytes`). See [S3 / Object-Store Backend](#s3--object-store-backend). |
| cuFile | `cufile::cufile_ioctx` | local regular files | One reactor per GPU in `cufile.devices` (default: the GPU Sirius reads into), pinned to the CPUs of the GPU's NUMA node. A reactor has `cufile.lanes` read lanes and as many write lanes; each lane issues synchronous `cuFileRead` / `cuFileWrite` calls through its slot of a registered GPU arena. Host I/O goes through a host-only io_uring reactor. No `fs_cache` or scan readahead, regardless of cache mode. |
| GPUDirect Storage | `sirius::io::gds::gds_ioctx` (in Sirius, `src/io/gds/`) | local files | cuFile reads straight into GPU memory, in `task_size` pieces on its own thread pool. No reactors, no `fs_cache`. See [GPUDirect Storage backend](#gpudirect-storage-backend). |

A new backend is added in cuCascade (a reactor satisfying its `io_reactor_c` concept, plus a registry entry); on the Sirius side it then needs a case in the switches over `io_context_type`.

### GPUDirect Storage backend

**Files:** `src/io/gds/gds_ioctx.{hpp,cpp}`, `gds_stats.{hpp,cpp}`, `gds_config.hpp`; `test/io/gds_probe.cpp`; `scripts/gds/`

`backend: gds` makes `gds_ioctx` the scan manager's default context. It is the one backend that lives in Sirius rather than in cuCascade. With `native`, file bytes go to pinned host memory and are then copied to the GPU; here cuFile moves them from the file into the GPU buffer cuDF allocated. The Parquet reader is the same: cuDF calls `device_read_async` once per column chunk and waits for all of them.

- **Reads.** A device read returns at once. It is cut into pieces of `gds.task_size`, and each piece is one blocking `kvikio::FileHandle::read` (`cuFileRead`) on a pool of `gds.num_threads` threads; the future settles when the last piece returns. This is what `kvikio::FileHandle::pread` does, which cuDF's own file source uses. Before queuing, the calling thread waits for the destination's CUDA stream, because `cuFileRead` is not stream-ordered. Host reads (footers) are plain `pread`.
- **Routing.** cuCascade has no backend of its own for `gds`: `to_io_config()` keeps its registry `native`, which resolves local paths to `io_context_type::uring`, and `gds_ioctx` reports that type. Both are needed: `ioctx_for_type` returns the default context only on a type match, and otherwise local paths would get a `uring_ioctx` and be read through io_uring without a word. `s3://` paths get the REST context, as under `native`.
- **Start-up check.** The constructor asks cuFile whether GDS is available and whether cuFile may fall back to POSIX reads. With `gds.require` it throws if GDS is unavailable or the fallback is allowed. It logs one `[gds] cuFile ready: …` line.
- **Proof per query.** At query cleanup the scan manager logs `[gds] query=… device_bytes=… cufile_reads=… nvfs_reads=… posix_reads=… node_mmap_delta=… GB/s=… held_reads=… verdict=gds|posix|mixed|none`. The read counts are cuFile's own per-GPU statistics (`cuFileGetStatsL3`); `node_mmap_delta` is the `Mmap` count of `/proc/driver/nvidia-fs/stats`, which rises only under GDS. Both are wider than one query: per process and per node. cuFile serves reads of a few KiB (a tiny file, a file's tail) through POSIX even under GDS, so a few POSIX reads are normal. With `gds.require`, the context checks cuFile's counters once a second and fails reads when, after the first GiB, most reads went through POSIX.
- **Rate cap.** With `gds.max_gb_per_s` set, a thread waits before each cuFile read so that the process starts no more than that many bytes a second. The wait counts as waiting for a thread, not as time inside a read, so the watchdog and the slow-read check do not see it. GPFS serves data not read lately at about 1.2 GB/s per thread and data read lately at about 3: more threads help the first, and the cap keeps the second below the NIC rate at which storage rails stalled.
- **Slow reads.** When reads stay slower than `gds.slow_read_ms_per_mib` for two seconds, the context stops issuing reads and queries fail with "GDS reads slowed down". Healthy reads on GPFS take 0.8–1.2 ms per MiB; on a path that was going bad they took 10–62.
- **Held reads.** A healthy read takes milliseconds, so one in flight for a second is held by the storage path. While any is, the log gets one line a second: `[gds] held: N reads have not returned, the oldest a cuFile read for … s (… bytes at … of <file>); GB/s received per RDMA port: mlx5_0=… mlx5_1=…`. The rates come from `/sys/class/infiniband/*/ports/1/counters/port_rcv_data`; a storage port near zero while the others carry data is the rail that stopped. A held read that returns logs `[gds] held: a cuFile read returned after … s: worker …, … bytes at … of <file>` and counts in `held_reads` of the query's line. These lines, and the watchdog's other lines before it declares a read stuck, are written by a thread of their own: the log may sit on the filesystem that stopped answering, and neither the watchdog nor a read thread may wait for a log call.
- **Stalls.** cuFile reads cannot be cancelled. A watchdog thread times every read in flight; past `gds.read_timeout_s` the process exits with status 70, and the launcher does not start that rank again. It exits rather than failing the query because a failed request frees buffers the stuck read still writes to; an earlier version did that, and the rank crashed inside cuFile and was restarted onto the same path. The exit does not depend on the log: once a read is declared stuck the process ends within five seconds even if every log call blocks.
- **First run on a machine.** `gds_probe` (built to `build/release/test/io/gds_probe`) issues the same cuFile calls outside the engine, from one 16 MiB read upward, and reports cuFile's counters; `scripts/gds/gds_probe.sbatch` runs it in five growing steps with `scripts/gds/fs_watchdog.sh` watching the filesystem. Run that before a query.

### Local cuFile Reads

`scan_manager.backend: cufile` selects cuCascade's cuFile context for local
regular files; it does not replace the native REST backend. S3 reads,
LIST and globs remain on REST.
See [cuFile configuration](configuration.md#scan_managercufile--local-cufile-reads-iocufileconfighpp)
for a YAML example and all read tunables.

The scan manager builds a `cufile::cufile_ioctx` with one reactor per GPU in
`cufile.devices`, which defaults to (and must list exactly) the GPUs Sirius reads into
rather than every visible GPU. Each GPU has an arena of
`(cufile.read_slots_per_lane + 1) x cufile.lanes x cufile.lane_bytes` of `cudaMalloc`
memory registered with cuFile (per slot by default), and a reactor has two sets of
`cufile.lanes` lanes, one reading and one writing. A lane is a thread, pinned to the CPUs
of the GPU's NUMA node, that takes one slot of the arena and blocks in one synchronous
`cuFileRead` / `cuFileWrite` at a time, so the lane count is the GPU's queue depth. The
arena lives
outside RMM for the life of the process; `SiriusContext::initialize` reserves it
(`reserve_cufile_arenas`) before the GPU memory pools claim the device, for cuFile scans
and for spills to a DISK space with `allow_gds: true` on a GDS mount.

A device read is cut on the submitting thread into 4 KiB-aligned segments of at most
`lane_bytes` (8 MiB); the destinations of one request that lie within
`coalesce_gap_bytes` of each other share a segment. A lane reads the segment into its
slot, never past the end of the file, and copies each destination's bytes out
device-to-device on a stream of the segment's own; a completion thread frees the slot once
the copies are done.
Coalescing is per request, so `scan_manager.cufile_bulk_read` (default `on`)
sends cuFile scans down the bulk route of `materialize_parquet`: one vectored
`device_read_ranges_async` per file per split, decoded by cuDF's hybrid scan reader, as REST
scans are; the files of a multi-file split are read together, after the worker's stream
has drained (so no read holds arena slots behind the previous split's decode). The scan
manager registers its cuFile context for that route
(`sirius::io::bulk_read_registration`), and `sirius::io::prefers_bulk_read` is the one
decision both `prefers_bulk_materialize` and the Iceberg reader-position eligibility read.
With the knob `off` the scan keeps cuDF's general reader, which issues one
`device_read_async` per contiguous run of column chunks, so runs are split into segments
but never coalesced with each other.

A device read is ordered after the work already queued on the caller's stream, through
an event recorded on the submitting thread. Completion is host-observed: the read future
settles only when the destination is ready. Host reads go through a host-only io_uring
reactor the cuFile reactor owns. A file cuFile could not register moves its device bytes
through a pinned host bounce buffer of the lane (`pread` / `pwrite`) instead. Neither
cache mode nor an explicit readahead budget enables cuFile scan readahead. To inspect
`cufile.log`, configure cuFile's JSON logging settings via `CUFILE_ENV_PATH_JSON` before
first initialization; see the configuration section above.

### S3 / Object-Store Backend

**Files:** Sirius: `src/io/s3/sirius_httpfs.{hpp,cpp}`, `src/scan_manager/sirius_scan_manager.cpp` (routing, `describe_parquet`), `src/op/scan/parquet_gpu_ingestible.cpp`; cuCascade: `cucascade/include/cucascade/io/rest/`

cuCascade's `rest::rest_ioctx` handles `s3://` paths for AWS S3 and compatible stores such as MinIO. The `gs://` and `azure://` schemes that cuCascade's `uri_parser` parses have no backend. Raw `http://` / `https://` input paths are explicitly rejected: use `s3://bucket/key` with an HTTP(S) object-store endpoint instead. There is no fallback or catch-all. DuckDB uses Sirius's read-only `sirius_httpfs` to bind transparent `read_parquet('s3://...')` queries, while scan-manager callers open the same path directly through the registry. S3 scans require GPU execution and have no DuckDB CPU fallback.

For an explicit `gpu_execution` call, the S3 SQL rewrite uses the internal single-URI `sirius_read_parquet` function. Its virtual-column callback exposes the same IDs and types as native Parquet: `filename` (VARCHAR), `file_index` (UBIGINT), and `file_row_number` (BIGINT). Explicit references can project or filter these columns; `SELECT *` excludes them, and same-named physical columns retain their physical identity. The filename is the bound S3 URI. Transparent SQL continues to use the native binder, including its glob expansion. The strict `pixi run make s3-test` gate exercises both entries with fallback disabled; the default test suite covers registration and the internal binder with local fixtures but does not start the managed SeaweedFS backend.

**Key semantics.** The key portion of an `s3://` URI is literal text. `uri_parser` does not percent-decode it or split it at `?` or `#`; SigV4 applies RFC 3986 encoding when it builds the request, matching AWS CLI behavior. So `s3://bucket/my%20file.parquet` addresses the key `my%20file.parquet`; use an actual space to address `my file.parquet`.

DuckDB still decodes Hive partition values, so `col=a%20b/` yields `a b`. Glob syntax is unchanged: `?` in a pattern is still a wildcard. A concrete key whose directory segment contains both `=` and a literal `?` is rejected, because DuckDB would drop that partition column; encode it as `%3F`. A `?` in the final filename is allowed.

**Opening objects.** A generic open issues a blocking HEAD to obtain the object size. A `parquet_footer_probe` open uses a suffix-range GET to obtain both the size and the footer bytes; those bytes stay on the resulting `rest_io_object` and serve the binder's footer reads. If the suffix response cannot be used, the open falls back to HEAD. Parsed footer metadata is stored separately in the context's `metadata_store`.

**Object identity.** The open's strong ETag (RFC 7232 §2.3) is its cache-version validator: the `rest_io_object`'s cache id is `path + 0x1F + ETag`, so an overwrite that changes the validator gets a different cache *generation* and shares neither cached bytes nor parsed metadata with its predecessor, while an identical strong tag maps to the same generation. An open whose ETag is missing, weak (`W/`), `*`, or otherwise malformed gets an id unique to that open: it caches within itself only. So does every open with a known size, which is how list-driven (globbed) parquet files are opened: LIST does not carry the ETag into the open, so those opens share no cached bytes or parsed footers across opens and their GETs are unconditional. `rest_io_object::is_strong_tag()` and `generation_key()` expose the rule.

Every range GET for a strong-validator open carries `If-Match: <ETag>`. On an accepted data response (`206`, or a full-object `200`) the response ETag must equal the open's; a `412`, or a missing, weak, or different tag, fails the read with `cucascade::io::object_changed_error` (`object_path()`, `expected_tag()`, `observed_tag()`). Nothing from such a response is published, the failure is terminal rather than retried, and a transient retry (`503`) resends the same condition. The parquet scan reports it as an `object_changed` failure; credential failures remain `reader_io`. Opens without a strong validator read unconditionally and offer no snapshot consistency across their GETs. A prefetch that fails this way keeps its exception on the request; `cucascade::io::datasource::prefetch_failure()` returns it, already set when the completion callback runs. Cache hits and footer-stash hits do not revalidate against the store.

**Reads.** Each REST reactor runs its own worker thread over an io_uring ring driving native HTTP/1.1 keep-alive connections, up to `rest.max_connections` per reactor (default 128 with kTLS loaded, 64 without). For HTTPS endpoints, the default `tls.ktls: prefer` installs kernel TLS (kTLS) when the kernel accepts the keys and otherwise uses the built-in user-space record layer; `require` fails if kTLS cannot be installed, while `disable` keeps TLS in user space. The reactor sizes each physical GET as its queued backlog divided by its free connections, clamped to [`rest.min_segment_bytes`, `rest.max_segment_bytes`] (4–16 MiB by default); fragmented cache fills are grouped only at whole cache-chunk boundaries. Transient failures (HTTP 408/429/5xx, short reads, transport errors) retry with exponential backoff and jitter or a numeric `Retry-After`. The response's `Content-Range` and exact byte count are checked before an operation completes. HEAD, LIST, and footer-probe requests are synchronous: the calling thread blocks while the request runs on a REST reactor's own connections, or, when no reactor is running, on a private transport on a short-lived helper thread (io_uring never runs on the caller's thread). They share the pool's DNS resolver, and its TLS session cache when `rest.tls.session_cache` is on (off by default; it resumes TLS 1.2 sessions, and TLS 1.3 sessions only on `user_space_rx: library` connections).

**Pool.** Connections follow libcurl's pool rules: a pooled connection is reused only while idle for less than `rest.conn_max_age_s` (20 s) and quiet, otherwise it is replaced in its slot when a request needs it; a request that fails on a reused connection before any response byte is retried once on a fresh connection; TCP keepalive and `TCP_NODELAY` are on; every close is an RST (`rest.close_with_rst`). At query start the scan manager warms the pool of each scanned bucket (one zero-key LIST per idle slot on a fresh connection; a repeat of the last bucket warmed on that REST context within `conn_max_age_s` is skipped, so alternating buckets re-warm); nothing else is sent while idle unless `rest.upkeep_http1` is on. On jumbo-frame networks `rest.min_mtu` resets connections that negotiated small TCP segments, which would cost per-byte decryption time, and retries the next address (bounded by `rest.mtu_reject_max_attempts`). The pool's counters, including MTU rejects and fallbacks and the observed MSS range, are in `rest_ioctx::stats()`.

S3 has no direct-to-device transport in this backend. Device reads allocate enough page-aligned, pinned CuCascade blocks for each physical operation, scatter the GET into them, then issue `cudaMemcpyAsync`. The staging owner remains alive through retries and until a CUDA event reports completion; only then are cache chunks published and the coordinator credit settled. Reads into caller-provided contiguous host memory do not allocate staging.

**LIST and glob expansion.** `sirius_httpfs` expands S3 globs with paginated `ListObjectsV2` requests. It sends the longest static directory prefix to S3, then applies the remaining pattern locally. `*`, `?`, and `[...]` match within one path segment; a segment equal to `**` can cross directories. Bucket wildcards are rejected.

Pages are processed as they arrive, so listing memory is bounded by one page plus the matches retained for DuckDB. `list_max_scanned` limits inspected objects and `list_max_matches` limits retained matches. Reaching either limit raises an error instead of returning an incomplete file list. Results are sorted by URI, and LIST metadata lets globbed parquet files use the footer-probe open without a separate HEAD.

**DuckDB's external file cache.** What DuckDB reads through `sirius_httpfs` passes through DuckDB's external file cache (EFC). By default (`scan_manager.httpfs_external_file_cache: true`) DuckDB may fetch an object no larger than its remote cache block whole (2 MiB by default), which after a footer probe requires another data GET when the whole-file range is not already in the stash, and it can serve a later read of the unchanged object from the cache, so a query that runs again in the same process does not fetch the same footers again. With `false` the file system reports a freshness deadline that forbids reuse: DuckDB requests the needed ranges and retains no EFC byte blocks; the probe stash and metadata caches remain separate, and a planning that reads an Iceberg Parquet position-delete file through the CPU reader can fetch the same bytes again. `false` suits many small objects, where the extra GET after each footer probe costs more than reuse saves. The ETag and size the file system reports are the same either way, and DuckDB's own validation of them is unaffected. The policy is taken when a file is opened, so it belongs in the configuration the database starts with. GPU Parquet column-data reads use cuCascade directly; bind-time footer reads, the footer-statistics pass with `sirius_analyze_parquet` and `pin_table`, and the CPU Parquet delete reader use this file-system path.

**Authorization.** cuCascade's `request_authorizer` signs each request attempt and returns the request URL and headers. LIST uses the separate `authorize_list` entry point, which custom authorizers must implement if they support glob expansion.

Sirius registers its own `CREATE SECRET (TYPE SIRIUS_S3, ...)` type, so this workflow does not require DuckDB's httpfs extension. It also accepts httpfs `TYPE S3` secrets when that extension is available. For each S3 bind, open, and glob, Sirius selects the best path-scoped `SIRIUS_S3` secret first, then an `S3` secret if no `SIRIUS_S3` secret matches, then the programmatically set `object_store_config` if neither matches. An invalid matching secret or failed S3 request is an error, not a reason to try another credential source. A selected secret must use `PROVIDER CONFIG` and contain non-empty `KEY_ID` and `SECRET`; partial, refresh-enabled, and non-static secrets fail without falling back to the programmatic config. The one exception is the transaction-scoped secret the Iceberg extension creates from credentials a REST catalog vends (provider `iceberg`): Sirius uses it as a static snapshot for the statement and never refreshes it, so a statement that outlives the credentials fails. A Sirius internal connection also consults the transaction of the statement that opened it and keeps the more specific secret, because vended credentials exist only there. `SESSION_TOKEN`, `REGION`, and `ENDPOINT` also come only from that selected secret: missing session token means no token, missing region defaults to `us-east-1`, and missing endpoint derives the regional AWS endpoint. `USE_SSL` and `VERIFY_SSL` map to endpoint transport and TLS certificate verification. Secret replacement therefore affects subsequent S3 operations on the same connection. Resolved config snapshots retain the credential fields needed by REST signing; Sirius does not retain the DuckDB secret object or its catalog name in bind data. Sirius currently supports only `URL_STYLE 'path'`; request-changing options such as requester-pays, proxies, extra headers, SSE/KMS, and URL compatibility mode are rejected when enabled. Other explicit URL styles fail clearly. Secret values are not included in Sirius diagnostics.

For example, a scoped Sirius secret supplies credentials directly to a normal Parquet scan:

```sql
CREATE SECRET project_s3 (
  TYPE SIRIUS_S3,
  PROVIDER CONFIG,
  SCOPE 's3://analytics-bucket/curated/',
  KEY_ID 'ACCESS_KEY',
  SECRET 'SECRET_KEY',
  REGION 'us-west-2'
);

SELECT count(*)
FROM read_parquet('s3://analytics-bucket/curated/events.parquet');
```

| Authorizer | Mechanism |
|------------|-----------|
| `sigv4_presigned_authorizer` | SigV4 credentials in the query string. This is the default. |
| `sigv4_header_authorizer` | A plain URL with signed `Authorization` and `x-amz-*` headers. |

A configuration resolved from a secret keeps the programmatic configuration's signing mode, presigned by default; `SET sirius_s3_header_signing = true` selects header signing for it, for endpoints that refuse presigned URLs. Both authorizers use path-style URLs and support temporary credentials. The session token is signed as a header in header mode and as a query parameter in presigned mode. Custom authorizers can use another credential source or return broker-issued URLs.

**Configuration.** C++ callers can set `cucascade::io::object_store_config` through `sirius_config::set_object_store_config()` before scan-manager initialization. It supplies an in-memory endpoint, region, static credentials, optional session token, signing mode, and TLS settings when no scoped secret matches. This configuration cannot be loaded from YAML. `TYPE SIRIUS_S3, PROVIDER CONFIG` secrets supply a static key pair and optional session token without httpfs; httpfs `TYPE S3, PROVIDER CONFIG` secrets work too when installed. Credential-chain providers, SSO, automatic refresh, environment variables, AWS profiles, and IMDS are not consumed by Sirius. A custom authorizer can implement those sources. If the selected secret is incomplete, Sirius reports an error; without a secret, missing fallback endpoint, region, or static keys leaves no REST context, the scan manager logs which `object_store` fields are empty, and the S3 read fails.

**Scoped configs.** A resolved secret is installed into the scan manager's `sirius::io::scoped_object_store_configs` (`src/io/scoped_object_store_configs.hpp`) under the path's scope, as an immutable snapshot with its own id. Routed contexts are keyed by backend type and snapshot id, so paths with different credentials get different REST contexts. The registry holds only the default config, so a scoped context is built through a throwaway `io_context_registry` over a copy of the scan-manager config with the scoped `object_store`; the registry's constructor only registers the backend factories. Replacing a scope's secret publishes a new id and retires the superseded context, which in-flight users keep alive. A scoped build that fails is reported once per snapshot. A planned scan keeps the snapshot its statement resolved for each file and opens with it, so another connection that resolves the same path differently does not change which credentials serve the scan. If no path maps to that snapshot any more, the query builds a context for it and releases it when its scans end. The bind of `sirius_read_parquet` and the LIST of a glob use the snapshot they installed in the same way. A path that is never planned again keeps its snapshot, and so its context. The idle ones beyond `kMaxIdleRestContexts`, least recently used first, are dropped when a new REST context is built and when one of these readers lets its contexts go: the scans of a query, a file handle that DuckDB opened through `sirius_httpfs`, a Parquet-tier pin (removed, replaced or dropped by a cache reset), and the plan-time load of an Iceberg scan's equality deletes. One that a datasource or a query still holds is not idle. Readers that hold their contexts together, such as the scans of one query, leave the excess only once they end. Dropped contexts are destroyed outside the scan manager's routing locks. A dropped context is rebuilt, with cold connections and an empty footer cache, when one of its paths is opened again.

Connection limits, GET-size bounds, the logical merge-gap hint, footer-probe size, retry budgets, the connection pool, TLS policy, reactor placement, and LIST caps live in cuCascade's `rest::config` (defaults in `cucascade/include/cucascade/io/rest/config.hpp`); Sirius exposes them as the [REST and TLS YAML controls](configuration.md#scan_managerrest--rest--s3-backend-iorestconfighpp). `merge_max_gap` is a logical cache/read-planner hint, not a physical GET-segmentation control. `request_timeout_s` bounds control requests (`0` = no limit) and is the base of the presigned-URL lifetime (plus 60 s; 300 s when `0`). Async data requests retry transient transport and HTTP failures, with a separate bounded retry for HTTP 403. Control requests treat HTTP 403 as terminal. REST requires usable io_uring (Linux 6.1+); a container seccomp policy or `kernel.io_uring_disabled` makes S3 unavailable, and there is no libcurl fallback.

### Cache Seam

Under `cache.mode: cucs`, each context whose backend can use it gets a `cache::fs_cache`, and `cucascade::io::datasource` forwards reads to it. The cache resolves hits immediately, claims missing chunks, and builds `prepared_io_slice`s that describe the caller's logical range plus contiguous host memory, cache fragments, and/or a device destination. It dispatches misses through the context's asynchronous backend hook; reactors see only this prepared buffer shape and a per-slice completion callback, not cache lookup policy.

A cache is attached only when the backend can benefit from it — `ioctx::can_use_fs_cache()` is true iff the backend supports vectored host reads or staged host-to-device reads (uring and REST do, cuFile does not). The backend's staging block size must also equal the cache chunk size; otherwise cuCascade runs the context without a cache, and Sirius logs a WARN.

The cache does two things beyond classic prefetch:

- **Partial reads.** A `device_read` over a range whose chunks are only partially cached copies the cached chunks straight to device and completes the rest from the backend in the same call, instead of treating a partial overlap as a miss.
- **Populate-on-read.** On a backend that supports staged host-to-device reads, an uncached chunk being read for the device can be loaded into a cache buffer (file → cache chunk → device) and published to the cache, so the next read of the same chunk is a hit — caching as a side effect of reading, like an OS page cache. A piece the cache cannot load is read through the backend's own staging and left uncached.

Separately from the `fs_cache`, the ioctx always exposes a `metadata_store` so parsed file metadata (e.g. a parquet footer) survives across scans of the same object generation regardless of whether prefetching is wired up. The resident store has one entry per exact path and parser profile; the entry carries the object identity and the opened object's identity must match before reuse. For local files, the reusable identity is `{device, inode, size, ctime_ns}` captured from the opened descriptor. A same-inode in-place rewrite that preserves that tuple can therefore reuse older raw bytes or a parsed footer; local inputs are required to be immutable during a scan and should be updated by atomic replacement, which produces a new descriptor identity. A normal hit performs one exact index lookup and an identity check; there is no recency update or LRU scan. `has_path()` is only an *open hint* (skip the footer probe when some generation's footer is known); a path-level reverse index is used only to invalidate profiles when that path's identity changes. There is currently no per-statement opt-out for cross-statement local footer/byte reuse; an opt-out can be revisited with the retention owner after #209/#2108. HOST/runtime residency budgets, byte accounting, eviction limits, and their diagnostics remain a follow-up owned by the finalized cuCascade IO lifecycle in #2108, after the #209/#2108 identity-header handoff. The metadata store keeps the existing ioctx-scoped residency behavior and does not claim those bounds are implemented here.

**fadvise protocol.** `cucascade::io::datasource::fadvise(ranges, dev_id)` registers a scan range set and stashes its `cache_handle`. The readahead manager later drives that handle through allocation and asynchronous prefetch, which the cache issues as `prefetch`-class reads; the consumer stage records when reading begins so stale work can be refused or awaited instead of issuing duplicate I/O.

Metadata opens advance a per-path observation fence using the existing monotonic `open_generation`; an unchanged identity keeps its cached artifact. A producer for a superseded identity can finish for its callers but cannot republish into the index. Concurrent misses for the same path, identity and parser profile share one result or exception; a failed flight is removed so a later request can retry. The store's stop-token wait cancels only that waiter, leaving the producer and other waiters intact. `statistics()` and `describe_metadata_store()` expose hits, misses, joined waits, builds, failures, cancelled waiters, stale publications and in-flight work. The dump also lists entry keys, identities, generations and holder counts. These are event counts and ownership diagnostics, not memory budgets.

#### HOST downgrade reclaim

HOST downgrade executors reclaim only cache bytes above the prefetch reservation on their
own NUMA space: `reclaim(mode, min(deficit, releasable_bytes(numa)), numa)`. Before
repository/task spilling they use `reclaim_mode::idle`; only if a known byte target remains
unmet after dispatched spills settle do they use `reclaim_mode::forced`. Predicate-only
requests use an unbounded deficit, still capped at releasable bytes. Credit is capped at the
pre-pass releasable snapshot, since only overflow above the reservation relieves HOST
pressure. A pass reclaims at most the overflow's worth of chunks, so the cache keeps at least
its reservation, apart from the race below. `fs_cache::reclaim` does not distinguish overflow
chunks from the rest; it only stops at the byte target.

With no DISK target, the executor skips repository and task spilling, since there is nowhere
to convert into. A cache with no overflow makes the HOST monitor back off. A monitor request
that frees nothing, because all overflow is pinned or loading, delays the next one, doubling
from `monitor_period` up to `max(monitor_period, 1 s)`.

The credit is an estimate, not the allocator's release. The snapshot is not coordinated with
the cache's background evictor or other reclaimers. If one of them returns the overflow first,
the pass frees chunks inside the reservation, which relieve nothing, and still credits up to the
snapshot. The request can then stop early, or tell an external `request_free_memory` caller
about bytes HOST did not get back. While pressure remains, the monitor issues another request
on its next period. An exact credit needs cuCascade to report the bytes its allocator released;
a before/after snapshot in Sirius races the same way.

Idle reclaim preserves subscribed chunks; forced reclaim may discard their cached staging
buffers, including the chunks of a `pin_table(..., tier => 'parquet')` pin. Both modes leave
pinned readers and in-flight loads untouched. Only the default
local ioctx cache is bound to HOST executors; caches on routed remote contexts are not swept
by this path.

`reset_sirius_cache()` delegates to `SiriusContext::reset_caches()`: it pauses HOST processing
and monitoring, clears their borrowed cache pointers, rebuilds scan-manager caches, binds the
current local cache (or `nullptr`), and resumes the executors. Rebinding and resumption are
attempted even if rebuilding throws, so a failed reset cannot leave a dangling cache pointer.

### Cache Internals

These are cuCascade's; see `include/cucascade/io/cache/` and `src/io/cache/fs_cache.cpp` in the submodule.

- **Chunked, pinned buffer pool.** The cache caches fixed-size *chunks* of pinned host memory drawn from a `buffer_pool`, which allocates per-NUMA arenas from `fixed_size_host_memory_resource`s. The chunk size is the resource's block size (not a compile-time constant). Staging buffers for a prefetch are placed on the NUMA node closest to the target GPU, derived from the shared `topology_index`.
- **Packed atomic state machine.** Each `cached_chunk` carries a `chunk_state` that packs its 4-bit lifecycle, reader pins, populated extent, and live-subscriber count into one `atomic<uint64_t>`. Every transition is a single CAS, closing the TOCTOU gap between checking coverage and pinning or claiming a load. Before planning a read, the cache considers only handle chunks that overlap that read. It waits when an overlapping `loading` chunk belongs to the active handle prefetch; otherwise a device read uses the reactor's own staging, so unrelated and demand-owned loads do not serialize behind the prefetch.
- **Request fan-in.** A `grouped_coordinator` (`io/io_request.hpp`) tracks the physical operations for one logical request and fulfills one `semi_future` after they settle, reporting the first error safely. A physical operation publishes only its completed cache chunks, so successful segments remain cached after a later segment fails.
- **Execution and teardown.** Preparation and prefetch dispatch are driven by the readahead scheduler; the cache owns one background evictor. Cache-backed I/O and cached H2D completion retain teardown credits. Cache-hit H2D batches use one stream-ordered ticket in `cuda_event_completion_poll` instead of allocating one CUDA event per read; bounded completion waiters drain those tickets and settle futures outside CUDA callback context. Destruction closes admission and drains those credits before cache generations or pinned buffers are released.
- **No admission control in the cache.** Issuing a prefetch never blocks the calling thread: how much read-ahead is in flight is decided by `readahead_scan_manager`'s scan budget (`scan_manager.max_readahead_scans`, see [Configuration](configuration.md#scan-manager--io-configuration)), not throttled a second time here. The cache takes an `exec::completion_controller` slot per issued IO purely so teardown can wait those completions out — they write through raw `cached_chunk*` into cache generations the cache owns.
- **Evictor.** Each prefetch request is handed to the evictor thread when it is created, and its chunks become eviction candidates once its consumer is done; candidates are swept in the order their requests were created. Under `eviction: idle` the evictor reclaims every candidate that no live request still subscribes to. Under `lru` it runs only under pressure — total allocations in the pinned host memory resources (by any user) above `eviction_threshold_fraction` of their capacity, while the cache holds more than its `min_prefetching_budget_fraction` floor — or when something asked for memory back (`evict` / `evict_sync`), and if sparing subscribed chunks cannot free enough it takes those too. A chunk a reader has pinned is never reclaimed. Preparing a prefetch can wait for the evictor instead of failing on a momentarily empty pool; the readahead does.
- **Multi-GPU safe.** Device reads carry the caller's device id; the reactor sets that device before the H2D copy, and pinned chunks are portable across CUDA contexts.
- **Generations.** Cache entries are keyed by the io_object's cache id (path plus strong ETag for REST objects, path for local files) and shared-owned (`cache_generation`): the map holds one owner while a generation is current, and a `cache_handle`, an in-flight fill, a queued completion, or a cached-copy retirement holds another for as long as it may touch the generation's chunks. Admitting a newer generation of a path retires the older ones — they leave the map, keep serving their holders, and are reclaimed when the last owner releases. The evictor only borrows. `generation_count(path)` and `retired_generation_count()` expose the state. Datasources and handles must not outlive the `memory_reservation_manager`.
- **Pin saturation.** A chunk at its maximum reader-pin count is treated as a miss rather than read unpinned, so the read falls back to a direct backend read and the chunk can never be evicted under a reader.

Cache summaries report cumulative `global` counters and `last_cycle` deltas over a cache-wide
interval between refreshes, not work attributed to one query. A refresh samples each counter
once and advances the reporting baseline under one mutex; formatting and logging happen after
releasing it. The scan manager logs that same captured report. Diagnostic `summary()` calls do
not advance the baseline. Counter writers remain lock-free with respect to this mutex, so the
five counters are individually sampled rather than an atomic snapshot of an entire read.

### Constants

Header paths are relative to `cucascade/include/cucascade/`.

| Name | Location | Role |
|------|----------|------|
| `IO_BLOCK_SIZE` (4096) | `io/types.hpp` | `O_DIRECT` alignment for local-disk reads. |
| `dispatch_fanout` (2) | `io/templated_ioctx.hpp` (`next_reactor`) | A read is split across at most this many reactors: the two least-backlogged reactors of the read's class partition (rotation only breaks ties). |
| `min_dynamic_io_size` / `max_dynamic_io_size` (256 KiB / 16 MiB) | `io/uring/types.hpp` | Bounds of the physical operation size a uring reactor picks from its backlog and free staging slots. |
| chunk size | `buffer_pool::chunk_size()` (FSMR block size) | Cache / staging chunk granularity; sourced from the pinned `fixed_size_host_memory_resource`'s block size rather than a compile-time constant. |
| `eviction_threshold_fraction` / `min_prefetching_budget_fraction` | `io/cache/config.hpp` | When the pool starts evicting and the floor reserved for prefetching. |
| `use_odirect` | `io/uring/config.hpp` | Buffered-vs-`O_DIRECT` toggle, derived from `scan_manager.cache.mode`; operation size and `readv` fusion are selected dynamically from queue pressure, free slots, and the FSMR block size. |
| `merge_max_gap` / retry policy | `io/rest/config.hpp` | REST planner hint and retry tunables (see [S3 / Object-Store Backend](#s3--object-store-backend)). The reactor sizes physical GETs from backlog and free connections within `min_segment_bytes` / `max_segment_bytes` (default 4–16 MiB), not from `merge_max_gap`. |

## Complete Scan Flow

```mermaid
graph TD
    CONV[physical plan generator] -->|make_ingestible| ING["gpu_ingestible<br/>(Parquet / Iceberg / native tables)"]
    ING -->|carried by| OP[sirius_gpu_scan_operator GPU_SCAN]

    SM[sirius_scan_manager.prepare_for_query] -->|cache miss| SP["split_provider<br/>(composes ingestible)"]
    SM -->|pinned-cache hit| DBP[cached_databatch_provider]

    SP -->|make_preparation_sources| SEQ["preparation_coordinator<br/>Parquet / readers: shared pool or dedicated thread<br/>other metadata: query owner"]
    SEQ -->|metadata jobs| DISP[dispatcher thread pool]
    SEQ -->|provider jobs| Q["query owner<br/>await_query_completion / advance"]
    SEQ -->|native reader jobs| N[native_reader_executor]
    DISP -->|scan_info| SEQ
    Q -->|detached scan_info| SEQ
    N -->|detached scan_info| SEQ

    SEQ -->|coalesce + balance + validate + prefetch| SC["split_connector<br/>(per operator)"]
    DBP -->|resident batches| CACHE["load_balancing_scan_batch_coalescer<br/>cached worker"]
    CACHE -->|shared publication gate| SC
    SC -->|get_next_split| OP

    OP -->|get_next_task_input_data| TC[task_creator]
    TC -->|preferred_device_id| GPT[gpu_pipeline_task]
    GPT -->|execute| EX["materialize_table -> post_filter_and_project<br/>-> data_batch"]
    EX -->|pipelineable_operator_data| NEXT[downstream pipeline]
```

The physical plan generator builds a `gpu_ingestible` and parks it on the `GPU_SCAN` operator. At query prep the scan manager either serves the operator from a pinned cache (`cached_databatch_provider`) or builds a `split_provider` over the ingestible. The coordinator claims jobs from the provider and dispatches them to the declared execution domain. It coalesces returned inputs, selects a GPU and validates publication before pushing splits onto the operator's connector. Cached batches bypass preparation and use the same publication gate. The task creator turns each pulled split into a `gpu_pipeline_task` on the split's preferred GPU; `execute()` materializes, optionally post-filters/projects, and emits a `data_batch` to the downstream pipeline.

## Shared materialization components

`parquet_gpu_ingestible` and `iceberg_gpu_ingestible` share `parquet_scan_core`.
Iceberg supplies snapshot/delete applicability and delegates masking to
`positional_visibility`, using either reader positions or unfiltered input runs.
Iceberg scans without user-requested virtual columns retain unfiltered reader
output and apply interval deletion before query predicates whenever deletes are
present. They request no internal row/source indices or position workspace.
Virtual-column scans retain one cuDF read per split and request provenance on
demand; qualified reader filtering may also supply positions for delete matching.
Position demand follows the split's selected row groups. When their ranges contain
no deletes, the adapter verifies that fact against the bound delete sets and records
visibility as complete without hidden indices or a delete mask. Requested virtual
columns remain independent of this decision. This also preserves eligible reader
filtering when footer pruning removed every delete-bearing row group.
These splits capture dynamic filters at emission.
Admission and decode use that snapshot and the target device's reader capability;
pending or inapplicable filters add no internal position workspace. Late filters
remain available to downstream dynamic-filter consumers. Static reader predicates
and explicitly requested virtual columns continue to drive their own work.

`finish_materialization()` orders mapping, visibility, residual evaluation and
projection. `scan_execution_record` binds completed work to the scan contract,
generation and ordered layout. Stable conjunct IDs are assigned before reader
exclusions; static coverage, BOOL8 answer bindings, mapping, delete-set bindings
and projection remain independent. Pruning and dynamic filters do not complete
static predicates. Answers retain their slots until projection, and
`residual_filter::against_progress()` rejects unknown IDs or unavailable inputs.

Parquet reader, bulk/hybrid, mapped, metadata-only and Hive inline results use
validated producer records to execute only pending work. Resident/stolen results
use the same decisions after translating their observed decode facts; malformed
legacy answer reports retain the old fallback and report a shadow mismatch.
Invalid authoritative records fail before publication. Required and applied
delete-set identities are compared so completed deletions are skipped.

Source lineage is either original-file runs, explicit original positions, or
unavailable. Runs retain offsets across pruned row groups. Visibility requires
lineage until it has completed; it must not use pinned-input survivor rowids as
file positions. An internal INT8 carrier preserves positive cardinality for a
zero-column batch. A zero-row batch does not mean end-of-stream.

Two reusable entry points additionally exercise this finish contract:

- `materialize_mapped_parquet()` takes an immutable `field_id_mapping`, the opened
  datasource, retained footer, physical contract, and exact row groups. The mapper
  binds physical names by field ID, reorders fields, fills explicitly typed defaults,
  and permits INT32-to-INT64 or FLOAT32-to-FLOAT64 conversion only when approved at compilation. It checks
  the decoded dtype before conversion and preserves original file row positions.
  The current core profile accepts flat boolean, integer, float, and string fields.
  `materialize_mapped_parquet_runs()` coalesces compatible admitted units and flushes
  at mapping/default/original-schema boundaries. Different object identities can
  coalesce; repeated files retain repeated rows and separate lineage. The caller
  reserves decoded memory plus `additional_bytes()` for each admitted run, including
  all results retained in the returned vector. The production Iceberg adapter uses
  the same mapper under its qualified `iceberg_flat_v1` rules.
- `import_arrow_host()` converts an owned Arrow C Data record batch to independent
  GPU columns using the caller's device resource and retirement lane. Its producer,
  admission and lifetime requirements are described below.

### Arrow input contract

The qualified flat profile accepts BOOL, signed/unsigned integers, FLOAT32/64,
UTF8/large UTF8, DATE32, timezone-free timestamps (s/ms/us/ns), and DECIMAL128
(precision 1–38). Timestamp units and decimal unscaled values are preserved;
decimal scale may be negative or greater than precision, provided its negation
fits cuDF's signed 32-bit scale. Decimal values must fit the declared precision.
Nested, dictionary, extension, binary and view columns are refused; the root
record-batch struct is allowed.

Planning binds names, nullability, Arrow storage formats and destination types in
`arrow_bound_schema`. Each batch supplies an `arrow_source_profile` with full
parent allocation identities/extents, buffer spans, selected string windows,
control backing (including spare capacity), lifetime leases, and either completed
production or a retained readiness event. C Data descriptors stay on the host.
Every non-null schema metadata buffer requires a trusted readable byte length in
`arrow_metadata_lengths`; embedded lengths alone cannot prove its extent.

| Payload placement | Validation and conversion |
|---|---|
| Device | Wait on readiness in the task stream; validate on-device, copy D2D, and normalize booleans, masks and offsets with kernels. No host payload staging. |
| Pinned host | Join readiness before CPU inspection; normalize in charged pinned storage and copy H2D. |
| Pageable host | As above, with an additional charged pinned payload copy. |

Source offsets remain 64-bit where declared. String conversion rebases the selected
character window to INT32 offsets: a large parent origin is allowed, but the
selected character count must fit. String batches also need one extra destination
offset, so their row limit is one less than cuDF's maximum row count. An absent
bitmap with unknown null count means all-valid; positive null counts require a bitmap.
Zero-row batches remain data; zero-column batches retain their row count.

`arrow_push_queue` uses the positive finite `scan_task_batch_size` as its hard byte
envelope. Acquire the single shared `offered_slot` before creating a root. At most
two accepted roots plus one offered root may remain live, including empty batches.
Dequeue does not return credits; the final owner returns them after callbacks,
leases and staging retire. Capacity and terminal transitions wake waiters;
`finish()` drains queued input before EOS. Admission charges full parents, control
storage, rounded pinned staging/normalization and private destination storage.
Unique retained parent bytes are reported separately from per-root reservations.
These input credits do not bound downstream output retention.

Schema/layout/extent errors are `physical_input`. Bound-schema drift reports
`arrow_schema_drift`. On the qualified path, valid row/byte excess reports
`resource / arrow_batch_too_large`, and unavailable or overflowing envelopes
report `resource / arrow_envelope_unavailable`. Required source devices are checked
before scan input publication, and the scheduler refuses devices without an executor.

Inputs stay immutable and keep their leases through source readiness, asynchronous
reads and retries. Cancellation, failure and abandoned offers also wait for source
readiness before release callbacks; unconfirmed completion retains ownership and
the root's offered or accepted credit.
Callbacks must be thread-neutral and run outside queue locks. The staging owner
keeps its PMR alive through deallocation. After destroying outputs or unwinding,
the caller must `lane.quiesce()` before releasing the stream, output allocator or
backing reservation, or allowing CPU replay. A failed barrier never authorizes release.

`arrow_import_ingestible` reuses the shared producer/coordinator path. Its raw
execution record reports schema completion and no file-visibility requirements;
the scan consumer validates contract, generation, layout and requirements before
finishing filtering/projection. Retry keeps the same input. Legacy affine producers
retain their serial gate until final input release; their trusted-host entry point
remains available without a source profile.

`materialize_arrow_stream()` verifies a sequential source with contiguous batch
numbers and declared row/byte bounds, delivering directly to a bounded sink.
Only `nullopt` means EOS; any source, import, validation or sink failure cancels the
source. An adapter can bridge `ArrowArrayStream`, but these helpers add no public
Fragment Arrow-input API or Paimon/DuckLake reader.

A direct GPU reader can supply an owning batch to the same validator and finish
without an Arrow or CPU-vector round trip. These helpers do not register a new SQL
source adapter or relax the existing Iceberg equality-delete, snapshot or
remote-DV gates. Schema evolution is limited to the qualified flat profile described above.

## Shared GPU decoder boundary

Default Parquet decoding enters `materialize_impl` through the core's private
`default_reader::materialize` adapter; replacement GPU decoders enter through
`materialize_shared`. Both reuse the production normalization, visibility,
residual-predicate and output-assembly functions. The default reader retains its
existing completion protocol. Replacement decoders supply owned prepared input,
a program-bound mapping certificate and an owned result; the shared boundary
validates the result and retains borrowed storage until checked stream completion.
See [shared_materializer.hpp](../../src/op/scan/shared_materializer.hpp) for the adapter contract.

Canonical `row_lineage` is used only when a consumer requests it. It retains an
immutable input domain and an identity, interval or device-ordinal selection.
Composition preserves that domain; concatenation offsets by input length, including
rows removed by earlier filters. `none` and `lost` do not imply identity. External
lineage is validated and imported into private storage before reuse; reader
positions are converted on demand. Ordinary Parquet/Iceberg scans retain their
existing position and deletion representations, and native MVCC retains its separate
visibility contract. See [row_lineage.hpp](../../src/op/scan/row_lineage.hpp).

The shared [field mapper](../../src/op/scan/table_scan/field_mapper.hpp) applies the
existing name, Iceberg field-ID and flat compatibility rules. Immutable mapping
results preserve physical-check evidence and diagnostics, and distinguish field
correspondence from the reader projection, including cardinality carriers and
natural-read fallback. Preparation still reads and certifies each footer once.

Scans and the join-key checks resolve source columns by the names the table function
bound (`scan_source_names`, `src/planner/scan_source_names.hpp`), not by
`LogicalGet::names`, which holds column aliases such as `AS t(b, a)`. Multi-file binds
(`read_parquet`, `iceberg_scan`) and `sirius_read_parquet` supply the bound names; any other
bind, or one whose column count differs from the `LogicalGet`'s, falls back to
`LogicalGet::names`.

## Key Files

| File | Purpose |
|------|---------|
| `src/op/scan/sirius_gpu_scan_operator.hpp` / `src/op/scan/sirius_gpu_scan_operator.cpp` | Unified `GPU_SCAN` source operator |
| `src/op/scan/sirius_gpu_scan_operator_data.hpp` | `scan_operator_input` (fresh-read or resident-batch split) |
| `src/op/scan/gpu_ingestible.hpp` / `src/op/scan/gpu_ingestible.cpp` | `gpu_ingestible` abstraction + `materialize_table` dispatch |
| `src/op/scan/gpu_ingestible_types.hpp` | `ingestible_table_info`, `scan_info`, `filtered_table` / `filter_state` |
| `src/op/scan/parquet_gpu_ingestible.hpp` / `src/op/scan/parquet_gpu_ingestible.cpp` | Parquet facade + `make_ingestible` |
| `src/op/scan/parquet_scan_core.hpp` / `.cpp` | Shared Parquet preparation, coalescing, decode, and legacy finish bridge |
| `src/op/scan/materialization_contract.hpp` / `.cpp` | Program/batch validation and shared finish ordering |
| `src/op/scan/field_id_mapping.hpp` / `.cpp` | Per-file immutable field-ID mapping and conversion approval |
| `src/op/scan/arrow_materializer.hpp` / `.cpp` | Qualified host/device Arrow import with stream retirement |
| `src/cuda/scan/arrow_import.cu` | Device payload validation, boolean/mask expansion and offset rebasing |
| `src/op/scan/duckdb_native_gpu_ingestible.cpp` / `src/op/scan/duckdb_native_gpu_ingestible.hpp` | DuckDB-native ingestible + `duckdb_native_batch_coalescer` |
| `src/op/scan/batch_coalescer.hpp` | Coalescer interface |
| `src/op/scan/owning_table_view.hpp` | View-or-table handle with no-alloc reorder/drop/select |
| `src/op/scan/scan_plan.hpp` / `src/op/scan/scan_plan.cpp` | Index-space mapping (P/C/D/M/O), output layout, partition injection |
| `src/op/scan/parquet_schema_mapping.hpp` | Name-based DuckDB->parquet column resolution |
| `src/op/scan/row_group_metadata.hpp` | `row_group_slice` + `hybrid_scan_reader` |
| `src/op/scan/duckdb_native_metadata.hpp` / `duckdb_native_decoder.hpp` | DuckDB-native row-group walk + GPU decode |
| `src/scan_manager/sirius_scan_manager.hpp` / `.cpp` | Scan manager, `cache_entry_info`, `pinned_entry` |
| `src/scan_manager/split_provider.hpp` / `.cpp` | Concrete provider composing a `gpu_ingestible` |
| `src/scan_manager/split_connector.hpp` / `.cpp` | Blocking queue between sequencer and operator |
| `src/scan_manager/load_balancing_scan_batch_coalescer.hpp` / `.cpp` | Per-query sequencer: coalesce + balance + prefetch + push |
| `src/scan_manager/balancing_strategy.hpp` | Device-placement policy interface |
| `src/scan_manager/round_robin_strategy.hpp` / `.cpp` | Round-robin GPU placement |
| `src/scan_manager/config.hpp` | `scan_manager_config` |
| `src/scan_manager/pinned_chunk_stats.hpp` / `.cpp` | Pin-time per-chunk min/max capture, filter-safety check + prune probe |
| `src/op/scan/duckdb_mvcc_visibility.hpp` / `src/op/scan/duckdb_mvcc_visibility.cpp` | Snapshot visibility walk: delete keep-masks + pin-time DML guards |
| `src/scan_manager/mvcc_mask_job.hpp` / `src/scan_manager/mvcc_mask_job.cpp` | Per-query delete-mask jobs over pinned entries |
| `src/op/scan/duckdb_insert_delta.hpp` / `src/op/scan/duckdb_insert_delta.cpp` | Insert-delta capture + visibility count / staging-copy task bodies |
| `src/scan_manager/insert_delta_job.hpp` / `src/scan_manager/insert_delta_job.cpp` | Per-query insert-delta jobs: bundling, staging carve, per-op split cuts |
| `src/pin_table.hpp` / `src/pin_table.cpp` | `pin_table` / `unpin_table` + pin materialization |
| `src/op/scan/cached_ranges.hpp` / `src/op/scan/cached_ranges.cpp` | Sorted byte-range coalescing/lookup |
| `src/op/sirius_physical_gpu_values.hpp` / `src/op/sirius_physical_gpu_values.cpp` | `GPU_VALUES` source for `ColumnDataCollection`, empty-result, and dummy-scan inputs |
| `src/op/scan/scan_utils.cpp` | Row group pruning, filter expression conversion |
