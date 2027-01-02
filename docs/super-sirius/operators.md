# Operators

This document covers all Super Sirius physical operators, organized by category.

## Base Class

**File:** `src/op/sirius_physical_operator.hpp`

`sirius_physical_operator` is the base class for every operator.

### Pipeline Model

After pipeline finalization (see [Physical Plan Generation — Pipeline Finalization](physical-plan-generation.md#pipeline-finalization)), a pipeline's `operators` list contains **all** operators from first to last. `source` and `sink` are aliases:
- `source` = `operators[0]` (first operator)
- `sink` = last operator in the list

During task execution:
1. `compute_task()` iterates over **every** operator in `operators`, calling `execute()` on each
2. `publish_output()` then calls `sink()` on the last operator to push results to downstream ports

The executor stamps optional `delivery_metadata` onto the actual input before each `execute()`
call. It contains the original task ID and retry count, without a query ID. COPY uses that
identity within its query-local session to distinguish retries from separate CTE/UNION
deliveries of the same physical batch. See [Parquet output](parquet-output.md).

An operator's position in a pipeline is determined by `sirius_engine::initialize_internal()`. Many blocking operators appear as both the source (first) of one pipeline and the sink (last) of another — they accumulate data as a sink, then emit results as a source. See the [Operator Summary Table](#operator-summary-table) for the full per-operator breakdown.

### Key Methods

| Method | Purpose |
|--------|---------|
| `execute(input_data, stream)` | Called on **every** operator during `compute_task()`; task delivery metadata is available through `input_data.delivery()` |
| `sink(output_data, stream)` | Called on the **last** operator after `compute_task()` to push results downstream |
| `is_source()` | Whether this operator can produce data (has scan state or owns accumulated data) |
| `is_sink()` | Whether this operator has a `sink()` implementation for pushing data to downstream ports — true for unconditional sinks, or when the tree parent is a sink parent (PARTITION, BUILD_FILTER, DENSE_COUNT_JOIN) |
| `get_next_task_hint()` | Names a ready operator, reports a wait with an optional upstream producer, or returns no hint |
| `get_next_task_input_data()` | Claims input for a task or returns no input |
| `all_ports_empty()` | Checks for empty input repositories by default. Overrides can account for pending input-free work |
| `input_backlogged(port_id)` | Asks the creator to pause the producer while enough input waits on this port. Defaults to false |
| `runs_ahead_of_producer()` | Requests dispatch ahead of the pipeline producing this operator's input. Defaults to false |

The [operator header](../../src/op/sirius_physical_operator.hpp) defines the `TaskCreationHint` enum and the `task_creation_hint` struct.
See [Task Creator](task-creator.md) for the [input backlog](task-creator.md#input-backlog) contract and how these methods affect pipeline completion.

## Output ordering

Every concrete physical operator implements the pure virtual `output_order_preservation()`.
This declaration describes its local effect on logical order, independently of its pipeline role:

- `FIXED_ORDER`: establishes a global output sequence.
- `NO_ORDER`: does not preserve a global input sequence.
- `INSERTION_ORDER`: preserves the sequence supplied by its input; it does not establish one.

`operator.output_order()` resolves this property over the physical plan subtree. Defining and
order-destroying operators return their declaration directly. Preserving unary operators inherit
their child's resolved order, even if they are pipeline sources. The traversal uses `get_children()`
so collectors exposing a referenced plan participate. CTE nodes follow the consumer child, ignoring
the materialization child. Other preserving multi-input shapes are rejected rather than combining
unrelated sequences by child visitation order.

An `INSERTION_ORDER` leaf retains that result: its input sequence is external to this tree.
This is not proof that runtime batches carry positions. A planner must establish that external
contract before choosing an ordered consumer; it must not silently treat this value as `NO_ORDER`.
The analysis does not consult DuckDB's insertion-order setting or repository runtime state.

Use this analysis after the child's GPU operator expansion. `ORDER_BY` and `TOP_N` sort locally,
within a task; their expanded global result is established by `MERGE_SORT` and `MERGE_TOP_N`.
The planner can query `limit.children[0]->output_order()` before choosing a LIMIT implementation
and its pipeline boundary. The planner chooses `UNORDERED_STREAMING_LIMIT` only for a resolved `NO_ORDER`;
`FIXED_ORDER` and unresolved `INSERTION_ORDER` retain `STREAMING_LIMIT` and its full barrier.
An inline `REPLICATE` also retains that barrier: it can emit several batches per task, and
publication separates them for LIMIT's one-batch claims.

| Operator | `output_order_preservation()` |
|---|---|
| MERGE_SORT, MERGE_TOP_N | `FIXED_ORDER` |
| ORDER_BY (local sort), TOP_N (local top-N), SORT_KEY_SAMPLE, SORT_SAMPLE, SORT_PARTITION | `NO_ORDER` |
| PARTITION, CONCAT, UNION | `NO_ORDER` |
| WINDOW, REPLICATE | `NO_ORDER` |
| HASH_JOIN, NESTED_LOOP_JOIN, DENSE_COUNT_JOIN | `NO_ORDER` |
| HASH_GROUP_BY, UNGROUPED_AGGREGATE, MERGE_GROUP_BY, MERGE_AGGREGATE | `NO_ORDER` |
| GPU_SCAN, GENERATOR, UNORDERED_STREAMING_LIMIT | `NO_ORDER` |
| PROJECTION, FILTER, DYNAMIC_FILTER, BUILD_FILTER, STREAMING_LIMIT | `INSERTION_ORDER` |
| PASSTHROUGH_SINK, DISCARD_SINK, CTE, materialized RESULT_COLLECTOR | `INSERTION_ORDER` |
| TABLE_SCAN, COLUMN_DATA_SCAN (including CTE_SCAN), GPU_VALUES | `INSERTION_ORDER` |
| DUMMY_SCAN, EMPTY_RESULT | `INSERTION_ORDER` |
| STREAMING_SOURCE, STREAMING_SINK (all routing modes) | `NO_ORDER` |

Abstract intermediates (partition consumer, result collector) leave the declaration
pure virtual so concrete implementations must choose. Test-only structural placeholders use an
explicit `NO_ORDER` test double. A subclass of a concrete operator can inherit its declared
behavior; C++ pure virtual methods enforce the decision at the first concrete implementation,
not anew for every descendant. Override the declaration when a specialization changes ordering.

## Scan Operators

These operators produce data for pipelines. See [Scan](scan.md) for in-depth coverage.

### `sirius_physical_table_scan` — `TABLE_SCAN`
**File:** `src/op/sirius_physical_table_scan.hpp`

Base scan operator wrapping a DuckDB table function. Stores column IDs, projection IDs, and optional table filters for predicate pushdown. It exists only as the plan-time carrier: during plan generation it is rewritten into a `GPU_SCAN` source (see below).

### `sirius_gpu_scan_operator` — `GPU_SCAN`
**File:** `src/op/scan/sirius_gpu_scan_operator.hpp`

Unified GPU scan source operator for reading table data from storage. It carries no format-specific code: it pulls pre-built splits off a `split_connector` and delegates per-split materialization to an installed `gpu_ingestible`, one implementation per source format (`parquet_gpu_ingestible` for Parquet, `duckdb_native_gpu_ingestible` for DuckDB-native `.duckdb` tables); pinned-cache hits are served by the scan manager's `cached_databatch_provider`.

The physical plan generator rewrites a supported `TABLE_SCAN` into a `GPU_SCAN` source (`certify_table_scan`): it lowers the bind data into the appropriate `ingestible_table_info`, builds the `gpu_ingestible` with `make_ingestible`, and replaces the `TABLE_SCAN` in the plan tree, so the scan stays the source of its pipeline. Before a query runs, `sirius_scan_manager` prepares scan-side state — matching pinned-cache entries or building a `split_provider` over each operator's ingestible — and drives metadata production, split coalescing, and per-GPU balancing, pushing splits onto each operator's `split_connector`. `execute()` calls `gpu_ingestible::materialize_table` and, when a split carries filter/projection info, `gpu_ingestible::post_filter_and_project`.

See [Scan](scan.md) for the full scan subsystem (scan manager, `gpu_ingestible`, pinned-table caching, and the IO layer).

### `sirius_physical_streaming_source` — `STREAMING_SOURCE`
**File:** `src/op/sirius_physical_streaming_source.hpp`

Source operator that marks the bottom boundary of an intermediate pipeline fragment. Producers
call `push(batch)` / `close_input(sender_id)`; the operator publishes each queued
`cucascade::data_batch` into the pipeline as a `pipelineable_operator_data`, one per task. Used
only when a fragment's input arrives from another node over exchange; a leaf fragment keeps its
normal `GPU_SCAN` source.

Unlike a `GPU_SCAN` it does not own its input — batches arrive at runtime — so an empty queue means
*wait*, not *exhausted*. It holds one `exec::batch_stream`: a borrowed
`cucascade::shared_data_repository` (**the queue** — batches sit there until a task claims one,
spill-visible to the downgrade executor when the caller registered that repository with the memory
manager) bound to the stream state (sender-aware end-of-stream, the availability classification,
the `on_data` notification, and the producer-error plane).

GPU admission (`admission_bytes_per_gpu`) counts the stream among the query's inputs. A fragment
runs only once its inputs are closed (`streaming_fragment::run()` refuses an open one), so at
admission every batch of the stream is already in its repository. Admission adds up the decoded
bytes those batches report (`closed_input_bytes()`): the stream's real size, `VARCHAR` widths
included, whatever row count the fragment declared.

A stream still open at admission, which no caller produces today, falls back to the row count
its fragment declared (`declared_rows()`, from `stream_input_binding::estimated_rows`) times the
widths of its declared columns. `estimated_cardinality` cannot be used for that: an undeclared
stream plans as one row. An open stream that declared no count, or declared 0, leaves the query
unsized, and the query keeps every candidate GPU.

Key design invariants (full S1–S5 / P1–P4 in [Streaming Sessions](streaming-sessions.md#contracts-s1-s5)):
- Batches cross natively, in their current tier — no Arrow, no forced GPU upgrade.
- EOS is **sender-aware**: `close_input(sender)` is idempotent per sender, and the stream ends
  only once every *expected* sender has closed. An unexpected sender id is a defined error.
- **S1** — every batch lands in the repository before `on_data` announces it; `push()` returns
  false once the stream is terminal.
- **S2** — `fail_input` wakes a parked consumer (on_data / P4 for the engine path) for the rethrow.
- **S3** — an errored stream never reports `END_OF_STREAM` / `drained()`; exit is the rethrow.
- **S4** — `try_pull` / task input rethrows before popping queued batches.
- **S5** — `wait` then pull is not atomic; blocking loops must re-check.
- `execute()` is a pure pass-through (COLUMN_DATA_SCAN shape — no GPU work).
- `no_history_peak_memory_estimate()` returns `stats.bytes` (no extra allocation).

Hint state machine (contrast with `GPU_SCAN`: `READY{this} → drain blocking condvar → nullopt`):

```
WAITING{nullptr} ◄──── classify()=WAITING (open, empty)
      │                      ▲
      │ request dropped       │ try_pull() drains; stream still open
      │                      │
      └──► push() fires on_data ──► creator->schedule(head) ──► READY{this}
                                                                      │
                                              classify()=HAS_DATA ───┘
                                              get_next_task_input_data() pops one batch
                                              (or rethrows on error — S4)

classify()=END_OF_STREAM ──► nullopt ──► on_end_of_stream ──► pipeline finishes
```

| Stream state | `get_next_task_hint()` |
|---|---|
| `HAS_DATA` (queued or errored, open or ended) | `READY{this}` |
| `WAITING` (open, empty) | `WAITING{nullptr}` — the next `push()` re-nominates the head |
| `END_OF_STREAM` | `std::nullopt` |

`all_ports_empty()` is `stream.drained()` — a clean end only: every sender closed, queue empty, no
pending error. It drives both the task-creation loop guard and the port-less source
pipeline-finish predicate. Emptiness is evaluated under the stream's own lock — otherwise a batch
admitted between the check and the lock could be reported as end-of-stream and dropped.

**The live wake-up.** The head is scheduled once by `start_query()` and task completion only
nominates downstream consumers, so `on_data` — fired by every successful `push()` — is the only
thing that brings a dropped source back. It is deliberately not one-shot; `batch_stream::set_on_data`
explains why.

End-of-stream separately notifies the pipeline (`update_pipeline_status(false)`, via a weak
pipeline reference wired in `set_pipeline`), so an empty or late-closed stream still finishes its
pipeline — and re-arms downstream consumers — even when no task is left in flight.

**No channel-level backpressure.** Producers push into the repository and the downgrade executor
relieves memory pressure. Sirius has no upward "stop producing" signal today (hints are only
`READY` / `WAITING` / nothing), so the intended lever is per-fragment priority, not a bounded
queue.

### `sirius_physical_streaming_sink` — `STREAMING_SINK`
**File:** `src/op/sirius_physical_streaming_sink.hpp`

Terminal operator of a streaming fragment: every batch the pipeline produces is pushed into one
`exec::batch_stream` and exposed to an external consumer via `pull()` / `wait()` / `drained()`.

Where the source stands where no table exists, the sink stands where no `RESULT_COLLECTOR` exists:
the fragment's output travels through an `exec::batch_stream` over a caller-supplied output
repository rather than into a query result. It is shaped
like `RESULT_COLLECTOR` (appended to `current` in `build_pipelines`, set as the meta-pipeline sink)
so the executor places it at `operators[last]` and drives its `on_finalize_operator()` — which is
the only route to end-of-stream for the output stream.

Lifecycle:

```
sink(batch) ──► batch_stream[i].push(batch)     (per task, per destination partition)
      │
on_finalize_operator()                           (pipeline finish — the only EOS path)
      │
batch_stream[i].close(PIPELINE_SENDER)           (for every output stream i)
      │
consumers see END_OF_STREAM via wait(i) / drained(i)
```

Key design facts:
- **One sender, one finalize.** The pipeline feeding this sink is its single expected sender
  (`PIPELINE_SENDER = 0`). `on_finalize_operator()` calls `close(PIPELINE_SENDER)` on the output
  `exec::batch_stream`, which is what makes it terminal. Without `build_pipelines` placing the sink in
  `operators`, `on_finalize_operator()` is never called and every consumer blocked in `wait()`
  hangs forever with no error visible.
- **No self-nomination.** Unlike the source, the sink does not wire an `on_data` hook: its consumer
  is an external thread blocking in `wait()`, not an engine task needing re-nomination.
- **Native tier.** Batches are pushed in whatever tier they arrived — no Arrow, no forced GPU
  upgrade. A queued batch stays spillable in the repository until pulled.
- **execute() is a pass-through** (same shape as `RESULT_COLLECTOR`): it hands the batches back so
  `publish_output()` can deliver them to `sink()`. The base implementation drops them.
- **Partitioned variant (N destinations).** The second constructor takes N repositories and a
  `partition_spec` (`mode`, key columns + optional casts, validated at construction).
  `partition_mode::hash` GPU-hash-partitions each input batch and routes slice *i* into
  `_outputs[i]`, skipping empty slices. `partition_mode::broadcast` replicates every batch to all
  N outputs: output 0 gets the original handle, outputs 1..N−1 get independent `clone()`s with
  fresh `batch_id`s. Each destination has its own `exec::batch_stream` and EOS reaches all of them
  on a single `on_finalize_operator()` call. When N = 1 the spec is ignored and a native push
  bypasses routing entirely. `no_history_peak_memory_estimate()` stays 0 for N = 1. For N > 1 it is 2× the input
  for hash (hash_partition holds a reordered copy + slices) and N× the input for broadcast (the
  original + N−1 clones stay resident until each repository drains).

### `sirius_physical_generator` — `GENERATOR`
**Files:** `src/op/sirius_physical_generator.hpp`, `src/op/scan/generator/`

The source behind the `sirius_generate` table function: synthetic rows produced on the GPU, for
benchmarks and tests that need input without a file.

```sql
SELECT k, s FROM sirius_generate(
  num_batches := 8, rows_per_batch := 1000000, seed := 42,
  columns := [{name: 'k', type: 'BIGINT', dist: 'uniform', p1: 0, p2: 1000000, null_fraction: 0.0},
              {name: 's', type: 'VARCHAR', dist: 'uniform', p1: 3, p2: 9, null_fraction: 0.1}]);
```

- **Columns.** Types are INTEGER, BIGINT, DOUBLE and VARCHAR; distributions are `uniform`,
  `normal`, `zipf`, `few_distinct`, `sequential` and `sequential_desc`. What `p1`, `p2`,
  `cardinality` and `null_fraction` mean for each is in `generator_spec.hpp`. The bind rejects a
  spec the kernels would not accept.
- **Deterministic.** Every value is a hash of `(seed, batch, row, column)`, so a batch depends
  only on the spec and its index: it can be generated in any order, on any GPU, and again after
  an out-of-memory retry.
- **One task per batch.** Like GPU_VALUES the operator is an input-free source. Each task input
  is an `input_free_operator_data` whose sequence number is the batch index.
- **Only referenced columns are generated.** A column keeps the values it has in the full spec.
- **No CPU body.** The table function throws when DuckDB executes it, and its scan contract
  forbids a CPU replay, so a query that reads it runs on the GPU or fails. Sirius takes it in a
  `SELECT`, or a `COPY` in `FORMAT sirius_discard` or to per-thread Parquet files; any other
  statement (`CREATE TABLE AS`, `INSERT`, a `COPY` to another format) stays on DuckDB and fails
  with an error that says so.

### `sirius_physical_dummy_scan` — `DUMMY_SCAN`
**File:** `src/op/sirius_physical_dummy_scan.hpp`

Generates a single empty row for constant queries (e.g., `SELECT 1+2`).

### `sirius_physical_column_data_scan` — `COLUMN_DATA_SCAN` / `CTE_SCAN`
**File:** `src/op/sirius_physical_column_data_scan.hpp`

A scan of rows produced elsewhere in the plan. What it holds depends on its type:

- `COLUMN_DATA_SCAN` holds a host `ColumnDataCollection` of constant rows (`VALUES`). The plan generator replaces it with `GPU_VALUES`, so it never executes.
- `CTE_SCAN` holds no data. It is routing-only: the pipeline builder wires the CTE's batches to the scan's parent, and the scan is never added to a pipeline's operator list.

## Streaming Operators

These operators process data in a single pass without buffering.

### `sirius_physical_filter` — `FILTER`
**File:** `src/op/sirius_physical_filter.hpp`

Applies a predicate expression to filter rows.

- **GPU execution:** `expression_evaluator::select(batch)` — evaluates the boolean expression and compacts rows using cuDF filtering
- **Key members:** `expression` (filter predicate)
- **Batch ordering:** Tasks may execute in any order and forward the input batch position unchanged.

### `sirius_physical_projection` — `PROJECTION`
**File:** `src/op/sirius_physical_projection.hpp`

Evaluates a list of expressions to produce output columns.

- **GPU execution:** the operator classifies each `select_list` entry as either a pure column passthrough (a `sirius::ast::reference` / BOUND_REF) or an expression that must be evaluated, then takes one of three paths per input batch:
  - **All evaluated:** `expression_evaluator::evaluate()` produces an owned `cudf::table` of new columns.
  - **All passthrough:** the output is a zero-copy `cudf::table_view` over the input columns. The output batch is a view-backed `gpu_table_representation` (see [data management](data-management.md)) whose owner is the input's `read_only_data_batch` lock, which keeps the source columns alive and read-only-pinned for the output's lifetime — no device copies.
  - **Mixed:** only the non-passthrough entries are evaluated; the output view mixes the freshly-evaluated columns with the input's passthrough columns, owned jointly by the evaluated table and the input lock.

  Only the entries that need evaluation are passed to the expression evaluator (via its `std::vector<sirius::ast::node const*>` constructor). See [expression evaluator](expression-executor.md).
- **Key members:** `select_list` (output expressions)
- **Batch ordering:** Tasks may execute in any order and forward the input batch position unchanged.

### `sirius_physical_unordered_streaming_limit` — `UNORDERED_STREAMING_LIMIT`
**File:** `src/op/sirius_physical_limit.hpp`

Used only when the expanded child's `output_order()` proves `NO_ORDER`. Runs inline without an
extra pipeline boundary. Inside `execute()`, an RAII `claim_request` reserves offset/limit rows
under a mutex using the row count after upstream filters. The mutex is released during GPU work.
After constructing and synchronizing the output, execution approves the request. Exceptions
before approval refund only that request's reserved offset and limit; retries make a fresh claim.
No batch IDs or per-input claim history are needed. A retry may select different rows, which is
valid for this unordered input.

`is_limit_exhausted()` stops further task creation only when the limit is consumed, no pending
claim can refund offset or limit rows, and at least one output has been approved. Zero-row claims
do not delay exhaustion, even if they keep overlapping on an open stream. Both approval and
rollback update this condition. The pipeline waits for all already-created tasks (including retries) before
completing. The executor's post-return diagnostics do not perform retryable GPU allocations;
changes to its retry boundary must preserve approval after all retryable work. LIMIT 0 permits an
initial task to emit an empty batch for downstream aggregates. This does not cancel independent
upstream pipelines or scan I/O. Outputs carry no positions.

### `sirius_physical_streaming_limit` — `STREAMING_LIMIT`
**File:** `src/op/sirius_physical_limit.hpp`

Implements LIMIT/OFFSET with a FULL input barrier and serialized slice claims during task creation.

- **Key members:** `_remaining_offset` and `_remaining_limit` (`size_t` counters), guarded by `_claim_mutex`.
- **Mechanism:** After the producer finishes, `get_next_task_input_data()` consumes ordered input by ascending existing position, or unordered input in FIFO order. It snapshots existing positions for ordered input, reads the batch row count with `get_batch_rows_and_bytes()`, and claims an immutable slice under `_claim_mutex`. Unknown row counts are errors. The resulting `limiting_operator_data` carries the slice and optional position; execution and retries apply that slice without claiming again.
- **Completion:** Every input batch is consumed, but offset-only and trailing unused batches are drained during task creation rather than sent to GPU tasks. Spilled trailing batches are released without restoring them to GPU memory. Already-created tasks and retries still finish normally. Both ordered and unordered input wait for the complete producer output before LIMIT starts consuming it.
- **Empty output:** If no input slice selects rows (including LIMIT 0 or an offset past all input), one task emits a 0-row batch at the retained input's position, so a downstream ungrouped aggregate still returns its row. Other empty slices need no task. DuckDB plans an uncorrelated `EXISTS` as a count over `LIMIT 1`.

### `sirius_physical_replicate` — `REPLICATE`
**File:** `src/op/sirius_physical_replicate.hpp`

Repeats each input row by a count column, then drops that column. The count is always the last input column; row `i` appears `count[i]` times, copies adjacent, in input order. The operator does not know what the count means. Today only the `EXCEPT ALL` / `INTERSECT ALL` lowering builds it (see [set operation planning](physical-plan-generation.md#set-operation-planning)).

- **GPU execution:** `plan_slices` in `gpu_replicate_impl` (`src/op/replicate/gpu_replicate_impl.cu`) takes an `INT64` prefix sum of the counts and, when byte accounting is enabled, a byte prefix weighted by `cudf::row_bit_count`. It limits each slice to `max_rows` rows and uses `max_bytes` as a byte target, which the final row may cross. `materialize` searches the count prefix for each output position to build a gather map, then copies the slice with `cudf::gather`. The planner limits each slice to `INT32_MAX` rows.
- **Output batches:** one per slice, on the input batch's memory space. An input with no copies gives one empty batch, so downstream operators still see the schema.
- **Key members:** `_output_limits` (`gpu_replicate_impl::limits`). The planner sets `max_rows` to `INT32_MAX` and `max_bytes` to the `concat_batch_bytes` target, reading 0 as no byte accounting (`SIZE_MAX`).
- **Errors:** a null or negative count, a non-integer count column, or a batch of the wrong width throws `sirius::internal_exception`. These are planner bugs, not reasons to fall back.
- **Memory:** one `execute` holds the whole expansion of its input batches, so the limits shape output batches but do not bound peak memory. A key with very many copies is still one task.

## Blocking Operators

These operators buffer input before producing output. They are both sinks and sources.

### `sirius_physical_hash_join` — `HASH_JOIN`
**File:** `src/op/sirius_physical_hash_join.hpp`, `src/op/sirius_physical_hash_join.cpp`

Three execution modes:

| Mode | When Used | cuDF API |
|------|-----------|----------|
| `STANDARD` | Default, multi-partition Cartesian product | `cudf::inner_join()`, `cudf::left_join()`, etc. |
| `BUILD_PROBE` | Up to one partition per GPU; per-GPU estimated hash-table bytes (measured build rows × 16 B) under `max_build_hash_table_bytes` AND per-GPU decoded folded build payload under `max_build_probe_resident_bytes`, build foldable to one batch | `cudf::hash_join`, `cudf::distinct_hash_join`, or `cudf::filtered_join` — built once per partition, probed many times |
| `MIXED_JOIN` | Equality plus either inequality conditions or a null-safe `IS NOT DISTINCT FROM` key (mixed with a plain `=`), on disjoint columns | `cudf::mixed_join()` with cuDF AST |

Partition count, broadcast, and BUILD_PROBE are decided together by the free function `compute_hash_join_partition_strategy()` (member wrapper: `get_partition_strategy()`), which returns a single `partition_strategy {num_partitions, broadcast, build_probe, placement}`; `placement` names the GPU each partition runs on (see [multi-GPU architecture](multi-gpu-architecture.md#partition-device-pin-for-cuco-backed-operators)). BUILD_PROBE is selected when `num_partitions <= num_gpus` (one hash table per partition, at most one partition per GPU — this reduces to the historical single-partition rule when `num_gpus == 1`), the per-GPU estimated hash table fits `max_build_hash_table_bytes`, the decoded build payload fits `max_build_probe_resident_bytes`, all build rows are measured and the full row count fits `cudf::size_type`, and the build folds to a single batch, and the join is not `RIGHT_SEMI`, `RIGHT_ANTI`, `MIXED_JOIN`, or full `OUTER` (kept-build RIGHT_SEMI/RIGHT_ANTI joins, below, take their own BUILD_PROBE rule), nor a `RIGHT` join while `stream_right_joins` is off. INNER, LEFT, SINGLE, MARK, SEMI, and ANTI joins are eligible (SEMI/ANTI/MARK build a persistent `cudf::filtered_join` on the right and stream left probe batches), and so is a `RIGHT` join on equalities (see **Streamed RIGHT join** below); MARK follows the SEMI rule (see [MARK joins](#mark-joins) for how its global NULL rule survives partitioning). A correlated MARK slot can hold three tables over its build rows and a copy of up to its whole build (see [MARK joins](#mark-joins)), so both budgets charge it three tables per row and the build twice. Full outer is excluded because BUILD_PROBE streams probe batches and calls `full_join` per batch, which would re-emit unmatched build rows on every batch (and, under broadcast/partitioning, on every GPU) with no global accumulation — full outer joins use the STANDARD path. For a broadcast join the **full** replicated build rows and decoded bytes are charged against the two budgets (each GPU builds the entire table); a hash-partitioned build charges rounded-up per-partition averages.

By execution time every equality-condition side is a plain column reference: a complex equality-key expression is materialized into a real column by a planner-inserted projection below the join (`materialize_expression_join_keys()`), because PARTITION — the first key consumer — hashes by column index and cannot evaluate expressions. Inequality sides stay inline as the mixed-join AST predicate.

**Output slices.** A join task gathers its output from cuDF gather maps (`gather_join_output_from_maps`). When the output exceeds `hash_partition_bytes`, the maps are cut into consecutive row ranges and each range is gathered into a batch of its own. `plan_output_slices` (`src/op/join/output_slices.cu`) sizes the ranges from the `cudf::row_bit_count` of the rows each output row gathers, so a key that matches wide rows gets smaller ranges. Each range takes rows from the previous cut while they fit, and a single row above the target gets a range of its own. An unmatched outer-join row counts the NULL row it gathers. A DICTIONARY32 carrier counts its codes per row; every range copies its keys, so when the keys and an average row fit in the target the rows get what the keys leave, and otherwise half the target. In-pipeline consumers accept the several batches: TOP_N merges only the sort keys and each row's batch and row index, then gathers each batch's surviving rows once into a batch of their own for MERGE_TOP_N to order, and unordered streaming LIMIT forwards a batch it takes whole and copies only a partly taken one. The batches own separate memory, so a downstream task can claim one at a time and the downgrade executor can spill the rest. Without this, a join that multiplies its input (TPC-DS q72 at SF1000: about 1.1 billion rows with `i_item_desc`) emits one batch too large for its consumer. The slices are produced in the same task, so the join's own peak memory is unchanged. MARK and the distinct LEFT path build their output elsewhere and are not sliced.

**Probe range tasks.** An INNER or LEFT join that probes a `cudf::hash_join` (STANDARD, MIXED_JOIN, and the BUILD_PROBE non-distinct path) bounds its own memory by splitting the probe batch. A STANDARD INNER join builds its table over the smaller side, as `cudf::inner_join` does, and probes with the other. A range holds the larger of `hash_partition_bytes` and 256 MiB of output (`default_min_probe_range_bytes`); without that floor, a small partition size would split a join into many tiny tasks. When probe rows × build rows pairs fit in a range, the first task joins directly. Otherwise it asks cuDF for each probe row's match count (`inner_join_match_context` / `left_join_match_context`). `plan_probe_ranges` (`src/op/join/probe_ranges.cu`) then cuts the probe rows greedily: each range takes rows from the previous cut while their pairs fit the range's pairs at the average output row size. The first task joins only the first range with `partitioned_inner_join` / `partitioned_left_join` and queues the rest. When either side's output columns vary in width, a few wide rows that match often can outweigh the average. So a task then measures its range's output (`fit_probe_rows` in `output_slices.cu`), counting the dictionary keys each of its output slices copies, unless the pairs fit even at each side's longest row; if it is over the target, the task re-joins only the leading rows that fit and queues the rest of its range. `get_next_task_input_data` then issues one `hash_join_probe_range_data` task per remaining range, each joining a zero-copy slice of the probe batch and measuring its output the same way. A MIXED_JOIN task filters its range's equality pairs with `cudf::filter_join_indices`, which pads unmatched LEFT rows within the range. Pending ranges keep `all_ports_empty()` false. A task queues them before it counts as completed, so the pipeline checks emptiness again once its task counters balance; it cannot finish before the ranges are issued. Join indices, MIXED pre-filter pairs and output are therefore bounded per task, and the total output can exceed 2^31 rows. A single probe row whose output exceeds a range still lands in one task; the output slices above bound its batches. STANDARD and MIXED range tasks rebuild the build-side hash table, while BUILD_PROBE range tasks reuse the partition's table. RIGHT, OUTER, SEMI, ANTI, MARK and SINGLE joins are not split.

**NULL comparison for keys.** `compare_nulls()` picks the `null_equality` flag threaded through every cuDF join call (including the build helpers and `filtered_join`/`mark_join`): `EQUAL` only when *every* equi-key is `IS NOT DISTINCT FROM`, `UNEQUAL` otherwise (any plain `=`, including correlated subquery joins that mix it with null-safe keys, and MARK). The exception is a correlated MARK (see [MARK joins](#mark-joins)), which hashes every key under `EQUAL`. A null-safe key *mixed* with plain `=` is instead routed through MIXED_JOIN (see below).

Before physical lowering, catalog `NOT NULL` constraints can prove null-safe keys equivalent to ordinary equality for matching rows. Normalization changes all null-safe equality keys together only when every key has a proven non-null operand; it uses no data statistics and excludes MARK joins. This can admit ordinary equality dynamic filters without changing the join's matching behavior. See [dynamic-filter null handling](dynamic-filters.md#nulls).

**Nullable mixed SEMI/ANTI residuals.** These joins, including RIGHT_SEMI/RIGHT_ANTI, retain equality-key hashing when a build residual contains NULL. cuDF handles mixed-join build deduplication when a conditional comparator uses the equality table's nullability. Only residual conditions enter the AST; hash-key casts continue through normal key preparation.

**Broadcast small build tables.** On multi-GPU, a build side is a broadcast candidate when it is small (`< small_table_bytes`), or when it fits `max_broadcast_join_size` and the estimated probe-to-build ratio is at least `num_gpus * 1.25`. Instead of routing the whole build to one GPU, the join places one partition on each GPU (`partition_placement::one_per_device`, so `placement.num_partitions()` equals the GPU count) and PARTITION *replicates* the small build table to every slot (the `_broadcast` flag), so each GPU builds its own hash table and joins its local probe rows. The build sink deposits the build batch into every slot; the probe sink routes each batch to the slot placed on its current GPU (`partition_placement::first_partition_for_device`). Once the probe side finishes, any slot that received replicated build data but no probe rows is discarded (`reclaim_build_only_slots_if_probe_complete`). RIGHT_SEMI / RIGHT_ANTI joins that are not kept-build, RIGHT joins with `stream_right_joins` off, and mixed joins reject BUILD_PROBE and fall back to the normal partition count. A streamed RIGHT join takes BUILD_PROBE but is never broadcast: every replica would emit the unmatched build rows.

#### Partial-barrier scheduling (STANDARD / MIXED_JOIN)

The join's own `build` and `default`/probe input ports are **PARTIAL** barriers (owned by the HASH_JOIN `input_port_for` / `input_barrier_for` hooks for `CONCAT → HASH_JOIN` edges). Batches arrive progressively on each side, and `get_next_task_hint` / `get_next_task_input_data` schedule per-partition **build × probe** cross-product pairs as they become available (state tracked in `partition_cross_schedule`, guarded by `op_state_mutex`). This mirrors how BUILD_PROBE already streams its probe side; BUILD_PROBE is unaffected by the port barrier because it overrides its hint regardless.

**Releasing input batches.** A batch is popped from its repository once the opposite side of *its partition* is complete and the batch has been paired with every batch of that side. A side of partition `p` is complete when its producer can push nothing more into `p`, either because the whole producer pipeline has finished or because the feeding CONCAT reports `p` complete (`concat_partition_output_complete`). CONCAT reports a partition complete when three things hold: its own source pipeline (the PARTITION) has finished, `p` holds no unclaimed input, and every group it claimed from `p` has been pushed by `sink`. CONCAT counts claimed groups per partition and retires a claim only after the push returns, so this can happen before the CONCAT pipeline itself is marked finished. Without it, a partition's batches would wait until the opposite producer finished every partition. `refresh_cross_schedule` reads this completion before merging the port's batch IDs, so a complete side's ID list is final when the release rule uses it. The flags are sticky (`probe_complete` / `build_complete`). The query never waits for CONCAT's lock, because CONCAT's `sink` calls into the join. A busy lock reads as not complete, and the next refresh retries. Only a port whose source pipeline consists of a single CONCAT that is both its source and its sink gets the per-partition signal; any other producer falls back to whole-producer completion. Releasing earlier changes nothing about which pairs are scheduled: MARK pairs still wait for the whole build, and orphan tasks for an empty side still wait for both producers.

Joining each build batch against each probe batch and unioning the results is only *inherently* correct for INNER. For SEMI, MARK, SINGLE and RIGHT_SEMI joins, and for a RIGHT_ANTI that keeps its build, `sirius_physical_concat` folds the side that must be seen whole into a **single batch** (an implicit full barrier), so the streamed side is joined against that one folded batch. `refresh_cross_schedule` asserts this "whole side stays one batch" invariant and throws if a concat regression ever violates it. Joins that preserve a side and keep no hash table (LEFT, ANTI, RIGHT, FULL OUTER, and a RIGHT_ANTI that keeps no build) decide their unmatched rows across the batches of both sides instead.

**Recorded matches (LEFT / ANTI / RIGHT / RIGHT_ANTI / FULL OUTER).** A join that preserves a side outputs every row of it, matched or not: the probe side for LEFT and ANTI, the build side for RIGHT and RIGHT_ANTI, both for FULL OUTER. When such a join keeps no hash table (`records_matches()`), neither side of a partition has to be one batch, so no task has to hold a whole partition of either side, however many rows share one key. Join wrapping does not set `concat_all` on either CONCAT, so a batch is closed at `concat_batch_bytes`, like the batches of an INNER join. BUILD_PROBE still folds the build, by setting `concat_all` when it is selected, and a RIGHT_SEMI or RIGHT_ANTI that keeps its build is unchanged (below).

The join pairs the batches of the two sides and records, per batch of a preserved side, which rows matched (`join::match_tracker`). A task of kind `pair` (`hash_join_match_task_data`) joins one build batch with one or more probe batches. For LEFT, RIGHT and FULL OUTER it runs the inner join of each pair and returns the matched rows; for ANTI and RIGHT_ANTI it runs a semi join from the kept side and returns an empty batch. A MIXED_JOIN uses `cudf::mixed_inner_join` and `cudf::mixed_left_semi_join`. The task then sets the bit of every matched row in the record of each recorded batch: one bit per row on the GPU (`join::match_bits`), set with an atomic OR, because the tasks of a batch run at the same time, each on its own stream. The first task of a batch allocates the bits under a `held_gpu_memory` lease, since they outlive it (see [Memory Management](memory-management.md#memory-an-operator-holds-across-tasks)). Setting a bit twice changes nothing, so a task that throws after setting bits is retried safely. A task reports its pairs as completed as its last statement, after synchronizing its stream. A task that returned is not run again: a rescheduled pipeline task resumes at the operator that failed.

Several probe batches share a task when they have not met the task's build batch yet and their bytes fit `hash_partition_bytes` together (`claim_cross_schedule_probes`), so a task's input stays within what a pair of full batches takes. The task then builds the table over the build batch once (`cudf::hash_join`, `cudf::distinct_hash_join` or `cudf::filtered_join`) and probes it with each of its probe batches. A mixed join has no such table and RIGHT_ANTI builds on the probe batch, so both keep one probe batch per task.

A recorded batch is finished when the other side of its partition is complete and a pair with every batch of that side has completed. For a probe batch that number is known when its first pair is claimed: the pairs of a partition of a LEFT, ANTI or FULL OUTER join are scheduled only once its build side is complete (`complete_build_only` in `next_cross_schedule_pair`). For a build batch, `refresh_cross_schedule` declares it when the probe side completes (`match_tracker::close`), so the probe batches of a RIGHT or RIGHT_ANTI join are paired and freed as they arrive. Completion is counted when a pair returns, not when it is scheduled. The task that completes a batch re-schedules the join, and `next_last_step_task` issues a task of kind `last_step` that carries the batch alone. It returns the rows whose bit is unset, as they are for ANTI and RIGHT_ANTI and padded with NULL columns for the other side otherwise, in batches of at most `hash_partition_bytes` as a pair task's matches are (`gather_join_output_from_maps`). The padding's columns are those of a batch of the other side, which the first pair task keeps as a zero-row table per side (`remember_side_schema`): the operator's types do not carry a LIST column's element type. The task then frees the bits without crediting its own reservation. A join that stops before every last step has run (a LIMIT above it was met) frees the bits that are left the same way when it is finalized. A recorded batch stays in its repository until its last step is issued (`partition_cross_schedule::retain_probe` / `retain_build`), so it remains spillable, and `all_ports_empty()` stays false until then. Besides those two zero-row tables, the bits and the list of completed pairs are the only state kept between tasks: `rows / 8` bytes of GPU memory, plus 8 bytes of host memory per batch of the other side, for each recorded batch that is being joined.

A LEFT or ANTI join whose build side of a partition is one batch runs the ordinary task instead, and `cudf::left_join` or an anti join decides every probe row at once. RIGHT, RIGHT_ANTI and FULL OUTER always record. The bits of a batch are on one GPU, so a lone partition of a join that can record matches is pinned to one GPU (`compute_hash_join_partition_strategy`); several partitions are pinned round-robin, as for every join. SINGLE keeps the folded build, because it keeps one match per probe row and concurrent tasks cannot agree on which.

**Empty-opposite side (orphan tasks).** When one side is a genuinely empty table, its concat emits *zero* batches. The surviving side's batches then have nothing to pair with, so once both producers finish, `next_cross_schedule_orphan` claims each survivor and `get_next_task_input_data` **synthesizes an empty opposite batch** for it (`sirius::make_empty_table` from the absent child's output types, built on the survivor's device) and returns an ordinary two-batch task. `execute()` then runs the normal join dispatch unchanged, so cuDF NULL-pads the survivor for LEFT/RIGHT/OUTER/ANTI and yields zero rows for INNER/SEMI. Popping the survivor also drains the repository, so the pipeline completes instead of hanging. FULL OUTER joins, which always run STANDARD, and RIGHT-family joins that run STANDARD are the reachable cases; small-build INNER/LEFT/SEMI/ANTI and streamed RIGHT joins take BUILD_PROBE, which handles an empty side separately.

For BUILD_PROBE, a closed zero-batch probe reclaims every never-probed build slot. The unused GPU build is released on its owning device; HOST/DISK builds are released directly without uploading them or constructing a hash table. The join can finish without emitting any batch. Downstream ungrouped aggregate finalization owns the empty-input result. A streamed RIGHT join keeps its never-probed slots instead: each emits all of its build rows with NULL probe columns. MARK pre-sizing and empty-build semantics continue through the normal MARK paths.


The following table summarizes, per join type, what concat folds, which side streams under this scheme, and the partition / broadcast / mode support:

| JoinType | concat fold (whole side) | Streams multi-batch | batch×batch + union | Multi-partition | Broadcast | Supported modes |
|---|---|---|---|---|---|---|
| INNER | neither | both sides | ✅ inherent | ✅ natural count | ✅ (small build) | STANDARD, BUILD_PROBE, MIXED_JOIN† |
| LEFT | neither (BUILD_PROBE: build → 1) | both sides; unmatched rows follow in a last-step task per probe batch | ✅ | ✅ | ✅ (small build) | STANDARD, BUILD_PROBE, MIXED_JOIN† |
| SEMI | build → 1 | probe | ✅ | ✅ | ✅ (small build) | STANDARD, BUILD_PROBE, MIXED_JOIN† |
| ANTI | neither (BUILD_PROBE: build → 1) | both sides; kept rows follow in a last-step task per probe batch | ✅ | ✅ | ✅ (small build) | STANDARD, BUILD_PROBE, MIXED_JOIN† |
| MARK | build → 1 | probe (pairs wait for the whole build; a correlated MARK does not) | ✅ | ✅ | ✅ (small build) | STANDARD, BUILD_PROBE, MIXED_JOIN (correlated `ANY` / `ALL` only) |
| OUTER (FULL) | neither | both sides; unmatched rows follow in a last-step task per batch of either side | ✅ | ✅ natural count | ❌ | STANDARD, MIXED_JOIN† |
| RIGHT | neither (streamed, or counting its build matches: build → 1) | both sides; unmatched rows, or a counting join's counts, follow in a last-step task per build batch (streamed: probe) | ✅ | ✅ (probe-driven; build-driven with `stream_right_joins`) | ❌ | STANDARD, MIXED_JOIN†, BUILD_PROBE (streamed) |
| RIGHT_SEMI | probe → 1 (kept build: build → 1) | build (kept build: probe) | ✅ | ✅ | ✅ (kept build only) | STANDARD, MIXED_JOIN†, BUILD_PROBE (kept build) |
| RIGHT_ANTI | neither (kept build: build → 1) | both sides; kept rows follow in a last-step task per build batch (kept build: probe) | ✅ | ✅ | ✅ (kept build only) | STANDARD, MIXED_JOIN†, BUILD_PROBE (kept build) |
| SINGLE | build → 1 | probe | ✅ | ✅ | ✅ (small build) | STANDARD, BUILD_PROBE, MIXED_JOIN† |

† MIXED_JOIN applies to any of these types when the join carries equality conditions **plus** either an inequality condition or a null-safe `IS NOT DISTINCT FROM` key mixed with a plain `=` (the null-safe key is routed to the AST predicate as `NULL_EQUAL`, since cuDF's single `null_equality` flag can't give `=` and null-safe keys opposite semantics). A MARK join runs as MIXED_JOIN only as a correlated `ANY` / `ALL` with an inequality (see [MARK joins](#mark-joins)). Any other MARK + inequality is rejected at construction, and any other MARK mixing a null-safe key with a plain key is rejected at plan time. "Streams multi-batch" describes the STANDARD/MIXED partial-barrier behavior; BUILD_PROBE already streamed its probe side. SINGLE (DuckDB's join for correlated scalar subqueries) runs every LEFT path and then keeps one build match per probe row; under `scalar_subquery_error_on_multiple_rows` a probe row with several matches throws. Because the build is folded per partition, every match for a probe row is in the same task, so that check is complete. Join wrapping chooses the initial `concat_all` flag from the join type; partition / broadcast / mode eligibility remains in `compute_hash_join_partition_strategy`. Runtime partition negotiation strengthens the build CONCAT requirement before publishing input.

#### MARK joins
A MARK join emits every left row plus a `BOOL8` mark column with SQL three-valued semantics: **true** for a match, **false** for a non-match when the probe key is non-NULL and the build side has no NULL key, and **NULL** otherwise (NULL probe key, or no match while a NULL build key exists — the row *might* have matched it). Both build strategies funnel through `resolve_mark_join_result`, which scatters left-row match indices into the mark column and attaches the null mask: when the build side has a NULL key, validity equals the match flags (`cudf::bools_to_mask`); otherwise validity is the probe keys' row validity (`cudf::bitmask_and`). MARK partitions like SEMI (STANDARD at the natural count when either BUILD_PROBE budget is exceeded, each partition's build concat-folded). When every key is null-safe (`IS NOT DISTINCT FROM`, the usual shape of a correlated subquery's join) no comparison is UNKNOWN and every mark is definite, so partitioning needs nothing more. With a null-propagating (`=`) key the NULL rule is global — a NULL build key in *any* partition makes an unmatched mark NULL, and a NULL probe key is NULL whenever the build is non-empty anywhere — so resolution goes through `resolve_mark_null_state`: when the build is one slot or broadcast it uses the task's own build (BUILD_PROBE records it in `_build_has_null`); when the build is hash-partitioned (`_mark_build_partitioned`, set at sizing) it uses join-wide facts that the build PARTITION's `hash_join_partition_observer` records for every build batch before scattering (`observe_partitioned_build_batch`: any row, any NULL key). Those facts are final before any build batch reaches the join, because the build CONCAT folds each partition only after the PARTITION pipeline finishes; STANDARD additionally schedules no MARK pair until the whole build pipeline has finished (`mark_waits_for_whole_build`).

**Correlated MARK.** A correlated `IN` / `ANY` / `ALL` that is not a bare `WHERE` conjunct (`NOT IN`, `IN` in a projection or under `OR`, `<> ANY`, `= ALL`) arrives as a MARK join with one `IS NOT DISTINCT FROM` key per correlated column (DuckDB's `mark_types`, kept as `delim_types`) followed by the quantified comparison, the IN key. `is_correlated_mark` recognizes it the way DuckDB's hash join does (`delim_types.size() + 1 == conditions.size()`), and both the planner and the operator call it. The correlated columns split the build into groups and the rule applies within the probe row's group: **true** on a match, **false** for an empty group, otherwise **NULL** when the probe IN key or one of the group's IN keys is NULL. Every hash key uses `null_equality::EQUAL`. An `=` IN key is a hash key; an inequality IN key makes the join a MIXED_JOIN whose predicate is the inequality (`cudf::mixed_left_semi_join`). `resolve_correlated_mark_join_result` builds the null mask from at most two more `filtered_join`s on the correlation keys, held in `correlated_mark_build`: one over the groups that hold a NULL IN key, built when the build has one, and one over every group, built by the first probe batch that has a NULL IN key. In BUILD_PROBE the first is built with the slot's primary filter, and the two are published to the slot together after the build stream syncs; the second is built lazily under a mutex and stays in the slot until the operator is finalized. STANDARD and MIXED_JOIN tasks build whichever they need per task. In MIXED_JOIN the conditional tables are the IN key's two operand columns only, not the full inputs, and a nested IN key (`STRUCT`, `LIST`, `MAP` or `ARRAY`) falls back at plan time. Any other MARK whose condition count is DuckDB's per-group shape (`mark_types.size() + 1`) also falls back, because DuckDB applies the per-group rule to it. `prepared_keys` lists the correlation keys only, so both inputs are hash-partitioned on them and a group never spans partitions; the join therefore needs no join-wide build facts and does not wait for the whole build. An inequality IN key whose operand is also a correlation key column is rejected at plan time, because cuDF's mixed join needs disjoint key and predicate columns and the nested loop join has no per-group rule. DuckDB plans an ordered correlated `ANY` / `ALL` (`<`, `<=`, `>`, `>=`) as a min/max aggregate under a SINGLE join, so only `=` and `<>` reach this path from SQL.

- **STANDARD mode (adaptive build side):** by default the filter (right) side is built into a `cudf::filtered_join` and probed with the left, whose `semi_join` yields left-row match indices. When the right (probe) side is much larger than the left (output) side, Sirius instead builds the smaller left side into a `cudf::mark_join` and probes with the right. The switch is gated by `mark_join_build_switch_ratio` (build on left when `right_rows >= ratio * left_rows`; `0` disables). Both paths produce identical output.
- **BUILD_PROBE mode:** a `cudf::filtered_join` is built once per partition slot on the right (filter) keys and persisted in that slot's build state; each streamed left probe batch calls `semi_join` against it, reusing the hash table across probes.

#### Distinct Hash Join Optimization
For INNER/LEFT/SINGLE joins in BUILD_PROBE mode, when the build-side keys are proven unique, Sirius uses `cudf::distinct_hash_join` instead of `cudf::hash_join`. This optimization applies when:
- Join type is INNER, LEFT, or SINGLE
- Build-side keys are proven unique via logical plan analysis (`prove_unique_columns()` in `src/planner/sirius_plan_comparison_join.cpp`)

Uniqueness is detected by walking the DuckDB logical plan:
- **PRIMARY KEY** on `LogicalGet` (with column mapping through `projection_ids`)
- **GROUP BY** uniqueness on `LogicalAggregate`
- Propagates through `LogicalFilter`, `LogicalOrder`, `LogicalLimit`, `LogicalTopN`, and `LogicalProjection`

Only PRIMARY KEY is considered (not plain UNIQUE) due to NULL handling semantics with `null_equality::UNEQUAL`. For a parquet scan of a pinned table, a column proven distinct at pin time (no nulls, no repeats) also counts, unless `pin_table_prove_unique_keys` is off; see [Pin-Proven Unique Join Keys](optimizations.md#pin-proven-unique-join-keys). IS NOT DISTINCT FROM joins are excluded since they require `null_equality::EQUAL`.

**Kept-build RIGHT_SEMI / RIGHT_ANTI.** DuckDB flips SEMI/ANTI to RIGHT_SEMI/RIGHT_ANTI when the kept (output) side is the smaller one, and the default plan then concat-folds the large probe side whole per partition and hashes it. When the kept side's estimated rows × `estimate_bytes_per_row`, divided by the workers in a distributed plan, fit under `max_build_probe_resident_bytes` × the GPU count (a kept side that is one Parquet scan under a constant range takes the range's share of the scan's rows; see [distributed Sirius](distributed-sirius.md)), `set_kept_build_streaming(true)` inverts that (the kept rows stay resident until the probe finishes and cannot spill, so a larger kept side keeps the probe-driven plan): the kept side (`children[1]`) is concat-folded and sizes the partitioning, and the probe PARTITION gets a PARTIAL barrier so probe batches stream.

A range outlier can make the planner underestimate the kept rows even on a single node.
Before either side is partitioned, Sirius checks the decoded bytes and row count of the complete
local kept input. In distributed execution each worker checks its share after hash exchange.
If the bytes reach the residency budget, the rows exceed the cuDF table limit, or either
measurement is unavailable, the join waits for the full probe, sizes the partitions from it,
and folds the probe in STANDARD mode. The build-side Bloom filter can still publish early.

When the kept side fits, the partition strategy is BUILD_PROBE without broadcast (replicas would hold partial match bits), with up to one slot per GPU, or the natural count when the folded build exceeds `max_build_hash_table_bytes` / `max_build_probe_resident_bytes` (all slots stay resident until the probe finishes). Each slot keeps its prepared kept keys and one match bit per kept row, in the words `join::mark_row_bits` writes for batch-pair outer joins. Without a residual, each probe task hashes its probe batch into a `cudf::filtered_join` and `semi_join`s the kept keys against it, the same work the probe-driven path does once over the folded probe. With a residual (for example Q21's `l_suppkey <> outer.l_suppkey`), the slot also builds a `cudf::hash_join` on the kept keys, and each probe task sizes its equality pairs with `inner_join_size`. Up to 8 pairs per probe row (and 2^28 in total), it runs `inner_join` and filters the pairs with `cudf::filter_join_indices` over the mixed join's AST. Beyond that, where duplicate keys would multiply the pairs, it runs `cudf::mixed_left_semi_join` with the kept rows on the left and the AST's table sides swapped, which never materializes pairs. Either way the task sets the bits of matched kept rows and emits an empty batch; setting a bit twice changes nothing, so OOM retries are safe. When a slot's rows may go out is decided by the join's `match_tracker`, as for a batch-pair outer join: the slot's folded build batch is one recorded batch, and its pairs are its probe tasks. Each probe task issued is counted (`note_pair_issued`) and each one that completes reports its probe batch (`complete_pair`). Once the probe pipeline has finished and the slot has no probe batch left, `close_drained_kept_builds` declares that the tasks issued are all of them (`match_tracker::close_issued`). The record is then ready when its last probe task completes, and `next_kept_build_emit_task` issues the slot's `last_step` task once. That task is the last step of a batch-pair outer join (`execute_last_step`): it lists the rows whose bit is set (RIGHT_SEMI, `join::set_row_indices`) or unset (RIGHT_ANTI, `join::unset_row_indices`), gathers them in batches of up to `hash_partition_bytes`, and then also frees the slot's table and keys. A never-probed slot builds no table: its build is recorded when the probe pipeline has finished, with no probe task, and its last step emits all of its rows for RIGHT_ANTI, as one batch; for RIGHT_SEMI the slot is reclaimed. A slot that received no build batch keeps nothing and drops its probe batches. `all_ports_empty()` stays false until every recorded build has had its last step issued. A probe task that ends after the probe pipeline has finished re-schedules the join, since nothing else polls it after its inputs close. An empty kept side resolves to STANDARD and emits an empty batch.

**Streamed RIGHT join.** With `stream_right_joins` on (the default), a RIGHT join on equalities is sized from its build side, the side it preserves, as INNER and LEFT joins are: the probe PARTITION gets a PARTIAL barrier, and the join takes BUILD_PROBE under the same two budgets, without broadcast. In BUILD_PROBE the probe CONCAT stops folding (`bind_partition_inputs`), so probe batches stream through each slot's `cudf::hash_join`. A probe task runs `inner_join`, sets a per-row `uint8` flag for every matched build row and emits the matched pairs through the output slices; setting a flag twice is harmless, so OOM retries are safe. After the probe pipeline finishes and the slot's in-flight probe count reaches zero, one emit task per slot (the slot's `unmatched_issued` flag) gathers the build rows no probe batch matched, with NULL probe columns. A never-probed slot emits all of its rows; a slot that received no build batch emits nothing. `all_ports_empty()` stays false until every slot has emitted, and the last probe task re-schedules the join, as for a kept-build join. A build over the budgets runs STANDARD: the join pairs its build and probe batches and records which build rows matched, so neither side folds, and the partition count is the build's natural count, with at least one partition per 2^30 measured build rows. A RIGHT join with a non-equality condition (MIXED_JOIN), and every RIGHT join when the setting is off, is sized from its probe as before and never takes BUILD_PROBE.

When the aggregate directly above a streamed RIGHT join is one `COUNT(col)` or `COUNT(*)` grouped on the build key alone and DENSE_COUNT_JOIN declined at plan time (`enable_dense_count_join` off, or a histogram over its budget), the planner folds the aggregate into the join (`enable_build_counts`): the join emits `[build key, BIGINT count]` and no HASH_GROUP_BY follows. Each slot then keeps an `int64` match count per build row in place of the flags. A probe task adds its pairs after its last allocation, so a task retried after an OOM adds them once, and emits an empty batch; the emit task sums the counts per build key. Left STANDARD, such a join records counts where other joins record match bits. Its CONCAT folds each build partition into one batch (`join_concat_all`), so a key's build rows meet in one batch; its probe batches pair with that batch. Each pair task counts into an array of its own, adds it to the batch's counts (an `int64` per build row) after its last allocation and returns an empty batch; the build batch's last step emits `[build key, count]`. At least one partition per 2^30 build rows keeps the folded build partitions inside the cuDF row limit on average. Hash skew can still pass it: a build partition with more than 2^31 - 1 rows, for example the rows of one heavily duplicated key, fails in CONCAT with "CONCAT partition exceeds the cuDF row-count limit". The probe side has no such limit. With `stream_right_joins` off the build streams in bounded batches and the group-by counts.

Build/probe state machine for BUILD_PROBE mode (one instance per partition slot, driven by `build_probe_action`):
```mermaid
stateDiagram-v2
    direction LR
    NOT_BUILT --> SCHEDULING
    SCHEDULING --> SCHEDULED
    SCHEDULED --> BUILT
    BUILT --> DESTROYED
    NOT_BUILT --> DESTROYED
```

A kept-build RIGHT_SEMI/RIGHT_ANTI slot is destroyed by its last-step task, or when its never-probed build is recorded (`NOT_BUILT --> DESTROYED`). A streamed RIGHT join marks its emit task with the slot's `unmatched_issued` flag and goes to `DESTROYED` when that task ends.

When `get_next_task_hint()` is called after the operator is already finished, it returns `std::nullopt` (no new tasks needed).

Key members:
- `conditions` — join predicates (equality and inequality; equality sides are always plain column references by execution time)
- `join_type` — INNER, LEFT, RIGHT, OUTER, SEMI, ANTI, RIGHT_SEMI, RIGHT_ANTI, MARK, SINGLE
- `_partition_build_states` — one `per_partition_build_state` per BUILD_PROBE partition slot, holding that slot's cached `hash_table` (`cudf::hash_join`), `distinct_hash_table` (used instead when build keys are proven unique), `filtered_table` (`cudf::filtered_join` for SEMI/ANTI/MARK), materialized `build_table`, `device_id`, and per-slot atomic `build_state`
- `_build_has_null` — join-wide atomic recording whether any build key was NULL (drives the MARK three-valued mask)
- `key_casts` — type alignment info for hash key matching
- `unique_build_keys` / `unique_probe_keys` — cardinality hints (used to select distinct vs standard hash join)
- `mark_join_build_switch_ratio` — threshold for adaptively building a STANDARD MARK join on the smaller (left) side
- `_kept_build_streaming` — RIGHT_SEMI/RIGHT_ANTI built on the kept side with a streamed probe (see kept-build above); the join's `match_tracker` records each slot's build batch, holds its match bits and counts its probe tasks
- `_matches` — a join that records matches (see above): per batch of a preserved side, the pairs that have completed and the batch's matched bits on the GPU

Supported join types (`is_join_type_supported`): INNER, LEFT, RIGHT, OUTER, SEMI, ANTI, RIGHT_SEMI, RIGHT_ANTI, MARK, and SINGLE.

### `sirius_physical_nested_loop_join` — `NESTED_LOOP_JOIN`
**File:** `src/op/sirius_physical_nested_loop_join.hpp`

Fallback for joins not supported by cuDF hash join (pure inequality conditions). Uses `PhysicalNestedLoopJoin::IsSupported()` to validate.

Both CONCAT input ports are PARTIAL barriers. It discovers batches incrementally and runs one task per previously unscheduled pair of left and right batches, using the shared `join_cross_schedule` helpers. If build data is available but no probe batch has arrived, its readiness hint requests the probe producer so demand-driven scheduling can start joining early. The upstream build scan still feeds PARTITION through a FULL barrier. For every join type except INNER, join wrapping (`join_concat_all` in the plan generator) sets `concat_all` on the CONCAT feeding the side that rows are decided against, so each task sees that side whole: the right side for LEFT/SEMI/ANTI/MARK, the left side for RIGHT, and both sides for FULL OUTER. Otherwise a LEFT join would pad a row once per right batch without a match.

Without conditions it runs a cross product with `cudf::cross_join`. When it claims a new batch pair, it reads that pair's row counts and sizes and splits it into tasks over equal row ranges of the left batch (`cross_join_num_slices` in `src/op/cross_join_slicing.hpp`). Each task's output stays near `cross_join_task_bytes` and within the cuDF row limit, with at most one task per left row. A task carries its slice in `cross_join_slice_data` and cross joins a zero-copy `cudf::slice` of the left batch. A batch is popped only after the opposite side is complete (the opposite producer finished, or its CONCAT has pushed its last batch, as in the [hash join release rule](#partial-barrier-scheduling-standard--mixed_join)) and every pair using it has been scheduled. A pending sliced pair prevents retirement until all of its slices have been issued; outstanding tasks retain their own input references. Before allocating, `execute` computes the output size of its slice and throws when it exceeds the GPU memory space, so the query falls back to CPU instead.

If a producer emits no batches, after both producers finish the scheduler emits one orphan task per surviving batch. It prepares that batch normally (including spill readback), creates the absent side's empty schema on the executor GPU, and uses the existing empty-input semantics: outer joins NULL-pad, ANTI keeps probe rows, MARK marks them FALSE, and INNER/SEMI emit no rows. A real zero-row batch follows the ordinary pair path. Both cases drain their repositories and permit pipeline completion.

Conditional MARK joins produce the same three-valued mark as the hash join, via a two-semi-join scheme in its own `resolve_mark_join_result`: one `conditional_left_semi_join` on the predicate itself yields the *matched* set, and a second on `predicate IS NOT FALSE` — each comparison rewritten as `cᵢ OR IS_NULL(left) OR IS_NULL(right)` with Kleene `NULL_LOGICAL_OR` — yields the *maybe* set. A row's mark is true if matched, NULL if in the maybe set but not matched, false otherwise. Null-safe (`IS [NOT] DISTINCT FROM`) conjuncts skip the `IS_NULL` tainting since they are never NULL-valued; `distinct_from` is lowered as `NOT(NULL_EQUAL(l, r))`.

### `sirius_physical_union` — `UNION`
**File:** `src/op/sirius_physical_union.hpp`

Joins its arms' rows into one stream without inspecting them, so the operator computes nothing
and `execute` is the identity. N-ary: every path loops over `children`.

**How SQL reaches it.** SQL `UNION` and `UNION ALL` both plan a `LOGICAL_UNION`. They differ only
in what DuckDB's binder puts around it. `UNION ALL` is the node alone, and
`a UNION ALL b UNION ALL c` binds to one node with three children. `UNION` and `UNION BY NAME` are
a `DISTINCT` over that same node, which Sirius lowers to a grouped aggregate.
The `EXCEPT ALL` / `INTERSECT ALL` lowering also uses `UNION` to merge its two tagged inputs.
Distinct `EXCEPT` and `INTERSECT` do not use `UNION`: they lower to a null-safe ANTI or SEMI hash
join, then deduplicate its rows with a grouped aggregate (see `plan_except_intersect`).

The plan builder (`plan_union` in `src/planner/sirius_plan_set_operation.cpp`) sends two more
shapes to the CPU. The first is `allow_out_of_order = false`, which requires output in arm order.
The second is an arm that plans a column type other than the declared one, since arms are
forwarded unconverted. A `WITH RECURSIVE` body with no
self-reference binds to `setop_all = false` with no `DISTINCT` above it, so `plan_union` puts the
DISTINCT lowering's grouped aggregate over the union itself, keyed on every column.

- **One port per arm.** `wrap_union` wraps each arm `child -> PASSTHROUGH_SINK`, feeding a distinct
  `"union_{i}"` port. The distinct names are required: `add_port` is last-writer-wins and the
  repository manager keys by `(operator_id, port_id)`, so a shared name would orphan an arm's
  repository and finish the pipeline while that arm still had rows.
- **`PASSTHROUGH_SINK -> UNION` is `PARTIAL`**, not the base's `FULL` default, which
  would hold every arm's output in repositories until all arms finished.
- **Overrides both task-driver methods.** UNION nominates and drains arms sequentially in child
  order. Only the active arm can be nominated by UNION or popped; a finished empty arm is skipped,
  and UNION issues one normal draining nomination per live arm. An arm that already has data when
  it becomes active was started by `start_query`'s seed or, under lookahead, by a one-task
  request; UNION latches it as nominated and, only under lookahead, enqueues a full request for
  it. Popping the final queued batch from a finished non-final arm advances the cursor and
  schedules UNION once so the next arm is activated even when no producer completion can provide
  another wakeup. One arm per task also keeps each batch on the GPU that produced it.
- **Arm pipelines are created in reverse child order.** The converter schedules child
  meta-pipelines last-created-first, so reversing makes arm 0 pipeline #0: the scan `start_query`
  seeds and the top execution priority. Drain order therefore matches execution order.
- **Output order:** `NO_ORDER`; independently ordered arms do not define a global union order.
- **Arm ports are cached.** Both task-driver methods run on every task-creation walk that reaches
  the operator, so the `"union_{i}"` names are resolved to `port*` once on first use.
- **Carriers.** The compressed-schema pass treats `UNION` as a native boundary, which prevents two
  arms presenting different physical carriers for the same logical column.

### `sirius_physical_order` — `ORDER_BY`
**File:** `src/op/sirius_physical_order.hpp`

Local sort: sorts its input into runs for SORT_PARTITION and MERGE_SORT. Its two modes differ in
which rows share a run, never in the rows or in how a run is sorted.

- **Per batch:** the operator runs inside its producer's pipeline and every input batch becomes one sorted run.
- **Coalescing** (`enable_run_coalescing()`): the planner ends the operator's input with a PASSTHROUGH_SINK, so the operator starts the pipeline it shares with SORT_KEY_SAMPLE and reads its producer's batches from its `"default"` port. A task claims a group of batches, concatenates them and sorts the concatenation as one run, so a range reaches MERGE_SORT as one run per group instead of one per input batch.

In both modes:

- **GPU execution:** `gpu_order_impl::local_order_by()` computes the row order of a run and gathers the output columns in that order. With `sort_key_encoding` (default on) it first asks `order::encoded_sorted_order()` (`src/op/order/encoded_sort_order.hpp`), which orders string keys and keys of several columns by stable radix sorts over a fixed-width encoding of the keys. That function declines, and `cudf::sorted_order()` sorts instead, for a single fixed-width key of at most 64 bits (cuDF already radix-sorts it), a key column that is neither fixed-width nor a string, a string key longer than 256 bytes, fewer than 4096 rows, and a sort whose working memory (32 bytes per row) would exceed a quarter of the memory space's limit. Both orders are valid results of the same sort.
- **Key members:** `orders` (sort keys with ASC/DESC and null ordering), `projections` (output columns), `is_index_sort`
- **Pipeline role:** under a SORT_KEY_SAMPLE, which is where the planner puts it, it is not a sink. Per batch it is not a source either and runs inside its producer's pipeline; coalescing, it is the source of the pipeline that SORT_KEY_SAMPLE ends. On its own it ends its pipeline.
- **Log:** when its pipeline finishes, one INFO line `[order_by][stats] op=… coalesce=… max_run_bytes=… max_concurrent_bytes=… max_backlog_bytes=… tasks=… batches_in=… runs_out=… concat_bytes=…`.

In coalescing mode:

- **Barrier:** `input_barrier_for` picks PARTIAL for the PASSTHROUGH_SINK, so groups are sorted while the producer is still running.
- **Groups:** `plan_next_run()` forms them from batch metadata, per GPU device, so a run is built from batches already on the GPU that sorts them; batches that are not on a GPU form one more group. A group is complete when the next batch of its device would take it past `sort_run_limits::max_run_bytes`, past cuDF's row limit or, in a schema with a string column, past the bytes one string column with 32-bit offsets holds. A batch larger than a run is a group of one. Once the producer has finished, what is left is grouped in repository order whatever its device. The task hint and the claim apply the same rule (see [Task Creator](task-creator.md#order_by)).
- **Sort units:** `execute()` splits a group again where the real tables would pass cuDF's row or string limits, where two batches differ in a column's type, and where they lie in different memory spaces, and sorts each unit as one run. Batch metadata can lack a row count (a spilled batch), so the cuDF limits are enforced here.
- **Run limits** (`make_sort_run_limits()`): `sort_coalesce_memory_fraction` (0.25) of the smallest GPU's memory limit is what the inputs of the sorts running at once on one GPU may add up to (`max_concurrent_bytes`). A run is that total divided by `sort_coalesce_concurrent_runs` (2), and a GPU that is sorting starts another sort only within the total. A group none of whose batches is on a GPU gets its GPU when its task is created: until that task runs it counts against every GPU, and it is claimed only when it fits beside the GPU that sorts the most. Once a task runs, its claim counts against the GPU that sorts it (`place_claim()`). With `sort_coalesce_concurrent_runs = 0` a run is the total divided by the GPU executor's thread count and every thread may sort one. A task that sorts several batches holds its inputs, their concatenation, the sort's scratch and the sorted copy; `no_history_peak_memory_estimate()` is three times its input. For a key the encoded sort takes, the scratch is counted at that sort's 32 bytes for each of the task's rows where that is more than the input (rows narrower than 32 bytes, at the row width of the batches seen so far) and within the quarter of the GPU the encoded sort may use.
- **Producer hold-back** (`sort_input_backpressure`, default on): `input_backlogged()` is true while the producer is still running and unsorted input of at least `max_backlog_bytes` is waiting, counting the parked batches plus the producer's unfinished tasks at the average batch size seen so far. The limit is twice the total above times the number of GPUs, which is more than the groups still being filled can hold, so a complete group exists whenever the producer is stopped. `runs_ahead_of_producer()` puts the operator's pipeline ahead of its producer's, and a sort task that finishes calls `task_creator::schedule(this)`, which is what restarts the producer (see [Input backlog](task-creator.md#input-backlog)). The input port's downgrade priority is then -50, so unsorted input is spilled after every input at the default priority (see [Input Residency and Downgrade Priority](memory-management.md#input-residency-and-downgrade-priority)).
- **Retries:** a retried sort task emits one run per input batch to reduce peak memory. The task's claim is filed under the ID its first batch had when it was claimed (`original_batch_ids()`), so a retry on another GPU, which holds clones with other IDs, still releases it.

`build_sort_exchange` leaves the sort per batch when it is given no run limits (`sort_coalesce_runs` off, or no initialized engine to size a run from), when a column is nested, when a sort key is not a plain column, and when a sort key is a string while `sort_coalesce_string_keys` or `sort_key_encoding` is off (`sort_runs_coalescible()`). The sort under a framed `WINDOW` is always per batch. How it sorts a batch follows `sort_key_encoding` like every other local sort.

### `sirius_physical_sort_key_sample` — `SORT_KEY_SAMPLE`
**File:** `src/op/sirius_physical_sort_key_sample.hpp`

Runs after ORDER_BY and ends its pipeline. It keeps evenly spaced sort-key rows of every sorted
batch in the `sort_key_sample` store (`src/op/sort_key_sample.hpp`) that the plan's SORT_SAMPLE
reads, and passes the batches on unchanged.

- The store keeps the rows in host memory: one stride for all batches, a power of two that doubles until at most about 1M rows and 256 MiB are kept. Only wide keys, such as long strings, reach the byte limit.
- A batch with rows keeps at least one, however large the stride, so an input never ends up with no key rows. The limits give way to that: more batches than the row limit, or keys wider than their share of the byte limit, keep one row a batch.
- The rows of a batch are packed on the GPU and copied to the host once. At stride 1 the key columns are packed as they are. A batch whose key columns are over the byte limit starts at the stride their size gives, so it is not packed whole first.
- `no_history_peak_memory_estimate()` is the batch plus the key rows beside it on the GPU: this batch's, gathered and packed, and held rows of earlier batches brought back to be thinned. Those are within twice the byte limit.
- A batch is named by its original ID, so a retried task replaces its earlier rows, also when the retry runs on another GPU and gets clones of its input.
- It keeps nothing once SORT_SAMPLE has chosen the boundaries and closed the store.

### `sirius_physical_top_n` — `TOP_N`
**File:** `src/op/sirius_physical_top_n.hpp`

Combined ORDER + LIMIT: selects and sorts the top N rows.

- **GPU execution:** For a single key whose column has no NULLs in the batch, `cudf::top_k_order()` selects the top-N row indices, then `cudf::sort_by_key()` sorts the gathered rows, since `top_k_order` does not return them in order. A key column holding NULLs, or a multi-key ordering, instead takes `cudf::sorted_order()` and gathers the first N rows, because `top_k_order` cannot honor NULLS FIRST/LAST and takes one column only.
- **Key members:** `orders`, `limit`, `offset`, `dynamic_filter`

### `sirius_physical_ungrouped_aggregate` — `UNGROUPED_AGGREGATE`
**File:** `src/op/sirius_physical_ungrouped_aggregate.hpp`

Aggregate without GROUP BY (e.g., `SELECT COUNT(*), SUM(x) FROM t`).

- **GPU execution:** `gpu_aggregate_impl::local_ungrouped_aggregate()` using `cudf::reduce()`
- **Supported:** SUM, MIN, MAX, COUNT (of valid values), COUNT(*), AVG, FIRST, COUNT(DISTINCT), and `list()` on a single non-nested column.
- **FILTER clause:** Handled entirely at plan time for SUM (incl. `sum_no_overflow`), MIN, MAX, COUNT, COUNT(DISTINCT), COUNT(*), and AVG over non-nested inputs — filtered inputs are mask-wrapped to NULL in the projection below the operator, identical safe generated masks reuse a single projected column, safe nontrivial complete predicates still repeated across distinct masks share a lower BOOLEAN column, and the planner rebinds `count(*) FILTER` to `count(mask)` before generic translation; other DISTINCT aggregates, FIRST, nested inputs (such as the STRUCT of `COUNT(DISTINCT (a, b))`), and any aggregate outside this set fall back to CPU when filtered. See [Aggregate Planning](physical-plan-generation.md).
- **COUNT(DISTINCT) handling:** each batch reduces the column to a one-row LIST with `COLLECT_SET` (NULLs excluded), `MERGE_AGGREGATE` unions the lists with `MERGE_SETS` and counts the elements. Other DISTINCT aggregates fall back to the CPU at plan time.
- **`list()` handling:** NULL input values are included. `list()` with `ORDER BY`, `DISTINCT`, or nested input values falls back to DuckDB.
- **AVG handling:** Decomposed into SUM + COUNT and finalized on-device. `make_avg_column()` divides the single-row merged sum/count columns with `cudf::binary_operation` — DECIMAL output divides directly in fixed point to preserve precision; DOUBLE output goes through `average_as_double()` (`op/aggregate/average.cu`). A DECIMAL sum there is divided as DuckDB divides it, the unscaled integer sum over `count * P`, where P is 10^scale rounded to DOUBLE the way DuckDB rounds it. Rounding the scaled sum, the sum, the count or `count * P` to one FLOAT64 first would make equal averages over different counts differ in the last bit, so the sum and count are each split into two DOUBLEs, `count * P` is kept as two DOUBLEs, and the quotient is formed in double-double and rounded once. Its relative error before that rounding stays below 2^-102 across the DECIMAL128 sum and INT64 count range, so the result is correctly rounded except for quotients that close to a midpoint between two DOUBLEs. DuckDB's own `long double` (or DOUBLE, for DECIMAL inputs of width 4 or less) quotient can still differ in the last bit where it is not correctly rounded. Other sums are cast to FLOAT64 and divided. This keeps AVG off the host `long double` path, avoiding both the device→host sync and the precision loss of decimal round-trips. The denominator is the count of *non-null* values (matching SUM, which skips NULLs), computed with a NULL-excluding COUNT reduction; when the column has no NULLs the row count is used directly.
- **DECIMAL overflow handling:** a DECIMAL32/DECIMAL64 SUM or AVG input is reduced over DECIMAL128 only when the batch could overflow its storage width, i.e. when `rows × max|value|` can exceed 2^31-1 or 2^63-1 (`sums_to_widen`). The magnitude bound comes from base-table statistics resolved at plan time (`planner::resolve_sum_input_bounds`) when the input is a scan column that reaches the aggregate unchanged, otherwise from a per-batch `cudf::minmax` scan (`sums_needing_widening`). A batch that cannot overflow is reduced at the input width and only its one-row partial is widened. Conversely, a DECIMAL128 SUM or AVG input whose batch provably sums within 64 bits (`rows × max|value|` ≤ 2^63-1, `decimal_sums_to_narrow`) is reduced over DECIMAL64 at the same scale and its one-row partial is cast back to DECIMAL128, so the merge sees the same types and combines the partials at 128 bits. For SUM and AVG over DECIMAL128 inputs (HUGEINT or DECIMAL with precision above 18), the merge checks the partial sums before adding them. The check copies one-row partials directly and uses `cudf::minmax` for longer batches. All batches of a given SUM share a single host readback and stream wait. If their magnitudes could exceed the signed 128-bit range, Sirius falls back to DuckDB.
- **Integer SUM/AVG overflow handling:** DuckDB accumulates `sum` and `avg` over INTEGER and BIGINT in 128 bits and returns HUGEINT for SUM (`is_wide_integer_sum`), unless its statistics proved the total fits INT64 and planned `sum_no_overflow`, which keeps the plain INT64 path. On the GPU HUGEINT is carried as DECIMAL128 with scale 0. Each batch sums the INTEGER or BIGINT input in 128 bits in a single pass (`wide_integer_sum`, a CUB reduction over INT32/INT64 that skips NULLs). That needs no magnitude scan and no widening copy, so it reads the input once like the INT64 reduction it replaces. The one-row partial is an exact DECIMAL128 with scale 0 (`wide_integer_sum_type()`), so the merge cannot overflow. After the merge, AVG divides the 128-bit sum with `average_as_double()` as a DECIMAL with scale 0 (P = 1), so it is rounded once from the exact quotient; DuckDB divides in `long double`, so the last bit can still differ where its quotient is not correctly rounded. An aggregate whose result is HUGEINT (`AggregateSlot::returns_hugeint`) is finalized to DECIMAL128 (`to_hugeint_carrier`): an INT64 sum, from `sum_no_overflow`, a narrower input, or a grouped partial that stayed INT64, is widened, and a DECIMAL128 one passes through. So a total past BIGINT, and DuckDB's `SUM(x) / COUNT(x)` rewrite of AVG (ClickBench Q03's `AVG(UserID)`), stay on the GPU with exact results. A SUM over a HUGEINT input takes the decimal SUM path.

### `sirius_physical_grouped_aggregate` — `HASH_GROUP_BY`
**File:** `src/op/sirius_physical_grouped_aggregate.hpp`

Hash-based GROUP BY.

- **GPU execution:** `gpu_aggregate_impl::local_grouped_aggregate()` using `cudf::groupby()`
- **`list()` handling:** `COLLECT_LIST` includes NULL values, and `MERGE_LISTS` combines batch partials. `list()` with `ORDER BY`, `DISTINCT`, nested input values, or grouping sets such as `ROLLUP` and `CUBE` falls back to DuckDB.
- **AVG handling:** Decomposed into SUM + COUNT_VALID via `AggregateSlot`; after the merge a DOUBLE AVG is finalized by `average_as_double()`, the same rounding as the ungrouped aggregate
- **STDDEV_SAMP:** Each local group emits a STRUCT of valid count (INT64), mean (DOUBLE), and M2 (DOUBLE, the sum of squared deviations). Local M2 comes from cuDF's one-pass groupby M2, which avoids the cancellation of a sum-of-squares difference but loses some relative precision for groups whose offset is large compared to their spread (as does DuckDB's Welford update). Merge uses cuDF `MERGE_M2`, then computes `sqrt(M2 / (count - 1))`. NULL inputs are skipped; fewer than two valid values yield NULL. Non-finite finalized results raise an out-of-range error. DISTINCT remains unsupported. The local and PARTITION schemas carry the STRUCT; the merge schema carries the final DOUBLE. Ungrouped aggregation uses the same state and finalization, obtaining local M2 from population variance times count because cuDF has no M2 reduction API.
- **COUNT(DISTINCT):** Implemented via `COLLECT_SET` aggregation with struct column synthesis
- **FILTER clause:** Same plan-time mask-to-null lowering and CPU-fallback rules as UNGROUPED_AGGREGATE above; group keys are never masked, so groups whose every row fails the filter still appear.
- **Grouping sets with STDDEV_SAMP:** Subtotals merge count/mean/M2 states with `MERGE_M2` before the final cross-batch merge and stddev finalization. The partial schema includes the set id and `GROUPING()` columns before the expanded aggregate carriers. An empty grand total carries a valid zero-count state and finalizes to NULL; the set id keeps duplicate grouping sets distinct.
- **DECIMAL overflow handling:** the same gate as the ungrouped aggregate (`sums_to_widen`): a DECIMAL32/DECIMAL64 SUM whose batch could overflow is widened to the next decimal width before `cudf::groupby`; a SUM proven safe runs at the input width and its per-group result is cast afterwards, so the merge sees one type either way. The plan-time bounds arrive in `cudf_aggregate_input_max_abs`. A DECIMAL128 SUM that provably fits 64 bits in the batch is computed over DECIMAL64 and cast back the same way (`decimal_sums_to_narrow`). As in the ungrouped aggregate, the merge checks SUM and AVG over DECIMAL128 inputs for 128-bit overflow before adding partials.
- **Integer SUM/AVG overflow handling:** a wide integer SUM over BIGINT (see the ungrouped aggregate; flagged in `cudf_aggregate_is_wide_integer_sum`) is gated the same way. A batch that could overflow INT64 produces a DECIMAL128 per-group partial with scale 0. While the previous batch had at most 64K groups (`split_wide_sum_max_groups`), it sums the high and low 32-bit halves of each value as two INT64 SUMs and combines them (`split_int64_halves`, `combine_int64_halves`); otherwise it groups over DECIMAL128 directly. A batch proven safe stays INT64 and is not widened, so high-cardinality GROUP BYs keep INT64 partials. `gpu_merge_impl::merge_grouped_aggregate()` therefore sees INT64 or DECIMAL128 partials per batch. Once any batch carries DECIMAL128 it widens the rest, and it also widens all-INT64 partials whose total magnitude reaches 2^62 (`partial_sums_may_overflow`). Otherwise it merges in INT64. The planner records DECIMAL128 as the alternate carrier of those columns on HASH_GROUP_BY and PARTITION (`wide_integer_sum_partial_types`, `set_alternate_physical_types`), so the task-level output-type check accepts either width. The merge's post-processing widens INT64 SUM results to HUGEINT's DECIMAL128 carrier (`to_hugeint_carrier`), passes DECIMAL128 through, and finalizes AVG with `average_as_double()`. A SUM or AVG over a HUGEINT input falls back to DuckDB when its total could pass 2^127, which cuDF would wrap: per batch when rows x max |v| could (`decimal_sums_to_narrow`), and at the merge when the partials' bound could (`require_decimal128_partial_sums_in_range`).
- **FIRST:** each `FIRST` is a carried column, not a cuDF request. The local batch is `[keys..., partials..., carried...]`: one `MIN` over row positions rides the same `cudf::groupby()` call and every carried column is gathered at its result, so all of them come from one row of each group. Under an `ORDER BY` (`first(v ORDER BY t)`, `last(v ORDER BY t)` decoded as a `first` under the reversed order, or a `DISTINCT ON` under an `ORDER BY`) the order-key columns follow the `FIRST` columns in the carried block, the `MIN` runs over each row's rank in `cudf::sorted_order` of those keys, and the minimum rank is mapped back to its row through the sort permutation; the merge ranks the partials again on the carried keys. With carried columns, at least one key, no cuDF request and no `ORDER BY` (an unordered all-`FIRST` list, including `SELECT DISTINCT ON (k)` with carried columns), `local_grouped_aggregate()` and the merge run `cudf::distinct` on `[keys..., carried...]` instead. A `FIRST` over several grouping sets or beside `GROUPING()` is refused by `create_plan(LogicalAggregate&)`
- **Sorted-key path:** a batch without a COLLECT_SET request whose single fixed-width, null-free key is verified ascending (`keys_ascending()`) is grouped with `cudf::sorted::YES` (run detection and segmented reductions instead of hashing). Unsorted batches keep the hash path. See [Sorted-Key Grouped Aggregation](optimizations.md#sorted-key-grouped-aggregation).
- **Low-cardinality kernel (enabled by default, `enable_low_cardinality_groupby`):** tried before the cuDF path for batches with one or two non-null one-character STRING keys and at most 64 groups, aggregating SUM/COUNT over non-null DECIMAL64 or INT64 inputs. Kernels in `src/cuda/low_cardinality_groupby.cu` map keys to dense group ids and accumulate per thread in registers (up to 8 groups) or per warp in shared memory (9-64 groups), combining into DECIMAL128 sums and INT64 counts. Any other batch returns `nullptr` and takes the cuDF path. See [Low-Cardinality Grouped Aggregation](optimizations.md#low-cardinality-grouped-aggregation).
- **Key members:** `group_idx`, `cudf_aggregates`, `cudf_aggregate_idx`, `cudf_aggregate_input_max_abs`, `cudf_aggregate_is_wide_integer_sum`, `aggregate_slots`, `has_avg`, `has_count_distinct`, `has_first`

### `sirius_physical_dense_count_join` — `DENSE_COUNT_JOIN`
**File:** `src/op/sirius_physical_dense_count_join.hpp`, `src/op/sirius_physical_dense_count_join.cpp`, kernels in `src/cuda/dense_count_join_impl.cu`

Fuses eligible `COUNT(col | *) GROUP BY key` over a preserved-side outer equi-join, replacing the
partitioned join and aggregate fragment. Children are normalized as [preserved, counted].

Both inputs are FULL barriers and are hash-partitioned on the join key, and the operator runs one
task per partition. Execution uses direct-address histograms or exact sparse aggregation;
ineligible and disabled plans retain the standard path. See [Configuration](configuration.md) and
[Fused Dense Count Join](optimizations.md#fused-dense-count-join-pr-1606) for the value rule, the
dense-versus-sparse gate and the dense fast paths.

DENSE_COUNT_JOIN is a sink parent: each direct child reports `is_sink()` and terminates its own
pipeline through the generic `build_pipelines()` protocol, so scans, streaming chains, joins,
aggregates and sorts can feed either input; the counted producer is built first. Materialized-CTE
and CTE scan roots are declined at plan time because their output does not arrive through a
child-owned pipeline, and a materialized CTE is declined at any depth of an input because the
operator's task hint can poll a MARK hash join inside that subtree before its sizing partitions
have run.

### `sirius_physical_window` — `WINDOW`
**File:** `src/op/sirius_physical_window.hpp`

Evaluates the window functions of one stage and publishes the input's payload columns followed by the results. The planner splits a `LogicalWindow` into stages and emits `PROJECTION (hidden key and argument columns) → WINDOW` for each. The operator has four modes, held as a variant, and `input_exchange()` tells the planner which exchange to put under it:

| Mode | Functions | `input_exchange()` | Input built by |
|---|---|---|---|
| Whole partition | aggregates whose frame is the whole partition, with or without `ORDER BY` | `hash` | `build_window_exchange`: `PARTITION (hash, FULL) → CONCAT`, one bucket per batch |
| Ranking | `rank`, `dense_rank`, `row_number` | `hash` | as above |
| Running | `SUM`, `COUNT`, `COUNT(*)`, `MIN`, `MAX` over `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` (no string `MIN` or `MAX`), with or without `PARTITION BY` | `hash` | as above; each bucket is sorted inside the task |
| Framed | aggregates over any other `ROWS` frame or any `RANGE` frame (`UNBOUNDED`, `CURRENT ROW`, or constant non-negative offsets), and the running aggregates the running mode does not take, with `ORDER BY` and with or without `PARTITION BY` | `sorted_full_key` (`sorted` when opted into partition-key cuts) | `build_window_sort_exchange` + `WINDOW_GHOST_SLICE`: full-key sort fused with `WINDOW_INDEX`, then parallel ghost slicing into positioned partitions |

The default framed input is `ORDER_BY → SORT_KEY_SAMPLE → SORT_SAMPLE → SORT_PARTITION → MERGE_SORT → WINDOW_INDEX → WINDOW_GHOST_SLICE` on the partition keys (`ASC NULLS FIRST`, if any) followed by the window order keys, cutting ranges on the full key with equal-key splitting enabled (`split_equal_keys::yes`). Window groups and equal-key peer runs may therefore span arbitrarily many sorted ranges, and unpartitioned framed windows (`OVER (ORDER BY ...)`) distribute across ranges the same way.

- `MERGE_SORT` and `WINDOW_INDEX` fuse into one pipeline (`MERGE_SORT::is_sink()` is false when parented by `WINDOW_INDEX`). As each non-empty range is merged on GPU, `WINDOW_INDEX` gathers its first and last full keys into a host `window_range_index` (`src/op/window/range_index.hpp`) and forwards the positioned batch into `WINDOW_GHOST_SLICE`'s `ORDERED` repository. It relies on each range arriving as one batch: `build_window_sort_exchange` keeps this sort's `MERGE_SORT` on its one-shot route, which publishes a range as one batch, whatever `sort_merge_mode` says.
- Across a `FULL` barrier, `WINDOW_GHOST_SLICE` finalizes the range descriptors once, inverts per-primary ghost envelopes into per-source-batch slice plans (`build_source_ghost_plans`), and schedules one independent task per sorted batch `b`. Each task prepares `b` once on its home GPU, routes `b` to `(partition_idx = b, position = b)` in `WINDOW`'s repository, and slices only the active partition/order/argument columns needed by neighbour primaries `p != b` into `(partition_idx = p, position = b)` (skipping unreachable gap batches for `RANGE` frames and dropping sparse slices that trim empty on GPU).
- Across a second `FULL` barrier, each `WINDOW` task drains one partition `p` (`window_framed_task_data`: `pre_ghosts ++ primary ++ post_ghosts`) through standard `prepare_for_processing`, concatenates active columns in source order, evaluates `evaluate_framed_window` over `[cursor_offset, cursor_offset + cursor_rows)`, and pairs the results zero-copy with `primary`'s payload columns. A partition whose concatenated input and ghosts exceed `2^31 - 1` rows or GPU memory capacity fails cleanly.
- Partition and order keys are compared in their carriers, except a `RANGE` offset's order key and aggregate arguments, which are restored to their logical types.

### Whole-partition window evaluator
**File:** `src/op/window/whole_partition.hpp`, `src/op/window/whole_partition.cpp`

`evaluate_whole_partition_window()` computes `SUM`, `AVG`, `COUNT`, `COUNT(*)`, `MIN` and `MAX` over the whole partition of one table. Like the framed evaluator it is split into a host-only `plan_whole_partition_window()`, which validates and returns a `whole_partition_plan`, and an execution step. The window planner builds the plan in `plan_window_stage` (declining the window if planning throws) and `sirius_physical_window` executes it on each bucket. Execution runs one `cudf::groupby()` (reductions when there are no partition columns) and joins the per-partition values back to the input rows with `cudf::distinct_hash_join`, so it does no sort and the results keep the input row order. `SUM` accumulates exactly in `DECIMAL128` and throws on overflow. The only per-bucket decision is whether an `INT64`, `DECIMAL32` or `DECIMAL64` sum must be widened to `DECIMAL128` (`preparation::widen_if_needed`, decided by `sums_needing_widening` from the bucket's values). A floating point `MIN` or `MAX` orders NaN above every other value, as in DuckDB, with the helpers in `src/op/window/float_extremum.hpp`. `AVG` divides the sum by the count with `average_as_double()`, the same rounding as the aggregates.

### Framed window evaluator
**File:** `src/op/window/frame.hpp`, `src/op/window/framed.hpp`, `src/op/window/framed.cpp`

The evaluator is split in two. `plan_framed_window()` is a host-only function of the input column types, the partition and order columns and the aggregates. It does all validation (throwing `std::invalid_argument`, so a planner can decline) and returns a `framed_window_plan`: the value columns to prepare (casts to the sum type, NaN to NULL, NaN flags), the deduplicated cuDF rolling requests grouped by frame with each frame's execution strategy, and a recipe per output (a request as is, `sum / count`, or a NaN-restoring float extremum). `evaluate_framed_window(plan, table)` only executes it. `evaluate_framed_window()` computes `SUM`, `AVG`, `COUNT`, `COUNT(*)`, `MIN` and `MAX` over a `ROWS` or `RANGE` frame (`window_frame`) of one table that is already sorted on the partition columns and the order keys. It neither sorts nor reorders: the results are in the input row order. Each aggregate has its own frame, and aggregates that read the same prepared column over the same frame share one cuDF rolling aggregation (so `SUM(x)` and `AVG(x)` share the sum). `ROWS` frames run `cudf::grouped_rolling_window`. A `RANGE` frame whose endpoints are only `UNBOUNDED` and `CURRENT ROW`, with one order key or several, runs `cudf::grouped_range_rolling_window` over the peers of each row. A `RANGE` frame with an offset endpoint needs exactly one order key: `cudf::make_range_windows` computes the per-row windows (preserving temporal `+/-infinity` peers across offsets and reversed bounds) and `cudf::rolling_window` evaluates them. SQL planning translates constant non-negative `RANGE` offsets via DuckDB's `WindowRangeBoundary` / `WindowRangeCast` metadata when the widened order key and offset match Sirius's native signed integer, decimal (including cross-scale alignment), `DATE`, or `TIMESTAMP` (`_S`, `_MS`, `_US`, `_NS`, with `months == 0`) representation. `evaluate_framed_window` also accepts an optional `[cursor_offset, cursor_offset + cursor_rows)` slice so cross-batch window tasks compact raw request results to the primary cursor before output finalization. A frame whose start lies after its end (e.g. `ROWS 3 PRECEDING AND 5 PRECEDING`) is empty: for `ROWS` the evaluator bypasses cuDF, which rejects such bounds, and returns zero for `COUNT` and `COUNT(*)` and NULL for `SUM`, `AVG`, `MIN` and `MAX`; for `RANGE` it clamps windows that would end before they start. `RANGE` offsets are host integers in the order key's unit and must fit that type. A `SUM` over `DECIMAL128` values is checked against `DECIMAL(38)` only after the frame was summed, so a frame sum that wraps its 128 bit accumulator is not detected; the window planner declines a framed `SUM` or `AVG` over a `DECIMAL` wider than 18 digits for that reason. Shared typing (`window_sum_type`, `window_result_type`, `check_decimal_sum_fits`) lives in `src/op/window/aggregate_types.hpp`. The parts of a plan both aggregate evaluators share (`window_aggregate_plan`: value columns, requests and output recipes, with the builder, value preparation and output assembly) live in `src/op/window/aggregate_plan.hpp`. A floating point `MIN` or `MAX` plans an extremum over the argument with NaN replaced by NULL and a `MAX` over its NaN flags. At execution the argument is checked for NaN once (`make_nan_free_argument`): without NaN the extremum reads the argument as it is and the flag request does not run, and with NaN `restore_nan` puts NaN back from the flags. A framed `WINDOW` runs it on each merged range of its sorted input.

### Ranking window evaluator
**File:** `src/op/window/ranking.hpp`, `src/op/window/ranking.cpp`

`evaluate_ranking_window()` computes `rank`, `dense_rank` and `row_number` over the window `ORDER BY` of one table. It sorts the partition columns and order keys with `cudf::stable_sorted_order()`, gathers only those key columns, runs a sorted `cudf::groupby` scan with the rank (`MIN` or `DENSE`) or count aggregation, and scatters the `INT64` results back to the input row order. The payload columns are neither sorted nor copied. Each order key has its own direction and NULL placement. With `row_number` only, the order keys are sorted on but not gathered. A window without `PARTITION BY` is one partition: a constant column stands in for the partition key, and the whole input is one bucket on one GPU. The input, the results and the scratch memory must then fit on that GPU, and the input must have fewer than 2^31 rows.

### Cumulative window evaluator
**File:** `src/op/window/cumulative.hpp`, `src/op/window/cumulative.cpp`

`evaluate_cumulative_window()` computes `SUM`, `COUNT`, `COUNT(*)`, `MIN` and `MAX` over the frame `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` of one table. It sorts like the ranking evaluator, gathers the partition columns and the argument columns, runs a sorted `cudf::groupby` scan with the sum (with overflow detection for `DECIMAL128`), count, min or max aggregation, fills the NULL results of rows with a NULL argument from the closest value before them in the same partition (`groupby::replace_nulls` with `PRECEDING`), and scatters the results back to the input row order. `SUM` accumulates like the whole-partition `SUM` and throws on overflow. `MIN` and `MAX` take integer, decimal, floating point, date and timestamp arguments. Over floating point they order NaN above every other value with the same helpers as the whole-partition evaluator: an argument without NaN is scanned as it is, and an argument with NaN is scanned with NaN replaced by NULL, then NaN is restored from a running NaN flag. A window without `PARTITION BY` is one partition on one GPU. The input, the results and the scratch memory must then fit on that GPU, and the input must have fewer than 2^31 rows.

## Pipeline Breakers (Sirius-Specific)

These operators are injected during pipeline splitting. They don't map to DuckDB logical operators.

### `sirius_physical_partition` — `PARTITION`
**File:** `src/op/sirius_physical_partition.hpp`

Routes rows using explicit key columns and normalization types supplied by the physical planner.
Complex join keys are materialized into columns before this description is constructed.

- **Routing:** hash, single-destination, replication, and resident-device selection use a resolved
  `partition_layout`. Sort range routing retains its separate implementation pending the ordered
  repository work.
- **Order-preserving hash partition:** a `HASH` partition whose single fixed-width, non-floating-point key is ascending uses a stable partition (`src/op/partition/gpu_partition_impl.cpp`), so rows keep their input order within each partition and sorted partials stay sorted for the merge; any other input uses `cudf::hash_partition`. Both assign rows by MurmurHash3 row hash modulo the partition count, so a key lands in one partition whichever path a batch takes. See [Order-Preserving Partition and Sorted Merge](optimizations.md#order-preserving-partition-and-sorted-merge).
- **Fixed layout:** `set_fixed_layout()` supplies the destination count/placement without a sizing
  consumer. Conflicting changes to an installed layout are rejected.
- **Hash partition memory:** the reordered temporary is cloned one column at a time into all
  destination partitions. Each temporary column is released after its copies are submitted on
  the same CUDA stream. The original input remains read-only and available for an ordinary
  operator retry if allocation fails. For size-preserving columns, the cloning phase needs
  approximately `2N + L` live payload bytes including the input, where `N` is the input size and
  `L` is its largest column, instead of `3N`. Hashing workspace, casts, dictionary decoding,
  output representation changes, and allocation overhead can raise the overall peak.
- **Cold reservation estimate:** for fixed-width columns with a known hash layout, no actual
  key casts, no alternate carriers, and no order-preservation request, reserve the larger of
  the cloning peak (approximately `N + L`, capped at `2N`) and the hashing peak (the reordered
  table plus cuDF's row-index arrays and partition histograms). Allow a third row-index array
  for nullable/wide-column gathering or fallback scatter. Infer row count and the largest column
  from input bytes and physical column widths, allowing for a validity mask and buffer alignment.
  Hashing workspace uses the full partition count and is not capped at `2N`, since row indices
  can exceed the payload for narrow schemas. Match cuDF's dispatch using the execution GPU's
  shared-memory limit: when the partition count is at least that limit divided by the row-index
  width, omit the two per-block histograms used only by the shared-memory path. If the device
  limit cannot be queried, retain the larger estimate. Variable-width columns, representation
  changes, unresolved layouts, and the order-preserving path retain the `2N` fallback.
  Forwarding layouts need no partition workspace.
  Resident input is already accounted for; the executor adds input materialization separately
  when needed. This is a cold-start payload heuristic, not an upper bound on cuDF scratch;
  measured execution history and allocation-failure retry floors still apply.
- **Adaptive layout:** explicitly bound input policies resolve count, placement, and consumer
  execution requirements once through `partition_exchange`, before any input claim. PARTITION
  contains no join/groupby type dispatch or sibling-role discovery. A bound input that is not the
  sizing input and sits under a BUILD_FILTER first waits on its own BUILD_FILTER stage, not on the
  sizing input.
- **Publication:** `routed_operator_data` attaches a destination index to each output batch.
  Indexed publication is available on every physical operator; receivers need no sizing API.
- **Placement:** consumer policy validates admitted GPUs and shares the placement with its input
  routers and receivers. Stateful tasks retain the existing device stamps.
- **Projected sizing:** aggregate fanout can latch a projected input size under a `PARTIAL`
  ingress; measurements floor the projection. See
  [data management](data-management.md#runtime-data-size-estimation).
- **Input groups:** a hash PARTITION of two or more partitions takes the batches waiting at its
  port, up to `concat_batch_bytes` and at most 2 GiB, as one task (`claim_input_group()`), and
  their rows of one partition leave as one batch. A group of batches on a GPU also stays under
  an eighth of that GPU's memory limit, since its task holds about three times the group. An
  output starts another batch before its STRING columns reach cuDF's threshold for 64-bit
  offsets (2^31 - 1 characters by default). A group holds
  batches of one memory space and never waits for more input. A partition that keeps a single sorted key's row order (above), an
  ordered input and `concat_batch_bytes: 0` keep one batch per task.
- **Dynamic filters:** a hash-join build-input observer records arrivals, certifies before claims,
  contributes before scatter, publishes after successful scatter, and closes on finalization.

### `sirius_physical_build_filter` — `BUILD_FILTER`
**File:** `src/op/dynamic_filter/sirius_physical_build_filter.hpp`

Publishes an optional equality-key Bloom filter before a RIGHT_SEMI/RIGHT_ANTI join's probe-driven partition sizing. Both joins preserve only build-side rows, so probe rows with no matching build key can be removed safely. The stage requires dynamic filters, `enable_dynamic_filter_multi_partition`, a positive Bloom cap, and admitted INT32 or INT64 keys.

- **Complete input:** a FULL barrier and finished source pipeline let the arrival ledger certify every original batch before any is popped. Certification is independent of downstream partition count; accumulation inside ordinary PARTITION still requires more than one output partition.
- **GPU execution:** scheduled tasks contribute keys to the owning join's publication session and forward the same batches unchanged. The final contribution publishes before stage completion, while partitioning and join strategies remain unchanged.
- **Fallback:** unsupported input or an optional publication failure keeps the data path intact. Consumers never wait on filter channels, and there is no global scan barrier. See [early publication](dynamic-filters.md#early-publication-for-right-semianti-joins).

### `sirius_physical_concat` — `CONCAT`
**File:** `src/op/sirius_physical_concat.hpp`

Groups batches within an existing partition layout and preserves each output partition index.
The caller selects the grouping requirement:

- `concat_all = true`: waits for producer completion, then emits one indexed batch per nonempty input partition, forwarding singletons;
- `concat_all = false`: retains byte-target grouping, including oversized singletons and the final under-target tail.

Group selection also checks available row-count metadata before claiming or transferring input.
Bounded groups stop before exceeding the cuDF row-count limit; a complete partition above the
limit is rejected. Execution checks the actual prepared tables, including representations
without row-count metadata. Input preparation and allocation failures use the standard
partitioned task and executor OOM path.

### `sirius_physical_passthrough_sink` — `PASSTHROUGH_SINK`
**File:** `src/op/sirius_physical_passthrough_sink.hpp`

Ends its input's pipeline and forwards every batch unchanged into a port of its consumer. The
planner puts it in three places:

- at the end of each arm of a `UNION`, feeding that arm's `"union_{i}"` port. It replaces the join
  arm's `PARTITION -> CONCAT` chain, which a union needs neither half of;
- below a `STREAMING_LIMIT`, which claims its slices from complete input behind a FULL barrier;
- below a coalescing `ORDER_BY`, which reads its producer's batches from its `"default"` port
  through a PARTIAL barrier, so that one sort task can claim several of them (see
  [ORDER_BY](#sirius_physical_order--order_by)).

Its properties:

- **Emits `pipelineable_operator_data`, not `partitioned_operator_data`.** With no partition and no
  stamped device the task creator selects a device by data locality instead of a partition
  placement, so each batch is consumed on the GPU its scan produced it on.
- **Owns a `UNION` arm's port name.** `sirius_physical_union::input_port_for` returns a
  `string_view` into `_union_port_label`, which the wiring descriptor and `next_port_info` retain
  for the life of the query. The other two consumers read the `"default"` port.
- Inherits the base task-driver methods: it is single-input, so `UNION`'s fan-in hazards cannot
  arise.

### `sirius_physical_sort_sample` — `SORT_SAMPLE`
**File:** `src/op/sirius_physical_sort_sample.hpp`

Computes P-1 partition boundary rows for range partitioning from key rows of every sorted batch.
The SORT_KEY_SAMPLE that ends the producing pipeline adds the key rows of each batch to the
store this operator shares with it (`key_sample()`) before the batch reaches the input port.

`sort_sample_bytes` is the input to see before the boundaries are chosen. The default, 0, waits
for all of it. Input that ends before a nonzero value is reached is used whole. In a distributed
plan, a sort whose rows are exchanged between workers and that is left at 0 takes one scan batch,
because workers weight their samples by this budget (`set_cross_worker_boundaries()`). A sort that
stays on worker 0 still waits for all its input.

The boundary task writes what it chooses into the sort's range layout (`sort_range_layout`,
`src/op/sort_range_layout.hpp`): the partition count, the boundary rows, the equal-key fractions
and the sizing statistics, and in a distributed sort the range exchange's boundaries and, for
each, the fraction of the rows equal to it that go to the lower worker. The planner
hands the same layout (`range_layout()`) to the operators that cut rows by it, SORT_PARTITION and
the range EXCHANGE_SINK, so neither holds this operator. The layout is `ready()` once the
partitions are set. From then on the partition count, the equal-key fractions, the sizing
statistics and the exchange boundaries do not change. The input batch count still rises as this
operator passes the remaining batches through, and SORT_PARTITION frees the boundary rows when its
pipeline ends.

Without a cross-worker hook, boundary computation is one task that takes one batch, and follows an explicit `BoundaryState` lifecycle: `NOT_DONE → SCHEDULED → DONE`. A distributed sort has a hook and differs: see the two-task path below.
- `get_next_task_hint()` waits in `NOT_DONE` until the upstream pipeline finishes, or until a nonzero `sort_sample_bytes` of input was handed over and a batch waits, then signals READY; it returns `std::nullopt` while `SCHEDULED` so at most one boundary task is in flight.
- `get_next_task_input_data()` (overridden) claims one waiting batch for the boundary task and moves the state to `SCHEDULED`.
- The boundary task's peak is set by the key rows of the whole input, not by its one batch. Its input therefore excludes the task from the pipeline's memory history (`operator_data::exclude_from_memory_history()`): `no_history_peak_memory_estimate()` sizes the task (twice its batch plus twice the kept key rows, which are on the GPU copied and merged), and the task's peak is not recorded, so the later one-batch tasks are not sized by it.
- `execute()` copies the kept key rows to its GPU, merges them, computes boundaries, and moves to `DONE`. Range sizing uses measured input when upstream is finished, otherwise the runtime byte estimate when available, then the planner estimate; the number of ranges follows from that size as described under *Range count* below. If a GPU allocation throws (e.g. OOM), the state stays `SCHEDULED`, the key rows stay, and the rescheduled task retries with the same input, preventing a duplicate boundary task.
- With equal-key splitting enabled (`split_equal_keys::yes`, passed by `ORDER BY` and default full-key framed windows; explicit partition-key framed cuts pass `no`), each boundary also records the fraction of sampled rows equal to its full sort key that precede it. The policy is a required constructor argument (`split_equal_keys`), with no default. Repeated boundary keys are retained whenever fractions are present, because their fractions can identify different cuts within the same key. A cross-worker hook is asked for the same split (`request::split_equal_keys`): `sample_all_gather_boundaries` returns fractions for this worker's `SORT_PARTITION` boundaries, taken from the part of the global sample inside its range, and gives the range exchange's boundaries their own fractions, so a key with many rows is also cut between workers.
- Once `DONE`, the operator falls back to default scheduling and passes through remaining batches unchanged.
- Counting repeated boundaries is best-effort: a GPU allocation failure or a retryable CUDA launch error records `repeated_boundaries=unavailable` and keeps the completed boundaries. The task is not retried for it, because the distributed hook rejects a second run and the query would fail. Any other error propagates.

**Range count.** `choose_sort_ranges()` (`src/op/sort_range_count.hpp`) derives the number of ranges from the input size under a `sort_range_policy` the planner sets (`set_range_policy()`):

- `max_sort_partition_bytes`, when set, is the target range size and decides alone.
- Without auto sizing, the target is `max_sort_partition_memory_fraction` of the GPU memory free when the boundaries are chosen. This holds with `sort_partition_auto_sizing` off, for an operator built without the planner, and for the sort under a framed `WINDOW`.
- With auto sizing (`sort_partition_auto_sizing`, default on, a query `ORDER BY` only) the target is that fraction of the GPU's memory limit, so the count does not move with the memory in use. When this worker's data and its sorted copy do not fit its GPUs, runs are spilled while the sort still produces them, and the target is a tenth of the limit, which keeps more of each merge on the GPU. A planner estimate in a distributed sort covers every worker, so an equal share of it is what must fit. The merge route then adds its own term:
  - `sort_merge_mode = 'one_shot'`: a range must also fit with its merge temporaries, 3 × its bytes plus 8 bytes per row, for two merges at once;
  - `'windowed'` on several GPUs: one range per merge task a GPU runs at once, within bounds on how small a range and a piece of an input batch may get;
  - `'auto'`: ranges small enough to be merged whole, whose merges could not run side by side on the GPU, give way to fewer ranges large enough to be merged in windows. The target becomes the size of those ranges, since a worker of a distributed sort takes its count from the target.

Every rule keeps two bounds: a range is expected to hold at most half cuDF's column limit in rows, and there are no more ranges than sampled rows. The doc comment of `choose_sort_ranges()` has the exact terms and constants; the rule that decided is in the DEBUG line `Sort sample: … rule=…`.

**Backlog bound.** With `sort_input_backpressure`, `wrap_order_by` gives the operator a limit (`set_input_backlog_bytes()`), the same amount as ORDER_BY's `max_backlog_bytes`, whichever mode the local sort is in. Once the boundaries exist (`DONE`), `input_backlogged()` is true while the producer is still running and the sorted runs waiting in the port, plus the producer's unfinished tasks at the average size of those runs, reach the limit; the pipeline that sorts then gets no further task. `runs_ahead_of_producer()` schedules this operator's pipeline ahead of that one, so a run is cut as soon as it exists, and each of its tasks asks the task creator for the next (`task_creator::schedule(this)`), which is what restarts the producer (see [Input backlog](task-creator.md#input-backlog)). The bound never applies before the boundaries exist, when the runs wait for the sample and not for a task, nor with a cross-worker hook, where they wait for the other workers. With the default `sort_sample_bytes = 0` the boundaries are chosen only once the input has ended, so the bound acts only with a nonzero `sort_sample_bytes`; the pipeline order is the same either way.

`set_boundary_key_count(n)` restricts the boundaries to the first `n` sort keys; by default all keys are used. A prefix shorter than the sort key requires `split_equal_keys::no` and is rejected otherwise. With a prefix, the boundary table holds only those columns.

With splitting disabled (prefix or not, such as a framed `WINDOW` opted into partition-key cuts) the boundaries carry no fractions: rows equal on the boundary keys always land in the same range, and duplicate boundary rows are removed, so `get_num_partitions()` is the number of distinct boundaries plus one (the duplicates stay if removing them hits an error the task would retry on). The first range can be empty, when the first boundary is the smallest boundary key value. With splitting enabled neither holds: equal keys may be split and repeated boundaries stay. `repeated_boundaries` is counted before any removal in both cases.

With a cross-worker hook (a distributed sort) the boundary work is two tasks, so that no GPU worker thread waits for another worker: `NOT_DONE → SHARING → SHARED → SCHEDULED → DONE`.
- The first task (`SHARING`) merges the kept key rows and gives the hook this worker's sample (`share()`). It ends in `SHARED` without waiting for the other workers.
- In `SHARED` no task exists. `all_ports_empty()` stays false, so the pipeline stays open, and `get_next_task_hint()` signals READY once the hook is `ready()`. The hook's wake-up schedules the pipeline when the last worker's sample arrives.
- The second task (`SCHEDULED`) takes the boundaries the hook makes from every worker's sample (`make()`) and moves to `DONE`.
- Neither task takes a batch: their input is an `input_free_operator_data`. The sorted batches stay in the port, where they can be spilled, and pass through once the state is `DONE`. A worker with no input runs both tasks too, since the other workers wait for its part.
- `no_history_peak_memory_estimate()` sizes the first task from the kept key rows, and the second from the summaries the hook holds (`make_peak_bytes()`). The second task is sized for what it will make and for nothing it will skip, each part at most the size of the summaries:
  - the summaries that landed in host memory, which are copied back to the GPU. With the non-default `per_stream_reservation: true` this copy is left out: the converter makes it on its own stream, outside the task's reservation, and reserving for it would take the room it needs.
  - the merged sample, when more than one worker sent a summary. One summary is used as it is.
  - the range exchange's boundaries. The exchange takes one row fewer than there are workers, so a sample with fewer rows gives a row more than once, and the estimate counts the copies.
  - this worker's own boundaries, when it keeps more than one partition. With equal-key splitting, sizing and reservation both use the count of `size_own_sort_ranges()`, and boundaries that share a sampled key hold it once.
- A summary that the second task copied back from host memory is freed on the converter's stream, not on the task's. If the task fails, `make()` waits for the task's stream before it lets the copy go, and rethrows the failure unchanged.
- A sharing that failed (a peer's error, the time limit) fails the query when the task creator asks for the second task: `get_next_task_input_data()` throws the hook's error (`throw_if_failed()`), so no task is made and the error waits for no GPU memory.

### `sirius_physical_sort_partition` — `SORT_PARTITION`
**File:** `src/op/sirius_physical_sort_partition.hpp`

Range-partitions data according to the sort's range layout, which SORT_SAMPLE's boundary task
writes. The planner sets the layout (`set_range_layout()`); the operator holds no reference to
SORT_SAMPLE. It frees the layout's boundary rows when its pipeline ends.
With a positive equal-key fraction, it cuts within matching rows in each sorted batch. A fixed
hash of the batch ID supplies a reproducible rounding offset, spreading small batches across
ranges. With no positive fractions, it uses the existing lower-bound cut. Splitting requires
boundaries containing every sort key; it preserves key order but may change the order among ties.

Batches are compared with the boundaries on as many leading sort keys as the boundary table has columns, so a key prefix set on SORT_SAMPLE applies here without a second setting. A batch whose key columns differ in physical type from the boundaries throws `internal_exception`: boundary rows come from the sample batches, so a column must use one carrier in every batch reaching the sort.

A task with one input batch leaves one slice of it per range. A task with several, which the source of a range exchange hands out in a distributed sort whose local ORDER_BY coalesces (`sirius_physical_exchange_source::group_batches()`, see [distributed-sirius.md](distributed-sirius.md)), cuts every batch and then, per range, concatenates the slices and sorts them as one run with `gpu_order_impl::local_order_by()`. The run is sorted on every sort key, also where the boundaries hold only a prefix of them. A range then reaches MERGE_SORT as one run per group instead of one per exchanged piece, and the runs are large enough to be compressed when they are spilled. A run is at most `kMaxRunBytes` (512 MiB, estimated at the average row size of each batch), so a range that takes most of a group leaves several. The characters of each string column are measured per slice, and a run also ends before one of them passes what a string column with 32-bit offsets holds (`plan_runs()`). A retried task leaves one run per slice, as a task with one batch does, so it allocates no concatenation and sorts nothing again. The batches of one task must lie in one GPU memory space.

Each range slice or run is published to its original repository partition, retaining indices even when
intermediate ranges are empty. A FULL barrier separates SORT_PARTITION from MERGE_SORT.
The operator counts rows, data bytes, and slices per range when `sink()` publishes each slice.
At finalization, one INFO line `[sort_partition][stats] op=… tasks=… batches_in=… runs_out=… partitions=…`
gives the tasks that cut input, the batches they cut and the slices and runs they left, and `Sort ranges:` logs the claimed input batch count, sample size, key-row
count, stride, whether equal-key splitting is enabled, the number of boundaries with positive
fractions, target and observed range sizes, while
`Sort range sizes:` lists each range's row and byte counts at DEBUG level.

### `sirius_physical_merge_sort` — `MERGE_SORT`
**Files:** `src/op/sirius_physical_merge_sort.hpp`, `src/op/sirius_physical_merge_sort.cpp`, `src/op/merge/` (`merge_config`, `windowed_merge_input`, `windowed_merge`, `bounded_kway_merge`, `merge_chunk_position`, `merge_sort_stats_log`, `detail/`)

Merges the sorted runs of each range partition into the query's output order. Every batch that
SORT_PARTITION publishes to a partition is one sorted run. The operator starts after the
SORT_PARTITION producer finishes (FULL barrier) and skips empty partitions.

The chain `MERGE_SORT → SORT_PARTITION → SORT_SAMPLE → SORT_KEY_SAMPLE → ORDER_BY` is built in `build_sort_exchange` in `src/planner/sirius_plan_sort_exchange.hpp` for both a query `ORDER BY` and the input of a framed window (`build_window_sort_exchange` appends `WINDOW_INDEX` above `MERGE_SORT` for full-key framed windows). Its `sort_exchange_options` requires an explicit `split_equal_keys` policy: query `ORDER BY` and full-key framed windows pass `yes`, while partition-prefix cuts pass `no`. The options also say how MERGE_SORT merges: `merge` holds the merge settings (one-shot by default) and `device_budget` the provider of the GPU memory and task concurrency that windows are sized from. `sort_exchange_options::from(params, split)` copies the query's `sort_merge_*` settings, and `wrap_order_by` in the plan generator adds the device budget. Three options are set only for a query `ORDER BY`, by `wrap_order_by` from the settings and the running engine: `run_limits` (with them, and a schema and sort keys that allow it, ORDER_BY coalesces and the chain ends in `ORDER_BY → PASSTHROUGH_SINK → input`), `auto_range_sizing` and `input_backlog_bytes` (both for SORT_SAMPLE). `build_window_sort_exchange` leaves them at their defaults, so the sort under a framed window stays per batch, sizes its ranges from the free GPU memory and holds no producer back. `coalesce_string_keys` comes from the settings for both and has no effect without `run_limits`.

#### Routes

A partition takes one of two routes, chosen when its first task is created (`arm_partition()`):

| Route | Task input | Behaviour |
|-------|------------|-----------|
| one-shot | `pipelineable_operator_data` holding every batch of the partition | One task pops the whole partition, uploads it to the GPU and merges it with `gpu_merge_impl::merge_order_by()` (cuDF multi-way merge). Peak memory grows with the partition: its runs, the merge temporaries and the merged output. |
| windowed | `merge::windowed_merge_input` holding cursors, not batches | A chain of tasks, one at a time per partition, reads the runs in bounded windows. The runs stay in the input repository on whatever tier they are in. Peak memory is a few windows per run and one output chunk. |

The `sort_merge_mode` setting selects the route (see
[Sort Merge](configuration.md#sort-merge)):

| `sort_merge_mode` | Route |
|-------------------|-------|
| `one_shot` | Always one-shot. Output position is the partition index. |
| `windowed` | Windowed, unless the partition is one of the exceptions below. |
| `auto` (default) | Windowed when any batch of the partition is not on the GPU tier, when the partition has 2^31 - 1 rows or more (a one-shot merge writes one cuDF table), when the partition's bytes plus its output (the same bytes again) exceed `sort_merge_one_shot_max_fraction` of the device's total GPU memory, or when the one-shot merges of the sort do not fit the device together (below). Otherwise one-shot. |

A partition under the threshold is not merged alone: merge tasks of several partitions run at the
same time, next to the runs of the partitions that wait. `merge::one_shot_peak_bytes()` adds up
what the device then holds: its share of the runs of the whole sort (the bytes of every partition,
divided by the number of GPUs) plus, for the largest partitions under the threshold, one per
merge task the device runs at once, twice the partition's bytes and 8 bytes per row for the merge
temporaries and the output. When that exceeds the device's total GPU memory, the partitions under
the threshold are windowed too. So every partition of a sort larger than the device is windowed,
whether or not its own runs are on the GPU when it is armed, and its route does not depend on
which runs a downgrade happened to move. `sort_merge_disabled_rules` bit 512 switches this off.

In `auto` mode a partition whose only run is on the GPU has nothing to merge: it is forwarded on
the one-shot route whatever its size (bit 128 switches this off). In `windowed` mode it is still
read by a windowed task.

In `auto` and `windowed` mode these partitions take the one-shot route:

- a fetched column (a sort key or an output column) is nested (LIST or STRUCT), or any column is
  nested and the partition has more runs than the fan-in cap, because an intermediate pass rewrites
  every column;
- late materialization is installed on the operator (`has_late_materialization()`);
- no batch exposes its column types (for a compressed batch, its header cannot be parsed), a batch
  has no row count, the partition has zero rows, or a sort key is not a plain column reference.

A one-shot partition sets `set_materialize_on_gpu(true)` on its input, which in these modes
overrides the port's residency policy for that task (see
[Input Residency and Downgrade Priority](memory-management.md#input-residency-and-downgrade-priority)).
An operator that never receives settings through `set_merge_settings()` behaves as `one_shot`.

**One batch per range.** The one-shot route publishes a range as one batch; the windowed route
publishes it as a sequence of chunks. The framed window stages above a sort rely on each range
arriving as exactly one positioned batch (`WINDOW_INDEX` records one batch per range), so that sort
always merges one-shot: `build_window_sort_exchange` sets `options.merge.mode = one_shot`, whatever
`sort_merge_mode` says. Directly under `WINDOW_INDEX`, `MERGE_SORT::is_sink()` is false, so both
operators fuse into one pipeline.

The sizes of a windowed partition (`merge::derived_merge_config`: window rows, output target,
fan-in, one-shot fraction) are derived once at arming from the settings, the device's GPU memory and
the partition's run count and row width. `set_device_budget_provider()` supplies the GPU memory and
task concurrency. `wrap_order_by` passes `make_device_budget_provider()` over the engine's memory
manager and the configured GPU executor thread count (`merge_device_budget()`). The provider reports
the GPU memory space holding most of the partition's bytes (the smallest GPU space when no run is on
a GPU). The GPU memory it reports is the space's free bytes plus the bytes reserved by tasks in
flight (`get_available_memory() + get_total_reserved_memory()`): the derivation already divides it
among the concurrent tasks, so partitions of a device get the same sizes whichever task is running
when each is armed. Bytes allocated outside a reservation (resident batches, kept window buffers)
stay subtracted. An operator without a provider (one constructed directly, or planned without an
initialized engine) uses the majority space (or the last one it saw, or 8 GiB with a warning when it
has seen none) and the default GPU executor width.

Two rules apply to that budget at arming:

- **Floor.** The derivation uses at least a quarter of the device's GPU memory
  (`merge::kBudgetFloorFraction`). The runs are spilled first, so on a full device the free bytes
  at arming are whatever a downgrade had freed at that instant; without the floor the same query
  runs with windows several times smaller or larger from one execution to the next.
- **Divisor.** The budget is divided by the partitions that can be open, not by the executor
  width: `clamp(partitions that hold batches or are armed, 1, executor threads)`. The same number
  is the open-partition cap (below), so two partitions under sixteen threads are sized, and
  opened, as two.

#### Continuation tasks

`_partitions` maps each partition to a `partition_merge_state`, guarded by `_drain_mutex`. It holds
one `run_state` per run, the next output chunk index and an `in_flight` flag.

- **Cursors.** A run is a list of batch ids in key order (`merge::merge_run`): one batch, or the
  batches of an intermediate run. A `merge::merge_input_cursor` is the run plus the next unread
  `(batch, row)`. Cursors hold no device state.
- **Peek without pop.** Arming reads batch ids, row counts, sizes, tiers and column types through
  `get_batch_ids()` and `get_data_batch_by_id()`. The batches are not popped and the task does not
  subscribe them, so they stay spillable while tasks are queued and running. Zero-row batches are
  popped at arming.
- **Arming never waits for a batch lock under `_drain_mutex`.** `on_input_batch_pushed()` records
  each run's rows and bytes when it arrives, and arming uses `try_to_read_only()`. A run that is
  locked by a tier move counts as off the GPU. When such a run was never sized, or no readable
  batch exposes the schema, the partition stays unarmed (`arm_deferred`): a committing task makes
  it armable again, and when no task is in flight the task-creation thread waits for that batch
  outside the mutex and arms again. When only the header of a compressed batch names the schema,
  it is parsed once per partition, outside the mutex, before the partition is armed.
- **One task per partition at a time.** Each task starts from the cursors the previous one
  committed. Different partitions run in parallel. `get_next_task_hint()` returns READY only when
  some partition can produce a task: one not armed yet that holds batches, or an armed one with
  runs, no task in flight and room under the open-partition cap. It returns no hint otherwise.
- **One positioned chunk per task.** A task runs one `merge::windowed_merger::run()`, which
  returns one table of about `output_target_bytes`, or of the rows one cuDF table holds when
  narrow rows reach that count first. A final-pass task fetches the output columns
  plus the keys they lack, drops the key-only columns and publishes one batch.
- **One merger per task chain.** The `windowed_merger` is kept in the partition's state between
  tasks (`partition_merger`: the merger, its cursors and the run ids they belong to), so rows a
  task read into a window buffer but did not emit are not read again by the next task. A task
  moves it out under `_drain_mutex`, runs it without the mutex, and puts it back at commit. A new
  merger is built when the task's GPU memory space or window sizes differ (an OOM shrink), when the
  run set changes (an intermediate pass starts or ends), and after any failed task. A run that
  ends before the others does not force a rebuild. Between tasks the merger holds references to
  the unread batches and its window buffers stay allocated on the GPU, but it keeps no reader
  state, so a run that is downgraded between two tasks gives its memory back
  (see [Windowed Merge Memory](memory-management.md#windowed-merge-memory)).
- **Open partition cap.** A windowed partition is *open* while it has a task in flight or keeps
  its merger. A kept merger's window buffers are in no repository, so they cannot be spilled, and
  the window budget (`derive_merge_config()`) assumes one merger per concurrent task of a device.
  `get_next_task_input_data()` therefore plans a task for a partition that holds no merger (its
  first task, or the first task of a new pass) only while fewer partitions are open than the
  `device_budget::concurrent_tasks` the partition was sized with (`at_open_partition_cap()`);
  otherwise it skips the partition, and `get_next_task_hint()` does not report it. The open
  partitions are counted once per sweep over the partitions (`open_windowed_partitions()`), not
  once per waiting partition, so a sweep stays linear in their number. Open partitions
  are always served, so they finish, and the commit that closes one schedules the operator again,
  which opens the next waiting partition. The count is per device, like the budget: an open
  partition counts on the device of its merger or running task, and one whose first task has not
  started counts on every device, because it may land on any. Arming is not delayed (it allocates
  nothing on the GPU), and one-shot partitions are neither counted nor held back: they keep no
  merger and their inputs are covered by their task's reservation.
- **Positions.** The output position is `(partition << 32) | chunk`
  (`merge::make_merge_chunk_position()`), which orders chunks by partition, then by chunk. It
  throws when either part reaches 2^32. In `auto` and `windowed` mode one-shot partitions use the
  same encoding with chunk 0. In `one_shot` mode the position is the partition index. In a
  distributed plan the position travels with the batch through the gather to worker 0
  (see "Order through the final gather" in [distributed-sirius.md](distributed-sirius.md)).
- **Commit → pop → `schedule(this)`.** After the merge returns, the task calls
  `windowed_merger::rebase_consumed()`, which drops the merger's references to the batches read to
  the end and rebases its cursors to the remaining ones. It then commits under `_drain_mutex`: it
  pops those batches (which frees them), copies the cursors to the partition's runs by run id,
  advances the chunk index, returns the merger to the partition and clears `in_flight`. It
  then calls `task_creator::schedule(this)` when some partition can produce a task, because nothing
  else asks an operator for its next task when one of its own tasks finishes. A one-shot task
  commits too: it clears `in_flight` and schedules the operator only when the arming of some
  partition was deferred.
- **Retry.** The partition's cursors change only at commit. A task that fails (for example on OOM)
  leaves them and `in_flight` unchanged and destroys the merger it held, which frees its window
  buffers. The rescheduled task builds a new merger and replays from the same cursors,
  possibly with smaller windows (see [Shrink Before Retry](memory-management.md#shrink-before-retry)).
  The operator does not check for progress itself: `windowed_merger::run` returns no rows only
  when every cursor is exhausted and throws `internal_exception` on a round that makes no progress.
- **Counters.** `merge_sort_counters` counts the partitions armed on each route, the windowed and
  intermediate tasks, the mergers built and the summed `merge::merge_round_stats`. `counters()`
  reads one operator's; `process_counters()` / `reset_process_counters()` are process-wide, for
  tests and diagnostics (they are not per query).

#### Windowed merge round

`windowed_merger::run()` repeats rounds until the accumulated output reaches
`output_target_bytes` (counted with `cudf::table::alloc_size()`, on the host) or every cursor is
exhausted, then concatenates the rounds into one table. With `n` = `window_rows` and `r` the rows
of one round (`window_config::effective_round_rows()`, see
[Sort Merge](configuration.md#sort-merge)), each round does the following:

1. **Windows.** Every run that is not exhausted gets a window of rows of its current batch,
   starting at the cursor. A window never spans two batches of a run.
   - A `gpu_table_representation` batch in the task's memory space is windowed in place, as offset
     column views of at most `r` rows over the read-locked table. Nothing is copied, so the window
     follows the round, not `n`. The task's stream is ordered after the batch's writer first
     (`gpu_table_representation::wait_for_writer(stream)`). The lock is held until the batch is
     finished or `run()` returns, and releasing it records a reader event on the stream.
   - Any other batch is read into a `detail::window_buffer`, at most `n` rows at a time: two
     preallocated slots per run, of `min(n, largest remaining batch of the run)` rows, with each
     STRING column's chars sized from that column's own bytes per row in the batch metadata (an
     even share of the row width when the batch has none). Consuming rows only moves a start
     offset. When fewer rows are left than half of what the last refill held, `consume()` copies
     the unread tail to the front of the other slot and `refill()` appends rows after it with
     `cucascade::read_rows_into`, under a read lock held only for that refill (see
     [Row-Range Readers](memory-management.md#row-range-readers)). A row is copied at most once.
     A row that does not fit a STRING slot doubles the chars of every slot that can be the short
     one: up to 2^31 - 1 bytes with 4-byte offsets, and not a slot whose free chars already hold
     the longest string of one row. The merger grows an empty buffer until the row fits; a row
     that no slot can take fails the task with `window_row_too_large_error`. The buffer is freed
     when the run ends or its batch is found on the GPU.
   - A window's `null_count()` is an upper bound (exact only when 0): the kernel reads the masks.
2. **Merge.** One `bounded_kway_merge()` call (below) merges the windows with `max_rows = r`. A
   window whose run has unread rows beyond it is passed as truncated, so the rows the round emits
   are final.
3. **Advance.** The rows the kernel consumed from each window advance the run's cursor, and a
   window buffer drops them.

#### Bounded k-way merge kernel

**Files:** `src/op/merge/bounded_kway_merge.hpp`, `src/op/merge/detail/kway_*`

`merge::bounded_kway_merge()` merges up to `kMaxKwayMergeInputs` (4096) sorted *windows*, each a
row range of one sorted run, and emits only the rows whose place in the output is already final.
The windowed route calls it once per round; the one-shot route merges with
`gpu_merge_impl::merge_order_by()`.

1. **Safe bound.** A window is *truncated* when its run has unread rows beyond it. The call emits
   `target = min(max_rows, r_safe, Σ window rows)` rows, where `r_safe` is the smallest, over the
   truncated windows, of the rank of the window's last row in the combined order, plus one
   (`detail::safe_target()`). Every emitted row therefore orders at or before every unread row.
2. **Co-rank.** `detail::corank_split()` finds, for an output rank `r`, how many rows of each
   window are among the first `r` rows of the merged order. It is evaluated at every tile boundary
   (`detail::bounded_merge_tile_rows()`) and at `target`.
3. **Tile merge.** `detail::tile_merge()` merges each tile independently and writes an
   `(input, row)` gather map of `target` entries. A tile is split into sub-tiles, one thread
   each with a tournament tree in shared memory (`detail::tile_merge_launch_shape()`).
4. **Gather.** `detail::gather_kway()` copies the selected rows of all columns, with null masks
   and STRING data, into the output table. The null counts, the STRING sizes and the consumed
   counts come back to the host in one read.

The co-ranks at `target` are the rows consumed from each window, returned beside the output.

The kernel never materializes the `k × n` window rows, and it breaks ties by window index and
then row, so the result matches a stable merge. Nested key types are not supported. A window's
`null_count()` may be an upper bound: the kernel reads the masks.

A single fixed-width key column (integers, BOOL8, floating point, timestamps, durations,
decimals) is compared through `kway_fixed_key_device_view<T>`: one load of the storage type and
one unsigned compare of the normalised value, with the generic comparator's order, ties included.
Every other key uses the generic comparator. The tests switch the specialised paths off through
`detail::kway_tuning`; the engine always runs the defaults, and no switch changes a result.

#### Fan-in cap and intermediate runs

One task reads at most `fan_in` runs: the largest count whose windows fit the task budget with `n`
at its 65,536-row floor, capped by `sort_merge_max_fan_in` and by the kernel's 4096 windows, and
never below 2.

- With more runs than the cap, `merge::plan_pass()` selects the smallest runs by bytes for an
  **intermediate pass**: `fan_in` of them, except that with `R` runs and `(R - 1) mod (fan_in - 1)
  != 0` the first merge takes `((R - 2) mod (fan_in - 1)) + 2`. After that one short merge every
  later merge and the final pass read exactly `fan_in` runs (the k-ary Huffman plan, which
  writes the fewest rows; without it the shortfall lands in the final pass, behind a merge that
  rewrote nearly every row). Its tasks fetch every column, add their output batches to the same
  partition of the input repository, and publish nothing downstream.
- The selected runs stay in the pass until they are exhausted. The batches the pass wrote then
  join the partition as one run, and the next pass is planned.
- With at most `fan_in` runs left, tasks are **final-pass** tasks and publish positioned chunks.
- Intermediate runs are ordinary repository batches: they can be spilled like the original runs.

#### Convert-once fallback

A batch whose representation has no row-range reader, or whose read throws
`row_range_unsupported_error`, is converted once to the GPU tier in the task's memory space
(`detail::convert_run_batch_to_gpu()`), under the batch's exclusive lock and after the writer
event of a source that is on a device. It stays in the repository and is then windowed in place
as a GPU batch. A Simpatico-compressed batch takes this path when its reader refuses it (a
projection, a filtered view, a device batch without a table or on another GPU, or a plan that
cannot be decoded by chunk), and when it is short enough to decode whole (see
[Spill Compression](memory-management.md#spill-compression)). The task input adds to its memory
estimate, per run, the largest batch that has no reader, whose header says its plan cannot be
decoded by chunk, or that a tier move holds locked when the task is planned, and, for the GPU
that runs the task, the run's largest batch on another GPU; a batch that is
refused only when it is read is not in the estimate (see
[Window reservations](memory-management.md#window-reservations)). If a downgrade moves the batch
again before the merger re-locks it, the merger retries, three attempts in all, then throws.

#### Statistics line

Each MERGE_SORT logs one line per query at INFO, built by `merge::format_merge_sort_stats`
(`src/op/merge/merge_sort_stats_log.hpp`):

```text
[merge_sort][stats] op=<id> windowed_partitions=… one_shot_partitions=… windowed_tasks=… intermediate_tasks=… mergers_built=… rounds=… rows_out=… round_rows_min=… round_rows_max=… refill_rows=… refill_bytes=… refill_bytes_host=… refill_bytes_disk=… refill_bytes_compressed=… runs_read_compressed=… window_growths=… compacted_rows=… fallback_conversions=… shrinks=…
```

- It is logged at the commit of the operator's last task. An operator that never gets there (no
  input, or a pipeline that finished early under a LIMIT) logs it from `on_finalize_operator()`
  with the counters so far. A flag under `_drain_mutex` keeps it to one line.
- `refill_bytes_host`, `_disk` and `_compressed` split `refill_bytes` by what a refill read:
  a compressed batch of any tier, else the tier of an uncompressed one.
- `runs_read_compressed` counts (run, windowed task) pairs, not distinct runs.
- `fallback_conversions` counts batches converted whole to the GPU tier: those no row-range
  reader can serve, and the compressed batches of at most two windows that the merge decodes
  whole (`compression.spill_whole_decode_max_bytes`). The rows of the latter are sliced in
  place, so they are in none of the `refill_*` counters and not in `runs_read_compressed`.
- `shrinks` counts windowed inputs that shrank their window for an OOM retry.
- The keys and their order are fixed, and `test/cpp/operator/merge/test_merge_sort_stats_log.cpp`
  pins them: append new keys at the end.

### `sirius_physical_window_index` — `WINDOW_INDEX`
**File:** `src/op/sirius_physical_window_index.hpp`

Fused sink above `MERGE_SORT` for full-key framed windows. While each non-empty merged range is resident on GPU, gathers its first and last full keys (`partition_columns ++ order.columns`, widening any key column whose logical type is required for `RANGE` offset arithmetic), records a `window_range_descriptor` (`position`, `rows`, `bytes`, `first_key`, `last_key`) in the shared `window_range_index`, and forwards the positioned batch unchanged into the downstream `ORDERED` repository. Retries overwrite the same position entry idempotently before downstream `FULL`-barrier finalization.

### `sirius_physical_window_ghost_slice` — `WINDOW_GHOST_SLICE`
**File:** `src/op/sirius_physical_window_ghost_slice.hpp`

Standalone source/sink stage between `WINDOW_INDEX` and `WINDOW` for full-key framed windows. Finalizes `window_range_index` after the upstream `FULL` barrier, computes per-source-batch outgoing ghost slice plans (`build_source_ghost_plans`), and processes each sorted range `b` once in parallel: forwards `b` to `(partition_idx = b, position = b)` and materializes trimmed active-column ghost batches for any neighbour primary `p != b` at `(partition_idx = p, position = b)`.

### `sirius_physical_grouped_aggregate_merge` — `MERGE_GROUP_BY`
**File:** `src/op/sirius_physical_grouped_aggregate_merge.hpp`

Merges grouped aggregate results from multiple partitions. Drains one partition per task, similar to MERGE_SORT.

- **SUM and AVG with a 128-bit overflow check** — The merge bounds every intermediate sum for a key, including the partial sum used by AVG. Each HASH_GROUP_BY batch contains at most one row per full key. When PARTITION reads directly from HASH_GROUP_BY, the largest number of input batches handled by a partition task limits how often a key can occur in an output batch. The merge multiplies each batch's largest absolute partial by the smaller of that limit and its row count, then adds those bounds. With one input per task, each batch contributes only its largest absolute partial. Without a known limit the merge counts every row.
- **FIRST:** `merge_grouped_aggregate()` picks one partial row per group with `MIN` over row positions, or under an `ORDER BY` over each row's rank on the carried order keys, and gathers the carried columns from it; with no cuDF request and no `ORDER BY` it runs `cudf::distinct` instead. `partials_are_output()` decides whether the merged partial layout is already the declared output; a list whose `FIRST`s all follow its other aggregates and carry no `ORDER BY` passes through, and any other mix is reordered into the declared order

**Row floor on the partition count.** The merge concatenates its partition's input, and a cuDF column holds fewer than 2^31 rows. Its `get_partition_strategy` raises the byte-based count to at least `ceil(rows / 2^30)` partitions (saturating at `INT_MAX`), using the row count that PARTITION reports next to the byte total (`partition_sizing_input::total_rows`, measured from batch metadata or projected at the received row width). This targets at most 2^30 rows per partition on average; hash skew and row-count estimation can still leave an individual partition over cuDF's limit. The floor is a sizing safeguard for configurations with large `hash_partition_bytes` targets. Before it existed, a 122 GB, 3.4 billion-row merge input at a 1 TiB target failed with "Total number of concatenated rows exceeds the column size limit".

**Sorted merge.** With a single fixed-width, non-floating-point group key, the merge orders its input partials by their first key before concatenating and verifies the result with `keys_ascending()`; when it is sorted, the merge uses cuDF's sorted-keys group-by. Otherwise it keeps the hash merge.

### `sirius_physical_ungrouped_aggregate_merge` — `MERGE_AGGREGATE`
**File:** `src/op/sirius_physical_ungrouped_aggregate_merge.hpp`

Merges ungrouped aggregate results from multiple partitions.

An empty input may contain zero batches or a batch with zero rows. After its producer finishes, the merge schedules exactly one task even if no partial aggregates arrived. With no batches, `input_free_operator_data` captures the task reservation's GPU space and the merge constructs one final row: COUNT variants return zero, and the other supported aggregates return typed NULLs. Normal input still merges all partials in one task. Pending finalization keeps the source non-exhausted until its task descriptor is handed out; ordinary task counters then keep execution and retries in flight. Grouped aggregates do not synthesize a group for empty input.

### `sirius_physical_top_n_merge` — `MERGE_TOP_N`
**File:** `src/op/sirius_physical_top_n_merge.hpp`

Merges local top-N results from multiple partitions. The final output batch is assigned position zero.

## CTE Operators

### `sirius_physical_cte` — `CTE`
**File:** `src/op/sirius_physical_cte.hpp`

Sink of a materialized CTE's definition pipeline. `execute()` forwards the definition's GPU batches unchanged, and the pipeline converter gives the CTE one repository edge per `CTE_SCAN`, into the pipeline of that scan's parent. Every reader therefore receives the same batches; nothing is copied to the host.

- `children[0]` is the definition and `children[1]` the consumer that holds the `CTE_SCAN`s. The operator's `types` are the consumer's, since that is what its parent reads.
- A CTE that no `CTE_SCAN` reads is not planned at all (see [Physical Plan Generation](physical-plan-generation.md)).
- **Key members:** `cte_scans`, `ctename`, `table_index`

### `sirius_physical_partition_consumer_operator`
**File:** `src/op/sirius_physical_partition_consumer_operator.hpp`

Base for operators whose tasks need partition placement and the admitted GPU set. Sizing targets
and decisions belong to concrete consumers. Indexed batch publication is inherited from
`sirius_physical_operator`, so generic receivers do not need this base.

## Result Operators

### `sirius_physical_result_collector` / `sirius_physical_materialized_collector` — `RESULT_COLLECTOR`
**File:** `src/op/sirius_physical_result_collector.hpp`

Final sink that materializes query results into a `ColumnDataCollection`. The GPU executor uses `is_query_terminal()` to recognize result collection, streaming output, and Parquet COPY completion.

The materialized collector builds local collections in parallel. For positioned input, it combines
them by ascending position in `get_result()`, independently of task completion order.

### `sirius_physical_discard_sink` — `DISCARD_SINK`
**Files:** `src/op/sirius_physical_discard_sink.hpp`, `src/op/discard_copy_function.hpp`

Runs a query without returning or keeping its rows. It exists for benchmarks and validation, and
is reached only through the `sirius_discard` COPY format:

```sql
COPY (SELECT ... ORDER BY k) TO '/dev/null' (FORMAT sirius_discard);
COPY (SELECT ... ORDER BY k) TO 'ignored' (FORMAT sirius_discard, check_order true);
```

The path is never opened. The result is COPY's: one BIGINT row, the row count. With
`gpu_execution = false`, or for a query Sirius does not plan, DuckDB's copy function for the
format counts and drops the rows on the CPU. A COPY that fails while it runs on the GPU is not
replayed there, whatever `enable_duckdb_fallback` says: the statement fails, as a Parquet export
does, so a failed GPU run never returns DuckDB's count. The rule follows the plan, not the
statement type, so it also covers a discard COPY inside a `WITH` clause, where the statement is
a SELECT. `gpu_execution()` never answers a statement that holds a discard COPY from DuckDB,
whether its plan or its run failed: its only fallback reruns the SQL.

- **Plan.** `query → DISCARD_SINK → UNGROUPED_AGGREGATE(SUM) → MERGE_AGGREGATE → PROJECTION`. The
  sink emits one row per task (the task's row count, at the input's position), so its declared
  output type is one BIGINT, not the schema it drops (`input_types()`).
- **Streaming input.** `input_barrier_for` returns `PIPELINE` for any producer, so each batch is
  dropped as it arrives and the query's output never accumulates.
- **Counts batches where they are.** `input_residency_policy` returns
  `{.materialize_inputs_on_gpu = false}`: a batch that spilled while it waited is counted from
  its metadata, not read back, whether it lies in host memory or on disk, compressed or not, or
  on another GPU (see
  [Input Residency and Downgrade Priority](memory-management.md#input-residency-and-downgrade-priority)).
  The sink's repository keeps the default place in the downgrade sweep. The count row is
  allocated in the task's GPU memory space, which the sink's task input records at
  `prepare_for_processing`.
- **`check_order`** is a validation mode. It is on only when the query's root is an ORDER BY
  whose keys are all plain output columns; otherwise the planner logs the reason at WARN and
  leaves it off. With it the input is materialized on the GPU: each batch is checked with
  `cudf::is_sorted`, and the first and last key rows of each task are copied to the host. When the pipeline finishes (`on_finalize_operator` →
  `finish()`), the tasks are walked in position order and every seam is compared with a host
  comparator that follows cudf's row order. A violation fails the statement, after the summary
  line below is logged. A check that was left off does not: the statement succeeds, and only the
  WARN and `order_checked=0` say that nothing was compared.
- `finish()` logs `[discard_sink] rows=… bytes=… order_violations=… order_checked=…
  ranges_checked=…` at INFO, once.
- **Distributed.** The sink keeps its input's placement: each worker drops and counts the rows it
  holds, and the partial sums of the counts are gathered to worker 0. With `check_order` each
  worker checks its own rows; the seam between two workers' ranges is not compared.

### `sirius_physical_empty_result` — `EMPTY_RESULT`
**File:** `src/op/sirius_physical_empty_result.hpp`

Returns an empty result set for queries with contradicted filters.

## Operator Summary Table

After pipeline finalization, `source` and `sink` are just aliases for the first and last operator in the `operators` list. All operators enter through `execute()` during `compute_task()` with delivery metadata on their input; only the last operator additionally has `sink()` called via `publish_output()`.

| Operator | Category | GPU Method |
|----------|----------|-----------|
| GPU_SCAN | Scan | Unified GPU scan source served by `sirius_scan_manager` via a per-format `gpu_ingestible` |
| STREAMING_SOURCE | Scan | Exchange-input source; drains an `exec::batch_stream` |
| GENERATOR | Scan | `sirius_generate`: synthetic batches generated on the GPU, one per task |
| DUMMY_SCAN | Scan | Generates 1 row |
| COLUMN_DATA_SCAN | Scan | Constant rows; replaced by GPU_VALUES at plan time |
| FILTER | Relational | `expression_evaluator::select()` |
| PROJECTION | Relational | `expression_evaluator::evaluate()` |
| UNORDERED_STREAMING_LIMIT | Relational | Inline claims, retry-safe slices, early pipeline completion |
| STREAMING_LIMIT | Relational | Serial slice claims after FULL input barrier |
| REPLICATE | Relational | `gpu_replicate_impl::plan_slices()` + `materialize()`; one `cudf::gather` per output batch |
| ORDER_BY | Sort | `gpu_order_impl::local_order_by()` on each batch, or on a group of batches concatenated into one run |
| TOP_N | Sort | Order + limit |
| SORT_KEY_SAMPLE | Sort | Key rows of each sorted batch, kept in host memory |
| SORT_SAMPLE | Sort | Boundary computation from the kept key rows |
| SORT_PARTITION | Sort | Range partition by boundaries; the slices of a task's several batches are sorted into one run per range |
| MERGE_SORT | Sort | `gpu_merge_impl::merge_order_by()` (one-shot), `merge::windowed_merger` (windowed) |
| UNGROUPED_AGGREGATE | Agg | `gpu_aggregate_impl::local_ungrouped_aggregate()` |
| HASH_GROUP_BY | Agg | `gpu_aggregate_impl::local_grouped_aggregate()` |
| MERGE_AGGREGATE | Agg | Merge ungrouped partitions |
| MERGE_GROUP_BY | Agg | Merge grouped partitions |
| HASH_JOIN | Join | `cudf::{inner,left,right,outer}_join()`, `cudf::distinct_hash_join`, or `cudf::{filtered,mark}_join` (MARK) |
| DENSE_COUNT_JOIN | Join+Agg | Fused dense/sparse COUNT over an outer join |
| NESTED_LOOP_JOIN | Join | Fallback nested loops |
| UNION | Set op | N-ary identity fan-in, no data touched; distinct `UNION` is a DISTINCT over it; also merges the tagged inputs of `EXCEPT ALL` / `INTERSECT ALL` |
| PARTITION | Pipeline | Hash/range partitioning |
| BUILD_FILTER | Pipeline | Complete-build Bloom publication; forwards batches unchanged |
| CONCAT | Pipeline | Partition reassembly |
| PASSTHROUGH_SINK | Pipeline | Ends a UNION arm, or the input of a STREAMING_LIMIT or a coalescing ORDER_BY; forwards batches unpartitioned |
| MERGE_TOP_N | Pipeline | Merge per-partition top-N |
| CTE | CTE | Forward the definition's batches to every CTE_SCAN's parent |
| RESULT_COLLECTOR | Result | Final result materialization |
| EMPTY_RESULT | Result | Empty result set |
| STREAMING_SINK | Result | Terminal operator of a streaming fragment |
| DISCARD_SINK | Result | Counts and drops each batch (`FORMAT sirius_discard`); optional `cudf::is_sorted` order check |
