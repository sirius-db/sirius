# Physical Plan Generation

This document covers three interconnected topics: translating DuckDB logical plans to Sirius physical operators (including the GPU pipeline operators inserted at plan time), constructing pipelines, and the pipeline shapes that result for distributed GPU execution.

## Part 1: Plan Generator

**File:** `src/planner/sirius_physical_plan_generator.cpp`

The `sirius_physical_plan_generator::create_plan()` method is the entry point. It:

1. Converts eligible MARK joins to SEMI or ANTI joins with `convert_mark_joins`. The optimizer hook can already convert these joins for subquery aggregate reuse or equal-join sharing.
2. Resolves types for each logical operator
3. Resolves column references via `ColumnBindingResolver`
4. Dispatches to operator-specific `create_plan()` overloads via a switch on `op.type`
5. Returns a `sirius_physical_operator` tree

### Operator Mapping Table

| DuckDB Logical Operator | Sirius Physical Operator | Plan Builder File |
|------------------------|--------------------------|-------------------|
| `LOGICAL_GET` | `TABLE_SCAN` | `src/planner/sirius_plan_get.cpp` |
| `LOGICAL_PROJECTION` | `PROJECTION` | `src/planner/sirius_plan_projection.cpp` |
| `LOGICAL_FILTER` | `FILTER` | `src/planner/sirius_plan_filter.cpp` |
| `LOGICAL_AGGREGATE_AND_GROUP_BY` | `HASH_GROUP_BY` / `UNGROUPED_AGGREGATE` | `src/planner/sirius_plan_aggregate.cpp` |
| `LOGICAL_DISTINCT` | `HASH_GROUP_BY` (zero aggregates, or `FIRST` per carried column) | `src/planner/sirius_plan_distinct.cpp` (some shapes fall back to CPU) |
| `LOGICAL_COMPARISON_JOIN` | `HASH_JOIN` / `NESTED_LOOP_JOIN` | `src/planner/sirius_plan_comparison_join.cpp` |
| `LOGICAL_CROSS_PRODUCT` | `NESTED_LOOP_JOIN` (no conditions) | `src/planner/sirius_plan_cross_product.cpp` |
| `LOGICAL_ANY_JOIN` (INNER only) | `FILTER` over `NESTED_LOOP_JOIN` (no conditions) | `src/planner/sirius_plan_cross_product.cpp` |
| `LOGICAL_ORDER_BY` | `ORDER_BY` | `src/planner/sirius_plan_order.cpp` |
| `LOGICAL_TOP_N` | `TOP_N` | `src/planner/sirius_plan_top_n.cpp` |
| `LOGICAL_LIMIT` | `STREAMING_LIMIT`, optimized to `UNORDERED_STREAMING_LIMIT` for proven unordered input after GPU expansion | `src/planner/sirius_plan_limit.cpp` |
| `LOGICAL_CHUNK_GET` | `COLUMN_DATA_SCAN` | `src/planner/sirius_plan_column_data_get.cpp` |
| `LOGICAL_EXPRESSION_GET` | `COLUMN_DATA_SCAN` | `src/planner/sirius_plan_expression_get.cpp` |
| `LOGICAL_MATERIALIZED_CTE` | `CTE` | `src/planner/sirius_plan_cte.cpp` |
| `LOGICAL_CTE_REF` | `CTE_SCAN` | `src/planner/sirius_plan_cte_ref.cpp` (materialized CTE refs only — recursive CTEs are unsupported) |
| `LOGICAL_DUMMY_SCAN` | `DUMMY_SCAN` | `src/planner/sirius_plan_dummy_scan.cpp` |
| `LOGICAL_EMPTY_RESULT` | `EMPTY_RESULT` | `src/planner/sirius_plan_empty_result.cpp` |
| `LOGICAL_EXCEPT` / `LOGICAL_INTERSECT` (`ALL` forms only) | `REPLICATE` over `PROJECTION`, `HASH_GROUP_BY` and `UNION` | `src/planner/sirius_plan_set_operation.cpp` |
| `LOGICAL_EXCEPT` / `LOGICAL_INTERSECT` (distinct forms) | `HASH_GROUP_BY` over `HASH_JOIN` (null-safe ANTI / SEMI) | `src/planner/sirius_plan_set_operation.cpp` |
| `LOGICAL_UNION` | `UNION` | `src/planner/sirius_plan_set_operation.cpp` |
| `LOGICAL_WINDOW` | `WINDOW` (see below) | `src/planner/sirius_plan_window.cpp` |
| `LOGICAL_COPY_TO_FILE` (Parquet only) | `COPY_TO_FILE` | `src/planner/sirius_plan_copy.cpp` |

With DuckDB's default `delim_join_as_cte = true`, decorrelated subqueries arrive as `LOGICAL_MATERIALIZED_CTE` plus `LOGICAL_CTE_REF` and ordinary semi, anti and mark joins. Sirius plans only that form. With `delim_join_as_cte = false` a correlated subquery that DuckDB cannot flatten arrives as a `LOGICAL_DELIM_JOIN`; `create_plan` declines a plan that has one before any pass reads it, with a warning that names the setting, and the query takes the usual CPU fallback. A plan without a delim join is planned the same under either value.

DuckDB clears each delim CTE's `filter_dependency` before it runs any extension's pre-optimize hook. That proof lets its `CTEFilterPusher` and `CTEJoinFilterPusher` filter a delim CTE's body, so without it they skip delim CTEs, in CPU plans too. Sirius's pre-optimize hook ends by giving the proof back (`restore_cte_filter_dependencies` in `planner/delim_cte_proof.cpp`), derived with DuckDB's rule on the plan as the hook leaves it. For a query headed to the GPU the hook first applies two rewrites to the delim CTEs, each under its own switch ([Subquery Keys Carried Across an Equality](optimizations.md#subquery-keys-carried-across-an-equality) and [EXISTS Answered from an Aggregate Subquery](optimizations.md#exists-answered-from-an-aggregate-subquery)); both keep each delim CTE's two readers and a join-back that needs the outer row, which is what the proof rests on. With GPU execution off the hook leaves the plan's shape alone, and a query that falls back to the CPU after a rewrite is planned again without it (see the first rewrite's section). Sirius also counts Parquet scans as repeatable, which DuckDB does not, so with Sirius loaded DuckDB pushes into delim CTE bodies over Parquet as well, in its CPU plans too. This runs for every query, whether or not GPU execution is on.

**Unsupported operators** (throw `NotImplementedException`, triggering CPU fallback):
<<<<<<< HEAD
`LOGICAL_UNNEST`, `LOGICAL_SAMPLE`, `LOGICAL_ANY_JOIN` other than INNER, `LOGICAL_ASOF_JOIN`, `LOGICAL_RECURSIVE_CTE`.
`LOGICAL_WINDOW` is planned by `sirius_plan_window.cpp` for aggregates over the whole partition (`SUM`, `AVG`, `COUNT`, `COUNT(*)`, `MIN`, `MAX`) with or without `PARTITION BY`, for `rank`, `dense_rank` and `row_number` with a window `ORDER BY`, with or without `PARTITION BY`, and for running `SUM`, `COUNT`, `COUNT(*)`, `MIN` and `MAX` over `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` with a window `ORDER BY`, with or without `PARTITION BY`. Expressions of one `LOGICAL_WINDOW` with different kinds, partitions or `ORDER BY` become stacked `WINDOW` stages, each with its own exchange, and a projection restores the order of the output columns. Whole-partition, ranking and running stages read a hash exchange (`PARTITION` and `CONCAT`); framed stages read a sorted one. A plan can hold several window operators. With a window `ORDER BY` (with or without `PARTITION BY`), aggregates over any other supported frame are framed: `ROWS` frames with `UNBOUNDED`, `CURRENT ROW` and constant non-negative offsets, `RANGE` frames bounded by `UNBOUNDED`, `CURRENT ROW`, or constant non-negative offsets matching Sirius's signed integer, decimal, date or fixed-unit timestamp (`months == 0`) key representation (including DuckDB's default frame), as well as `AVG` and string `MIN` and `MAX` over a running frame. A framed stage's sorted exchange cuts ranges on the full window key (`partition_keys ++ order_keys`) with equal-key splitting, fuses `WINDOW_INDEX` onto `MERGE_SORT`, and inserts `WINDOW_GHOST_SLICE` behind `FULL` barriers (`build_window_sort_exchange`), allowing partitions and peer runs to span ranges and GPUs. An aggregate over the whole partition with a window `ORDER BY` needs no sort and is planned as a whole-partition aggregate. A framed `SUM` or `AVG` over a `DECIMAL` wider than 18 digits (its frame sum could wrap undetected), non-constant or calendar-month `RANGE` offsets, floating-point or unsigned `RANGE` offset keys, `GROUPS` frames, `FILTER`, `DISTINCT`, `EXCLUDE`, `IGNORE NULLS` and other window functions throw `NotImplementedException`.
=======
`LOGICAL_UNNEST`, `LOGICAL_SAMPLE`, `LOGICAL_ANY_JOIN` other than INNER, `LOGICAL_ASOF_JOIN`, `LOGICAL_POSITIONAL_JOIN`, `LOGICAL_RECURSIVE_CTE`.
`LOGICAL_WINDOW` is planned by `sirius_plan_window.cpp` for aggregates over the whole partition (`SUM`, `AVG`, `COUNT`, `COUNT(*)`, `MIN`, `MAX`) with or without `PARTITION BY`, for `rank`, `dense_rank` and `row_number` with a window `ORDER BY`, with or without `PARTITION BY`, and for running `SUM`, `COUNT`, `COUNT(*)`, `MIN` and `MAX` over `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` with a window `ORDER BY`, with or without `PARTITION BY`. Expressions of one `LOGICAL_WINDOW` with different kinds, partitions or `ORDER BY` become stacked `WINDOW` stages, each with its own exchange, and a projection restores the order of the output columns. Whole-partition, ranking and running stages read a hash exchange (`PARTITION` and `CONCAT`); framed stages read a sorted one. A plan can hold several window operators. With a `PARTITION BY` and a window `ORDER BY`, aggregates over any other frame are framed: `ROWS` frames with `UNBOUNDED`, `CURRENT ROW` and constant non-negative offsets, and `RANGE` frames bounded by `UNBOUNDED` and `CURRENT ROW` (including DuckDB's default frame), as well as `AVG` and string `MIN` and `MAX` over a running frame. A framed stage's sorted exchange is a distributed sort cut on its partition keys (`build_window_sort_exchange`). An aggregate over the whole partition with a window `ORDER BY` needs no sort and is planned as a whole-partition aggregate. Framed aggregates without `PARTITION BY`, a framed `SUM` or `AVG` over a `DECIMAL` wider than 18 digits (its frame sum could wrap undetected), `RANGE` offsets, `GROUPS` frames, `FILTER`, `DISTINCT`, `EXCLUDE`, `IGNORE NULLS` and other window functions throw `NotImplementedException`.
>>>>>>> upstream/main

**Unsupported expressions** are rejected the same way, during plan construction rather than at execution time. Wherever a plan builder translates a DuckDB expression via `sirius::ast::from_duckdb()`, a `nullptr` result (untranslatable expression) throws `NotImplementedException` so the query falls back to CPU instead of reaching the GPU evaluator with a hole in its expression list. Rejection sites: projections (`sirius_plan_projection.cpp`), filter predicates (`sirius_plan_filter.cpp`), pushed-down scan filters (`sirius_plan_get.cpp`, `src/op/scan/parquet_gpu_ingestible.cpp`, `sirius_physical_table_scan.cpp` — where a *skipped* pushdown translation is distinguished from a *failed* one so a predicate is never silently dropped), and join conditions (`src/expression/join_condition.cpp`). Nested-typed (STRUCT/LIST/MAP) columns are accepted for scan and projection passthrough but rejected as *operands* — in WHERE, GROUP BY, DISTINCT, JOIN ON, and sort keys (`sirius_plan_order.cpp`, `sirius_plan_top_n.cpp`) — via `reject_nested_column_operation()` in `sirius_physical_plan_generator.cpp`. Two further non-operator reject conditions: any plan node whose output types contain `SQLNULL` (e.g. an uncast `NULL` in `VALUES`), and any aggregate expression the translator declines (e.g. an `arg_min_null` with its own `ORDER BY`, whose `create_sort_key` input is left undecoded) — both throw in `sirius_physical_plan_generator.cpp` / `sirius_plan_aggregate.cpp`. Because rejection is a plan-capability decision, an unsupported expression falls back even when the input is empty.

### Join Planning

**File:** `src/planner/sirius_plan_comparison_join.cpp`

The `plan_comparison_join()` method selects the join implementation:

1. **Hash Join** — chosen when at least one equality condition exists. Checks `are_conditions_supported()` for mixed joins (equality plus an inequality, or a null-safe `IS NOT DISTINCT FROM` key mixed with a plain `=`, on disjoint columns). Created with `max_build_hash_table_bytes` limit.
2. **Nested Loop Join** — fallback for pure inequality joins where `PhysicalNestedLoopJoin::IsSupported()` returns true.

Left side = probe (streamed), right side = build (materialized).

Before either is chosen, `materialize_expression_join_keys()` pushes a projection below the join that turns complex equality-key expressions into real columns, rewriting the condition side to a plain reference so `PARTITION` (which hashes by column index) can consume it. It also materializes the *cast* on a null-safe key that will be routed to the mixed join's cuDF AST predicate: a routed key skips the hash-key path's `cudf::cast`, and a cuDF AST can only cast to INT64 / UINT64 / FLOAT64, so e.g. the INTEGER cast DuckDB inserts for a SMALLINT/INTEGER `IS NOT DISTINCT FROM` has to become a column. `are_conditions_supported()` rejects any routed null-safe key still carrying an untranslatable expression, so the join lands on the nested loop join (or CPU) instead of throwing mid-query.

A `LOGICAL_CROSS_PRODUCT` (`CROSS JOIN`, a comma join without a join predicate, `JOIN ... ON true`) becomes a `NESTED_LOOP_JOIN` without conditions (`src/planner/sirius_plan_cross_product.cpp`). An INNER `LOGICAL_ANY_JOIN`, which DuckDB plans for a join condition it cannot split into comparisons (for example a scalar subquery compared inside a CASE), becomes the same cross product followed by a `FILTER` on the condition.

### Aggregate Planning

**File:** `src/planner/sirius_plan_aggregate.cpp`

- **Ungrouped aggregate** — when no GROUP BY columns exist
- **Grouped aggregate** — hash-based GROUP BY using cuDF's `groupby()` API
- **SUM input bounds** — before the child is planned, `resolve_sum_input_bounds()` (`src/planner/decimal_sum_input_bounds.cpp`) traces each decimal SUM or AVG input, and each BIGINT input of a wide integer SUM or AVG (one DuckDB did not prove with `sum_no_overflow`; only the grouped aggregate gates on it, the ungrouped one sums in 128 bits directly), to its base scan with `resolve_scan_column_origin()` (`src/planner/scan_column_origin.cpp`, the tracer the dynamic-filter key-domain estimate also uses) under its value-preserving policy, which accepts bare-reference projections, filters, sorts, limits, DISTINCT, group keys and either side of any join or cross product, then reads the table function's column statistics. The resulting magnitude bound lets the aggregate operators decide from the batch row count instead of scanning the batch whether a DECIMAL32/DECIMAL64 or BIGINT SUM must be widened or a DECIMAL128 SUM can run over DECIMAL64; unproven inputs keep the per-batch scan, and a bound beyond 64 bits counts as unproven. Gated by `sirius.operator_params.enable_decimal_sum_stats_bound`.
- **AVG decomposition** — AVG is split into SUM + COUNT_VALID (cuDF doesn't support AVG directly)
- **COUNT(DISTINCT)** — implemented via `COLLECT_SET` aggregation, then counting unique rows
- **HUGEINT results** — the plan keeps DuckDB's HUGEINT result types; on the GPU they are carried as DECIMAL128 with scale 0 (cuDF has no int128)
- **FILTER clause** — supported for `count(*)`, `count(col)`, `count(DISTINCT col)`, `sum` (incl. `sum_no_overflow`, DuckDB's lowering of plain integer `sum`), `min`, `max`, and `avg`: `extract_aggregate_expressions` rewrites each filtered aggregate input to `CASE WHEN filter THEN input ELSE NULL END` in the projection hoisted below the aggregate, which is exact because every aggregate in that set lowers to a NULL-skipping cuDF aggregation (`count(DISTINCT)` to a `COLLECT_SET` that excludes NULLs). `count(*) FILTER` hoists a boolean mask column (`CASE WHEN filter THEN true ELSE NULL END`) and is rebound by `FunctionBinder` to the host system catalog's unary `count(BOOLEAN)` before translation. Identical generated CASE inputs reuse one projected column within the extraction, using DuckDB structural equality and hashing, only when the whole expression tree is consistent, nonvolatile, and has no function requiring ordered execution. Group keys and unfiltered inputs retain their existing handling. AVG's expanded SUM and COUNT slots share that input index; grouped execution already batches requests by input column. After whole-mask sharing, a safe nontrivial complete predicate still used by multiple distinct generated masks is computed once as a BOOLEAN column in a lower projection that also passes through every original input column. The masks reference that column, preserving FALSE/NULL filtering and count-star NULL masking without changing group keys or dropping rows. Constants and direct column references need no extra projection; predicates within different complete filters and user-written CASE inputs are not extracted. DuckDB's common-subexpression optimizer often already provides predicate columns, so this stage covers predicates that reach Sirius unshared, for example when that optimizer is disabled. DISTINCT aggregates other than `count`, `first`, any aggregate name outside the supported set, and inputs of a nested type (the GPU evaluator has no NULL scalar of a nested type for the CASE's ELSE branch, such as the STRUCT of `count(DISTINCT (a, b))`) throw `NotImplementedException` when filtered (transparent CPU fallback), and `translate_aggregate` declines any aggregate that still carries an unconsumed filter so no filtered aggregate can ever run unfiltered.
- **Unsupported aggregate expressions** — `translate_expressions()` rejects any aggregate expression `from_duckdb` cannot translate (see *Unsupported expressions* above), and `can_use_partitioned_aggregate()` declines on a failed translation

### Set Operation Planning

**File:** `src/planner/sirius_plan_set_operation.cpp`

`create_plan(LogicalSetOperation&)` sends `EXCEPT` and `INTERSECT` to `plan_except_intersect`. The distinct forms use a hash join of the left input against the right, with one `IS NOT DISTINCT FROM` key per column, so `NULL` matches `NULL`. `INTERSECT` is a `SEMI` join and `EXCEPT` an `ANTI` join. The left input is always the probe and output side. The builder then groups by every output column with no aggregates to deduplicate the surviving rows. This keeps the node's result distinct whatever its parent is. The binder also puts a `DISTINCT` over every distinct `EXCEPT` / `INTERSECT`; `create_plan(LogicalDistinct&)` plans that `DISTINCT` as nothing when it keys every column and its input, below any identity projections, is a set operation for which `set_operation_deduplicates` holds.

The `ALL` forms lower by counting rows rather than by joining, as Spark does. A distinct row seen `m` times in the left input and `n` times in the right is emitted `max(m - n, 0)` times for `EXCEPT ALL` and `min(m, n)` times for `INTERSECT ALL`:

1. Each input is projected to its columns followed by constant `TINYINT` tags. `EXCEPT ALL` uses one tag (`1` on the left, `-1` on the right); `INTERSECT ALL` uses two (`1, 0` on the left, `0, 1` on the right).
2. A `UNION` merges the two tagged inputs.
3. A `HASH_GROUP_BY` on every column sums each tag into a `BIGINT`: `m - n` for `EXCEPT ALL`, `m` and `n` for `INTERSECT ALL`.
4. A `PROJECTION` keeps the columns and appends the copy count as a `CASE` expression: `CASE WHEN s > 0 THEN s ELSE 0 END` or `CASE WHEN m < n THEN m ELSE n END`.
5. `REPLICATE` repeats each row by that count and drops the count column. Its byte target is `concat_batch_bytes`; the final row may take a batch over that target. 0 disables byte accounting. Its row limit is `INT32_MAX`.

The builder throws `NotImplementedException`, so the query falls back to CPU, for:

- nested-type and `ARRAY` columns;
- keys DuckDB compares through a collation or normalization, such as a collated `VARCHAR` or an `INTERVAL`, because the GPU would compare raw values. The builder checks the operator and both logical inputs while their collation metadata is available;
- in the `ALL` forms, `FLOAT` and `DOUBLE` keys, because a group keeps only one of its `-0.0` and `+0.0` rows, where DuckDB returns each input's own rows;
- an input whose planned column type differs from the declared type. Aggregate results retain DuckDB's `HUGEINT` type throughout the set-operation plan;
- in the distinct forms, keys the GPU hash join does not support.

### Distinct Planning

**File:** `src/planner/sirius_plan_distinct.cpp`

`LOGICAL_DISTINCT` becomes a single `sirius_physical_grouped_aggregate` whose group keys are the distinct targets. When every output column is a key, the aggregate list is empty and deduplication is grouping with nothing to compute per group; a column no key covers adds a `FIRST` (see *Carried columns* below). `insert_gpu_pipeline_operators` wraps the result exactly as it wraps a GROUP BY. A `DISTINCT` on every column of a set operation that already deduplicates its rows plans no aggregate (see *Set Operation Planning* above).

- **Reorder projection** — pushed above the aggregate only when a key sits at an output position other than its own (`SELECT DISTINCT ON (b, a) a, b`). Plain `SELECT DISTINCT a, b` never needs one: the binder synthesizes one target per select-list entry, so every output column is already a key at its own position
- **Carried columns** — an output column that no distinct target covers (`SELECT DISTINCT ON (k) k, v`, or `SELECT DISTINCT k FROM t ORDER BY v`) becomes a `FIRST` aggregate over that column, as DuckDB's own builder does. Every `FIRST` of one operator reads the same row of its group, so the result keeps one row per key: the group's first row under a `DISTINCT ON`'s surviving `ORDER BY` terms (`SELECT DISTINCT ON (k) k, v FROM t ORDER BY t`), and an arbitrary row without one; with no other aggregate and no `ORDER BY` the grouped kernels do this with `cudf::distinct`. `SELECT k, first(v) FROM t GROUP BY k` runs on the GPU the same way, and so does a `first` beside other aggregates (`SELECT k, first(v), sum(w) FROM t GROUP BY k`) or with its own `ORDER BY` (`SELECT k, first(v ORDER BY t) FROM t GROUP BY k`), provided every ordered `first` has the same `ORDER BY` (a `first` and a `last` over one `ORDER BY` count as two) and the `GROUP BY` has one grouping set and no `GROUPING()`. DuckDB's optimizer rewrites an ordered `first` into `arg_min_null(v, create_sort_key(t, 'ASC NULLS LAST'))`, and `create_plan(LogicalAggregate&)` decodes that back into `first(v ORDER BY t)`. An ordered `last` arrives as `arg_max_null(v, create_sort_key(...))` and decodes into a `first` with every direction and NULL placement reversed: `last(v ORDER BY t)` runs as `first(v ORDER BY t DESC NULLS FIRST)`. Both decodes drop `DISTINCT`, which never changes the row `first` picks, so `first(DISTINCT v ORDER BY v DESC)` runs too. A collated key runs when its collation lowers to a function the GPU translates (`COLLATE NOCASE` sorts by `lower(s)`, so a non-ASCII value whose GPU `lower()` differs from DuckDB's can keep another row, issue #2598); an ICU collation sorts by `icu_sort_key`, which does not translate, so it falls back
- **Unsupported shapes** — each is refused during `create_plan`, so it falls back to the CPU at plan time. `create_plan(LogicalDistinct&)` refuses a `DISTINCT ON` whose surviving `ORDER BY` term is not a plain reference to a child column (a collated term, such as `ORDER BY s COLLATE NOCASE`, is not) or is nested, a node with no distinct targets, a VARCHAR key under a non-binary `default_collation`, a nested key (`reject_nested_column_operation()`), and a child whose output schema disagrees with the types the node declares. `create_plan(LogicalAggregate&)` refuses a `first` with a `FILTER`, an ordered `first` with `EXPORT_STATE`, an ungrouped `first` with an `ORDER BY`, two `first`s with different `ORDER BY`s, and a nested `ORDER BY` key; supported filtered aggregates may run beside an unfiltered `first`. `any_value` with an `ORDER BY` still falls back, as its rewrite is not decoded, and so do an unordered `last` and an `arg_min_null` or `arg_max_null` with its own `ORDER BY`, which breaks ties on the sort key. It also refuses a `FIRST` over several grouping sets or beside a grouping function (`GROUP BY ROLLUP (k)`, `GROUPING(k)`)
- **The row order comes from `LogicalDistinct::order_by`, not `distinct_type`** — the binder sets `order_by` only for a `DISTINCT ON` under an `ORDER BY`, so a plain `SELECT DISTINCT a, b FROM t ORDER BY a` keeps its `ORDER BY` as a separate `LOGICAL_ORDER` above the node. `BoundOrderModifier::Simplify` drops the terms that are distinct targets, so `SELECT DISTINCT ON (k) k, v FROM t ORDER BY k` carries an unordered `FIRST`

### Filter Pushdown

**File:** `src/planner/sirius_plan_get.cpp`

When a `LogicalGet` has table filters and the table function supports `FILTER_PUSHDOWN`:
- Filters are pushed into the `sirius_physical_table_scan` operator
- Filter columns are added to `projection_ids` even if not in the output
- A separate `sirius_physical_filter` is created for column types not supported by the table function

### Projection Elision

**File:** `src/planner/sirius_plan_projection.cpp`

Projections are omitted when columns are already in the correct order (passthrough case like `PROJECTION(#0, #1, #2, ...)`).

### Projection Folding

After the operator tree is built, `create_plan()` runs `fold_adjacent_projections()` over the whole plan, before the GPU pipeline operators are inserted. Sirius routes every planner-created projection through `push_projection()`, which both elides identity passthrough projections and, when its child is already a projection, composes the two select lists into one. The standalone `fold_adjacent_projections()` post-pass then collapses any remaining `PROJECTION → PROJECTION` stacks anywhere in the tree — including projection pairs that arise from separate plan-builder steps (filter `projection_map` reordering, aggregate child hoisting including the FILTER mask CASE rewrites, table-scan unsupported-filter projections, and the user's `SELECT` list) and projections sitting under other operators such as joins.

Composition substitutes each outer select-list reference (`#i`) with a clone of the inner projection's `select_list[i]`. Folding is refused when either select list has a null slot (a defensive backstop — plan construction rejects untranslatable expressions up front, so a null slot should not occur), when a non-trivial inner expression would be duplicated across multiple outer reference sites, or when the outer list reads a non-trivial inner expression in a CASE or COALESCE slot that may skip rows (DuckDB computes the inner projection on every row, so its errors must raise for every row; see [Conditional evaluation](expression-executor.md#conditional-evaluation-and-row-dependent-errors)); only immediate parent/child projection pairs are candidates, never folds across non-projection operators. The result is a single GPU expression-evaluation stage where multiple stacked projections would otherwise each run `expression_evaluator` over every batch.

## Part 2: Pipeline Construction

`sirius_engine::initialize_internal()` turns the physical plan into pipelines: it stamps each operator's tree parent (`set_parent_ops`), marks fusable merges (`mark_fusable_merge_pipelines`, see [Merge fusion](#merge-fusion)), builds the meta-pipeline tree from the plan root (`sirius_meta_pipeline::build`, then `ready`), runs `sirius_pipeline_converter::convert()`, and materializes the resulting wiring into repositories and ports (`materialize_repository_wiring`, see [Part 4](#part-4-repository-wiring-and-barriers)).

A `sirius_pipeline` is an ordered list of operators. Unlike DuckDB, where source and sink sit outside the operator list, `operators` holds every operator from source to sink inclusive; `source` and `sink` are aliases for its first and last entries, and a task runs `get_operators()` in order. A `sirius_meta_pipeline` groups the pipelines that share one sink and owns child meta-pipelines for the inputs that sink's subtree must produce first.

### `build_pipelines()` protocol

Pipeline building walks the plan top-down through each operator's `build_pipelines(current, meta_pipeline)`. Each pipeline is collected sink-first: `create_pipeline()` seeds `operators` with the meta-pipeline's sink, the walk appends intermediates and finally the source leaf (`add_pipeline_operator`), and `sirius_pipeline::is_ready()` reverses the list and derives `source` and `sink` from it.

The base implementation in `sirius_physical_operator` covers most operators:

- **A sink** opens a child meta-pipeline with itself as the sink and builds its child there, so the child chain becomes a new pipeline ending in this operator. A leaf sink is a one-operator pipeline.
- **A non-sink** appends itself to `current` and recurses into its single child; a non-sink leaf becomes the pipeline's source.

Whether an operator is a sink decides where pipelines break. Operators that need their whole input or publish to a repository (local and merge aggregates, `TOP_N`, `CONCAT`, `PARTITION`, `SORT_KEY_SAMPLE`, `SORT_PARTITION`, `MERGE_SORT`, the result sinks, ...) override `is_sink()` to true. The base `is_sink()` is also true for any operator whose tree parent is `PARTITION`, `BUILD_FILTER` or `DENSE_COUNT_JOIN`: these consume each child through a repository, so their `build_pipelines` only opens their own meta-pipeline and lets each child terminate its own pipeline. `SORT_SAMPLE` and an `ORDER_BY` under `SORT_KEY_SAMPLE` are not sinks, which keeps them inside their neighbours' pipelines.

Operators with several inputs override the protocol:

- **`HASH_JOIN` / `NESTED_LOOP_JOIN`** — both children are `CONCAT`s inserted by `wrap_join`. The join opens one child meta-pipeline per side with that `CONCAT` as the sink, build side first, and builds from the `CONCAT`'s child so the `CONCAT` does not open a second meta-pipeline. The join joins `current` as its source, unless it is itself a sink (under a sink parent), in which case it gets its own meta-pipeline.
- **`UNION`** — the same, with one child meta-pipeline per arm, each ending in the arm's `PASSTHROUGH_SINK`.
- **`DENSE_COUNT_JOIN`** — opens its own meta-pipeline and lets each child (a `PARTITION`) build its producer, counted side first.
- **`CTE`** — builds the definition in a child meta-pipeline, records it in the build state's `cte_dependencies` for each of its `CTE_SCAN`s, and builds the reference side in `current`. A `CTE_SCAN` never enters a pipeline's `operators`; it adds a dependency on the materialization pipeline and registers its consuming pipeline in `cte_scan_consumers`, which wiring uses to find the CTE's consumers.

The materialization pipeline's only outgoing edges are its CTE scans, and the active task creator reaches every pipeline other than the first-scheduled source by following edges. So `create_plan(LogicalMaterializedCTE&)` plans only the reference side when no `LOGICAL_CTE_REF` reads the CTE (DuckDB's statistics propagation can fold every reference into an empty result after unused-CTE removal has run). DuckDB's own plan still scans the skipped definition, so the planner records those scans in the read-view registry and transparent validation matches them against DuckDB's scans like planned ones.

### Pipeline Finalization

By the time finalization runs, `is_ready()` has run on every pipeline, so each pipeline's `operators` list runs from source to sink inclusive.

`sirius_pipeline_converter::convert()` (`src/pipeline/sirius_pipeline_converter.cpp`) is a pure topology pass over the meta-pipeline tree; every GPU pipeline operator is already in the plan (Part 1):

1. `schedule_pipelines()` — schedule pipelines so each meta-pipeline follows its children
2. `compute_repository_wiring()` — emit one wiring descriptor per producer→consumer edge (see [Part 4](#part-4-repository-wiring-and-barriers))
3. `setup_pipeline_parents()` — derive parent edges from the descriptors; the dependencies recorded while building are discarded
4. `finalize_pipeline_structure()` — populate each pipeline's `dependencies` from its parents, with a join's build-side `CONCAT` producer first
5. `configure_partition_consumers()` — hand the admitted GPU ids to every partition consumer, which derives its partition count, multi-GPU floor, and partition placement from them
6. `restrict_dynamic_filter_replicas()` — limit each dynamic-filter join's replicas to the admitted GPUs
7. `reorder_pipelines_topologically()` — permute the schedule into a strict leaf-first topological order and renumber pipeline ids to match. Join dependencies stay build-side-first so a join publishes its dynamic filters before the probe-side scans they prune are launched
8. `assign_operator_ids()` — number every operator in scheduling order; repository keys use these ids

Exchange inputs and their sizing roles are bound during physical planning (`bind_partition_inputs`); conversion does not recover them from dependency positions.

## Part 3: Pipeline Shapes

`insert_gpu_pipeline_operators` rewrites the plan tree after the operator tree is built, so each shape below is a subtree in the plan and its pipelines follow from the `build_pipelines()` protocol. Data crosses pipelines only through repositories, from the sink of one pipeline into the first operator of the next; there is never a repository in the middle of a pipeline.

In the diagrams, `[A, B, C]` is a pipeline whose `operators` are A (source) through C (sink). Edges are repositories labeled with the barrier the consumer picks (see [Barriers](#barriers)).

### TABLE_SCAN Lowering

A `TABLE_SCAN` is lowered in place by `lower_table_scan` into a single `GPU_SCAN` operator (`sirius_gpu_scan_operator`) that keeps the scan's tree position and stays the source leaf of the same pipeline; no separate scan pipeline is created. `GPU_SCAN` is format-agnostic: it owns a pluggable `gpu_ingestible` that enumerates splits and materializes each split into a `cudf::table`. The connector registry (`src/planner/connector_registry.cpp`) maps the bound table function to its lowering: `seq_scan` on an attached `.duckdb` file to a DuckDB-native ingestible, `parquet_scan` / `read_parquet` / `sirius_read_parquet` (including `s3://` paths) to a Parquet ingestible, and `iceberg_scan` to a Parquet ingestible over the table's data files. `create_plan(LogicalGet&)` declines any other scan function before plan generation reaches the lowering, so it falls back to CPU.

During `prepare_for_query`, `sirius_scan_manager` inspects each `GPU_SCAN` operator's ingestible for a pinned-cache match. A cache miss uses `split_provider`; a cache hit uses `cached_databatch_provider`. The operator keeps its ingestible in both cases. Providers push splits into the connector the operator created at plan time. The operator pulls splits from the connector inside `get_next_task_input_data()` (see [Scan — Scan Manager](scan.md#scan-manager)).

### HASH_JOIN

`wrap_join` gives each join input a `CONCAT → PARTITION` feeder, so `HASH_JOIN(CONCAT(PARTITION(probe)), CONCAT(PARTITION(build)))`. Each `PARTITION` makes its child a sink, so every input chain ends its own pipeline, and `PARTITION` and `CONCAT` each run as a one-operator pipeline:

```mermaid
graph LR
    B1["[scan, ..., build root]"] -->|"FULL"| BP["[PARTITION]"]
    BP -->|"PARTIAL"| BC["[CONCAT]"]
    BC -->|"PARTIAL, 'build'"| J["[HASH_JOIN, ..., sink]"]
    P1["[scan, ..., probe root]"] -->|"PARTIAL"| PP["[PARTITION]"]
    PP -->|"PARTIAL"| PC["[CONCAT]"]
    PC -->|"PARTIAL, 'default'"| J
```

- The side that sizes the shared partition count reaches its `PARTITION` through `FULL`, so its total input is known before partitioning; the other side streams in through `PARTIAL`. The build side sizes the join, except for a right-family join that is not a kept-build `RIGHT_SEMI` / `RIGHT_ANTI`, which is sized from its probe side and so takes both inputs through `FULL` (`bind_partition_inputs`). A `NESTED_LOOP_JOIN` gets the same feeders, with single-partition `PARTITION`s, a `FULL` build and a `PARTIAL` probe.
- `PARTITION → CONCAT` is `PARTIAL`: `CONCAT` releases a group as soon as one is complete, or waits for its whole input when it must concatenate everything (`concat_all`).
- `CONCAT → join` is `PARTIAL` on both ports: the join's own task hint decides when a partition's build is ready to probe.
- The plan binds both inputs to one exchange decision; routers receive compatible layouts before either claims input.

For a dynamic-filter-producing `BUILD_PROBE` join, the build CONCAT switches to `concat_all` and its synchronous `"build"`-port push completes filter construction, multi-GPU replication, and channel publication before downstream task creation follows that join into its **immediate** probe producer. In a **broadcast** join there are `num_gpus` build CONCATs (one per replicated slot), each doing a `concat_all` push of the full build. `dynamic_filter_publication_session` elects and pins one delivery, invokes the hash join's repository deposit, then checks source usability/readiness and publishes inline before the push returns. An unusable delivery can release the claim only while input remains open. This edge ordering does not gate a base scan reached transitively through an intervening join; such a scan samples the channel opportunistically under normal scheduler order. See [Immediate-probe ordering](dynamic-filters.md#immediate-probe-ordering) and [Transitive scan targets and publication timing](dynamic-filters.md#transitive-scan-targets-and-publication-timing).

### ORDER_BY → 3-Phase Sort

`wrap_order_by` replaces `ORDER_BY` with `MERGE_SORT → SORT_PARTITION → SORT_SAMPLE → SORT_KEY_SAMPLE → ORDER_BY` (`build_sort_exchange`):

```mermaid
graph LR
    P1["[scan, ..., ORDER_BY, SORT_KEY_SAMPLE]"] -->|"PIPELINE"| P2["[SORT_SAMPLE, SORT_PARTITION]"]
    P2 -->|"FULL"| P3["[MERGE_SORT]"]
    P3 --> DS["downstream"]
```

1. `ORDER_BY` sorts each batch locally, and `SORT_KEY_SAMPLE`, the sink, keeps key rows of each sorted batch and passes the batch on.
2. `SORT_SAMPLE` and `SORT_PARTITION` run back-to-back in one task. Sorted batches arrive through `PIPELINE` as they are produced; `SORT_SAMPLE`'s task hint waits for the whole input (or `sort_sample_bytes` of it) before computing range boundaries from the kept key rows, and `SORT_PARTITION` reads those boundaries from its `SORT_SAMPLE`.
3. `MERGE_SORT` waits for every range through `FULL`.

A framed `WINDOW` reads `MERGE_SORT` through `PIPELINE`, since each merged range holds complete window partitions.

### HASH_GROUP_BY

`wrap_hash_group_by` replaces `HASH_GROUP_BY` with `MERGE_GROUP_BY → PARTITION → HASH_GROUP_BY`:

```mermaid
graph LR
    P1["[scan, ..., HASH_GROUP_BY]"] -->|"FULL"| P2["[PARTITION]"]
    P2 -->|"FULL"| P3["[MERGE_GROUP_BY]"]
    P3 --> DS["downstream"]
```

1. `HASH_GROUP_BY` stays the sink of the input pipeline and aggregates each batch. With `enable_runtime_size_estimation`, `PARTITION` sizes from an estimate and takes partial aggregates through `PARTIAL` instead of `FULL` (`bind_partition_input`).
2. `PARTITION` buckets the partials by group key; `MERGE_GROUP_BY` takes them through `FULL`.
3. `MERGE_GROUP_BY` usually does not form its own pipeline; see [Merge fusion](#merge-fusion).

### UNGROUPED_AGGREGATE and TOP_N

`wrap_ungrouped_aggregate` and `wrap_top_n` put `MERGE_AGGREGATE` over `UNGROUPED_AGGREGATE` and `MERGE_TOP_N` over `TOP_N`, with no `PARTITION`:

```mermaid
graph LR
    P1["[scan, ..., UNGROUPED_AGGREGATE or TOP_N]"] -->|"FULL"| P2["[MERGE_AGGREGATE or MERGE_TOP_N]"]
    P2 --> DS["downstream"]
```

The merge collects the per-task partial results. `MERGE_TOP_N` usually folds into the downstream sink's pipeline; see [Merge fusion](#merge-fusion).

### DENSE_COUNT_JOIN

`wrap_dense_count_join` puts a bare `PARTITION` over each input, without a `CONCAT`: the operator builds no hash table and drains whole partitions.

```mermaid
graph LR
    P1["[..., preserved root]"] -->|"FULL"| PP["[PARTITION]"]
    PP -->|"FULL, 'preserved'"| D["[DENSE_COUNT_JOIN]"]
    P2["[..., counted root]"] -->|"FULL"| PC["[PARTITION]"]
    PC -->|"FULL, 'counted'"| D
    D --> DS["downstream"]
```

Both inputs arrive through `FULL`, since the partition count is sized from their combined working set. Each root may itself be a scan, a streaming chain over a scan, `[HASH_JOIN]` (fed by its own CONCAT/PARTITION chains), `[MERGE_GROUP_BY, FILTER]` (a fused merge under a HAVING filter), `[MERGE_SORT]`, or another `[DENSE_COUNT_JOIN]`. Materialized-CTE and CTE scan roots are declined at plan time because their output does not arrive through a child-owned pipeline, and a materialized CTE is declined at any depth of an input because the DENSE_COUNT_JOIN task hint can poll a MARK hash join inside that subtree before its sizing partitions have run.

### UNION and WINDOW

`wrap_union` ends each `UNION` arm in a `PASSTHROUGH_SINK` that forwards batches unchanged into the arm's own `UNION` port through `PARTIAL`, so each batch stays on the GPU that produced it. A whole-partition, ranking or running `WINDOW` reads a hash exchange (`PARTITION` and `CONCAT`) through `FULL`; a framed one reads a sort exchange (see [ORDER_BY → 3-Phase Sort](#order_by--3-phase-sort)).

### Merge fusion

An eligible `MERGE_GROUP_BY` or `MERGE_TOP_N` does **not** open its own terminal pipeline. Instead it joins its downstream sink's pipeline as an intermediate operator, removing one task launch and one repository round-trip (typically `merge → RESULT_COLLECTOR` at the query tail):

```mermaid
graph LR
    P1["[scan, ..., HASH_GROUP_BY]"] -->|"FULL"| P2["[PARTITION]"]
    P2 -->|"FULL"| P3["[MERGE_GROUP_BY, ..., sink]"]
```

Eligibility is decided before pipeline building by `mark_fusable_merge_pipelines`, which walks parent pointers from each merge to the first downstream sink. Fusion applies when that path is unary and streaming and the sink accepts a fused input; the merge's own `build_pipelines` override then adds itself to the current pipeline and recurses into its child (which still cuts the upstream boundary). The following are **excluded** and keep the standalone merge boundary:

- **Join / CTE terminals** (`HASH_JOIN`, `NESTED_LOOP_JOIN`, `CTE`, `DENSE_COUNT_JOIN`) — multiple inputs or bespoke sink wiring. A streaming operator directly under a sink parent is itself the fusion terminal (e.g. `[MERGE_GROUP_BY, FILTER]` feeding a PARTITION or DENSE_COUNT_JOIN port).
- **`BUILD_FILTER`** — dynamic-filter publication needs its complete-input ledger and a separate source pipeline.
- **Partition sinks** (`PARTITION`, `SORT_PARTITION`) — require complete upstream input in one task.
- **`MERGE_AGGREGATE`** (ungrouped aggregate) — uses a different partial-result handoff.

Total-input structural sinks such as `TOP_N` and an outer `GROUP BY` **are** fusable: they already buffer their full input, so folding the merge in does not change when they observe complete data. So is `SORT_KEY_SAMPLE`, which ends ORDER_BY's pipeline: it passes each batch through and needs no complete input.

## Part 4: Repository Wiring and Barriers

`compute_repository_wiring()` emits one `repository_wiring` descriptor per cross-pipeline edge. For each pipeline that is not query-terminal, the consumer is the tree parent of the pipeline's sink; a `CTE` sink instead fans out to the parent of each of its `CTE_SCAN`s. The descriptor is purely topological: port name, barrier, producing operator and the two pipelines.

The consumer, not the producer, decides each edge's semantics through two hooks on `sirius_physical_operator`:

- `input_port_for(producer)` names the receiving port. The default is `"default"`; a join's build `CONCAT` feeds `"build"`, `DENSE_COUNT_JOIN` has `"preserved"` and `"counted"`, and each `UNION` arm has its own port.
- `input_barrier_for(producer)` picks the barrier. The default is `PIPELINE` for an `ORDER_BY` or `SORT_KEY_SAMPLE` producer, whose sorted batches are read as they arrive, and `FULL` otherwise. Consumers override it where they can start earlier or must wait longer, as in the shapes above.

`materialize_repository_wiring()` then turns each descriptor into runtime state: a `shared_data_repository` keyed by the consumer's operator id and port name, a `port` on the consumer holding the barrier, the repository and both pipelines, and a next-port entry on the producer (`add_next_port_after_sink`) so its sink pushes into that repository.

### Barriers

| Barrier | Meaning | Chosen for |
|---------|---------|------------|
| `FULL` | The consumer creates no task until the producer pipeline has finished. | The default: merges, the sizing side of a partition exchange, `DENSE_COUNT_JOIN` and `BUILD_FILTER` inputs, `MERGE_SORT` |
| `PARTIAL` | The consumer may start before the producer finishes; its own task hint decides when the data it has is usable. | `PARTITION → CONCAT`, `CONCAT → join`, the streamed side of a join's partition exchange, `UNION` arms |
| `PIPELINE` | Batches are consumed as they arrive. | `ORDER_BY` / `SORT_KEY_SAMPLE` producers, `MERGE_SORT → framed WINDOW`, the Parquet `COPY_TO_FILE` sink, distributed exchange sources |

The base `get_next_task_hint()` gates only on `FULL` and treats `PARTIAL` and `PIPELINE` alike; operators that override the hint read the barrier themselves. The spill order (`make_spill_order`) also reads it: a consumer behind a `FULL` or `PARTIAL` port waits on its producer, so its inputs spill before those of a consumer about to run, while `PIPELINE` ports and `UNION` arms do not wait.
