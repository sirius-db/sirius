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

With DuckDB's default `delim_join_as_cte = true`, decorrelated subqueries arrive as `LOGICAL_MATERIALIZED_CTE` plus `LOGICAL_CTE_REF` and ordinary semi, anti and mark joins. Sirius plans only that form. With `delim_join_as_cte = false` a correlated subquery that DuckDB cannot flatten arrives as a `LOGICAL_DELIM_JOIN`; `create_plan` declines a plan that has one before any pass reads it, with a warning that names the setting, and the query takes the usual CPU fallback. A plan without a delim join is planned the same under either value.

DuckDB clears each delim CTE's `filter_dependency` before it runs any extension's pre-optimize hook. That proof lets its `CTEFilterPusher` and `CTEJoinFilterPusher` filter a delim CTE's body, so without it they skip delim CTEs, in CPU plans too. Sirius's pre-optimize hook ends by giving the proof back (`restore_cte_filter_dependencies` in `planner/delim_cte_proof.cpp`), derived with DuckDB's rule on the plan as the hook leaves it. For a query headed to the GPU the hook first applies two rewrites to the delim CTEs, each under its own switch ([Subquery Keys Carried Across an Equality](optimizations.md#subquery-keys-carried-across-an-equality) and [EXISTS Answered from an Aggregate Subquery](optimizations.md#exists-answered-from-an-aggregate-subquery)); both keep each delim CTE's two readers and a join-back that needs the outer row, which is what the proof rests on. With GPU execution off the hook leaves the plan's shape alone, and a query that falls back to the CPU after a rewrite is planned again without it (see the first rewrite's section). Sirius also counts Parquet scans as repeatable, which DuckDB does not, so with Sirius loaded DuckDB pushes into delim CTE bodies over Parquet as well, in its CPU plans too. This runs for every query, whether or not GPU execution is on.

**Unsupported operators** (throw `NotImplementedException`, triggering CPU fallback):
`LOGICAL_UNNEST`, `LOGICAL_SAMPLE`, `LOGICAL_ANY_JOIN` other than INNER, `LOGICAL_ASOF_JOIN`, `LOGICAL_RECURSIVE_CTE`.
`LOGICAL_WINDOW` is planned by `sirius_plan_window.cpp` for aggregates over the whole partition (`SUM`, `AVG`, `COUNT`, `COUNT(*)`, `MIN`, `MAX`) with or without `PARTITION BY`, for `rank`, `dense_rank` and `row_number` with a window `ORDER BY`, with or without `PARTITION BY`, and for running `SUM`, `COUNT`, `COUNT(*)`, `MIN` and `MAX` over `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` with a window `ORDER BY`, with or without `PARTITION BY`. Expressions of one `LOGICAL_WINDOW` with different kinds, partitions or `ORDER BY` become stacked `WINDOW` stages, each with its own exchange, and a projection restores the order of the output columns. Whole-partition, ranking and running stages read a hash exchange (`PARTITION` and `CONCAT`); framed stages read a sorted one. A plan can hold several window operators. With a `PARTITION BY` and a window `ORDER BY`, aggregates over any other frame are framed: `ROWS` frames with `UNBOUNDED`, `CURRENT ROW` and constant non-negative offsets, and `RANGE` frames bounded by `UNBOUNDED` and `CURRENT ROW` (including DuckDB's default frame), as well as `AVG` and string `MIN` and `MAX` over a running frame. A framed stage's sorted exchange is a distributed sort cut on its partition keys (`build_window_sort_exchange`). An aggregate over the whole partition with a window `ORDER BY` needs no sort and is planned as a whole-partition aggregate. Framed aggregates without `PARTITION BY`, a framed `SUM` or `AVG` over a `DECIMAL` wider than 18 digits (its frame sum could wrap undetected), `RANGE` offsets, `GROUPS` frames, `FILTER`, `DISTINCT`, `EXCLUDE`, `IGNORE NULLS` and other window functions throw `NotImplementedException`.

**Unsupported expressions** are rejected the same way, during plan construction rather than at execution time. Wherever a plan builder translates a DuckDB expression via `sirius::ast::from_duckdb()`, a `nullptr` result (untranslatable expression) throws `NotImplementedException` so the query falls back to CPU instead of reaching the GPU evaluator with a hole in its expression list. Rejection sites: projections (`sirius_plan_projection.cpp`), filter predicates (`sirius_plan_filter.cpp`), pushed-down scan filters (`sirius_plan_get.cpp`, `src/op/scan/parquet_gpu_ingestible.cpp`, `sirius_physical_table_scan.cpp` — where a *skipped* pushdown translation is distinguished from a *failed* one so a predicate is never silently dropped), and join conditions (`src/expression/join_condition.cpp`). Nested-typed (STRUCT/LIST/MAP) columns are accepted for scan and projection passthrough but rejected as *operands* — in WHERE, GROUP BY, DISTINCT, JOIN ON, and sort keys (`sirius_plan_order.cpp`, `sirius_plan_top_n.cpp`) — via `reject_nested_column_operation()` in `sirius_physical_plan_generator.cpp`. Two further non-operator reject conditions: any plan node whose output types contain `SQLNULL` (e.g. an uncast `NULL` in `VALUES`), and any aggregate expression the translator declines (e.g. `arg_min(v, t, n)`, or an `arg_min` over a volatile key, which is left undecoded) — both throw in `sirius_physical_plan_generator.cpp` / `sirius_plan_aggregate.cpp`. Because rejection is a plan-capability decision, an unsupported expression falls back even when the input is empty.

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
- **FILTER clause** — supported for `count(*)`, `count(col)`, `count(DISTINCT col)`, `sum` (incl. `sum_no_overflow`, DuckDB's lowering of plain integer `sum`), `min`, `max`, and `avg`: `extract_aggregate_expressions` rewrites each filtered aggregate input to `CASE WHEN filter THEN input ELSE NULL END` in the projection hoisted below the aggregate, which is exact because every aggregate in that set lowers to a NULL-skipping cuDF aggregation (`count(DISTINCT)` to a `COLLECT_SET` that excludes NULLs). `count(*) FILTER` hoists a boolean mask column (`CASE WHEN filter THEN true ELSE NULL END`) and is rebound by `FunctionBinder` to the host system catalog's unary `count(BOOLEAN)` before translation. Identical generated CASE inputs reuse one projected column within the extraction, using DuckDB structural equality and hashing, only when the whole expression tree is consistent, nonvolatile, and has no function requiring ordered execution. Group keys and unfiltered inputs retain their existing handling. AVG's expanded SUM and COUNT slots share that input index; grouped execution already batches requests by input column. After whole-mask sharing, a safe nontrivial complete predicate still used by multiple distinct generated masks is computed once as a BOOLEAN column in a lower projection that also passes through every original input column. The masks reference that column, preserving FALSE/NULL filtering and count-star NULL masking without changing group keys or dropping rows. Constants and direct column references need no extra projection; predicates within different complete filters and user-written CASE inputs are not extracted. DuckDB's common-subexpression optimizer often already provides predicate columns, so this stage covers predicates that reach Sirius unshared, for example when that optimizer is disabled. DISTINCT aggregates other than `count`, any aggregate name outside the supported set, and inputs of a nested type (the GPU evaluator has no NULL scalar of a nested type for the CASE's ELSE branch, such as the STRUCT of `count(DISTINCT (a, b))`) throw `NotImplementedException` when filtered (transparent CPU fallback), and `translate_aggregate` declines any aggregate that still carries an unconsumed filter so no filtered aggregate can ever run unfiltered. A `first` is the exception: its values are hoisted unmasked, its filter is hoisted as the same `CASE WHEN filter THEN true ELSE NULL END` mask, sharing a column with an equal mask, and the `FILTER` becomes a reference to that column, which `translate_aggregate` keeps as the aggregate's last argument (`ast::aggregate::filtered()`). The grouped aggregate uses it as the `first`'s eligibility (see *Carried columns* below); a grouped `first` with a `FILTER` runs on the GPU, an ungrouped one falls back.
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
- **Carried columns** — an output column that no distinct target covers (`SELECT DISTINCT ON (k) k, v`, or `SELECT DISTINCT k FROM t ORDER BY v`) becomes a `FIRST` aggregate over that column, as DuckDB's own builder does. Every `FIRST` a `DISTINCT` adds reads the same row of its group, so the result keeps one row per key: the group's first row under a `DISTINCT ON`'s surviving `ORDER BY` terms (`SELECT DISTINCT ON (k) k, v FROM t ORDER BY t`), and an arbitrary row without one; with no other aggregate and no `ORDER BY` the grouped kernels do this with `cudf::distinct`. `SELECT k, first(v) FROM t GROUP BY k` runs on the GPU the same way, and so does a `first` beside other aggregates (`SELECT k, first(v), sum(w) FROM t GROUP BY k`) or with its own `ORDER BY` (`SELECT k, first(v ORDER BY t) FROM t GROUP BY k`), or with a `FILTER` (`first(v ORDER BY t) FILTER (WHERE p)`), provided the `GROUP BY` has one grouping set and no `GROUPING()`. `first`s with different `ORDER BY`s or `FILTER`s get one row selector each, so the open/close pair `first(v ORDER BY t), last(v ORDER BY t)` runs. DuckDB's optimizer rewrites an ordered `first` into `arg_min_null(v, create_sort_key(t, 'ASC NULLS LAST'))`, and `create_plan(LogicalAggregate&)` decodes that back into `first(v ORDER BY t)`. An ordered `last` arrives as `arg_max_null(v, create_sort_key(...))` and decodes into a `first` with every direction and NULL placement reversed: `last(v ORDER BY t)` runs as `first(v ORDER BY t DESC NULLS FIRST)`. Both decodes drop `DISTINCT`, which never changes the row `first` picks, so `first(DISTINCT v ORDER BY v DESC)` runs too. The same decode (`decode_row_selector`) reads the two-argument `arg_min`, `arg_max`, their aliases `argmin`, `min_by`, `argmax`, `max_by`, and `arg_min_null`, `arg_max_null` as `first(v ORDER BY t) FILTER (WHERE t IS NOT NULL [AND v IS NOT NULL])`, `t` descending for the max forms; a `t` that is a `create_sort_key` orders by its terms and is never NULL, and the function's own `ORDER BY` breaks ties on `t` unreversed. DuckDB binds a `min` or `max` over a collated VARCHAR (any VARCHAR when `default_collation` is set), a `BIT`, a `TIME_TZ`, a `VARIANT`, or a `STRUCT`, `LIST` or `ARRAY` holding a collated VARCHAR as `arg_min` or `arg_max` over a collation key, which decodes the same way and runs only when that key translates. `any_value(v ORDER BY t)` arrives as `arg_min(v, create_sort_key(t, ...))`. An unordered `any_value(v)` is rebound to `min(v)`, except where `min` would order `v` by a collation key: there it decodes to `first(v) FILTER (WHERE v IS NOT NULL)`, which needs no order. DuckDB plans `mode(x)` as `count_star()` per `(k, x)` and then `arg_max(x, count) FILTER (WHERE x IS NOT NULL)`, so both stages run; on tied counts it returns any of the most frequent values, as DuckDB's own plan does. A collated key runs when its collation lowers to a function the GPU translates other than `lower()` or `upper()`, whose GPU forms map some characters differently from DuckDB's (issue #2598); an ICU collation sorts by `icu_sort_key`, which does not translate, so it falls back
- **Unsupported shapes** — each is refused during `create_plan`, so it falls back to the CPU at plan time. `create_plan(LogicalDistinct&)` refuses a `DISTINCT ON` whose surviving `ORDER BY` term is not a plain reference to a child column (a collated term, such as `ORDER BY s COLLATE NOCASE`, is not), reads `lower()` or `upper()`, or is nested, a node with no distinct targets, a VARCHAR key under a non-binary `default_collation`, a nested key (`reject_nested_column_operation()`), and a child whose output schema disagrees with the types the node declares. `create_plan(LogicalAggregate&)` refuses a `first` with an `ORDER BY` or a `FILTER` and `EXPORT_STATE`, an ungrouped `first` with an `ORDER BY` or a `FILTER` (which includes a decoded `arg_min`, `last` or ordered `any_value`), a nested `ORDER BY` key, an `ORDER BY` key that reads `lower()` or `upper()` (so `COLLATE NOCASE`, which sorts by `lower(s)`, and a `NOCASE`-collated `min` or `max`), and an `ORDER BY` that can change another aggregate's result (`avg(d ORDER BY t)` over a floating `d`). An unordered `last` and the `N`-row `arg_min(v, t, n)` still fall back, as they are not decoded. `arg_min_nulls_last` and `arg_max_nulls_last`, which DuckDB emits for `QUALIFY row_number() ... = 1` with a payload, are not decoded either: they rank a NULL `t` last instead of skipping it. An `arg_min` or `arg_max` over a volatile value, and any of the family over a volatile key that is not a `create_sort_key`, are left undecoded because the eligibility mask would evaluate the volatile input a second time. Any of them that skips NULL values, and an ordered `any_value`, over a nested value are left undecoded too, because cuDF's AST, which evaluates the mask, cannot test a nested value for NULL. An exported `arg_min`, `arg_max` or `any_value` state is not decoded either, since a `first` returns a row's value, not a state. It also refuses a `FIRST` over several grouping sets or beside a grouping function (`GROUP BY ROLLUP (k)`, `GROUPING(k)`)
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

After the operator tree is built, `create_plan()` runs `fold_adjacent_projections()` over the whole plan as a final pass. Sirius routes every planner-created projection through `push_projection()`, which both elides identity passthrough projections and, when its child is already a projection, composes the two select lists into one. The standalone `fold_adjacent_projections()` post-pass then collapses any remaining `PROJECTION → PROJECTION` stacks anywhere in the tree — including projection pairs that arise from separate plan-builder steps (filter `projection_map` reordering, aggregate child hoisting including the FILTER mask CASE rewrites, table-scan unsupported-filter projections, and the user's `SELECT` list) and projections sitting under other operators such as joins.

Composition substitutes each outer select-list reference (`#i`) with a clone of the inner projection's `select_list[i]`. Folding is refused when either select list has a null slot (a defensive backstop — plan construction rejects untranslatable expressions up front, so a null slot should not occur), when a non-trivial inner expression would be duplicated across multiple outer reference sites, or when the outer list reads a non-trivial inner expression in a CASE or COALESCE slot that may skip rows (DuckDB computes the inner projection on every row, so its errors must raise for every row; see [Conditional evaluation](expression-executor.md#conditional-evaluation-and-row-dependent-errors)); only immediate parent/child projection pairs are candidates, never folds across non-projection operators. The result is a single GPU expression-evaluation stage where multiple stacked projections would otherwise each run `expression_evaluator` over every batch.

## Part 2: Pipeline Structure

### `sirius_pipeline`

**File:** `src/pipeline/sirius_pipeline.hpp`

A pipeline is an ordered list of operators:

| Field | Type | Purpose |
|-------|------|---------|
| `source` | `optional_ptr<sirius_physical_operator>` | Alias for the **first** operator in `operators` |
| `operators` | `vector<reference<sirius_physical_operator>>` | **All** operators in execution order, including source and sink |
| `sink` | `optional_ptr<sirius_physical_operator>` | Alias for the **last** operator in `operators` |
| `dependencies` | `vector<shared_ptr<sirius_pipeline>>` | Pipelines that must finish before this one starts |
| `parents` | `vector<weak_ptr<sirius_pipeline>>` | Pipelines that depend on this one finishing |
| `tasks_created` | `atomic<size_t>` | Number of tasks created for this pipeline |
| `tasks_completed` | `atomic<size_t>` | Number of tasks that have finished |
| `pipeline_finished` | `atomic<bool>` | Set when all tasks are done, the source is drained and the operators are finalized |

> **Important:** Unlike DuckDB's pipeline model where `source` and `sink` are separate from the `operators` list, Sirius finalizes pipelines at the end of `initialize_internal()` (line ~1133) by pushing the sink into `operators` and setting `source = &operators[0]`. After finalization, `operators` contains **every** operator from source to sink inclusive. `get_operators()` returns this full list, which `compute_task()` iterates over to call each operator's `execute()`.

Key methods:
- `mark_task_created()` — increments `tasks_created`, starts NVTX range on first task
- `mark_task_completed()` — increments `tasks_completed`, calls `update_pipeline_status()`
- `update_pipeline_status()` — checks completion: a pipeline finishes when any of its operators has exhausted a limit, or when its first node reports `is_source_pipeline_finished()` and `all_ports_empty()`, and `tasks_created == tasks_completed`. Source-specific completion (a drained DuckDB source vs. a closed/drained scan `split_connector`) is encapsulated behind the operator's `is_source_pipeline_finished()` rather than a per-operator-type switch.
- `is_ready()` — marks pipeline ready and reverses operators to execution order
- `register_new_batch_index()` / `update_batch_index()` — batch ordering for order-preserving execution

### `sirius_meta_pipeline`

**File:** `src/pipeline/sirius_meta_pipeline.hpp`

Groups pipelines that share the same sink operator. Manages inter-pipeline dependencies and build order.

Key methods:
- `build(operator)` — delegates to `operator.build_pipelines()` on the base pipeline
- `ready()` — calls `is_ready()` on all pipelines recursively
- `create_child_meta_pipeline(current, op)` — creates a child for blocking operator build inputs
- `create_pipeline()` — adds a new pipeline sharing the same sink
- `add_dependencies_from(dependent, start, including)` — collects pipelines after a point as dependencies

Build order rules:
1. Join build side before probe side
2. Child meta-pipelines after all pipelines for the current operator
3. Child pipeline auto-depends on current streaming pipeline and all siblings

### `sirius_pipeline_build_state`

**File:** `src/pipeline/sirius_pipeline.hpp`

Provides controlled write access to pipeline internals during construction:
- `set_pipeline_source()` / `set_pipeline_sink()` — assign source/sink operators
- `add_pipeline_operator()` — add intermediate operator
- `create_child_pipeline()` — delegate to engine
- `cte_dependencies` — maps CTE scan operators to their materialization pipelines
- `cte_scan_consumers` — maps CTE scan operators to the pipelines that read them

### `build_pipelines()` Patterns

Each operator implements `build_pipelines(current, meta_pipeline)`. Note that during this phase, operators are added in DuckDB's style (separate source/operators/sink). The finalization step at the end of `initialize_internal()` then merges them into a single `operators` list (see [Pipeline Finalization](#pipeline-finalization) below).

**Streaming operators** (FILTER, PROJECTION, LIMIT):
```
state.add_pipeline_operator(current, *this);
children[0]->build_pipelines(current, meta_pipeline);
```

**Blocking operators** (HASH_JOIN):
```
state.add_pipeline_operator(current, *this);
// Create child meta-pipeline for build side
auto& child = meta_pipeline.create_child_meta_pipeline(current, *this);
child.build(*children[1]);  // Build RHS first
children[0]->build_pipelines(current, meta_pipeline);  // Probe in current
```

**Source operators** (scans):
```
state.set_pipeline_source(current, *this);
```

**Sink parents** (PARTITION, BUILD_FILTER, DENSE_COUNT_JOIN): the base `is_sink()` returns true for any operator whose tree parent is one of these, because the parent consumes each child's output through a repository. The parent therefore only creates its own meta-pipeline and lets each child's `build_pipelines()` terminate the child's pipeline (PARTITION shown; DENSE_COUNT_JOIN applies the same call to its counted and then preserved child):
```
D_ASSERT(children[0]->is_sink());
auto& partition_meta = meta_pipeline.create_child_meta_pipeline(current, *this);
children[0]->build_pipelines(*partition_meta.get_base_pipeline(), partition_meta);
```

**CTE operator**:
```
auto& child = meta_pipeline.create_child_meta_pipeline(current, *this);
child.build(*children[0]);  // Materialization pipeline
// Register CTE scan dependencies
for (auto& scan : cte_scans) {
    state.cte_dependencies[scan] = child.get_base_pipeline();
}
children[1]->build_pipelines(current, meta_pipeline);  // Reference side
```

The materialization pipeline's only outgoing edges are its CTE scans, and the active task creator reaches every pipeline other than the first-scheduled source by following edges. So `create_plan(LogicalMaterializedCTE&)` plans only the reference side when no `LOGICAL_CTE_REF` reads the CTE (DuckDB's statistics propagation can fold every reference into an empty result after unused-CTE removal has run). DuckDB's own plan still scans the skipped definition, so the planner records those scans in the read-view registry and transparent validation matches them against DuckDB's scans like planned ones.

### Pipeline Finalization

Pipelines reach their final shape during construction: `create_pipeline()` pre-populates `operators` with the meta-pipeline's sink, per-operator `build_pipelines` appends intermediates and sources as it recurses, and `sirius_pipeline::is_ready()` reverses the list and derives `source`/`sink` from it.

After `is_ready()`:
- `operators` contains **all** operators from source to sink inclusive
- `source` points to `operators[0]` (the first operator)
- `sink` points to `operators.back()`
- `get_operators()` returns this full list

`finalize_pipeline_structure()` in `sirius_pipeline_converter` then populates each pipeline's `dependencies` from the wiring-derived parents, inserting a join's build-side CONCAT producer first for dependency traversal. Exchange inputs and their sizing roles are already bound by physical planning; conversion does not recover them from dependency positions.

## Part 3: Pipeline Shapes

The plan generator inserts every GPU pipeline operator into the plan tree (Part 1), so `sirius_pipeline_converter::convert()` (`src/pipeline/sirius_pipeline_converter.cpp`) is a pure topology pass over the meta-pipeline tree:

1. `schedule_pipelines()` — walk the meta-pipeline tree and schedule pipelines in dependency order
2. `compute_repository_wiring()` — emit sink→consumer wiring descriptors via tree-parent lookup; the logical consumer's `input_port_for(producer)` and `input_barrier_for(producer)` hooks pick each edge's port and barrier semantics
3. `setup_pipeline_parents()` — derive parent pipeline edges from the wiring descriptors
4. `finalize_pipeline_structure()` — populate `dependencies`, build-side-first for joins (see [Pipeline Finalization](#pipeline-finalization))
5. `configure_partition_consumers()` — hand the admitted GPU ids to every partition consumer, which derives its partition count, multi-GPU floor, and partition placement from them
6. `reorder_pipelines_topologically()` — permute the schedule into a strict leaf-first topological order (every pipeline after its producers) and renumber pipeline IDs to match; join dependencies stay build-side-first so a join publishes its dynamic filters before the probe-side scans they prune are launched

`sirius_engine::initialize_internal()` is a thin orchestrator calling `sirius_pipeline_converter(build_ctx, op_params).convert(*root_pipeline)` and materializing the wiring descriptors into runtime repositories and ports.

The plan-time wraps introduce new operators and **data repositories between pipelines**. Repositories are never placed in the middle of a pipeline — they always connect the sink of one pipeline to the source of the next.

In the diagrams below, `[A, B, C]` denotes a pipeline where A is `operators[0]` (source), C is `operators.back()` (sink), and B is intermediate. After finalization, each operator appears **exactly once** in its pipeline's `operators` list. Solid edges denote data repositories connecting pipelines, labeled with the barrier type (e.g., `FULL`, `PARTIAL`, `PIPELINE`). Dashed edges indicate internal pushes within an operator's `sink()` method.

### TABLE_SCAN Rewrite

During plan generation, a `TABLE_SCAN` whose source is a supported format is rewritten in place into a single `GPU_SCAN` operator (`sirius_gpu_scan_operator`) that inherits the TABLE_SCAN's tree position and stays the source-leaf of the same pipeline — no separate scan pipeline is created. `GPU_SCAN` is format-agnostic: it owns a pluggable `gpu_ingestible` that knows how to enumerate splits and materialize each split into a `cudf::table`. `wrap_table_scan_source()` (`src/planner/sirius_physical_plan_generator.cpp`) dispatches on the bound table function name:

**Parquet (`parquet_scan` / `read_parquet` / `sirius_read_parquet`, including `s3://` paths):** `build_parquet_table_info()` captures the DuckDB bind data (resolved file paths, hive-partition indices, returned/column/projection ids, table filters) into a `parquet_ingestible_table_info`, builds a parquet ingestible via `make_ingestible()`, and constructs the `GPU_SCAN` operator around it.

**DuckDB-native (`seq_scan` against an attached `.duckdb` file):** `build_duckdb_native_table_info()` resolves the `DuckTableEntry`, fills a `duckdb_native_ingestible_table_info` (storage handle, client context, qualified table identity for the pin cache, projected columns/types, table filters), builds a duckdb-native ingestible via `make_ingestible()`, and constructs the `GPU_SCAN` operator around it.

Any other scan function falls back to CPU: `create_plan(LogicalGet&)` declines it before plan generation reaches the wrap.

During `prepare_for_query`, `sirius_scan_manager` inspects each `GPU_SCAN` operator's ingestible for a pinned-cache match. A cache miss uses `split_provider`; a cache hit uses `cached_databatch_provider`. The operator keeps its ingestible in both cases. Providers push splits into the connector the operator created at plan time. The operator pulls splits from the connector inside `get_next_task_input_data()` (see [Scan — Scan Manager](scan.md#scan-manager)).

### HASH_JOIN Probe Side

When HASH_JOIN appears as an intermediate operator, a PARTITION and CONCAT are inserted before it, each in its own pipeline:

**Before:**
```mermaid
graph LR
    P["[scan, filter, HASH_JOIN, projection, ..., sink]"]
```

**After (join is NOT the first intermediate operator):**
```mermaid
graph LR
    P1["Pipeline 1<br/>[scan, ..., op_before_join]"] -->|"FULL"| PP["Partition Pipeline<br/>[PARTITION]"]
    PP -->|"PARTIAL"| CP["Concat Pipeline<br/>[CONCAT]"]
    CP -->|"FULL"| MP["Main Pipeline<br/>[HASH_JOIN, projection, ..., sink]"]
```

**After (join IS the first intermediate operator):**
```mermaid
graph LR
    PP["Partition Pipeline<br/>[PARTITION]"] -->|"PARTIAL"| CP["Concat Pipeline<br/>[CONCAT]"]
    CP -->|"FULL"| MP["Main Pipeline<br/>[HASH_JOIN, projection, ..., sink]"]
```

- When the join is not the first intermediate operator, Pipeline 1 is created with all operators before the join; the last one becomes the sink (acts as a pipeline breaker so PARTITION can see total input size). The repository from Pipeline 1 to Partition Pipeline uses `FULL` barrier (intermediate operator as sink — default)
- When the join IS the first intermediate operator (`join_pos == 0`), the partition pipeline starts from the current source directly (no Pipeline 1)
- PARTITION and CONCAT are each in their own single-operator pipeline
- The repository from PARTITION uses `PARTIAL` barrier (since the downstream is CONCAT — line 1014)
- The repository from CONCAT to the main pipeline uses `FULL` barrier (default)

For multiple joins in the same pipeline, the pattern repeats — each join gets its own PARTITION → CONCAT pair, with subsequent ones using the previous CONCAT as their starting point.

### HASH_JOIN Build Side

When HASH_JOIN is the sink of a pipeline (build side), the same PARTITION → CONCAT pattern is applied. There is always a pipeline breaker before PARTITION so that the total input size is known for determining partition count:

**Before:**
```mermaid
graph LR
    P["[scan, op1, ..., opN, HASH_JOIN(sink)]"]
```

**After:**
```mermaid
graph LR
    P1["Pipeline 1<br/>[scan, ..., opN]"] -->|"FULL"| PP["Partition Pipeline<br/>[PARTITION]"]
    PP -->|"PARTIAL"| CP["Concat Pipeline<br/>[CONCAT]"]
    CP -->|"FULL, 'build'"| JP["Pipeline with HASH_JOIN"]
```

- Pipeline 1's sink is the last intermediate operator before HASH_JOIN (pipeline breaker); it connects to the Partition Pipeline with `FULL` barrier (default)
- PARTITION → CONCAT uses `PARTIAL` barrier (downstream is CONCAT — line 1014)
- Build-side CONCAT pushes to the HASH_JOIN's `"build"` port with `FULL` barrier (default)
- The plan binds probe/build inputs to one exchange decision; routers receive compatible layouts before either claims input

For a dynamic-filter-producing `BUILD_PROBE` join, the build CONCAT switches to `concat_all` and its synchronous `"build"`-port push completes filter construction, multi-GPU replication, and channel publication before downstream task creation follows that join into its **immediate** probe producer. In a **broadcast** join there are `num_gpus` build CONCATs (one per replicated slot), each doing a `concat_all` push of the full build. `dynamic_filter_publication_session` elects and pins one delivery, invokes the hash join's repository deposit, then checks source usability/readiness and publishes inline before the push returns. An unusable delivery can release the claim only while input remains open. This edge ordering does not gate a base scan reached transitively through an intervening join; such a scan samples the channel opportunistically under normal scheduler order. See [Immediate-probe ordering](dynamic-filters.md#immediate-probe-ordering) and [Transitive scan targets and publication timing](dynamic-filters.md#transitive-scan-targets-and-publication-timing).

### ORDER_BY → 3-Phase Sort

```mermaid
graph LR
    P1["Pipeline 1<br/>[scan, ..., ORDER_BY, SORT_KEY_SAMPLE]"] -->|"PIPELINE"| P2["Pipeline 2<br/>[SORT_SAMPLE, SORT_PARTITION]"]
    P2 -->|"FULL"| P3["Pipeline 3<br/>[MERGE_SORT]"]
    P3 -->|"FULL"| DS["downstream"]
```

1. **Pipeline 1**: Current pipeline runs ORDER_BY (local sort per batch) and ends in SORT_KEY_SAMPLE, the sink, which keeps key rows of each sorted batch and passes the batch on
2. **Pipeline 2**: SORT_SAMPLE and SORT_PARTITION run back-to-back in the same `gpu_pipeline_task`. `PIPELINE` barrier from Pipeline 1 — batches arrive as produced; SORT_SAMPLE overrides `get_next_task_hint()` to wait for all the input (or `sort_sample_bytes` of it) before computing boundaries from the key rows SORT_KEY_SAMPLE kept; SORT_PARTITION reads boundaries directly from SORT_SAMPLE via `_sample_op`
3. **Pipeline 3**: MERGE_SORT. `FULL` barrier — must wait for all partitions. Downstream pipelines that previously used ORDER_BY as source are updated to use MERGE_SORT

### HASH_GROUP_BY

```mermaid
graph LR
    P1["Pipeline 1<br/>[scan, ..., HASH_GROUP_BY]"] -->|"FULL"| P2["Pipeline 2<br/>[PARTITION]"]
    P2 -->|"FULL"| P3["Pipeline 3<br/>[MERGE_GROUP_BY]"]
    P3 -->|"FULL"| DS["downstream"]
```

1. **Pipeline 1**: Current pipeline keeps HASH_GROUP_BY as sink (partial aggregation per batch). `FULL` barrier (HASH_GROUP_BY falls to default wiring)
2. **Pipeline 2**: PARTITION. Repository to MERGE_GROUP_BY uses `FULL` barrier (downstream is not CONCAT — `PARTIAL` is only used when PARTITION feeds directly into CONCAT)
3. **Pipeline 3**: MERGE_GROUP_BY. Downstream pipelines updated to use MERGE_GROUP_BY as source

> Pipeline 3 is usually not standalone: Sirius automatically folds MERGE_GROUP_BY into the
> downstream sink's pipeline as an intermediate. See [Merge fusion](#merge-fusion) below.

### DENSE_COUNT_JOIN

```mermaid
graph LR
    P1["Pipeline 1<br/>[..., preserved root]"] -->|"FULL (preserved)"| P3["Pipeline 3<br/>[DENSE_COUNT_JOIN]"]
    P2["Pipeline 2<br/>[..., counted root]"] -->|"FULL (counted)"| P3
    P3 -->|"FULL"| DS["downstream"]
```

DENSE_COUNT_JOIN is a sink parent (see [`build_pipelines()` Patterns](#build_pipelines-patterns)), so each direct child terminates its own producer pipeline and feeds one input port through a `FULL` barrier; the counted producer is built first. Each root may itself be a scan, a streaming chain over a scan, `[HASH_JOIN]` (fed by its own CONCAT/PARTITION chains), `[MERGE_GROUP_BY, FILTER]` (a fused merge under a HAVING filter), `[MERGE_SORT]`, or another `[DENSE_COUNT_JOIN]`. Materialized-CTE and CTE scan roots are declined at plan time because their output does not arrive through a child-owned pipeline, and a materialized CTE is declined at any depth of an input because the DENSE_COUNT_JOIN task hint can poll a MARK hash join inside that subtree before its sizing partitions have run.

The repository to downstream uses `FULL` barrier (`PARTIAL` is only used when DENSE_COUNT_JOIN feeds the probe-side PARTITION of a HASH_JOIN outside the right family, see `sirius_physical_partition::input_barrier_for`).

### UNGROUPED_AGGREGATE

```mermaid
graph LR
    P1["Pipeline 1<br/>[scan, ..., UNGROUPED_AGGREGATE]"] -->|"FULL"| P2["Pipeline 2<br/>[MERGE_AGGREGATE]"]
    P2 -->|"FULL"| DS["downstream"]
```

No PARTITION needed. MERGE_AGGREGATE collects partial aggregates from Pipeline 1.

### TOP_N

```mermaid
graph LR
    P1["Pipeline 1<br/>[scan, ..., TOP_N]"] -->|"FULL"| P2["Pipeline 2<br/>[MERGE_TOP_N]"]
    P2 -->|"FULL"| DS["downstream"]
```

MERGE_TOP_N merges local top-N results.

> Pipeline 2 usually folds MERGE_TOP_N into the downstream sink's pipeline rather than forming its
> own. See [Merge fusion](#merge-fusion) below.

### Merge fusion

An eligible `MERGE_GROUP_BY` or `MERGE_TOP_N` does **not** open its own terminal pipeline. Instead it joins its downstream sink's pipeline as an intermediate operator, removing one task launch and one repository round-trip (typically `merge → RESULT_COLLECTOR` at the query tail):

```mermaid
graph LR
    P1["Pipeline 1<br/>[scan, ..., HASH_GROUP_BY]"] -->|"FULL"| P2["Pipeline 2<br/>[PARTITION]"]
    P2 -->|"FULL"| P3["Pipeline 3<br/>[MERGE_GROUP_BY -> sink]"]
```

Eligibility is decided at plan time by `mark_fusable_merge_pipelines` (`sirius_physical_plan_generator.cpp`), which walks parent pointers from each merge to the first downstream sink. Fusion applies when that path is unary and streaming and the sink accepts a fused input; the merge's own `build_pipelines` override then adds itself to the current pipeline and recurses into its child (which still cuts the upstream boundary). The following are **excluded** and keep the standalone merge boundary:

- **Join / CTE terminals** (`HASH_JOIN`, `NESTED_LOOP_JOIN`, `CTE`, `DENSE_COUNT_JOIN`) — multiple inputs or bespoke sink wiring. A streaming operator directly under a sink parent is itself the fusion terminal (e.g. `[MERGE_GROUP_BY, FILTER]` feeding a PARTITION or DENSE_COUNT_JOIN port).
- **Partition sinks** (`PARTITION`, `SORT_PARTITION`) — require complete upstream input in one task.
- **`MERGE_AGGREGATE`** (ungrouped aggregate) — uses a different partial-result handoff.

Total-input structural sinks such as `TOP_N` and an outer `GROUP BY` **are** fusable: they already buffer their full input, so folding the merge in does not change when they observe complete data. So is `SORT_KEY_SAMPLE`, which ends ORDER_BY's pipeline: it passes each batch through and needs no complete input.

## Part 4: Port Wiring

### `insert_repository()`

**File:** `src/sirius_engine.cpp`

Two overloads handle repository creation:

1. **Between two operators in different pipelines**: Creates a `shared_data_repository` keyed by `(operator_id, port_id)`, connects it to the port, and adds the pipeline dependency.
2. **Between a partition and its consumer**: Creates a partitioned repository with the appropriate barrier type.

### Barrier Types

| Type | Semantics | Example |
|------|-----------|---------|
| `FULL` | Downstream waits for all upstream data before starting | Hash join build side |
| `PARTIAL` | Downstream can consume data incrementally as it arrives | CONCAT after PARTITION (streaming joins) |
| `PIPELINE` | No synchronization — data flows immediately | Within a single pipeline |

The barrier type is set during `insert_repository()` and checked by the base `get_next_task_hint()` method to determine operator readiness.

### Port Structure

```cpp
struct port {
    MemoryBarrierType type;
    cucascade::shared_data_repository* repo;
    shared_ptr<sirius_pipeline> src_pipeline;
    shared_ptr<sirius_pipeline> dest_pipeline;
};
```

Operators access their ports by name:
- `"default"` — primary input (most operators)
- `"build"` — build-side input (hash join)
