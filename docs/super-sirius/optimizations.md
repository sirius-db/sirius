# Optimizations

This document catalogs Super Sirius performance optimizations by category. Each entry includes the PR reference, motivation, mechanism, code path, and configuration (if applicable).

## Pipeline-Level Optimizations

### Adaptive Partition Count (PR #371)

**Motivation:** Fixed partition counts waste resources on small datasets and under-partition large ones.

**Mechanism:** The partition count is computed from the actual input size, `ceil(total_bytes / hash_partition_bytes)` (at least 1). On multiple GPUs, an input at or above the small-table threshold gets at least one partition per GPU.

**Code path:** `src/op/partition/partition_sizing.hpp` — `natural_num_partitions()`

**Config:** `hash_partition_bytes` (default derived from GPU memory; see [Operator Parameters](configuration.md#operator-parameters))

### Drain and Restart Task Creator (PR #479)

**Motivation:** During pipeline executor drain (e.g., for error recovery or pipeline transitions), in-flight task creation must be safely completed before operator destruction.

**Current mechanism:** `discard_pending_tasks(query_id)` disposes of queued requests/callables. The runtime owner then waits for work leases before `reset(query_id)` releases creator state and lookahead hints. Other queries remain active. See [Query lifetime and retirement](query-lifecycle.md).

**Code path:** `src/creator/task_creator.cpp` — `discard_pending_tasks()` and `reset()`

### 3-Phase Sort Pipeline (PR #866)

**Motivation:** Sorting datasets larger than GPU memory requires distributed sorting with dynamic partition boundaries. SORT_SAMPLE and SORT_PARTITION are tightly coupled (the partition operator cuts by the range layout the sample operator writes), so colocating them in one pipeline eliminates an unnecessary repository hop and scheduling overhead.

**Mechanism:** ORDER_BY is split into 3 pipeline phases:
1. **ORDER_BY + SORT_KEY_SAMPLE**: Local sort of each batch, then key rows of it are kept for the boundaries
2. **SORT_SAMPLE + SORT_PARTITION**: Choose boundaries from the kept key rows, then range-partition — both run back-to-back in the same `gpu_pipeline_task`
3. **MERGE_SORT**: Multi-way merge of pre-sorted partitions via `cudf::merge_order_by()`

**Code path:**
- `src/planner/sirius_physical_plan_generator.cpp` — `wrap_order_by()` (plan-time sort chain insertion)
- `src/op/sirius_physical_sort_sample.cpp` — boundary computation
- `src/op/sirius_physical_sort_partition.cpp` — range partitioning
- `src/op/sirius_physical_merge_sort.cpp` — multi-way merge

**Config:** `max_sort_partition_bytes` (default: auto, 33% of GPU memory)

### SORT_SAMPLE Byte-Based Key-Row Sampling (PRs #876, #886)

**Motivation:** Multi-partition sorting samples batches to compute partition boundaries. A fixed sample batch count does not scale with variable batch sizes, single-batch task input contradicted the multi-batch sample the hint waited for, and concatenating + fully re-sorting the sample wasted work because upstream ORDER_BY already emits locally sorted batches. Scheduling boundary computation with a CAS election also let losing tasks waste GPU work.

**Mechanism:** SORT_KEY_SAMPLE runs after ORDER_BY in the same pipeline and keeps regularly spaced sort-key rows of every sorted batch in host memory (`sort_key_sample`), so the sample is not limited to the batches one task can load. SORT_SAMPLE reads that store. The boundary task starts once upstream finishes (the default, `sort_sample_bytes = 0`) or once a nonzero `sort_sample_bytes` of input was handed over. It takes one waiting batch, merges the kept key tables, and chooses boundaries from them. Each retained row represents the same stride of input rows, including when batches have different sizes; the stride doubles to keep at most about 1M rows and 256 MiB of keys. A batch shorter than the stride still keeps one row, so the sample is never empty for an input with rows. The range count uses measured input after upstream completion, otherwise the runtime byte projection when available, then planner cardinality. The larger of the byte and row limits sets the count, capped by sample rows. Boundary scheduling uses an explicit `NOT_DONE -> SCHEDULED -> DONE` state machine: `get_next_task_input_data()` claims the sample and moves to `SCHEDULED`, `get_next_task_hint()` returns `nullopt` while `SCHEDULED` so no duplicate boundary task is created, `execute()` moves to `DONE`, and OOM leaves the state at `SCHEDULED` for retry with the same input. After boundaries are computed the operator falls back to single-batch passthrough.

**Code path:** `src/op/sort_key_sample.cpp` — the kept key rows; `src/op/sirius_physical_sort_key_sample.cpp` — `execute()` keeps the key rows of each sorted batch; `src/op/sirius_physical_sort_sample.cpp` — `get_next_task_input_data()`, `get_next_task_hint()`, `execute()`; `src/planner/sirius_physical_plan_generator.cpp` — wiring `sort_sample_bytes` into SORT_SAMPLE

**Config:** `sort_sample_bytes` (default: 0, all input; in a distributed plan a sort whose rows are exchanged between workers and that is left at 0 takes one scan batch), settable via YAML and the `sort_sample_bytes` SET option

### Merge Pipeline Fusion (PR #1190)

**Motivation:** A `MERGE_GROUP_BY` / `MERGE_TOP_N` operator normally forms its own terminal pipeline whose only downstream is a streaming chain ending at the sink (typically `RESULT_COLLECTOR`). That standalone pipeline costs an extra task launch and a repository round-trip for no additional parallelism.

**Mechanism:** At plan time `mark_fusable_merge_pipelines()` walks parent pointers from each merge to the first downstream sink. When that path is unary and streaming and the sink accepts a fused input, the merge is marked to fuse. The merge's `build_pipelines()` override then adds itself as an intermediate operator to the downstream pipeline and recurses into its child (which still cuts the upstream boundary), instead of opening a new terminal pipeline. Total-input structural sinks (`ORDER_BY`, `TOP_N`, an outer `GROUP BY`) are fusable because they already buffer their full input. Excluded: join/CTE terminals, partition sinks, and `MERGE_AGGREGATE` (ungrouped aggregate).

**Code path:**
- `src/planner/sirius_physical_plan_generator.cpp` — `mark_fusable_merge_pipelines()`, `terminal_sink_supports_fusion()`
- `src/op/sirius_physical_grouped_aggregate_merge.cpp`, `src/op/sirius_physical_top_n.cpp` — `build_pipelines()` overrides
- `src/sirius_engine.cpp` — invokes marking after parent pointers are refreshed

**Policy:** Sirius applies eligible merge fusion automatically. See
[physical-plan-generation.md](physical-plan-generation.md) → Merge fusion for pipeline-shape
details.

### Task Creator Look-Ahead (PR #1174)

**Motivation:** With demand-driven (`active`) task creation, a drained task queue leaves GPU workers idle even when not-yet-activated scans could already be producing work.

**Mechanism:** The task creator retains a per-query `lookahead_queue` of candidate operators (built at query start from the plan's scan operators after the first, cleared on query drain/reset). When an engine-controlled policy selects the internal `request_type::lookahead` primitive and the task scheduler finds its task queue empty, `schedule_lookahead(device_hint)` emits one speculative request for the next not-yet-activated operator, warming scans up one task at a time. The manager loop creates a single task per look-ahead request rather than draining the source. See [task-creator.md](task-creator.md).

**Code path:** `src/creator/task_creator.cpp` — `schedule_lookahead()`; `src/pipeline/task_scheduler.cpp` — empty-queue trigger; `src/creator/config.hpp` — `request_type`

**Policy:** internal. The current shipped policy is active and demand-driven;
look-ahead is not a user-selectable YAML setting.

## Operator-Level Optimizations

### Multi-Literal LIKE SWAR Fast Path (PR #1610)

**Motivation:** cuDF's thread-per-row, byte-at-a-time LIKE matcher is load-instruction-bound on wide text columns. The TPC-H q13 predicate `%special%requests%` measured about 6x faster in the specialized kernel, reducing the query's LIKE work without changing SQL semantics.

**Mechanism:** Constant patterns of the form `%lit1%lit2%...%litN%` are classified and compiled once per query and pattern value, then shared immutably across task-local evaluators. The CUDA kernel scans aligned 64-bit words, uses SWAR digram masks to find candidates, and verifies complete literals in order. Unsupported pattern shapes and ineligible column layouts fall back to `cudf::strings::like`; NOT LIKE is fused into the output write.

**Code path:**
- `src/expression_evaluator/specializations/function.cpp` — query-cache lookup and dispatch
- `src/cuda/sirius_like_multiliteral.cu` — classifier, query-cache implementation, compiled descriptors, and SWAR kernel
- `src/expression_evaluator/like_multiliteral.hpp` — launcher and input contracts

**Config:** `like_swar_fastpath` (default: `true`, connection-local). The query snapshots this setting at engine initialization. Supported Sirius ingestion must supply valid UTF-8 for DuckDB VARCHAR/cuDF STRING input; the hot path treats that as a precondition and does not add a redundant validation scan.

### Adaptive Join BUILD_PROBE Mode (PR #423)

**Motivation:** For small build-side datasets, building the hash table once and probing many times is more efficient than the standard multi-partition Cartesian product approach.

**Mechanism:** `compute_hash_join_partition_strategy()` selects BUILD_PROBE mode when:
- `num_partitions <= num_gpus` (one hash table per partition, at most one partition per GPU; reduces to a single partition when `num_gpus == 1`)
- two independent per-GPU bounds hold: the estimated cuco hash-table bytes (measured build rows x 16 B; unavailable row counts decline admission including MARK) stay under `max_build_hash_table_bytes`, and the folded build payload that stays GPU-resident for the whole probe stream stays under `max_build_probe_resident_bytes`; the build must fold to a single batch per partition
- the join is not `RIGHT_SEMI`, `RIGHT_ANTI` (kept-build joins aside), `MIXED_JOIN` or full `OUTER`, nor a `RIGHT` join while `stream_right_joins` is off; a streamed RIGHT join is never broadcast (see [Operators](operators.md))

In BUILD_PROBE mode, each partition's first task builds a `cudf::hash_join` hash table and caches it; subsequent tasks for that partition only probe.

**Broadcast small build tables (multi-GPU):** when the build side is small (`< small_table_bytes`), the PARTITION operator replicates it to every GPU (one partition placed on each GPU, `_broadcast` flag) instead of funneling the build to one GPU, so every GPU builds its own hash table and probes locally. Build-only slots are discarded once the probe side finishes.

**Code path:** `src/op/sirius_physical_hash_join.cpp` — `compute_hash_join_partition_strategy()`, `get_partition_strategy()`; `src/op/sirius_physical_partition.cpp` — broadcast slot routing by the join's partition placement

**Config:** `max_build_hash_table_bytes` (estimated hash-table bytes; default: 8× the startup-resolved `hash_partition_bytes`) and `max_build_probe_resident_bytes` (folded resident build payload; default: 8× the derived batch size)

### COUNT DISTINCT Optimization (PR #414)

**Motivation:** Exact COUNT(DISTINCT) requires expensive deduplication.

**Mechanism:** Uses cuDF's `COLLECT_SET` aggregation for distinct value collection, with `MERGE_SETS` in the merge phase. For multi-column DISTINCT, synthesizes struct columns from multiple input columns.

**Code path:**
- `src/op/aggregate/gpu_aggregate_impl.cpp` — `local_grouped_agg()` COLLECT_SET handling

### Fused Dense Count Join (PR #1606)

**Motivation:** A `COUNT(col | *) GROUP BY key` over a preserved-side outer equi-join on the same key materializes the whole join result only to collapse it again. The count is a pure cardinality product, so the joined rows never have to exist.

**Mechanism:** `sirius_physical_dense_count_join` replaces the join-plus-aggregate fragment with two direct-address histograms over the preserved key domain: one holding each key's preserved-side multiplicity `P`, one holding its counted-side match count `M`. For a key with `V` matches whose COUNT argument is non-NULL, the emitted value is `P * max(M, 1)` for COUNT(*) and `P * V` for COUNT(col) — the rule `sirius::op::dense_count_semantics` states once for both strategies. Preserved-side NULL keys form a single group carrying the same formula at `M == 0`.

The dense path is taken only when `dense_count_layout::plan` succeeds — the domain must be non-empty and not the full 64-bit range, `2 * slots * slot_bytes` must fit `size_t`, and `slots` must fit `int64_t` — and the domain is then dense enough to be worth direct addressing: `total_bytes() <= min(max_bins_bytes, 4 x input bytes)`, `slots <= 8 x non-NULL preserved rows`, and `slots <= 2 x total input rows`. Every term is measured over the one partition a task holds, and the budget is not divided by the partition count: hash partitioning gives every task the full key domain, so tasks replicate a full-width histogram rather than splitting one — a domain worth direct addressing over the whole input is rejected once it would have to be replicated per partition. Otherwise the operator falls back to exact sparse aggregation (per-batch groupby, balanced partial merge, left join, multiply).

Slots are 32-bit unless either side has at least `UINT32_MAX` rows, in which case they widen to 64-bit. Narrow slots halve the per-key footprint and so double the key range admitted under the same `max_bins_bytes` budget.

**Why this is not a group-by strategy:** direct addressing needs the key domain of everything a task will accumulate before the first row lands, which is why both inputs take FULL barriers. Both inputs are also hash-partitioned on the join key, so equal keys — NULL keys included — land in one partition: each task sizes its histogram from its own partition's preserved min/max, and the per-task outputs concatenate with no merge step. `sirius_physical_dense_count_join::execute` asserts that co-location at runtime, rejecting a second partition that arrives carrying NULL preserved keys. `gpu_aggregate_impl::local_grouped_aggregate` sees one batch of one table and has no min/max at all to size a histogram against.

Two fast paths live inside the dense path. When every slot in the domain is occupied, the selected-group list is the identity permutation, so no gather map is built and the histogram reads stream instead of gathering; otherwise the map is sized from the exact group count, which a duplicate-heavy preserved side keeps far below both the domain and the row count. Below a 48 KiB shared-memory budget, and with at least eight rows per slot, accumulation privatizes the histogram per block to keep a low-cardinality domain off a handful of global atomic addresses.

**Code path:**
- `src/op/sirius_physical_dense_count_join.cpp` — strategy gate (`dense_admits`, `max_admitted_histogram_bytes`), sparse fallback
- `src/cuda/dense_count_join_impl.cu` — histogram accumulation and emit kernels
- `src/op/aggregate/dense_count_join_impl.hpp` — `dense_count_layout`, `dense_count_semantics`, `dense_count_bounds`, `dense_count_state`

**Config:** `enable_dense_count_join` (default: `true`, see [Configuration](configuration.md)); the histogram byte budget is engine-internal and not user-tunable. Operator entry: [Operators](operators.md).

### Counted Outer-Join Column as a Flag

**Motivation:** A column that a query only counts across an outer join (TPC-H Q13's `count(o_orderkey)`) crosses the exchange and the join at full width, although only whether it is NULL is read.

**Mechanism:** `narrow_outer_join_counts` runs on Sirius's copy of the optimized plan. Under an aggregate directly over a LEFT or RIGHT comparison join, it rewrites a plain `COUNT(col)` (no DISTINCT, FILTER or ORDER BY) whose column comes from the NULL-extended side, is wider than one byte, and is read nowhere else in the join or the aggregate. A projection below the join replaces `col` with the BOOLEAN `CASE WHEN col IS NOT NULL THEN TRUE END`, which is NULL exactly where `col` is, and the aggregate counts that flag. The plan a CPU fallback runs is not touched.

**Code path:** `src/transparent/narrow_outer_join_counts.cpp`, called from `sirius_optimizer_hook`

**Config:** none; the pass always runs.

### Subquery Aggregates from the Delim CTE's Rows

**Motivation:** DuckDB decorrelates `l_quantity < (SELECT avg(l_quantity) FROM lineitem WHERE l_partkey = p_partkey)` (TPC-H q17) and q2's `MIN(ps_supplycost)` over the EUROPE suppliers into a delim CTE of the outer rows `O` and an aggregate whose input `I` joins the outer rows' distinct keys back to a fresh scan of the subquery's tables. When the outer rows already hold every subquery row for their key, that second scan, and the join against the keys, are redundant.

**Mechanism:** a logical rewrite on the transparent path's copy of DuckDB's optimized plan, before Sirius plans it. DuckDB has made `O` a CTE and restricts `I` by a SEMI join against `SELECT DISTINCT key FROM CTE_SCAN`; the aggregate's input becomes a scan of that CTE instead, grouped by the key. The aggregate keeps its table indexes, so nothing above it changes.

**When it applies:** both sides are flattened into a product of leaves filtered by the conjunction of their predicates. `I` must be the subquery's rows `S` restricted by one `S.a = key` equality, and `O` must be `S' x P` where every leaf of `S` maps to exactly one scan of the same table view (or of the same CTE) in `S'`, the predicates over `S'` alone are exactly `S`'s, and every predicate across `S'` and `P` reads `S'` only through `a`. The join key must be `a` or a column of `P` equated with it. Then the outer rows with key `k` are `S`'s rows with `a = k`, each repeated the same number of times, which leaves MIN and MAX unchanged, and AVG too when its input is an INTEGER, a BIGINT, or a DECIMAL of width 5 to 18 (a DOUBLE sum depends on the order rows are added in). Repetition also scales AVG's sum: DuckDB sums those inputs in 128 bits, which no row count can overflow, while SMALLINT and DECIMAL(1-4) sum in 64 bits and HUGEINT and DECIMAL(19-38) in 128 bits, either of which can overflow on repeated rows where the original aggregate does not. A `key IS NOT NULL` filter replaces the subquery's `=` when no join already rejects NULL keys. An outer-row scan may carry no optional filter (a filter DuckDB adds only to prune, TRUE for every row its query branch needs) that its subquery scan lacks: it may have removed rows the subquery needs. One only the subquery's scan carries is harmless. Anything else declines: SUM, COUNT, DISTINCT or filtered aggregates, extra filters on either side, correlation on another column, an aggregate argument the outer rows do not output, or more than one correlation key column.

**Code path:**
- `src/planner/sirius_plan_delim_aggregate_reuse.cpp` — matcher (`match_aggregate`) and the rewrite
- `src/transparent/sirius_optimizer_extension.cpp` — runs it on the captured plan copy, planning without it if it throws
- `src/transparent/read_view_registry.cpp` — read-view validation accepts a plan that reads an identical view fewer times

**Config:** `enable_delim_aggregate_reuse` (default: `true`, see [Configuration](configuration.md)).

### Equal Joins Computed Once

**Motivation:** TPC-H q11's `HAVING` threshold, `sum(ps_supplycost * ps_availqty) * fraction`, sums the same `partsupp ⋈ supplier ⋈ nation` join that its `GROUP BY` reads. DuckDB's common-subplan optimizer shares such a join over native tables, but not over Parquet scans, so the plan Sirius receives computes the join twice.

**Mechanism:** `share_equal_joins` runs on the transparent path's copy of DuckDB's optimized plan (`sirius_optimizer_hook`), before column bindings are resolved. It runs last, after subquery aggregate reuse and partial aggregate pushdown. Its pass first converts any remaining eligible MARK joins to SEMI or ANTI joins. A region that pushdown rewrote has an aggregate among its leaves, which the sharing declines. If it throws, the plan is copied again without it. Plans that do not pass the hook (`gpu_execution(...)`, external plan fragments, SQL re-planned after a fallback) are not rewritten. Under an operator with two children (SLOT), it looks below each child, through operators with one child, for the first operator with any other number of children (the join region A or B):

```
SLOT                                   CTE c
 ├─ ...single-child operators... ─ A    ├─ A                                (the definition)
 └─ ...single-child operators... ─ B    └─ SLOT
                                            ├─ ...single-child operators... ─ CTE_SCAN c
                                            └─ ...single-child operators... ─ PROJECTION
                                                                              └─ CTE_SCAN c
```

The region that outputs every column of the other becomes the definition of a new materialized CTE around SLOT, and a read of the CTE takes its place. The other region is replaced by a read of the CTE under a projection that rebuilds its output columns in their order, so every operator above it, positional projection maps included, reads what it read before. In q11 SLOT is the join on `sum(...) > (subquery)`, the `GROUP BY` side is kept, and the subquery's side reads two of its three columns. Each removed scan reads the same view as a scan the plan keeps, which read-view validation accepts as a plan that reads an identical view fewer times.

**When it applies:**
- SLOT has two children and is not a CTE, a recursive CTE (whose parts are not searched), a delim join, or a positional join.
- Each region is an inner join or a cross product of at least two scans, under inner joins, cross products, filters and projections only. Each scan's pushed-down filters count as predicates, except DuckDB's optional filters (such as a sparse `OR`/`IN` filter or a Top-N's dynamic filter), which it adds only to prune: an optional filter is TRUE for every row its query branch needs, so it may remove other rows. They are not compared. In the shared CTE definition, each scan keeps only the optional filters that the paired scan of the removed region also has, so a dynamic filter on one side only, or different ones on the two sides, are removed. A scan that DuckDB samples (`TABLESAMPLE`) is not a repeatable read (`flat::same_source`), so it declines.
- The two regions hold the same rows (`flat::same_relation` in `src/planner/sirius_plan_flat_tree.cpp`): each scan of one reads the same view of the same source (`capture_bound_read_view`, selector included) as exactly one scan of the other, so a region that reads one table twice declines. Their `=` predicates between two columns put the same columns into the same equality classes, whichever equalities state them (`a = b AND b = c` matches `a = c AND b = a`), and their other predicates are the same, each matched once. A volatile predicate or column declines, and so does one that reads a floating-point zero constant other than as an operand of a comparison, since DuckDB's expression equality holds `-0.0` equal to `0.0`.
- No predicate or column of either region can throw (`Expression::CanThrow`, such as a cast or a division). The shared definition evaluates each expression where the kept region did, while the removed region may have evaluated it at another point relative to a join that removes rows, such as after it, where a row that makes it throw never reaches it. DuckDB's projection pullup keeps such projections in place for the same reason.
- The kept region and every leaf scan in it have cardinality estimates, and the kept region's estimated cardinality does not exceed its largest leaf scan's estimated cardinality (`estimated_cardinality <= max_leaf_scan_cardinality`), rejecting multi-row cross products and many-to-many blowups.
- One region outputs every column of the other, the same value of the same type, and at least one column.

**Limits:**
- Pairs only: three equal joins under nested operators share one pair.
- Regions read scans only; a region over a CTE read, an aggregate or an outer join declines. Over native tables DuckDB has usually shared the join already, as a CTE the rule then sees as such a read.
- A COUNT over an outer join whose input holds a shared CTE read no longer becomes a fused dense count join (`DENSE_COUNT_JOIN`), which rejects inputs containing a CTE (`can_feed_dense_count_join` in `src/planner/sirius_plan_aggregate.cpp`).
- A column of the removed region must be output by the kept one as the same column: a removed `s_suppkey` is not served by a kept `ps_suppkey`, although the join makes them equal.
- The CTE holds the whole join output until both readers have read it, where the two joins streamed before. Memory pressure on it is handled by the downgrade executor like any other materialized CTE.
- New table indexes are allocated from the statement's `Binder` (`binder.GenerateTableIndex()`), strictly above every index already bound in the plan (including any pre-optimizer CTE reads recorded in `delim_cte_proofs`) and leaving the binder past them for subsequent passes. The reads have no proven role, so no runtime filter is pushed through them into the shared definition.

**Code path:**
- `src/planner/equal_join_sharing.cpp` — matching (`region_root`, `region_at`, `match`) and the edit (`apply`)
- `src/planner/sirius_plan_flat_tree.cpp` — `same_relation`, `remap_leaves`, `can_throw`
- `src/transparent/sirius_optimizer_extension.cpp` — calls it in `sirius_optimizer_hook`; `transparent_execution_stats::equal_join_shares` counts the pairs

**Config:** `enable_equal_join_sharing` (default `true`, see [Configuration](configuration.md)).

### Equal Aggregates Computed Once

**Motivation:** TPC-DS q65 writes one `GROUP BY` subquery over `store_sales` twice, and q44 writes two of them twice. DuckDB's common-subplan optimizer shares them over its own tables, but skips Parquet scans: their bind data cannot be cached for a prepared statement, and the optimizer takes that for "cannot be serialized".

**Mechanism:** `share_equal_aggregates` runs just before `share_equal_joins`, in the same step and with the same edit: one aggregate becomes the definition of a materialized CTE, and every place reads the CTE. Reading the aggregate's result is cheaper than reading the join below it, so it comes first. In contrast to the joins, the equal aggregates can stand anywhere below a common operator with two children, and there can be more than two.

**When it applies:**
- The aggregates read scans only, under inner joins, cross products, filters and projections, and their inputs hold the same rows (`flat::same_relation`, with the rules above for optional filters and for expressions that can throw).
- They group by the same values, in any order, without grouping sets. The one that computes the most becomes the definition. Each of the others may compute a subset of it.
- No recursive CTE, delim join, positional join or UNION is above them, and no other CTE is between them and their common operator, which cannot be a CTE itself. Below a UNION, a hash join that probes a CTE read can miss its last tasks and hang, whoever wrote the CTE.
- The readers together need at least 1.5 times the aggregate's rows (`needed_share`, from the estimated rows of the equality joins above each reader). A join's runtime filter goes through an aggregate into its scan, but not through a CTE read. Two readers that each join with a few keys read a few row groups each on their own, and the whole table when they share it.

**Limits:**
- When two pairs of joins could be shared, but one aggregate above them is equal, only that aggregate is shared.
- As for shared joins, a COUNT over an outer join of such reads is no longer fused into a `DENSE_COUNT_JOIN`.

**Code path:** `src/planner/equal_join_sharing.cpp`. `transparent_execution_stats::equal_join_shares` counts the removed aggregates too.

**Config:** `enable_equal_join_sharing`, as for the joins.

### Correlated EXISTS MIN/MAX Rewrite

**Motivation:** `[NOT] EXISTS (... WHERE t.k = outer.k AND t.x <> outer.x)` ("another row with the same key and a different value") decorrelates into a join of the outer rows and `t` on `=` with `<>` as a residual, which emits every same-key pair. TPC-H q21 has an `EXISTS` and a `NOT EXISTS` of this form over `lineitem`, so it also scans `lineitem` three times.

**Mechanism:** `rewrite_correlated_inequality_exists` runs on the transparent path's copy of DuckDB's optimized plan (`sirius_optimizer_hook`), before column bindings are resolved, so a replacement only has to emit the same bindings as the nodes it replaces. If it throws, the plan is copied again without it. It matches each subquery in the shape DuckDB produces:

```
[RIGHT_]SEMI/ANTI JOIN(outer rows, T) on  t.k = outer.k  AND  t.x <> outer.x
```

Either comparison may be null-safe (`IS NOT DISTINCT FROM` for the key, `IS DISTINCT FROM` for the value). Two or more matched joins nested through their outer rows whose scans read the same source (`capture_bound_read_view`) on the same base key column are replaced together, with one scan of `T`:

```
CTE rows = outer rows
 └─ FILTER   EXISTS:     mn <> rows.x OR mx <> rows.x    (per subquery; projection map: the original columns)
             NOT EXISTS: (that) IS NULL OR NOT (that)
     └─ LEFT JOIN on rows.k IS NOT DISTINCT FROM a.k
         ├─ CTE_SCAN rows
         └─ a = AGGREGATE(GROUP BY k: MIN(x), MAX(x) FILTER (WHERE <its filters>) per subquery)
              ← SEMI JOIN(T, SELECT DISTINCT k FROM CTE_SCAN rows) on t.k = k
```

This is the shape DuckDB itself gives a correlated scalar aggregate. Columns that operators above read from the outer rows are read from the CTE scan instead.

`EXISTS ... t.x <> outer.x` holds exactly when `MIN(t.x) <> outer.x OR MAX(t.x) <> outer.x` over the rows with that key, with NULL comparisons never counting as different. For `IS DISTINCT FROM` the aggregate also records whether a NULL `t.x` was seen. For NOT EXISTS the filter keeps rows with no group and rows whose comparison is unknown. When some subqueries compare keys null-safely and others with `=`, the latter skip the NULL-key group through an `IS NOT NULL` predicate. A lone subquery is left alone: replacing its join with a `GROUP BY` over the same rows is rarely faster.

SEMI/ANTI joins over a table pinned in GPU memory, with every column they read, are left unmerged unless they are estimated not to fit on the GPU. Each such join scans its subquery's table and hashes its rows. That beats the merged aggregate only when the scans are cheap and the rows fit: q21 at SF1000 on a GB300 runs in 0.475 s unmerged against 0.531 s merged with `lineitem` pinned in GPU memory, but 8.2 s against 6.5 s without the pin. On a 32 GB RTX 4500 reading from S3, merging wins at SF1000 (10.7 s against 11.7 s) and at SF3000, where the unmerged joins spill (271 s against 54 s). The size estimate is the largest subquery scan's base-table row count times its key and value widths, since DuckDB's estimates of the subqueries' filters can be several times too low. The budget is the smallest GPU's downgrade threshold (`downgrade_trigger_fraction` of its capacity).

Because the merged plan reads one view fewer times than the original, `compare_read_views` (`src/transparent/read_view_registry.cpp`) accepts a candidate that reads an identical view fewer times, while still rejecting one that reads a new view, reads a view more often, or drops the only scan of a view.

**Limits:**
- Exactly one key and one value correlation, on an `INTEGER`/`BIGINT` key. The value must be an integer, fixed-point, temporal or duration type.
- Plans where DuckDB keeps the subquery as a MARK join over a CTE scan (filtered or nullable subqueries) are not matched.

**Code path:** `src/planner/sirius_plan_exists_rewrite.cpp`, called from `src/transparent/sirius_optimizer_extension.cpp`

**Config:** `enable_exists_minmax_rewrite` (default `true`, see [Configuration](configuration.md)).

### Self-Join Below a SEMI or ANTI Join → MIN/MAX per Key

**Motivation:** `outer.k IN (SELECT a.k FROM t a, t b WHERE a.k = b.k AND a.x <> b.x)` asks which keys have two different values. The self-join answers with one row per pair of rows. TPC-DS q95 asks this twice over `web_sales`, where an order has 12 rows.

**Mechanism:** The subquery side of a SEMI or ANTI join only decides whether a match is there, so repeated rows do not count. `rewrite_self_joins_below_semi_joins` flattens that side into its scans and predicates (`flat::flatten`), and replaces one of the two scans with

```
PROJECTION k
 └─ FILTER min(x) <> max(x) AND k IS NOT NULL
     └─ AGGREGATE(GROUP BY k: MIN(x), MAX(x))
         └─ SCAN t
```

The other scan and its join go away. The keys are the same: `=` never matches a NULL key, `<>` never matches a NULL value, and `MIN` and `MAX` skip NULLs. Further tables can be joined on the key in the same subquery.

A SEMI join in place of the self-join is not an alternative: on one GB200 node it made q95 slower, from 40 s to 318 s at SF30000. The aggregate took 7 s.

DuckDB has the same rewrite (`self_join_aggregate`), which runs first. It applies to DuckDB tables, but not to Parquet: its Parquet scan has neither `is_repeatable` nor a comparison of its bind data. Sirius compares scans with `flat::same_source`.

**Limits:**
- Exactly one `=` key, `INTEGER` or `BIGINT`, and one `<>` between the same column of both scans. The value types are those of the rewrite above.
- Nothing else may read either scan, except its key: a filter on another column of one scan keeps the self-join.

**Code path:** `src/planner/sirius_plan_exists_rewrite.cpp`, called from `src/transparent/sirius_optimizer_extension.cpp`

**Config:** `enable_exists_minmax_rewrite`, as for the rewrite above.

### Partial Aggregate Below a Payload Join

**Motivation:** TPC-H q10 sums `lineitem ⋈ orders` revenue and groups by seven keys, four of them `customer` strings. The join with `customer` repeats those strings for every matching lineitem row (0.7 GB becomes 9.7 GB at SF500), and every operator up to the group-by carries them. Summing each customer's rows first lets the join bring in each customer's strings once.

**Mechanism:** `push_partial_aggregates_below_joins` runs on the transparent path's copy of DuckDB's optimized plan (`sirius_optimizer_hook`), after the subquery rewrites. For an aggregate over joins whose arguments all come from one subtree `S`:

```
AGGREGATE(groups; sum(x))                 AGGREGATE(groups; sum(partial))
 └─ JOIN ... (adds group-by strings)       └─ JOIN ...
     └─ S                                       └─ AGGREGATE(columns of S read above it; sum(x))
                                                    └─ S
```

`S` is the argument side of the lowest join whose other side supplies a variable-width column the aggregate groups by. The new aggregate groups by every column of `S` that the joins above it or the original aggregate's groups read. Rows of `S` that agree on those columns pair with the same rows of every join above, so combining them first changes no result, whether or not any join key is unique. The original aggregate keeps its table indexes and output types, so nothing above it changes. The joins' projection maps are rebuilt for the new columns, and the rewritten subtree is checked with DuckDB's `ColumnBindingResolver` before it is kept.

DuckDB's own `PARTIAL_AGGREGATE_PUSHDOWN` optimizer stays disabled (`unsupported_optimizers.hpp`). It carries aggregate states through `combine` and `finalize`, which the GPU cannot run, and it only considers the join directly under the aggregate, which in q10 is `nation`.

**Measured** (TPC-H SF500 Parquet, one RTX PRO 6000, warm): q10's `customer` join outputs 21.0 M rows (3.8 GB) instead of 57.4 M (10.4 GB). The query runs in 0.30 s instead of 0.39 s with its columns pinned on the GPU, and in 1.52 s instead of 1.64 s unpinned. The TPC-Havoc Q18 variants that filter a per-order total with `HAVING` go from about 14.7 s to 10.3 s unpinned.

**When it applies:**
- Aggregates are `SUM` (or `sum_no_overflow`) over an integer of up to 64 bits (TINYINT to BIGINT), a DECIMAL of up to 18 digits, a FLOAT or a DOUBLE, `MIN` or `MAX`, without DISTINCT, FILTER or ORDER BY. DuckDB sums such an integer into a HUGEINT and such a DECIMAL into a DECIMAL(38), and a sum of such sums is the same total in the same type. A `SUM` over a HUGEINT or a wider DECIMAL is left alone (`sum:hugeint`, `sum:decimal128`): the GPU refuses such a sum when a batch's row count times its largest value could pass 128 bits, and below the join the batch holds rows the join would have removed, so one huge value on a key that matches nothing would send the query to the CPU. COUNT and AVG would need a cast above the aggregate.
- A floating-point `SUM` depends on the order of addition, which the GPU does not fix: the same query's sum already differs from one run to the next, in its last digits and by more where large values cancel or a running sum overflows. Adding per key first is one more order over the same values, since each group of the aggregate takes its rows from a single key (the condition on the keys below). A filter on such a sum, such as `HAVING sum(x) = 0`, can keep different groups for the same reason it can between two runs.
- Arguments read only `S`, are not volatile, and can throw only through `+`, `-` and `*`, which may sit under `CASE`, `AND`, `OR` and functions that cannot fail themselves, such as comparisons. They now run on rows a join above might have removed. Arithmetic can still overflow on such a row. Accepting it is Sirius's own rule: DuckDB's pushdown declines an argument that can throw unless column statistics prove it cannot.
- Only comparison joins that keep `S`'s matching rows lie between the aggregate and `S`: INNER joins, and LEFT or RIGHT joins on whose kept side `S` is. A join that pads `S` with NULLs, or a FULL join, declines. Projections directly under the aggregate are inlined.
- The new group keys are fixed-width, fewer than the aggregate's own, and at most one more than the join's keys.
- The columns the aggregate groups by fix the value of every key of the new aggregate. A key it groups by is fixed. So is a column that an inner join on the way up equates with a fixed column, as q10 groups by `c_custkey`, and so on from one equality to the next. So is every column of a joined table once a fixed column of that table is proven unique in it (by its pinned copy, or as a native table's PRIMARY KEY), where the join's other side is that table's scan under filters and projections: TPC-DS q4, q11 and q74 group by `c_customer_id`, one id is one customer row and so one `c_customer_sk`, which the join equates with the key `ss_customer_sk`. The aggregate then builds a group per key anyway, over wide columns, and the new aggregate spares it rows. An aggregate that groups more coarsely, such as a total per brand, is cheap as it is: a group per key below it pays only when keys repeat often, and costs up to 77% more time when they do not. A column of `S` that a join further up reads is a key as well: a join on the order key above would have the new aggregate group by every order. An outer join's equality does not count: it leaves the other side's column NULL for every key without a match, so an aggregate that groups by that column folds all of those keys into one group.
- Failing that, the scan statistics show that the keys repeat: `S`'s row estimate divided by the most groups its keys can form is at least 8. On TPC-H SF500 the rewrite measured 22% slower on unpinned data at 4 rows per key, and from 10 rows per key between 8% slower and 91% faster, most where the aggregate above groups nearly as finely as the keys. The most values a key can hold comes from the scan it is read from: for a native table the distinct count DuckDB keeps for the column, for a Parquet scan the range `max - min + 1` of an integer, DATE or DECIMAL of up to 18 digits across its footers, and never more than the rows that scan is estimated to return. A key that an equality filter leaves one value counts once, and several keys multiply. A key the statistics do not limit shows nothing, and the aggregate is left alone (`keys:not-grouped`): a string in Parquet, integers spread over a range wider than the rows, or any column of a Parquet scan whose footers the planner did not read, because the scan is over `parquet_footer_statistics_max_remote_reads` or `parquet_footer_statistics_max_local_reads` or because `parquet_footer_statistics` is off. So is a floating-point `SUM` whatever the statistics show: where several keys share a group above, each key's sum can overflow where the sum of them all would not.
- No key is proven to hold each value once (`keys:unique`): a column that the pinned copy of `S`'s Parquet files found distinct (`pin_table_prove_unique_keys`), or a native table's PRIMARY KEY, where `S` is that scan under filters and projections. Grouped by such a key the new aggregate would have a group for every row and combine nothing, whatever the aggregate above groups by.
- Every other side of an inner join on the way up consists of scans estimated to keep at least 70% of their unfiltered rows, joined to each other. A join against a filtered side discards rows, and aggregating them first would be wasted. An outer join that keeps `S`'s rows discards none, so its other side is not judged. This leaves alone q10 when `lineitem` is joined last, and TPC-H q18, whose other side is restricted by its `IN` subquery.
- A join that computes its key from a column of `S` (`1 / x`, a cast) does so only from integer, DECIMAL, BOOLEAN, DATE, TIME, TIMESTAMP or UUID columns. Values of other types can group together and still differ: `0.0` and `-0.0` are one group, but `1 / x` sends them to opposite infinities. A bare column of any fixed-width type is fine.
- `S` is not already grouped.

**When it does not apply:** an aggregate over a join that is left alone logs why at debug level, as `Not aggregating below a join that adds group-by payload: <reasons>`. The reasons are fixed names such as `aggregate:count_star`, `keys:not-grouped`, `keys:too-many-extra` or `other-side:filtered`, and every independent one is listed, so the line tells which of the conditions above would all have to be lifted for that aggregate. The smallest share of its rows a joined scan is estimated to keep is appended when it is known, and so is the number of rows per key the statistics show, at least. TPC-DS q4, q11 and q74 group by `c_customer_id`, which is unique per customer but is not the join key. With their columns pinned the pin proves that, and they are rewritten: at SF100, warm, q4 runs in 0.30 s instead of 0.45 s, q11 in 0.17 s instead of 0.27 s and q74 in 0.16 s instead of 0.20 s. Read from Parquet without a pin nothing proves it, and they are left alone (`keys:not-grouped`): their two keys, customer and year, can form more groups than there are rows, so the statistics show nothing either.

**Code path:** `src/planner/sirius_plan_partial_aggregate_pushdown.cpp`, called from `src/transparent/sirius_optimizer_extension.cpp`, which plans without it if it throws.

**Config:** `enable_partial_aggregate_below_join` (default `true`, see [Configuration](configuration.md)). The 70% share, the one extra key and the 8 rows per key are the test-only settings `partial_aggregate_min_kept_share`, `partial_aggregate_max_extra_keys` and `partial_aggregate_min_rows_per_key`.

### Scalar Aggregates Merged into One Scan

**Motivation:** Each scalar subquery reads its table again. TPC-DS q9 has 15 of them over `store_sales`, q88 has eight over the same join, and q28 has six. DuckDB shares equal subqueries only, not on Parquet, and these differ in their conditions.

**Mechanism:** An aggregate without `GROUP BY` returns one row whatever it reads, so DuckDB's binder puts such subqueries side by side under cross products. `merge_scalar_aggregates` runs in the pre-optimizer hook. It flattens the input of each such aggregate into scans and predicates (`flat::flatten`), groups the aggregates whose scans read the same rows (`flat::match_leaves`), and replaces a group by one aggregate:

```
PROJECTION (every column of the old cross product, in its old place)
 └─ AGGREGATE avg(x) FILTER (WHERE q <= 20), avg(y) FILTER (WHERE q > 20)
     └─ FILTER <shared conditions> AND (q <= 20 OR q > 20)
         └─ CROSS_PRODUCT of the scans
```

DuckDB's optimizer then pushes the filters into the scans, orders the joins, and removes duplicate aggregates. The conditions that a group shares stay below the aggregate. The others become `FILTER` clauses.

A row that no aggregate selects is skipped with one `OR` per column, built from the conditions that read only that column. It may keep rows that no aggregate selects, which the `FILTER` clauses then drop. The exact filter, the `OR` of all the aggregates' conditions, cost more than it saved: with it q28 took 30 s instead of 18 s at SF30000 on one GB200 node.

**Limits:** The aggregates stay apart unless
- every scan is a plain scan, read once by each aggregate, and all their join conditions are shared;
- their other conditions restrict the same columns, each with a condition on that column alone. With conditions on different columns, the merged scan could skip no row group for either;
- no condition or aggregate argument can throw, since the merged aggregate evaluates it on rows that only another aggregate selects;
- the GPU can evaluate the conditions that are not shared (`runs_on_gpu`), and compute the aggregates with a `FILTER` (`supports_aggregate_filter`), of which they have none yet.

If the GPU cannot run the merged plan, the query is planned again without the merge.

**Code path:** `src/planner/scalar_aggregate_merge.cpp`, called from `src/transparent/sirius_optimizer_extension.cpp` (`sirius_pre_optimizer_hook`)

### Aggregates from the Partial Results of Another One

**Motivation:** Two aggregates can read the same join where only one of them restricts it further. TPC-DS q61 sums a month's jewelry sales, all of them and those with a promotion. q70 ranks the states by their sales, and sums the sales of the best states per county. Each reads `store_sales` twice.

**Mechanism:** `share_contained_aggregates` runs in the pre-optimizer hook, after the merge of scalar aggregates. It flattens the input of each aggregate into scans, predicates and `IN` subqueries (MARK joins). When the scans and predicates of one, `R`, are all among those of the other, it computes `R` once, grouped by the columns `k` that anything above it reads:

```
CTE c = AGGREGATE(GROUP BY k: sum(x)) ── R
 ├─ AGGREGATE sum(c.x) ── c
 └─ AGGREGATE sum(c.x) ── the other tables, conditions and IN subqueries, over c
```

Rows of `R` that agree on `k` meet the same rows, conditions and subquery results above it, so adding them up first changes nothing. In q70 the restricted aggregate's `IN` subquery contains the other aggregate, and both read `c`. DuckDB's optimizer then plans the joins on both sides of the CTE.

On one GB200 node at SF10000, q61 went from 11.4 s to 6.1 s and q70 from 6.7 s to 3.1 s in hand-written form. Whether `c` holds q70's sums per store or per state and county made no difference. Summing per store first, but in two separate scans, gained 0.7 s only.

**Limits:** Aggregates stay apart unless
- they are `SUM` over decimals that can be summed in two steps (`sum_blocker`), `MIN` or `MAX`, and read columns of `R` only, and the one over `R` has a `SUM`: `MIN` and `MAX` of a whole table may need no scan. Partial sums of integers are HUGEINTs, which the GPU cannot hold in the empty table that DuckDB puts in place of a read it proves empty;
- `k` can form at most one group per 1000 rows of the largest table, by the row counts and value ranges in the Parquet footers. Other tables have no such bound here;
- each table of `R` matches exactly one table of the other aggregate, and no predicate, group or argument can throw;
- no filter or join above a grouped one, or above an aggregate of its groups, could be pushed below it (`may_be_filtered_by_group`), which would let it read less on its own;
- neither is below a recursive CTE, a delim join or a UNION, and no other CTE lies between them.

**Code path:** `src/planner/contained_aggregate_sharing.cpp`, called from `src/transparent/sirius_optimizer_extension.cpp` (`sirius_pre_optimizer_hook`). It shares `src/planner/early_plan_rewrite.cpp` with the merge of scalar aggregates.

### Subquery Aggregate Reuse

**Motivation:** TPC-H q18 sums `l_quantity` per order twice. Its `IN` subquery groups all of `lineitem` by `l_orderkey` to keep the orders whose total exceeds 300, and the outer query then joins all of `lineitem` again, the largest table, only to recompute that same total for the few orders the subquery kept.

**Mechanism:** `reuse_subquery_aggregates` runs in `sirius_optimizer_hook` on Sirius's copy of DuckDB's optimized plan. The hook converts eligible MARK joins before reuse, then runs partial aggregate pushdown and finally `share_equal_joins`. Reuse verifies bindings in the rewritten plan before returning it. If verification or the rewrite throws, the hook retries from a fresh copy with the pass disabled. The rewrite turns the subquery's SEMI (or RIGHT_SEMI) join into an INNER join that carries the subquery's per-key partial aggregates up, removes the outer join with `L`, and combines the carried partials:

```
AGGREGATE(groups; f(l.c))                 AGGREGATE(groups; combine(p))
 └─ ... (projections, filters, joins)      └─ ... (the same, reading o for l.k)
     └─ JOIN l.k = o                            └─ ... (the same INNER joins, filters, projections)
         ├─ L                                       └─ JOIN o = x (was SEMI)
         └─ ... (INNER joins, filters,                  ├─ ...
             projections)                               └─ ... carrying p = partial f(c)
             └─ SEMI JOIN on o and x                        └─ AGGREGATE(x = k; partial f(c))
                 ├─ ...                                         └─ T
                 └─ ...
                     └─ AGGREGATE(x = k; partial f(c))
                         └─ T
```

The subquery's keys are unique, so the INNER join emits each surviving probe row once. Its subquery-side projection map emits only the carried partials, pruning unused subquery keys and `HAVING`-only aggregates. Every operator above it up to the outer aggregate passes the carried partials on: projections get references to them, and filters and joins get them added to their projection maps. Partials the subquery lacks are appended when their arguments contain no casts and cannot throw. A projection above the outer aggregate converts sums of partial counts to COUNT results. Each rewrite is decided completely before the plan changes. DuckDB's own plan, which a CPU fallback runs, keeps both reads; the removed `L` reads the same views as `T`, which the plan still reads, and read-view validation accepts a plan that reads an identical view fewer times.

**When it applies:**
- The outer join `J` is an INNER join whose conditions are all `=` between plain columns of one type: keys of one side `L` and probe keys of the other side. Only projections, filters, INNER joins and cross products lie between the outer aggregate (one grouping set, no grouping functions) and `J`.
- The other side reaches, through INNER comparison joins, filters and projections that pass the probe keys on, a SEMI or RIGHT_SEMI join with one `=` or `IS NOT DISTINCT FROM` condition per probe key. If any condition is null-safe, the path to that join must be free of volatile or fallible expressions so that rejecting NULL keys earlier preserves their evaluation. The subquery side is, through projections that pass the keys on and filters, an aggregate grouped by exactly those keys, over an input `T`.
- `L` and `T` hold the same rows (`flat::same_relation`): any trees of inner joins, filters and projections over unsampled scans of the same views, with the same predicates. The rewrite declines if a projection or predicate in `L` can throw. DuckDB's optional scan filters are left out when proving sameness and intersected onto `T`'s scans (`flat::intersect_optional_filters`) so each scan in `T` keeps only optional filter terms that also appear on the paired scan of `L`. The subquery's groups are `L`'s keys over those rows.
- Nothing between the outer aggregate and `J`, nor the outer groups, reads `L` other than through its keys, and nothing there is volatile. Where something reads a key, the probe key replaces it, which requires a type whose `=` implies identical values (not floating point, intervals, times with a time zone or collated text). Projection slots that supply other columns of `L` to the replaced aggregates become NULL. The rewrite declines if any of those slots can throw.
- Every outer aggregate, without DISTINCT, FILTER or ORDER BY, reads only `L` and is one of: `SUM` (or `sum_no_overflow`) of a type `sum_blocker(..., sum_grouping::MULTIPLE_KEYS_PER_GROUP)` accepts (exact integer and `<= 64`-bit decimal types, rejecting floating point), combined by a SUM of the same result type; `COUNT` and `COUNT(*)`, combined as a BIGINT sum of partial counts (0 without groups and rows); `MIN` and `MAX` of any type. A missing partial is appended only when `T` emits every column it reads and its bound argument contains no casts and cannot throw. This avoids evaluating a potentially failing GPU cast before `HAVING` can discard its group, including under `TRY_CAST`. Existing partials can be reused because the subquery already evaluates their arguments.
- A row with probe key `o` joined every row of `L` with that key, and `T` holds the same rows, so the subquery's partials for `o` cover exactly what the outer aggregate took from those joined rows. A row passed the SEMI join only if that group exists. The removed inner join used `=` on every probe key, so the replacement join also uses `=` to exclude NULL keys, even when the original SEMI join matched them.
- Declines: multiple grouping sets or grouping functions on either aggregate, `EXPORT_STATE`, a native `AVG`, other aggregates, floating-point or wide sums, operators other than those above on either path, a subquery grouped by other columns than the keys, inputs that differ in source, files, predicates or sampling, `L` columns other than keys read above `J`, keys whose equality is not identity read above `J`, and missing partials that read columns `T` does not emit or whose arguments contain a cast or can throw. When DuckDB has already lowered `AVG` to a division over `SUM` and `COUNT`, the rewrite can reuse those aggregates.

**Code path:** `src/planner/subquery_aggregate_reuse.cpp`, called from `src/transparent/sirius_optimizer_extension.cpp` (`sirius_optimizer_hook`); `transparent_execution_stats::subquery_aggregate_reuses` counts the reused subqueries.

**Config:** `enable_subquery_aggregate_reuse` (default `true`, see [Configuration](configuration.md)).

### Subquery Keys Carried Across an Equality

**Motivation:** under `delim_join_as_cte = true`, DuckDB restricts a decorrelated subquery to the outer rows' distinct keys with a SEMI join on the column the correlation names. In TPC-Havoc Q05_V01 that column is `s_nationkey`, and the subquery also says `c_nationkey = s_nationkey`. DuckDB's filter combiner derives `c_nationkey = key` only when the keys are a relation in a filter over cross products, which is their form with `delim_join_as_cte = false`; a SEMI join's condition is outside its reach. So `customer` gets no restriction, join ordering puts it last, and `customer`, `orders` and `lineitem` are read for every nation instead of the outer rows' five.

**Mechanism:** `carry_subquery_keys_across_equalities` runs in the pre-optimize hook, on DuckDB's own plan, so that join ordering sees its result:

```
FILTER(x = y, ...)                          FILTER(x = y, ...)
 └─ SEMI ON x = key                          └─ SEMI ON y = key
     ├─ L                             →          ├─ SEMI ON x = key
     └─ scan of __duckdb_delim_dedup_M           │   ├─ L
                                                 │   └─ scan of __duckdb_delim_dedup_M
                                                 └─ scan of __duckdb_delim_dedup_M
```

Every row the filter keeps has `x = y`, so the added join removes only rows the filter removes anyway, and results cannot change. DuckDB then moves each key join onto its table and starts the join order from the restricted tables, as it does with `delim_join_as_cte = false`.

**When it applies:** the filter directly above a subquery's key joins, or a filter or INNER join condition inside `L` that passes its columns through, has a top-level `=` between two plain columns of one type, one of which a key join restricts. Each other relation of `L` in that equality class gets one key join, up to three per key column. The dedup CTE ends in an aggregate, so DuckDB keeps it materialized when it is read twice, and the delim CTE keeps the two readers its restriction proof needs.

**Limits:** the equality must be a plain one (no cast, not under `OR`). An `EXISTS` DuckDB plans as a MARK join on the outer rows has no key relation to carry.

**Code path:** `src/planner/delim_cte_rewrites.cpp`, called from `src/transparent/sirius_optimizer_extension.cpp` (`rewrite_delim_ctes`), for queries headed to the GPU.

**CPU fallback:** this rule and the next one edit DuckDB's own plan, which DuckDB also builds its CPU plan from. They therefore run only for a statement that can reach the GPU: GPU execution on, Sirius initialized, and a statement that returns rows (`INSERT ... SELECT`, `CREATE TABLE AS` and `COPY` are left alone, so a [Parquet `COPY`](parquet-output.md) that Sirius runs on the GPU is planned without the two rules). When Sirius then does not run a query a rule changed, the CPU gets the plan DuckDB makes alone:

- If GPU planning turns the query down, `OnFinalizePrepare` asks DuckDB to plan the statement again (`ATTEMPT_TO_REBIND`), and the connection state records that it is re-planning for the CPU, which keeps both optimizer hooks out of that second pass.
- A statement that returns rows but is not a `SELECT` is planned again the same way, since Sirius runs only `SELECT`s: `EXPLAIN ANALYZE`, and `INSERT`, `UPDATE` or `DELETE` with `RETURNING`.
- If the GPU fails while running the query, `PhysicalSiriusExecution` plans the statement's SQL again under the internal-query guard and runs that plan. An `EXECUTE` of a prepared statement, or a statement with parameters, cannot be planned from its text, so it runs the CPU plan built from the rewritten plan, which returns the same rows. The plan made here lacks the Parquet footer statistics the pre-optimize hook adds.

`transparent_execution_stats::fallback_replans` counts all three. A plain `EXPLAIN` is the exception: it shows the rewritten plan, since it describes what the GPU is given and executes nothing.

**Config:** `enable_subquery_key_carry` (default `true`, see [Configuration](configuration.md)).

### EXISTS Answered from an Aggregate Subquery

**Motivation:** a query that selects a correlated aggregate and keeps only the outer rows that have subquery rows, such as TPC-Havoc Q05_V01's revenue per nation `WHERE EXISTS (the same joins)`, runs the subquery's joins twice.

**Mechanism:** `answer_exists_from_aggregate` runs in the pre-optimize hook, before the rule above:

```
CTE __duckdb_delim_N                                  CTE __duckdb_delim_N
 ├─ PROJECTION(..., mark)                              ├─ PROJECTION(..., TRUE)
 │   └─ FILTER(mark)                                   │   └─ X
 │       └─ MARK JOIN(X, S)                     →      └─ ... INNER join-back
 └─ ... LEFT join-back                                       ├─ scan of N
       ├─ scan of N                                          └─ AGGREGATE(GROUP BY key) ← S ⋉ keys
       └─ AGGREGATE(GROUP BY key) ← S ⋉ keys
```

The aggregate has a group for a key exactly when `S` has a row for it, which is what the `EXISTS` tests. An INNER join-back therefore keeps exactly the outer rows the `EXISTS` kept, whatever the aggregate's value: a group whose `SUM` is NULL still joins.

**When it applies:** all of the following, each of which a counterexample forced:
- The join-back is LEFT or INNER, with one condition per key, onto an aggregate grouped exactly by the keys and reached through projections only. A `HAVING` puts a filter there, and `COUNT` keeps a SINGLE join; neither matches.
- The delim CTE's rows are a projection of `FILTER(mark)` over the MARK join, the filter has no other predicate, and the two joins pair their keys column by column.
- Both sides read the same rows: flattened into leaves and predicates, their scans are the same sources in the same order (`capture_bound_read_view`, selector included), their predicates are the same set, and the key is the same column. Optional filters (which DuckDB adds only to prune) are not compared, but the aggregate's scan may carry none that the `EXISTS`'s paired scan lacks: it may have removed rows the `EXISTS` needs.
- NULL keys are handled alike: the subquery matches keys with `=`, so a null-safe `EXISTS` qualifies only when its side carries `IS NOT NULL` on the key column.
- Only the join-back and the key read see the CTE's rows, and DuckDB's own conditions for restricting them hold.
- The outer side `X` still selects rows without the `EXISTS` (a predicate that is not a column equality or a NULL check, DuckDB's test for keeping a delim CTE), and can produce at most a quarter of the subquery's largest scan. Without the `EXISTS`, the CTE holds all of `X`. The bound on `X` is the product of its scans' rows, not their sum: nothing proves a join key unique, so a join may pair every row of one table with every row of another. `X` must be table scans under inner joins, cross products, filters and projections; any other operator declines. Every scan of `X` must also have a row estimate: DuckDB reports a scan whose table function gives none (CSV, Arrow and most extension scans) as one row, which would pass for a tiny table. A subquery scan without an estimate is left out of "largest".

**Limits:** the two subqueries must list their tables in the same order. An `EXISTS` with no aggregate subquery over the same rows is untouched.

**Code path:** `src/planner/delim_cte_rewrites.cpp` (`match_exists_twin`), sharing `flatten` with the delim aggregate reuse (`src/planner/sirius_plan_flat_tree.cpp`); called from `src/transparent/sirius_optimizer_extension.cpp` for queries headed to the GPU.

**Config:** `enable_exists_from_aggregate` (default `true`, see [Configuration](configuration.md)). A CPU fallback is handled as for the rule above.

### Sorted-Key Grouped Aggregation

**Motivation:** cuDF's hash group-by pays for a hash table and global atomics even when a batch's keys are already in order. TPC-H q18 groups lineitem by `l_orderkey`, which a table pinned in key order delivers sorted; its per-batch partial aggregation was 631 ms of q18's kernel time at SF1000.

**Mechanism:** For a batch with a single fixed-width, null-free, non-dictionary key and no COLLECT_SET aggregate, `grouped_aggregate_table()` verifies with `keys_ascending()` (`src/cuda/sorted_keys.cu`) that the key is ascending and, if so, builds the group-by with `cudf::sorted::YES`, so cuDF reduces runs of equal keys instead of hashing. Unsorted batches keep the hash path, so correctness never depends on the data layout. For integer, boolean, timestamp, duration and fixed-point keys the check is one `thrust::is_sorted` pass that stops at the first descent; `cudf::is_sorted`'s generic row comparator is about 2.4 times slower on a sorted INT64 column (SF1000 q18: 0.620 s with it, 0.597 s with the typed pass). Other keys use `cudf::is_sorted`.

**Code path:** `src/op/aggregate/gpu_aggregate_impl.cpp` — `grouped_aggregate_table()`

**Config:** Always on. TPC-H SF1000 on a GB300, together with natural-order pinning: q18 1.148 s → 0.830 s.

### Early Merge of Grouped Partials

**Motivation:** `HASH_GROUP_BY` groups one batch at a time. When a batch holds almost only different keys, it shrinks nothing, and `PARTITION` and `MERGE_GROUP_BY` hold every row until the last one has arrived, although few groups exist. TPC-DS Q23 at SF100000 groups about 230 billion rows into at most 733 million groups: its partials shrink by 7 %, and 9.6 TB go to disk.

**Mechanism:** The plan does not change. `PARTITION` does two things more:
- **It can start early.** Once a quarter of the memory has arrived, `PARTITION` fixes its count and starts. The memory is what the GPUs and the host hold before they spill. The count is the one for an input as large as the memory: the real size is not known, and merging keeps what the partitions hold near it. An input that completes before that is sized and routed as without this feature. A start with the memory full came too late: TPC-DS Q23 at SF100000 took 1,071 s, because partitioning what waited was slow.
- **It merges what it wrote.** Its output waits in the merge's queue, which nothing reads before `PARTITION` ends. A `PARTITION` task can therefore take the batches of one partition, merge them with `merge_partials()`, the code of the final merge, and put one batch back.

`early_merge_schedule` decides when a partition is merged. Nothing is merged while the partitions hold less than half of the memory: partials that fit are cheaper to merge once. Above it, the partition with the most new bytes is merged first. Enough bytes must have arrived since the last merge, and as many rows as that merge left. The share of repeated keys in a merge gives a rough count of the partition's groups; the next merge waits until the rows seen reach it. Rows reach the partitions by hash, so the partitions are alike: once a merge finds that fewer than one row in 64 repeats a key, merging stops for all of them.

More partitions than the input needs would cut it into small batches, which are slow to move to host memory and back: TPC-DS Q67 at SF10000 took 46 s with 199 partitions and 22 s with 38. A `PARTITION` that started early therefore waits until `concat_batch_bytes` of input are there for a task, and takes them even above 2 GiB, the limit that otherwise keeps `STRING` columns on 32-bit offsets. `hash_partition()` still checks the characters of each output batch.

**When it does not apply:** `COUNT(DISTINCT)`, `FIRST`, a single group key (its merge can use sorted input), or `enable_runtime_size_estimation`, which sizes `PARTITION` in its own way.

**Code path:** `src/op/partition/early_merge_schedule.cpp`, `src/op/sirius_physical_partition.cpp`, `bind_partition_input()` in `src/op/partition/consumer_partition_policy.cpp`. A `PARTITION` that started early logs its merges, and their rows in and out, when it ends.

**Config:** none. The size can be set for tests with `early_grouped_merge_bytes` (see [Configuration](configuration.md)).

### Order-Preserving Partition and Sorted Merge

**Motivation:** After a sorted-key partial aggregation each partial is sorted, and with a table pinned in key order the partials cover consecutive key ranges. `cudf::hash_partition` does not keep row order, so the merge had to hash and re-aggregate everything (q18: 352 ms of merge kernels at SF1000).

**Mechanism:** Both parts decide from the data, so there is no setting:
1. **Partition:** `hash_partition()` checks whether a single fixed-width, non-floating-point partition key is ascending. If so it uses a stable partition (`cudf::stable_sorted_order` of the partition ids, then a gather) that keeps the input order within each partition; otherwise it calls `cudf::hash_partition` as before. Both assign a row by its MurmurHash3 row hash modulo the partition count, so batches of one input may take either path and a key still lands in one partition.
2. **Merge:** for a single fixed-width, non-floating-point group key, `merge_grouped_aggregate()` orders the incoming partials by their first key (gathered into one column, sorted on the device and read back with one synchronization), concatenates them, verifies the result with `keys_ascending()`, and uses the sorted-keys group-by if it passes. Any other input keeps the hash merge.

**Code path:** `src/op/partition/gpu_partition_impl.cpp` — `hash_partition()`; `src/op/merge/gpu_merge_impl.cpp` — `merge_grouped_aggregate()`

**Config:** None. TPC-H SF1000 on a GB300, on top of the sorted-key aggregation: q18 0.830 s → 0.639 s; no other query moved by more than run-to-run noise.

### Natural-Order Parquet Pinning

**Motivation:** `pin_table` lists local parquet files in directory order, and each pinned chunk packs several files, so a table stored sorted across numbered files (`part.0`, `part.1`, …) pinned into chunks whose rows are out of order: at TPC-H SF1000 only 3 of q18's 39 lineitem batches were in `l_orderkey` order.

**Mechanism:** `pin_table` sorts the file list with glibc `strverscmp` (digit runs compared numerically, so `part.2` precedes `part.10`) before materializing, so chunks hold consecutive files. Nothing relies on the order for correctness: the consumers verify sortedness themselves, and matching a scan's files to a pinned entry ignores order.

**Code path:** `src/sirius_extension.cpp` — pin file list

**Config:** Always on. On its own it changes little; it lets the sorted aggregation paths apply.

### Low-Cardinality Grouped Aggregation

**Motivation:** With only a handful of groups, cuDF's hash group-by makes thousands of threads update the same few shared-memory slots, and its DECIMAL128 sums are compare-and-swap loops. TPC-H q1 has four groups; its per-batch aggregation took about 68 ms per batch at SF1000.

**Mechanism:** A custom CUDA kernel path, tried first by `grouped_aggregate_table()`:
1. `find_groups_kernel` builds a 16-bit code from up to two one-character string keys, verifies every key length, and records the codes present and one representative row per code.
2. The host maps the codes to at most 64 dense groups.
3. For up to 8 groups, `group_ids_kernel` writes a one-byte group id per row and `aggregate_columns_kernel<MaxGroups>` aggregates one column at a time with per-thread register accumulators and predicated adds (no atomics), followed by 128-bit warp and block reductions. 9 to 64 groups use per-warp shared-memory accumulators instead.
4. Per-block totals are combined into DECIMAL128 sums and INT64 counts, and the keys are gathered from the representative rows.

It applies only to one or two non-null keys that are one-character STRINGs or [dictionary carriers](#dictionary-carrier) of at most 256 keys (whose codes stand in for the character), at most 64 groups, and SUM, COUNT or COUNT(*) over non-null DECIMAL64 or INT64 columns whose values are small enough for 64-bit partial sums (checked per row). Anything else returns `nullptr` and the cuDF path runs unchanged.

**Code path:**
- `src/cuda/low_cardinality_groupby.cu` — kernels and host orchestration
- `src/op/aggregate/low_cardinality_groupby.hpp` — `try_low_cardinality_groupby()`
- `src/op/aggregate/gpu_aggregate_impl.cpp` — dispatch in `grouped_aggregate_table()`

**Config:** `enable_low_cardinality_groupby` (SQL or YAML, enabled by default; see [Configuration](configuration.md#grouped-aggregation)). TPC-H SF1000 on a GB300: q1 0.767 s → 0.267 s.

### Distinct Hash Join (PR #558)

**Motivation:** `cudf::hash_join` does not exploit build-side uniqueness, performing unnecessary work for 1:1 joins.

**Mechanism:** When build-side keys are proven unique via logical plan analysis, Sirius uses `cudf::distinct_hash_join` instead of `cudf::hash_join` in BUILD_PROBE mode. `prove_unique_columns()` walks the DuckDB logical plan subtree and detects uniqueness from:
- PRIMARY KEY constraints on `LogicalGet`
- GROUP BY columns on `LogicalAggregate`
- Propagation through `LogicalFilter`, `LogicalOrder`, `LogicalLimit`, `LogicalTopN`, `LogicalProjection`, `LogicalComparisonJoin`

Only applies to INNER and LEFT joins with pure equality conditions (excludes IS NOT DISTINCT FROM due to `null_equality::UNEQUAL` semantics).

**Code path:** `src/planner/sirius_plan_comparison_join.cpp` — `prove_unique_columns()`, `src/op/sirius_physical_hash_join.cpp` — distinct hash table construction

Parquet scans declare no PRIMARY KEY; for them, [Pin-Proven Unique Join Keys](#pin-proven-unique-join-keys) supplies the proof from pin-time facts.

### Pin-Proven Unique Join Keys

**Motivation:** The distinct hash join needs a proof that the build keys are unique, and for a base table the only proof was a declared PRIMARY KEY. Parquet tables declare none, so every join over pinned parquet took the two-pass `cudf::hash_join` (a count pass, then a retrieve pass), even for keys such as `o_orderkey` or `s_suppkey`. The runtime distinctness check is off by default (issue #1600).

**How it works**

1. **Pin time.** The same `late_mat::unique_probe` that late materialization uses checks for nulls and repeats in each chunk and checks disjoint ranges or sorts the whole column. The pin observes every column of a parquet pin (and of a native table's pin when late materialization is on). A column must be an integer or a string (or any column of a table under one million rows, such as `nation.n_name`, which a late-materialization ride can use), and an unsorted integer chunk is sorted on the spot to count its distinct values, so a value repeated within a chunk refuses the column at once and nothing is retained for the exact stage. A string column gets that per-chunk sort only once the table has passed one million rows; until then its chunks are retained and a repeat, within a chunk or across chunks, is found by the exact stage. A chunk of two million rows or more has its first million judged first, so a column of few values costs a sort of those rows and not of the chunk; a repeat across chunks is caught only by the exact stage's final check. The exact stage is bounded, across all the columns it retains together, by `pin_table_unique_exact_max_bytes`; when it, the free GPU memory or a reservation is short, integer columns keep their check ahead of the others.
2. **Planning.** For a local Parquet scan, `prove_unique_from_pin()` considers the pins covering exactly the scan's files and all its requested columns. A column qualifies as a key if every covering pin proved it distinct. Filters and direct projections preserve this property. The planner records the qualifying snapshots for each scan the proof depends on. A key propagated through an inner join also depends on the opposite side having at most one match. Distributed workers may read different shards or pins, so distributed plans skip pin proofs.
3. **Scan preparation.** Before scheduling, the scan manager checks that every required scan will actually use one of its recorded snapshots. A disk read, a replacement pin or a missing scan leaves the pin proof inactive. All hash join modes use this decision. A primary key or grouping that proves uniqueness independently of the pins still qualifies.

Composite keys are not covered, because the proof is per column.

**Code path:**
- `src/planner/sirius_plan_comparison_join.cpp` — `prove_unique_from_pin()`, `prove_unique_columns()`
- `src/scan_manager/sirius_scan_manager.cpp` and `src/op/sirius_physical_hash_join.cpp` — `prepare_for_query()` and `confirm_unique_build_keys()`
- `src/late_mat/pin_uniqueness.cpp` — `unique_probe`, `exact_uniqueness_byte_cap()`
- `src/pin_table.cpp` — probe and exact-stage retention during pinning; `src/sirius_extension.cpp` — which pins are observed, and attaching the facts

**Config:** `pin_table_prove_unique_keys` (default: `true`; also a `sirius.operator_params` YAML key, see [Operator Parameters](configuration.md#operator-parameters)) gates both the probing and the planner's use of the facts. TPC-H SF1000 on a GB300: the pin proves `c_custkey`, `n_nationkey`, `o_orderkey`, `p_partkey`, `r_regionkey` and `s_suppkey`; q5 −49 ms, q9 −47 ms, q3 −25 ms, and six more queries −11 to −21 ms; total pin time over the 22 per-query pins +2.6 s. That figure predates the proof of a large table's string columns, which costs more where such a column really is unique: it is sorted in each chunk and once more whole. Pinning TPC-H SF500 `customer` (75 M rows) with `c_custkey`, `c_name` and `c_address` takes 1.53 s instead of 0.51 s on one RTX PRO 6000, about 7 ms per million rows for each string column proven; TPC-DS SF100 `customer` (2 M rows) with `c_customer_id` takes 0.14 s instead of 0.10 s. A string that repeats within its first chunk, as a fact table's flags and comments do, costs that one sort.

### Scan Scheduling Tuning (PR #507)

**Motivation:** Eagerly depleting all scan sources at query startup wastes GPU memory on multi-scan plans (e.g., joins with two scanned tables).

**Mechanism:** At query startup only the plan's first scan is scheduled. The other scans wait in the task creator's per-query `lookahead_queue` and are activated by the `get_next_task_hint()` hint chain, or by [look-ahead](#task-creator-look-ahead-pr-1174) when that strategy is selected. See [task-creator.md](task-creator.md).

**Code path:** `src/pipeline/task_scheduler.cpp` — `start_query()`; `src/creator/task_creator.cpp` — `prepare_for_query()`

### Zero-Copy Projection Passthrough (PR #991)

**Motivation:** A projection that simply re-references input columns (`SELECT a, c, a`) previously deep-copied every output column on device via the expression evaluator's BOUND_REF path, even though the data already lived on the GPU.

**Mechanism:** `sirius_physical_projection::execute()` classifies each `select_list` entry as a pure passthrough (`sirius::ast::reference`) or an expression to evaluate, then takes one of three paths per batch:
1. **All evaluated:** owned `cudf::table` (unchanged).
2. **All passthrough:** output is a `cudf::table_view` over the input columns, wrapped as a view-backed batch whose owner is the input's `read_only_data_batch` lock — **zero device copies**.
3. **Mixed:** only the non-passthrough entries are evaluated; the output view mixes evaluated columns with input columns, jointly owned by the evaluated table (`shared_ptr<cudf::table>`) and the input lock.

Only the entries needing evaluation are handed to the evaluator (its `std::vector<sirius::ast::node const*>` constructor), so passthrough columns are never materialized.

**Code path:** `src/op/sirius_physical_projection.cpp` — `execute()`; `src/data/data_batch_utils.hpp` — `make_data_batch_from_view()`; `src/expression_evaluator/expression_evaluator.hpp` — subset constructor.

### Adaptive MARK Join Build Side (PR #924)

**Motivation:** Equality-only MARK joins build the hash table on the right (filter) side and probe with the left. When the right (probe) side is much larger than the left (output) side, building on the smaller left side is faster.

**Mechanism:** `sirius_physical_hash_join` keeps both paths and picks the one that hashes the smaller side, producing identical output (all left rows plus a BOOL8 mark column):
- `cudf::filtered_join` builds on the right and returns probe-side (left) match indices — used when the right side is not much larger than the left.
- `cudf::mark_join` builds on the left and returns build-side (left) indices — used when `right_rows >= mark_join_build_switch_ratio * left_rows`.

Both feed the same `resolve_mark_join_result()`, which scatters the match indices into the BOOL8 mark column, so only the hashed side changes. Setting the ratio to `0` disables the switch and always builds on the right.

**Code path:** `src/op/sirius_physical_hash_join.cpp` — `make_left_mark_join()`, `make_right_filtered_join_ptr()`, `resolve_mark_join_result()`, and the ratio gate in the MARK branch

**Config:** `mark_join_build_switch_ratio` (default: 8.0; `0` disables), settable via YAML and the `mark_join_build_switch_ratio` SET option

### Join Side for a Large Unfiltered Scan

**Motivation:** A hash join collects its build side whole before the probe side starts, and holds it until the probe arrives. DuckDB chooses the build side from estimated sizes, and its estimate for a filter it cannot rate is a fifth of the table. TPC-H Q9 at SF100000 then builds its last join on all of `orders` (1.8 TB, read and partitioned before the `lineitem` side starts) and probes with the 0.9 TB that survive the `part` filter.

**Mechanism:** No estimate of the filtered side is used.
- At plan time, an INNER equality join whose build side has no filter below it and is not a CTE read, and whose probe side has one, is built on the probe side instead, when the build's estimated rows times the bytes of its columns reach the smallest GPU's downgrade threshold. A build that fits in one GPU keeps the side DuckDB chose, and so does a join whose column order a CTE read, a set operation or the query result depends on.
- The physical planner chooses sides before resolving column bindings to positions. If a fragment already reads columns by position, the planner preserves their order.
- Distributed workers include the positions of swapped joins in the plan fingerprint. If their GPU thresholds lead to different choices, they reject the query before exchanging rows. This also covers self-joins whose scans read the same files with different filters.

The two sides are not compared while the join runs: when the filter keeps more than the scan holds, the join builds on the larger side.

**Code path:** `src/planner/build_side_choice.cpp` — `swap_unfiltered_builds()`

**Config:** none. It applies whenever a GPU capacity is configured, in one process as in distributed execution. With no GPU capacity configured, nothing is swapped.

### Projection Folding (PR #909)

**Motivation:** Building a Sirius physical plan from DuckDB's logical plan inserts PROJECTION operators that DuckDB's optimizer never sees — for filter `projection_map` reordering, hoisted aggregate child/filter expressions, table-scan filter columns, and the user's SELECT list. Each PROJECTION is a full GPU pipeline stage that runs `expression_evaluator` over every batch and materializes an intermediate batch, so stacked projections evaluate expressions more than once.

**Mechanism:** All planner projection creation goes through `push_projection()`, and a single `fold_adjacent_projections()` pass over the finished plan tree collapses any `PROJECTION -> PROJECTION` chain into one projection. Folding composes the two select lists with the AST helpers `visit_references()` (find which child outputs the outer list reads) and `substitute_references()` (rewrite outer references in terms of the inner projection's expressions), so the merged projection produces the same columns in one expression-evaluation stage.

**Code path:**
- `src/planner/sirius_plan_projection_utils.cpp` — `push_projection()`, `fold_adjacent_projections()`
- `src/planner/sirius_physical_plan_generator.cpp` — post-pass invocation of `fold_adjacent_projections()`
- `src/expression/ast/reference_utils.cpp` — `visit_references()`, `substitute_references()`

### Decimal SUM Width Selection

**Motivation:** A decimal SUM must not overflow, but the widest type is also the slowest. cuDF sums
64-bit decimals much faster than 128-bit ones, especially in a grouped aggregation with few groups,
where 128-bit accumulation contends on the same groups. DuckDB v2 types some sums wider than their
values need: the TPC-H Q9 profit `l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity`
is `DECIMAL(19,4)`, held as DECIMAL128, although every value fits 64 bits. At SF1000 its group-by
took 3.8 s instead of 28 ms.

**Mechanism:** Per batch, grouped and ungrouped aggregations pick the width of each decimal SUM (and
of AVG's SUM) from one exact
proof: a sum of n values of magnitude at most m is at most n * m. A DECIMAL32 or DECIMAL64 input is
widened to the next type only when rows * max|value| exceeds its storage width. A DECIMAL128 input is
narrowed to DECIMAL64 at the same scale when rows * max|value| is at most 2^63 - 1, and the result is
cast back to DECIMAL128, so no value and no partial sum of any group can leave the 64-bit range, and
the merge combines the per-batch partials at the original 128-bit width. The
bound comes from base-table statistics when the SUM input is a scan column
(`planner::resolve_sum_input_bounds`); otherwise the batch is measured with `cudf::minmax`,
costing one stream synchronization per batch for all measured columns together.

**Code path:**
- `src/op/aggregate/aggregate_op_util.cpp` — `sums_to_widen`, `decimal_sums_to_narrow`
- `src/op/aggregate/gpu_aggregate_impl.cpp` — per-batch request rewriting in the grouped aggregation
- `src/op/sirius_physical_ungrouped_aggregate.cpp` — per-batch input casts in the ungrouped reduction
- `src/planner/decimal_sum_input_bounds.cpp` — plan-time bounds from scan statistics

**Config:** `enable_decimal_sum_stats_bound` (default: `true`) lets plan-time bounds skip the
per-batch measurement.

## Memory Optimizations

### Memory-Pressure-Driven Downgrade (PR #368)

**Motivation:** GPU memory can be exhausted during complex queries with many concurrent pipelines.

**Mechanism:** The downgrade executor's monitor thread watches the memory space. When `downgrade_trigger_fraction` is exceeded, it requests a downgrade sized to reach `downgrade_stop_fraction`. Repositories are visited in the query's spill order (those whose consumer runs latest first, `pipeline::make_spill_order`), and the last pick of a byte-targeted request is best-fit (`select_next_spill_candidate`). See [Candidate Selection Strategy](memory-management.md#candidate-selection-strategy).

Data is moved from GPU to HOST tier via converter registry.

**Code path:** `src/downgrade/downgrade_executor.cpp` — `monitor_loop()`, `processing_loop()`; `src/downgrade/spill_policy.hpp`

**Config:** `downgrade_trigger_fraction` (default: 0.8 for GPU, 0.9 for host), `downgrade_stop_fraction` (default: 0.6 for GPU, 0.8 for host). Configuration requires `0 < stop < trigger <= 1`.

### OOM Retry Mechanism (PR #364)

**Motivation:** Transient GPU OOM can occur when multiple tasks compete for memory.

**Mechanism:** Operators throw `oom_reschedule_exception` carrying intermediate results and resume index. The GPU executor catches this and:
1. Preserves intermediate operator data
2. Creates a rescheduled task starting from the failure point
3. Sleeps a fixed backoff before resubmitting; past a retry cap the query fails

**Code path:**
- `src/pipeline/oom_reschedule_exception.hpp` — exception class
- `src/pipeline/gpu_pipeline_executor.cpp` — retry cap and backoff in `process_task()`

### Memory Pool Defragmentation (PR #378, #452)

**Motivation:** CUDA memory pools can become fragmented, causing allocation failures even with sufficient free memory.

**Mechanism:** On allocation failure, `defragmenter_oom_policy`:
1. Checks fragmentation via `cudaMemPoolGetAttribute()` (reserved vs. used)
2. If `reserved > used + 10× requested`: pool is fragmented
3. Trims pool with `cudaMemPoolTrimTo()` to release free blocks to driver
4. Retries allocation

**Code path:** `src/memory/defragmenter_oom_policy.cpp`

### Adaptive Memory Reservation Estimation (PR #473)

**Motivation:** Fixed-multiplier memory reservation estimates cause either over-reservation (wasting GPU memory) or under-reservation (triggering OOM retries).

**Mechanism:** Each GPU pipeline maintains a `pipeline_memory_history` — a thread-safe ring buffer of up to 64 `task_memory_record` entries recording `estimated_bytes`, `peak_memory_bytes`, and `output_bytes`. `estimate_peak_memory()` computes a weighted average of historical `peak/estimated` ratios, where records with similar estimation bases are weighted higher using a log-ratio distance function. Failed tasks (OOM) ratchet up the estimate by keeping the maximum observed peak for a given input size.

**Code path:**
- `src/pipeline/pipeline_memory_history.hpp` — history ring buffer and estimation
- `src/pipeline/gpu_pipeline_task.cpp` — `get_estimated_reservation_size()`

### Downgrade Request Pattern (PR #579)

**Motivation:** The previous downgrade retry loop over-freed memory and caused contention between concurrent downgrade requests competing for the same batches.

**Mechanism:** `request_downgrade(predicate)` enqueues a `downgrade_request` struct onto an MPMC queue. A single processing thread handles requests sequentially, lazily fetching candidates from data repositories, then task queues (demand requests only on a GPU executor: a queued task's inputs are about to be used, so the background monitor leaves them alone), dispatching them to a thread pool one-by-one via `convertible_data::convert()`, and evaluating the caller-supplied `predicate` after each completion. The predicate defines "done" (e.g., "memory reservation succeeded") -- no retry loop, no over-freeing.

**Code path:** `src/downgrade/downgrade_executor.cpp` -- `request_downgrade()`, `processing_loop()`

### Pinned Host Memory Caching (PR #437)

**Motivation:** Standard host memory requires page-locking for GPU transfers, which is expensive.

**Mechanism:** `small_pinned_host_memory_resource` maintains pre-allocated pinned memory pools with NUMA affinity. Used for GPU↔CPU transfers and scan output caching.

**Code path:** cuCascade `cucascade/src/memory/small_pinned_host_memory_resource.cpp`, integrated in `src/sirius_context.hpp`

**Config:** Memory manager settings in `sirius.yaml` (see [Configuration](configuration.md))

## Scan Optimizations

### Compressed Materialization (PR #1260)

**Motivation:** Integer and fixed-point DECIMAL columns often use only a fraction of their declared
range. Carrying their native width through every GPU batch increases memory traffic and cache
pressure even when the SQL type must remain unchanged.

**Mechanism:** A complete physical-type sidecar records narrower signed, unsigned, or same-scale
decimal cuDF carriers without changing the logical schema. `pin_table` computes exact bounds for
each materialized cache chunk and records the chosen carriers, so different chunks may use different
widths. At plan time, a scan derives its targets from that recorded metadata only when the pinned
cache can serve all requested columns; unpinned scans stay native. Exact per-batch bounds guard any
runtime wider-to-narrower cast. Pure-reference payloads and eligible grouped-aggregate keys can
remain narrow, and comparisons against representable constants can execute in the narrow domain.
Arithmetic, hash-join keys, value-sensitive aggregate inputs, ordering, unsupported boundaries, and
result materialization restore native carriers.

**Code path:**
- `src/helper/numeric_narrowing.cpp` — exact range extraction and carrier selection
- `src/planner/sirius_plan_get.cpp` — pinned-residency gate and metadata-derived scan sidecars
- `src/planner/sirius_plan_narrowing_policy.cpp` — tier-aware keep-or-retract policy
- `src/planner/sirius_plan_compressed_schema.cpp` — sidecar propagation, restore projections, and pruning
- `src/op/scan/sirius_gpu_scan_operator.cpp` — runtime verification and schema normalization
- `src/pin_table.cpp` — exact batch-granular pin narrowing
- `src/expression_evaluator/specializations/reference.cpp` and `narrow_domain.cpp` — reference restoration and narrow-domain constants

**Config:** `enable_compressed_materialization` (default: `true`), settable through YAML under
`sirius.operator_params` and the DuckDB SET option. See
[Compressed Materialization](compressed-materialization.md).

### Decode to Restore Type

**Motivation:** With compressed materialization, a pinned column stored in a narrow carrier is cast back to its native type by the scan whenever a type-sensitive consumer needs it. TPC-H q1 restores four DECIMAL32 columns to DECIMAL64 in every batch: a separate read and write of each column, about 25 ms of cast kernels at SF1000.

**Mechanism:** When the scan's output assembly is a leading identity, it passes its restore targets down to the Simpatico decode (`pushdown_request::output_types` → `scan_filter_request::output_types` → `decode_selection::output_type`). For a compacted (filter-pushdown) decode whose root is a bitpack node, the JIT renderer declares the kernel's output in the wider element type (entry symbol suffix `_to_<type>`), so the kernel widens in its store, and the decode allocates the output column in the target type. The scan's restore cast then finds the column already restored. Supported widenings: signed integer to a wider signed integer, same-scale DECIMAL widening, and a raw signed integer to DECIMAL or `TIMESTAMP_DAYS`. Other decodes keep the restore cast. The JIT decoder only has signed element types (`int8_t` through `__int128`), so unsigned storage is not widened in place, and only a compacted decode with a bitpack root writes in the restore type.

**Code path:**
- `src/op/scan/sirius_gpu_scan_operator.cpp`, `src/op/scan/sirius_gpu_scan_operator_data.cpp` — restore targets
- `src/compression/compressed_scan.cpp` — `pushdown_request::output_types`, `decompression_pushdown_scan::with_output_types()`
- `src/compression/simpatico_codegen/src/plan/decompress.cpp` — `widened_element_dtype()`, `decode_fused_subtree_impl()`
- `src/compression/simpatico_codegen/src/decode/jit/renderer.cpp` — `out_dtype` rendering

**Config:** Always on. TPC-H SF1000 on a GB300: q1 0.769 s → 0.752 s (−17 ms); the other queries are unchanged within noise.

### Dictionary Carrier

**Motivation:** Many group-by keys are low-cardinality strings that the source already stores as a dictionary: a Simpatico `dictionary` pin or a DuckDB `DICT_FSST` segment. Decoding them to a cuDF STRING column materializes every row's bytes, and the grouped aggregate then hashes those bytes (or dictionary-encodes them again for long keys).

**Mechanism:** The planner marks such a VARCHAR scan output as a DICTIONARY32 carrier (keys plus INT32 codes) in the compressed-materialization sidecar. A column the scan filters on is never carried. The pin's decode then returns the keys and codes of the column's `dictionary` plan instead of gathering strings. At pin time the pin records the bytes of each chunk's dictionary keys in its `column_storage` matrix (`pinned_column_storage_meta::dictionary_keys_bytes`), and a column qualifies when some chunk's keys fit the carrier cap of 512 KiB (`dictionary_carrier_max_keys_bytes`). Both tiers qualify; the tier narrowing policy judges a host-tier pin's dictionary carriers but leaves its narrow numeric columns alone.

Unpinned DuckDB-native scans carry a column whose storage is a dictionary (`source_dictionary_columns()`), stamped `sidecar_from_source_dictionaries`. A column qualifies when its catalog distinct-count estimate is at most 65,536, and the distinct values at their longest length fit the carrier cap. `gpu_decode_strings_dictionary_column()` stacks the entries of every `DICT_FSST` segment (FSST-compressed ones are predecoded once), deduplicates them with one `cudf::dictionary::encode`, and maps each row's segment-local index to its merged code. A column with another codec, an `FSST_ONLY` segment, or merged keys over the cap decodes to strings.

A planned carrier is a hint, not a promise: any batch may carry the column as its STRING values instead, and every consumer planned for the carrier accepts either form (`sirius_physical_operator::is_alternate_physical_type`). The decode returns strings for a chunk stored without a dictionary or whose keys exceed the cap; an empty table of a carrier is an empty STRING column. Where forms could mix, the dictionaries are decoded: concatenation (`concatenate_carriers`, which also decodes a column whose merged keys exceed the cap) and late materialization. Whatever makes a carrier enforces the cap, so no consumer measures keys: an owned column's keys size (`dictionary_keys_bytes`) is known on the host, while measuring a view's would wait on the stream. A hash partition decodes a carrier key, so its rows hash as their strings do, and a carrier whose keys times the partition count exceed an eighth of the batch, since every partition copies the keys whole; it reads the keys size from its partitioned copy. A distributed query plans no carrier: the exchange wire cannot send a dictionary.

The carrier lives from the scan through filters, projections, and hash-join payloads to the grouped aggregate, where it ends. The aggregate groups on the codes and decodes the output codes against the carrier's keys, so only one row per group is gathered and the partial results leave as STRING. COUNT requests over a carrier read its codes. The low-cardinality kernel keys on the codes of a dictionary with at most 256 keys. Anything else that reads the column (expressions, join keys, results) restores it to STRING through `cast_through_rep`.

**Code path:**
- `src/planner/sirius_plan_get.cpp` — `scan_physical_schema()` (pins), `source_dictionary_columns()` / `source_dictionary_schema()` (DuckDB native)
- `src/cuda/scan/gpu_decode_strings.cu`, `src/cuda/scan/strings/dict_fsst.cu` — native dictionary decode
- `src/pin_table.cpp` — `record_string_dictionaries()`
- `src/compression/simpatico_codegen/src/plan/decompress.cpp` — dictionary output of the decode
- `src/helper/numeric_narrowing.cpp` — `decode_dictionary_carrier()`, `concatenate_carriers()`
- `src/op/partition/gpu_partition_impl.cpp` — `decode_costly_carriers()`
- `src/op/aggregate/gpu_aggregate_impl.cpp`, `src/cuda/low_cardinality_groupby.cu` — grouping on codes

**Config:** `enable_dictionary_carrier` (default: `false`), independent of `enable_compressed_materialization`. See [Configuration](configuration.md#scan). TPC-H SF1000 on one GB300, medians of 4 timed iterations after a warm-up, carrier off vs on:
- GPU-tier pins: Q1 251 ms → 226 ms, Q4 106 ms → 97 ms, the suite −1.4%.
- Host-tier pins: Q1 357 ms → 303 ms, Q2 60 ms → 54 ms, the suite −0.8%.

### Late Materialization

**Motivation:** A query that selects wide columns carries them from the scan to whatever finally
reads them — through joins that copy them beside their keys, partitions that write them to a
repository and read them back, and aggregates that group on them. Nothing in that stretch reads
what is IN them. On TPC-H q10 at SF1000 the five wide `customer` columns are 158 B/row and cross
eleven port boundaries before anything needs their values.

**Mechanism:** For a PINNED table, the scan emits a pin-order rowid (UINT32 where the table's rows
fit 32 bits, UINT64 otherwise) in place of the deferred columns plus 1-byte placeholders, so arity
and positions are unchanged and every operator in between is unaffected. A directive on the
consuming operator gathers the values back out of the pinned chunks, matching its batch by whole
schema. Both halves install together or not at all. A plan pass reports how far each column travels
and how many port crossings it survives; a policy with measured floors decides whether the ride
repays the rowid. Where the deferred columns are GROUP BY keys, the ride can continue past the
aggregate to materialize one row per group instead of one per join match, subject to a pin-time
distinctness proof.

**Code path:**
- `src/planner/late_mat_plan_pass.cpp` — column lifetimes, group-by/top-n/join modelling
- `src/late_mat/defer_directive.hpp` — the pair, the substituted schemas, rowid widths
- `src/late_mat/defer_policy.hpp` — value/boundary floors and their measurements
- `src/late_mat/pin_uniqueness.cpp` — the pin-time distinctness proof
- `src/scan_manager/sirius_scan_manager.cpp` — admission, the port hop, riders
- `src/late_mat/port_materialize.cpp`, `materialize.cpp` — putting the values back
- `src/op/scan/sirius_gpu_scan_operator.cpp` — rowid emission, including for filtered scans

**Config:** `enable_late_materialization` controls the feature (SQL or YAML, enabled by default);
The pin-time uniqueness probe (`pin_table_prove_unique_keys`, on by default) supplies the proof
that a group-by-rowid ride needs. The connection-local `late_materialization_min_boundaries`,
`late_materialization_min_value_x_boundaries`, `late_materialization_min_value_compressed`, and
`late_materialization_count_defer` settings tune the floors and the count-on-deferred path.
Composes with `enable_compressed_materialization`
(default on) — a deferred column riding through a carrier-restore cast is carried past it rather
than suppressing the deferral.

**Measured:** GB300 SF1000, default `enable_compressed_materialization`. See
[Late Materialization](late-materialization.md) for the full results table.

### Row Group Pruning with Filter Pushdown (PR #363)

**Motivation:** Scanning all row groups wastes I/O bandwidth when filter predicates can eliminate entire groups.

**Mechanism:** When `gpu_expression_translator` successfully converts DuckDB `TableFilterSet` filters into a cuDF AST:
1. `filter_row_groups_with_stats()` uses Parquet column min/max statistics to discard row groups that cannot match the filter — before I/O
2. The AST is set on `parquet_reader_options` via `set_filter()`, pushing filtering into the cuDF reader
3. `TABLE_SCAN` is set to passthrough (no GPU expression evaluation needed)

If translation fails, filtering falls back to `expression_evaluator` on the decoded batch.

**Code path:**
- `src/op/scan/scan_utils.cpp` — `convert_table_filters_to_expression()`, `filter_row_groups_with_stats()`
- `src/op/scan/parquet_gpu_ingestible.cpp` — filter translation + row-group pruning in the per-file metadata task

### Null-Count Row-Group Pruning (PR #1430)

**Motivation:** Null-test predicates cannot be handed to cuDF's min/max stats filter (it faults on them — see PR #1417), so `WHERE v IS NULL` read every row group even though the parquet footer's `null_count` statistic answers the test directly.

**Mechanism:** A second pruning pass over each footer applies null tests from the `TableFilterSet`: `IS NULL` cannot match a row group with `null_count == 0`; `IS NOT NULL` cannot match one where every row is null (`null_count == num_rows`). An absent `null_count` (it is optional in the spec) keeps the row group. Applies only to scalar leaf columns (nested-column leaf stats describe repeated/leaf-level nullness; legacy top-level `REPEATED` primitives are excluded) and only to conjunctive predicate positions — null tests inside `OR` cannot prune. Only provably non-matching row groups are skipped; the full predicate still runs at read/post-decode time.

**Code path:** `src/op/scan/parquet_gpu_ingestible.cpp` — `collect_null_prune_predicates()` and the null-count pruning loop; `src/op/scan/parquet_gpu_ingestible.hpp` — `null_prune_predicate`

**Config:** none

### Pure-Filter Column Elision (PRs #1019, #1027)

**Motivation:** The scan's post-decode filter path gathered every decoded column and then dropped pure-filter columns (read only for the predicate) during projection — materializing data just to throw it away. The standalone `FILTER` operator had the same waste for columns not needed downstream.

**Mechanism:** `expression_evaluator::select(input, output_indices)` evaluates the predicate over the full input (filter-only columns stay visible to it) but gathers only the requested output columns. The planner records the output boundary before appending filter reads. `scan_plan` resolves it into materialized slot roles and ordered output positions; the reader still places outputs before filter-only columns. A row-count carrier has its own role and is retained for column-less scans. For the FILTER operator, `sirius_plan_filter` translates DuckDB's `LogicalFilter::projection_map` into `output_indices` on `sirius_physical_filter` (empty means keep all). `count(*)`-style filters with no output columns use the all-columns overload, since a 0-column/N-row gather result is unrepresentable. On a GPU-pinned Simpatico-compressed chunk whose filtered decode applied the scan's whole filter, the decode itself omits the filter-only slots (`pushdown_outcome::filter_only_columns_dropped`): they are tested while the selection is built but never decoded, and the batch can be taken over by the scan without a copy when its planned output layout is a leading identity (see [Compressed Pinning](compressed-pinning.md)).

**Code path:** `src/expression_evaluator/expression_evaluator.hpp` — `select()` overloads, `compute_mask()`; `src/op/scan/scan_plan.hpp` — `output_data_positions()`; `src/op/scan/parquet_gpu_ingestible.cpp`, `duckdb_native_gpu_ingestible.cpp`; `src/planner/sirius_plan_filter.cpp`; decode-time variant: `src/compression/compressed_scan.cpp`, `src/compression/simpatico_codegen/src/simpatico_codegen.cpp`, `src/op/scan/scan_plan.cpp`

**Config:** none

### Batch Coalescing for Small Files (PR #503)

**Motivation:** Many small Parquet files each produce a tiny GPU batch, causing high per-task scheduling and kernel launch overhead.

**Mechanism:** `sirius_physical_table_scan::get_next_task_input_data()` accumulates batches until `accumulated_bytes >= config::DEFAULT_SCAN_TASK_BATCH_SIZE` (the compile-time fallback, not the configured `scan_task_batch_size`) OR `batch_count >= 32`. When multiple batches are present, `execute()` calls `cudf::concatenate()` to produce a single fused table before filtering/projecting.

**Code path:** `src/op/sirius_physical_table_scan.cpp` — `get_next_task_input_data()`, `execute()`

**Config:** none

### Asynchronous Parquet Metadata via Scan Manager (PRs #571, #620, #731)

**Motivation:** Synchronous metadata parsing on the GPU pipeline thread blocks all pipeline tasks until file footers are read, AST filters are translated, and row-group partitions are computed.

**Mechanism:** A dedicated `sirius_scan_manager` runs alongside the GPU executors and owns a thread pool that drives a `split_provider` per GPU scan operator. Each provider composes the format's `gpu_ingestible`, which parses footers (one file per metadata task), translates AST filters, and prunes row groups; a per-query sequencer coalesces the parsed metadata into splits and pushes them into each operator's `split_connector`. The GPU scan operator's `get_next_task_input_data()` blocks on the connector and returns each split as it arrives, so consumer scheduling is decoupled from production order. Metadata tasks run on the shared pool so per-query memory pressure stays bounded.

**Code path:**
- `src/scan_manager/sirius_scan_manager.cpp` — manager thread pool, provider registry, per-query sequencer
- `src/op/scan/parquet_gpu_ingestible.cpp` — footer parsing, AST filter translation, row-group pruning
- `src/scan_manager/split_connector.cpp` — blocking queue between the sequencer and the operator

### Multifile Parquet Splits (PR #738)

**Motivation:** Many small parquet files each yielding a tiny GPU batch causes per-task scheduling and kernel-launch overhead to dominate scan throughput.

**Mechanism:** The `parquet_batch_coalescer` coalesces row-group slices from multiple parquet files into a single split when the bundled files share identical hive-partition values (so synthesized partition columns remain scalar) and the same reader-pushdown decision. Decoded bytes accumulate across files; a split is emitted once the total reaches `approximate_batch_size` or partition values change. The downstream `cudf::io::read_parquet` reads from all bundled slices in one invocation.

**Code path:** `src/op/scan/parquet_gpu_ingestible.cpp` — `parquet_batch_coalescer`

**Config:** `scan_task_batch_size` (default derived from GPU memory; see [Operator Parameters](configuration.md#operator-parameters)) is forwarded as `approximate_batch_size` to the coalescer.

### Sirius IO + Prefetching Cache (PR #675)

**Motivation:** Repeated parquet reads pay full file-system cost on every query. A pinned-memory cache between the file and cuDF's parquet reader can serve subsequent reads at H2D-copy speed without re-reading from disk.

**Mechanism:** The io layer this PR introduced as `sirius::io` is now consumed from cuCascade (`cucascade::io`; see the [Scan](scan.md#io-layer-cucascade-io) doc). It provides a `cudf::io::datasource` (`cucascade::io::datasource`) backed by io_uring and an optional pinned-memory chunk cache (`fs_cache`, formerly `prefetching_cache`). The cache converts hits, claimed chunks, and gaps into one logical prepared-slice batch; the context splits it into grouped requests sharing one coordinator and pushes each onto the queue of one of the two least-backlogged reactors (on a uring reactor, demand reads wait in a high-priority tier ahead of prefetches). A reactor, one worker thread with its own ring, chooses 256 KiB–16 MiB physical operations, uses `O_DIRECT` when the complete operation is compatible, and holds any multi-block CuCascade staging through its CUDA event. Cache-hit H2D copies likewise hold pins and a completion credit until the stream reaches them. A packed `atomic<uint64_t>` state machine combines lifecycle, reader pins, populated extent, and subscribers so coverage checks and claims are one CAS. A background evictor reclaims the chunks of finished scans (at its next pass under `eviction: idle`; under pinned-host-memory pressure with `lru`); read-ahead budgets bound work while completion credits make teardown wait for all cache-owned accesses.

**Code path:**
- `cucascade/src/cudf/datasource.cpp` — `cudf::io::datasource` implementation
- `cucascade/src/io/cache/fs_cache.cpp` — chunk cache and evictor
- `cucascade/src/io/uring/uring_reactor.cpp` — io_uring reactor (worker thread, ring, pinned staging)
- `cucascade/include/cucascade/io/io_request.hpp` — prepared request grouping and exact completion fan-in

### DuckDB-Native Scan Metadata Walk (PRs #868, #895, #936, #900)

**Motivation:** The DuckDB-native GPU scan's per-row-group metadata walk dominates cold-query runtime at small scale factors. It issues roughly one cold block read per (row group × projected column), and the original walk both read metadata for every column and parsed DuckDB's stringified `GetColumnSegmentInfo` output, which builds and re-parses compression / column-path / `statistics.ToString()` blobs.

**Mechanism:** The walk is structured for minimal, parallel, typed metadata access with statistics pruning:
1. **Projected-column-only, typed walk (#868, #936):** `walk_duckdb_native_row_group_range()` walks the DuckDB segment trees directly for only the projected columns, reading typed `block_id` / compression / row counts / validity-child / max-string-length per segment instead of calling `GetColumnSegmentInfo` and re-parsing strings.
2. **Stats pruning (#900):** `prepare_duckdb_native_walk()` evaluates DuckDB's own `TableFilter::CheckStatistics` against each row group's per-column statistics and drops any row group a pushed-down filter proves `FILTER_ALWAYS_FALSE` before it is staged, copied to the GPU, or decoded; an all-pruned table routes to DuckDB CPU up front.
3. **Parallel range walk + early decode (#895):** `prepare_duckdb_native_walk()` runs as a cheap serial pre-step (partition stats, type-viability gate, row-group count) with no per-segment I/O; the row groups are sliced into fixed internal ranges of eight groups, and the scan-manager pool walks the ranges in parallel so cold segment reads for different ranges overlap. The batch coalescer packs parsed ranges into cap-sized batches that decode while later ranges are still being parsed.

**Code path:**
- `src/op/scan/duckdb_native_metadata.cpp` — `prepare_duckdb_native_walk()`, `walk_duckdb_native_row_group_range()`, `mark_row_groups_pruned_by_filter_stats()`
- `src/op/scan/duckdb_native_gpu_ingestible.cpp` — parse-range slicing, per-range walk thunks, and the `duckdb_native_batch_coalescer`

### DuckDB-Native Async Coalesced Reads (PR #849)

**Motivation:** The DuckDB-native decoder issues many small segment reads. Synchronous `host_read()` calls bypass the datasource backend in favor of direct `pread()`, serializing I/O and inflating the request count per split.

**Mechanism:** The decoder coalesces file-adjacent segment reads — bridging the small per-block header gaps up to a `coalesce_max_gap` derived from the block header size — into large sequential ranges, then issues them as one batch via `cucascade::io::datasource::host_read_ranges_async()` into pinned host blocks. Each coalesced range maps to a contiguous destination span, and the decoder issues bulk asynchronous H2D memcpy into aligned device memory. This cuts read requests per split several-fold and raises read throughput, especially on warm runs.

**Code path:** `src/op/scan/duckdb_native_decoder.cpp` — range coalescing and `host_read_ranges_async()` dispatch

### Async S3 / REST Backend (PR #859)

**Motivation:** A per-request serial S3 backend staged each chunk as GET → H2D copy → `cudaStreamSynchronize`, serializing the GPU stream once per chunk and leaving request latency unhidden — costly when the reader issues many small ranged reads over high-RTT links.

**Mechanism:** The remote read path is an asynchronous, concurrent REST backend that plugs into the same `templated_ioctx<Reactor>` abstraction as the local io_uring backend (now in cuCascade, where each REST reactor's worker thread drives HTTP/1.1 connection pools on its own io_uring ring, with kTLS or user-space TLS for HTTPS endpoints), so the backend-agnostic machinery (sync→async bridge, completion aggregation, per-request fan-out, device chunking) is shared rather than reimplemented. A device read issues async ranged GETs into pinned host staging, then `cudaMemcpyAsync` H2D, detecting completion by polling a `cudaEvent` (`cudaEventQuery`) rather than synchronizing the stream — so the GET window and copy window overlap and up to `max_connections` operations are in flight per reactor while host staging stays proportional to the device operations in flight.

**Code path:**
- `cucascade/src/io/rest/rest_reactor.cpp`, `cucascade/src/io/rest/rest_ioctx.cpp` — REST reactor and context over the shared `templated_ioctx` base
- `cucascade/include/cucascade/io/templated_ioctx.hpp` — backend-agnostic async machinery shared with the io_uring path

**Config:** `object_store` config (endpoint / region / credentials / signing mode) under `executor.scan_manager`

### Single-Request S3 Parquet Footer Bind (PR #1087)

**Motivation:** A cold S3 parquet bind issued a HEAD for the object size plus separate trailer and footer GETs — three round-trips per file over high-RTT links.

**Mechanism:** Opening with `open_hint::parquet_footer_probe` makes the REST backend issue one suffix-range GET (`Range: bytes=-N`), which returns the object size (from `Content-Range`) and stashes the trailing N bytes on the open object; the REST backend then serves cuDF's trailer/footer reads from that per-open stash. `describe_parquet` is metadata-aware: a cold bind probes, while a warm re-bind opens `generic` (one HEAD) and reuses the parsed footer from the metadata store. Unusable suffix responses (a 200 full-body reply, 416, or a missing `Content-Range`) abort the body mid-stream and fall back to a plain HEAD. See the scan doc's S3 backend section for the open-path details.

**Code path:** `cucascade/include/cucascade/io/io_context.hpp` — `open_hint`; `cucascade/src/io/rest/rest_ioctx.cpp`, `cucascade/src/io/rest/rest_reactor.cpp`; `cucascade/src/io/cache/metadata_store.cpp`; `src/scan_manager/sirius_scan_manager.cpp`

**Config:** `scan_manager.rest.footer_probe_bytes` (default 512 KiB) — must cover the footer or the probe falls back to a body re-GET

### Zero-Copy from Pinned and Cached Tables (PR #881)

**Motivation:** When scan input is an already-resident pinned/cached host table, copying the data again on consumption is wasted work.

**Mechanism:** The pinned-table scan path moves host-pinned data to the GPU during prepare-for-processing (so the work is attributed correctly and bounded by the per-task reservation) and avoids copying out of cached tables when the batch can be consumed directly. A synchronization point after prepare-for-processing makes the prepare cost observable in logs and Quent.

**Code path:**
- `src/scan_manager/sirius_scan_manager.cpp` — cached-entry assignment (`try_assign_cached_entries`) and zero-copy resident-batch handoff
- `src/pipeline/gpu_pipeline_task.cpp` — prepare-for-processing synchronization
- `src/op/scan/sirius_gpu_scan_operator.cpp` — resident (cached) input path

### Partial-Read Prefetching Cache (PR #997)

**Motivation:** A read often overlaps the cache only partially. Treating a partial overlap as a miss re-reads bytes already pinned in the cache, and a prefetch-only cache never warms itself from ordinary reads.

**Mechanism:** The prefetching cache (now cuCascade's `fs_cache`) is chunk-granular (a fixed chunk size backed by a cuCascade pinned pool) and serves partial reads from cache while populating the cache on read, OS-page-cache style:
- On `device_read_async`, cached chunks are copied straight to the device buffer; the remaining chunks complete the read using pinned chunks in the cache. When the backend supports host-to-device reads, the coverage policy is `partial` so only the uncached chunks hit the backend.
- A read whose chunks are not yet cached can populate those chunk buffers as it reads (a piece the cache cannot load is read through the backend's own staging and left uncached), so a subsequent read of the same range is a hit.
- Chunk readiness uses a packed atomic state machine, and a background evictor returns chunks to the pool. Asynchronous results are delivered through the `exec::semi_future` primitive, which can be waited on or connected to an executor callback.

**Code path:**
- `cucascade/src/io/cache/fs_cache.cpp` — `device_read_async()`, partial-read + populate-on-read, evictor
- `cucascade/src/io/io_context.cpp` — `ioctx` cache integration and coverage policy
- `cucascade/include/cucascade/exec/semi_future.hpp` — async I/O completion primitive (re-exported by Sirius's `src/exec/semi_future.hpp`)

**Config:** the `cache` block under `executor.scan_manager` — `mode: cucs` builds it, `eviction` (`lru` / `idle`) picks what retires an idle chunk, and `eviction_threshold_fraction` / `min_prefetching_budget_fraction` size it

### Load-Balanced Scan Batch Coalescing (PR #997)

**Motivation:** Scan splits arrive sized by metadata-parse completion rather than by the configured batch size, so batches could come out smaller than requested, and multi-GPU runs need scan inputs spread across devices. Opportunistic prefetch hints issued in metadata-completion order also rob the head-of-line pipeline of lead time.

**Mechanism:** The scan manager creates a `load_balancing_scan_batch_coalescer` for each query. Each scan pipeline registers a per-pipeline slot holding a `batch_coalescer`, a `split_connector`, and a `balancing_strategy`. That query's sequencer task drains the slots in registration (execution) order: it coalesces each pipeline's splits to the requested batch size — independent of the configured max batch count — chooses a device via the balancing strategy, issues `fadvise(opportunistic)` / prefetch hints, and pushes the placed split onto the connector, advancing to the next pipeline only after the current one closes. The `balancing_strategy` interface stamps a `preferred_device_id` on each split (which the task creator honors); `round_robin_strategy` hands out GPUs via an atomic cursor and is the default.

**Code path:**
- `src/scan_manager/load_balancing_scan_batch_coalescer.cpp` — per-pipeline slots, sequencer loop, coalesce + place + push
- `src/scan_manager/balancing_strategy.hpp`, `src/scan_manager/round_robin_strategy.cpp` — device-distribution interface and default
- `src/scan_manager/split_connector.hpp` — blocking queue between the coalescer and the scan operator

**Config:** `scan_task_batch_size` is the requested coalesced batch size; `executor.scan_manager` sets the thread pool and the io reactor counts (`uring_n_reactors` / `rest_n_reactors`)

### Zone-Map Pruning on Pinned Chunks (PR #1154)

**Motivation:** Warm scans previously replayed every pinned chunk, including chunks that a filter
could not match. HOST-pinned chunks also paid an unnecessary H2D copy before being filtered out.

**Mechanism:** At pin time, Sirius runs one min/max reduction for each supported column in every
decoded chunk and stores the results with the pinned entry. This happens before GPU storage or
HOST conversion, so both tiers use the same capture path.

At cache-serve time, static pushed-down filters are checked with DuckDB's `CheckStatistics`.
Chunks proven unable to match are omitted from the cached scan plan; on the HOST tier this also
avoids their H2D copies. Runtime dynamic filters do not participate in this chunk-level pruning.

Unsupported types or filters and missing statistics keep the chunk. If all chunks are pruned,
chunk 0 is retained as a sentinel and emptied by the GPU filter so the pipeline still completes.

**Code path:** `src/pin_table.cpp` captures the statistics;
`src/scan_manager/pinned_chunk_stats.cpp` owns the statistics and safety checks; and
`src/scan_manager/sirius_scan_manager.cpp` builds and serves the survivor plan.

**Config:** zone-map capture and pruning are automatic and enabled by default. The advanced YAML
escape hatch `sirius.operator_params.enable_pinned_zone_map_pruning` gates both capture and
pruning; entries pinned while it is disabled remain statless until re-pinned. The direct DuckDB
session override is test-only. See [Pinned-table zone maps](scan.md#zone-maps) for limitations.
