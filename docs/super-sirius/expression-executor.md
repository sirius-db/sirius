# Expression Evaluator

This document covers GPU expression evaluation for FILTER, PROJECTION, and join operands.

## Overview

**File:** `src/expression_evaluator/expression_evaluator.hpp`

`expression_evaluator` evaluates expressions on the GPU using the Sirius AST type hierarchy (see [Sirius AST Type Hierarchy](#sirius-ast-type-hierarchy)). It provides two public table operations:

> **API boundary:** `sirius::ast::node` is the single expression currency at every operator, planner, and evaluator boundary. Operators own their expressions directly as `std::unique_ptr<sirius::ast::node>` (e.g. a projection's `select_list`, a table scan's `filter_expr`), and `sirius::join_condition` holds its `left`/`right` sides as `std::unique_ptr<sirius::ast::node>`. DuckDB expressions are translated to Sirius AST once, at the planner/scan boundary, via `sirius::ast::from_duckdb(duckdb::Expression const&)`. There is no wrapper type between DuckDB and Sirius's expression IR, so neither `duckdb/planner/expression/...` nor an opaque handle appears on the operator surface — only `sirius::ast::node`.

| Method | Purpose | Used By |
|--------|---------|---------|
| `evaluate(input)` | Projects: evaluates expressions and returns result columns with all rows | PROJECTION |
| `select(input)` | Filters: evaluates a boolean expression and returns only rows that pass | FILTER |

Both methods accept a `cudf::table_view` and return a new `cudf::table` with the result. The `rmm::cuda_stream_view` and memory resource are passed to the constructor and stored as members — they are not per-call arguments.

The evaluator can be constructed from a `duckdb::vector<std::unique_ptr<sirius::ast::node>>` (the full operator expression list), from a single `sirius::ast::node`, from a non-owning `sirius::ast::node const*`, or from a non-owning `std::vector<sirius::ast::node const*>`. The PROJECTION operator uses the non-owning vector form to pass only the entries that actually need evaluation, after pulling out pure BOUND_REF passthroughs that it exposes as zero-copy views (see [operators](operators.md)). `evaluate()` returns one output column per supplied expression, in order. Unsupported expressions never reach the evaluator: the plan builders reject any expression that `from_duckdb` cannot translate during GPU plan construction (throwing `NotImplementedException`, which triggers the transparent CPU fallback — see [Physical Plan Generation](physical-plan-generation.md)). A null slot in the evaluator's expression list therefore indicates a planner bug, and the evaluator throws `sirius::internal_exception` as a defensive backstop rather than dereferencing it.

## Native expression consumers

Operators inspect and evaluate the Sirius AST directly. `node::return_type()`
provides logical types, and `ast::visit_references` visits references through all
child expressions, including casts. Reference collection preserves column indices;
consumers deduplicate them within each input's index space. Hash joins use these
sets for mixed-join reference-overlap checks and residual validity columns.
A direct-reference check is stricter than traversal: finding a reference beneath
a cast does not make the expression eligible for direct-column dynamic filtering.

DuckDB translation is an input boundary, not an execution dependency. CPU fallback
uses separately preserved DuckDB planning state and a prepared CPU plan (see
[Physical Plan Generation](physical-plan-generation.md)); it does not reconstruct
DuckDB expressions from the Sirius AST. Type, value, and comparison adapters remain
available at interfaces that require DuckDB types.

### Shared hash-join key preparation

`materialize_expression_join_keys` in
[`sirius_physical_hash_join.cpp`](../../src/op/sirius_physical_hash_join.cpp)
prepares join operands in child projections. Direct references must match their
input schema. Each operation, including a cast of a reference, becomes a hidden
projection column evaluated by the native evaluator; its condition operand becomes
a reference to that column. Projection maps keep these hidden columns out of the
visible result. Both the comparison-join planner and the hash-join constructor use
this preparation boundary, so direct native construction has the same contract.

The join publishes prepared key descriptors containing left and right column
indices, a common cuDF type, and whether the condition is a hash equality key.
Operands with different physical types are rejected. Partitioning consumes these
descriptors rather than interpreting expressions independently. It uses all prepared
equality keys, including null-safe keys routed to the mixed-join predicate; the join
hash table uses the descriptors marked as hash keys. Predicate routing retains the
distinction between ordinary equality and `IS NOT DISTINCT FROM`.

Both partitioning and hash joining use
[`restore_prepared_key`](../../src/op/key_preparation.hpp) to restore
narrowed carriers to the prepared type before hashing. This shared representation
is a correctness requirement: equal numeric values in different physical types can
hash differently, sending matching rows to different partitions. Carrier restoration
is distinct from evaluating a SQL cast; see
[Compressed Materialization](compressed-materialization.md).

### Nested-loop operands and conversion semantics

[`sirius_physical_nested_loop_join.cpp`](../../src/op/sirius_physical_nested_loop_join.cpp)
reuses a direct input column only when its physical type matches the reference's
logical type mapped to cuDF. Other operands, including references to narrowed
carriers, pass through the native evaluator on the join's stream and memory resource.
Evaluated tables and cuDF AST operand storage remain alive for the join call.

A cast is an operation with a target type, `try_cast`, and `cast_kind`, not a
transparent reference wrapper. Native evaluation preserves nested conversions and
the distinction between semantic casts and carrier restoration. In particular,
semantic timestamp conversions use the checked conversion behavior described under
[Temporal semantics](#temporal-semantics).

Each condition evaluates its own operands. Repeated expressions can therefore incur
repeated evaluation and allocation. Sharing results requires proven expression
identity or equivalence; a hash value alone cannot establish that two operands have
the same meaning.

## Sirius AST Type Hierarchy

**Files:** `src/expression/ast/node.hpp`, `src/expression/ast/*.hpp`

`sirius::ast::node` is a `std::variant`-based sum type over all Sirius expression node kinds. It is the sole expression representation passed across operator, planner, and evaluator boundaries, and the type the evaluator dispatches on via `std::visit`.

```cpp
struct node {
  using variant_t = std::variant<reference,
                                 constant,
                                 comparison,
                                 conjunction,
                                 between,
                                 case_expr,
                                 cast,
                                 unary_op,
                                 coalesce,
                                 in_list,
                                 function_call,
                                 aggregate>;
  variant_t v;
};
```

The alternative order is part of the ABI: `std::variant` indexes by position and downstream dispatch depends on it, so new alternatives are appended at the end. `node` is move-only. Children are stored as `std::unique_ptr<node>` inside each alternative struct, making the tree recursive without incomplete-type issues. Every alternative must implement `cudf_ast_op_count() const`, `return_type() const` (returning `sirius::logical_type`) and `to_string() const`, all enforced by concepts and `static_assert`s at the variant declaration. `node::to_string()` renders an expression in the shape of DuckDB's `Expression::ToString` (`#<column>` references, SQL literals), for plan display; binary operator functions print infix (`add(#0, 3)` prints as `(#0 + 3)`), as Sirius keeps no `is_operator` flag; `join_condition::to_string()` renders one join condition the same way. `node::return_type()` dispatches to the active alternative via `std::visit`, so the evaluator reads each expression's result type natively from the Sirius AST — the output cuDF type in `post_process` and the BOOLEAN assertion on the filter path both come from `return_type()`, with no round-trip through DuckDB types.

| Alternative | Sirius type | Typical source |
|-------------|-------------|----------------|
| `reference` | `sirius::ast::reference` | Column reference (`BoundReferenceExpression`) |
| `constant` | `sirius::ast::constant` | Literal value (`BoundConstantExpression`) — payload stored as `sirius::value` |
| `comparison` | `sirius::ast::comparison` | `=`, `!=`, `<`, `>`, `<=`, `>=`, `IS NOT DISTINCT FROM` |
| `conjunction` | `sirius::ast::conjunction` | `AND`, `OR` |
| `between` | `sirius::ast::between` | `BETWEEN … AND …` |
| `case_expr` | `sirius::ast::case_expr` | `CASE WHEN … THEN … ELSE … END` |
| `cast` | `sirius::ast::cast` | `CAST(x AS T)` |
| `unary_op` | `sirius::ast::unary_op` | `NOT x`, `x IS NULL`, `x IS NOT NULL` |
| `coalesce` | `sirius::ast::coalesce` | `COALESCE(a, b, 0)` |
| `in_list` | `sirius::ast::in_list` | `x IN (1, 2, 3)` |
| `function_call` | `sirius::ast::function_call` | Named function (`YEAR`, `UPPER`, `concat`, etc.) and arithmetic (`a + b`, `-x`) — `sirius::function_id` enum |
| `aggregate` | `sirius::ast::aggregate` | Aggregate function (`SUM`, `COUNT`, etc.) — `sirius::aggregate_id` enum |

**Translation boundary:** `sirius::ast::from_duckdb(expr)` produces a `sirius::ast::node` from a `duckdb::Expression`. This happens once at plan time in the plan builders (and at the scan boundary for pushdown filters); the resulting node is owned by the operator and never re-translated. A cast between equal DuckDB types that DuckDB bound to a no-op, and that no other rule declines, translates to its child: DuckDB can wrap a literal argument in one (for example a `LIKE` pattern), which the evaluator must still see as a constant.

**Key files:**

| File | Purpose |
|------|---------|
| `src/expression/ast/node.hpp` | `sirius::ast::node` variant definition |
| `src/expression/ast/from_duckdb.hpp` | `sirius::ast::from_duckdb` — DuckDB → Sirius AST translator |
| `src/expression/ast/utils.hpp` | AST tree utilities — `visit_references`, `clone`, `substitute_references` |
| `src/expression/value.hpp` | `sirius::value` — typed constant payload (INT8–DECIMAL128, VARCHAR, TIMESTAMP, …) |
| `src/expression/function_id.hpp` | `sirius::function_id` closed enum of supported functions |
| `src/expression/aggregate_id.hpp` | `sirius::aggregate_id` closed enum of supported aggregates |
| `src/expression/join_condition.hpp` | `sirius::join_condition` — `{left, right, comparison}` with AST-node sides |

## Execution Strategies

**File:** `src/expression_evaluator/expression_evaluator_strategy.hpp`

The evaluator supports four strategies, selected via `policy.strategy` in the `expression_query_policy` constructor argument:

| Strategy | How it executes | API |
|----------|-----------------|----------|
| `MATERIALIZE` | Materializes intermediate results as `cudf::column`s. Floating comparisons use small interpreted ASTs for NaN semantics; this strategy never selects AST JIT. | `cudf::unary_operation`, `cudf::binary_operation`, `cudf::compute_column` |
| `AST_INTERPRET` (default) | Builds a `cudf::ast::tree` and interprets it with a single monolithic kernel. | `cudf::compute_column` |
| `AST_JIT` | Builds a `cudf::ast::tree` and JIT-compiles it into a fused kernel. | `cudf::compute_column_jit` |
| `NVRTC_JIT` | Compiles the Sirius expression trees directly into one CUDA `__global__` kernel per projection list or filter predicate (see [NVRTC_JIT kernels](#nvrtc_jit-kernels)). | NVRTC via `codegen::jit::KernelCache` |

### NVRTC_JIT kernels

**Files:** `src/expression_evaluator/nvrtc/`. `supportability.cpp` plans what compiles;
`translation_context.cpp` emits per-row CUDA statements over `(value, valid, overflow)` Register
Values; `kernel_abi.cpp` derives both the kernel signature and the `cuLaunchKernel` argument
array from one parameter table; `constant_list.cpp` decides which values of an IN list travel as a
Constant List and encodes them; `sink_launch.cpp` compiles, launches through `kernel_launches`
and reads status back; `poison_mask.cpp` carries Overflow Poison between kernels;
`project_sink.cpp` and `filter_sink.cpp` wrap the statements in the `ProjectSink` and
`FilterSink` kernels. The device runtime the kernels are compiled behind lives in
`device_runtime/*.cuh` (embedded at build time and also compiled by nvcc as a syntax check), and
the optional fragments that only the kernels using them are compiled behind in
`device_runtime/optional/*.cuh`.

- **Compile planning.** Before any GPU work, `plan_project_sink` / `plan_filter_sink` walk the
  expressions once and return either no plan (the expressions take the materialize path) or a
  `compile_plan`: the roots one kernel computes (a projection's other roots, such as a VARCHAR
  output, take the materialize path), compiled directly, or after first evaluating the named
  Materialization Boundaries (`upper`, `concat`, string and temporal casts, ...) into columns
  appended to the input. Each boundary is planned as a column of its declared type, which its
  evaluated column has, so after evaluation only a STRING column's offset width is checked
  (`is_supported_boundary_column`). A projection list is planned once, whether or not every root
  compiles, and the per-subexpression retry in `evaluate(node, MATERIALIZE)` costs one host walk
  when it fails. A kernel that this retry compiles, for the input of a Materialization Boundary
  or for part of an expression that no fused kernel computes, is a Nested Kernel. Each boundary
  is evaluated together with its Poison Mask (see "Poison Scopes" below), and a boundary whose
  mask is not empty is bound with one more kernel parameter. Like the nullability of an input
  column, whether a boundary has poisoned rows is therefore part of the kernel source: the
  kernel that reads a poisoned boundary is a kernel of its own, compiled only once poison has
  occurred.
- **Kernel shape.** Blocks of 256 threads process a tile of rows, each thread handling several
  rows (4 per thread for projections, 16 for filters) so every thread has several memory requests
  in flight. A projection thread's rows are strided by the block width and a filter thread's by
  the warp width (a filter warp covers 512 consecutive rows, 32 per item), which keeps loads and
  stores coalesced. A projection kernel holds one copy of the row body and never checks
  `row < num_rows` around it: an item past the end of the batch evaluates the last row again,
  which stores the same bytes and raises the same Overflow Poison as that row's own thread, and
  only the validity words tell such an item apart. A filter kernel holds two copies of the row
  body: full tiles run an unguarded one and only a tile cut short by the end of the batch checks
  `row < num_rows`. Neither kernel forces a row body to be unrolled: the item loops over full
  tiles carry no unroll pragma, so unrolling is the compiler's choice and a large body (a LIKE or a
  long OR chain of string comparisons) is not forced through it once per item. The
  filter's partial-tile loop runs in at most one block per batch and is marked never to be
  unrolled. The speed of a light body rests on that choice, which was measured on NVRTC 13.4: it
  unrolls a comparison or two, and the same body kept rolled ran about twice as long, so
  re-measure the kernel time of the `LC_conj1` and `F03_rare_1pct` benchmark cases when the CUDA
  toolkit changes. It keeps a body of one to three string equalities rolled, and such a filter's
  kernels take 14 to 50 % longer than under a forced unroll. Forcing the unroll is no remedy: a
  LIKE or a long chain of string comparisons then takes several times longer to compile and to
  run.
- **Null masks.** Input validity bits are loaded independently of the payload (a null row's slot
  still exists). A nullable output stores its payload for every row, valid or not. Its validity
  words come from one `__ballot_sync` per warp and row group, in which an item past the end of
  the batch votes invalid. Valid rows are counted per warp in registers and reduced once per
  block, and a block adds the rows it holds that are not valid to the null count, so a block
  without nulls issues no atomic. A column with no nulls in the batch, and any expression over
  such columns and non-NULL constants, is statically non-null: no mask is allocated and no null
  count is read back.
- **Overflow Poison.** An operation sets a Register Value's `overflow` bit only by propagating an operand's poison, or from its own computation over operands that are all valid and unpoisoned; a NULL value's payload never decides overflow. Every function in `device_runtime/*.cuh` and every statement `translation_context.cpp` emits keeps this invariant (`reg_val` in `device_runtime/reg_val.cuh` states it for new code), so poison always comes from an Evaluated Operation. The arithmetic and the numeric casts of the device runtime compute every row and apply the invariant to the flags (`operation_result`) instead of returning early for a NULL or poisoned operand: a branch per operation made a chain of them slower. The payload of a NULL or poisoned value is therefore unspecified, a nullable output column holds such payloads under its NULL rows, and whatever reads a payload is defined for every bit pattern: integer arithmetic wraps, a division runs with the divisor 1 where the hardware operation is undefined, and a float-to-integer conversion out of range converts 0. A DOUBLE or FLOAT division divides 1 by 1 on a NULL row: a column load gives a NULL the payload 0, and the hardware division takes a slow path for a zero operand that every other row of the warp waits for. The `ProjectSink` and `FilterSink` kernels therefore act on every poison that reaches them, whatever the value's final validity: `n + abs(x)` with `n` NULL raises, as rule 2 of [SQL errors](#sql-errors) requires. Poison is kept away only where DuckDB does not evaluate an operation: CASE and COALESCE skip a branch the row does not select, and AND or OR in a filter predicate or CASE WHEN condition skip an operand that can raise on the rows the earlier operands already decide (rule 1 of [SQL errors](#sql-errors)). The AND of a Filter Set also drops a filter's poison on the rows another filter of the set excludes (see "Filter Sets" below). TRY clears the bit, and TRY_CAST clears it only for its own conversion.
- **Poison Scopes.** The kernel of a projection list or of a filter predicate raises the poison that reaches its sink, because DuckDB evaluates every row of it. A Nested Kernel must not: the guard that excludes some of its rows may be evaluated elsewhere, as in `CASE WHEN k <> 0 THEN CAST(n % k AS VARCHAR) ELSE 'none' END`, whose CASE the materialize path evaluates. `expression_evaluator` therefore evaluates each guarded part of an expression in a Poison Scope.
  - *Report.* A Nested Kernel launched while a scope is current raises nothing and writes a Poison Mask (`poison_mask.hpp`), one bit per row from one warp ballot per item, as the validity words are written. The scope collects the masks of everything evaluated in it, so the row-wise materialize handlers pass poison on with no code of their own.
  - *Select.* The materialize-path guards keep a part's mask only on the rows DuckDB evaluates the part for (`poison_mask::select`). CASE keeps a THEN where its WHEN is TRUE, and a WHEN or the ELSE where no earlier WHEN was. COALESCE keeps a later child where the result is still NULL. An AND or OR evaluated as a condition (`operand_position::condition`: a WHEN, or a filter predicate that no `FilterSink` kernel computes) keeps a later operand where the earlier ones leave the row undecided; when a kernel can compute the whole AND or OR, it is one Nested Kernel translated with `produce_condition` instead. The AND of a Filter Set that no kernel computes keeps the united masks of its filters where every filter is TRUE or poisoned (see "Filter Sets" below).
  - *Bind.* A Materialization Boundary is evaluated in a scope of its own. Its mask becomes the `overflow` bit of the boundary's Register Value in the consuming kernel, whose CASE, COALESCE, TRY and condition AND or OR treat it like poison raised in the kernel itself.
  - *Raise.* Poison delivered where no scope is current is on a row DuckDB evaluates, and raises.
  - *Safety.* Only a guard drops poison, so a guard that lacked its selection would raise for rows DuckDB skips and never hide an error. Outside a kernel too, the value and the validity at a poisoned row are unspecified: the row either raises or is discarded by the guard that dropped its poison.
  - *Cost.* A kernel that runs outside every scope, and a Nested Kernel whose outputs cannot overflow, are the kernels they were without scopes. A reporting kernel with an output that can overflow takes one more parameter and stores one more word per warp and item. Measured on a GB300 with NVRTC 13.4 over 16M rows, the two kernels of `B04_boundary_over_checked_add`, of which one reports, take 56.5 us instead of 55.7 us and compile in 61.8 ms instead of 59.5 ms, and those of `B05_varchar_case_checked_arm` take 39.2 us instead of 37.5 us and compile in 58.3 ms instead of 56.0 ms. With no poison in the batch a scope costs the host a pointer swap and two empty checks, under every strategy. Poison in the batch costs the cuDF operations of the selections and at most one more compile per poisoned boundary: `B06_varchar_case_guarded_overflow`, whose guard excludes the 46 % of the rows that overflow, takes 2.04 ms, against 1.53 ms for `B05` and 1.93 ms under `MATERIALIZE`.
- **Filter Sets.** The predicate of a scan is the AND of its Filter Set: the filters DuckDB pushed into the scan. DuckDB runs them as separate filters, cheapest first by a static cost estimate (`ExpressionHeuristics::GetInitialOrder`), each on the rows the earlier ones kept, after skipping whole row groups by zone map. The plan shows Sirius neither that order nor the zone maps, and a Sirius scan applies parts of the set early in an order of its own (reader pushdown, filters the decoder applies, the residual). A filter therefore counts only on the rows that no other filter of the set excludes, whatever the order: a row raises exactly when it carries Overflow Poison in at least one filter and no filter excludes it, where a filter excludes a row on which it is not TRUE and not poisoned. If the GPU raises, the row is poisoned in at least one filter and TRUE in the others, so DuckDB reaches a poisoned filter on that row in every order of the set and raises too, unless something outside the set excludes the row first (see "What it does not cover" below).
  - *Who decides.* A scan constructs its `expression_evaluator` from a `filter_set_predicate` wherever the predicate is built from DuckDB's table filters or is what a scan stage left of them: `sirius_physical_table_scan`, `duckdb_native_gpu_ingestible`, the residuals of `parquet_scan_core` and of the cached dynamic-filter program, and the `sirius_physical_filter` that the planner splits off a scan for column types the source cannot filter (`is_filter_set`). The evaluator then evaluates the predicate at `operand_position::filter_set`. A `sirius_physical_filter` built from a DuckDB FILTER operator is not a Filter Set: DuckDB runs its operands in their written order, and so does Sirius.
  - *In a kernel.* `translation_context::produce_at` joins the filters with `eval_kleene_and` until one of them can overflow, exactly as a condition does: before that filter the accumulator carries no poison, and the filter itself runs only where the earlier ones are TRUE. From the next filter on, the accumulator's poison no longer decides the row, so the filters are joined with `filter_set_and`, which is FALSE where either side excludes the row and otherwise TRUE with the poison of both, and a later filter that is skipped for decided rows is skipped where `filter_set_excludes` holds. The two helpers are the optional fragment `filter_set`. A kernel therefore differs from the condition's only where a filter that can overflow is followed by another filter; every other predicate, FILTER operator, CASE and projection compiles to the same source as before. An AND directly under the set's AND belongs to the set. An OR, and every AND or OR inside a filter, is a condition.
  - *On the materialize path.* Where no kernel computes the AND, `expression_evaluator::evaluate_filter_set` evaluates every filter over all rows in a Poison Scope of its own, counts a filter as TRUE on its own poisoned rows (`poison_mask::true_where_poisoned`), and delivers the united masks on the rows where the AND of the filters is TRUE.
  - *What it does not cover.* The other strategies do not report Overflow Poison, and neither does a materialize-path operation that checks its whole input itself: it throws. The predicate then evaluates again, each filter on the rows the others keep, and raises only if every order of the filters does (see "Conditional evaluation and row-dependent errors" below). A row that DuckDB excludes only by the filter it derives from the other side of a join while the query runs still raises: DuckDB runs that filter in the scan before every other, but it is not part of the Filter Set (`decompose_table_filters` drops DuckDB's optional and dynamic filters), and Sirius applies its own dynamic filter after the scan's predicate or builds none. `SELECT w.id FROM w JOIN u ON w.id = u.uid WHERE CAST(w.p AS INTEGER) = 100 AND u.tag = 'a'` returns rows in DuckDB when the cast overflows only on rows of `w` that join no row with `u.tag = 'a'`; the GPU raises and CPU Replay answers the query.
- **Division by a power of ten.** `round(x, n)` with `0 <= n <= 38` and a DECIMAL to DOUBLE cast whose operands are exact (see the next item) divide by a constant power of ten. `div_by_pow10` multiplies by the reciprocal, which the compiler folds, and corrects the product with two fused multiply-adds, which gives the correctly rounded quotient, bit for bit that of the hardware division it replaces. `translation_context` prints ROUND's modifier into the source for that, so kernels that differ only in the precision are compiled separately. The modifier is the `std::pow(10, n)` DuckDB computes, which from 10^23 on is not always the double nearest to the power; the casts use the nearest one, as DuckDB's casts do.
- **DECIMAL to DOUBLE or FLOAT.** The cast returns the value nearest to the exact decimal, ties to even, as DuckDB does (`eval_cast_dec_to_float`). `translation_context` passes the scale and no power of ten: the device runtime owns every power of ten the result depends on. Where the integer and 10^scale are both exact in the destination type (a magnitude of at most 2^53 and a scale of at most 22 for DOUBLE, 2^24 and 10 for FLOAT), one division of the two is the nearest value. A DECIMAL of at most 15 digits (7 for FLOAT) always is, so its kernel holds nothing but that division. Any other DECIMAL is compiled behind the optional fragment `optional/decimal_to_float.cuh`: `translation_context` decides that from the declared precision and prints the decision, not the precision, so casts that differ only in the precision share a kernel. There the division runs on every row without a branch, so that the compiler shares it between casts of the same value, and only a row whose integer is not exact calls `pow10_quotient`, which divides the integer by 5^scale bit by bit into a quotient three bits wider than the destination's significand and rounds once. That function is not inlined and its loop is not unrolled. A kernel compiled behind the fragment takes longer to compile than the division alone did (measured on NVRTC 13.4: a kernel with nothing but the cast 50 ms instead of 41 ms for a 64-bit DECIMAL and 45 ms instead of 32 ms for a 128-bit one, and the `DS02`, `DS36`, `DS47` and `DS53` benchmark cases 4 to 18 ms more), runs as fast as before where every row takes the division, and about nine times as long where every row takes `pow10_quotient` (`P23_dec3825_to_double`, 1124 us instead of 129 us for 16M rows). Two differences from DuckDB remain. A value with more digits than its declared precision (see the limits below) can take the single division with an integer the destination rounds, and then the last bit can differ. A 128-bit integer at scale 0, a HUGEINT included, converts directly, where DuckDB adds its two rounded halves, so the last bit can differ from a magnitude of 2^64 on.
- **DOUBLE or FLOAT to DECIMAL.** The cast multiplies by 10^scale, rounds half away from zero and then requires the rounded value to lie strictly inside +/- 10^precision, as DuckDB's `DoubleToDecimalCast` does: `CAST(1.5 AS DECIMAL(9,0))` is 2, and `999999999.5` does not fit a DECIMAL(9,0). `translation_context` prints both powers as the literals `1e<scale>` and `1e<precision>`, which the device compiler rounds to the nearest double, the double DuckDB's own literals are; the host computes neither. After the one multiplication `eval_cast_float_to_dec` works on the bits of the product in integer arithmetic (`optional/float_rounding.cuh`): on the GPU measured (GB300) a double-precision instruction per row adds up to a third of the time a kernel takes to load and store the rows, and `round`, two comparisons and a conversion are five of them (`P24_double_to_dec182` takes 67 us for 16M rows this way and 177 us with them). A cast to HUGEINT (`eval_cast_float_to_hugeint`) rounds half to even in the same way. The `MATERIALIZE` and cuDF AST strategies hand these casts to cuDF, which truncates and does not check the range, so under them they return different values.
- **Floating-point results.** By default the kernels are compiled with `-fmad=false` (`CompileOptions::fuse_multiply_add`), so the compiler never contracts a multiplication and an addition or subtraction of its product into one fused multiply-add. The fused operation rounds once where DuckDB and the cuDF strategies round twice, and whether the compiler fuses depends on the shape of the kernel, so with it a DOUBLE or FLOAT result would vary with the surrounding expression and the nullability of its inputs. The `nvrtc_jit_fuse_multiply_add` setting (off by default) lets the compiler fuse: multiply-add chains over DOUBLE or FLOAT run faster, and their results, with everything computed from them, can differ from DuckDB and from the other strategies as [Setting the strategy](#setting-the-strategy) describes. The choice is a compile option, so it is part of the kernel's identity in every cache and a kernel built one way never serves the other. The explicit `fma` calls of `div_by_pow10` are fused either way.
- **Decimal addition.** A DECIMAL addition or subtraction whose operands are at the result's scale and no wider than its carrier is the checked integer operation in that carrier, with no 128-bit intermediate.
- **Limits of DECIMAL and HUGEINT `+`, `-` and `*`.** A sum, difference or product raises where its result leaves its SQL type. `translation_context` passes the lowest and the highest value of that type to `eval_dec_add`, `eval_dec_sub` and `eval_dec_mul`. A DECIMAL(P,S) holds fewer than 10^P in magnitude, which is less than its carrier holds: a DECIMAL(18,0) product of 10^18 raises although it fits 64 bits. A HUGEINT holds everything its 128-bit carrier holds, so `6e37 + 6e37` returns its 39 digits and a sum or difference raises only past the carrier. A 128-bit product follows DuckDB's `Hugeint::TryMultiply` (`checked_mul128`), which multiplies the magnitudes of the operands and raises for a product of 2^127 or more: the lowest value is a product only of itself by 1, and `-2^126 * 2` raises although the carrier holds -2^127. A cast to or from HUGEINT is an integer cast, selected from the SQL type and not from the DECIMAL128 carrier (`cast_class_of`): a DOUBLE or FLOAT rounds half to even and converts where the rounded value lies strictly between -2^127 and 2^127, as DuckDB's `Hugeint::TryConvert` accepts it. For a HUGEINT, and for a DECIMAL whose result precision DuckDB clamped to 18 or 38 digits, these limits are exactly where DuckDB raises. DuckDB does not check any other DECIMAL result, which operands within their declared precisions cannot exceed; Sirius checks it too, so it is stricter than DuckDB only for an operand that holds more digits than its type, and CPU Replay answers that. Such operands exist: nothing holds a column to its declared DECIMAL precision, and the materialize path, a scan, and the DECIMAL division, modulo and ROUND of this evaluator all pass on whatever the carrier holds. Negation and `abs` pass them on as well: they raise only for the lowest value of the carrier, for a DECIMAL too, whose storage integer DuckDB negates without looking at the precision.
- **Division by zero.** `//` in every type, and `%` and Sirius's own `/` in the integer and DECIMAL types, raise for a zero divisor, as DuckDB does under its default `error_on_division_by_zero = true`: a row whose operands are both valid carries Overflow Poison, so CPU Replay returns DuckDB's error and TRY returns NULL. The evaluator does not read `error_on_division_by_zero`. With it off DuckDB returns NULL for such a row, and the query still gets DuckDB's answer, through CPU Replay. A DOUBLE or FLOAT `/` or `%` follows IEEE 754 and returns an infinity or NaN, as DuckDB does under its default `ieee_floating_point_ops = true`; with that setting off DuckDB raises or returns NULL instead, and Sirius, which does not read it, still returns the IEEE value. For the materialized checks on `//` and `%`, see [Division and modulo](#division-and-modulo).
- **AND, OR and IN.** Only a later operand that can raise a SQL error has to run on exactly the
  rows where DuckDB evaluates it. Any other later AND or OR operand or IN list value changes no
  result wherever it runs, so `translation_context::skips_decided_rows` chooses by cost alone.
  Input loads are unconditional, so a branch around an operand saves only the work on its
  Register Values, and only in a warp whose 32 rows are all decided. An operand that only tests
  fixed-width inputs (comparisons, BETWEEN, IN and IS NULL over columns and constants, and AND,
  OR and NOT of those) has next to no such work and runs on every row without a branch: with the
  branch, the predicate kernel of the `F01_q6_pred` benchmark case took 74 us instead of 56 us at
  16M rows and that of `DS28_q28_filter` 125 us instead of 57 us. An operand that computes a
  value (any other node whose result is not BOOLEAN, such as arithmetic, a cast, a date part or a
  CASE) or reads a string, whose bytes the device runtime walks in a loop, is skipped for the
  decided rows: `LG_rare_and_costly`, whose first operand leaves 1 % of the rows undecided, takes
  202 us with the branches and 681 us without. The branch is a loss where few warps are fully
  decided: `H16_q16_filter_part` takes 245 us with its string operands skipped and 218 us with
  every operand run on every row. The search of a Constant List (see below) is skipped for the
  decided rows as well. Behind an operand that leaves 1 % of the rows undecided, a filter by a
  list of 2000 integers takes 211 us with the branch and 294 us without, and one by 64 integers
  107 us and 128 us (`LI_and_sel_01_int32_*`). Behind one that leaves half of the rows undecided
  the long list still gains (277 us and 301 us) and the short one loses (159 us and 135 us,
  `LI_and_sel_50_int32_*`).
- **Constants** travel as kernel parameters so one compiled kernel serves every literal value;
  only a constant's NULL-ness, the precision of a ROUND and the number of values an IN list
  compares one by one (at most the inline limit of **Constant Lists** below) are baked into the
  source. Overflow
  and the null counts are read back once per evaluation through a pinned staging slab
  (`kernel_launches::read_status_words`), which is the one host synchronization of an
  evaluation; a projection whose outputs are statically non-null and cannot overflow does not
  synchronize at all. Binding a string column reads nothing from the device: the end of its
  characters is derived in-kernel from `offsets[num_rows]`.
- **Overflow messages.** The status words say only that Overflow Poison reached the NVRTC Sink. `translation_context` records each Overflow Site it emits outside TRY, other than a TRY_CAST's own conversion, and the sink names it in the error it raises with `raise_overflow` (`Overflow in NVRTC evaluation of abs(INTEGER) -> INTEGER`), or lists up to four candidates when the kernel holds several distinct sites. The error reads `Overflow or division by zero` when one of them is a division or modulo. A Nested Kernel that reports its poison hands its sites on with the Poison Mask, so the kernel or `expression_evaluator` step that finally raises names the operations of the kernels below it too. The record stays on the host: the kernel source, its registers and its cache key do not change.
- **String constants** are passed as a device pointer and a length (`c_N_ptr`, `c_N_len`). A
  kernel's string constants are concatenated into one pool, which the query's
  `nvrtc::constant_pool_cache` (in the `expression_query_caches` shared through the pipeline
  build context) uploads once per device, on a stream of its own; each launch's stream waits for
  that upload on the device, so a batch neither allocates device memory for its constants nor
  copies them or blocks the host on them. Each copy is charged to its device's GPU memory space,
  not to the reservation of the task that first needed it, and is freed when the query ends, on
  the cache's stream once every launch that read it has finished, without a host wait. An upload
  that fails raises in the acquisition that ran it and leaves no entry behind; the acquisitions
  waiting for that copy upload the pool again, so none waits on an upload nobody is running.
  The pool also holds the kernel's Constant Lists, after the string constants, each behind the
  zero bytes that bring it to the alignment of its elements (16 bytes for DECIMAL128); the device
  copy starts at a multiple of 256 bytes. The pool of a kernel without Constant Lists is its string
  constants alone.
- **Constant Lists.** DuckDB compares the probe of an IN list with every value by equality and joins the results with a Kleene OR (Sirius disables DuckDB's `IN_CLAUSE` rewrite, so every list arrives whole). A kernel that does the same in one statement per value grows with the list: 2000 INTEGER values are 1.4 MB of source that takes 15 s to compile and 4.3 ms to run over 16M rows, 400 strings take 8 s to compile and 348 ms to run, and every list length is a kernel of its own. `partition_in_list` (`constant_list.hpp`) therefore splits a list. The non-NULL constants that have exactly the cuDF type of the probe's Register Value form a Constant List when there are more of them than `constant_list_inline_limit`: `kernel_arguments` encodes them (`encode_constant_list`) into the kernel's constant pool, and the kernel takes their address and count (`l_N_ptr`, `l_N_len`) and searches them with one call of `eval_in_constant_list`. Every other value (a NULL, an expression, a constant of another type, and the constants of a list at or below the limit) is compared in a statement of its own, and the search is one more operand of the same Kleene OR, so NULLs, NOT IN, Overflow Poison and the rule that every value that can raise runs on every row need nothing new. Of several NULL constants only the first is compared. Neither the values of a Constant List nor their number are in the kernel source, so all long lists over one probe share a kernel: as a Constant List the 2000 values take 99 ms to compile, 165 KB of source and 0.29 ms to run, and the 400 strings 0.16 s and 0.58 ms.
  - *Layout.* A list is a block of its distinct values in ascending order (`encoded_constant_list` in `constant_list.hpp` gives the order and the bytes of each type). A block holds no address, so equal lists are one pool entry however the SQL text orders or repeats the values. A fixed-width list is read by a branch-free binary search (`constant_list_contains` in `device_runtime/arithmetic.cuh`): every row takes the same steps, and a NULL or poisoned probe, whose payload is unspecified, is a valid search key. A STRING list is searched by length and then by bytes (`device_runtime/string.cuh`); a NULL or poisoned probe is not searched.
  - *Inline limits.* A list is compared value by value up to 24 constants, 8 for DECIMAL128 and for STRING, and 4 for DOUBLE. A fixed-width limit is the longest list whose comparisons took no longer than the search of a list one value longer, in a filter over 16M rows on a GB300 with NVRTC 13.4 (comparisons and search in us): INTEGER 97 and 108 at 16 values, 120 and 120 at 24, 135 and 121 at 32; BIGINT 122 and 134 at 16, 145 and 136 at 24; FLOAT 234 and 233 at 24; DECIMAL128 104 and 115 at 6, 118 and 116 at 8, 139 and 128 at 12; DOUBLE, whose equality is three double-precision comparisons, 182 and 241 at 2, 320 and 311 at 4, 472 and 373 at 6. For strings the faster form depends on the data, because a comparison ends at the first difference, which is often the length: with every list value as long as the probe (`LI_str_*`) the search is ahead from 4 values (269 and 254 us) and takes 307 us instead of 434 us at 9, while a prototype in which no list value had the probe's length measured the search 9 to 13 % behind for 2 to 7 values. The limit of 8 keeps the string lists of TPC-H compared value by value. The kernel of a list at or below its limit has no Constant List parameter and no search. The `LI_*` benchmark cases hold both sides of every limit; re-measure them when the CUDA toolkit or the GPU changes.
  - *Host cost.* Each launch partitions the list, sorts and encodes its constants and looks the pool up by its bytes, which is O(n log n) and about 0.1 ms for 2000 integers (an evaluation over 1M rows takes 157 us, against 69 us for 64 values). Each value compared in the kernel costs the host about 2 us per evaluation to translate, which is what a list just above a limit saves.
- **Kernel lifetime.** A sink launches its kernels only through `nvrtc::kernel_launches`
  (`sink_launch.hpp`), which keeps each kernel loaded until its launch has completed, on every
  path out of the sink and whatever the caches drop. Giving up a kernel's last handle unloads its
  library, a call the CUDA driver holds back until the work queued on the device's other streams
  has completed (measured on driver 595.91: 301 ms behind a stream held for 300 ms).
- **Filters.** A filter warp votes once per item with `__ballot_sync`, and lane `i` keeps the
  ballot word of item `i` in a register, so the item loop writes no memory and a warp's 16 words
  cover consecutive rows. A one-tile batch writes its survivors from those registers in a single
  pass. Any other batch takes two launches. The predicate kernel stores each warp's ballot words
  (one coalesced store) and a survivor count per tile, and adds that count to the total of the
  tile's group of 256 tiles. The scatter kernel, whose warps load their 16 words back into
  registers, writes the surviving row indices in ascending order with coalesced stores: a block
  finds where its tile's survivors start by summing the totals of the groups before its own and
  the counts of the tiles before it in its group, so no tile waits for another and no launch runs
  a prefix sum over all tiles. The block of the last tile publishes the survivor total. The
  survivors feed `cudf::gather` (or are returned to late materialization).
- **Strings** are `str_view{ptr, len, limit}` registers; `limit` bounds word-at-a-time loads:
  `load_bounded_word` loads no byte at or after it and reads the buffer's last, cut-short word
  with narrower aligned loads, so the matchers need no padding after a column's characters.
  `%lit1%...%litN%` LIKE patterns and `contains` use a SWAR digram matcher (the literal
  descriptor is a kernel parameter) when the `like_swar_fastpath` setting is on, classified once
  per query through the query's shared LIKE cache and capped at eight descriptors per kernel;
  other patterns use a byte-wise backtracking matcher.
- **Compile time.** The device runtime preamble is self-contained (its own fixed-width integer
  types, limits, traits, checked 128-bit arithmetic and civil-calendar helpers; no includes),
  because parsing `<cuda/std/chrono>` and `<cuda/numeric>` dominated every kernel compile and
  even `<cuda/std/cstdint>` cost each one about 12 ms. The kernels are therefore compiled without
  named headers (`CompileOptions::embedded_headers` off), which also spares NVRTC registering the
  embedded CCCL bundle, and such a compilation passes NVRTC `--minimal`, which leaves out its
  built-in declarations of the CUDA runtime API that no kernel here uses. Compiled kernels are
  cached in memory and on disk (`SIMPATICO_JIT_CACHE_DIR`), one module per source: pipeline
  threads that need the same kernel at once wait for a single compilation.
  `SIRIUS_NVRTC_DUMP_DIR` writes every generated source for inspection.
  A kernel that NVRTC rejects is a bug in the code generator. `compile_sink_kernel` raises
  `sirius::internal_exception` with a bounded message that says where the kernel source is and
  never holds it (`compile_failure_message` in `sink_launch.hpp`). The evaluator does not retry
  such a kernel on the materialize path, whose overflow and zero-divisor results differ (see
  [SQL errors](#sql-errors)). `codegen::jit::CompileStats::failed_compiles` counts the rejected
  compilations, and `sirius_unittest` fails when one happens in a test case that is not tagged
  `[compile_failure]`, because a SQL test that expects CPU Replay passes whether its kernel
  overflowed or failed to compile.
  Every line of the preamble costs every kernel about 0.1 ms per kilobyte of code, used or not,
  and a namespace-scope variable or a static data member becomes an object in every kernel's
  module, which is why the runtime's constants are functions. Code that few kernels need is
  therefore an optional fragment (`optional_fragment`), pasted in front of only the kernels that
  call into it, as part of the kernel body that every cache keys on.
- **Benchmarking.** `sirius_unittest "[expr_bench]"` times a fixed set of projections and
  filters across all four strategies (see the header of
  `test/cpp/expression_evaluator/bench_expression_evaluator.cpp`).

### Tree of AST Trees

Not every DuckDB expression has a cuDF AST equivalent — these are called **AST breakers** (e.g. `CASE`, `LIKE`, `SUBSTRING`, unsupported `CAST` types). For AST strategies, the evaluator walks the Sirius AST and greedily builds AST subtrees up to each breaker. When it hits a breaker, it materializes that subtree as a `cudf::column`, stashes it internally, and references it from the enclosing AST subtree via a `cudf::ast::column_reference`.

The result is a tree of AST trees whose edges are AST breakers. Each AST tree is evaluated by `cudf::compute_column` (or `compute_column_jit`) in `evaluate_ast()`.

### `min_ast_size` — per-subtree mode selection

For nodes that use size-based mode selection, the `min_ast_size` constructor parameter (default `2`) controls whether a subtree is materialized operator-by-operator or built as an AST. The evaluator uses `cudf_ast_op_count()` to estimate its size; a subtree below the threshold normally materializes unless its parent requests AST mode. This is a heuristic, not a universal rule: floating comparisons, BETWEEN, and floating membership may require NaN-aware ASTs independently of the threshold.

Under `AST_JIT` the size also has an upper bound, `expression_evaluator::max_ast_jit_op_count` (128). Every operand of an AST is a separate input of the cuDF JIT kernel, so the bound limits the kernel's size and compile time. A subtree over the bound does not start an AST: it evaluates its operands separately, each starting its own AST when it fits, and combines them with unary/binary kernels. An AST started within the bound stays within it, because a node's count includes its operands'. The NaN-aware paths above are exempt, so a nonconstant floating IN list of hundreds of entries can still exceed it.

`MATERIALIZE` and `AST_INTERPRET` with `min_ast_size = ∞` are therefore not interchangeable. In particular, an all-constant FLOAT/DOUBLE IN list of at most `max_ast_in_list_size` entries uses `cudf::contains` under `MATERIALIZE`, but follows the floating comparison AST path under `AST_INTERPRET` even when the threshold exceeds the expression size. Floating lists with nonconstant entries retain the comparison chain under either strategy. AST evaluation requested under `MATERIALIZE` is interpreted; only `AST_JIT` selects the JIT backend.

### `evaluation_mode` (internal)

Internal to the evaluator, each node is evaluated with either `evaluation_mode::AST` or `evaluation_mode::MATERIALIZE`. This is a **hint** — if a node tagged AST turns out to be a breaker, it is evaluated in MATERIALIZE mode anyway (and wrapped via `materialize_as_ast_column()` so the parent still sees an AST reference).

### Setting the strategy

The strategy is a DuckDB SET variable registered in `src/sirius_extension.cpp`:

```sql
SET expression_evaluator_strategy = 'nvrtc_jit';   -- or 'ast_jit', 'ast_interpret', 'materialize'
```

`NVRTC_JIT` has one further setting, registered next to it and off by default:

```sql
SET nvrtc_jit_fuse_multiply_add = true;
```

With it NVRTC may fuse a DOUBLE or FLOAT multiplication with an addition or subtraction of its product into one operation, which does not round the product before it adds. Multiply-add chains run faster. The sum then differs from DuckDB's and the other strategies' by up to one rounding of the product, and which operations are fused changes with the shape of the surrounding expression. Where nothing cancels that is at most the last bit of the sum. Where the terms cancel it is the whole result: with `c` holding the rounded product of `a` and `b`, `a * b - c` is 0 on DuckDB and the rounding error of the product, of either sign, when fused. Whatever is computed from such a value can then differ too: a comparison and so the rows of a filter, the branch of a CASE, a cast to an integer or DECIMAL, a join or group key. The other strategies ignore the setting.

### Policy ownership

At query initialization, Sirius snapshots the connection's settings into immutable
`operator_params`. Operators derive an `expression_query_policy` from that snapshot and
pass it to their evaluators. Scan materialization and residual filtering forward the
same policy explicitly; pin operations supply their own settings snapshot.

Each evaluator owns a constant copy of the execution strategy, the regex JIT flag and
the fused multiply-add choice. Evaluation therefore uses the settings captured at
construction, including when it runs on a different worker thread. It does not consult
thread-local settings or mutable process globals. Standalone callers may omit the policy
to use fixed defaults (`AST_INTERPRET`, regex JIT enabled, no fused multiply-add), or
pass an explicit policy.

## SQL errors

The evaluator raises `sirius::invalid_input_exception` for a SQL error it detects: an overflow, a conversion out of range, or an Overflow Poison that reaches an NVRTC Sink, or the end of the materialize path, outside every Poison Scope. Such an error is a hint. Transparent execution answers every GPU error other than a user interrupt with CPU Replay where replay is available, and DuckDB's result or error is final, because a GPU-detected error cannot in general prove that DuckDB would raise (see rules 1 and 3 below). No exception class selects that policy, so a new check throws `sirius::invalid_input_exception` and adds no handler of its own. An NVRTC kernel that fails to compile raises `sirius::internal_exception` and takes the same path: CPU Replay is its only recovery, and without replay the query fails with the bounded message described under "Compile time" above.

The evaluator's contract relative to DuckDB, which new operators and tests use as their oracle:

1. **Never raise for rows a Row-exact Guard excludes.** CASE, COALESCE and TRY never raise for a row on an operation in a branch that the row does not select. `NVRTC_JIT` also raises for an AND or OR operand that can raise exactly on the rows where DuckDB evaluates it: in an AND or OR reached from the root of a filter predicate or a CASE WHEN condition only through AND and OR, which DuckDB evaluates with `Select`, a later operand counts only on the rows the earlier ones leave undecided (for AND, only where all of them are TRUE); anywhere else every such operand counts on every row, as does every IN list value that can raise, in any position. Among the filters of a Filter Set, a filter counts only on the rows that no other filter of the set excludes, in whatever order they were written. Under `NVRTC_JIT` all of this holds whether one kernel computes the guard and the guarded operation or not: the Overflow Poison of a Nested Kernel reaches the guard as a Poison Mask (see "Poison Scopes" above). TRY guards only inside a kernel; the materialize path does not evaluate it. A materialize-path operation that checks its whole input itself (`abs` and negation of a signed minimum, division, DATE arithmetic, the checked timestamp and DECIMAL casts, the HUGEINT range checks, `+ - *` on signed and unsigned integers through 64 bits, integer and floating-point casts into integers) throws instead of reporting Overflow Poison, under every strategy; under `NVRTC_JIT` such an operation runs only where no kernel computes it. A CASE, a COALESCE, the AND or OR of a FILTER operator's predicate, and a Filter Set on the materialize path then evaluate again row-selectively (see "Conditional evaluation and row-dependent errors" below), so the query still completes on the GPU. One guard has no such retry: the one inside a kernel whose guarded operation is a Materialization Boundary that throws. There CPU Replay returns DuckDB's value; where replay is not available (`enable_duckdb_fallback = false`, an Amazon S3 source, a refused replay), the query fails.
2. **Raise when an Evaluated Operation overflows** and no guard suppresses it, even if the final value is NULL. TRY_CAST turns only its own conversion failure into NULL; an overflow inside its input still raises.
3. **Errors that depend on DuckDB's run-time choices may return a value.** Such choices include: DuckDB runs the filters it pushed into a scan cheapest first by a static estimate and skips row groups by zone map, and a LIMIT stops reading input early. Where DuckDB raises only because of such a choice, Sirius may return a value. Among the filters of a scan that is every query in which a filter overflows only on rows excluded by a filter that DuckDB's estimate puts after it: DuckDB raises, every time for the same data and plan, and Sirius returns the rows. No GPU error occurs, so no CPU Replay runs and the rows are the result under every setting. The estimate (`ExpressionHeuristics::Cost`) grows with the width of the column and with every operation on it. It puts the comparison of an integer column with a constant before an integer cast or an `abs` compared with a constant, and after such a cast or `abs` the comparison of a DOUBLE or VARCHAR column, a LIKE, two comparisons on one column, an IN or NOT IN, and any other function call. `CAST(p AS INTEGER) = 100 AND s = 'Alpha'` therefore raises in DuckDB in both written orders when the cast overflows on a row that `s = 'Alpha'` excludes, and so does the same cast with `e < 1.0` over a DOUBLE, with `r <> 3 AND r < 5`, or after `upper(s) = 'ALPHA'`. Sirius returns the rows, as DuckDB does once a zone map of the second column skips the row group or the second filter is a cheaper one. `test_gpu_execution_nvrtc_filter_set.cpp` holds these queries, so a change of DuckDB's estimate or of what it pushes into a scan fails a test. DuckDB's `Select` itself never reorders the AND and OR operands of a FILTER operator or CASE WHEN condition when one of them can raise, so there the written order is exact.

SQL integration tests check results with `GpuExecutionFixture::expect_result_matches_cpu` and errors with `GpuExecutionFixture::expect_error_matches_cpu`, each of which also asserts whether the query completed on the GPU or through CPU Replay. Tests are tagged `[sql_errors]`.

## Supported Expression Types

| Expression Type | Sirius AST alternative | Example |
|----------------|------------------------|---------|
| Column reference | `sirius::ast::reference` | `column #3` |
| Constant | `sirius::ast::constant` | `42`, `'hello'` |
| Comparison | `sirius::ast::comparison` | `a > b`, `x = 10`, `a IS NOT DISTINCT FROM b` |
| Conjunction | `sirius::ast::conjunction` | `a AND b`, `x OR y` |
| Arithmetic | `sirius::ast::function_call` | `a + b`, `-x` |
| Unary predicate | `sirius::ast::unary_op` | `NOT x`, `x IS NULL` |
| COALESCE | `sirius::ast::coalesce` | `COALESCE(a, b, 0)` |
| IN-list | `sirius::ast::in_list` | `x IN (1, 2, 3)` |
| Function call | `sirius::ast::function_call` | `UPPER(name)`, `YEAR(date)`, `a \|\| b` |
| Type cast | `sirius::ast::cast` | `CAST(x AS DOUBLE)` |
| CASE/WHEN | `sirius::ast::case_expr` | `CASE WHEN x > 0 THEN 'pos' ELSE 'neg' END` |
| BETWEEN | `sirius::ast::between` | `x BETWEEN 10 AND 20` |
| Aggregate | `sirius::ast::aggregate` | `SUM(x)`, `COUNT(*)` |

`list()` is supported for a single non-nested input column in grouped and ungrouped aggregates. Its scalar consumers used by TPC-Havoc Q01_V07 are also supported: `list_aggr(list, 'sum'|'avg')`, `list_zip(lists...)`, `list_transform(list, x -> expression)`, and `len(list)`. `list_transform` accepts one lambda parameter and does not support captured columns. `list_zip` pads shorter lists with NULL elements, and tuple extraction such as `x[1]` in the lambda uses a constant, one-based index. Aggregate and scalar list calls with unsupported shapes are rejected during planning and fall back to DuckDB.

For integer and decimal lists, `list_avg` sums the elements exactly and uses the bound element type to choose the division precision. `list_sum` and `list_avg` fall back for HUGEINT, UHUGEINT, and DECIMAL precision above 28, where the accumulator may overflow. List casts can widen TINYINT elements to BIGINT and FLOAT elements to DOUBLE. Other list-to-list casts that change the element type fall back during planning.

`coalesce` is materialized via `cudf::replace_nulls` iteratively across children: the first child is materialized (scalars are lifted to a column); each subsequent child replaces the residual nulls in the running result. Children are only evaluated when the running result still has nulls. The result is wrapped via `materialize_as_ast_column` so COALESCE composes inside AST-capable parents. `cudf_ast_op_count` returns 0 — `coalesce` always takes the materialize-only path.

### Conditional evaluation and row-dependent errors

DuckDB evaluates a CASE branch only on the rows that select it. A WHEN sees the rows no earlier
WHEN matched (NULL does not match), a THEN sees the rows its WHEN matched, and ELSE sees the rest.
A COALESCE argument sees the rows that every earlier argument left NULL. A branch therefore never
raises an error for a row it does not produce, as in `CASE WHEN n = 1 THEN a + n ELSE a END` where
`a + n` overflows on rows with other `n`.

`case_expr` and `coalesce` first evaluate eagerly as described above: every CASE branch, and every
COALESCE argument while nulls remain, over the whole batch. Checked operations reject the batch
when any row is invalid. They raise `sirius::invalid_input_exception`, or
`sirius::not_implemented_exception` when DuckDB must produce the error. A branch whose type the
GPU cannot map, such as a hand-written `error()`, raises `duckdb::InvalidInputException`. On any of
these, `with_selective_retry` releases the eager pass's temporaries and evaluates the expression
again with DuckDB's semantics:

- `evaluate_on_selected_rows` compacts the referenced input columns to the rows of a BOOL8 mask
  and evaluates the branch in a child `expression_evaluator`. The parent's AST tree, temporaries
  and caches stay intact, and the result has the branch's declared type.
- A branch that no row reaches is not evaluated, as in DuckDB, so even an expression the GPU
  cannot evaluate at all may sit there. A CASE stops at the first WHEN that no row reaches.
- `cudf::boolean_mask_scatter` writes each branch's rows into the result.

Only the outermost conditional retries. A conditional nested in an eager pass runs eagerly and
leaves its error to the enclosing retry, and one nested in a selective pass runs selectively at
once. Nested conditionals therefore cost at most one eager and one selective pass at any depth;
retrying at every level would double the work per level.

An error from this second pass is legitimate and propagates. A query that succeeds eagerly pays
nothing for the retry, and a new checked operation is covered without a list of fallible
operations. Other exceptions, such as out-of-memory, propagate without a retry, and so does an
error over an input without columns, which cannot carry a row count. The eager pass tests an
`error()` THEN's WHEN on every row, which is exact only for the first WHEN, so a CASE with an
`error()` THEN after its first WHEN evaluates selectively at once. Only hand-written SQL produces
one. Tests are tagged `[conditional_errors]`.

In a predicate, DuckDB's Select evaluates an AND operand only on the rows every earlier operand
passed, and an OR operand only on the rows none passed. Predicates are FILTER conditions and
WHEN conditions. DuckDB keeps the plan's operand order whenever an operand can raise. So
`WHERE b - c <> -1 AND n // (b - c) > 1` never divides on a row where `b - c` is -1. The GPU
matches this in two places:

- `evaluate_predicate` evaluates an AND or OR at the top of a predicate eagerly. If that raises
  one of the errors above, it evaluates each operand on its rows through
  `evaluate_on_selected_rows`, and each operand is itself a predicate. The result reads false for
  rows that do not pass, where an eager AND or OR may read NULL; a predicate does not tell the two
  apart.
- A CASE evaluates its WHENs as predicates when it retries. `select()` evaluates its predicate
  this way only after `enable_short_circuit()`, which the FILTER operator calls.

Scans leave it off. DuckDB orders a scan's filters by estimated cost, and the plan does not show
that order, so no written order of the filters is DuckDB's. A scan evaluates its predicate as a
Filter Set instead (see "SQL errors" above), in which a filter counts only on the rows the other
filters keep. Under `NVRTC_JIT` Overflow Poison follows those rows. For the errors an operation
throws, `evaluate_filter_set_predicate` retries when the eager pass raises one of the errors
above:

- The AND of the set runs its filters one after another, each as a predicate on the rows the
  earlier ones kept. A filter that raises waits until the others have narrowed the rows, then
  runs on what is left. If every filter still waiting raises, DuckDB raises in every order of
  the filters too, and the error propagates. Otherwise some order raises nothing and the rows
  are DuckDB's in that order; Sirius returns them even where DuckDB's own order raises (rule 3
  of "SQL errors").
- Inside one filter DuckDB keeps the written order, as in a FILTER operator. An OR, which is one
  filter, evaluates as `evaluate_predicate` does.

DuckDB pushes `WHERE i = 127 OR abs(i * i) = 4` over a TINYINT column into the scan as one
filter, and squares only the rows that `i = 127` does not pass. It pushes both filters of
`WHERE keep = 1 AND (i = 2 OR abs(i * i) = 4)` and runs `keep = 1` first, so it never squares a
row with `keep = 0` and `i = 127`.

Outside predicates DuckDB evaluates every AND and OR operand on every row, and so does the
GPU, as in a projection's `SELECT b - c <> -1 AND n // (b - c) > 1`. BETWEEN and IN evaluate every
operand on every row in both, too.

The planner lowers `agg(x) FILTER (WHERE f)` to `agg(CASE WHEN f THEN x ELSE NULL END)`. DuckDB
instead computes `x` and `f` on every row and filters afterwards, so their errors raise for rows the
FILTER drops. The planner marks this CASE `eager`. An eager CASE evaluates its WHEN as a value
rather than a predicate, evaluates every branch on every row, and does not retry. A CASE inside `x`
still retries on its own, as DuckDB evaluates it lazily.

DuckDB also computes a derived table's columns on every row in their own projection, so in
`SELECT CASE WHEN n < 100 THEN x ELSE a END FROM (SELECT a, n, a + n AS x FROM t)` the sum `a + n`
raises for every row. [Projection folding](physical-plan-generation.md#projection-folding) would
substitute `a + n` into the THEN, where it sees only some rows. It therefore keeps an inner
expression other than a column or a constant in its own projection when the outer one reads it in
a slot that may skip rows: a THEN, an ELSE, a WHEN after the first, a COALESCE argument after the
first, or an AND or OR operand after the first inside a WHEN.

Handlers that read an operand as a column evaluate it with `evaluate_as_column`, which broadcasts
a scalar result to the input's row count. These are the date parts (including `millisecond` and
`microsecond`), `date_trunc`, `round`, the string functions `strlen`, `length`, `upper`, `lower`,
`substring`, `contains`, `prefix`, `suffix`, `LIKE` and `regexp_replace`, the `IN` probe, `NOT`,
`IS [NOT] NULL`, and one side of constant-only arithmetic. Comparisons and the `BETWEEN` input
broadcast a constant the same way on the materialize path. DuckDB does not always fold
all-constant calls: statistics propagation reduces `coalesce(<non-null constant>, x)` to the
constant after constant folding has run, so `month(coalesce(DATE '2020-02-01', d))` reaches the
GPU as `month(DATE '2020-02-01')`.
Parameters that must be constants, such as a `LIKE` pattern or `substring` bounds, stay scalars.

`date_trunc` must return the type DuckDB declares: a microsecond `TIMESTAMP`. A DATE input
normally uses cuDF's day-resolution `TIMESTAMP_DAYS` type. If that type reaches a parent
`CASE` or `COALESCE`, it cannot be combined with a TIMESTAMP branch.

For a DATE input, every GPU-supported unit is a day or finer, so truncation does not change
the date. The evaluator converts it to a `TIMESTAMP` with `cast_date_to_timestamp`, which
preserves infinities. For a TIMESTAMP input, it uses `cudf::datetime::floor_datetimes` to
round to the requested unit.
An `nvrtc_jit` kernel returns an infinite input, DATE or timestamp, as the infinity of its
result type, as DuckDB does; `floor_datetimes` truncates an infinite timestamp like any other
value.

`in_list` covers the full numeric set (INT8–INT64, UINT8–UINT64, BOOL8, FLOAT, DOUBLE, DECIMAL32/64/128, all TIMESTAMP precisions, DATE) plus VARCHAR. BOOL8 dispatches via `uint8_t` because `std::vector<bool>::data()` is deleted. `x IN (a, b)` follows SQL semantics: TRUE on any match, otherwise NULL if `x` or any list entry is NULL, otherwise FALSE; NOT IN negates that.

The AST lowering for IN joins per-entry equality comparisons with `NULL_LOGICAL_OR`. The standalone translator lowers NOT IN to per-entry inequality comparisons joined by `NULL_LOGICAL_AND`. For non-floating operands these use primitive `EQUAL` and `NOT_EQUAL` nodes. FLOAT/DOUBLE comparisons instead use the shared NaN-aware comparison builder: equality expands to `EQUAL OR both_nan`, and inequality to `NOT(EQUAL OR both_nan)`, where `both_nan` means both operands are valid NaNs. These expressions retain ordinary comparison NULL propagation. The pinned cuDF implementation normalizes the expanded predicate before Parquet membership pruning; the floating inequality's `NOT` node must not be confused with negating a Bloom-filter membership answer (see [Row Group Pruning](scan.md#row-group-pruning)). The row evaluator can negate its IN result because it operates on actual row values.

Under `MATERIALIZE`, all-constant lists (including FLOAT/DOUBLE) use `cudf::contains` over the non-NULL entries; this lookup treats NaNs and signed zeros as equal. When the list also has a NULL, the evaluator combines the result with a NULL scalar using `NULL_LOGICAL_OR`. Floating lists with nonconstant entries retain the NaN-aware comparison chain.

The AST strategies use the same lookup for all-constant lists with more than `expression_evaluator::max_ast_in_list_size` (16) entries, and materialize its result as a column the enclosing AST references. Shorter lists stay fused into the AST as a comparison chain. A long chain is slower than a hash lookup, and under `AST_JIT` every list entry is a separate kernel input that adds to the kernel's compile time, as in TPC-DS q8's 400-entry list. Many short lists in one expression, or a long list with a nonconstant entry, can still add up to that many inputs; `max_ast_jit_op_count` (see [`min_ast_size`](#min_ast_size--per-subtree-mode-selection)) splits such expressions into several kernels. Tests are tagged `[large_in_list]`.

cuDF's JIT cache keeps the entry of a kernel whose compilation failed. Only the first caller sees the compiler error; every later caller of the same kernel in the process receives `std::future_error` (broken promise). `sirius::cudf_compat::compute_column_jit` rethrows that as an `internal_exception` naming the failed JIT compilation.

### String concatenation

String concatenation covers the `concat(a, b, …)` function and the `||` operator, which have **different** NULL semantics and therefore resolve to **distinct** ids: `concat()` ignores NULL arguments (`concat(NULL, 'x') = 'x'`) and maps to `function_id::concat`; the `||` operator propagates NULL (`'a' || NULL = NULL`) and maps to `function_id::concat_operator` (DuckDB lowers `||` to a function named `"||"`). Both are dispatched as a materialize-only function in `src/expression_evaluator/specializations/function.cpp`: every argument is materialized, any scalar argument is broadcast to a full-length column via `cudf::make_column_from_scalar`, and the columns are joined with `cudf::strings::concatenate` using an empty separator. The two semantics are selected by the narep scalar: a valid empty string for `concat()` (NULL → `""`, ignored) and an invalid narep for `||` (NULL → NULL, propagated).

### String case conversion

`upper()` and `lower()` materialize their input and call `cudf::strings::to_upper` and
`cudf::strings::to_lower`, respectively. NULLs propagate and empty strings remain empty.
These functions are AST breakers and can compose inside projections, filters, and materialized
join-condition operands.

Case conversion follows cuDF's Unicode semantics, which differ from DuckDB
for some inputs. For example `upper('ß')` produces `SS`, and `lower('İ')`
produces `i` followed by combining dot U+0307. In contrast DuckDB produces
`ẞ` and `i`. So cuDF round-trips `upper(lower('İ'))` as the identity, where
DuckDB produces `upper(lower('İ')) == I`, in contrast cuDF produces
`lower(upper('ß')) == ss` whereas DuckDB produces `ß` for the round-trip.
See cuDF's [Unicode
limitations](https://docs.rapids.ai/api/libcudf/stable/md_doxygen_unicode)
for its supported code points and context-sensitive conversion limitations.
### Temporal semantics

`src/helper/timestamp_semantics.hpp` defines reusable GPU helpers in `sirius::temporal`.
The current contract matches DuckDB: signed epoch ticks reserve exactly `+MAX` and
`-MAX` for infinity, while `MIN` remains finite. NULLs propagate. Frontends must
normalize their temporal values to this representation before using these helpers;
the helpers do not depend on DuckDB types or a frontend identity.

`cast_timestamp_checked()` converts a timestamp column to every finer precision
(seconds to milliseconds, microseconds, or nanoseconds; milliseconds to
microseconds or nanoseconds; microseconds to nanoseconds) and nanoseconds to
microseconds. It checks finite values before multiplying, preserves infinity, and
rounds nanoseconds to the nearest microsecond with ties away from the epoch.
Overflow raises `sirius::invalid_input_exception`; reading the overflow result
synchronizes the supplied stream. `has_checked_timestamp_cast()` names the casts it
implements, and the cast evaluator dispatches to this helper for semantic casts
among them. The other casts to a coarser precision use `cudf::cast`, which
neither applies DuckDB's rounding nor preserves infinity.
The `NVRTC_JIT` kernels round every fine-to-coarse timestamp cast to the nearest coarse tick
with ties away from the epoch, and like DuckDB they fail a cast to TIMESTAMP_S or TIMESTAMP_MS
whose rounded value does not convert back to a microsecond timestamp, which happens within
0.28 s of either end of the range for seconds and within 0.31 ms for milliseconds; TRY_CAST
returns NULL there.
A TIMESTAMP_NS cast to DATE takes the date of the value rounded to microseconds, as DuckDB does,
so `23:59:59.9999995` is the next day.

DuckDB has no cast from TIMESTAMP_NS to TIMESTAMP_S (CAST raises, TRY_CAST returns NULL for
every row). Expression translation declines it, so the query falls back at plan time under
every strategy.

`finite_mask()` returns a nullable boolean column for DATE or any timestamp
precision. Both checked conversion and millisecond/microsecond extraction use it,
so sentinel handling has one implementation. The evaluator boundary regressions
are tagged `[timestamp_bounds]`; SQL comparisons against DuckDB are tagged
`[timestamp_extraction]` for extraction and `[timestamp_cast]` for precision casts.

### HUGEINT

HUGEINT is carried as cuDF DECIMAL128 with scale 0, an exact 128-bit integer with the layout of
`duckdb::hugeint_t`; its constants are `sirius::decimal128` values with scale 0. Like DECIMAL
(`logical_type::has_fixed_point_carrier`), HUGEINT arithmetic is materialized rather than lowered
to the cuDF AST. `//` and `%` accept column divisors on the GPU after the checks described below.
A cast from HUGEINT to a narrower integer or DECIMAL first checks the
column's range and throws `not_implemented_exception` when a value does not fit, so the query falls
back and DuckDB raises its conversion error (or returns NULL under `TRY_CAST`). Such casts never
lower to the AST, whose integer casts wrap (`ast_supports_cast`); a cast to DOUBLE does. A cast to
VARCHAR uses `cudf::strings::from_fixed_point`. Tests are tagged `[hugeint]`.

`DATE + INTEGER`, `INTEGER + DATE`, `DATE - INTEGER`, and `DATE - DATE`
match their already-bound signatures and execute through `date_arithmetic_checked()`.
The helper uses a libcudf JIT transform with public CCCL overflow helpers and error
collection; DATE inputs are bitcast to day counts without copying. Scalar operands
use one-row columns broadcast by `cudf::scalar_column_view`, with the output row
count passed explicitly so scalar-only and empty inputs retain the input shape.
Offsets preserve NULLs and infinity and reject finite overflow, infinity-sentinel
collisions, and day counts below -infinity (`INT32_MIN`) as input or result, like
DuckDB. Date differences widen both day counts before subtraction and return
BIGINT. These operations materialize under every evaluator strategy; standalone
cuDF AST translation declines them because it cannot implement the checks.
The existing reference evaluator restores compressed operands before execution.

### DECIMAL to integer casts

DECIMAL-to-integer casts round to the nearest integer, with ties away from zero, then check the
destination range. NULLs remain NULL. On overflow, `TRY_CAST` returns NULL and `CAST` replays on
the CPU. A UHUGEINT result above UINT64 also replays on the CPU, including under `TRY_CAST`.
Tests are tagged `[decimal_integer_cast]`.

### Integer and floating-point casts into integers

A cast from an integer or a floating-point type into TINYINT, SMALLINT, INTEGER, BIGINT or their
unsigned counterparts checks the destination range on the materialize path (`cast_to_integer`).
FLOAT and DOUBLE round to the nearest integer first, with ties to even, and NaN and infinity are
out of range. NULLs remain NULL. Where a value lies outside the type, `TRY_CAST` returns NULL and
`CAST` throws `sirius::invalid_input_exception`, so CPU Replay raises DuckDB's conversion error.
`cudf::cast` alone wraps such a value, and the enclosing operation runs on the result as it is:
in `TRY_CAST(TRY_CAST(i AS INTEGER) AS TINYINT)` a BIGINT of 2^32 would wrap to 0 and pass the
outer cast. A cast into a type of 32 bits or fewer never lowers to the AST (`ast_supports_cast`).
A cast into BIGINT or UBIGINT lowers only when every value of the source integer type fits.
Floating-point sources and signedness changes that can overflow materialize, so enclosing ASTs
and reader predicates cannot bypass rounding or range checks. Tests are tagged
`[narrow_integer_arithmetic]`.

### Division and modulo

`//` and `%` check valid operand pairs for zero divisors and signed-minimum/-1 pairs before
calling cuDF. NULLs in either operand suppress the check for that row. A zero divisor triggers CPU
replay, which preserves DuckDB's `error_on_division_by_zero` setting. So does a signed-minimum/-1
pair under `//`, whose quotient overflows and raises in DuckDB. Its remainder is 0, so `%` stays on
the GPU and matches DuckDB: when such a pair occurs without a zero divisor, the kernel divides by 1
wherever the divisor is -1, which leaves every remainder unchanged. A guarded
`CASE WHEN b = 0 THEN NULL ELSE a // b END` stays on the GPU: the division is retried on the rows
that ELSE selects (see [Conditional evaluation](#conditional-evaluation-and-row-dependent-errors)).
With fallback disabled, the GPU reports the unsupported exceptional pair without executing it.
`TRY(...)` continues to use plan-time CPU fallback.

Integer column divisors, including HUGEINT, first use an exact non-NULL range reduction. A minimum
above zero or a maximum below -1 rules out both exceptional divisors and skips the row checks.
Inconclusive ranges retain the exact checks, including their paired-NULL semantics.

A proven nonzero constant divisor other than -1 can use the existing cuDF AST path. Other divisors
materialize under every evaluation strategy; the standalone translator declines them as well, so
join and scan predicates cannot bypass the checks. The shared `ast_supports_function` predicate
keeps those decisions aligned. Ordinary floating-point `/` retains its existing route. Regression
tests are tagged `[checked_division]`.

### Arity and negation

`from_duckdb_function_name` resolves a (name, argument count) pair against one signature table
in `function_id.cpp`: a one-argument `-` is `function_id::negate`, a two-argument `-` is
`function_id::sub`, and an arity no GPU handler takes stays on the CPU. A one-argument `+`
translates to its operand. The `function_call` constructor throws on a mismatched arity.

`negate` runs `cudf::unary_operation(NEGATE)` on signed integers, FLOAT, DOUBLE and DECIMAL,
keeping the input type (`-0.0` matches DuckDB). Negating a signed integer's minimum raises
DuckDB's `Overflow in negation of numeric value!`; the check is a `cudf::contains` shared with
`abs` (one stream sync). Unsigned, HUGEINT and INTERVAL negation, and a result type that differs
from the operand's, stay on the CPU. `negate` is an AST breaker. Tests are tagged `[negate]`.

### Rounding

`round(x)` and `round(x, n)` on FLOAT and DOUBLE map to `function_id::round` and run in
`round_floating_point` (`src/cuda/sirius_round_floating_point.cu`), one elementwise kernel that
reproduces DuckDB's `RoundOperatorPrecision`: the value is rounded in double precision as
`round(x * 10^n) / 10^n`, or `round(x / 10^-n) * 10^-n` for negative `n`, with ties away from
zero. For `n` from 1 to 22 the product `x * 10^n` can round onto a midpoint that `x` itself is not
on: `2.675 * 100` is `267.5` while the stored `2.675` is just below it. The kernel then takes the
product's rounding error from `fma(x, 10^n, -product)` and rounds to the side the exact product
lies on, so `round(2.675::DOUBLE, 2)` is `2.67`; a zero error is a true tie and rounds away from
zero. The product is computed with `__dmul_rn` so that nvcc cannot contract it into a fused
multiply-add. A non-finite result yields the input; a negative `n` whose `10^-n` overflows rounds
finite values to 0. The output is bit identical to DuckDB. The precision must be a constant INTEGER.
DECIMAL and integer inputs and a column precision fall back to the CPU at plan time.

### Absolute value

`abs(x)` on FLOAT, DOUBLE, DECIMAL and the integer types other than HUGEINT maps to `function_id::abs` and runs `cudf::unary_operation` with `ABS`. NaN and infinities are preserved and `abs(-0.0)` is `0.0`. The result has the input's type. The absolute value of the smallest value of a signed integer type wraps in cuDF, where DuckDB raises an overflow error, so the evaluator checks with `cudf::contains` whether the input holds that value and throws `sirius::invalid_input_exception`, as negation does; CPU Replay then raises DuckDB's error (see [SQL errors](#sql-errors)). Unsigned integers have no such value and are returned as they are. HUGEINT falls back at plan time.

### Logical AND/OR NULL semantics

SQL `AND`/`OR` use Kleene three-valued logic (`TRUE OR NULL = TRUE`, `FALSE AND NULL = FALSE`), so SQL conjunctions map to cuDF's Kleene operators — `NULL_LOGICAL_AND`/`NULL_LOGICAL_OR` as AST operators and `cudf::binary_operator::NULL_LOGICAL_*` on the materialize path — rather than the strictly null-propagating `LOGICAL_*` variants.

BETWEEN follows the same rule: `(val >= lower) AND (val <= upper)` uses `NULL_LOGICAL_AND` in the evaluator's AST and materialized paths and in the standalone translator. Its comparison operands can be NULL. For example, `(val, lower, upper) = (2, NULL, 1)` gives `NULL AND FALSE`, which is FALSE; reversing the conjunction to `FALSE AND NULL` also gives FALSE. NOT BETWEEN negates that result and therefore returns TRUE in this example.

Per-expression-type dispatch lives in `src/expression_evaluator/specializations/` (one file per Sirius AST alternative: `comparison.cpp`, `case.cpp`, etc.). Each specialization decides how to emit cuDF AST nodes, materialize, or fall back based on the effective evaluation mode.

### AST-Eligible Operations

The following translate directly into cuDF AST nodes:

| Category | Operations |
|----------|-----------|
| Arithmetic | `+`, `-`, `*`, `/`, `//`, `%` |
| Comparison | `=`, `!=`, `<`, `>`, `<=`, `>=`, `IS NOT DISTINCT FROM` (via `NULL_EQUALS`) |
| Logical | `AND`, `OR` (Kleene `NULL_LOGICAL_AND`/`NULL_LOGICAL_OR`), `NOT` |
| BETWEEN | Translated to `(val >= lower) AND (val <= upper)` |
| Casting | Fixed-width types: `UBIGINT`, `BIGINT`, `DOUBLE` (see `supported_ast_cast_types`); from HUGEINT only `DOUBLE` (`ast_supports_cast`) |

Anything outside this set is an AST breaker and forces materialization at that node.

Arithmetic on TINYINT, SMALLINT, UTINYINT or USMALLINT is an AST breaker too
(`has_promoted_integer_operand`). cuDF AST arithmetic follows C++ integral promotion and returns
INT32 for such operands, so the result would no longer match a sibling operand of the declared
type, as in `k % 8 = 0`. cuDF's interpreter rejects an operation whose operands differ in type.
Its JIT accepts one, but the rule is the same under every strategy. The materialized kernel
returns the declared type. For `+ - *` it computes in INT64 and checks the result's range first
(`require_in_small_integer_range`): where a row overflows, cuDF would wrap, so it raises an
overflow error as DuckDB does (`invalid_input_exception`). With fallback enabled, runtime CPU
replay then lets DuckDB raise its own error. A cast into an integer type checks its range for the
same reason (see "Integer and floating-point casts into integers" above). The standalone
translator declines these expressions as well; a scan then applies the predicate after decode.
INTEGER `+ - *` also materializes and computes in INT64 before checking the INT32 range.
Every product of two INT32 values fits in INT64; a result outside INT32 raises rather than
wrapping, including in a sibling of narrow integer arithmetic.

For UINTEGER, BIGINT and UBIGINT, the evaluator checks each valid pair in the result type
with a cuDF transform using `cuda::add_overflow`, `cuda::sub_overflow` or `cuda::mul_overflow`.
Each operation checks its own result, so a wrapped sum cannot feed a later multiplication.
A NULL operand yields NULL, and any overflowing pair raises `invalid_input_exception`.
The standalone translator declines these operations so reader and join predicates cannot
bypass the check.
Tests are tagged `[narrow_integer_arithmetic]`.

## GPU Expression Translator

**File:** `src/expression_evaluator/gpu_expression_translator_internal.hpp`

`gpu_expression_translator` is a **separate** utility that converts Sirius AST expressions into standalone cuDF AST trees for operators that need compiled expression evaluation outside the evaluator — primarily mixed joins and parquet filter pushdown.

```cpp
struct translated_expression {
    cudf::ast::tree tree;
    std::optional<rmm::cuda_stream> owned_stream;
    std::vector<std::unique_ptr<cudf::scalar>> owned_literals;
};
```

The primary entry point takes a `sirius::ast::node const&`:

```cpp
std::optional<translated_expression> translate_expression(
    sirius::ast::node const& expr,
    cudf::ast::table_reference table_src = cudf::ast::table_reference::LEFT);
```

A second overload, `translate_expression_with_names`, produces `cudf::ast::column_name_reference` nodes instead of index-based references — used for cuDF parquet predicate pushdown.

### Unsupported Translations

These return `nullopt`, causing the caller to fall back to row-by-row evaluation:
- `case_expr` nodes
- `coalesce` nodes and `TRY`
- `cast` with non-fixed-width target types (e.g., VARCHAR), and a HUGEINT cast to anything but DOUBLE
- `IS DISTINCT FROM` (throws `NotImplementedException`)

### Join Condition Translation

The translator provides specialized methods for join conditions:

- `translate_join_condition(condition)` — translates a single equality or inequality condition
- `translate_join_conditions(conditions, start, end, swap_sides)` — combines multiple conditions with AND, optionally swapping LEFT/RIGHT table references for RIGHT/OUTER joins

This is used by `sirius_physical_hash_join` in MIXED_JOIN mode to pass the conditional predicates — inequality conditions, and null-safe `IS NOT DISTINCT FROM` keys (emitted as `NULL_EQUAL`) that were mixed with a plain `=` — to `cudf::mixed_join()` as a cuDF AST expression.

## Key Files

| File | Purpose |
|------|---------|
| `src/expression_evaluator/expression_evaluator.hpp` | Main evaluator class |
| `src/expression_evaluator/expression_evaluator.cpp` | Driver: strategy dispatch, AST tree management, temp lifetimes |
| `src/expression_evaluator/specializations/*.cpp` | Per-Sirius-AST-alternative dispatch (comparison, case, function, …) |
| `src/expression_evaluator/selective_evaluation.cpp` | Selective retry of CASE, COALESCE, and a predicate's AND and OR on row subsets |
| `src/expression_evaluator/expression_evaluator_strategy.hpp` | `expression_evaluator_strategy` enum + string conversions |
| `src/expression_evaluator/ast_supported_types.hpp` | AST-eligible cast targets and functions (`supported_ast_cast_types`, `supported_ast_functions`) |
| `src/expression_evaluator/gpu_expression_translator_internal.hpp` | Sirius AST → cuDF AST translator (mixed joins, parquet pushdown) |
| `src/expression_evaluator/gpu_expression_translator.cpp` | Translator implementation |
| `src/expression/ast/node.hpp` | `sirius::ast::node` variant; per-alternative headers included from here |
| `src/expression/ast/from_duckdb.hpp` | `sirius::ast::from_duckdb` — DuckDB → Sirius AST translation |
| `src/expression/ast/utils.hpp` | AST tree utilities — `visit_references`, `clone`, `substitute_references` |
| `src/expression/join_condition.hpp` | `sirius::join_condition` — AST-node sides + comparison operator |
