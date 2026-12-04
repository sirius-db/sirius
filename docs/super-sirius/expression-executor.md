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

The evaluator supports three strategies, selected via `policy.strategy` in the `expression_query_policy` constructor argument:

| Strategy | How it executes | cuDF API |
|----------|-----------------|----------|
| `MATERIALIZE` | Materializes intermediate results as `cudf::column`s. Floating comparisons use small interpreted ASTs for NaN semantics; this strategy never selects AST JIT. | `cudf::unary_operation`, `cudf::binary_operation`, `cudf::compute_column` |
| `AST_INTERPRET` (default) | Builds a `cudf::ast::tree` and interprets it with a single monolithic kernel. | `cudf::compute_column` |
| `AST_JIT` | Builds a `cudf::ast::tree` and JIT-compiles it into a fused kernel. | `cudf::compute_column_jit` |

### Tree of AST Trees

Not every DuckDB expression has a cuDF AST equivalent — these are called **AST breakers** (e.g. `CASE`, `LIKE`, `SUBSTRING`, unsupported `CAST` types). For AST strategies, the evaluator walks the Sirius AST and greedily builds AST subtrees up to each breaker. When it hits a breaker, it materializes that subtree as a `cudf::column`, stashes it internally, and references it from the enclosing AST subtree via a `cudf::ast::column_reference`.

The result is a tree of AST trees whose edges are AST breakers. Each AST tree is evaluated by `cudf::compute_column` (or `compute_column_jit`) in `evaluate_ast()`.

### `min_ast_size` — per-subtree mode selection

For nodes that use size-based mode selection, the `min_ast_size` constructor parameter (default `2`) controls whether a subtree is materialized operator-by-operator or built as an AST. The evaluator uses `cudf_ast_op_count()` to estimate its size; a subtree below the threshold normally materializes unless its parent requests AST mode. This is a heuristic, not a universal rule: floating comparisons, BETWEEN, and floating membership may require NaN-aware ASTs independently of the threshold.

Under `AST_JIT` the size also has an upper bound, `expression_evaluator::max_ast_jit_op_count` (128). Every operand of an AST is a separate input of the cuDF JIT kernel, and NVRTC fails to compile kernels with a few hundred inputs. A subtree over the bound does not start an AST: it evaluates its operands separately, each starting its own AST when it fits, and combines them with unary/binary kernels. An AST started within the bound stays within it, because a node's count includes its operands'. The NaN-aware paths above are exempt, so a nonconstant floating IN list of hundreds of entries can still exceed it.

`MATERIALIZE` and `AST_INTERPRET` with `min_ast_size = ∞` are therefore not interchangeable. In particular, an all-constant FLOAT/DOUBLE IN list of at most `max_ast_in_list_size` entries uses `cudf::contains` under `MATERIALIZE`, but follows the floating comparison AST path under `AST_INTERPRET` even when the threshold exceeds the expression size. Floating lists with nonconstant entries retain the comparison chain under either strategy. AST evaluation requested under `MATERIALIZE` is interpreted; only `AST_JIT` selects the JIT backend.

### `evaluation_mode` (internal)

Internal to the evaluator, each node is evaluated with either `evaluation_mode::AST` or `evaluation_mode::MATERIALIZE`. This is a **hint** — if a node tagged AST turns out to be a breaker, it is evaluated in MATERIALIZE mode anyway (and wrapped via `materialize_as_ast_column()` so the parent still sees an AST reference).

### Setting the strategy

The strategy is a DuckDB SET variable registered in `src/sirius_extension.cpp`:

```sql
SET expression_evaluator_strategy = 'ast_jit';   -- or 'ast_interpret', 'materialize'
```

### Policy ownership

At query initialization, Sirius snapshots the connection's settings into immutable
`operator_params`. Operators derive an `expression_query_policy` from that snapshot and
pass it to their evaluators. Scan materialization and residual filtering forward the
same policy explicitly; pin operations supply their own settings snapshot.

Each evaluator owns a constant copy of both the execution strategy and the regex JIT
flag. Evaluation therefore uses the settings captured at construction, including when
it runs on a different worker thread. It does not consult thread-local settings or
mutable process globals. Standalone callers may omit the policy to use fixed defaults
(`AST_INTERPRET`, regex JIT enabled), or pass an explicit policy.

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

Scans leave it off. DuckDB orders a scan's filters by estimated cost, and Sirius does not
reproduce that order. Short-circuiting in another order could return rows where DuckDB raises an
error. Outside predicates DuckDB evaluates every AND and OR operand on every row, and so does the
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

`in_list` covers the full numeric set (INT8–INT64, UINT8–UINT64, BOOL8, FLOAT, DOUBLE, DECIMAL32/64/128, all TIMESTAMP precisions, DATE) plus VARCHAR. BOOL8 dispatches via `uint8_t` because `std::vector<bool>::data()` is deleted. `x IN (a, b)` follows SQL semantics: TRUE on any match, otherwise NULL if `x` or any list entry is NULL, otherwise FALSE; NOT IN negates that.

The AST lowering for IN joins per-entry equality comparisons with `NULL_LOGICAL_OR`. The standalone translator lowers NOT IN to per-entry inequality comparisons joined by `NULL_LOGICAL_AND`. For non-floating operands these use primitive `EQUAL` and `NOT_EQUAL` nodes. FLOAT/DOUBLE comparisons instead use the shared NaN-aware comparison builder: equality expands to `EQUAL OR both_nan`, and inequality to `NOT(EQUAL OR both_nan)`, where `both_nan` means both operands are valid NaNs. These expressions retain ordinary comparison NULL propagation. The pinned cuDF implementation normalizes the expanded predicate before Parquet membership pruning; the floating inequality's `NOT` node must not be confused with negating a Bloom-filter membership answer (see [Row Group Pruning](scan.md#row-group-pruning)). The row evaluator can negate its IN result because it operates on actual row values.

Under `MATERIALIZE`, all-constant lists (including FLOAT/DOUBLE) use `cudf::contains` over the non-NULL entries; this lookup treats NaNs and signed zeros as equal. When the list also has a NULL, the evaluator combines the result with a NULL scalar using `NULL_LOGICAL_OR`. Floating lists with nonconstant entries retain the NaN-aware comparison chain.

The AST strategies use the same lookup for all-constant lists with more than `expression_evaluator::max_ast_in_list_size` (16) entries, and materialize its result as a column the enclosing AST references. Shorter lists stay fused into the AST as a comparison chain. A long chain is slower than a hash lookup, and under `AST_JIT` every list entry is a separate kernel input: NVRTC fails to compile kernels with a few hundred of them, as in TPC-DS q8's 400-entry list. Many short lists in one expression, or a long list with a nonconstant entry, can still add up to that many inputs; `max_ast_jit_op_count` (see [`min_ast_size`](#min_ast_size--per-subtree-mode-selection)) splits such expressions into several kernels. Tests are tagged `[large_in_list]`.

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

`abs(x)` on FLOAT, DOUBLE, DECIMAL and the integer types other than HUGEINT maps to
`function_id::abs` and runs `cudf::unary_operation` with `ABS`. NaN and infinities are preserved and
`abs(-0.0)` is `0.0`. The result has the input's type. The absolute value of the smallest value of a
signed integer type wraps in cuDF, where DuckDB raises an overflow error, so the evaluator checks
with `cudf::contains` whether the input holds that value and throws. The query then falls back to the
CPU, which raises DuckDB's error. Unsigned integers have no such value and are returned as they are.
HUGEINT falls back at plan time.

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
