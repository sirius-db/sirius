# Preparing public plan nodes

The public C `sirius_context_prepare[_with]` and C++ `Context::prepare[_with]` entry points bind a
builder-created plan to an engine. The named output terminal can contain a local Parquet scan,
filter, project, SINGLE aggregate, sort or top-N. Preparation does not invoke DuckDB's SQL binder
or optimizer and does not replace the caller's public plan.

## Preparation and execution boundary

`planner::bind_prepared_plan` creates an immutable tree of prepared bindings. It resolves relative
scan paths against the current working directory without normalizing `..` or following symlinks,
translates expressions to the engine AST, and binds operator parameters. The prepared plan retains
the original plan and engine. Expression trees in the bindings are immutable and are cloned when
operators are constructed.

The C API recursively validates every bound scan, including scans under the new operators.
`SourceCheck::at_prepare` additionally checks the Parquet footer; the default `at_open` defers file
I/O to execution. Execution checks file schemas again when opening them. Unsupported node kinds,
types, expressions or limits return `SIRIUS_UNSUPPORTED`; source validation failures return
`SIRIUS_SOURCE_MISMATCH`; invalid resource bindings return `SIRIUS_BINDING_MISMATCH`. Preparation
failure clears the output handle and releases partial bindings.

Start builds native physical operators from those bindings, using the runtime's operator options,
and enters the existing native execution and result-delivery path. No new execution object,
fragment coordinator or ownership model is introduced. Materialized host Arrow and discard output
continue to use the existing output terminal and completion/reporting behavior.

## Operator behavior

- **Project:** bind every named expression, preserving its type, scope and NULL behavior; start
  constructs a physical projection. Column references, literals and typed NULLs, comparisons,
  strict numeric casts, arithmetic, AND/OR/NOT, CASE, NULL tests, LIKE, YEAR and SUBSTRING lower
  to their existing engine expressions. A predicate or one project's combined expression trees
  may expand to at most 100,000 engine nodes. The budget is checked during translation, including
  duplication of shared expressions, rather than relying solely on cached builder size metadata.
- **SINGLE aggregate:** bind keys and measures without asking DuckDB to select overloads.
  Grouped aggregation uses the existing local aggregate, hash partition and grouped merge;
  ungrouped aggregation uses the existing local aggregate and global merge. AVG is expanded by
  the existing engine machinery into a sum and a non-NULL count, and divided during merge
  finalization. Groups with no measures implement distinct keys.
- **Numeric aggregate types:** Float32 SUM/AVG inputs are explicitly widened to Float64 before
  accumulation. Repeated measures over one Float32 column reuse its widening projection. MIN/MAX
  retain the original input type. Integer SUM uses the engine's wide accumulator and a strict
  result cast to the public Int64 type: an out-of-range final sum fails execution. An input batch
  whose subtotal exceeds Int64 can still contribute to a final sum that fits. Overflow handling
  remains the engine's existing strict-cast implementation, not a new selector.
- **Sort:** use the shared `build_sort_exchange` helper, including sampling, range partitioning
  and merge, with the caller's explicit directions and NULL placement. This establishes ordering
  across batches, not just within each batch. The internal sort exchange is local engine work;
  it does not introduce public exchange ports.
- **Top-N:** construct the local top-N followed by merge-top-N. Preparation rejects limits above
  INT32_MAX before the engine can narrow them to cuDF's signed row-index type.

Scans, expressions and output support Boolean, Int32, Int64, Float32, Float64, String and Date32.
Parquet Date32 fields require INT32 storage with a DATE annotation. Host Arrow export packs
Boolean values, copies Date32 days, and exports String validity, rebased
32-bit offsets and bytes. Sliced and empty strings are supported. A string result batch larger
than INT32_MAX bytes cannot use this UTF-8 layout and fails explicitly. NaN behavior for floating
MIN/MAX remains unspecified by the public builder contract.

## Comparison with the later stack implementation

This implementation follows [#3010](https://github.com/sirius-db/sirius/pull/3010)'s public
`Plan -> PreparedPlan -> Execution` architecture. The comparison below is against
[#2947](https://github.com/sirius-db/sirius/pull/2947) at
`deba0c51b30bc7a5fc7f724fe3a6075fe0a1a2f6`, rather than a claim about a future restack.

Both paths reuse native projections, the local/partition/merge aggregation chain, AVG's existing
state machinery, full sorts and merge-top-N. Both restore the public integer SUM result type
with a checked projection after the engine's wider aggregation.

The important differences are:

1. **Entry point and ownership:** #2947 exposes `sirius::plan::prepare` over several plans plus
   `execution_bindings`, returning a streaming-fragment specification or an `unsupported` result.
   This implementation extends the established public C API and its retained `PreparedPlan`,
   typed error codes, optional source checks, native start/wait and host Arrow output.
2. **What preparation binds:** this implementation stores the translated expressions and bound
   parameters before start. #2947 retains plan nodes in a fragment's operator-source callback
   and translates expressions while building its physical operators.
3. **Phase scope:** #2947 also lowers explicit PARTIAL and FINAL and wires their typed states
   through exchange ports. This change supports only the SINGLE phase already exposed by #2943.
   It does not add exchange routing, execution IDs, joins or runtime-filter nodes.
4. **Adaptation to this revision:** #2947 predates Float32 and the current public execution API.
   This path widens Float32 SUM/AVG inputs before accumulation, enforces the expression expansion
   budget during binding, rejects oversized top-N limits, and uses the current sort-chain helper.
   Its grouped local/partition schema explicitly describes AVG's expanded state columns, while
   the merge retains the final output schema.
5. **Output:** #2947's streaming-fragment integration does not itself extend the public host
   Arrow exporter. This implementation adds the String and Date32 output representations needed
   by the builder's grouping keys and MIN/MAX measures.

## Verification

Host tests in `test/cpp/plan/test_prepared_plan_nodes.cpp` cover binding every constructible
measure/type pair, nested-node traversal to scans, Float32 widening, strict integer SUM result
casts, expression translation and expansion limits, and top-N parameter refusal without GPU I/O.

GPU integration cases tagged `[prepared_nodes]` in
`test/cpp/config/test_public_execution_internal.cpp` exercise public prepare/start/Arrow/wait over
multiple Parquet batches, compare mixed aggregates and sort/top-N with DuckDB, check early source
validation beneath the new nodes, and cover empty aggregation, overflowing Int64 sums and sliced
String/Date32 export. The mixed-query and empty/overflow cases run all four expression strategies.
These require a working GPU runtime; passing host binding tests alone does not verify execution.

## Explicit aggregate phases

The public `Context::prepare` path supports `SINGLE`. It rejects `PARTIAL` and `FINAL`
with `unsupported`; those phases belong to fragment preparation later in the stack.
The builder can describe all three phases. Public preparation must never interpret
an explicit state-producing or state-consuming phase as `SINGLE`.

Float32 SUM and AVG states use Float64 sum columns and Int64 counts; MIN and MAX
retain Float32. Integer SUM overflow across explicit phases remains unspecified by
the state API. A public materialization contract for wide integer states is future work.

## Reconciliation when inserting this layer

The rebased fragment lowerer in #2947 calls `planner::lower_prepared_expression` and
`planner::bind_single_aggregate` / `lower_single_aggregate`. It no longer carries its
older expression translator or rejects Float64-to-Int64 casts supported by the base.
Both paths share checked SUM results, Float32 widening, CASE semantics and expansion
limits. Fragment PARTIAL also widens Float32 SUM/AVG before accumulation, and grouped
PARTIAL declares its expanded sum/count layout. Explicit FINAL retains mandatory
merging for a single batch with duplicate groups.

The entry points keep their ownership and result models: public preparation retains an
immutable binding tree and yields host Arrow or discard output; fragment preparation
accepts several plans, binds their exchange ports and produces an engine streaming
fragment. Joins and explicit phases are available through the fragment path. This
insertion does not expose the fragment API through `sirius_context_prepare`.

Existing sort range layouts and equal-key splitting from the newer base are preserved.
Exchange target lists are added without restoring the obsolete range-boundary setter.
Root exchange sinks remain terminal alongside the public Arrow collector, and generator
sources retain their input-free startup behavior.
