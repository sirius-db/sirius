# Scan, filter and project

The 256 lineitem files can be scanned and filtered independently. Where the result is needed
determines whether the plan ends with one stream or four.

## The question

**Q1 (shipped line revenue).** For every line item shipped on or before 1998-09-02, return its
order key, its line number and its revenue, defined as `l_extendedprice * (1 - l_discount)`.

## The single-worker plan

Start with one worker, `local[1]`, reading every lineitem file.

```text
Plan "q1_shipped_revenue"
worker sets: local[1]
Output "result" on local[1]
└─ Project [l_orderkey, l_linenumber, revenue = l_extendedprice * (1 - l_discount)]
   └─ Filter l_shipdate <= 1998-09-02
      └─ Scan lineitem [l_orderkey, l_linenumber, l_extendedprice, l_discount, l_shipdate]
                       on local[1]  shards=files_round_robin
```

Round robin deals all 256 files to `local#0`. `Output "result"` hands the rows to your program
through one `BatchReader`.

## Building it

The next chapter reuses two expressions, so each gets a function. Each takes the relation that
scopes its columns (see [Types, schemas and expressions](../part-1/04-schemas-and-expressions.md)).

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

// l_shipdate <= 1998-09-02, scoped to `rel`.
Result<Expression> shipped_by_cutoff(const Relation& rel) {
  SIRIUS_TRY(shipdate, rel.column("l_shipdate"));
  SIRIUS_TRY(cutoff, Value::date32(1998, 9, 2));
  return shipdate.le(Expression::literal(cutoff));
}

// l_extendedprice * (1 - l_discount), scoped to `rel`.
Result<Expression> revenue_of(const Relation& rel) {
  SIRIUS_TRY(price, rel.column("l_extendedprice"));
  SIRIUS_TRY(discount, rel.column("l_discount"));
  SIRIUS_TRY(one, Value::decimal("1", 15, 2));
  SIRIUS_TRY(kept, Expression::literal(one).sub(discount));
  return price.mul(kept);
}
```
```rust
use sirius::prelude::*;

// l_shipdate <= 1998-09-02, scoped to `rel`.
fn shipped_by_cutoff(rel: &Relation) -> Result<Expression, PlanError> {
    let shipdate = rel.column("l_shipdate")?;
    let cutoff = Value::date32(1998, 9, 2)?;
    shipdate.le(&Expression::literal(cutoff))
}

// l_extendedprice * (1 - l_discount), scoped to `rel`.
fn revenue_of(rel: &Relation) -> Result<Expression, PlanError> {
    let price = rel.column("l_extendedprice")?;
    let discount = rel.column("l_discount")?;
    let one = Value::decimal("1", 15, 2)?;
    let kept = Expression::literal(one).sub(&discount)?;
    price.mul(&kept)
}
```

The literal `1` is a `decimal(15,2)`, the type of `l_discount`, because Sirius never converts an
operand ([No implicit conversion](../part-1/04-schemas-and-expressions.md#no-implicit-conversion)).

The scan is the first distribution decision: it runs on the four-worker set, and
`Shards::files_round_robin()` says which worker reads which file.

```cpp
Result<Plan> q1(const Example& ex) {
  SIRIUS_TRY(scan, Relation::scan(ex.lineitem,
      ScanOptions::on(ex.four)
          .with_columns({"l_orderkey", "l_linenumber", "l_extendedprice",
                         "l_discount", "l_shipdate"})
          .with_shards(Shards::files_round_robin())));
  // ... continues below
```
```rust
fn q1(ex: &Example) -> Result<Plan, PlanError> {
    let scan = Relation::scan(&ex.lineitem,
        ScanOptions::on(&ex.four)
            .with_columns(&["l_orderkey", "l_linenumber", "l_extendedprice",
                            "l_discount", "l_shipdate"])
            .with_shards(Shards::files_round_robin()))?;
    // ... continues below
```

The filter and the projection are the same as on one worker. Their rows sit on four workers, so
the second distribution decision is a gather exchange to the one-worker set.

```cpp
  SIRIUS_TRY(shipped, shipped_by_cutoff(scan));
  SIRIUS_TRY(filtered, scan.filter(shipped));
  SIRIUS_TRY(revenue, revenue_of(filtered));
  SIRIUS_TRY(columns, filtered.pass_through({"l_orderkey", "l_linenumber"}));
  columns.push_back(revenue.named("revenue"));
  SIRIUS_TRY(projected, filtered.project(std::move(columns)));

  SIRIUS_TRY(gathered, projected.exchange(Exchange::gather(ex.one)));
  return Plan::from_root(gathered);
}
```
```rust
    let shipped = shipped_by_cutoff(&scan)?;
    let filtered = scan.filter(&shipped)?;
    let revenue = revenue_of(&filtered)?;
    let mut columns = filtered.pass_through(&["l_orderkey", "l_linenumber"])?;
    columns.push(revenue.named("revenue"));
    let projected = filtered.project(columns)?;

    let gathered = projected.exchange(&Exchange::gather(&ex.one, GatherOrder::any()))?;
    Plan::from_root(&gathered, "result")
}
```

`Plan::from_root` adds `Output "result"` on the root's worker set, which after the gather is
the one-worker set. In C++ the gather order defaults to `GatherOrder::any()`; Rust spells it out.

## The four-worker plan

```text
Plan "q1_shipped_revenue"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Exchange x1 gather -> set0[1]
   └─ Project [l_orderkey, l_linenumber, revenue = l_extendedprice * (1 - l_discount)]
      └─ Filter l_shipdate <= 1998-09-02
         └─ Scan lineitem [l_orderkey, l_linenumber, l_extendedprice, l_discount, l_shipdate]
                          on set1[4]  shards=files_round_robin
```

`set0[1]` is the one-worker set and `set1[4]` the four-worker set, numbered in the order they first
appear from the root. The distribution, from the scan up:

- The `Scan` produces `arbitrary(set1[4])`: each row is on exactly one of the four workers, with no
  promise about which.
- `Filter` and `Project` stream and keep that distribution. They run where their input is, so
  they need no `on` annotation.
- `Exchange x1 gather -> set0[1]` moves every row to `set0#0`. Its output is `single(set0[1])`.
- `Output "result" on set0[1]` delivers one reader to your program.

Compared with the single-worker plan, the worker sets changed and one `Exchange` was added.

`set0#0` is done receiving on `x1` after four end-of-stream messages, one per worker of `set1[4]`.
A worker that filtered out every row still sends one (see [The exchange
protocol](../part-2/03-exchanges.md#the-exchange-protocol)).

### Which worker reads which file

File `i` goes to worker `i mod 4`, so `set1#2` reads files 2, 6, 10 and so on up to 254. The lists
are fixed when the plan is built, and the fingerprint covers them (see [Putting a scan on a
set](../part-2/02-workers-and-scans.md#putting-a-scan-on-a-set)). `with_shards(true)` prints them:

```cpp
  std::cout << plan.explain(ExplainOptions::defaults().with_shards(true));
```
```rust
    println!("{}", plan.explain(&ExplainOptions::default().with_shards(true)));
```

```text
         └─ Scan lineitem [l_orderkey, l_linenumber, l_extendedprice, l_discount, l_shipdate]
                          on set1[4]  shards=files_round_robin
                          set1#0: files=[0, 4, 8, ..., 252] (64 of 256)
                          set1#1: files=[1, 5, 9, ..., 253] (64 of 256)
                          set1#2: files=[2, 6, 10, ..., 254] (64 of 256)
                          set1#3: files=[3, 7, 11, ..., 255] (64 of 256)
```

## Alternatives and trade-offs

### Partitioned output: four readers instead of one

A gather suits one consumer that wants the whole result. To write each worker's rows to its own
file, or to feed four consumers in parallel, skip the gather and put the `Output` on the four-worker
set. It is the only set left, so it prints as `set0[4]`:

```text
Plan "q1_shipped_revenue"
worker sets: set0[4]
Output "result" on set0[4]
└─ Project [l_orderkey, l_linenumber, revenue = l_extendedprice * (1 - l_discount)]
   └─ Filter l_shipdate <= 1998-09-02
      └─ Scan lineitem [l_orderkey, l_linenumber, l_extendedprice, l_discount, l_shipdate]
                       on set0[4]  shards=files_round_robin
```

Call `Plan::from_root(projected)` before adding the gather. With local bindings, `start()`
returns four readers, each tagged with its worker, `set0#0` to `set0#3`. A program writing four
output files can drain the streams concurrently, writing each batch to the file for that worker.
Once all streams end, `wait()` reports whether the execution succeeded.
[End of stream is not success](../part-1/06-prepare-and-execute.md#end-of-stream-is-not-success)

The result shape is part of the plan, so `explain()` shows it and the fingerprint covers it.
[Routing moves into the plan](../part-2/01-everything-in-the-plan.md#routing-moves-into-the-plan)
lists the shapes.

All readers are in the process that runs the plan (see [Readers go where the Output
lives](../part-2/04-ports-and-bindings.md#readers-go-where-the-output-lives)). Across processes,
only a plan with an `Output` gives readers. To read each process's rows where they were produced,
give each process's plan its own `Output`; the plans then need no ports at all.

### Pushing the filter into the scan

A Parquet reader can skip row groups whose statistics rule out the predicate, and drop rows while
decoding, but only if the predicate reaches the scan. `rewrite::push_filters_into_scans` puts it
there (see [Plan-to-plan
rewrites](../part-5/05-plan-to-plan-rewrites.md#push_filters_into_scans-pushdown-made-visible))
and returns a new plan:

```cpp
  SIRIUS_TRY(pushed, rewrite::push_filters_into_scans(plan));
  std::cout << pushed.explain();
```
```rust
    let pushed = rewrite::push_filters_into_scans(&plan)?;
    println!("{}", pushed.explain(&ExplainOptions::default()));
```

The scan gains a `pushed=` line. Nothing else changes:

```text
Output "result" on set0[1]
└─ Exchange x1 gather -> set0[1]
   └─ Project [l_orderkey, l_linenumber, revenue = l_extendedprice * (1 - l_discount)]
      └─ Filter l_shipdate <= 1998-09-02
         └─ Scan lineitem [l_orderkey, l_linenumber, l_extendedprice, l_discount, l_shipdate]
                          on set1[4]  shards=files_round_robin
                          pushed=l_shipdate <= 1998-09-02
```

The `Filter` stays. A pushed predicate is a pruning hint: the scan may drop rows it proves cannot
match, but need not drop every non-matching row, so the plan is exact only with the `Filter` above
it. The rewrite never adds, removes or changes an `Exchange`.

Preparation never applies a rewrite for you: to run with the pushed predicate, prepare the pushed
plan. A host that runs a query as plans in several processes applies the rewrite to each plan it
wants pushed. `prepared.plan()` returns the plan you passed in, pushed predicate included:

```cpp
  SIRIUS_TRY(prepared, context.prepare(pushed, Bindings::local()));
  std::cout << prepared.plan().explain();
```
```rust
    let prepared = context.prepare(&pushed, Bindings::local())?;
    println!("{}", prepared.plan().explain(&ExplainOptions::default()));
```

### Other ways to shard the scan

`files_round_robin` fits Q1 because the files are about the same size. Other
[shard kinds](../part-2/02-workers-and-scans.md#shard-kinds) fit other cases:

- **`Shards::byte_ranges(target_bytes)`** gives workers similar amounts of data when file sizes
  vary. It cuts by sizes you declare, so the source must list
  [sized files](../part-2/02-workers-and-scans.md#sized-files).
- **`Shards::explicit_splits(...)`** lists each worker's splits by hand.
- **`Shards::replicated()`** makes every worker read everything. For Q1 that would multiply every
  result row. It suits a small table that every worker needs, as in the
  [broadcast join](03-broadcast-join.md) chapter.

A host that plans its own scan ranges passes them with `Shards::splits`. The plan reads exactly
those splits, dealt round-robin over its workers (see [Under someone else's
scheduler](../part-4/02-starrocks.md)).

### Ordered arrival

Q1 asks for no order, so it uses `GatherOrder::any()`, which interleaves batches from the four
senders as they arrive. [Gather](../part-2/03-exchanges.md#gather) covers
`GatherOrder::by_worker()` and `GatherOrder::merge(keys)`, and the [sort
chapter](06-sort-top-n-and-limit.md) uses both.

## Running it

Prepare the plan with `Bindings::local()` on the machine with four GPUs:

```cpp
  SIRIUS_TRY(plan, q1(ex));
  SIRIUS_TRY(prepared, context.prepare(plan, Bindings::local()));
  SIRIUS_TRY(result, std::move(prepared).collect());
```
```rust
    let plan = q1(&ex)?;
    let prepared = context.prepare(&plan, Bindings::local())?;
    let result = prepared.collect()?;
```

`Bindings::local()` puts `set1#k` on GPU `k` and `set0#0` on GPU 0 (see [One process, or
two](00-running-example.md#one-process-or-two)). From `set1#0` to `set0#0` the bytes stay on GPU 0,
which the two workers share. From `set1#1..3` they are copied between GPUs in the process. The
copies never change the result.

## Across two processes

On two machines with two GPUs each, the host writes three plans
([One process, or two](00-running-example.md#one-process-or-two)):

- `q1_scan_side` in process A: scan files 0 to 127 on two workers, filter, project, and send the
  rows on the gather sink port `x1` as senders 0 and 1.
- `q1_scan_side` in process B: the same over files 128 to 255, as senders 2 and 3.
- `q1_result_side` in process A: receive the rows on the gather source port `x1` and hold the
  `Output`.

`q1_rows(lineitem, set)` stands for Q1's scan, filter and projection from [Building
it](#building-it), on the given set. The scan side ends in a sink port. Its contract says gather,
four senders in all, and this plan's first sender position:

```cpp
Result<Plan> q1_scan_side(const HalfExample& half, std::uint32_t first_sender) {
  SIRIUS_TRY(projected, q1_rows(half.lineitem, half.two));

  SIRIUS_TRY(x1, ExchangeId::create(1));
  auto to_one = PortMode::gather(GatherOrder::any());
  SIRIUS_TRY(x1_spec, ExchangeSpec::create(projected.schema(), to_one, 4));
  SIRIUS_TRY(x1_out, x1_spec.sink(first_sender));
  SIRIUS_TRY(sink, projected.exchange_sink(x1, x1_out));
  return Plan::create({sink});
}
```
```rust
fn q1_scan_side(half: &HalfExample, first_sender: u32) -> Result<Plan, PlanError> {
    let projected = q1_rows(&half.lineitem, &half.two)?;

    let x1 = ExchangeId::try_new(1)?;
    let to_one = PortMode::gather(GatherOrder::any());
    let x1_spec = ExchangeSpec::try_new(&projected.schema(), &to_one, 4)?;
    let x1_out = x1_spec.sink(first_sender)?;
    let sink = projected.exchange_sink(x1, &x1_out)?;
    Plan::try_new(vec![sink], vec![])
}
```

Process A builds it with `first_sender` 0, and process B with 2. B's plan prints:

```text
Plan "q1_scan_side"
worker sets: set0[2]
ports: x1 out
ExchangeSink x1 gather -> port  senders=2..3/4
└─ Project [l_orderkey, l_linenumber, revenue = l_extendedprice * (1 - l_discount)]
   └─ Filter l_shipdate <= 1998-09-02
      └─ Scan lineitem [l_orderkey, l_linenumber, l_extendedprice, l_discount, l_shipdate]
                       on set0[2]  shards=files_round_robin
```

The result side starts at a source port with the same mode and sender count. `rows` is the schema
of the projected rows; the host has it from building the scan side, as `projected.schema()`.

```cpp
Result<Plan> q1_result_side(const HalfExample& half, const Schema& rows) {
  SIRIUS_TRY(x1, ExchangeId::create(1));
  auto to_one = PortMode::gather(GatherOrder::any());
  SIRIUS_TRY(x1_spec, ExchangeSpec::create(rows, to_one, 4));
  SIRIUS_TRY(x1_in, x1_spec.source({}));
  SIRIUS_TRY(received, Relation::exchange_source(x1, x1_in, half.one));
  return Plan::from_root(received);
}
```
```rust
fn q1_result_side(half: &HalfExample, rows: &Schema) -> Result<Plan, PlanError> {
    let x1 = ExchangeId::try_new(1)?;
    let to_one = PortMode::gather(GatherOrder::any());
    let x1_spec = ExchangeSpec::try_new(rows, &to_one, 4)?;
    let x1_in = x1_spec.source([])?;
    let received = Relation::exchange_source(x1, &x1_in, &half.one)?;
    Plan::from_root(&received, "result")
}
```

```text
Plan "q1_result_side"
worker sets: set0[1]
ports: x1 in
Output "result" on set0[1]
└─ ExchangeSource x1 gather <- 4 senders  on set0[1]
```

The host gives all three plans the same execution id and connects `x1`: both sink ports lead to
the source port in process A. Process A runs two plans on its two GPUs. The host may submit
`q1_result_side` first: its source port waits for first contact, and its task yields until rows
arrive.

At first contact, the source port compares its spec with each sink port's: the schema, gather
mode and four senders. The two sinks claim sender positions 0 and 1, and 2 and 3, so the
edge is complete. Had process B's projection kept `l_shipdate`, the schemas would differ, and both
ends would fail with `binding_mismatch` before any row crossed.

`set0#0` of the result side is done after four ends of stream, one per sender, and process A reads
the result from its one reader. The scan sides have no `Output`; their `wait()` returns once their
workers have sent their rows.

If process B's plan fails, the result side fails at `x1`, and process A's scan side sees its port
close. The host decides whether to rerun the query, with a new execution id
([Failure and recovery](../part-2/04-ports-and-bindings.md#failure-and-recovery)).

## What the engine does

On each worker of the four-worker set, the part below `x1` runs as one chain of streaming engine
operators. A `GPU_SCAN` source decodes each split into GPU columns. The Parquet path already skips
row groups by footer statistics and can apply a row filter during decode, keeping the full
predicate as a residual. `FILTER` and `PROJECTION` stream batch by batch, and `PROJECTION` passes
`l_orderkey` and `l_linenumber` through without copying.

Within a process, the scan manager coalesces row groups and schedules work across GPUs.
Across ranks, upstream's distributed planner assigns byte ranges for eligible local files and
assigns remote files by rank. Q1 instead fixes a per-worker file list when it builds the scan.
[Upstream scan splitting](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/distributed-sirius.md#the-plan-rewrite)

`x1` lowers to a hand-off on the same GPU or a copy between GPUs. A port to another process lowers
to the exchange sink and source operators. `Output` lowers to the result sink that feeds your
`BatchReader`. See [From plan to pipelines](../part-5/01-from-plan-to-pipelines.md) and
[Exchanges in the engine](../part-5/02-exchanges-in-the-engine.md).
