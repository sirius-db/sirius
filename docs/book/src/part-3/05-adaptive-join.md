# Adaptive join

For a single day's orders, the filtered build side might be small enough to broadcast. Q5
measures its size before choosing. Both join inputs must follow the same decision: if one worker
keeps its line items locally while another expects them to arrive by hash partition, they can
miss matches.

## The question

**Q5 (one day's revenue).** For orders placed on 1995-03-15, compute each order's discounted
revenue from its line items, returned with the order key and order date. How many orders match is
unknown when you build the plan.

## The single-worker plan

On one worker there is no exchange, so there is nothing to choose.

```text
Plan "q5_day_revenue"
worker sets: local[1]
Output "result" on local[1]
└─ Aggregate keys=[o_orderkey, o_orderdate] measures=[revenue = sum(rev)]
   └─ Project [o_orderkey, o_orderdate, rev = l_extendedprice * (1 - l_discount)]
      └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=single
         ├─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on local[1]  shards=files_round_robin
         └─ Filter o_orderdate == 1995-03-15
            └─ Scan orders [o_orderkey, o_orderdate]  on local[1]  shards=files_round_robin
```

## Building the adaptive plan

The steps below build the adaptive join by hand. [The shortcut](#the-shortcut) produces the same
plan in one call.

### Step 1: measure the build side

`observe` passes rows through without blocking and publishes a `Statistics` value when its input
ends. Here it counts the bytes of the filtered orders on each worker.

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

Result<Plan> q5_plan(const TableSource& lineitem, const TableSource& orders,
                     const WorkerSet& one, const WorkerSet& four) {
  SIRIUS_TRY(orders_scan, Relation::scan(orders, ScanOptions::on(four)
      .with_columns({"o_orderkey", "o_orderdate"})
      .with_shards(Shards::files_round_robin())));
  SIRIUS_TRY(date, orders_scan.column("o_orderdate"));
  SIRIUS_TRY(march_15, Value::date32(1995, 3, 15));
  SIRIUS_TRY(on_day, date.eq(Expression::literal(march_15)));
  SIRIUS_TRY(day_orders, orders_scan.filter(on_day));
  SIRIUS_TRY(observed, day_orders.observe(StatisticsSpec::bytes()));   // ~> s1, partial
  SIRIUS_TRY(total, observed.statistics.merge_to(four));            // s2, global
```
```rust
use sirius::prelude::*;

fn q5_plan(lineitem: &TableSource, orders: &TableSource,
           one: &WorkerSet, four: &WorkerSet) -> Result<Plan, PlanError> {
    let orders_scan = Relation::scan(orders, ScanOptions::on(four)
        .with_columns(&["o_orderkey", "o_orderdate"])
        .with_shards(Shards::files_round_robin()))?;
    let date = orders_scan.column("o_orderdate")?;
    let march_15 = Value::date32(1995, 3, 15)?;
    let on_day = date.eq(&Expression::literal(march_15))?;
    let day_orders = orders_scan.filter(&on_day)?;
    let observed = day_orders.observe(StatisticsSpec::bytes())?;   // ~> s1, partial
    let total = observed.statistics.merge_to(four)?;            // s2, global
```

Each worker's `s1` counts only its own rows, so it is `partial`. `merge_to(four)` inserts a
`ValueExchange` that sums the four counts and delivers the total, `s2`, to every worker of the
four-worker set. That makes `s2` `global` on `set1[4]`, so every worker can evaluate the decision
from the same value.

### Step 2: decide

`Decision::threshold` is a pure rule over a global statistic: at most 64 MiB gives the first label,
anything more gives the second.

```cpp
  SIRIUS_TRY(choice, Decision::threshold(total, Metric::bytes, 64 << 20,
                                         "broadcast", "partitioned"));   // d1
```
```rust
    let choice = Decision::threshold(&total, Metric::Bytes, 64 << 20,
                                     "broadcast", "partitioned")?;   // d1
```

There is no coordinator. Every worker receives the same `s2`, applies the same rule, and gets the
same label. `Metric::bytes` counts *logical* bytes and the threshold is an integer, so neither a
storage format nor rounding can make two workers disagree.
[Why every worker picks the same label](../part-2/06-adaptive-plans.md#why-every-worker-picks-the-same-label)
has the reasons and the engine's run-time check of the label.

A plan can also decide once on the one-worker set and deliver the label through a
`ValueExchange` (V15; see
[Deciding on a leader](../part-2/06-adaptive-plans.md#deciding-on-a-leader)).

### Step 3: two exchanges, one decision

Each side of the join gets an exchange decided by `d1`, with one alternative per label.

```cpp
  SIRIUS_TRY(build_route, Exchange::decided_by(choice, {
      {"broadcast", Exchange::broadcast(four)},
      {"partitioned", Exchange::hash({"o_orderkey"}, four)}}));
  SIRIUS_TRY(probe_route, Exchange::decided_by(choice, {
      {"broadcast", Exchange::forward()},
      {"partitioned", Exchange::hash({"l_orderkey"}, four)}}));
  SIRIUS_TRY(lineitem_scan, Relation::scan(lineitem, ScanOptions::on(four)
      .with_columns({"l_orderkey", "l_extendedprice", "l_discount"})
      .with_shards(Shards::files_round_robin())));
  SIRIUS_TRY(probe, lineitem_scan.exchange(probe_route));
  SIRIUS_TRY(build, observed.relation.exchange(build_route));
```
```rust
    let build_route = Exchange::decided_by(&choice, vec![
        ("broadcast", Exchange::broadcast(four)),
        ("partitioned", Exchange::hash(&["o_orderkey"], four,
                                       Partitions::one_per_worker(), HashScheme::v1()))])?;
    let probe_route = Exchange::decided_by(&choice, vec![
        ("broadcast", Exchange::forward()),
        ("partitioned", Exchange::hash(&["l_orderkey"], four,
                                       Partitions::one_per_worker(), HashScheme::v1()))])?;
    let lineitem_scan = Relation::scan(lineitem, ScanOptions::on(four)
        .with_columns(&["l_orderkey", "l_extendedprice", "l_discount"])
        .with_shards(Shards::files_round_robin()))?;
    let probe = lineitem_scan.exchange(&probe_route)?;
    let build = observed.relation.exchange(&build_route)?;
```

The probe side's "broadcast" alternative is `forward`: worker *i* sends to worker *i*, which moves
nothing. It is still an exchange, so the plan has the same shape whichever label wins.

The join checks each label separately (V10). Under "broadcast" it sees a replicated build and a
forwarded probe, a valid `broadcast_build`. Under "partitioned" it sees two co-partitioned hash
exchanges, a valid `co_partitioned` join. One `Decision` drives both exchanges, so a broadcast
build can never meet a hashed probe.

### Step 4: join and a two-phase aggregate

```cpp
  SIRIUS_TRY(on, JoinOn::keys({{"l_orderkey", "o_orderkey"}}));
  SIRIUS_TRY(joined, probe.join(build, JoinType::inner, std::move(on), JoinOptions::defaults()));
  SIRIUS_TRY(price, joined.column("l_extendedprice"));
  SIRIUS_TRY(discount, joined.column("l_discount"));
  SIRIUS_TRY(unit, Value::decimal("1", 15, 2));
  SIRIUS_TRY(one_minus, Expression::literal(unit).sub(discount));
  SIRIUS_TRY(rev, price.mul(one_minus));
  SIRIUS_TRY(columns, joined.pass_through({"o_orderkey", "o_orderdate"}));
  columns.push_back(rev.named("rev"));
  SIRIUS_TRY(projected, joined.project(std::move(columns)));
  SIRIUS_TRY(rev_col, projected.column("rev"));
  SIRIUS_TRY(revenue, Measure::sum("revenue", rev_col));
  SIRIUS_TRY(partial, projected.aggregate_partial({"o_orderkey", "o_orderdate"}, {revenue}));
  SIRIUS_TRY(gathered, partial.exchange(Exchange::gather(one)));
  SIRIUS_TRY(totals, gathered.aggregate_final());
  return Plan::from_root(totals);
}
```
```rust
    let on = JoinOn::keys(&[("l_orderkey", "o_orderkey")])?;
    let joined = probe.join(&build, JoinType::Inner, on, JoinOptions::default())?;
    let price = joined.column("l_extendedprice")?;
    let discount = joined.column("l_discount")?;
    let unit = Value::decimal("1", 15, 2)?;
    let one_minus = Expression::literal(unit).sub(&discount)?;
    let rev = price.mul(&one_minus)?;
    let mut columns = joined.pass_through(&["o_orderkey", "o_orderdate"])?;
    columns.push(rev.named("rev"));
    let projected = joined.project(columns)?;
    let rev_col = projected.column("rev")?;
    let revenue = Measure::sum("revenue", &rev_col)?;
    let partial = projected.aggregate_partial(&["o_orderkey", "o_orderdate"], vec![revenue])?;
    let gathered = partial.exchange(&Exchange::gather(one, GatherOrder::any()))?;
    let totals = gathered.aggregate_final()?;
    Plan::from_root(&totals, "result")
}
```

Q4's aggregate had one phase. This one needs two, because the join's output distribution is
`decided` and downstream checks use the meet of the alternatives (see
[The other cost](../part-2/06-adaptive-plans.md#the-other-cost-a-weaker-distribution)). Under
"broadcast" the output has the probe's distribution, `arbitrary(set1[4])`. Under "partitioned"
it is `hashed` on the order key. The meet is `arbitrary`, and V6 rejects a single-phase grouped
aggregate over `arbitrary` rows, so `projected.aggregate(...)` fails here.

The second phase costs little for Q5: one day's orders give few groups, and the partial aggregate
shrinks them before `x3`.

## The four-worker plan

```text
Plan "q5_day_revenue"
worker sets: set0[1], set1[4]
values:
  s2 = ValueExchange merge s1 -> set1[4]
  d1 = Decide threshold(s2.bytes, at_most=64MiB) -> [broadcast, partitioned]
Output "result" on set0[1]
└─ Aggregate final keys=[o_orderkey, o_orderdate]
   └─ Exchange x3 gather -> set0[1]
      └─ Aggregate partial keys=[o_orderkey, o_orderdate] measures=[revenue = sum(rev)]
         └─ Project [o_orderkey, o_orderdate, rev = l_extendedprice * (1 - l_discount)]
            └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=decided(d1)
               ├─ Exchange x1 <~ d1 {broadcast: forward, partitioned: hash(l_orderkey)} -> set1[4]
               │  └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on set1[4]  shards=files_round_robin
               └─ Exchange x2 <~ d1 {broadcast: broadcast, partitioned: hash(o_orderkey)} -> set1[4]
                  └─ Observe bytes ~> s1
                     └─ Filter o_orderdate == 1995-03-15
                        └─ Scan orders [o_orderkey, o_orderdate]  on set1[4]  shards=files_round_robin
```

`set0[1]` is the one-worker set and `set1[4]` the four-worker set. The adaptive mechanism is the
`Observe` line, the two `values:` lines and the two decided exchanges. None of it is inside the
join.

### The shortcut

`JoinOptions::with_adaptive_broadcast(b)` writes steps 1 to 3 for you. Both inputs must be on the
same worker set with no exchange directly below them.

```cpp
  SIRIUS_TRY(on, JoinOn::keys({{"l_orderkey", "o_orderkey"}}));
  SIRIUS_TRY(joined, lineitem_scan.join(day_orders, JoinType::inner, std::move(on),
      JoinOptions::defaults().with_adaptive_broadcast(64 << 20)));
```
```rust
    let on = JoinOn::keys(&[("l_orderkey", "o_orderkey")])?;
    let joined = lineitem_scan.join(&day_orders, JoinType::Inner, on,
        JoinOptions::default().with_adaptive_broadcast(64 << 20))?;
```

`explain()` of a plan built this way prints the same tree as above
([rule 5](../part-2/01-everything-in-the-plan.md#the-ownership-rule); see
[The sugar, and what it expands to](../part-2/06-adaptive-plans.md#the-sugar-and-what-it-expands-to)).
A host that already decides broadcast from measured bytes builds its adaptive joins this way;
[Part IV](../part-4/01-duckdb-extension.md) shows one.

## How it runs

Each worker of `set1[4]` scans every fourth file: `set1#1` reads lineitem files 1, 5, 9, ..., 253
(64 of 256) and orders files 1, 5, ..., 61 (16 of 64). Neither scan waits. Scanned line items and
filtered orders queue at the inputs of `x1` and `x2`. The queues are backed by spillable
repositories, so a large backlog moves to host memory or disk and the scans keep reading.

Statistics and decisions are required values, so `x1` and `x2` cannot send a row until `d1`
exists. That happens only after every orders worker has finished, because `Observe` publishes at
end of stream and the merge needs all four.

`d1` itself is never sent between workers. Every worker of `set1[4]` gets the merged `s2` and
evaluates `Decide` locally from it, and both exchanges on that worker use the label it computed.

## What actually ran

The plan runs in one process. `context.prepare(plan, Bindings::local())` places the four workers
of `set1[4]` on this context's four GPUs and `set0#0` on the first. The report records each
decision: its label, the inputs it saw and the resolved counts.
`resolved_plan()` is the plan with every decision substituted (see
[After the run](../part-2/06-adaptive-plans.md#after-the-run-decisions-and-the-resolved-plan)).

```cpp
  SIRIUS_TRY(prepared, context.prepare(plan, Bindings::local()));
  SIRIUS_TRY(result, std::move(prepared).collect());
  std::cout << result.report.decisions().size() << " decision(s)\n";
  std::cout << result.report.resolved_plan().explain();
```
```rust
    let prepared = context.prepare(&plan, Bindings::local())?;
    let result = prepared.collect()?;
    println!("{} decision(s)", result.report.decisions().len());
    println!("{}", result.report.resolved_plan().explain(&ExplainOptions::default()));
```

With a few megabytes of orders, `d1` chooses "broadcast" and the resolved plan reads:

```text
Plan "q5_day_revenue" (resolved)
worker sets: set0[1], set1[4]
values:
  s2 = ValueExchange merge s1 -> set1[4]
  d1 = broadcast (resolved)
Output "result" on set0[1]
└─ Aggregate final keys=[o_orderkey, o_orderdate]
   └─ Exchange x3 gather -> set0[1]
      └─ Aggregate partial keys=[o_orderkey, o_orderdate] measures=[revenue = sum(rev)]
         └─ Project [o_orderkey, o_orderdate, rev = l_extendedprice * (1 - l_discount)]
            └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=broadcast_build
               ├─ Exchange x1 forward -> set1[4]
               │  └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on set1[4]  shards=files_round_robin
               └─ Exchange x2 broadcast -> set1[4]
                  └─ Observe bytes ~> s1
                     └─ Filter o_orderdate == 1995-03-15
                        └─ Scan orders [o_orderkey, o_orderdate]  on set1[4]  shards=files_round_robin
```

The aggregate stays two-phase: resolving substitutes the decision and does not re-plan.

## Alternatives and trade-offs

### Deciding the partition count too

Under "partitioned" the hash exchanges produce one partition per worker by default. A large build
may be better split into more, smaller partitions, which each worker handles one at a time. A
second decision chooses the count from the same merged statistic:

```text
values:
  s2 = ValueExchange merge s1 -> set1[4]
  d1 = Decide threshold(s2.bytes, at_most=64MiB) -> [broadcast, partitioned]
  d2 = Decide partition_count(s2.bytes, target=1GiB, min=4, max=64)
...
├─ Exchange x1 <~ d1 {broadcast: forward, partitioned: hash(l_orderkey) partitions=<~d2} -> set1[4]
...
└─ Exchange x2 <~ d1 {broadcast: broadcast, partitioned: hash(o_orderkey) partitions=<~d2} -> set1[4]
```

```cpp
  SIRIUS_TRY(count, Decision::partition_count(total, PartitionCountPolicy{1ull << 30, 4, 64}));
  auto hashed_build = Exchange::hash({"o_orderkey"}, four, Partitions::decided_by(count));
  auto hashed_probe = Exchange::hash({"l_orderkey"}, four, Partitions::decided_by(count));
```
```rust
    let count = Decision::partition_count(&total,
        PartitionCountPolicy { target_bytes: 1 << 30, min: 4, max: 64 })?;
    let hashed_build = Exchange::hash(&["o_orderkey"], four, Partitions::decided_by(&count), HashScheme::v1());
    let hashed_probe = Exchange::hash(&["l_orderkey"], four, Partitions::decided_by(&count), HashScheme::v1());
```

Pass `hashed_build` and `hashed_probe` as the "partitioned" alternatives of the two `decided_by`
calls from step 3. `partition_count` takes `ceil(bytes / target)` and clamps it to `[min, max]`.
Partition *p* goes to worker `p mod 4`, so with 64 partitions `set1#2` receives
`partitions=[2, 6, ..., 62] (16 of 64)`.

Both exchanges must use the same decision (V20). The join pairs partition *p* of one side with
partition *p* of the other, so with different counts the same key would land in different
partitions and the join would silently lose matches (see
[Deciding the partition count](../part-2/06-adaptive-plans.md#deciding-the-partition-count)).

### Other choices

- **Pick statically.** If you know the build is small, write Q3's broadcast join. If you know it is
  large, write Q4's partitioned join and keep its single-phase aggregate. Adaptivity costs a
  weaker output distribution (the meet), a wait for `d1`, and buffered rows.
- **Measure rows.** `StatisticsSpec::rows()` with `Metric::rows` works the same
  way. Logical bytes track memory and transfer cost more directly.
- **Final aggregate on the four workers.** Hash the partial states on the group keys across
  `set1[4]`, finish there, and gather the results. With few groups the extra exchange is not worth
  it.

## Across two processes

The decision stays inside one plan. A decided exchange may not sit on a port, and statistics and
decisions do not cross plans
([Ports and bindings](../part-2/04-ports-and-bindings.md#value-ports)). So when Q5's orders and
line items are spread over two processes, the host chooses the routing when it writes the plans:
a broadcast port for the filtered orders, as in [Q3](03-broadcast-join.md), or hash ports on the
order key, as in [Q4](04-partitioned-join-and-runtime-filters.md#across-two-processes). It can
base that choice on its own estimate or on a count it measures first. Each plan can still decide
among its own in-plan exchanges. The two-phase aggregate can span the plans: each process's
partial aggregate ends at a gather sink port, and the plan with the `Output` finishes the states
after its gather source port. The port contract carries the state type of `revenue`, such as
`sum_state<decimal(38,4)>`, so both ends agree on how to finish it
([Port contracts](../part-2/04-ports-and-bindings.md#port-contracts)).

## What the engine does

For a local multi-GPU join, the layout callback in Sirius already uses measurements and
estimates to choose among eligible strategies. For a cross-rank join, the distributed planner
chooses the exchange earlier from estimates. Inside one process, Q5 makes the measured statistic,
threshold and two routing alternatives visible before the run, and the report records the chosen
label. Across processes, the host chooses each plan's exchanges when it writes the plans.
[Local and cross-rank policies](../part-2/06-adaptive-plans.md#adaptivity-today)
