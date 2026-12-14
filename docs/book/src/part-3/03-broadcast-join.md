# Broadcast join

Q3 joins customers to the 25 nations. Copying those 25 rows to each customer worker lets the
large customer table stay where it was scanned. The replicated input tells the join it can
build a complete nation lookup table on every worker.

## The question

**Q3 (BUILDING customers per nation).** For customers in the BUILDING market segment, the number
of customers and their total account balance, per nation name.

`customer` is spread over 16 files. `nation` is one file with 25 rows.

## The single-worker plan

```text
Plan "q3_building_by_nation"
worker sets: local[1]
Output "result" on local[1]
└─ Aggregate keys=[n_name] measures=[customers = count_star(), balance = sum(c_acctbal)]
   └─ Join inner keys=[c_nationkey == n_nationkey] build=right  mode=single
      ├─ Filter c_mktsegment == "BUILDING"
      │  └─ Scan customer [c_nationkey, c_mktsegment, c_acctbal]  on local[1]  shards=files_round_robin
      └─ Scan nation [n_nationkey, n_name]  on local[1]  shards=files_round_robin
```

The right input is the [build side](../part-1/07-aggregates-joins-and-ordering.md#the-build-side)
(`build=right`, the default): the join builds a hash table from `nation` and streams the filtered
customers, the probe side, through it.

Both inputs are `single(local[1])`, so `mode=single`. On four workers the mode depends on the
exchanges below the join.

## Building it

The four-worker set reads and filters the customers, a quarter of the files each. The one-worker
set reads the nations once and broadcasts them to all four workers:

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

Result<Plan> q3(const Example& ex) {
  SIRIUS_TRY(customers, Relation::scan(ex.customer,
      ScanOptions::on(ex.four)
          .with_columns({"c_nationkey", "c_mktsegment", "c_acctbal"})
          .with_shards(Shards::files_round_robin())));
  SIRIUS_TRY(segment, customers.column("c_mktsegment"));
  SIRIUS_TRY(building, segment.eq(Expression::literal(Value::string("BUILDING"))));
  SIRIUS_TRY(probe, customers.filter(building));

  SIRIUS_TRY(nations, Relation::scan(ex.nation,
      ScanOptions::on(ex.one).with_columns({"n_nationkey", "n_name"})));
  SIRIUS_TRY(build, nations.exchange(Exchange::broadcast(ex.four)));
  // ... continues below
```
```rust
use sirius::prelude::*;

fn q3(ex: &Example) -> Result<Plan, PlanError> {
    let customers = Relation::scan(&ex.customer,
        ScanOptions::on(&ex.four)
            .with_columns(&["c_nationkey", "c_mktsegment", "c_acctbal"])
            .with_shards(Shards::files_round_robin()))?;
    let segment = customers.column("c_mktsegment")?;
    let building = segment.eq(&Expression::literal(Value::string("BUILDING")))?;
    let probe = customers.filter(&building)?;

    let nations = Relation::scan(&ex.nation,
        ScanOptions::on(&ex.one).with_columns(&["n_nationkey", "n_name"]))?;
    let build = nations.exchange(&Exchange::broadcast(&ex.four))?;
    // ... continues below
```

`build` is now replicated on the four-worker set: each of its workers holds all 25 nations. `probe`
is arbitrary on the same set. A join needs both inputs on the same set. Joining a relation on the
one-worker set directly with one on the four-worker set is `invalid_plan`.

Now join, then aggregate. Join keys are column names, one pair per key. Both keys of a pair need
the same type, here `int32`
([No implicit conversion](../part-1/04-schemas-and-expressions.md#no-implicit-conversion)).

```cpp
  SIRIUS_TRY(on, JoinOn::keys({{"c_nationkey", "n_nationkey"}}));
  SIRIUS_TRY(joined, probe.join(build, JoinType::inner, std::move(on), JoinOptions::defaults()));
  SIRIUS_TRY(balance, joined.column("c_acctbal"));
  SIRIUS_TRY(sum_balance, Measure::sum("balance", balance));
  SIRIUS_TRY(partial, joined.aggregate_partial(
      {"n_name"}, {Measure::count_star("customers"), sum_balance}));
  SIRIUS_TRY(at_one, partial.exchange(Exchange::gather(ex.one)));
  SIRIUS_TRY(result, at_one.aggregate_final());
  return Plan::from_root(result);
}
```
```rust
    let on = JoinOn::keys(&[("c_nationkey", "n_nationkey")])?;
    let joined = probe.join(&build, JoinType::Inner, on, JoinOptions::default())?;
    let balance = joined.column("c_acctbal")?;
    let sum_balance = Measure::sum("balance", &balance)?;
    let partial = joined.aggregate_partial(
        &["n_name"], vec![Measure::count_star("customers"), sum_balance])?;
    let at_one = partial.exchange(&Exchange::gather(&ex.one, GatherOrder::any()))?;
    let result = at_one.aggregate_final()?;
    Plan::from_root(&result, "result")
}
```

## The four-worker plan

```text
Plan "q3_building_by_nation"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Aggregate final keys=[n_name]
   └─ Exchange x2 gather -> set0[1]
      └─ Aggregate partial keys=[n_name] measures=[customers = count_star(), balance = sum(c_acctbal)]
         └─ Join inner keys=[c_nationkey == n_nationkey] build=right  mode=broadcast_build
            ├─ Filter c_mktsegment == "BUILDING"
            │  └─ Scan customer [c_nationkey, c_mktsegment, c_acctbal]  on set1[4]  shards=files_round_robin
            └─ Exchange x1 broadcast -> set1[4]
               └─ Scan nation [n_nationkey, n_name]  on set0[1]  shards=files_round_robin
```

The code sets no broadcast flag. `x1` made the build `replicated(set1[4])` and the probe is on
`set1[4]`, so the validator derives `broadcast_build` (V8). The other modes are in the
[node catalog](../reference/node-catalog.md#join).

A `broadcast_build` join keeps the *probe's* distribution: each customer row is joined where it
was read, so the output is `arbitrary(set1[4])`.

Rows for one nation can come out of all four workers, so the aggregate above the join has two
phases. Each worker contributes to at most 25 groups, though it may emit several partial states
for a group. The gather sends those states to `set0#0` to finish. [Aggregation](02-aggregation.md)

`set0#0` both scans the nations and finishes the aggregate. Sharing a worker does not order the
two: the final aggregate waits only on `x2`.

Each worker of `set1[4]` receives the whole of `x1` from its single sender, `set0#0`. The build
input is blocking: the hash table needs every nation before the first probe, so each worker builds
once `x1` reaches end of stream. The customer scan does not wait. It starts at once, and its
batches queue, in memory or spilled, until the build is ready.

## Alternatives and trade-offs

### Read the small table everywhere

`x1` moves 25 rows from one worker to four. Instead, each of the four workers can read
`data/nation.parquet` itself, with `Shards::replicated()`:

```text
Plan "q3_building_by_nation"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Aggregate final keys=[n_name]
   └─ Exchange x1 gather -> set0[1]
      └─ Aggregate partial keys=[n_name] measures=[customers = count_star(), balance = sum(c_acctbal)]
         └─ Join inner keys=[c_nationkey == n_nationkey] build=right  mode=broadcast_build
            ├─ Filter c_mktsegment == "BUILDING"
            │  └─ Scan customer [c_nationkey, c_mktsegment, c_acctbal]  on set1[4]  shards=files_round_robin
            └─ Scan nation [n_nationkey, n_name]  on set1[4]  shards=replicated
```

The only change in code is the nation scan:

```cpp
  SIRIUS_TRY(build, Relation::scan(ex.nation,
      ScanOptions::on(ex.four)
          .with_columns({"n_nationkey", "n_name"})
          .with_shards(Shards::replicated())));
```
```rust
    let build = Relation::scan(&ex.nation,
        ScanOptions::on(&ex.four)
            .with_columns(&["n_nationkey", "n_name"])
            .with_shards(Shards::replicated()))?;
```

A replicated scan also produces `replicated(set1[4])`, so the mode is still `broadcast_build`.
The plan has one exchange fewer. The remaining one is now `x1`.

You trade copies between GPUs for I/O: four reads of one small file, where the broadcast makes one
read plus a fan-out. Latency and caching on the storage determine which costs less. A table only
one worker can read needs the broadcast exchange. A build computed in another process arrives
through a source port whose contract says broadcast, as in [Across two
processes](#across-two-processes).

### Hash both sides

You could hash both inputs on the nation key, the co-partitioned join of the
[next chapter](04-partitioned-join-and-runtime-filters.md). That is legal here but a poor choice: it
repartitions all BUILDING customers to save copying 25 rows. Popular nations can also concentrate
much of the work on one worker. Hashing pays off when *both* sides are large.

When you cannot tell in advance, [Adaptive join](05-adaptive-join.md) decides between broadcast
and hash from the measured size of the build side. That decision is a plan node too.

### When the build side must be preserved

Suppose you want *every* nation in the result, including those with no BUILDING customers. That
is a `right` join, which keeps unmatched right rows. With the broadcast build, the builder rejects
the join:

```cpp
  SIRIUS_TRY(on, JoinOn::keys({{"c_nationkey", "n_nationkey"}}));
  auto kept = probe.join(build, JoinType::right, std::move(on), JoinOptions::defaults());
  // kept.error().code == ErrorCode::invalid_plan, citing V9
```
```rust
    let on = JoinOn::keys(&[("c_nationkey", "n_nationkey")])?;
    let kept = probe.join(&build, JoinType::Right, on, JoinOptions::default());
    // kept is Err(PlanError::Invalid { .. }), citing V9
```

The message, roughly:

```text
invalid_plan: V9: Join right keys=[c_nationkey == n_nationkey] build=right preserves
build rows, so its build cannot be broadcast; hash both sides instead.
```

Each worker knows only which nations matched *its* customers. A nation matched on `set1#1`
but not on `set1#0` would also be emitted as unmatched by `set1#0`, and a nation matched
nowhere would be emitted four times. The same applies to `full` joins and to `right_semi` and
`right_anti` with `build=right`.

Two legal plans answer the question:

- **Co-partition the join.** Hash both sides on the nation key. Each nation then lives on one
  worker, which sees all of its customers and can decide "unmatched" alone.
- **Aggregate first, then join on one worker.** The customer aggregate can group by `c_nationkey`
  instead of the nation name. Finish it on `set0#0`, scan nation there too, and join on `set0[1]`,
  where both sides are `single`:

```text
Plan "q3r_all_nations"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Join right keys=[c_nationkey == n_nationkey] build=right  mode=single
   ├─ Aggregate final keys=[c_nationkey]
   │  └─ Exchange x1 gather -> set0[1]
   │     └─ Aggregate partial keys=[c_nationkey]
   │        │  measures=[customers = count_star(), balance = sum(c_acctbal)]
   │        └─ Filter c_mktsegment == "BUILDING"
   │           └─ Scan customer [c_nationkey, c_mktsegment, c_acctbal]
   │                            on set1[4]  shards=files_round_robin
   └─ Scan nation [n_nationkey, n_name]  on set0[1]  shards=files_round_robin
```

Nations without BUILDING customers come out with null `customers` and `balance`. Distributed
outer joins with a preserved broadcast build are
[open question 17](../reference/open-questions.md#17-join-coverage).

## Running it

Prepare the plan with `Bindings::local()`. Both the broadcast and the gather stay within the one
process ([One process, or two](00-running-example.md#one-process-or-two)).

`set0#0` and `set1#0` share GPU 0, so that copy stays on one device. The copies to `set1#1..3` move
between GPUs in the process.

## Across two processes

On two machines with two GPUs each, the customers split in half: process A reads customer files 0
to 7, and process B files 8 to 15. The nations are read once, in process A, and reach both halves
through a broadcast port. The host writes three plans:

- `q3_customers` in process A: receive the nations on the broadcast source port `x1`, scan and
  filter its customers, join, aggregate partially, and send the states on the gather sink port
  `x2` as senders 0 and 1.
- `q3_customers` in process B: the same over the other customer files, as senders 2 and 3.
- `q3_nations_and_totals` in process A: scan the nations and send them on the broadcast sink port
  `x1`; receive the partial states on the gather source port `x2`, finish the aggregate, and hold
  the `Output`.

```mermaid
flowchart LR
  subgraph A["process A · gpu0, gpu1"]
    a1["q3_nations_and_totals · set0[1]<br/>Scan nation · Aggregate final → Output"]
    a2["q3_customers · set0[2]<br/>Scan customer 0-7 → Filter → Join → Aggregate partial"]
  end
  subgraph B["process B · gpu0, gpu1"]
    b1["q3_customers · set0[2]<br/>Scan customer 8-15 → Filter → Join → Aggregate partial"]
  end
  a1 -->|"x1 broadcast"| a2
  a1 -->|"x1 broadcast"| b1
  a2 -->|"x2 gather"| a1
  b1 -->|"x2 gather"| a1
```

The customer side builds its join from a source port. `nation_rows` is the schema of the nation
scan, `(n_nationkey int32, n_name string)`. The contract says broadcast from one sender:

```cpp
Result<Plan> q3_customers(const HalfExample& half, const Schema& nation_rows,
                          std::uint32_t first_sender) {
  SIRIUS_TRY(customers, Relation::scan(half.customer,
      ScanOptions::on(half.two)
          .with_columns({"c_nationkey", "c_mktsegment", "c_acctbal"})
          .with_shards(Shards::files_round_robin())));
  SIRIUS_TRY(segment, customers.column("c_mktsegment"));
  SIRIUS_TRY(building, segment.eq(Expression::literal(Value::string("BUILDING"))));
  SIRIUS_TRY(probe, customers.filter(building));

  SIRIUS_TRY(x1, ExchangeId::create(1));
  SIRIUS_TRY(x1_spec, ExchangeSpec::create(nation_rows, PortMode::broadcast(), 1));
  SIRIUS_TRY(x1_in, x1_spec.source({}));
  SIRIUS_TRY(build, Relation::exchange_source(x1, x1_in, half.two));

  SIRIUS_TRY(on, JoinOn::keys({{"c_nationkey", "n_nationkey"}}));
  SIRIUS_TRY(joined, probe.join(build, JoinType::inner, std::move(on), JoinOptions::defaults()));
  SIRIUS_TRY(balance, joined.column("c_acctbal"));
  SIRIUS_TRY(sum_balance, Measure::sum("balance", balance));
  SIRIUS_TRY(partial, joined.aggregate_partial(
      {"n_name"}, {Measure::count_star("customers"), sum_balance}));

  SIRIUS_TRY(x2, ExchangeId::create(2));
  SIRIUS_TRY(x2_spec, ExchangeSpec::create(partial.schema(), PortMode::gather(GatherOrder::any()), 4));
  SIRIUS_TRY(x2_out, x2_spec.sink(first_sender));
  SIRIUS_TRY(sink, partial.exchange_sink(x2, x2_out));
  return Plan::create({sink});
}
```
```rust
fn q3_customers(half: &HalfExample, nation_rows: &Schema,
                first_sender: u32) -> Result<Plan, PlanError> {
    let customers = Relation::scan(&half.customer,
        ScanOptions::on(&half.two)
            .with_columns(&["c_nationkey", "c_mktsegment", "c_acctbal"])
            .with_shards(Shards::files_round_robin()))?;
    let segment = customers.column("c_mktsegment")?;
    let building = segment.eq(&Expression::literal(Value::string("BUILDING")))?;
    let probe = customers.filter(&building)?;

    let x1 = ExchangeId::try_new(1)?;
    let x1_spec = ExchangeSpec::try_new(nation_rows, &PortMode::broadcast(), 1)?;
    let x1_in = x1_spec.source([])?;
    let build = Relation::exchange_source(x1, &x1_in, &half.two)?;

    let on = JoinOn::keys(&[("c_nationkey", "n_nationkey")])?;
    let joined = probe.join(&build, JoinType::Inner, on, JoinOptions::default())?;
    let balance = joined.column("c_acctbal")?;
    let sum_balance = Measure::sum("balance", &balance)?;
    let partial = joined.aggregate_partial(
        &["n_name"], vec![Measure::count_star("customers"), sum_balance])?;

    let x2 = ExchangeId::try_new(2)?;
    let x2_spec = ExchangeSpec::try_new(&partial.schema(), &PortMode::gather(GatherOrder::any()), 4)?;
    let x2_out = x2_spec.sink(first_sender)?;
    let sink = partial.exchange_sink(x2, &x2_out)?;
    Plan::try_new(vec![sink], vec![])
}
```

Process A builds it with `first_sender` 0, and process B with 2. B's plan prints:

```text
Plan "q3_customers"
worker sets: set0[2]
ports: x1 in, x2 out
ExchangeSink x2 gather -> port  senders=2..3/4
└─ Aggregate partial keys=[n_name] measures=[customers = count_star(), balance = sum(c_acctbal)]
   └─ Join inner keys=[c_nationkey == n_nationkey] build=right  mode=broadcast_build
      ├─ Filter c_mktsegment == "BUILDING"
      │  └─ Scan customer [c_nationkey, c_mktsegment, c_acctbal]  on set0[2]  shards=files_round_robin
      └─ ExchangeSource x1 broadcast <- 1 sender  on set0[2]
```

`Plan::create` derives `broadcast_build` from the source port's contract alone: a broadcast source
on `set0[2]` is `replicated(set0[2])`, the same as an in-plan broadcast. The plan is valid without
seeing the plan that sends the nations.

The other plan in process A has two terminals, the `Output` and the broadcast sink. `states` is the
schema of the customer side's partial aggregate,
`(n_name string, customers count_state, balance sum_state<decimal(38,2)>)`; the host has it from
building that plan, as `partial.schema()`.

```cpp
Result<Plan> q3_nations_and_totals(const HalfExample& half, const Schema& states) {
  SIRIUS_TRY(nations, Relation::scan(half.nation,
      ScanOptions::on(half.one).with_columns({"n_nationkey", "n_name"})));
  SIRIUS_TRY(x1, ExchangeId::create(1));
  SIRIUS_TRY(x1_spec, ExchangeSpec::create(nations.schema(), PortMode::broadcast(), 1));
  SIRIUS_TRY(x1_out, x1_spec.sink(0));
  SIRIUS_TRY(to_customers, nations.exchange_sink(x1, x1_out));

  SIRIUS_TRY(x2, ExchangeId::create(2));
  SIRIUS_TRY(x2_spec, ExchangeSpec::create(states, PortMode::gather(GatherOrder::any()), 4));
  SIRIUS_TRY(x2_in, x2_spec.source({}));
  SIRIUS_TRY(received, Relation::exchange_source(x2, x2_in, half.one));
  SIRIUS_TRY(totals, received.aggregate_final());
  SIRIUS_TRY(result, totals.output("result"));
  return Plan::create({result, to_customers});
}
```
```rust
fn q3_nations_and_totals(half: &HalfExample, states: &Schema) -> Result<Plan, PlanError> {
    let nations = Relation::scan(&half.nation,
        ScanOptions::on(&half.one).with_columns(&["n_nationkey", "n_name"]))?;
    let x1 = ExchangeId::try_new(1)?;
    let x1_spec = ExchangeSpec::try_new(&nations.schema(), &PortMode::broadcast(), 1)?;
    let x1_out = x1_spec.sink(0)?;
    let to_customers = nations.exchange_sink(x1, &x1_out)?;

    let x2 = ExchangeId::try_new(2)?;
    let x2_spec = ExchangeSpec::try_new(states, &PortMode::gather(GatherOrder::any()), 4)?;
    let x2_in = x2_spec.source([])?;
    let received = Relation::exchange_source(x2, &x2_in, &half.one)?;
    let totals = received.aggregate_final()?;
    let result = totals.output("result")?;
    Plan::try_new(vec![result, to_customers], vec![])
}
```

```text
Plan "q3_nations_and_totals"
worker sets: set0[1]
ports: x1 out, x2 in
Output "result" on set0[1]
└─ Aggregate final keys=[n_name]
   └─ ExchangeSource x2 gather <- 4 senders  on set0[1]
         -> (n_name string, customers count_state, balance sum_state<decimal(38,2)>)
ExchangeSink x1 broadcast -> port
└─ Scan nation [n_nationkey, n_name]  on set0[1]  shards=files_round_robin
```

As in the four-worker plan, one worker scans the nations and finishes the aggregate, and the final
aggregate waits only on `x2`.

The host gives all three plans the same execution id and connects the ports: `x1` leads from the
nation sink to the source ports of both customer plans, and `x2` from both customer plans to the
source port in `q3_nations_and_totals`. At first contact the participants compare their specs and receiver lists.
On `x1` that is the nation schema, broadcast mode and one sender. On `x2` it is the schema with its
state types, gather mode and four senders. Each of the four customer workers receives all 25
nations, so two copies go to process B.

To send process B a single copy of the nations, the host writes that into B's plan: a broadcast
source port on a one-worker set, then an in-plan `Exchange broadcast` to its two workers. Which
plan sends which copies is part of the plans the host writes.

If the nation side fails, both customer plans fail at `x1`. If a customer plan fails,
`q3_nations_and_totals` fails at `x2`. Each failed plan closes its ports, and the host decides
whether to rerun the query, with a new execution id
([Failure and recovery](../part-2/04-ports-and-bindings.md#failure-and-recovery)).

## What the engine does

The `Join` lowers to `HASH_JOIN`. Each worker builds a hash table from its own copy of the 25
rows. A broadcast port lowers to the exchange sink and source operators, and the source side
builds from the rows it received, as from an in-plan broadcast. The engine's multi-GPU broadcast
join works the same way today: the small build is replicated to one slot per GPU and each GPU joins
its local probe rows.

The *decision* between broadcast and hash belongs to the plan. Today's hash join makes it inside
the operator, from measured build size, cardinality estimates and memory budgets
([Adaptivity in the engine](../part-5/04-adaptivity-in-the-engine.md)). In the plan it is the
exchange you wrote, or a `Decide` node ([Adaptive join](05-adaptive-join.md)).

The local join algorithm stays with the engine. A worker may keep one resident hash table, or
split its build into local sub-partitions to fit in memory.
