# Under someone else's scheduler: StarRocks

StarRocks schedules *fragment instances*. For a four-way hash join it can give one compute node
a scan range, a hash key and destinations for the rows. That node can describe its part of the
join without holding the whole query plan. The example below follows one such order key from
the scan to the join and a runtime filter in the other direction.

The upstream experimental compute node sends serialized Substrait to a dedicated engine
thread and collects Arrow batches. The open plans below, one per fragment instance, are a
proposed interface for running several communicating fragments. Apache Doris also schedules
fragments, but its experimental backend has its own protocol and translation path.
[StarRocks engine bridge](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/experimental/starrocks/src/engine.rs) · [StarRocks tracking issue](https://github.com/sirius-db/sirius/issues/826) · [Doris backend](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/experimental/doris/README.md)

## The host's role

The host is two things: the StarRocks frontend and the Sirius compute nodes it schedules onto.

- **The frontend** plans the query and cuts it into fragments. It places the instances on compute
  nodes, assigns scan ranges to each, and plans the runtime filters and where their shares merge.
- **A Sirius compute node** is a process that embeds Sirius and registers with the frontend as a
  compute node. It owns one GPU. For each instance it receives, it builds one open plan, prepares
  it and starts it. The plan's exchange sinks and sources are its ports to the other instances.
- **Sirius** executes each plan: it scans, joins and aggregates, carries rows between connected
  ports, and delivers runtime filters through value ports.

The frontend never sees a Plan IR object. This chapter does not cover how a compute node turns a
fragment instance into builder calls, only what comes out: the nodes, the edge ids and the
contract on each port.

## Mapping the frontend's vocabulary

For this join the frontend supplies the following information. [Open plans](#open-plans) defines
the terms in the right column.

| The frontend says | Plan IR |
|---|---|
| A fragment instance, with sender id k | One open plan, `Plan::create(...)`, prepared on this node's GPU |
| The fragment that instance belongs to | Nothing in Sirius. The fragment is the host's grouping; each instance's plan stands alone. |
| Exchange node 11 | `ExchangeId` 11: `x11`, on the sink port of each sending plan and the source port of each receiving plan |
| Data stream sink, hash-partitioned on `l_orderkey` | A sink port whose contract starts from `PortMode::hash({"l_orderkey"}, 4, HashScheme::v1())` |
| Data stream sink, unpartitioned, to one destination | `PortMode::gather(GatherOrder::any())` |
| Data stream sink, unpartitioned, to several destinations | `PortMode::broadcast()`: every receiving port gets every row |
| Data stream sink, random | `PortMode::round_robin()` |
| The sink's `destinations` | The partition count. Destination i is the plan whose source port receives partition i, `receives({i})`. |
| An exchange node's `per_exch_num_senders` | The contract's sender count, `senders(4)`. A sending instance's sender id is its position, `first_sender(k)`. |
| Merging exchange node, with sort info, offset and limit | `PortMode::gather(GatherOrder::merge(order))`, then `limit(n, offset)` |
| Runtime filter 21 | `ValueId` 21: `f21`, from a value sink to a value source |
| Scan ranges for this instance | `Shards::splits(ranges)`, stored in the plan |
| Instance placement on compute nodes | The frontend's. It connects each port to the ports that share its edge id. Bindings place only this plan's worker on this node's GPU. |
| Query id | The `ExecutionId`, shared by every plan of the query. With an edge id it names one edge. |
| Result sink | `Output "result"` in the one `frag0` plan |

The host chooses the ids, because the other end of an edge lives in another plan and neither plan
can compute a shared id alone. It creates them with `ExchangeId::create(n)` and
`ValueId::create(n)`, reusing the frontend's numbers.

## Open plans

An **open plan** is a plan with at least one port (see
[Ports](../part-2/04-ports-and-bindings.md#ports)). The plan for instance 2 of `frag1` sends rows
on `x11`, and the plans that receive them are built by other compute nodes.

Four builder calls make a plan open:

- `relation.exchange_sink(id, contract)`: a terminal that sends the relation's rows on edge `id`.
- `Relation::exchange_source(id, schema, contract)`: a leaf that receives rows with `schema` on
  edge `id`. It ends after an end of stream from every sender the contract counts.
- `filter.value_sink(id, contract)`: a terminal that sends this plan's runtime filter share on
  value edge `id`.
- `RuntimeFilter::value_source(id, contract)`: receives the shares on value edge `id` and merges
  them into one filter for every worker of this plan.

`Plan::create(terminals, value_sinks)` takes the sinks as terminals. Every plan in this chapter
runs on `local[1]`, the default set: one worker on this node's one GPU.

### Port contracts

Two plans that talk must agree on the edge between them. Each port states that agreement as a
[port contract](../part-2/04-ports-and-bindings.md#port-contracts), built once as a `PortContract`
or a `ValuePortContract`. The contract says nothing about the other plans' workers.

For a data port it states the schema, the mode and keys, the hash scheme and partition count, the
partitions a source receives, the sender count, and on a sink its sender position. For Q4 below,
that gives:

| Plan of instance k | Ports | What its contracts state |
|---|---|---|
| `frag1` | `x11` out, `f21` in | `x11`: hash on `l_orderkey` into 4 partitions, sender k of 4. `f21`: merge 4 shares. |
| `frag2` | `x12` out | Hash on `o_orderkey` into 4 partitions, sender k of 4. |
| `frag3` | `x11` in, `x12` in, `x13` out, `f21` out | Partition k of 4 on `x11` and `x12`, each from 4 senders. Sender k of 4 on `x13` and `f21`. |
| `frag0` | `x13` in | A gather from 4 senders. |

With six lineitem instances instead of four, a `frag1` plan would change only in the splits it
reads and in its contract, which would say `senders(6)`. The `frag3` plans would count six senders
on `x11`. If the frontend then started only five of the six, every contract would still match,
and the `frag3` plans would wait for the sixth sender's first contact. The proposed
[first-contact deadline](../part-2/04-ports-and-bindings.md#first-contact) turns that into a
`transport` error.

## A worked plan: Q4 as four fragments

Take Q4 (urgent March revenue) from
[Partitioned join and runtime filters](../part-3/04-partitioned-join-and-runtime-filters.md): the
total discounted revenue per order, for orders placed in March 1995 with priority "1-URGENT". The
frontend plans four fragments:

| Fragment | Instances | Role |
|---|---|---|
| `frag0` | 1 | Receives the result. |
| `frag1` | 4 | Scans `lineitem` on its scan ranges, applies the runtime filter, hash-sends on `x11`. |
| `frag2` | 4 | Scans and filters `orders`, hash-sends on `x12`. |
| `frag3` | 4 | Joins `x11` with `x12`, builds the runtime filter, aggregates per order, gathers on `x13`. |

That makes 13 open plans. The frontend placed instance k of `frag1`, `frag2` and `frag3` on
compute node k, and `frag0`'s one instance on compute node 0. The diagram shows the frontend's
fragments. Each box stands for the plans of its instances, and each arrow for one edge, which
connects every sending plan to every receiving plan:

```mermaid
flowchart LR
  f1["frag1 · 4 plans · local[1]<br/>Scan lineitem → RuntimeFilterApply"]
  f2["frag2 · 4 plans · local[1]<br/>Scan orders → Filter"]
  f3["frag3 · 4 plans · local[1]<br/>RuntimeFilterBuild → Join → Project → Aggregate"]
  f0["frag0 · 1 plan · local[1]<br/>Output"]
  f1 -->|"x11 hash(l_orderkey) 4 partitions"| f3
  f2 -->|"x12 hash(o_orderkey) 4 partitions"| f3
  f3 -->|"x13 gather"| f0
  f3 -.->|"f21 in_list, 4 shares merged"| f1
```

### frag3: the join, and the filter shares

A `frag3` plan receives one partition of both join inputs, builds the runtime filter from the
build side, and sends its filter share to the lineitem scanners.

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

// k: the frontend's sender id for this instance.
// probe_schema and build_schema are described below.
SIRIUS_TRY(x11, ExchangeId::create(11));
SIRIUS_TRY(x12, ExchangeId::create(12));
SIRIUS_TRY(x13, ExchangeId::create(13));
SIRIUS_TRY(f21, ValueId::create(21));
SIRIUS_TRY(in_list, RuntimeFilterSpec::in_list(1 << 24));
RuntimeFilterSpec share_spec = std::move(in_list).or_else(RuntimeFilterSpec::min_max());

SIRIUS_TRY(by_l, PortMode::hash({"l_orderkey"}, 4, HashScheme::v1()));
SIRIUS_TRY(by_o, PortMode::hash({"o_orderkey"}, 4, HashScheme::v1()));
SIRIUS_TRY(x11_in, PortContract::builder(by_l).senders(4).receives({k}).source());
SIRIUS_TRY(x12_in, PortContract::builder(by_o).senders(4).receives({k}).source());
SIRIUS_TRY(probe, Relation::exchange_source(x11, probe_schema, x11_in));      // on local[1]
SIRIUS_TRY(build_in, Relation::exchange_source(x12, build_schema, x12_in));
SIRIUS_TRY(built, build_in.build_runtime_filter({"o_orderkey"}, share_spec));  // partition(x12)
SIRIUS_TRY(f21_out, ValuePortContract::builder(share_spec, {DataType::int64()})
                        .senders(4)
                        .first_sender(k)
                        .sink());
SIRIUS_TRY(shares, built.filter.value_sink(f21, f21_out));                     // share k of 4
```
```rust
use sirius::prelude::*;
use std::time::Duration;

// k: the frontend's sender id for this instance.
// probe_schema and build_schema are described below.
let x11 = ExchangeId::try_new(11)?;
let x12 = ExchangeId::try_new(12)?;
let x13 = ExchangeId::try_new(13)?;
let f21 = ValueId::try_new(21)?;
let share_spec = RuntimeFilterSpec::in_list(1 << 24)?.or_else(RuntimeFilterSpec::min_max());

let by_l = PortMode::hash(&["l_orderkey"], 4, HashScheme::v1())?;
let by_o = PortMode::hash(&["o_orderkey"], 4, HashScheme::v1())?;
let x11_in = PortContract::builder(&by_l).senders(4).receives([k]).source()?;
let x12_in = PortContract::builder(&by_o).senders(4).receives([k]).source()?;
let local = WorkerSet::local();
let probe = Relation::exchange_source(x11, &probe_schema, &x11_in, &local)?;
let build_in = Relation::exchange_source(x12, &build_schema, &x12_in, &local)?;
let built = build_in.build_runtime_filter(&["o_orderkey"], share_spec.clone())?; // partition(x12)
let f21_out = ValuePortContract::builder(&share_spec, vec![DataType::int64()])
    .senders(4)
    .first_sender(k)
    .sink()?;
let shares = built.filter.value_sink(f21, &f21_out)?;                         // share k of 4
```

`probe_schema` holds the columns `frag1` sends (`l_orderkey`, `l_extendedprice`, `l_discount`),
and `build_schema` the columns `frag2` sends (`o_orderkey`, `o_orderdate`, `o_orderpriority`).
The relational middle is Q4 unchanged: the join, the revenue projection and a single-phase
aggregate. V6 allows the single phase because the join output is `hashed` on `o_orderkey`, a group
key: every row of an order arrives at the one plan that receives its partition.

```cpp
SIRIUS_TRY(on, JoinOn::keys({{"l_orderkey", "o_orderkey"}}));
SIRIUS_TRY(joined, probe.join(built.relation, JoinType::inner, std::move(on), JoinOptions::defaults()));
SIRIUS_TRY(price, joined.column("l_extendedprice"));
SIRIUS_TRY(discount, joined.column("l_discount"));
SIRIUS_TRY(one, Value::decimal("1", 15, 2));
SIRIUS_TRY(kept, Expression::literal(one).sub(discount));
SIRIUS_TRY(rev, price.mul(kept));
SIRIUS_TRY(columns, joined.pass_through({"o_orderkey", "o_orderdate"}));
columns.push_back(rev.named("rev"));
SIRIUS_TRY(projected, joined.project(std::move(columns)));
SIRIUS_TRY(rev_column, projected.column("rev"));
SIRIUS_TRY(revenue, Measure::sum("revenue", rev_column));
SIRIUS_TRY(per_order, projected.aggregate({"o_orderkey", "o_orderdate"}, {revenue}));

PortMode to_frag0 = PortMode::gather(GatherOrder::any());
SIRIUS_TRY(x13_out, PortContract::builder(to_frag0).senders(4).first_sender(k).sink());
SIRIUS_TRY(sink, per_order.exchange_sink(x13, x13_out));
SIRIUS_TRY(frag3_plan, Plan::create({sink}, {shares}));
```
```rust
let on = JoinOn::keys(&[("l_orderkey", "o_orderkey")])?;
let joined = probe.join(&built.relation, JoinType::Inner, on, JoinOptions::default())?;
let price = joined.column("l_extendedprice")?;
let discount = joined.column("l_discount")?;
let one = Value::decimal("1", 15, 2)?;
let kept = Expression::literal(one).sub(&discount)?;
let rev = price.mul(&kept)?;
let mut columns = joined.pass_through(&["o_orderkey", "o_orderdate"])?;
columns.push(rev.named("rev"));
let projected = joined.project(columns)?;
let rev_column = projected.column("rev")?;
let revenue = Measure::sum("revenue", &rev_column)?;
let per_order = projected.aggregate(&["o_orderkey", "o_orderdate"], vec![revenue])?;

let to_frag0 = PortMode::gather(GatherOrder::any());
let x13_out = PortContract::builder(&to_frag0).senders(4).first_sender(k).sink()?;
let sink = per_order.exchange_sink(x13, &x13_out)?;
let frag3_plan = Plan::try_new(vec![sink], vec![shares])?;
```

`Plan::create` also takes the value sink, because nothing inside this plan consumes `f21`. For
instance 2 it builds:

```text
Plan "q4_frag3"
worker sets: local[1]
ports: x11 in, x12 in, x13 out, f21 out
values:
  ValueSink f21 spec=in_list(1<<24) or_else min_max keys=[int64] -> port  senders=2/4
ExchangeSink x13 gather -> port  senders=2/4
└─ Aggregate keys=[o_orderkey, o_orderdate] measures=[revenue = sum(rev)]
   └─ Project [o_orderkey, o_orderdate, rev = l_extendedprice * (1 - l_discount)]
      └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=co_partitioned(x11, x12)
         ├─ ExchangeSource x11 hash(l_orderkey) partition=2/4 <- 4 senders  on local[1]
         └─ RuntimeFilterBuild keys=[o_orderkey] spec=in_list(1<<24) or_else min_max
            │                  scope=partition(x12) ~> f21
            └─ ExchangeSource x12 hash(o_orderkey) partition=2/4 <- 4 senders  on local[1]
```

A port prints its contract. The other end of each edge is in other plans, so no other plan's
workers appear. `senders=2/4` is this plan's one sender position out of four. The join is
`co_partitioned(x11, x12)` because the two source ports have the same hash scheme, key types,
partition count and partition, on the same set. `Plan::create` checks that from the contracts
alone ([The hash contract](#the-hash-contract)).

### Filter shares

The frontend put the filter build above `x12`, which hashes on the filter key. Each `frag3` plan's
filter is therefore `partition(x12)`: it knows only the order keys that hashed to its own
partition (see
[Scope](../part-2/05-runtime-filters.md#scope-which-rows-does-a-filter-know-about)). V17 allows
such a filter only on rows hashed like `x12`. The lineitem scan in `frag1` runs before `x11`, so it
cannot use a single share.

The scan can use all four shares merged, because the union of the per-partition key sets is the
full key set. Each `frag3` plan sends its share on the value sink `f21`. Each `frag1` plan receives
all four on a value source and merges them into one `global` filter
([Value ports](../part-2/04-ports-and-bindings.md#value-ports)). The engine chooses how the shares
travel, directly or reduced through a tree (see
[Value merges](../part-5/08-running-at-scale.md#value-merges-all-to-all-in-the-plan-a-tree-on-the-wire)).

The spec is part of the value port contract, so every `frag1` plan gets the same filter (see
[Filter specs](../part-2/05-runtime-filters.md#filter-specs-and-geometry-agreement)).
`in_list(1 << 24)` merges by union. If the union would hold more than 2^24 keys, or any share
overflows, the filter degrades along `or_else` to `min_max` on every receiver. A filter that crosses
plans is optional: if a share is late, its sender failed, or its sender never made contact, the
value source publishes no filter and every row passes. A `frag1` plan never fails because of
`f21`.

### frag1: the probe scan

A `frag1` plan receives the merged filter, applies it to its scan, and hash-sends the rest on
`x11`. It builds `x11`, `by_l`, `f21` and `share_spec` as `frag3` does, and the two ends compare
their contracts when they connect.

```cpp
SIRIUS_TRY(f21_in, ValuePortContract::builder(share_spec, {DataType::int64()}).senders(4).source());
SIRIUS_TRY(merged, RuntimeFilter::value_source(f21, f21_in));
std::vector<Split> ranges = splits_for(scan_ranges);        // host code: this instance's ranges
SIRIUS_TRY(lineitem_shards, Shards::splits(std::move(ranges)));
ScanOptions scan_options = ScanOptions::defaults()          // on local[1]
                               .with_columns({"l_orderkey", "l_extendedprice", "l_discount"})
                               .with_shards(std::move(lineitem_shards));
SIRIUS_TRY(scan, Relation::scan(lineitem, std::move(scan_options)));
SIRIUS_TRY(pruned, scan.apply_runtime_filter(merged, {"l_orderkey"},
                                            WaitPolicy::up_to(std::chrono::seconds(30))));
SIRIUS_TRY(x11_out, PortContract::builder(by_l).senders(4).first_sender(k).sink());
SIRIUS_TRY(frag1_sink, pruned.exchange_sink(x11, x11_out));
SIRIUS_TRY(frag1_plan, Plan::create({frag1_sink}));
```
```rust
let f21_in = ValuePortContract::builder(&share_spec, vec![DataType::int64()]).senders(4).source()?;
let merged = RuntimeFilter::value_source(f21, &f21_in)?;
let ranges = splits_for(&scan_ranges);                  // host code: this instance's ranges
let scan_options = ScanOptions::default()               // on local[1]
    .with_columns(&["l_orderkey", "l_extendedprice", "l_discount"])
    .with_shards(Shards::splits(ranges)?);
let scan = Relation::scan(&lineitem, scan_options)?;
let pruned = scan.apply_runtime_filter(&merged, &["l_orderkey"],
                                       WaitPolicy::up_to(Duration::from_secs(30)))?;
let x11_out = PortContract::builder(&by_l).senders(4).first_sender(k).sink()?;
let frag1_sink = pruned.exchange_sink(x11, &x11_out)?;
let frag1_plan = Plan::try_new(vec![frag1_sink], vec![])?;
```

For instance 2, with `with_shards(true)`:

```text
Plan "q4_frag1"
worker sets: local[1]
ports: x11 out, f21 in
values:
  f21 = ValueSource spec=in_list(1<<24) or_else min_max keys=[int64] merge <- 4 senders
ExchangeSink x11 hash(l_orderkey) partitions=4 -> port  senders=2/4
└─ RuntimeFilterApply [l_orderkey] <~ f21  wait=up_to(30s)
   └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on local[1]  shards=splits (3 splits)
                    local#0: splits=[lineitem/07.parquet[0, 256MiB), lineitem/07.parquet[256MiB, 512MiB), lineitem/19.parquet] (3 splits)
```

The frontend chooses the scan ranges and the filter budget.

- **The splits.** `Shards::splits` makes the plan read exactly the frontend's scan ranges for
  instance 2, dealt round-robin over the plan's workers; here there is one. A `Split` is a file
  plus an optional byte range, and a row group belongs to the split that holds its start offset.
  The frontend gives the instances disjoint ranges, so together they read every row exactly once.
- **The wait.** `wait=up_to(30s)` holds the scan back until the filter arrives, for at most 30
  seconds, then lets batches through. A late filter may prune later batches. The filter depends on
  the orders scans in `frag2` and the joins in `frag3`, which run while this plan waits
  ([Scheduling](#scheduling)).

### frag2 and frag0

A `frag2` plan scans its own splits of `orders`, filters them and hash-sends on `x12`.

```cpp
SIRIUS_TRY(orders_shards, Shards::splits(splits_for(scan_ranges)));   // host code: the ranges
ScanOptions orders_options = ScanOptions::defaults()
                                 .with_columns({"o_orderkey", "o_orderdate", "o_orderpriority"})
                                 .with_shards(std::move(orders_shards));
SIRIUS_TRY(orders_scan, Relation::scan(orders, std::move(orders_options)));
// Build Q4's March date and priority predicate against this orders_scan.
SIRIUS_TRY(urgent_orders, orders_scan.filter(predicate));
SIRIUS_TRY(x12_out, PortContract::builder(by_o).senders(4).first_sender(k).sink());
SIRIUS_TRY(frag2_sink, urgent_orders.exchange_sink(x12, x12_out));
SIRIUS_TRY(frag2_plan, Plan::create({frag2_sink}));
```
```rust
let orders_options = ScanOptions::default()
    .with_columns(&["o_orderkey", "o_orderdate", "o_orderpriority"])
    .with_shards(Shards::splits(splits_for(&scan_ranges))?);   // host code: the ranges
let orders_scan = Relation::scan(&orders, orders_options)?;
// Build Q4's March date and priority predicate against this orders_scan.
let urgent_orders = orders_scan.filter(&predicate)?;
let x12_out = PortContract::builder(&by_o).senders(4).first_sender(k).sink()?;
let frag2_sink = urgent_orders.exchange_sink(x12, &x12_out)?;
let frag2_plan = Plan::try_new(vec![frag2_sink], vec![])?;
```

The one `frag0` plan receives the gather from the four `frag3` plans.

```cpp
PortMode to_frag0 = PortMode::gather(GatherOrder::any());
SIRIUS_TRY(x13_in, PortContract::builder(to_frag0).senders(4).source());
SIRIUS_TRY(gathered, Relation::exchange_source(x13, result_schema, x13_in));
SIRIUS_TRY(result, gathered.output("result"));
SIRIUS_TRY(frag0_plan, Plan::create({result}));
```
```rust
let to_frag0 = PortMode::gather(GatherOrder::any());
let x13_in = PortContract::builder(&to_frag0).senders(4).source()?;
let gathered = Relation::exchange_source(x13, &result_schema, &x13_in, &WorkerSet::local())?;
let result = gathered.output("result")?;
let frag0_plan = Plan::try_new(vec![result], vec![])?;
```

```text
Plan "q4_frag2"
worker sets: local[1]
ports: x12 out
ExchangeSink x12 hash(o_orderkey) partitions=4 -> port  senders=2/4
└─ Filter o_orderdate >= 1995-03-01 and o_orderdate < 1995-04-01 and o_orderpriority == "1-URGENT"
   └─ Scan orders [o_orderkey, o_orderdate, o_orderpriority]  on local[1]  shards=splits (16 splits)

Plan "q4_frag0"
worker sets: local[1]
ports: x13 in
Output "result" on local[1]
└─ ExchangeSource x13 gather <- 4 senders  on local[1]
```

### Compared with Part III

The relational nodes are Q4's. The differences are the frontend's choices:

| Aspect | Part III Q4 | StarRocks |
|---|---|---|
| Plans | One plan on the four-worker set, in one process | Thirteen open plans on `local[1]`, one per fragment instance |
| Filter placement | Built below `x2` with `scope=partial`, and merged within the plan for the lineitem scan. | Built above `x12` with `scope=partition(x12)`. The four shares cross the value port `f21` to every `frag1` plan, so the lineitem scans can use them too. |
| Filter kind and wait | A fixed 8 MiB Bloom filter with `wait=never` | `in_list` degrading to `min_max`, and a 30-second budget |
| Shards | `files_round_robin` | `splits`, because the frontend chose each instance's scan ranges. Either way, the splits were fixed when the plans were built. |

Instance k of `frag1` and instance k of `frag3` run on the same compute node, so the rows of `x11`
for partition k go from one plan to another in the same process. How the engine carries a port
edge between two plans of one process is its own choice. It never changes what the receiver gets.

## What prepare binds

A node prepares each plan on its own, with `Bindings::local()`: the plan's one worker, `local#0`,
goes on this node's GPU. The bindings carry no scan ranges, because the plan already holds them,
and no peers. The host gives each plan the query's execution id and connects each of its ports by
edge id ([Connecting plans](../part-2/04-ports-and-bindings.md#connecting-plans)). The exact API
for that is open. A sketch for the `frag1` plan of instance k:

```cpp
// Host code: the frontend's query id, and the peers of this plan's edges.
SIRIUS_TRY(query, ExecutionId::from_bytes(frontend_query_id));
auto options = PrepareOptions::defaults()
                   .with_execution(query)                                   // sketch
                   .with_port(x11, peers_of(destinations))                  // sketch
                   .with_port(f21, peers_of(filter_senders))                // sketch
                   .with_first_contact_deadline(std::chrono::seconds{30});  // proposed
SIRIUS_TRY(prepared, context.prepare_with(frag1_plan, Bindings::local(), std::move(options)));
```
```rust
// Host code: the frontend's query id, and the peers of this plan's edges.
let query = ExecutionId::from_bytes(&frontend_query_id)?;
let options = PrepareOptions::default()
    .with_execution(query)                                 // sketch
    .with_port(x11, peers_of(&destinations))               // sketch
    .with_port(f21, peers_of(&filter_senders))             // sketch
    .with_first_contact_deadline(Duration::from_secs(30)); // proposed
let prepared = context.prepare_with(&frag1_plan, Bindings::local(), options)?;
```

`peers_of` stands for the host's lookup from the frontend's destinations and filter senders to the
Sirius processes that run them. A backend address alone does not identify a GPU or distinguish a
restarted process, so the lookup must name live processes. Port peers stay out of the bindings: a
binding places this plan's worker, and the peers say where its edges lead.

### Scheduling

Every plan of the query, on every node, shares one execution id. A node may prepare and start its
plans in any order. Sirius schedules their pipelines as tasks, like an async runtime, and sets no limit on
the number of concurrent queries. A task waiting on an empty source port, such as `frag3`'s join
waiting on `x11`, yields and holds no GPU and no memory reservation. So instance k of `frag3`
never keeps instance k of `frag1`, on the same node, from running, and a node may start the
consumer first
([Scheduling and admission](../part-2/04-ports-and-bindings.md#scheduling-and-admission)). Each
plan is its own execution: Sirius does not group or fuse a node's plans.

### First contact

When the plans start, each port contacts the ports that share its edge id. Before any row
crosses, the two ends compare their contracts field by field. On any difference, both ends fail
with `binding_mismatch`, located at the port. Other plans of the query may already be running.

```text
binding_mismatch: port x11 in plan "q4_frag3": this end has 4 partitions, sender 2 has 16
```

First contact also checks the edge as a whole: each partition of `x11` has exactly one receiving
port, and each sender position exactly one sink port. A contract check cannot establish that a
filter built by a join in `frag3` may safely prune the scan in `frag1`. The frontend, which sees
both the join and the scan, must preserve that relationship
([open question 9](../reference/open-questions.md#9-open-plan-composition)).

After first contact, a failed sender fails its receivers, and every port closes when its plan's
execution ends. If one `frag2` plan fails, the four `frag3` plans fail at `x12`, `frag0` fails at
`x13`, and the `frag1` plans see their ports close. Their filter source publishes no filter, which
never fails them on its own. The frontend sees the errors and reruns what it chooses, under a new
execution id ([Failure and recovery](../part-2/04-ports-and-bindings.md#failure-and-recovery)).

## The hash contract

The join in `frag3` is `co_partitioned(x11, x12)`, which holds only if the `frag1` plans and the
`frag2` plans send order key 42 to the same partition. The two source ports of each `frag3` plan
state the same hash scheme, key types and partition count, and receive the same partition, so the
`frag3` plan checks co-partitioning on its own. `HashScheme::v1` makes the check mean something: it
fixes the hash function, the seed and the key canonicalization for every Sirius sender (see
[Hash](../part-2/03-exchanges.md#hash)).

`v1` is defined by Sirius and does not reproduce StarRocks's own hash, so **every plan on a hash
edge must be a Sirius plan**. A native StarRocks backend cannot send rows into `x11` or receive
rows from it, and the frontend has to schedule the whole data path of a query on Sirius compute
nodes. On a host-carried edge, the host can translate and route the rows itself, if both
fragments agree on the resulting partitions. Whether `v1` stays stable across
releases is
[open question 18](../reference/open-questions.md#18-hash-scheme-stability).

## Exchanges in the StarRocks experiments

Several upstream PRs explore how to run a multi-fragment query. One connects fragments inside
a single compute node. Another moves batches between nodes over NIXL. A further experiment
merges runtime filters across nodes. These are distinct from the single-fragment engine bridge
on the upstream revision described in the introduction. [Local exchange](https://github.com/sirius-db/sirius/pull/2038) · [Cross-node exchange](https://github.com/sirius-db/sirius/pull/2258) · [Partitioned runtime filters](https://github.com/sirius-db/sirius/pull/2114)

Two details explain why the book puts the agreement on each edge into port contracts. First, two
independently translated aggregates must agree on the state crossing a fragment boundary. An
average needs both a sum and a count. A port that carries partial aggregate state states its
state types in the contract, such as `avg_state<decimal(15,2)>`, and both ends compare them. How a
state type is defined and spelled for a host outside Sirius is
[open question 39](../reference/open-questions.md#39-state-types-in-port-contracts). Second, a scan that receives filter shares must know how
many senders contribute. A missing share could rule out a real match. A value source counts the
shares its contract names, and publishes no filter unless every share arrived.

### Getting there

The plans of this chapter stream into each other while they all run. That needs a port transport
between compute nodes. A first step works with the compute node's current shape (build, prepare,
execute, collect): the host carries every edge between nodes, producer first.

Each producer builds a plan without ports that ends in an `Exchange` onto a set with one worker
per destination, `hash` or `broadcast` as the frontend's sink says, followed by an `Output` on that
set. This is the lineitem instance of [frag1](#frag1-the-probe-scan) in that form:

```cpp
// The first step: the lineitem producer, with its edge carried by the host.
SIRIUS_TRY(four, WorkerSet::create(4));                     // one worker per destination of x11
std::vector<Split> ranges = splits_for(scan_ranges);        // host code: this instance's ranges
SIRIUS_TRY(lineitem_shards, Shards::splits(std::move(ranges)));
ScanOptions scan_options = ScanOptions::defaults()
                               .with_columns({"l_orderkey", "l_extendedprice", "l_discount"})
                               .with_shards(std::move(lineitem_shards));
SIRIUS_TRY(scan, Relation::scan(lineitem, std::move(scan_options)));
SIRIUS_TRY(routed, scan.exchange(Exchange::hash({"l_orderkey"}, four)));
SIRIUS_TRY(producer_plan, Plan::from_root(routed, "x11"));  // Output "x11" on the four workers
SIRIUS_TRY(prepared, context.prepare(producer_plan, Bindings::local()));
```
```rust
// The first step: the lineitem producer, with its edge carried by the host.
let four = WorkerSet::try_new(4)?;                      // one worker per destination of x11
let ranges = splits_for(&scan_ranges);                  // host code: this instance's ranges
let scan_options = ScanOptions::default()
    .with_columns(&["l_orderkey", "l_extendedprice", "l_discount"])
    .with_shards(Shards::splits(ranges)?);
let scan = Relation::scan(&lineitem, scan_options)?;
let to_four = Exchange::hash(&["l_orderkey"], &four, Partitions::one_per_worker(), HashScheme::v1());
let routed = scan.exchange(&to_four)?;
let producer_plan = Plan::from_root(&routed, "x11")?;   // Output "x11" on the four workers
let prepared = context.prepare(&producer_plan, Bindings::local())?;
```

```text
Plan "q4_frag1_producer"
worker sets: set0[4], local[1]
Output "x11" on set0[4]
└─ Exchange x1 hash(l_orderkey) -> set0[4]
   └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on local[1]  shards=splits (3 splits)
```

The scan runs on `local[1]` and reads this instance's scan ranges. `Bindings::local()` places
`local#0` and all four workers of `set0[4]` on this node's one GPU, so the exchange runs inside
one process. `start()` gives the node four `OutputReader`s, one per destination. The exchange's
own id, `x1`, is local to this plan; the `Output` carries the frontend's id in its name. A sink
with a single destination, such as the gather `x13`, needs no exchange: its plan ends in an
`Output` on `local[1]`.

The node drains all four readers. With bounded live outputs, they must make progress together so
a full destination cannot stall the one being drained. The host carries output *d* to the node
that runs instance *d* of the consumer. That node binds the batches from all producers of an
exchange as one completed input, then executes the consumer, a plan on `local[1]` that reads
`Input "x11"` and `Input "x12"`.

These are [host-carried edges](../part-2/04-ports-and-bindings.md#host-carried-edges). No port
crosses a node, so there is no contract to compare at first contact. Each producer's plan still
states its hash scheme and partition count, and the host enforces what the two sides of a join
must share: the frontend gives the producers of both join sides the same scheme and count.

A filter that would have to travel back to an already completed scan cannot prune that scan. It
can be omitted for this inner join. Where the frontend splits an aggregate across fragments, the
consumer's `Input` carries state types, which the API cannot declare yet
([open question 31](../reference/open-questions.md#31-dialect-semantics)).

The next step uses the open plans of this chapter, with `.durability(Durability::spooled)` in the
contracts of `x11`, `x12` and `x13`. Each receiver reads a sender's rows only after that sender
finished, as with the host-carried edges, but Sirius carries the rows and compares both contracts.
The last step is the default, `Durability::pipelined`, where rows flow as they are produced. The
13 plans keep their shape in both steps; only the durability field of each port contract changes.
