# A three-table query

The shipping-priority query joins three tables. Customers are broadcast to orders workers, then
orders and line items are partitioned by order key. A runtime filter can remove work at each
join. The final gather carries at most forty candidates for the top ten.

## The question

**Q7 (shipping priority).** Take customers in the BUILDING market segment, their orders placed
before 1995-03-15, and those orders' line items shipped after 1995-03-15. For each (order key,
order date, ship priority), compute the revenue `sum(l_extendedprice * (1 - l_discount))`. Return
the 10 groups with the highest revenue, ties broken by earlier order date. Groups tied on
both fields at the cutoff can trade places across executions.

This example assumes the filtered customer keys fit comfortably on each GPU. The file counts
alone do not establish that.

## The single-worker plan

```text
Plan "q7_shipping_priority"
worker sets: local[1]
Output "result" on local[1]
└─ TopN 10 [revenue desc, o_orderdate asc]
   └─ Aggregate keys=[l_orderkey, o_orderdate, o_shippriority] measures=[revenue = sum(rev)]
      └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=single
         ├─ Project [l_orderkey, rev = l_extendedprice * (1 - l_discount)]
         │  └─ Filter l_shipdate > 1995-03-15
         │     └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount, l_shipdate]
         │                      on local[1]  shards=files_round_robin
         └─ Project [o_orderkey, o_orderdate, o_shippriority]
            └─ Join inner keys=[o_custkey == c_custkey] build=right  mode=single
               ├─ Filter o_orderdate < 1995-03-15
               │  └─ Scan orders [o_orderkey, o_custkey, o_orderdate, o_shippriority]
               │                 on local[1]  shards=files_round_robin
               └─ Project [c_custkey]
                  └─ Filter c_mktsegment == "BUILDING"
                     └─ Scan customer [c_custkey, c_mktsegment]  on local[1]  shards=files_round_robin
```

## Building the plan

To spread the plan over a four-worker set, the builder code works in dependency order: each step
comes after the steps it needs.

1. The customers come first, because the orders join needs them. They are few, so broadcast them
   (`x2`). The broadcast also makes filter `f1` global without a merge.
2. The orders come next, because the lineitem scan needs the filter that the orders side builds.
   Few line items belong to a BUILDING customer's early order, and `f2`, merged into `f3`, tells
   the scan which.
3. Orders and line items are both large, so hash both on the order key (`x3`, `x1`) and join them
   last.
4. The answer is small, so gather it to the one-worker set (`x4`).

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

Result<Plan> q7_plan(const TableSource& customer, const TableSource& orders,
                     const TableSource& lineitem, const WorkerSet& one, const WorkerSet& four) {
  auto on_four = [&](std::vector<std::string> columns) {
    return ScanOptions::on(four).with_columns(std::move(columns))
        .with_shards(Shards::files_round_robin());
  };
  auto hash = [&](std::string key) { return Exchange::hash({std::move(key)}, four); };
  SIRIUS_TRY(march_15, Value::date32(1995, 3, 15));
  const Expression cutoff = Expression::literal(march_15);

  // BUILDING customers, broadcast to every worker of the four-worker set (x2); filter f1
  SIRIUS_TRY(cust, Relation::scan(customer, on_four({"c_custkey", "c_mktsegment"})));
  SIRIUS_TRY(segment, cust.column("c_mktsegment"));
  SIRIUS_TRY(building, segment.eq(Expression::literal(Value::string("BUILDING"))));
  SIRIUS_TRY(cust_f, cust.filter(building));
  SIRIUS_TRY(cust_keys, cust_f.pass_through({"c_custkey"}));
  SIRIUS_TRY(cust_p, cust_f.project(std::move(cust_keys)));
  SIRIUS_TRY(cust_all, cust_p.exchange(Exchange::broadcast(four)));
  SIRIUS_TRY(bloom_1m, BloomGeometry::fixed(1 << 20));
  SIRIUS_TRY(f1_build, cust_all.build_runtime_filter({"c_custkey"}, RuntimeFilterSpec::bloom(bloom_1m)));

  // early orders joined with the replicated customers; filter f2, merged into f3
  SIRIUS_TRY(ord, Relation::scan(orders, on_four(
      {"o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"})));
  SIRIUS_TRY(odate, ord.column("o_orderdate"));
  SIRIUS_TRY(early, odate.lt(cutoff));
  SIRIUS_TRY(ord_f, ord.filter(early));
  SIRIUS_TRY(ord_pruned, ord_f.apply_runtime_filter(f1_build.filter, {"o_custkey"}, WaitPolicy::never()));
  SIRIUS_TRY(by_cust, JoinOn::keys({{"o_custkey", "c_custkey"}}));
  SIRIUS_TRY(cust_orders, ord_pruned.join(f1_build.relation, JoinType::inner, std::move(by_cust),
                                          JoinOptions::defaults()));
  SIRIUS_TRY(ord_cols, cust_orders.pass_through({"o_orderkey", "o_orderdate", "o_shippriority"}));
  SIRIUS_TRY(ord_p, cust_orders.project(std::move(ord_cols)));
  SIRIUS_TRY(bloom_8m, BloomGeometry::fixed(8 << 20));
  SIRIUS_TRY(f2_build, ord_p.build_runtime_filter({"o_orderkey"}, RuntimeFilterSpec::bloom(bloom_8m)));
  SIRIUS_TRY(f3, f2_build.filter.merge_to(four));
  SIRIUS_TRY(ord_hashed, f2_build.relation.exchange(hash("o_orderkey")));   // x3

  // line items shipped after the cutoff, pruned by f3, hashed by order key (x1)
  SIRIUS_TRY(li, Relation::scan(lineitem, on_four(
      {"l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"})));
  SIRIUS_TRY(sdate, li.column("l_shipdate"));
  SIRIUS_TRY(late, sdate.gt(cutoff));
  SIRIUS_TRY(li_f, li.filter(late));
  SIRIUS_TRY(li_pruned, li_f.apply_runtime_filter(f3, {"l_orderkey"},
                                                  WaitPolicy::up_to(std::chrono::milliseconds{20})));
  SIRIUS_TRY(price, li_pruned.column("l_extendedprice"));
  SIRIUS_TRY(discount, li_pruned.column("l_discount"));
  SIRIUS_TRY(unit, Value::decimal("1", 15, 2));
  SIRIUS_TRY(one_minus, Expression::literal(unit).sub(discount));
  SIRIUS_TRY(rev, price.mul(one_minus));
  SIRIUS_TRY(li_key, li_pruned.column("l_orderkey"));
  SIRIUS_TRY(li_p, li_pruned.project({li_key.named("l_orderkey"), rev.named("rev")}));
  SIRIUS_TRY(li_hashed, li_p.exchange(hash("l_orderkey")));   // x1

  // co-partitioned join, single-phase aggregate, local top 10
  SIRIUS_TRY(by_order, JoinOn::keys({{"l_orderkey", "o_orderkey"}}));
  SIRIUS_TRY(joined, li_hashed.join(ord_hashed, JoinType::inner, std::move(by_order),
                                    JoinOptions::defaults()));
  SIRIUS_TRY(rev_col, joined.column("rev"));
  SIRIUS_TRY(revenue, Measure::sum("revenue", rev_col));
  SIRIUS_TRY(per_order, joined.aggregate({"l_orderkey", "o_orderdate", "o_shippriority"}, {revenue}));
  const std::vector<SortKey> best = {SortKey::desc("revenue"), SortKey::asc("o_orderdate")};
  SIRIUS_TRY(local_top, per_order.top_n(10, best));

  // gather the candidates on the one-worker set and keep the global top 10 (x4)
  SIRIUS_TRY(gathered, local_top.exchange(Exchange::gather(one)));
  SIRIUS_TRY(top, gathered.top_n(10, best));
  return Plan::from_root(top);
}
```
```rust
use std::time::Duration;
use sirius::prelude::*;

fn q7_plan(customer: &TableSource, orders: &TableSource, lineitem: &TableSource,
           one: &WorkerSet, four: &WorkerSet) -> Result<Plan, PlanError> {
    let on_four = |columns: &[&str]| {
        ScanOptions::on(four).with_columns(columns).with_shards(Shards::files_round_robin())
    };
    let hash = |key: &str| Exchange::hash(&[key], four, Partitions::one_per_worker(), HashScheme::v1());
    let march_15 = Value::date32(1995, 3, 15)?;
    let cutoff = Expression::literal(march_15);

    // BUILDING customers, broadcast to every worker of the four-worker set (x2); filter f1
    let cust = Relation::scan(customer, on_four(&["c_custkey", "c_mktsegment"]))?;
    let segment = cust.column("c_mktsegment")?;
    let building = segment.eq(&Expression::literal(Value::string("BUILDING")))?;
    let cust_f = cust.filter(&building)?;
    let cust_keys = cust_f.pass_through(&["c_custkey"])?;
    let cust_p = cust_f.project(cust_keys)?;
    let cust_all = cust_p.exchange(&Exchange::broadcast(four))?;
    let bloom_1m = BloomGeometry::fixed(1 << 20)?;
    let f1_build = cust_all.build_runtime_filter(&["c_custkey"], RuntimeFilterSpec::bloom(bloom_1m))?;

    // early orders joined with the replicated customers; filter f2, merged into f3
    let ord = Relation::scan(orders,
        on_four(&["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]))?;
    let odate = ord.column("o_orderdate")?;
    let early = odate.lt(&cutoff)?;
    let ord_f = ord.filter(&early)?;
    let ord_pruned = ord_f.apply_runtime_filter(&f1_build.filter, &["o_custkey"], WaitPolicy::never())?;
    let by_cust = JoinOn::keys(&[("o_custkey", "c_custkey")])?;
    let cust_orders = ord_pruned.join(&f1_build.relation, JoinType::Inner, by_cust,
                                      JoinOptions::default())?;
    let ord_cols = cust_orders.pass_through(&["o_orderkey", "o_orderdate", "o_shippriority"])?;
    let ord_p = cust_orders.project(ord_cols)?;
    let bloom_8m = BloomGeometry::fixed(8 << 20)?;
    let f2_build = ord_p.build_runtime_filter(&["o_orderkey"], RuntimeFilterSpec::bloom(bloom_8m))?;
    let f3 = f2_build.filter.merge_to(four)?;
    let ord_hashed = f2_build.relation.exchange(&hash("o_orderkey"))?;   // x3

    // line items shipped after the cutoff, pruned by f3, hashed by order key (x1)
    let li = Relation::scan(lineitem,
        on_four(&["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]))?;
    let sdate = li.column("l_shipdate")?;
    let late = sdate.gt(&cutoff)?;
    let li_f = li.filter(&late)?;
    let li_pruned = li_f.apply_runtime_filter(&f3, &["l_orderkey"],
                                              WaitPolicy::up_to(Duration::from_millis(20)))?;
    let price = li_pruned.column("l_extendedprice")?;
    let discount = li_pruned.column("l_discount")?;
    let unit = Value::decimal("1", 15, 2)?;
    let one_minus = Expression::literal(unit).sub(&discount)?;
    let rev = price.mul(&one_minus)?;
    let li_key = li_pruned.column("l_orderkey")?;
    let li_p = li_pruned.project(vec![li_key.named("l_orderkey"), rev.named("rev")])?;
    let li_hashed = li_p.exchange(&hash("l_orderkey"))?;   // x1

    // co-partitioned join, single-phase aggregate, local top 10
    let by_order = JoinOn::keys(&[("l_orderkey", "o_orderkey")])?;
    let joined = li_hashed.join(&ord_hashed, JoinType::Inner, by_order, JoinOptions::default())?;
    let rev_col = joined.column("rev")?;
    let revenue = Measure::sum("revenue", &rev_col)?;
    let per_order = joined.aggregate(&["l_orderkey", "o_orderdate", "o_shippriority"], vec![revenue])?;
    let best = vec![SortKey::desc("revenue"), SortKey::asc("o_orderdate")];
    let local_top = per_order.top_n(10, best.clone())?;

    // gather the candidates on the one-worker set and keep the global top 10 (x4)
    let gathered = local_top.exchange(&Exchange::gather(one, GatherOrder::any()))?;
    let top = gathered.top_n(10, best)?;
    Plan::from_root(&top, "result")
}
```

The code names no ids. `Plan::from_root` assigns `x1..x4` and `f1..f3` in post-order when it
builds the plan, so the lineitem exchange is `x1` although the code writes it third.

## The four-worker plan

```text
Plan "q7_shipping_priority"
worker sets: set0[1], set1[4]
values:
  f3 = ValueExchange merge f2 -> set1[4]
Output "result" on set0[1]
└─ TopN 10 [revenue desc, o_orderdate asc]
   └─ Exchange x4 gather -> set0[1]
      └─ TopN 10 [revenue desc, o_orderdate asc]
         └─ Aggregate keys=[l_orderkey, o_orderdate, o_shippriority] measures=[revenue = sum(rev)]
            └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=co_partitioned(x1, x3)
               ├─ Exchange x1 hash(l_orderkey) -> set1[4]
               │  └─ Project [l_orderkey, rev = l_extendedprice * (1 - l_discount)]
               │     └─ RuntimeFilterApply [l_orderkey] <~ f3  wait=up_to(20ms)
               │        └─ Filter l_shipdate > 1995-03-15
               │           └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount, l_shipdate]
               │                            on set1[4]  shards=files_round_robin
               └─ Exchange x3 hash(o_orderkey) -> set1[4]
                  └─ RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partial ~> f2
                     └─ Project [o_orderkey, o_orderdate, o_shippriority]
                        └─ Join inner keys=[o_custkey == c_custkey] build=right  mode=broadcast_build
                           ├─ RuntimeFilterApply [o_custkey] <~ f1  wait=never
                           │  └─ Filter o_orderdate < 1995-03-15
                           │     └─ Scan orders [o_orderkey, o_custkey, o_orderdate, o_shippriority]
                           │                    on set1[4]  shards=files_round_robin
                           └─ RuntimeFilterBuild keys=[c_custkey] spec=bloom(fixed 1MiB)  scope=global ~> f1
                              └─ Exchange x2 broadcast -> set1[4]
                                 └─ Project [c_custkey]
                                    └─ Filter c_mktsegment == "BUILDING"
                                       └─ Scan customer [c_custkey, c_mktsegment]  on set1[4]  shards=files_round_robin
```

`set0[1]` is the one-worker set and `set1[4]` the four-worker set. Each worker of `set1[4]` scans
every fourth file of each table: `set1#3` reads lineitem files 3, 7, 11, ..., 255 (64 of 256).

The two filters have different scopes. Every worker has a complete copy of the BUILDING customer
keys, so it can apply `f1` locally, and `f1` never leaves the worker that builds it. Before the
orders exchange (`x3`), each worker knows only the matching orders in its own files. The four
shares of `f2` must be merged into `f3` before any lineitem worker can safely discard a row, so
`f2` is the only value that travels between workers. If `f3` takes more than 20 ms, a lineitem
worker can start sending unfiltered rows.
[Filter scopes](../part-2/05-runtime-filters.md#scope-which-rows-does-a-filter-know-about)

The two hash exchanges use the same order-key type, hash scheme, partition count and worker
set. Each worker can therefore finish the join and aggregate its groups without moving the
rows again. `set1#2` receives partition 2 of `x1` and of `x3`, and its join finishes after both
deliver end of stream from all four senders. The local top tens send at most 40 candidates to
`set0#0`, which chooses the final ten.

## In one process

On one machine with four GPUs, binding is one call:

```cpp
  SIRIUS_TRY(prepared, context.prepare(plan, Bindings::local()));
```
```rust
    let prepared = context.prepare(&plan, Bindings::local())?;
```

`Bindings::local()` places `set1#0..3` on this context's four GPUs and `set0#0` on GPU 0, next to
`set1#0`. All four exchanges and the `f2` -> `f3` merge run inside this process. `x4` from
`set1#0` to `set0#0` is a hand-off on one GPU; the other rows move by peer copies between GPUs.
The process that prepared the plan reads the result from its one reader.

## Across two processes

On two machines with two GPUs each
([One process, or two](00-running-example.md#one-process-or-two)), each process reads half of each
table's files: process A customer files 0 to 7, orders files 0 to 31 and lineitem files 0 to 127,
and process B the rest. With the files divided this way, every exchange of the four-worker plan
has senders in both processes, so each one becomes a port. The host writes three plans:

- `q7_joins` in process A: scan its half of the three tables on two workers, send its customers,
  orders and line items on ports, receive partitions 0 and 1 of both hash edges, join, aggregate,
  and send its local top 10 on the gather sink port `x4` as senders 0 and 1.
- `q7_joins` in process B: the same over the other half, receiving partitions 2 and 3, as senders
  2 and 3.
- `q7_top` in process A: receive the candidates on the gather source port `x4`, keep the top 10,
  and hold the `Output`.

The four-worker plan's edges become these ports:

| Edge | In one process | Across two processes | Contract |
|---|---|---|---|
| `x1` | hash exchange | hash port | `hash(l_orderkey)`, `HashScheme::v1`, 4 partitions, 4 senders; A receives 0 and 1, B receives 2 and 3 |
| `x2` | broadcast exchange | broadcast port | broadcast, 4 senders |
| `x3` | hash exchange | hash port | `hash(o_orderkey)`, otherwise as `x1` |
| `x4` | gather to `set0[1]` | gather port | gather, 4 senders, received by `q7_top` |
| `f2` -> `f3` | `ValueExchange` merge | value port `f3` | `bloom(fixed 8MiB)`, keys `[int64]`, 4 senders, merged by OR |

Each `q7_joins` plan holds both ends of `x1`, `x2`, `x3` and `f3`. Its sink sends every partition,
and the host connects it to the source ports of both plans: rows for this plan's own partitions
reach its own source port inside the process, and the others go to the other process.

```mermaid
flowchart LR
  subgraph A["process A · gpu0, gpu1"]
    a1["q7_joins · set0[2]<br/>Scan customer 0-7, orders 0-31, lineitem 0-127<br/>Join → Aggregate → TopN"]
    a2["q7_top · set0[1]<br/>TopN → Output"]
  end
  subgraph B["process B · gpu0, gpu1"]
    b1["q7_joins · set0[2]<br/>Scan customer 8-15, orders 32-63, lineitem 128-255<br/>Join → Aggregate → TopN"]
  end
  a1 -->|"x1, x3 hash 4 partitions: 2, 3<br/>x2 broadcast"| b1
  b1 -->|"x1, x3 hash 4 partitions: 0, 1<br/>x2 broadcast"| a1
  a1 -.->|"f3 bloom, shares 0-1"| b1
  b1 -.->|"f3 bloom, shares 2-3"| a1
  a1 -->|"x4 gather"| a2
  b1 -->|"x4 gather"| a2
```

### The join side

`building_customers`, `early_orders`, `late_line_items` and `with_revenue` stand for the filter
and projection steps of `q7_plan` above, each as a function of one relation. `first_sender` is 0
in process A and 2 in process B. It gives this plan's sender positions and the two partitions it
receives.

```cpp
Result<Plan> q7_joins(const HalfExample& half, std::uint32_t first_sender) {
  auto on_two = [&](std::vector<std::string> columns) {
    return ScanOptions::on(half.two).with_columns(std::move(columns))
        .with_shards(Shards::files_round_robin());
  };

  // Port contracts: four senders on every edge, two of them in this plan.
  SIRIUS_TRY(line_keys, PortMode::hash({"l_orderkey"}, 4, HashScheme::v1()));
  SIRIUS_TRY(order_keys, PortMode::hash({"o_orderkey"}, 4, HashScheme::v1()));
  auto send = [&](const PortMode& mode) {
    return PortContract::builder(mode).senders(4).first_sender(first_sender).sink();
  };
  auto receive = [&](const PortMode& mode) {
    return PortContract::builder(mode)
        .senders(4)
        .receives({first_sender, first_sender + 1})
        .source();
  };
  SIRIUS_TRY(x1_out, send(line_keys));
  SIRIUS_TRY(x1_in, receive(line_keys));
  SIRIUS_TRY(x2_out, send(PortMode::broadcast()));
  SIRIUS_TRY(x2_in, PortContract::builder(PortMode::broadcast()).senders(4).source());
  SIRIUS_TRY(x3_out, send(order_keys));
  SIRIUS_TRY(x3_in, receive(order_keys));
  SIRIUS_TRY(x4_out, send(PortMode::gather(GatherOrder::any())));
  SIRIUS_TRY(bloom_8m, BloomGeometry::fixed(8 << 20));
  auto bloom = RuntimeFilterSpec::bloom(bloom_8m);
  SIRIUS_TRY(f3_out, ValuePortContract::builder(bloom, {DataType::int64()})
                         .senders(4)
                         .first_sender(first_sender)
                         .sink());
  SIRIUS_TRY(f3_in, ValuePortContract::builder(bloom, {DataType::int64()}).senders(4).source());
  SIRIUS_TRY(x1, ExchangeId::create(1));
  SIRIUS_TRY(x2, ExchangeId::create(2));
  SIRIUS_TRY(x3, ExchangeId::create(3));
  SIRIUS_TRY(x4, ExchangeId::create(4));
  SIRIUS_TRY(f3, ValueId::create(3));

  // BUILDING customers to every worker of both plans (x2); filter f1
  SIRIUS_TRY(cust, Relation::scan(half.customer, on_two({"c_custkey", "c_mktsegment"})));
  SIRIUS_TRY(cust_p, building_customers(cust));
  SIRIUS_TRY(cust_sink, cust_p.exchange_sink(x2, x2_out));
  SIRIUS_TRY(cust_all, Relation::exchange_source(x2, cust_p.schema(), x2_in, half.two));
  SIRIUS_TRY(bloom_1m, BloomGeometry::fixed(1 << 20));
  SIRIUS_TRY(f1_build, cust_all.build_runtime_filter({"c_custkey"}, RuntimeFilterSpec::bloom(bloom_1m)));

  // early orders of those customers, hashed by order key (x3); shares of f2 leave on f3
  SIRIUS_TRY(ord, Relation::scan(half.orders, on_two(
      {"o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"})));
  SIRIUS_TRY(ord_f, early_orders(ord));
  SIRIUS_TRY(ord_pruned, ord_f.apply_runtime_filter(f1_build.filter, {"o_custkey"}, WaitPolicy::never()));
  SIRIUS_TRY(by_cust, JoinOn::keys({{"o_custkey", "c_custkey"}}));
  SIRIUS_TRY(cust_orders, ord_pruned.join(f1_build.relation, JoinType::inner, std::move(by_cust),
                                          JoinOptions::defaults()));
  SIRIUS_TRY(ord_cols, cust_orders.pass_through({"o_orderkey", "o_orderdate", "o_shippriority"}));
  SIRIUS_TRY(ord_p, cust_orders.project(std::move(ord_cols)));
  SIRIUS_TRY(f2_build, ord_p.build_runtime_filter({"o_orderkey"}, bloom));
  SIRIUS_TRY(f3_sink, f2_build.filter.value_sink(f3, f3_out));
  SIRIUS_TRY(ord_sink, f2_build.relation.exchange_sink(x3, x3_out));

  // late line items, pruned by f3, merged from all four shares, hashed by order key (x1)
  SIRIUS_TRY(f3_merged, RuntimeFilter::value_source(f3, f3_in));
  SIRIUS_TRY(li, Relation::scan(half.lineitem, on_two(
      {"l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"})));
  SIRIUS_TRY(li_f, late_line_items(li));
  SIRIUS_TRY(li_pruned, li_f.apply_runtime_filter(f3_merged, {"l_orderkey"},
                                                  WaitPolicy::up_to(std::chrono::milliseconds{20})));
  SIRIUS_TRY(li_p, with_revenue(li_pruned));
  SIRIUS_TRY(li_sink, li_p.exchange_sink(x1, x1_out));

  // this plan's partitions of x1 and x3: join, aggregate, local top 10 to q7_top (x4)
  SIRIUS_TRY(li_part, Relation::exchange_source(x1, li_p.schema(), x1_in, half.two));
  SIRIUS_TRY(ord_part, Relation::exchange_source(x3, ord_p.schema(), x3_in, half.two));
  SIRIUS_TRY(by_order, JoinOn::keys({{"l_orderkey", "o_orderkey"}}));
  SIRIUS_TRY(joined, li_part.join(ord_part, JoinType::inner, std::move(by_order),
                                  JoinOptions::defaults()));
  SIRIUS_TRY(rev_col, joined.column("rev"));
  SIRIUS_TRY(revenue, Measure::sum("revenue", rev_col));
  SIRIUS_TRY(per_order, joined.aggregate({"l_orderkey", "o_orderdate", "o_shippriority"}, {revenue}));
  const std::vector<SortKey> best = {SortKey::desc("revenue"), SortKey::asc("o_orderdate")};
  SIRIUS_TRY(local_top, per_order.top_n(10, best));
  SIRIUS_TRY(top_sink, local_top.exchange_sink(x4, x4_out));

  return Plan::create({li_sink, cust_sink, ord_sink, top_sink}, {f3_sink});
}
```
```rust
fn q7_joins(half: &HalfExample, first_sender: u32) -> Result<Plan, PlanError> {
    let on_two = |columns: &[&str]| {
        ScanOptions::on(&half.two).with_columns(columns).with_shards(Shards::files_round_robin())
    };

    // Port contracts: four senders on every edge, two of them in this plan.
    let line_keys = PortMode::hash(&["l_orderkey"], 4, HashScheme::v1())?;
    let order_keys = PortMode::hash(&["o_orderkey"], 4, HashScheme::v1())?;
    let send = |mode: &PortMode| {
        PortContract::builder(mode).senders(4).first_sender(first_sender).sink()
    };
    let receive = |mode: &PortMode| {
        PortContract::builder(mode)
            .senders(4)
            .receives([first_sender, first_sender + 1])
            .source()
    };
    let x1_out = send(&line_keys)?;
    let x1_in = receive(&line_keys)?;
    let x2_out = send(&PortMode::broadcast())?;
    let x2_in = PortContract::builder(&PortMode::broadcast()).senders(4).source()?;
    let x3_out = send(&order_keys)?;
    let x3_in = receive(&order_keys)?;
    let x4_out = send(&PortMode::gather(GatherOrder::any()))?;
    let bloom_8m = BloomGeometry::fixed(8 << 20)?;
    let bloom = RuntimeFilterSpec::bloom(bloom_8m);
    let f3_out = ValuePortContract::builder(&bloom, vec![DataType::int64()])
        .senders(4)
        .first_sender(first_sender)
        .sink()?;
    let f3_in = ValuePortContract::builder(&bloom, vec![DataType::int64()]).senders(4).source()?;
    let x1 = ExchangeId::try_new(1)?;
    let x2 = ExchangeId::try_new(2)?;
    let x3 = ExchangeId::try_new(3)?;
    let x4 = ExchangeId::try_new(4)?;
    let f3 = ValueId::try_new(3)?;

    // BUILDING customers to every worker of both plans (x2); filter f1
    let cust = Relation::scan(&half.customer, on_two(&["c_custkey", "c_mktsegment"]))?;
    let cust_p = building_customers(&cust)?;
    let cust_sink = cust_p.exchange_sink(x2, &x2_out)?;
    let cust_all = Relation::exchange_source(x2, &cust_p.schema(), &x2_in, &half.two)?;
    let bloom_1m = BloomGeometry::fixed(1 << 20)?;
    let f1_build = cust_all.build_runtime_filter(&["c_custkey"], RuntimeFilterSpec::bloom(bloom_1m))?;

    // early orders of those customers, hashed by order key (x3); shares of f2 leave on f3
    let ord = Relation::scan(&half.orders,
        on_two(&["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]))?;
    let ord_f = early_orders(&ord)?;
    let ord_pruned = ord_f.apply_runtime_filter(&f1_build.filter, &["o_custkey"], WaitPolicy::never())?;
    let by_cust = JoinOn::keys(&[("o_custkey", "c_custkey")])?;
    let cust_orders = ord_pruned.join(&f1_build.relation, JoinType::Inner, by_cust,
                                      JoinOptions::default())?;
    let ord_cols = cust_orders.pass_through(&["o_orderkey", "o_orderdate", "o_shippriority"])?;
    let ord_p = cust_orders.project(ord_cols)?;
    let f2_build = ord_p.build_runtime_filter(&["o_orderkey"], bloom.clone())?;
    let f3_sink = f2_build.filter.value_sink(f3, &f3_out)?;
    let ord_sink = f2_build.relation.exchange_sink(x3, &x3_out)?;

    // late line items, pruned by f3, merged from all four shares, hashed by order key (x1)
    let f3_merged = RuntimeFilter::value_source(f3, &f3_in)?;
    let li = Relation::scan(&half.lineitem,
        on_two(&["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]))?;
    let li_f = late_line_items(&li)?;
    let li_pruned = li_f.apply_runtime_filter(&f3_merged, &["l_orderkey"],
                                              WaitPolicy::up_to(Duration::from_millis(20)))?;
    let li_p = with_revenue(&li_pruned)?;
    let li_sink = li_p.exchange_sink(x1, &x1_out)?;

    // this plan's partitions of x1 and x3: join, aggregate, local top 10 to q7_top (x4)
    let li_part = Relation::exchange_source(x1, &li_p.schema(), &x1_in, &half.two)?;
    let ord_part = Relation::exchange_source(x3, &ord_p.schema(), &x3_in, &half.two)?;
    let by_order = JoinOn::keys(&[("l_orderkey", "o_orderkey")])?;
    let joined = li_part.join(&ord_part, JoinType::Inner, by_order, JoinOptions::default())?;
    let rev_col = joined.column("rev")?;
    let revenue = Measure::sum("revenue", &rev_col)?;
    let per_order = joined.aggregate(&["l_orderkey", "o_orderdate", "o_shippriority"], vec![revenue])?;
    let best = vec![SortKey::desc("revenue"), SortKey::asc("o_orderdate")];
    let local_top = per_order.top_n(10, best)?;
    let top_sink = local_top.exchange_sink(x4, &x4_out)?;

    Plan::try_new(vec![li_sink, cust_sink, ord_sink, top_sink], vec![f3_sink])
}
```

The plan is valid on its own. `Plan::create` checks it with the facts its contracts state:

- The broadcast source `x2` on `set0[2]` is `replicated(set0[2])`, as after an in-plan broadcast,
  so the orders join is `broadcast_build` and `f1` is `global` without a merge.
- The source ports `x1` and `x3` have the same hash scheme, key type, partition count and
  partition-to-worker map on the same set, so the join over them is co-partitioned. The aggregate
  stays single-phase, as in the four-worker plan.
- The value source `f3` merges four shares into one `global` filter, so the lineitem scan may
  apply it.

The host chose the ids `x1..x4` and `f3` for the ports. `Plan::create` numbers the two filters
built inside the plan, `f1` and `f2`, with the ids the ports leave free. Process B's plan prints:

```text
Plan "q7_joins"
worker sets: set0[2]
ports: x1 in, x1 out, x2 in, x2 out, x3 in, x3 out, x4 out, f3 in, f3 out
values:
  ValueSink f3 spec=bloom(fixed 8MiB) keys=[int64] -> port  senders=2..3/4
  f3 = ValueSource spec=bloom(fixed 8MiB) keys=[int64] merge <- 4 senders
ExchangeSink x1 hash(l_orderkey) partitions=4 -> port  senders=2..3/4
└─ Project [l_orderkey, rev = l_extendedprice * (1 - l_discount)]
   └─ RuntimeFilterApply [l_orderkey] <~ f3  wait=up_to(20ms)
      └─ Filter l_shipdate > 1995-03-15
         └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount, l_shipdate]
                          on set0[2]  shards=files_round_robin
ExchangeSink x2 broadcast -> port  senders=2..3/4
└─ Project [c_custkey]
   └─ Filter c_mktsegment == "BUILDING"
      └─ Scan customer [c_custkey, c_mktsegment]  on set0[2]  shards=files_round_robin
ExchangeSink x3 hash(o_orderkey) partitions=4 -> port  senders=2..3/4
└─ RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partial ~> f2
   └─ Project [o_orderkey, o_orderdate, o_shippriority]
      └─ Join inner keys=[o_custkey == c_custkey] build=right  mode=broadcast_build
         ├─ RuntimeFilterApply [o_custkey] <~ f1  wait=never
         │  └─ Filter o_orderdate < 1995-03-15
         │     └─ Scan orders [o_orderkey, o_custkey, o_orderdate, o_shippriority]
         │                    on set0[2]  shards=files_round_robin
         └─ RuntimeFilterBuild keys=[c_custkey] spec=bloom(fixed 1MiB)  scope=global ~> f1
            └─ ExchangeSource x2 broadcast <- 4 senders  on set0[2]
ExchangeSink x4 gather -> port  senders=2..3/4
└─ TopN 10 [revenue desc, o_orderdate asc]
   └─ Aggregate keys=[l_orderkey, o_orderdate, o_shippriority] measures=[revenue = sum(rev)]
      └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=co_partitioned(x1, x3)
         ├─ ExchangeSource x1 hash(l_orderkey) partitions=2..3/4 <- 4 senders  on set0[2]
         └─ ExchangeSource x3 hash(o_orderkey) partitions=2..3/4 <- 4 senders  on set0[2]
```

The value sink `f3` sends this plan's two shares of `f2`, and the value source of the same edge
merges the shares of both plans into `f3`, the filter the lineitem scan applies. The ids match the
four-worker plan, where `f3` is the `ValueExchange` merge of `f2`. Process A's plan is the same
with `senders=0..1/4` and `partitions=0..1/4`.

### The top side

`candidates` is the schema of the join side's local top 10,
`(l_orderkey int64, o_orderdate date32, o_shippriority int32, revenue decimal(38,4))`. The host has
it from building that plan, as `local_top.schema()`.

```cpp
Result<Plan> q7_top(const HalfExample& half, const Schema& candidates) {
  SIRIUS_TRY(x4, ExchangeId::create(4));
  SIRIUS_TRY(x4_in, PortContract::builder(PortMode::gather(GatherOrder::any())).senders(4).source());
  SIRIUS_TRY(received, Relation::exchange_source(x4, candidates, x4_in, half.one));
  const std::vector<SortKey> best = {SortKey::desc("revenue"), SortKey::asc("o_orderdate")};
  SIRIUS_TRY(top, received.top_n(10, best));
  return Plan::from_root(top);
}
```
```rust
fn q7_top(half: &HalfExample, candidates: &Schema) -> Result<Plan, PlanError> {
    let x4 = ExchangeId::try_new(4)?;
    let x4_in = PortContract::builder(&PortMode::gather(GatherOrder::any())).senders(4).source()?;
    let received = Relation::exchange_source(x4, candidates, &x4_in, &half.one)?;
    let best = vec![SortKey::desc("revenue"), SortKey::asc("o_orderdate")];
    let top = received.top_n(10, best)?;
    Plan::from_root(&top, "result")
}
```

```text
Plan "q7_top"
worker sets: set0[1]
ports: x4 in
Output "result" on set0[1]
└─ TopN 10 [revenue desc, o_orderdate asc]
   └─ ExchangeSource x4 gather <- 4 senders  on set0[1]
```

### Running it

Each process prepares its plans with `Bindings::local()`. Process A runs `q7_joins` and `q7_top`
on its two GPUs, and process B runs `q7_joins` on its two. The host gives all three plans the same
execution id and connects every port by its edge id
([Connecting plans](../part-2/04-ports-and-bindings.md#connecting-plans)):

- `x1` and `x3`: both sinks lead to both sources. Partitions 0 and 1 go to A's source port and
  partitions 2 and 3 to B's.
- `x2`: both sinks lead to both sources, and every worker of both plans receives every BUILDING
  customer.
- `x4`: both sinks lead to the source port of `q7_top`.
- `f3`: both value sinks lead to both value sources.

At first contact each source compares its contract with each sink's. On `x1` that is the schema
of `l_orderkey` and `rev`, `hash(l_orderkey)` under `HashScheme::v1()`, 4 partitions, 4 senders
and `pipelined`. The two sinks claim sender positions `0..1` and `2..3`, and the two sources
receive partitions `0..1` and `2..3`, so the edge is complete. Had process B's plan been built
with 8 partitions, both ends would fail before any row crossed:

```text
binding_mismatch: port x1 in plan "q7_joins": this end has 4 partitions, sender 2 has 8
```

In process A, the scheduler runs the tasks of `q7_joins` and `q7_top` side by side. A join
waiting on its source ports yields and holds no GPU and no memory reservation while it waits, so
the scans that feed it keep running
([Scheduling and admission](../part-2/04-ports-and-bindings.md#scheduling-and-admission)). The
host may start `q7_top` first; its source port waits for the join sides.

The value port is optional. Each lineitem scan waits up to 20 ms for the merged `f3`. If a share
is late, or its sender failed, the value source publishes no filter, the scans run unfiltered, and
the answer is the same. A failed data edge is different: if process B's plan fails, A's
`q7_joins` fails at its source ports `x1`, `x2` and `x3`, `q7_top` fails at `x4`, and every port
of the query closes. The host decides whether to rerun the query, with a new execution id
([Failure and recovery](../part-2/04-ports-and-bindings.md#failure-and-recovery)).

Only `q7_top` has an `Output`, so process A reads the result from its one reader. The two
`q7_joins` plans have no readers; their `wait()` returns once their workers have sent their
candidates.

## The resolved plan and the report

Q7 has no `Decide` nodes, so `report.resolved_plan()` is the four-worker plan with the header
`(resolved)`. In [Q5](05-adaptive-join.md#what-actually-ran), resolving turned decided exchanges
into concrete ones.

`report.values()` has one entry per value, with figures per worker
([How a filter ends](../part-2/05-runtime-filters.md#how-a-filter-ends)). The numbers below are
illustrative and come from the four-worker plan in one process:

| Value | Worker | Outcome | Kind | Bytes | Arrived (after the scan started) | Rows pruned |
|---|---|---|---|---|---|---|
| `f1` | `set1#0..3` | published | bloom | 1 MiB | before the first orders batch | most non-BUILDING orders |
| `f3` | `set1#0` | published | bloom | 8 MiB | after 14 ms | 31.2 M line items |
| `f3` | `set1#1` | published | bloom | 8 MiB | after 14 ms | 30.9 M line items |
| `f3` | `set1#2` | published | bloom | 8 MiB | after 15 ms | 31.4 M line items |
| `f3` | `set1#3` | published | bloom | 8 MiB | after 15 ms | 31.0 M line items |

The kind is always bloom because the `RuntimeFilterSpec` allows nothing else, and each size is the
fixed geometry. `f3` arrived inside the 20 ms budget, so the lineitem scan pruned from its first
batch. Across two processes, each `q7_joins` report lists the merged `f3` for its two workers,
with the outcome `skipped` on a worker whose filter never arrived.

`report.workers()` gives the rows, bytes, time and outcome of each worker, and
`report.exchanges()` the rows, bytes and time per sender-receiver pair of every exchange and port.
They show, for example, how much less `x1` carried because of `f3`. Across processes, each plan's
`wait()` returns its own report, and `ExecutionReport::combine` merges the reports of the three
plans.

## Alternatives and trade-offs

- **`wait=never`.** The lineitem scan never pauses. Batches read before `f3` is published cross
  `x1` unfiltered, and the join drops them later. The cost is more traffic on `x1`, the largest
  exchange in the plan. `wait=up_to(20ms)` costs up to 20 ms of latency. The answer is the same
  either way, because filters are optional.
- **Build `f2` after `x3`.** The filter gets scope `partition(x3)` and needs no merge, but it can
  apply only above `x1`, where it saves join work and no traffic on `x1`; see
  [Partition scope: build the filter after the exchange](04-partitioned-join-and-runtime-filters.md#partition-scope-build-the-filter-after-the-exchange).
- **Replicate the customer scan.** With `Shards::replicated()` on the customer scan and no `x2`,
  every worker reads all 16 customer files. `f1` stays global, because its input is still
  `replicated`. That trades exchange traffic for I/O, as in
  [Q3](03-broadcast-join.md#read-the-small-table-everywhere). Across two processes it also removes
  the broadcast port `x2`.
- **Decide the big join at run time.** `x1` and `x3` become decided exchanges, as in
  [Q5](05-adaptive-join.md), for when the number of early BUILDING orders is unknown. The
  [meet](../part-2/06-adaptive-plans.md#the-other-cost-a-weaker-distribution) of the two labels is
  then `arbitrary`, so the aggregate must become two-phase. This works inside one process. A
  decided exchange may not sit on a port, so across processes the host chooses the routing when it
  writes the plans.
- **Drop the local `TopN`.** The plan stays correct, since the final `TopN` sees every group.
  `x4` then carries every group to `set0#0`; with the local `TopN` it carries at most 40 rows.

## What the engine does

Upstream's single-process planner wraps eligible joins in `CONCAT` and `PARTITION`. The join
can select broadcast from the measured build size, the estimated probe-to-build ratio and local
memory budgets. Q7 fixes the customer broadcast at `x2`. [Broadcast selection](05-adaptive-join.md#what-the-engine-does)

Across ranks, the distributed rewrite inserts exchanges and the join's filter publisher performs
the Bloom merge. In Q7 across two processes those are ports: hash ports for `x1` and `x3`, a
broadcast port for `x2`, a gather port for `x4`, and the value port `f3`, whose source does the
merge. Having `f2` and `f3` in the plan also gives the report names for the four contributions and
the filter delivered to each lineitem scan.
[Upstream Bloom merge](04-partitioned-join-and-runtime-filters.md#what-the-engine-does)
