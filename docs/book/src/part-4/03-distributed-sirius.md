# Sirius on its own: Distributed Sirius

Upstream Distributed Sirius runs the same SQL in several DuckDB processes, one per GPU. The
planner inserts rank-to-rank exchanges, and rank 0 returns the result. This chapter asks how a
standalone application could run that query by building the exchanges itself. In the proposed API,
its coordinator writes one plan per process, and the plans connect through their ports.
[Upstream distributed execution](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/distributed-sirius.md)

## The host's role

Here the "host" is a small program that embeds Sirius, one copy per machine, plus a coordinator
that starts the copies:

- **The coordinator** writes one plan per process. It lists each table's files once and gives
  each plan its share, chooses the edge ids, makes one `ExecutionId` for the query, and tells each
  process which ports connect. It does not move data.
- **Each process** prepares its plan with `Bindings::local()` and starts it.
- **Sirius** runs each plan, carries rows between connected ports, and compares the contracts at
  both ends of every edge.

A StarRocks compute node runs [open plans](02-starrocks.md#open-plans) of the same kind. The two
hosts differ in who writes the plans: here one coordinator writes every plan of the query, and in
StarRocks the frontend cuts fragments and each node translates the instances it receives.

```mermaid
sequenceDiagram
  participant C as coordinator
  participant A as process on host A
  participant B as process on host B
  C->>A: plan A, ExecutionId E, peers of x1..x4 and f3
  C->>B: plan B, ExecutionId E, peers of x1..x4 and f3
  A->>A: prepare(plan A, Bindings::local()), start()
  B->>B: prepare(plan B, Bindings::local()), start()
  A->>B: first contact on x1..x4 and f3: compare contracts
  B->>A: first contact on x1..x4 and f3: compare contracts
  Note over A,B: equal, so rows flow
```

The coordinator's logic for Q7 is one function, `q7_plan_for(process)`, which returns the plan for
one process. The coordinator can run it for every process and send each its plan, or each process
can run it for its own index with the file lists the coordinator gave it. Both give the same plans.
How a plan travels as bytes is
[open question 1](../reference/open-questions.md#1-how-plans-travel).

## What it builds

Nobody else makes distribution choices for Distributed Sirius, so the coordinator writes every one
of them. Each plan holds:

- **Its process's GPUs as workers:** a two-worker set for the work, and in the process that returns
  the result, a one-worker set for the final step.
- **Exchanges inside the process and ports between processes:** an exchange whose senders and
  receivers are all on one process's GPUs stays in that process's plan. An edge that reaches
  another process is a port, with its contract.
- **Its own splits:** `files_round_robin` or `byte_ranges` over the files the coordinator gave this
  process. `Relation::scan` resolves each worker's share when it builds the scan, so the splits are
  in the plan.
- **Every exchange mode it needs:** hash for co-partitioned joins, broadcast for small builds,
  gather (including `by_worker` and `merge`) for results, and range for a global sort inside one
  process.
- **Runtime filters:** `RuntimeFilterBuild` -> `RuntimeFilterApply` inside one plan, merged with a
  `ValueExchange` across that plan's workers, and a value port where the shares come from other
  processes ([Value ports](../part-2/04-ports-and-bindings.md#value-ports)).
- **Two-phase nodes:** `Aggregate partial` / `final`, where the partial states may cross a hash
  port with their state types in its contract, and a local `TopN` before a gather plus a final one
  after it.
- **Adaptivity:** an `Observe` / `Decide` pair inside one plan when a join's build size is unknown,
  or a fixed choice when the coordinator knows enough.

Statistics, range boundaries, decisions and skew assignments do not cross plans. A coordinator that
needs one of them across processes, such as the boundaries of a global sort, computes it itself and
writes it into each plan
([open question 40](../reference/open-questions.md#40-values-across-plans-beyond-filters)).

## A worked plan: Q7 on two hosts

Q7 joins customers, orders and line items, groups by order, and returns the ten orders with
the most revenue under its date and market-segment predicates. In one process with four GPUs it
is one plan with four exchanges
([A three-table query](../part-3/07-a-three-table-query.md)). Here the same four workers are spread
over two hosts with two GPUs each, with one process per host. Every exchange of Q7 reaches workers
on both hosts, so each becomes an edge between the two plans:

```mermaid
flowchart LR
  subgraph A["process on host A"]
    a["q7_host_a · set0[1], set1[2]<br/>Scan → Filter → Join → Project → x1, x2, x3<br/>Join → Aggregate → TopN → x4<br/>x4 → TopN → Output"]
  end
  subgraph B["process on host B"]
    b["q7_host_b · set0[2]<br/>Scan → Filter → Join → Project → x1, x2, x3<br/>Join → Aggregate → TopN → x4"]
  end
  a <-->|"x1 hash(l_orderkey), x3 hash(o_orderkey): 4 partitions"| b
  a <-->|"x2 broadcast"| b
  b -->|"x4 gather"| a
  a <-.->|"f3 bloom, 4 shares merged"| b
```

Three facts matter across hosts:

- **Every link between hosts is a pair of ports.** A plan that sends on an edge has a sink port,
  and a plan that receives on it has a source port. Both plans send and receive on `x1`, `x2` and
  `x3`, so each holds both ends of those edges. Plan A receives partitions 0 and 1 of `x1` and
  `x3`, plan B partitions 2 and 3. Only `x4` runs one way, to the one worker of plan A.
- **The Bloom merge crosses a value port.** Each plan builds two `partial` shares of `f2`, one per
  worker, and sends them on the value port `f3`. Each plan receives all four and merges them into
  one `global` filter for its lineitem scan. `f1` needs no merge: every worker receives all
  BUILDING customers on `x2`, so the filter it builds is already `global`.
- **The wait is a parameter.** `wait=up_to(20ms)` says how long the lineitem scan may hold back
  for `f3`. A filter that crosses plans is optional, so the scan continues after its budget even if
  a share from the other host is still in flight.

## One plan per process

`q7_plan_for` builds the plan for process `p`: 0 on host A, 1 on host B. `building_customers`,
`early_orders_of`, `shipped_after_cutoff`, `with_revenue` and `top_orders` stand for the filters,
joins, projections and aggregate of Q7's builder in Part III. Only the ports are new here.

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

// p: 0 on host A, 1 on host B. The table sources hold the files the coordinator gave process p.
Result<Plan> q7_plan_for(std::uint32_t p, const TableSource& customer,
                         const TableSource& orders, const TableSource& lineitem) {
  SIRIUS_TRY(two, WorkerSet::create(2));
  const std::uint32_t first = 2 * p;                      // this plan's sender positions: first, first + 1
  const std::vector<std::uint32_t> mine{first, first + 1};  // the partitions it receives
  auto on_two = [&](std::vector<std::string> columns) {
    return ScanOptions::on(two).with_columns(std::move(columns))
        .with_shards(Shards::files_round_robin());
  };
  const std::vector<SortKey> best = {SortKey::desc("revenue"), SortKey::asc("o_orderdate")};

  SIRIUS_TRY(x1, ExchangeId::create(1));
  SIRIUS_TRY(x2, ExchangeId::create(2));
  SIRIUS_TRY(x3, ExchangeId::create(3));
  SIRIUS_TRY(x4, ExchangeId::create(4));
  SIRIUS_TRY(f3, ValueId::create(3));
  SIRIUS_TRY(by_l, PortMode::hash({"l_orderkey"}, 4, HashScheme::v1()));
  SIRIUS_TRY(by_o, PortMode::hash({"o_orderkey"}, 4, HashScheme::v1()));
  PortMode to_all = PortMode::broadcast();
  PortMode to_a = PortMode::gather(GatherOrder::any());
  auto sending = [&](const PortMode& mode) {
    return PortContract::builder(mode).senders(4).first_sender(first).sink();
  };

  // x2: BUILDING customers to all four workers, so f1 is global in each plan
  SIRIUS_TRY(cust, Relation::scan(customer, on_two({"c_custkey", "c_mktsegment"})));
  SIRIUS_TRY(building, building_customers(cust));             // Filter, Project [c_custkey]
  SIRIUS_TRY(x2_out, sending(to_all));
  SIRIUS_TRY(x2_sink, building.exchange_sink(x2, x2_out));
  SIRIUS_TRY(x2_in, PortContract::builder(to_all).senders(4).source());
  SIRIUS_TRY(all_cust, Relation::exchange_source(x2, building.schema(), x2_in, two));
  SIRIUS_TRY(bloom_1m, BloomGeometry::fixed(1 << 20));
  SIRIUS_TRY(f1, all_cust.build_runtime_filter({"c_custkey"}, RuntimeFilterSpec::bloom(bloom_1m)));

  // x3: their early orders; the shares of f2 leave on the value port f3
  SIRIUS_TRY(ord, Relation::scan(orders, on_two(
      {"o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"})));
  SIRIUS_TRY(cust_orders, early_orders_of(ord, f1));          // Filter, apply f1, Join, Project
  SIRIUS_TRY(bloom_8m, BloomGeometry::fixed(8 << 20));
  auto spec = RuntimeFilterSpec::bloom(bloom_8m);
  SIRIUS_TRY(f2, cust_orders.build_runtime_filter({"o_orderkey"}, spec));
  SIRIUS_TRY(f3_out, ValuePortContract::builder(spec, {DataType::int64()})
                         .senders(4)
                         .first_sender(first)
                         .sink());
  SIRIUS_TRY(f3_sink, f2.filter.value_sink(f3, f3_out));
  SIRIUS_TRY(x3_out, sending(by_o));
  SIRIUS_TRY(x3_sink, f2.relation.exchange_sink(x3, x3_out));

  // x1: shipped line items, pruned by the four shares merged
  SIRIUS_TRY(f3_in, ValuePortContract::builder(spec, {DataType::int64()}).senders(4).source());
  SIRIUS_TRY(merged, RuntimeFilter::value_source(f3, f3_in));
  SIRIUS_TRY(li, Relation::scan(lineitem, on_two(
      {"l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"})));
  SIRIUS_TRY(shipped, shipped_after_cutoff(li));              // Filter
  SIRIUS_TRY(pruned, shipped.apply_runtime_filter(merged, {"l_orderkey"},
                                                  WaitPolicy::up_to(std::chrono::milliseconds{20})));
  SIRIUS_TRY(li_rev, with_revenue(pruned));                   // Project [l_orderkey, rev]
  SIRIUS_TRY(x1_out, sending(by_l));
  SIRIUS_TRY(x1_sink, li_rev.exchange_sink(x1, x1_out));

  // The join over this plan's partitions of x1 and x3, and its top 10 sent on x4
  SIRIUS_TRY(x1_in, PortContract::builder(by_l).senders(4).receives(mine).source());
  SIRIUS_TRY(x3_in, PortContract::builder(by_o).senders(4).receives(mine).source());
  SIRIUS_TRY(li_part, Relation::exchange_source(x1, li_rev.schema(), x1_in, two));
  SIRIUS_TRY(ord_part, Relation::exchange_source(x3, f2.relation.schema(), x3_in, two));
  SIRIUS_TRY(local_top, top_orders(li_part, ord_part));       // Join, Aggregate, TopN 10
  SIRIUS_TRY(x4_out, sending(to_a));
  SIRIUS_TRY(x4_sink, local_top.exchange_sink(x4, x4_out));

  std::vector<Relation> terminals{x1_sink, x2_sink, x3_sink, x4_sink};
  if (p == 0) {   // host A also keeps the global top 10
    SIRIUS_TRY(one, WorkerSet::create(1));
    SIRIUS_TRY(x4_in, PortContract::builder(to_a).senders(4).source());
    SIRIUS_TRY(candidates, Relation::exchange_source(x4, local_top.schema(), x4_in, one));
    SIRIUS_TRY(top, candidates.top_n(10, best));
    SIRIUS_TRY(result, top.output("result"));
    terminals.insert(terminals.begin(), result);
  }
  return Plan::create(std::move(terminals), {f3_sink});
}
```
```rust
use std::time::Duration;
use sirius::prelude::*;

// p: 0 on host A, 1 on host B. The table sources hold the files the coordinator gave process p.
fn q7_plan_for(p: u32, customer: &TableSource, orders: &TableSource,
               lineitem: &TableSource) -> Result<Plan, PlanError> {
    let two = WorkerSet::try_new(2)?;
    let first = 2 * p;                                   // this plan's sender positions: first, first + 1
    let mine = [first, first + 1];                       // the partitions it receives
    let on_two = |columns: &[&str]| {
        ScanOptions::on(&two).with_columns(columns).with_shards(Shards::files_round_robin())
    };
    let best = vec![SortKey::desc("revenue"), SortKey::asc("o_orderdate")];

    let x1 = ExchangeId::try_new(1)?;
    let x2 = ExchangeId::try_new(2)?;
    let x3 = ExchangeId::try_new(3)?;
    let x4 = ExchangeId::try_new(4)?;
    let f3 = ValueId::try_new(3)?;
    let by_l = PortMode::hash(&["l_orderkey"], 4, HashScheme::v1())?;
    let by_o = PortMode::hash(&["o_orderkey"], 4, HashScheme::v1())?;
    let to_all = PortMode::broadcast();
    let to_a = PortMode::gather(GatherOrder::any());
    let sending = |mode: &PortMode| {
        PortContract::builder(mode).senders(4).first_sender(first).sink()
    };

    // x2: BUILDING customers to all four workers, so f1 is global in each plan
    let cust = Relation::scan(customer, on_two(&["c_custkey", "c_mktsegment"]))?;
    let building = building_customers(&cust)?;           // Filter, Project [c_custkey]
    let x2_sink = building.exchange_sink(x2, &sending(&to_all)?)?;
    let x2_in = PortContract::builder(&to_all).senders(4).source()?;
    let all_cust = Relation::exchange_source(x2, &building.schema(), &x2_in, &two)?;
    let bloom_1m = BloomGeometry::fixed(1 << 20)?;
    let f1 = all_cust.build_runtime_filter(&["c_custkey"], RuntimeFilterSpec::bloom(bloom_1m))?;

    // x3: their early orders; the shares of f2 leave on the value port f3
    let ord = Relation::scan(orders,
        on_two(&["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]))?;
    let cust_orders = early_orders_of(&ord, &f1)?;       // Filter, apply f1, Join, Project
    let bloom_8m = BloomGeometry::fixed(8 << 20)?;
    let spec = RuntimeFilterSpec::bloom(bloom_8m);
    let f2 = cust_orders.build_runtime_filter(&["o_orderkey"], spec.clone())?;
    let f3_out = ValuePortContract::builder(&spec, vec![DataType::int64()])
        .senders(4)
        .first_sender(first)
        .sink()?;
    let f3_sink = f2.filter.value_sink(f3, &f3_out)?;
    let x3_sink = f2.relation.exchange_sink(x3, &sending(&by_o)?)?;

    // x1: shipped line items, pruned by the four shares merged
    let f3_in = ValuePortContract::builder(&spec, vec![DataType::int64()]).senders(4).source()?;
    let merged = RuntimeFilter::value_source(f3, &f3_in)?;
    let li = Relation::scan(lineitem,
        on_two(&["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]))?;
    let shipped = shipped_after_cutoff(&li)?;            // Filter
    let pruned = shipped.apply_runtime_filter(&merged, &["l_orderkey"],
                                              WaitPolicy::up_to(Duration::from_millis(20)))?;
    let li_rev = with_revenue(&pruned)?;                 // Project [l_orderkey, rev]
    let x1_sink = li_rev.exchange_sink(x1, &sending(&by_l)?)?;

    // The join over this plan's partitions of x1 and x3, and its top 10 sent on x4
    let x1_in = PortContract::builder(&by_l).senders(4).receives(mine).source()?;
    let x3_in = PortContract::builder(&by_o).senders(4).receives(mine).source()?;
    let li_part = Relation::exchange_source(x1, &li_rev.schema(), &x1_in, &two)?;
    let ord_part = Relation::exchange_source(x3, &f2.relation.schema(), &x3_in, &two)?;
    let local_top = top_orders(&li_part, &ord_part)?;    // Join, Aggregate, TopN 10
    let x4_sink = local_top.exchange_sink(x4, &sending(&to_a)?)?;

    let mut terminals = vec![x1_sink, x2_sink, x3_sink, x4_sink];
    if p == 0 {   // host A also keeps the global top 10
        let one = WorkerSet::try_new(1)?;
        let x4_in = PortContract::builder(&to_a).senders(4).source()?;
        let candidates = Relation::exchange_source(x4, &local_top.schema(), &x4_in, &one)?;
        let top = candidates.top_n(10, best)?;
        terminals.insert(0, top.output("result")?);
    }
    Plan::try_new(terminals, vec![f3_sink])
}
```

The coordinator chose every exchange id and `f3`, so `Plan::create` numbers only the two filters
built inside the plan, `f1` and `f2`. The value sink `f3` sends this plan's two shares of `f2`. The
value source on the same edge receives the shares of both plans and merges them into `f3`, the
filter the lineitem scan applies. Plan A prints:

```text
Plan "q7_host_a"
worker sets: set0[1], set1[2]
ports: x1 in, x1 out, x2 in, x2 out, x3 in, x3 out, x4 in, x4 out, f3 in, f3 out
values:
  ValueSink f3 spec=bloom(fixed 8MiB) keys=[int64] -> port  senders=0..1/4
  f3 = ValueSource spec=bloom(fixed 8MiB) keys=[int64] merge <- 4 senders
Output "result" on set0[1]
└─ TopN 10 [revenue desc, o_orderdate asc]
   └─ ExchangeSource x4 gather <- 4 senders  on set0[1]
ExchangeSink x1 hash(l_orderkey) partitions=4 -> port  senders=0..1/4
└─ Project [l_orderkey, rev = l_extendedprice * (1 - l_discount)]
   └─ RuntimeFilterApply [l_orderkey] <~ f3  wait=up_to(20ms)
      └─ Filter l_shipdate > 1995-03-15
         └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount, l_shipdate]
                          on set1[2]  shards=files_round_robin
ExchangeSink x2 broadcast -> port  senders=0..1/4
└─ Project [c_custkey]
   └─ Filter c_mktsegment == "BUILDING"
      └─ Scan customer [c_custkey, c_mktsegment]  on set1[2]  shards=files_round_robin
ExchangeSink x3 hash(o_orderkey) partitions=4 -> port  senders=0..1/4
└─ RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partial ~> f2
   └─ Project [o_orderkey, o_orderdate, o_shippriority]
      └─ Join inner keys=[o_custkey == c_custkey] build=right  mode=broadcast_build
         ├─ RuntimeFilterApply [o_custkey] <~ f1  wait=never
         │  └─ Filter o_orderdate < 1995-03-15
         │     └─ Scan orders [o_orderkey, o_custkey, o_orderdate, o_shippriority]
         │                    on set1[2]  shards=files_round_robin
         └─ RuntimeFilterBuild keys=[c_custkey] spec=bloom(fixed 1MiB)  scope=global ~> f1
            └─ ExchangeSource x2 broadcast <- 4 senders  on set1[2]
ExchangeSink x4 gather -> port  senders=0..1/4
└─ TopN 10 [revenue desc, o_orderdate asc]
   └─ Aggregate keys=[l_orderkey, o_orderdate, o_shippriority] measures=[revenue = sum(rev)]
      └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=co_partitioned(x1, x3)
         ├─ ExchangeSource x1 hash(l_orderkey) partitions=0..1/4 <- 4 senders  on set1[2]
         └─ ExchangeSource x3 hash(o_orderkey) partitions=0..1/4 <- 4 senders  on set1[2]
```

Plan B has no `Output` and no source port on `x4`, so its header reads
`worker sets: set0[2]` and `ports: x1 in, x1 out, x2 in, x2 out, x3 in, x3 out, x4 out, f3 in, f3 out`.
Its sinks print `senders=2..3/4`, and its hash sources print `partitions=2..3/4`. A source port
deals the partitions it receives to its workers in order, so in plan B worker `set0#0` receives
partition 2 and `set0#1` partition 3.

Each plan is valid on its own. The join over `x1` and `x3` is `co_partitioned` because the two
source ports have the same hash scheme, key types, partition count and partitions, on the same
set. The broadcast join can build on `x2` because a broadcast source delivers every row to every
worker. `Plan::create` checks both from the contracts alone, before either plan meets the other.

`prepare` does not rewrite a plan. A coordinator that wants a rewrite, such as
`rewrite::push_filters_into_scans`, applies it to each plan before handing it out
([Plan-to-plan rewrites](../part-5/05-plan-to-plan-rewrites.md)).

## What prepare binds

The cluster has two hosts with two GPUs each, and one process per host that admits both GPUs. Each
process prepares its own plan with `Bindings::local()`, gives it the query's execution id, and
connects its ports. The API for the last two steps is open
([Connecting plans](../part-2/04-ports-and-bindings.md#connecting-plans)); the sketch below marks
it. `Coordinator` is not part of Sirius: it is whatever the deployment uses to start processes and
pass a few bytes between them, such as the 16 bytes of the `ExecutionId`.

```cpp
// Runs in the process on host A and in the process on host B.
Result<Collected> run_q7(const Context& context, Coordinator& coordinator) {
  std::uint32_t p = coordinator.process_index();       // 0 on host A, 1 on host B
  SIRIUS_TRY(plan, coordinator.plan_for(p));           // q7_plan_for(p, ...), built here or received
  auto options = PrepareOptions::defaults().with_execution(coordinator.execution_id());  // sketch
  for (auto& [edge, peers] : coordinator.peers(p)) {   // host code: each edge id and its other ends
    options = std::move(options).with_port(edge, std::move(peers));                      // sketch
  }
  options = std::move(options).with_first_contact_deadline(std::chrono::seconds{30});   // proposed
  SIRIUS_TRY(prepared, context.prepare_with(plan, Bindings::local(), std::move(options)));
```
```rust
// Runs in the process on host A and in the process on host B.
fn run_q7(context: &Context, coordinator: &mut Coordinator) -> sirius::Result<Collected> {
    let p = coordinator.process_index();                // 0 on host A, 1 on host B
    let plan = coordinator.plan_for(p)?;                // q7_plan_for(p, ...), built here or received
    let mut options = PrepareOptions::default().with_execution(coordinator.execution_id()); // sketch
    for (edge, peers) in coordinator.peers(p) {         // host code: each edge id and its other ends
        options = options.with_port(edge, peers);       // sketch
    }
    let options = options.with_first_contact_deadline(Duration::from_secs(30)); // proposed
    let prepared = context.prepare_with(&plan, Bindings::local(), options)?;
```

`Bindings::local()` places each plan's sets round-robin over its own process's GPUs. Each process
has its own binding block:

```text
Plan "q7_host_a"
worker sets: set0[1], set1[2]
...
binding:
  set0#0 -> gpu0
  set1#0 -> gpu0
  set1#1 -> gpu1

Plan "q7_host_b"
worker sets: set0[2]
...
binding:
  set0#0 -> gpu0
  set0#1 -> gpu1
```

```mermaid
flowchart TB
  subgraph A["process on host A · q7_host_a"]
    a00["set0#0 · gpu0"]
    a10["set1#0 · gpu0"]
    a11["set1#1 · gpu1"]
  end
  subgraph B["process on host B · q7_host_b"]
    b00["set0#0 · gpu0"]
    b01["set0#1 · gpu1"]
  end
```

`prepare` receives no splits, no routing and no filter topology. Those are in each plan: the
shards are `files_round_robin` over this process's files, and each port's contract states its
partitions and senders. The bindings never name the other process
([Bindings: where, never what](../part-2/04-ports-and-bindings.md#bindings-where-never-what)), and
the port peers say only where each edge leads.

At `start`, each port contacts the other ends of its edge and compares contracts. If one process
built a different plan, say an older binary with a different partition count on `x1`, both ends
fail with `binding_mismatch` at that port before any row crosses it
([First contact](../part-2/04-ports-and-bindings.md#first-contact)). Either process may start
first: a plan whose source ports are still empty yields until rows arrive
([Scheduling and admission](../part-2/04-ports-and-bindings.md#scheduling-and-admission)).

## Starting, reading, finishing

```cpp
  SIRIUS_TRY(started, std::move(prepared).start());
  std::vector<RecordBatch> batches;
  for (OutputReader& output : started.outputs) {       // host A: one reader; host B: none
    while (true) {
      SIRIUS_TRY(batch, output.reader.next());
      if (!batch) break;
      batches.push_back(std::move(*batch));
    }
  }
  SIRIUS_TRY(report, std::move(started.execution).wait());
  return Collected{std::move(batches), std::move(report)};
}
```
```rust
    let StartedExecution { execution, outputs } = prepared.start()?;
    let mut batches = Vec::new();
    for output in outputs {                           // host A: one reader; host B: none
        for batch in output.reader {
            batches.push(batch?);
        }
    }
    let report = execution.wait()?;
    Ok(Collected { batches, report })
}
```

Only plan A has an `Output`, so only host A gets a reader
([Readers go where the Output lives](../part-2/04-ports-and-bindings.md#readers-go-where-the-output-lives)).
Plan B's only terminals are ports. Its `outputs` list is empty, and it only waits.

Each `wait()` returns the report for its own plan. `report.workers()` gives the rows, bytes, time
and outcome of each worker, and `report.exchanges()` covers every port. For `f3`,
`report.values()` says whether the merged filter was published, its kind and its size, and the
lineitem rows it pruned on each worker. A coordinator that collects both reports can merge them
with `ExecutionReport::combine`.

## Failure and cancellation

Sirius fails cleanly and leaves recovery to the coordinator
([Failure and recovery](../part-2/04-ports-and-bindings.md#failure-and-recovery)):

- **A failed sender fails its receivers.** If plan B fails, plan A fails at its source ports with
  an error located there, and every port of both plans closes. One failure ends both plans.
- **A missing peer fails at the deadline.** If plan B never starts, plan A's data ports fail with
  `transport` once the first-contact deadline passes.
- **A filter never fails a plan.** If a share of `f3` is late, the value source publishes no
  filter, and the lineitem scans continue unfiltered
  ([Fail-stop, along the edges](../part-5/07-failure-cancellation-and-recovery.md#fail-stop-along-the-edges)).

Each process sees the error from its `wait()`. The coordinator reruns the query under a new
execution id. If host A has already delivered rows to the application, the coordinator must account
for them before rerunning. A coordinator that wants to rerun part of a query without its producers
carries those edges itself: the producer's rows leave through an `Output`, the coordinator stores
them, and the consumer reads them through an `Input`
([Host-carried edges](../part-2/04-ports-and-bindings.md#host-carried-edges)). The coordinator
decides on every rerun
([open question 28](../reference/open-questions.md#28-retry-api-and-who-decides)). Whether Sirius
should rerun a plan from spooled ports is
[open question 41](../reference/open-questions.md#41-rerunning-from-spooled-ports). Liveness and
the rest of coordination are [open question 4](../reference/open-questions.md#4-coordination-and-failure).

## Other shapes

The coordinator writes one plan per process, so the deployment decides how many plans there are:

- **One process per GPU.** Run four processes, each admitting one GPU. The coordinator writes four
  plans on one worker each, and every exchange of Q7 becomes an edge between them: every plan sends
  on `x1` to `x4` through its own sink ports. Host A's two processes each have their own engine,
  so rows between them cross ports too ([One machine: one process or one per GPU](../part-5/08-running-at-scale.md#one-machine-one-process-or-one-per-gpu)).
- **One machine, the sirius-duckdb shape.** On one host with four GPUs the coordinator writes one
  plan, the Q7 plan of Part III, and binds it with `Bindings::local()`. Every exchange stays inside
  the plan and moves rows between GPUs of one process. The plan has no ports.

## Distributed execution on upstream main

Distributed SQL landed in [PR #2337](https://github.com/sirius-db/sirius/pull/2337).
At the revision reviewed here, each rank runs the same statements in the same order, with the
same peer list and its own rank index. Independent CPU fallback is disabled because one rank
executing the query alone would produce a different result.

| Upstream SQL path | Proposed builder path |
|---|---|
| Each rank lowers its local plan. `distribute_plan()` recognizes supported operator shapes and inserts hash, range, broadcast or gather exchanges. | The coordinator writes one plan per rank, with exchanges inside it and ports to the other ranks. Each plan's validation checks the properties its downstream operators require. |
| Ranks compare a hash of the rewritten plan shape before running. The connection's query count contributes to stream IDs. | Connected ports compare their contracts at first contact. The execution id and the edge id name every stream. |
| Local Parquet files are laid end to end and divided by byte span. Each rank reads the row groups starting in its span. Remote files are assigned by file index. | Each plan's scan specifies its shard rule or split list over the files the coordinator gave it. A coordinator can reproduce a particular assignment with explicit splits. |
| A distributed sort shares samples to compute boundaries. A publishing join can merge compatible Bloom filters across ranks. | Inside a process, samples, boundaries and filter merges are named values in the plan. Across processes, filter shares cross value ports; the coordinator computes boundaries and writes them into each plan. |
| Rank 0 returns the result. After transport failure, recovering the distributed session requires restarting the ranks. | The coordinator decides which plan has the `Output`. A failure ends the connected plans, and the coordinator reruns them or carries the edges it wants to recover. |

The merged guide records single-host tests and lists multi-host qualification as outstanding.
A separate four-node study measured join-heavy queries on a development build with host-staged
TCP. Those results describe that configuration. Cross-host transport work has its own PR.
[Distributed guide and limits](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/distributed-sirius.md#limits) · [Four-node measurements](https://github.com/sirius-db/sirius/issues/2465) · [Multi-host transport](https://github.com/sirius-db/sirius/pull/2623)
