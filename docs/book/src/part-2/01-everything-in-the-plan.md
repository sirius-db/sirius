# Everything in the plan

On one GPU a join can read both of its inputs directly. On four GPUs of one process, matching
rows can be on different GPUs. The proposed plan records how to bring them together and which
properties the next operator may rely on.

## The ownership rule

> The plan owns every fact two workers must agree on, and every distribution or ordering property
> later nodes rely on. The engine owns how each edge is carried out, and any choice the plan leaves
> open.

The plan's side covers every value computed, the types at every boundary, every exchange and every
runtime value that crosses workers. What the plan fixes about one edge is its **logical edge**. How
the engine carries it out is its **physical shape**. [The logical edge and its physical
shape](#the-logical-edge-and-its-physical-shape) lists both.

A plan runs in one process. When a query spans processes, each process runs its own plan, and the
facts two plans must agree on travel in the contracts of their
[ports](#ports-to-other-executions): the schema, the partitioning and the senders. When the host
connects ports, Sirius checks the shared facts and the ownership of senders and partitions.

For a hash exchange the plan fixes which worker owns a key. The engine chooses the route the bytes
take. The plan may deliberately leave row placement open. A round-robin exchange, for instance,
promises to distribute its input but gives a downstream join no guarantee about matching keys.

The following rules apply to plans built with the proposed API.

1. **Everything that moves is a node.** Every movement of rows between workers is an `Exchange`.
   A [worker](02-workers-and-scans.md#workers-and-worker-sets) is bound to exactly one GPU, so a
   move between two GPUs of one process is an exchange too. It is carried out by a hand-off on the
   same device or a peer copy. Rows leave the process only through an exchange sink, a port the
   host connects to another execution's source. Every runtime value that crosses workers travels
   through a `ValueExchange`, or through a value port to another execution. The front-end places
   these nodes, by hand or through helpers and rewrites it calls. Sirius adds none and checks them
   all.
2. **If two workers must agree on it, it is in the plan.** Examples: the hash scheme, the partition
   count, filter kinds and geometry, range boundaries, broadcast versus partitioned, sender counts
   and aggregate state types. If two plans must agree on it, it is in the contracts of their ports.
3. **Runtime choices are plan values.** An adaptive choice is a `Decide` node with a pure
   policy and enumerated, labeled alternatives: exchange modes, partition counts, or whole
   subtrees under a `Choose`. The `ExecutionReport` records the chosen label.
4. **Bindings say where, never what.** Preparation places the plan's workers on this context's
   GPUs and binds named inputs to sources. Bindings never name another process, and they never
   change nodes, routing, partitioning or a scan's shard rule
   ([Bindings: where, never what](04-ports-and-bindings.md#bindings-where-never-what)).
5. **Builders may help; plans may not hide.** Convenience helpers expand into ordinary nodes, and
   `explain()` shows the expansion.
6. **Rewrites are plan-to-plan.** Every rewrite produces another plan in the same IR that you can
   print, diff and execute. Preparation applies no rewrites: a host that wants one calls it
   before it prepares. Lowering to engine pipelines happens inside `prepare` and is not a rewrite:
   it produces no plan. Each plan is prepared and lowered on its own.

## The questions a single-worker plan leaves open

Take the urgent-March-revenue query from the running example: total discounted revenue per order,
for orders placed in March 1995 with priority "1-URGENT". On one worker the plan looks like this.

```text
Plan "q4_urgent_march_revenue"
worker sets: local[1]
Output "result" on local[1]
└─ Aggregate keys=[o_orderkey, o_orderdate] measures=[revenue = sum(rev)]
   └─ Project [o_orderkey, o_orderdate, rev = l_extendedprice * (1 - l_discount)]
      └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=single
         ├─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on local[1]  shards=files_round_robin
         └─ Filter o_orderdate >= 1995-03-01 and o_orderdate < 1995-04-01 and o_orderpriority == "1-URGENT"
            └─ Scan orders [o_orderkey, o_orderdate, o_orderpriority]  on local[1]  shards=files_round_robin
```

With four GPUs in one process, the two scans can read matching rows on different GPUs. This
version runs on a four-worker set, `set1[4]`, and gathers the result onto a one-worker set,
`set0[1]`. It hashes both inputs on order key. The orders workers also merge a Bloom filter and
send it back to the lineitem workers so they can discard some rows before the shuffle.

```text
Plan "q4_urgent_march_revenue"
worker sets: set0[1], set1[4]
values:
  f2 = ValueExchange merge f1 -> set1[4]
Output "result" on set0[1]
└─ Exchange x3 gather -> set0[1]
   └─ Aggregate keys=[o_orderkey, o_orderdate] measures=[revenue = sum(rev)]
      └─ Project [o_orderkey, o_orderdate, rev = l_extendedprice * (1 - l_discount)]
         └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=co_partitioned(x1, x2)
            ├─ Exchange x1 hash(l_orderkey) -> set1[4]
            │  └─ RuntimeFilterApply [l_orderkey] <~ f2  wait=never
            │     └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on set1[4]  shards=files_round_robin
            └─ Exchange x2 hash(o_orderkey) -> set1[4]
               └─ RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partial ~> f1
                  └─ Filter o_orderdate >= 1995-03-01 and o_orderdate < 1995-04-01 and o_orderpriority == "1-URGENT"
                     └─ Scan orders [o_orderkey, o_orderdate, o_orderpriority]  on set1[4]  shards=files_round_robin
```

The aggregate needs no second exchange: the inner join's output is already hashed on `o_orderkey`,
one of its group keys. [The Distribution
property](02-workers-and-scans.md#the-distribution-property) follows the distributions up
this tree.

## Three examples that motivated the design

### Exchanging filter information between workers

The orders workers each see only some build keys. A lineitem worker that relied on a single
worker's Bloom filter could discard a row that matches on another worker. Merging the four
filters gives every lineitem worker the information it needs to rule out a match.

```text
values:
  f2 = ValueExchange merge f1 -> set1[4]
RuntimeFilterApply [l_orderkey] <~ f2  wait=never
RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partial ~> f1
```

`wait=never` lets early rows through while the merge is in flight. The join checks all
candidates, including Bloom false positives. [Runtime filters](05-runtime-filters.md)

When the orders side runs in another process, the filter shares cross through a value port. A
scan can use a late filter on later batches. If a share is lost, the scan finishes
unfiltered with the same result ([Value ports](04-ports-and-bindings.md#value-ports)).

### A broadcast exchange

In Q3 the nation table has only 25 rows. Broadcasting it lets each worker join the customers
it scanned against a complete copy.

```text
Join inner keys=[c_nationkey == n_nationkey] build=right  mode=broadcast_build
├─ Filter c_mktsegment == "BUILDING"
└─ Exchange x1 broadcast -> set1[4]
```

A right outer join cannot use the same plan: a worker with no matching customer for a nation
cannot tell whether another worker found one. [Broadcast join](../part-3/03-broadcast-join.md)

### Partial and final aggregation across workers

For a pricing summary, every row with the same return flag and line status belongs to one group.
A worker can aggregate its own rows before it sends anything. The hash exchange then brings the
states for each group to the worker that will finish it.

```text
Aggregate final keys=[l_returnflag, l_linestatus]
└─ Exchange x1 hash(l_returnflag, l_linestatus) -> set1[4]
   └─ Aggregate partial keys=[l_returnflag, l_linestatus] ...
```

The exchange carries typed state columns. An average, for example, needs the sum and count from
each worker so the final can recover the global average. [Aggregation](../part-3/02-aggregation.md)

The same split works across processes. The partial aggregate's plan sends its states on a sink
port, the final aggregate's plan receives them on a source port, and the state types are part of
the port contract, so both ends agree on the bytes
([Port contracts](04-ports-and-bindings.md#port-contracts)).

## Routing moves into the plan

Some execution APIs route outputs at prepare time: you tell `prepare` whether the output goes to
a single place, is broadcast, or is hash partitioned across destinations. Where result rows go
decides what each receiving worker ends up with, so Sirius keeps routing in the plan. An `Output`
delivers its readers in this process. Rows meant for another execution leave through a sink port.

| Routing at prepare time | Sirius (routing in the plan) | Readers |
|---|---|---|
| `OutputRouting::single()` | `Exchange::gather(one)`, then `Output` on `set0[1]` | One |
| `OutputRouting::broadcast(destinations)` | `Exchange::broadcast(consumers)`, then `Output` on the consumers' set | One per worker of that set; each sees every row |
| `OutputRouting::hash_partitioned(destinations, keys)` | `Exchange::hash(keys, consumers)`, then `Output` on the consumers' set | One per worker; each sees its partition |
| `OutputRouting::hash_partitioned` to other executions | `exchange_sink(id, contract)`, with a contract built from `PortMode::hash(keys, ...)` | None; the host connects the port to the receivers' source ports |
| (no counterpart) | No exchange; `Output` on `set1[4]` | Four; each sees what its worker produced |
| `Destinations` | A `WorkerSet` in the plan for readers in this process; a sink port for another execution | n/a |
| `InputBindings` | `Bindings::builder().input(name, source)`, or `.inputs(name, per_worker)` for an `Input` on several workers | n/a |

By default, `Output` gives one `OutputReader` per worker of its set, all in this process ([Readers go where the
Output lives](04-ports-and-bindings.md#readers-go-where-the-output-lives)). The exchange in front of
`Output` sets the shape of the result.

```cpp
SIRIUS_TRY(gathered, revenue_rows.exchange(Exchange::gather(one)));
SIRIUS_TRY(plan, Plan::from_root(gathered));          // adds Output "result" on set0[1]
SIRIUS_TRY(prepared, context.prepare(plan, Bindings::local()));
SIRIUS_TRY(started, std::move(prepared).start());
for (auto& out : started.outputs) {
  // out.output == "result": exactly one reader
}
```
```rust
let gathered = revenue_rows.exchange(&Exchange::gather(&one, GatherOrder::any()))?;
let plan = Plan::from_root(&gathered, "result")?;     // adds Output "result" on set0[1]
let prepared = context.prepare(&plan, Bindings::local())?;
let started = prepared.start()?;
for out in &started.outputs {
    // out.output == "result": exactly one reader
}
```

The number of host writers that feed a live input stays out of the plan. It is a property of the
channel, so `ProducerCount` belongs to `InputChannel`, the live input that comes later. Senders on
a port are workers of other plans, and the port contract states how many there are.

## What stays implicit

### The logical edge and its physical shape

| The plan owns the logical edge | The engine owns its physical shape |
|---|---|
| Mode, keys, hash scheme, partition count, and null routing | Transport (a hand-off on the same device or a peer copy), chunking and compression |
| Target set, sender set and ordered destinations | Flow control, credits and spill placement |
| For a value edge: kind, merge rule and wait policy | Direct delivery or forwarding through an intermediate worker, and the shape of a merge or a shuffle |
| For a port: its contract, and the edge id the host gives it | How the port reaches the other ends the host connected |

In Q4, the Bloom merge and the hash exchange each allow several physical implementations.

- `f2 = ValueExchange merge f1 -> set1[4]` says that every worker of `set1` ends up with the OR of
  all four partial filters. The engine may send every share to every worker, or reduce the shares
  in a tree or a ring over the GPUs' peer links. Bitwise OR is associative and commutative, so
  every worker ends up with the same `f2`.
- `Exchange x1 hash(l_orderkey) -> set1[4]` says that partition p lands on `set1#(p mod 4)`. The
  engine may move a batch by a direct peer copy, or route it through pinned host memory where two
  GPUs have no peer path. `set1#2` still ends up with exactly partition 2.

Combining partial aggregate states before they leave a process looks similar but belongs to the
plan. It changes which rows cross the port, so the producing plan states it: an in-plan exchange
brings each group's states onto one GPU, and an `Aggregate combine` (`aggregate_combine`) runs
ahead of the sink port.

### Inside one worker

The engine owns everything that happens to the rows a worker holds.

- **Kernels and algorithm variants.** Which hash table, which sort, whether a join builds once and
  probes in place or splits itself into pieces inside the worker. The plan can fix a worker-local
  property such as a join's build side, or leave it `auto` for preparation to resolve
  ([Preparing a plan](../part-1/06-prepare-and-execute.md#preparing-a-plan)).
- **Batch sizes.** How many rows flow through an operator at a time.
- **Task scheduling.** Which pipeline runs next and on which stream.
- **Pipeline fusion.** Which nodes run back to back without materializing in between.
- **Memory tiers and spilling.** Moving data between GPU memory, pinned host memory and disk.
- **Local sub-partitioning inside one worker.** Splitting a worker's rows into smaller pieces to fit
  memory, for example to run a join or a sort out of core
  ([The seed rule](../part-5/02-exchanges-in-the-engine.md#the-seed-rule)).
- **The choice among a filter's allowed kinds, while the filter never leaves one worker.** Once a
  filter crosses workers the plan fixes its allowed kinds and merge rule so receivers can interpret it.

### Where the plan says `arbitrary`

Where a distribution is `arbitrary`, the plan states only that each worker ends up with some share
of the rows. The engine or the host picks which. Batch boundaries, which rows a `round_robin`
exchange sends to which worker, and which *n* rows a per-worker `Limit` keeps are such choices. No
later node can rely on them.

Results are therefore deterministic only up to the nondeterminism SQL already allows: row order
without `ORDER BY`, which rows a `LIMIT` returns without `ORDER BY`, which of two rows with equal
order keys a window numbers first, and floating-point summation order. Within those limits, engine
choices change only speed and memory use, so the engine can improve them without touching a plan
([Inside the engine](../part-5/01-from-plan-to-pipelines.md)).

## A plan and its resolved form

A plan has one form you build and one form you read back after it ran. Both are the same IR
(rule 6), so you can print and diff them.

```mermaid
flowchart TB
  A["front-end planner"] -->|"writes, with its exchanges and ports"| B["plan"]
  B -->|"Context::prepare + start"| E["Execution"]
  E -->|"report.resolved_plan()"| F["resolved plan: decisions substituted"]
```

- The **plan** is what the front-end writes, with every exchange and port in it. Validation
  rejects a missing or misplaced exchange with an error that says what to insert
  ([Validation](07-validation.md)).
- The **single-worker plan** of Part I is a plan whose only set is `local[1]`. It runs as is.
  Whether a helper should spread one over the GPUs of one machine is [open question
  36](../reference/open-questions.md#36-a-distribution-helper-for-one-machine).
- `prepare` lowers the plan to engine pipelines internally. `prepared.plan()` returns the plan as
  prepared, with every `auto` property filled in; it is still the plan you built, node for node.
- After execution, `resolved_plan()` gives the **resolved plan**, where every adaptive decision is
  replaced by the chosen alternative ([Adaptive plans](06-adaptive-plans.md)). Its header reads
  `Plan "<name>" (resolved)`; the plan as built prints no label.

Sirius has no other plan form. If a host groups work into stages, the stages live in the host.

## Ports to other executions

A plan covers one process. When a query spans processes, the host writes one plan per process,
and those plans meet at **ports**. An `ExchangeSink` at the root of a plan sends rows to another
execution. An `ExchangeSource` at a leaf receives them. The host decides which ports connect: it
gives every plan of the query the same execution id and names each edge by its edge id.

Each data port carries a **port contract**. Its `ExchangeSpec` fixes the schema (including
aggregate state types), mode, keys, hash scheme, partition count, sender count and versions.
A `SinkContract` adds the first sender position. A `SourceContract` specifies the partitions
a hash source receives. Here is the orders
side of Q4 as its own plan in another process. It sends the urgent orders on sink port `x2` and the
filter shares on value port `f1`:

```text
Plan "q4_orders_side"
worker sets: set0[4]
ports: x2 out, f1 out
values:
  ValueSink f1 <- f2 spec=bloom(fixed 8MiB) keys=[int64] -> port
ExchangeSink x2 hash(o_orderkey) partitions=4 -> port
└─ RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partial ~> f2
   └─ Filter o_orderdate >= 1995-03-01 and o_orderdate < 1995-04-01 and o_orderpriority == "1-URGENT"
      └─ Scan orders [o_orderkey, o_orderdate, o_orderpriority]  on set0[4]  shards=files_round_robin
```

Three facts follow:

- **Each plan is valid on its own.** `Plan::create` checks a plan with the facts its contracts
  state. A join over a hash source port and an in-plan hash exchange checks that they are
  co-partitioned. A mark or nested-loop join can require a broadcast source on its build side.
  The plan never needs to see its peers to be correct.
- **Both ends are compared.** When a port first contacts the other ends of its edge, Sirius
  compares the shared specs and checks that the claims cover the edge. A mismatch fails both ends with
  `binding_mismatch`, before any row crosses. A mismatch never hangs and never returns wrong rows.
- **Failure stays clean.** A failed sender fails the plans that receive on its data ports, and
  every port closes when its execution ends. The host sees each failure from `wait()` and reruns
  what it chooses. A filter on a value port is optional, so its failure only skips the filter.

[Ports and bindings](04-ports-and-bindings.md) covers contracts, edge identity, connecting,
scheduling and failure, with Q2 across two processes as a worked example.

## Three hosts, one API

Part IV applies the same proposed preparation API to three hosts.

- The DuckDB extension would translate its optimized plan into builder calls and run it as one
  plan in one process. [DuckDB integration](../part-4/01-duckdb-extension.md)
- StarRocks would supply one open plan for each fragment instance it schedules and connect their
  ports. [StarRocks integration](../part-4/02-starrocks.md)
- The Distributed Sirius coordinator would write one plan per process and connect their ports.
  [Distributed integration](../part-4/03-distributed-sirius.md)
