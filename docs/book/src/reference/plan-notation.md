# Plan notation

A text tree shows one plan: its nodes, their inputs, their parameters and its ports. A diagram
shows how plans connect through their ports. Both are for reading and comparing plans. Code can
inspect a plan through `inputs()`, `worker_sets()` and the [node view](api-at-a-glance.md#node-view).
The printed layout can change between releases.

## Text trees

### Header

Every tree starts with a header:

1. `Plan "<name>"`. The name is the title set with
   `ExplainOptions::defaults().with_title("q2_pricing_summary")`. Without a title the line is
   `Plan`. The plan from `report.resolved_plan()` adds its form: `Plan "<name>" (resolved)` (see
   [Resolved form](#resolved-form)). No other form prints.
2. `worker sets: set0[1], set1[4]`. Sets have no names. `explain()` numbers them in the order they
   first appear, reading the tree from the root, left child first, and prints each with its size.
   A worker prints as `set1#2`: worker 2 of `set1`. The default set, `WorkerSet::local()`, prints
   as `local[1]`, its worker as `local#0`, and takes no number. The line always prints; a plan
   that uses only the default set prints `worker sets: local[1]`.
3. For a plan with ports, `ports: x2 in, f1 in`: every port by its edge id and direction, data ports
   first, each group in id order, `in` before `out` for an id the plan both receives and sends
   (see [Open plans](#open-plans)).
4. Optionally `values:`, followed by one indented line per derived value (merged values, boundaries,
   decisions and assignments) and per value port:

```text
values:
  f3 = ValueExchange merge f2 -> set1[4]
  d1 = Decide threshold(s2.bytes, at_most=64MiB) -> [broadcast, partitioned]
  b1 = ComputeBoundaries s2 -> set1[4]
  a1 = AssignPartitions balanced(s2) -> set1[4]
```

Value ids take a letter per kind: `f` for filters, `s` for statistics, `b` for boundaries, `d` for
decisions and `a` for assignments.

Set numbers belong to one printout. Two plans that both print `set0` have two different sets, and
a set has no identity outside its plan. Errors and reports identify a worker the same way, by set
number and index.

### Body

The body runs from the root down to the leaves.

- **Rails.** The glyphs are `├─ `, `│  ` and `└─ `, three columns per level. A join prints its
  left child first.
- **Several terminals.** A plan with several roots, such as several sink ports, prints one tree
  after another, in the order the terminals were passed to `Plan::create`.
- **Node lines.** `NodeName [positional]  key=value  key=value`, with two spaces between groups.
- **Continuation lines.** A long line continues two columns past the node name, with the rails to
  its left.
- **Schemas** appear only when they matter, as a continuation line `-> (name type, ...)`. A
  nullable field prints `?` after its type, as in `-> (total_revenue sum_state<decimal(38,4)>?)`;
  a required field prints none. Types print as their factory is written, such as `int64`,
  `float32`, `decimal(15,2)` and `timestamp(us)`. `with_schemas(true)` prints the line under every
  node.
- **Expression types** print only under `with_expression_types(true)`. Every column reference,
  literal and operator or call result is followed by `:type`, with `?` when it is nullable. An
  operator result is parenthesized first, as in `(l_quantity:int64 < 24:int64):boolean`.
- **Shared subtrees.** `#A` marks the first occurrence of a shared node; later occurrences print
  `Ref #A` (rules: [Shared subplans](extension-points.md#shared-subplans)).

### Node lines by kind

| Node | Example line |
|---|---|
| Scan | `Scan lineitem [l_orderkey, l_shipdate]  on set1[4]  shards=files_round_robin` |
| Scan | `Scan lineitem [...]  on set1[1000]  shards=dynamic  manifest=3f9a1c2e (1000000 splits)` |
| Scan | `Scan lineitem [...]  on set0[4]  shards=splits (17 splits)` |
| Output | `Output "result" on set0[1]` |
| Filter | `Filter l_shipdate <= 1998-09-02` |
| Project | `Project [l_orderkey, revenue = l_extendedprice * (1 - l_discount)]` |
| Aggregate | `Aggregate keys=[o_orderkey] measures=[revenue = sum(rev)]` (single phase) |
| Aggregate | `Aggregate partial keys=[...]`, `Aggregate combine`, `Aggregate final keys=[...]` |
| Aggregate | `Aggregate partial measures=[total_revenue = sum(revenue)]` (ungrouped: no `keys=`) |
| Aggregate | `Aggregate keys=[l_returnflag, l_linestatus] sets=[(l_returnflag, l_linestatus), (l_returnflag), ()] measures=[count_order = count_star()]` (grouping sets) |
| Join | `Join inner keys=[l_orderkey == o_orderkey] build=right  mode=co_partitioned(x1, x2)` |
| Join | `Join inner keys=[l_orderkey == o_orderkey] residual=(l_shipdate > o_orderdate) build=right  mode=single` |
| Join | `Join inner keys=[l_orderkey == o_orderkey] build=auto->right  mode=co_partitioned(x1, x2)` (prepared) |
| Join | `Join mark keys=[c_custkey == o_custkey] build=right  build_rows<~s2  mode=co_partitioned(x1, x2)` |
| Join | `Join left_anti keys=[c_custkey <=> o_custkey] build=right  mode=single` (null-safe pair) |
| Sort | `Sort [o_orderdate asc, o_totalprice desc]` |
| TopN | `TopN 10 [revenue desc, o_orderdate asc]` |
| TopN | `TopN 1 [o_orderdate desc, o_orderkey asc]  per=[o_custkey]` (per key) |
| Limit | `Limit 100` |
| Window | `Window whole keys=[o_custkey] measures=[customer_total = sum(o_totalprice)]` |
| Window | `Window ranking keys=[o_custkey] order=[o_totalprice desc] rankings=[price_rank = rank(), price_position = row_number()]` |
| Window | `Window running order=[o_orderdate asc, o_orderkey asc] measures=[orders_so_far = count_star()]` (no keys: no `keys=`) |
| Repeat | `Repeat count=copies` |
| Exchange | `Exchange x1 hash(l_orderkey) -> set1[4]` |
| Exchange | `Exchange x2 gather order=merge[l_returnflag asc, l_linestatus asc] -> set0[1]` |
| Exchange | `Exchange x2 <~ d1 {broadcast: broadcast, partitioned: hash(o_orderkey)} -> set1[4]` |
| Exchange | `Exchange x1 range([o_orderdate asc, o_totalprice desc]) <~ b1 -> set1[4]` |
| Exchange | `Exchange x1 hash(o_custkey) partitions=16 assign=<~a1 -> set1[4]` |
| Exchange | `Exchange x3 gather -> set0[1]  durability=spooled` |
| ExchangeSink | `ExchangeSink x2 hash(o_orderkey) partitions=4 -> port` |
| ExchangeSink | `ExchangeSink x1 hash(l_returnflag, l_linestatus) partitions=4 -> port  senders=4..7/8` |
| ExchangeSink | `ExchangeSink x3 gather -> port  durability=spooled` |
| ExchangeSource | `ExchangeSource x2 hash(o_orderkey) partitions=0..3/4 <- 4 senders  on set1[4]` |
| ExchangeSource | `ExchangeSource x11 hash(l_orderkey) partition=2/4 <- 4 senders  on local[1]` |
| ExchangeSource | `ExchangeSource x4 broadcast <- 4 senders  on set1[4]` |
| ValueSink | `ValueSink f1 spec=bloom(fixed 8MiB) keys=[int64] -> port` (in `values:`) |
| ValueSource | `f1 = ValueSource spec=bloom(fixed 8MiB) keys=[int64] merge <- 4 senders` (in `values:`) |
| RuntimeFilterBuild | `RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partial ~> f1` |
| RuntimeFilterBuild | `RuntimeFilterBuild keys=[o_custkey] spec=bloom(fixed 8MiB) nulls=pass  scope=partial ~> f1` |
| RuntimeFilterApply | `RuntimeFilterApply [l_orderkey] <~ f2  wait=never` |
| Observe | `Observe bytes ~> s1`, `Observe partition_bytes(o_custkey, 16) ~> s1` |

The rules behind those lines:

- `on <set>` appears only on leaves (`Scan`, `Input`, `Values`, `ExchangeSource`) and on `Output`.
  Every other node runs on the set of its input, and an `Exchange` names its target with
  `-> set1[4]`.
- Scans print the shard kind by its factory name: `shards=files_round_robin`,
  `shards=replicated`, `shards=dynamic`. The name stands for the per-worker split lists, which the
  plan stores when the scan is built. `Shards::splits` prints its count, `shards=splits (17 splits)`.
  A scan over a split manifest adds the manifest's short digest and size, as in
  `shards=files_round_robin  manifest=3f9a1c2e (1000000 splits)`. A source's declared file sizes
  are not printed.
- **Per-worker splits.** `ExplainOptions::defaults().with_shards(true)` prints one continuation
  line per worker under each scan, with that worker's files or splits, the first few and the last:
  `set1#2: files=[2, 6, 10, ..., 254] (64 of 256)`. A scan that reads byte ranges, or one built
  with `Shards::splits`, prints splits. A split is a file, or a file and a byte range
  `[start, end)`:
  `set0#1: splits=[lineitem/07.parquet[0, 256MiB), lineitem/07.parquet[256MiB, 512MiB), lineitem/19.parquet] (3 splits)`.
  Long lists abbreviate like file lists and end with `(N splits)`. Over a split manifest a worker's
  slice prints as indices into the manifest:
  `set1#2: manifest=3f9a1c2e  splits=[2, 1002, 2002, ..., 999002] (1000 of 1000000)`. A `dynamic`
  scan prints no lists, because no worker's splits are known until it runs.
- A scan can carry three more continuation lines: `pushed=l_shipdate <= 1998-09-02`, the predicate
  pushed by `rewrite::push_filters_into_scans`;
  `fused=[RuntimeFilterApply [l_orderkey] <~ f3  wait=up_to(20ms)]`, the applies the same rewrite
  fused into the scan; and `kind=duckdb.native`, the scan kind of a registered source.
- A join line shows `build=right` (or `build=left`) and the derived mode:
  `mode=co_partitioned(x1, x3)`, `mode=broadcast_build`, `mode=single` or `mode=decided(d1)`. A
  residual prints after the keys as `residual=(<expr>)`. A build row count
  (`JoinOptions::with_build_rows`) prints as `build_rows<~sN` between `build=` and `mode=`. A
  co-partitioned join over a source port names the port's id, as in `mode=co_partitioned(x1, x2)`.
- A join key pair prints `==` when it is plain and `<=>` when it is null-safe.
- Grouping sets print after the keys of a single or partial aggregate, as
  `sets=[(l_returnflag, l_linestatus), (l_returnflag), ()]`, in grouping-id order: the first set
  has id 0. A renamed id column follows as `id=<name>`. A final lists the id column among its
  keys. A long list moves to a continuation line, before the measures.
- A per-key `TopN` prints its keys last, as `per=[o_custkey]`. With an empty order nothing stands
  between the count and `per=`: `TopN 1  per=[o_custkey]`.
- `NullKeys::pass` prints as `nulls=pass` after the spec of a `RuntimeFilterBuild`. The default,
  `discard`, is not printed.
- An `auto` property prints as `auto` in the plan you built and, in `prepared.plan()`, with the
  value prepare chose: a join built with `BuildSide::auto_` prints `build=auto`, then
  `build=auto->right` (rules: [Join](node-catalog.md#join)).
- A `Window` line names its form (`whole`, `ranking` or `running`), then `keys=[...]` if the node
  has keys, then `order=[...]` for the ranking and running forms, then `measures=[...]` or
  `rankings=[...]`. A long function list moves to a continuation line, as for `Aggregate`.
- A `Repeat` line names its count column, `count=copies`. The column is not in the node's output.
- A hash exchange prints its optional parameters before the target, where a gather prints its
  `order=`: non-default partitions as `partitions=64` or `partitions=<~d2`, assigned partitions as
  `partitions=16 assign=<~a1`, and `NullRouting::to_all` as `nulls=to_all`. Inside a decided
  exchange the parameter follows its alternative's mode:
  `{broadcast: broadcast, partitioned: hash(o_orderkey) partitions=<~d2}`.
- `durability=spooled` ends the line, after two spaces, on an exchange and on both ends of a port:
  `Exchange x1 hash(l_orderkey) -> set1[4]  durability=spooled`,
  `ExchangeSource x1 hash(l_orderkey) partition=2/4 <- 4 senders  on local[1]  durability=spooled`.
  On a decided exchange it follows the target. Pipelined is the default and is not printed.
- A `Choose` prints its Decision and deliveries, `Choose <~ d1, d2`, and one child per arm in label
  order, each headed by its label: `├─ [on_one] Sort ...`. A subtree shared by the arms prints
  once, marked `#A`, in the first arm.
- **Value edges.** A producer line ends with `~> f1`; a consumer line contains `<~ f3`.
  `RuntimeFilterBuild` lines also show `scope=partial`, `scope=partition(x2)` or `scope=global`.
- **Expressions** are infix: equality is `==`, boolean operators are `and`, `or` and `not`, and a
  cast prints as `cast(l_quantity as float64)`. A call to a registered function prints its
  namespace, as in `spark.pmod(spark.hash(l_orderkey), 200)`.
- **Names and sort keys.** Named expressions are `name = expr` and measures are `name = sum(x)`.
  Sort keys are `[col asc, col desc]`. A key with `nulls_first()` prints `col asc nulls_first`;
  nulls last is the default and is not printed.
- **Literals** are bare (`1998-09-02`, `"BUILDING"`, `0.05`) and print their value without their
  type: `5` may be any integer type, and the `1` in `1 - l_discount` is a `decimal(15,2)`, printed
  without trailing zeros. Nothing is converted implicitly, so the other operand, or the function's
  signature, gives the type. A boolean prints `true` or `false`, a null prints `null` whatever its
  type, and a timestamp prints as `1995-03-15T12:30:00`. A literal too long to print abbreviates
  to its type and logical size in angle brackets, as in `<binary 2MiB>` for a Bloom filter's bytes
  (the binary type is still a gap; see [Plans from other systems](../part-4/05-plans-from-other-systems.md#gaps)).

### Plans

This is Q2 (pricing summary) from [Aggregation](../part-3/02-aggregation.md), in one process with
four GPUs. The continuation lines under `Aggregate partial` hold the measures, then the schema with
its state types.

```text
Plan "q2_pricing_summary"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Exchange x2 gather order=merge[l_returnflag asc, l_linestatus asc] -> set0[1]
   └─ Sort [l_returnflag asc, l_linestatus asc]
      └─ Aggregate final keys=[l_returnflag, l_linestatus]
         └─ Exchange x1 hash(l_returnflag, l_linestatus) -> set1[4]
            └─ Aggregate partial keys=[l_returnflag, l_linestatus]
               │  measures=[sum_qty = sum(l_quantity), sum_revenue = sum(revenue),
               │            avg_price = avg(l_extendedprice), count_order = count_star()]
               │  -> (l_returnflag string, l_linestatus string, sum_qty sum_state<decimal(38,2)>,
               │      sum_revenue sum_state<decimal(38,4)>, avg_price avg_state<decimal(15,2)>,
               │      count_order count_state)
               └─ Project [l_returnflag, l_linestatus, l_quantity, l_extendedprice,
                  │        revenue = l_extendedprice * (1 - l_discount)]
                  └─ Filter l_shipdate <= 1998-09-02
                     └─ Scan lineitem [l_returnflag, l_linestatus, l_quantity, l_extendedprice,
                                       l_discount, l_shipdate]  on set1[4]  shards=files_round_robin
```

Q4 (urgent March revenue) from
[Partitioned join and runtime filters](../part-3/04-partitioned-join-and-runtime-filters.md) has
value edges, so its header has a `values:` block. It builds `f1` on the orders side, merges it
into `f2`, and applies `f2` to the lineitem scan:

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

In this excerpt, one shared scan feeds both arms of a union:

```text
Union
├─ Filter o_orderstatus == "F"
│  └─ Scan orders [o_orderkey, o_orderstatus]  on set1[4]  shards=files_round_robin  #A
└─ Filter o_orderstatus == "O"
   └─ Ref #A
```

### Open plans

A plan with ports lists them in a `ports:` header line and prints each port as a node
([Ports and bindings](../part-2/04-ports-and-bindings.md#ports)). The far side of a port is in
another plan, so a port line states its contract, never another plan's workers:

- A sink port is a root: `ExchangeSink x2 hash(o_orderkey) partitions=4 -> port`. Its mode and
  parameters print as on an `Exchange`, and `-> port` takes the place of the target. A sink that
  shares its edge with other sending plans adds its sender positions and the total:
  `senders=4..7/8` for a range, `senders=2/4` for a single position.
- A source port is a leaf: `ExchangeSource x2 hash(o_orderkey) partitions=0..3/4 <- 4 senders  on set1[4]`.
  A hash source prints the partitions it receives and the partition count: `partition=2/4` for one,
  `partitions=0..3/4` for a range, `partitions=[0, 2]/4` for a list. `<- 4 senders` is the number
  of sending workers on the edge. A broadcast or gather source prints no partitions.
- A value sink prints in the `values:` block as
  `ValueSink f1 spec=bloom(fixed 8MiB) keys=[int64] -> port`, with `senders=` as for a data sink. A
  value source defines the value it delivers,
  `f1 = ValueSource spec=bloom(fixed 8MiB) keys=[int64] merge <- 4 senders`, and applies use it as
  `<~ f1`.
- A value sink prints the port's id. The build that feeds it publishes its own value, usually
  under the same id (`~> f1` into `ValueSink f1`). When the plan also holds a value source of that
  edge, the build takes another id, as in Q7, where `~> f2` feeds `ValueSink f3` and
  `f3 = ValueSource ...` merges the shares
  ([A three-table query](../part-3/07-a-three-table-query.md#across-two-processes)).

This is Q4 across two processes. Process B scans `orders`, builds the filter and sends both:

```text
Plan "q4_orders_side"
worker sets: set0[4]
ports: x2 out, f1 out
values:
  ValueSink f1 spec=bloom(fixed 8MiB) keys=[int64] -> port
ExchangeSink x2 hash(o_orderkey) partitions=4 -> port
└─ RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partial ~> f1
   └─ Filter o_orderdate >= 1995-03-01 and o_orderdate < 1995-04-01 and o_orderpriority == "1-URGENT"
      └─ Scan orders [o_orderkey, o_orderdate, o_orderpriority]  on set0[4]  shards=files_round_robin
```

Process A scans `lineitem`, applies the merged filter, and joins with the orders it receives. The
in-plan exchange `x1` and the source port `x2` have the same hash scheme, key types, partition
count and partition-to-worker map on `set1[4]`, so the join is co-partitioned:

```text
Plan "q4_lineitem_side"
worker sets: set0[1], set1[4]
ports: x2 in, f1 in
values:
  f1 = ValueSource spec=bloom(fixed 8MiB) keys=[int64] merge <- 4 senders
Output "result" on set0[1]
└─ Exchange x3 gather -> set0[1]
   └─ Aggregate keys=[o_orderkey, o_orderdate] measures=[revenue = sum(rev)]
      └─ Project [o_orderkey, o_orderdate, rev = l_extendedprice * (1 - l_discount)]
         └─ Join inner keys=[l_orderkey == o_orderkey] build=right  mode=co_partitioned(x1, x2)
            ├─ Exchange x1 hash(l_orderkey) -> set1[4]
            │  └─ RuntimeFilterApply [l_orderkey] <~ f1  wait=up_to(20ms)
            │     └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on set1[4]  shards=files_round_robin
            └─ ExchangeSource x2 hash(o_orderkey) partitions=0..3/4 <- 4 senders  on set1[4]
```

The host chose the port ids `x2` and `f1`, so `Plan::create` numbered the in-plan exchanges `x1`
and `x3`. Each plan numbers its own sets: `set0` is the four-worker set in B and the one-worker set
in A.

### Resolved form

`report.resolved_plan()` prints with the header `Plan "<name>" (resolved)`: each decided exchange
is replaced by the alternative its Decision chose, each `Choose` by the arm it chose, and decided
partition counts print as numbers. The `values:` block lists each decision with the label it chose,
as `d1 = broadcast (resolved)`. The rest reads as in the plan as built. Q5 (one day's revenue)
from [Adaptive plans](../part-2/06-adaptive-plans.md), after `d1` chose `broadcast`:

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

`x1` became `forward` and `x2` became `broadcast`, so the join mode is `broadcast_build`.

The resolved form substitutes two more run-time choices:

- An assignment prints its map, abbreviated like a file list, in the `values:` block,
  `a1 = {0:#0, 1:#1, 2:#2, 3:#3, 4:#1, ..., 15:#3} (resolved)`, and on each exchange that uses it,
  `partitions=16 assign={0:#0, 1:#1, ..., 15:#3}`. A delivered assignment, such as
  `a2 = ValueExchange merge a1`, prints the same map.
- A `dynamic` scan becomes `shards=explicit_splits (resolved from dynamic)`. Under
  `with_shards(true)` it lists the splits each worker claimed, which `report.split_claims()` also
  returns.

### Bindings

A plan never contains GPUs (rule 4,
[Bindings: where, never what](../part-2/04-ports-and-bindings.md#bindings-where-never-what)). When
the book shows where a plan's workers run, it lists them in a `binding:` block under the plan, one
`worker -> gpu<k>` line per worker, where `k` is the GPU's index in this context. Q2 on one machine
with four GPUs, bound with `Bindings::local()` (`...` stands for the plan body):

```text
Plan "q2_pricing_summary"
worker sets: set0[1], set1[4]
...
binding:
  set0#0 -> gpu0
  set1#0 -> gpu0
  set1#1 -> gpu1
  set1#2 -> gpu2
  set1#3 -> gpu3
```

A binding block covers one plan in one process. Across processes, each plan has its own block.

### Engine pipelines

Part V also shows the engine pipelines a plan lowers to, always labelled *illustrative* because
pipelines belong to the engine and stay out of the plan. A pipeline is a bracketed list of
`UPPER_CASE` engine operators; an edge between pipelines carries its barrier kind:

```text
[GPU_SCAN, FILTER, PROJECTION, HASH_GROUP_BY] -PARTIAL-> [PARTITION]
```

This is the scan side of Q2, up to its hash exchange, as the engine lowers it. Today's engine puts
a `FULL` barrier in front of `PARTITION` instead (see
[From plan to pipelines](../part-5/01-from-plan-to-pipelines.md)).

## Mermaid diagrams

A diagram draws one box per plan, labelled with its name and worker sets. A box sits inside a
subgraph for its process when the process matters. Solid arrows are port edges that carry rows,
labelled with the edge id and partitioning. Dotted arrows are value port edges, labelled with the
value id and what it carries. Edges inside a plan do not appear; the plan's text tree shows them.

Q4 across two processes, the open plans above:

```mermaid
flowchart LR
  subgraph B["process B"]
    b1["q4_orders_side · set0[4]<br/>Scan orders → Filter → RuntimeFilterBuild"]
  end
  subgraph A["process A"]
    a1["q4_lineitem_side · set0[1], set1[4]<br/>Scan lineitem → RuntimeFilterApply → x1<br/>Join → Project → Aggregate → x3 → Output"]
  end
  b1 -->|"x2 hash(o_orderkey) 4 partitions"| a1
  b1 -.->|"f1 bloom, 4 shares merged"| a1
```

A worker map shows where one process's workers run. Each box is a process, and each process maps
only its own plan's workers to its own GPUs:

```mermaid
flowchart TB
  subgraph A["process A · q4_lineitem_side"]
    a00["set0#0 · gpu0"]
    a10["set1#0 · gpu0"]
    a11["set1#1 · gpu1"]
    a12["set1#2 · gpu2"]
    a13["set1#3 · gpu3"]
  end
  subgraph B["process B · q4_orders_side"]
    b00["set0#0 · gpu0"]
    b01["set0#1 · gpu1"]
    b02["set0#2 · gpu2"]
    b03["set0#3 · gpu3"]
  end
```

A protocol timeline: two senders gather to `set0#0`. The receiver is complete after one end of
stream from each sender, including a sender that had no rows:

```mermaid
sequenceDiagram
  participant w0 as set1#0
  participant w1 as set1#1
  participant h0 as set0#0
  w0->>h0: x2 batch
  w1->>h0: x2 EOS (sent zero rows)
  w0->>h0: x2 EOS
  Note over h0: 2 of 2 EOS, so x2 is complete
```

## Naming

[Conventions](../conventions.md#naming) has the naming rules for IR nodes, public types, engine
operators and internals, workers, worker sets and queries. The notation adds three:

- A range of workers is written `set1#0..3`, and a range of sender positions `4..7`.
- Registered items print as `namespace.name` (`kind=duckdb.native`); built-in ones print without a
  namespace. Versions are never printed; they live in the fingerprint and in port contracts.
- Message keys appear in prose only, never in a tree, written in field order:
  `(E, x1, 5, 2, 17)` is execution E, edge `x1`, sender 5, partition 2, sequence 17.
