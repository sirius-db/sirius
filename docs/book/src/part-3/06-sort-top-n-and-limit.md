# Sort, top-N and limit

Finding ten orders, sorting all orders and stopping after any hundred orders place different
demands on the workers. A worker can discard rows outside its local top ten before a gather.
A full sort must keep all the rows. An unordered limit can stop reading as soon as it has enough.

## The shared starting point

Q6a and Q6b start from the orders placed in 1996, scanned on a four-worker set, `four`. The plans
in this chapter also use a one-worker set, `one`. Both are made with `WorkerSet::create`, and
`explain()` prints them as `set1[4]` and `set0[1]`.

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

Result<Relation> orders_in_1996(const TableSource& orders, const WorkerSet& four) {
  SIRIUS_TRY(scan, Relation::scan(orders, ScanOptions::on(four)
      .with_columns({"o_orderkey", "o_orderdate", "o_totalprice"})
      .with_shards(Shards::files_round_robin())));
  SIRIUS_TRY(date, scan.column("o_orderdate"));
  SIRIUS_TRY(jan_1_1996, Value::date32(1996, 1, 1));
  SIRIUS_TRY(jan_1_1997, Value::date32(1997, 1, 1));
  SIRIUS_TRY(from, date.ge(Expression::literal(jan_1_1996)));
  SIRIUS_TRY(until, date.lt(Expression::literal(jan_1_1997)));
  SIRIUS_TRY(in_year, from.and_(until));
  return scan.filter(in_year);
}
```
```rust
use sirius::prelude::*;

fn orders_in_1996(orders: &TableSource, four: &WorkerSet) -> Result<Relation, PlanError> {
    let scan = Relation::scan(orders, ScanOptions::on(four)
        .with_columns(&["o_orderkey", "o_orderdate", "o_totalprice"])
        .with_shards(Shards::files_round_robin()))?;
    let date = scan.column("o_orderdate")?;
    let jan_1_1996 = Value::date32(1996, 1, 1)?;
    let jan_1_1997 = Value::date32(1997, 1, 1)?;
    let from = date.ge(&Expression::literal(jan_1_1996))?;
    let until = date.lt(&Expression::literal(jan_1_1997))?;
    let in_year = from.and(&until)?;
    scan.filter(&in_year)
}
```

## Q6a: top-N

**Q6a.** The 10 most expensive orders placed in 1996: total price descending, ties broken by order
key ascending.

### The single-worker plan

```text
Plan "q6a_priciest_orders"
worker sets: local[1]
Output "result" on local[1]
└─ TopN 10 [o_totalprice desc, o_orderkey asc]
   └─ Filter o_orderdate >= 1996-01-01 and o_orderdate < 1997-01-01
      └─ Scan orders [o_orderkey, o_orderdate, o_totalprice]  on local[1]  shards=files_round_robin
```

### Building it

`TopN` keeps the top *n* rows **within each worker**: on the four-worker set, four local top-10
lists. A global top-N holds only on `single` (V14), so the rows must meet on one worker.

`TopN` composes with itself: the top 10 of four top-10 lists is the global top 10. The same node is
the local and the final step:

```cpp
  // inside a function that has orders, one and four in scope
  SIRIUS_TRY(in_1996, orders_in_1996(orders, four));
  std::vector<SortKey> priciest = {SortKey::desc("o_totalprice"), SortKey::asc("o_orderkey")};
  SIRIUS_TRY(local_top, in_1996.top_n(10, priciest));
  SIRIUS_TRY(gathered, local_top.exchange(Exchange::gather(one)));
  SIRIUS_TRY(top, gathered.top_n(10, priciest));
  SIRIUS_TRY(plan, Plan::from_root(top));
```
```rust
    // inside a function that has orders, one and four in scope
    let in_1996 = orders_in_1996(&orders, &four)?;
    let priciest = vec![SortKey::desc("o_totalprice"), SortKey::asc("o_orderkey")];
    let local_top = in_1996.top_n(10, priciest.clone())?;
    let gathered = local_top.exchange(&Exchange::gather(&one, GatherOrder::any()))?;
    let top = gathered.top_n(10, priciest)?;
    let plan = Plan::from_root(&top, "result")?;
```

### The four-worker plan

```text
Plan "q6a_priciest_orders"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ TopN 10 [o_totalprice desc, o_orderkey asc]
   └─ Exchange x1 gather -> set0[1]
      └─ TopN 10 [o_totalprice desc, o_orderkey asc]
         └─ Filter o_orderdate >= 1996-01-01 and o_orderdate < 1997-01-01
            └─ Scan orders [o_orderkey, o_orderdate, o_totalprice]  on set1[4]  shards=files_round_robin
```

At most 40 rows cross `x1`. The local `TopN` only saves traffic: without it the result is the
same, but `x1` carries every 1996 order to one worker.

The tie-break key `o_orderkey asc` makes the order total, so the local and final steps agree on the
top 10 when prices tie.

### Top-N per key

**Q6a per customer.** Each customer's most expensive order of 1996.

A per-key `TopN`
([Top-N per key](../part-1/07-aggregates-joins-and-ordering.md#top-n-per-key)) composes with
itself the same way. The final step needs all rows of a key on one worker (V14), so the exchange
hashes on the key and the final step runs on all four workers:

```cpp
  // a fresh scenario: in_1996 as above, with o_custkey among its scanned columns
  std::vector<SortKey> priciest = {SortKey::desc("o_totalprice"), SortKey::asc("o_orderkey")};
  SIRIUS_TRY(local_best, in_1996.top_n_per_key({"o_custkey"}, 1, priciest));
  SIRIUS_TRY(by_customer, local_best.exchange(Exchange::hash({"o_custkey"}, four)));
  SIRIUS_TRY(best, by_customer.top_n_per_key({"o_custkey"}, 1, priciest));
```
```rust
    // a fresh scenario: in_1996 as above, with o_custkey among its scanned columns
    let priciest = vec![SortKey::desc("o_totalprice"), SortKey::asc("o_orderkey")];
    let local_best = in_1996.top_n_per_key(&["o_custkey"], 1, priciest.clone())?;
    let by_customer = local_best.exchange(&Exchange::hash(&["o_custkey"], &four,
        Partitions::one_per_worker(), HashScheme::v1()))?;
    let best = by_customer.top_n_per_key(&["o_custkey"], 1, priciest)?;
```

```text
TopN 1 [o_totalprice desc, o_orderkey asc]  per=[o_custkey]
└─ Exchange x1 hash(o_custkey) -> set1[4]
   └─ TopN 1 [o_totalprice desc, o_orderkey asc]  per=[o_custkey]
      └─ Filter o_orderdate >= 1996-01-01 and o_orderdate < 1997-01-01
         └─ Scan orders [o_orderkey, o_custkey, o_orderdate, o_totalprice]
                        on set1[4]  shards=files_round_robin
```

At most one row per customer per worker crosses `x1`. A gather to `set0[1]` in place of the hash
exchange is also legal, because `single` meets the same rule, but then one worker holds a row for
every customer.

## Q6b: a full sort

**Q6b.** All orders placed in 1996, sorted by order date, then by total price descending.

Every 1996 order comes back, so there is no small answer to gather. Two plans do this.

### Range partitioning with boundaries

The first plan splits the key space into four ranges, sends each range to one worker, sorts there,
and reads the workers back in order. The plan estimates boundaries from a sample in three steps.

1. `Observe key_sample(...)` takes up to 1024 sort keys per worker. At the end of its input it
   publishes them with the number of rows the worker saw (`s1`, `partial`).
2. `merge_to(four)` pools the four samples into one global sample on every worker (`s2`).
3. `Boundaries::from_sample` turns the global sample into three splitters for `set1[4]` (`b1`).
   It is deterministic and reads the pooled samples in sender order, so every worker computes the
   same splitters. It weights each worker's sample by its row count (see
   [Range](../part-2/03-exchanges.md#range)).

```cpp
  SIRIUS_TRY(in_1996, orders_in_1996(orders, four));
  std::vector<SortKey> by_date = {SortKey::asc("o_orderdate"), SortKey::desc("o_totalprice")};
  SIRIUS_TRY(sample_spec, StatisticsSpec::key_sample(by_date, 1024));
  SIRIUS_TRY(observed, in_1996.observe(sample_spec));                       // ~> s1
  SIRIUS_TRY(sample, observed.statistics.merge_to(four));                // s2
  SIRIUS_TRY(boundaries, Boundaries::from_sample(sample, four));         // b1
  SIRIUS_TRY(ranged, observed.relation.exchange(Exchange::range(by_date, boundaries, four)));
  SIRIUS_TRY(sorted, ranged.sort(by_date));
  SIRIUS_TRY(gathered, sorted.exchange(Exchange::gather(one, GatherOrder::by_worker())));
  SIRIUS_TRY(plan, Plan::from_root(gathered));
```
```rust
    let in_1996 = orders_in_1996(&orders, &four)?;
    let by_date = vec![SortKey::asc("o_orderdate"), SortKey::desc("o_totalprice")];
    let sample_spec = StatisticsSpec::key_sample(by_date.clone(), 1024)?;
    let observed = in_1996.observe(sample_spec)?;                      // ~> s1
    let sample = observed.statistics.merge_to(&four)?;              // s2
    let boundaries = Boundaries::from_sample(&sample, &four)?;      // b1
    let ranged = observed.relation.exchange(&Exchange::range(by_date.clone(), &boundaries, &four))?;
    let sorted = ranged.sort(by_date)?;
    let gathered = sorted.exchange(&Exchange::gather(&one, GatherOrder::by_worker()))?;
    let plan = Plan::from_root(&gathered, "result")?;
```

```text
Plan "q6b_orders_sorted"
worker sets: set0[1], set1[4]
values:
  s2 = ValueExchange merge s1 -> set1[4]
  b1 = ComputeBoundaries s2 -> set1[4]
Output "result" on set0[1]
└─ Exchange x2 gather order=by_worker -> set0[1]
   └─ Sort [o_orderdate asc, o_totalprice desc]
      └─ Exchange x1 range([o_orderdate asc, o_totalprice desc]) <~ b1 -> set1[4]
         └─ Observe key_sample([o_orderdate asc, o_totalprice desc], 1024/worker) ~> s1
            └─ Filter o_orderdate >= 1996-01-01 and o_orderdate < 1997-01-01
               └─ Scan orders [o_orderkey, o_orderdate, o_totalprice]  on set1[4]  shards=files_round_robin
```

After `x1`, worker *i* holds exactly the rows of interval *i*, so the output of `x1` is `ranged`.
`Sort` then orders each worker's rows. It gives global order only on `single`, or on `ranged` input
followed by a [gather](../part-2/03-exchanges.md#gather) with `order=by_worker`.

`x2` is that gather. It delivers all of `set1#0`'s rows, then all of `set1#1`'s, and so on, so the
result arrives in global order with no merge on `set0#0`.

The boundaries depend on a sample of the same rows they route. Each worker must finish sampling
its qualifying orders before `x1` can route a single row. Until then, its rows sit in a spillable
queue. Equal keys always go to the same interval, so even a representative sample can yield an
uneven split.

If no order qualifies anywhere, there are no sampled keys. How `ComputeBoundaries` finishes on
empty input is still unspecified (see [Range](../part-2/03-exchanges.md#range)).

`set1#2` receives partition 2 of `x1` from all four senders. Partition 2 is the third interval
in sort order: from the second splitter up to, but not including, the third. A key equal to a
splitter goes to the higher partition on every sender, so equal keys land on one worker.

### Alternative: sort locally, merge on one worker

The second plan has no boundaries. Each worker sorts what it scanned, and `set0#0` merges four
sorted streams:

```text
Plan "q6b_orders_sorted_merge"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Exchange x1 gather order=merge[o_orderdate asc, o_totalprice desc] -> set0[1]
   └─ Sort [o_orderdate asc, o_totalprice desc]
      └─ Filter o_orderdate >= 1996-01-01 and o_orderdate < 1997-01-01
         └─ Scan orders [o_orderkey, o_orderdate, o_totalprice]  on set1[4]  shards=files_round_robin
```

`gather order=merge[...]` requires input sorted on its keys (V14) and does a k-way merge on the
receiving worker.

| | Range + `by_worker` | Local sort + `merge` |
|---|---|---|
| Runtime values | key sample, merge, boundaries | none |
| Rows crossing workers | most rows twice (`x1`, then `x2`) | each row once |
| Before the first ordered output | wait for global boundaries, repartition and sort | each local sort must produce a row or end of stream before the merge can choose the first row |
| Work on `set0#0` | concatenate in worker order | k-way merge of every row |
| Skew risk | repeated keys or an unrepresentative sample can overload one range | uneven file sizes or selectivity can overload one local sort |
| Best when | the sorted result stays on `set1[4]`, or `set0#0` would be the bottleneck | the result is gathered anyway |

To keep the sorted data distributed, end the range variant at an `Output` on the four-worker set,
with no gather. Reader *i* receives interval *i*, sorted, so reading the readers in worker order
gives the global order.

## Q6c: limit and early termination

**Q6c.** Any 100 orders with status "F".

Without an order, `Limit` keeps whichever rows arrive first, so the result may differ from run to
run. The plan has the same shape as top-N: a local `Limit`, a gather and a final `Limit`.

```cpp
  SIRIUS_TRY(scan, Relation::scan(orders, ScanOptions::on(four)
      .with_columns({"o_orderkey", "o_orderstatus", "o_totalprice"})
      .with_shards(Shards::files_round_robin())));
  SIRIUS_TRY(status, scan.column("o_orderstatus"));
  SIRIUS_TRY(finished, status.eq(Expression::literal(Value::string("F"))));
  SIRIUS_TRY(done, scan.filter(finished));
  SIRIUS_TRY(local_any, done.limit(100));
  SIRIUS_TRY(gathered, local_any.exchange(Exchange::gather(one)));
  SIRIUS_TRY(any_100, gathered.limit(100));
  SIRIUS_TRY(plan, Plan::from_root(any_100));
```
```rust
    let scan = Relation::scan(&orders, ScanOptions::on(&four)
        .with_columns(&["o_orderkey", "o_orderstatus", "o_totalprice"])
        .with_shards(Shards::files_round_robin()))?;
    let status = scan.column("o_orderstatus")?;
    let finished = status.eq(&Expression::literal(Value::string("F")))?;
    let done = scan.filter(&finished)?;
    let local_any = done.limit(100, 0)?;
    let gathered = local_any.exchange(&Exchange::gather(&one, GatherOrder::any()))?;
    let any_100 = gathered.limit(100, 0)?;
    let plan = Plan::from_root(&any_100, "result")?;
```

```text
Plan "q6c_any_finished_orders"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Limit 100
   └─ Exchange x1 gather -> set0[1]
      └─ Limit 100
         └─ Filter o_orderstatus == "F"
            └─ Scan orders [o_orderkey, o_orderstatus, o_totalprice]  on set1[4]  shards=files_round_robin
```

### How the plan stops work

A `Limit` that has its rows **closes** its input (see [Exchanges](../part-2/03-exchanges.md)). Here
that happens twice:

- **Within a worker.** The local `Limit 100` on `set1#0` closes its scan once it has 100 rows.
  The scan stops reading files, and `set1#0` sends end of stream on `x1`.
- **Across workers.** The final `Limit 100` on `set0#0` closes `x1` once it has 100 rows. Close
  travels upstream to every sender. Each sender drops further batches, still sends its end of
  stream, and stops early because its only receiver has closed.

```mermaid
sequenceDiagram
  participant C0 as set1#0
  participant C1 as set1#1
  participant H as set0#0
  C1->>H: x1 batches (60 rows)
  C0->>H: x1 batches (100 rows)
  Note over C0: local Limit satisfied, scan closed
  C0->>H: x1 end of stream
  Note over H: final Limit has 100 rows
  H-->>C1: close x1
  Note over C1: drops remaining batches, scan stops
  C1->>H: x1 end of stream
```

No counter is shared between workers. In `report.workers()`, the workers of `set1[4]` whose
receiver closed `x1` end with the outcome `closed`, and `report.exchanges()` shows how few rows
each of them sent on `x1`. A closed worker ends normally, and the execution succeeds (see
[How an execution ends](../part-5/07-failure-cancellation-and-recovery.md#how-an-execution-ends)).

An `offset` is legal only on `single`: "skip the first 20" means nothing per worker. To skip 20 and
keep 100, cap each worker at 120 locally, then apply `limit(100, 20)` on `set0#0`.

## Running it

Each plan runs in one process. `context.prepare(plan, Bindings::local())` places the four workers
of `set1[4]` on this context's four GPUs and `set0#0` on the first. `x1` in Q6a and Q6c moves rows
from four GPUs to the GPU of `set0#0`. In Q6b, `x1` repartitions the rows between the four GPUs,
and `s1 -> s2` merges four samples in one process.

## Across two processes

Across processes, the host writes one plan per process, and the gather becomes a port. For Q6a,
each process's plan keeps its local top 10 and ends at a gather sink port; the plan with the
`Output` receives every sender's candidates at its gather source port and keeps the final top 10.
Q6c has the same shape, and early termination works across the port: the final `Limit` closes its
source port, the close reaches every sending plan, and each sender stops and sends end of stream
([Edge lifetime](../part-2/04-ports-and-bindings.md#edge-lifetime)). Q6b uses the local-sort
variant. A range exchange may not sit on a port, because its boundaries are runtime values that
would have to cross plans. Each process sorts its own rows, and a gather port with
`GatherOrder::merge(...)` merges the sorted streams in the plan with the `Output`. A host that
wants range partitioning across processes computes the boundaries itself, for example from a
sample it takes first, and writes them into each plan.

## What the engine does

Upstream uses these operator sequences within one process. Its distributed rewrite also gathers
rank-local top-N candidates to rank 0 and derives range boundaries from samples gathered across
ranks. [Upstream distributed rewrite](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/distributed-sirius.md#the-plan-rewrite)

| Engine operators today | Plan nodes | What changes |
|---|---|---|
| `TOP_N` per partition, then `MERGE_TOP_N` | local `TopN`, gather, final `TopN` | the merge step is a gather and a second `TopN` |
| `HASH_GROUP_BY` that picks one row per group, `PARTITION`, `MERGE_GROUP_BY` | local per-key `TopN`, hash exchange, final per-key `TopN` | today only one arbitrary row per group, which is n = 1 with an empty order |
| `ORDER_BY`, `SORT_SAMPLE`, `SORT_PARTITION`, `MERGE_SORT` | `Observe key_sample`, `ValueExchange`, `b1`, range exchange, `Sort`, `gather order=by_worker` | a direct pointer becomes the `b1` edge |
| `UNORDERED_STREAMING_LIMIT` or `STREAMING_LIMIT` | local `Limit`, gather, final `Limit`, the close protocol | across processes, the local and final `Limit` sit in different plans, joined by a gather port |

`MERGE_SORT` output is read in range order, whatever order the merge tasks finish in. In the plan,
that is `gather order=by_worker`. How the sort itself runs (sorted runs, then a merge) stays
engine-owned.

Both limit operators work only inside one process. `UNORDERED_STREAMING_LIMIT` streams input known
to carry no order, and `STREAMING_LIMIT` waits for the complete input of anything else. The `Limit`
node has the same two contracts: it streams when its input carries no order and is a full barrier
when sorted batches can arrive out of sequence.
