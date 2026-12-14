# Runtime filters

Suppose a join needs only the line items for urgent March orders. As the build side reads the
orders, it collects their keys. If a Bloom filter built from those keys reaches the lineitem scan
in time, the scan can discard many rows before the shuffle. A possible match still goes to the
join. Two things determine whether this is safe: which orders the filter covers, and whether the
join may discard an unmatched line item.

## Data edges and value edges

A **data edge** carries batches with a schema, followed by an end of stream from each sender. A
**value edge** carries *one small runtime value per producing worker*, of one of five kinds:

| Kind | Produced by | Used for | Optional or required |
|---|---|---|---|
| `Filter` | `RuntimeFilterBuild` | dropping rows that cannot match | optional |
| `Statistics` | `Observe` | row counts, byte counts, key samples, partition histograms | required |
| `Boundaries` | `ComputeBoundaries` | splitters for a `range` exchange | required |
| `Decision` | `Decide` | choosing an exchange mode or partition count | required |
| `Assignment` | `AssignPartitions` | mapping partitions to workers ([Running at scale](../part-5/08-running-at-scale.md#skew-more-partitions-than-workers)) | required |

A **filter is optional**. It drops only rows whose key is *definitely absent* from the build (no
false negatives). Rows pass through until a complete filter arrives. A late filter can prune
later batches. If the filter is skipped or fails, the scan continues unfiltered.

The other four kinds are **required**: a range exchange cannot route a row without its boundaries.
A consumer waits for a required value, and if the value fails, the execution fails with
`execution`. The [next chapter](06-adaptive-plans.md) uses statistics and decisions.

Value edges run inside a plan, between the workers of one process. A filter can also cross to
another plan, through a value port ([Filters across plans](#filters-across-plans)). The other four
kinds stay inside the plan that makes them.

In the text notation, a producer line ends with `~> f1` and a consumer line contains `<~ f2`. In
Mermaid, value port edges between plans are dotted. `explain()` shows every runtime value.

## Building and applying a filter

Take Q4 (urgent March revenue) from [Everything in the
plan](01-everything-in-the-plan.md#the-questions-a-single-worker-plan-leaves-open). Few orders
qualify, so most `lineitem` rows find no partner in the join. A runtime filter on the order key
drops them early.

Build a filter from a relation and a list of key columns. Keys are column names, so project a
computed key first. `build_runtime_filter` returns the relation, which passes every
row through unchanged, and the filter handle.

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

Result<Relation> urgent_join(const Relation& lineitem, const Relation& urgent,
                             const WorkerSet& four) {
  SIRIUS_TRY(geometry, BloomGeometry::fixed(8 << 20));
  SIRIUS_TRY(built, urgent.build_runtime_filter({"o_orderkey"},
                                                RuntimeFilterSpec::bloom(geometry)));
  // built.relation: the same rows as `urgent`; built.filter: the value it publishes
  bool partial = built.filter.scope().kind == ValueScope::Kind::partial;   // true
```
```rust
use sirius::prelude::*;
use std::time::Duration;

fn urgent_join(lineitem: &Relation, urgent: &Relation, four: &WorkerSet)
    -> Result<Relation, PlanError> {
    let geometry = BloomGeometry::fixed(8 << 20)?;
    let built = urgent.build_runtime_filter(&["o_orderkey"],
                                            RuntimeFilterSpec::bloom(geometry))?;
    // built.relation: the same rows as `urgent`; built.filter: the value it publishes
    let partial = built.filter.scope() == ValueScope::Partial; // true
```

Continue from `built.relation`. The `RuntimeFilterBuild` node sits on the data
path and publishes its filter once it has seen its complete input on its worker. Continuing from
`urgent` is legal, but `urgent` is then a
[shared node](../reference/extension-points.md#shared-subplans) with two consumers, the build and
the exchange, and the engine buffers or recomputes it for both.

The filter's scope is `partial` (see the next section). Merge it, apply it to the lineitem side,
and join:

```cpp
  SIRIUS_TRY(f2, built.filter.merge_to(four));
  SIRIUS_TRY(probe, lineitem.apply_runtime_filter(f2, {"l_orderkey"}, WaitPolicy::never()));
  SIRIUS_TRY(left, probe.exchange(Exchange::hash({"l_orderkey"}, four)));
  SIRIUS_TRY(right, built.relation.exchange(Exchange::hash({"o_orderkey"}, four)));
  SIRIUS_TRY(on, JoinOn::keys({{"l_orderkey", "o_orderkey"}}));
  return left.join(right, JoinType::inner, std::move(on), JoinOptions::defaults());
}
```
```rust
    let f2 = built.filter.merge_to(four)?;
    let probe = lineitem.apply_runtime_filter(&f2, &["l_orderkey"], WaitPolicy::never())?;
    let left = probe.exchange(&Exchange::hash(&["l_orderkey"], four,
                                              Partitions::one_per_worker(), HashScheme::v1()))?;
    let right = built.relation.exchange(&Exchange::hash(&["o_orderkey"], four,
                                                        Partitions::one_per_worker(), HashScheme::v1()))?;
    let on = JoinOn::keys(&[("l_orderkey", "o_orderkey")])?;
    left.join(&right, JoinType::Inner, on, JoinOptions::default())
}
```

Add the projection, the aggregate and the gather to a one-worker set (Part III builds them step by
step), and `explain()` prints the canonical Q4 plan:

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

`RuntimeFilterBuild ~> f1` produces one partial filter on each worker of `set1[4]`. The `values:`
block says `f2` is their merge, delivered to every worker of `set1[4]`. `RuntimeFilterApply <~ f2`
sits *below* `x1`, so rows the Bloom filter rules out after it arrives can skip the shuffle. Inside
the plan, the filter travels from the orders side to the lineitem scan: the orders rows go to the
join through `x2`, and their keys reach the scan through `f2`.

## Scope: which rows does a filter know about?

A filter may rule out a probe key only if it covers every build row that could match that key.
Every filter therefore carries a **scope**: the slice of the key space it covers. The builder
derives the scope from the distribution of the relation you build on. You never set it.

| Scope | Built on | Knows | Safe to apply |
|---|---|---|---|
| `global` | a `replicated` relation, or any relation on a size-1 set | every build key | anywhere on the probe-side lineage of its join (V18) |
| `partition(xK)` | a relation `hashed` by exchange `xK` on exactly the filter keys | every build key in this worker's partition of `xK` | only on the same worker, to rows hashed like `xK` |
| `partial` | anything else, typically `arbitrary` rows | only the keys this worker happened to see | nowhere, until merged |

In Q4 the filter is built on the orders scan, before `x2`. Those rows are `arbitrary`: an order
sits on whichever worker read its file, so each worker's filter is `partial`. If `set1#1`
applied its partial filter to its lineitem rows, it would drop rows whose matching order is on
`set1#3`. V16 forbids applying a `partial` filter. Merge it first.

### Merging to global

`merge_to(set)` inserts a `ValueExchange` node in mode `merge`. Every receiver in the target set
gets the merge of every sender's share, combined with the merge rule of the filter's kind. The
result knows every build key, so it is `global`. Like a data exchange, a value edge between sets
or workers is a node in the plan (rule 1, and V12 in [Validation](07-validation.md)).

Bitwise OR of equal-sized Bloom filters gives the same result in any order (V13). The engine
chooses how to combine the shares ([The logical edge and its physical
shape](01-everything-in-the-plan.md#the-logical-edge-and-its-physical-shape)).

`merge_to` works from any scope. Merging `partition(xK)` filters gives a global filter, since the
partitions together hold the whole build. Merging a filter that is already global, such as one
built on a one-worker set, delivers that one value to every worker of the target set.

A merged filter is `published` only if every partial was. If any worker skips its part, the merged
filter is skipped and the probe side runs unfiltered.

### Partition scope: no merge needed

A filter is also safe without a value exchange if you build it *after* the hash exchange on the
build side and apply it *after* the matching hash exchange on the probe side:

```cpp
SIRIUS_TRY(right_hashed, urgent.exchange(Exchange::hash({"o_orderkey"}, four)));
SIRIUS_TRY(built_after, right_hashed.build_runtime_filter({"o_orderkey"},
                                                          RuntimeFilterSpec::bloom(geometry)));
// built_after.filter.scope(): partition(x2)
SIRIUS_TRY(left_hashed, lineitem.exchange(Exchange::hash({"l_orderkey"}, four)));
SIRIUS_TRY(probe_after, left_hashed.apply_runtime_filter(built_after.filter, {"l_orderkey"}));
```
```rust
let right_hashed = urgent.exchange(&Exchange::hash(&["o_orderkey"], four,
                                                   Partitions::one_per_worker(), HashScheme::v1()))?;
let built_after = right_hashed.build_runtime_filter(&["o_orderkey"],
                                                    RuntimeFilterSpec::bloom(geometry))?;
// built_after.filter.scope(): ValueScope::Partition(x2)
let left_hashed = lineitem.exchange(&Exchange::hash(&["l_orderkey"], four,
                                                    Partitions::one_per_worker(), HashScheme::v1()))?;
let probe_after = left_hashed.apply_runtime_filter(&built_after.filter, &["l_orderkey"],
                                                   WaitPolicy::never())?;
```

`x1` and `x2` are co-partitioned (same hash scheme, key types, partition count and set). After
`x2`, `set1#2` holds every urgent March order whose key hashes to partition 2. After `x1`, it
holds every lineitem row whose key hashes to partition 2. The filter built on `set1#2` therefore
knows every key a lineitem row on `set1#2` could match. It is complete *for that
worker* and needs no merge:

```text
Join inner keys=[l_orderkey == o_orderkey] build=right  mode=co_partitioned(x1, x2)
├─ RuntimeFilterApply [l_orderkey] <~ f1  wait=never
│  └─ Exchange x1 hash(l_orderkey) -> set1[4]
│     └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on set1[4]  shards=files_round_robin
└─ RuntimeFilterBuild keys=[o_orderkey] spec=bloom(fixed 8MiB)  scope=partition(x2) ~> f1
   └─ Exchange x2 hash(o_orderkey) -> set1[4]
      └─ Filter ...
```

The lineitem rows have already crossed `x1` when the filter sees them, so a partition-scope filter
saves join work only.

V17: a `partition(xK)` filter is applied only on the same set and the same worker, to a relation
hashed with `xK`'s signature on the corresponding columns. *Below* `x1` the rows are not yet hashed
like `x2`, so the validator rejects an apply there:

```text
invalid_plan: V17: runtime filter f1 has scope partition(x2), so it can only be applied on the
  same worker to rows hashed like x2; RuntimeFilterApply [l_orderkey] reads arbitrary(set1[4])
  rows from Scan lineitem. Apply it above Exchange x1, or merge it to set1[4] with merge_to.
  at: RuntimeFilterApply [l_orderkey]
```

## Where a filter may be applied

Scope (V16, V17) says whether the filter knows all the relevant keys. V18 says whether dropping a
non-matching row is harmless. A filter is applied only on the probe-side lineage of the join whose
build feeds it. On the way from the apply to the join, the rows may pass only key-preserving nodes
(`Filter`, a `Project` that passes the filtered keys through unchanged, or an `Exchange` of any
mode), and the join type must discard non-matching probe rows. A filter with a key from a
null-safe pair of that join has `NullKeys::pass`.

An inner join discards unmatched probe rows. A left outer join that probes its left input keeps
those rows, padded with nulls. Applying the same filter would delete them. Likewise, pushing a
filter below a `Limit` can change which rows survive the limit. [Upstream example](https://github.com/sirius-db/sirius/issues/1123)

A filter never stores a null key. By default an apply drops every row with a null in a filter key,
because under a plain key pair such a row matches nothing. Under a
[null-safe pair](../part-1/07-aggregates-joins-and-ordering.md#null-safe-keys) a null key can
match, so the filter must pass those rows on to the join. Say so on the spec:

```cpp
// a fresh scenario
SIRIUS_TRY(geometry, BloomGeometry::fixed(8 << 20));
RuntimeFilterSpec keeps_nulls = RuntimeFilterSpec::bloom(geometry).with_null_keys(NullKeys::pass);
```
```rust
// a fresh scenario
let geometry = BloomGeometry::fixed(8 << 20)?;
let keeps_nulls = RuntimeFilterSpec::bloom(geometry).with_null_keys(NullKeys::Pass);
```

The build then prints `spec=bloom(fixed 8MiB) nulls=pass`. Passing a row is always safe, so `pass`
is legal on any filter. The null rule is part of the spec, so every apply of the filter follows
it, wherever it sits in the plan.

## Filter specs and geometry agreement

A `RuntimeFilterSpec` names one of three kinds, or a chain:

| Spec | What it is | Merge rule |
|---|---|---|
| `bloom(geometry)` | a Bloom filter; may report false positives, never false negatives | bitwise OR |
| `in_list(max_values)` | the exact set of keys, up to `max_values` | union |
| `min_max()` | the smallest and largest key | min of mins, max of maxes |
| `a.or_else(b)` | use `a`; if it overflows, degrade to `b` | the merged value degrades if any share does |

Partials merge only if every worker built its partial the same way: two Bloom filters can be ORed
only if they have the same number of bits, the same hash and the same key domain. This is
**geometry agreement**, and V13 enforces it for every merged filter. V13 also requires the partials
to share the null rule, which `merge_to` guarantees because every share comes from one build node.

The plan states the geometry in one of two ways:

- `BloomGeometry::fixed(bytes)` fixes the size in the plan. Every worker knows it before it inserts
  a key, but the false-positive rate is high when the build is much larger than expected.
- `BloomGeometry::sized_by(global_rows, bits_per_key, max_bytes)` sizes the filter from a *global*
  row count, so every worker computes the same size. The count is itself a runtime value: observe
  it and merge it first.

```cpp
SIRIUS_TRY(observed, urgent.observe(StatisticsSpec::rows()));
SIRIUS_TRY(rows, observed.statistics.merge_to(four));
SIRIUS_TRY(sized, BloomGeometry::sized_by(rows, 16, 64 << 20));
SIRIUS_TRY(built_sized, observed.relation.build_runtime_filter({"o_orderkey"},
                                                               RuntimeFilterSpec::bloom(sized)));
```
```rust
let observed = urgent.observe(StatisticsSpec::rows())?;
let rows = observed.statistics.merge_to(four)?;
let sized = BloomGeometry::sized_by(&rows, 16, 64 << 20)?;
let built_sized = observed.relation.build_runtime_filter(&["o_orderkey"],
                                                         RuntimeFilterSpec::bloom(sized))?;
```

`sized_by` costs one extra round of value exchange before any filter can publish. It works only
inside one plan, because the row count it reads is a statistic. Which to prefer is
[open question 7](../reference/open-questions.md#7-bloom-geometry-and-kinds).

Kinds follow the same rule. For a filter merged across workers, the plan fixes the kind chain, so
all workers agree before they build. `in_list(1 << 16).or_else(min_max())` degrades
deterministically: the merged filter uses min-max if a local list or their union exceeds the cap.
The fallback must cover all keys already seen, including those a different worker stored in its
list.

For a filter that never leaves one worker (`global` from a replicated input, or
`partition`-scoped), the engine may choose among the kinds the spec allows, per worker.

## Waiting, or not

A filter races the rows it filters: in Q4, the lineitem scan starts before `f2` is built on every
worker and merged. `WaitPolicy` controls only the initial wait:

- `WaitPolicy::never()` (the default) takes a snapshot of the filter at each checkpoint. Rows that
  arrive before the filter pass unfiltered. Later rows are filtered. The scan never stalls.
- `WaitPolicy::up_to(limit)` holds the apply's input for up to `limit`, then continues with
  whatever state the filter has. If the filter has not arrived, rows pass unfiltered and nothing
  fails. A complete filter that arrives later can still prune rows at subsequent checkpoints
  while consumers are active.

```cpp
SIRIUS_TRY(probe_waiting, lineitem.apply_runtime_filter(f2, {"l_orderkey"},
                                                        WaitPolicy::up_to(std::chrono::milliseconds{20})));
```
```rust
let probe_waiting = lineitem.apply_runtime_filter(&f2, &["l_orderkey"],
                                                  WaitPolicy::up_to(Duration::from_millis(20)))?;
```

The policy changes how much work the filter saves, never the result. A short wait pays off when the
build side is small and fast and the probe side is huge. Use `never` when you cannot predict which
side finishes first. The apply line prints the policy (`wait=never`, `wait=up_to(20ms)`).

## How a filter ends

Each worker that produces a value finishes exactly once, in one of four states. For a filter:

- **published**: the filter is ready and applies from then on.
- **skipped**: the producer chose not to publish. For example, the build exceeded what the spec can
  represent, or its worker stopped early because its output was closed, so it saw only part of its
  input ([Close and end of
  stream](../part-5/07-failure-cancellation-and-recovery.md#close-and-end-of-stream)). The
  filter behaves as absent.
- **failed**: the build went wrong. If only the optional filter fails, the engine skips it. A
  failure to read rows the join requires still fails the query.
- **cancelled**: the execution was cancelled.

An empty build has no matching key. An empty filter can reject every non-null probe key.
With `NullKeys::pass`, null probe keys still reach the join.

After the run, `report.values()` lists one `ValueReport` per runtime value: its outcome, the kind
used, its size in bytes, the rows it pruned on each worker, and when it arrived. Use it to check
whether a filter saved work and whether a `WaitPolicy::up_to` paid off.

## Filters across plans

A plan runs in one process. When Q4's orders side runs in another process, its filter reaches the
lineitem scan through a **value port** ([Ports and bindings](04-ports-and-bindings.md#value-ports)).
The plan that builds the filter sends each worker's share through a **value sink**. The plan that
applies it receives the shares through a **value source**, which merges them into one filter.

Process B scans `orders`, builds the filter and sends it on `f1`, next to the urgent orders on the
data port `x2`:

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

Process A receives the four shares on `f1`, applies the merged filter to its `lineitem` scan and
joins with the orders it receives on `x2`:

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

Both ends derive direction-specific contracts from a shared `ValuePortSpec`: the filter kind with
its geometry, the key types and the total sender count. `edge.sink(0)` creates a
`ValueSinkContract` for a sender range starting at position 0. `edge.source()` creates a
`ValueSourceContract` for all senders. The merge rule follows from the kind. In process B,
`urgent` is the filtered orders on the four-worker set:

```cpp
SIRIUS_TRY(f1, ValueId::create(1));
SIRIUS_TRY(geometry, BloomGeometry::fixed(8 << 20));
auto spec = RuntimeFilterSpec::bloom(geometry);
SIRIUS_TRY(edge, ValuePortSpec::create(spec, {DataType::int64()}, 4));
SIRIUS_TRY(f1_out, edge.sink(0));
SIRIUS_TRY(built, urgent.build_runtime_filter({"o_orderkey"}, spec));
SIRIUS_TRY(f1_sink, built.filter.value_sink(f1, f1_out));   // a terminal of q4_orders_side
```
```rust
let f1 = ValueId::try_new(1)?;
let geometry = BloomGeometry::fixed(8 << 20)?;
let spec = RuntimeFilterSpec::bloom(geometry);
let edge = ValuePortSpec::try_new(&spec, vec![DataType::int64()], 4)?;
let f1_out = edge.sink(0)?;
let built = urgent.build_runtime_filter(&["o_orderkey"], spec.clone())?;
let f1_sink = built.filter.value_sink(f1, &f1_out)?; // a terminal of q4_orders_side
```

In process A, using the same edge spec:

```cpp
SIRIUS_TRY(edge, ValuePortSpec::create(spec, {DataType::int64()}, 4));
auto f1_in = edge.source();
SIRIUS_TRY(filter, RuntimeFilter::value_source(f1, f1_in));
SIRIUS_TRY(probe, lineitem.apply_runtime_filter(filter, {"l_orderkey"},
                                                WaitPolicy::up_to(std::chrono::milliseconds{20})));
```
```rust
let edge = ValuePortSpec::try_new(&spec, vec![DataType::int64()], 4)?;
let f1_in = edge.source();
let filter = RuntimeFilter::value_source(f1, &f1_in)?;
let probe = lineitem.apply_runtime_filter(&filter, &["l_orderkey"],
                                          WaitPolicy::up_to(Duration::from_millis(20)))?;
```

The rules of this chapter carry over, split between the two plans:

- **Scope.** Each share is `partial`. The value source merges one share from every sender, so the
  filter it delivers is `global`, and every worker of process A's plan gets the same one.
- **Geometry and kinds.** The spec is in the contract, so every sender builds the same geometry and
  kind chain before it sees a key. A Bloom filter that crosses plans uses `BloomGeometry::fixed`:
  `sized_by` would need a global row count, and statistics do not cross plans.
- **Where it applies (V18).** Each plan checks its own half. Process B's plan checks that the build
  sits on the lineage of a sink port, with only key-preserving nodes between them, as it does
  below `x2`. Process A's plan checks that the apply sits on the probe-side lineage of a join that
  discards unmatched probe rows, with the null rule its key pair needs. The host pairs the halves:
  the filter it connects to `f1` must come from the rows it connects to `x2`. Whether the contract
  should name that data edge, so that first contact can check the pairing, is
  [open](../reference/open-questions.md#9-open-plan-composition).
- **Agreement.** At first contact the two ends compare their contracts. A different kind,
  geometry, key type or sender count fails both ends with `binding_mismatch`, before any share
  crosses.

**A filter that crosses plans stays optional.** The source publishes a merged filter only after
all sender positions supply complete shares. A known unavailable share skips the filter. If a
share is missing, execution continues and the source skips when its last consumer finishes.
Missing shares never hold execution open. A late complete set of shares remains usable while
consumers are active. `WaitPolicy` controls only the apply's initial wait, and value ports have no
first-contact deadline. `report.values()` records a skipped filter.

Contract disagreement on contact still fails both ends with `binding_mismatch`. Fatal worker or
data failures fail the execution through their own error paths. Optional filter completion does
not suppress those failures.

Only filters cross plans. Statistics, boundaries, decisions and assignments stay inside the plan
that makes them. A host that needs one of them across processes computes it itself and writes it
into each plan.

## Runtime filters today

The single-process engine calls runtime filters *dynamic filters*. A hash
join publishes Bloom, in-list and (optionally) min-max filters for its probe side. Consumers apply
them at scans or at filter operators in the probe subtree. They take a snapshot at each checkpoint
and never wait, which is `WaitPolicy::never()`.

On a multi-GPU machine, each GPU can build a partial Bloom filter. The partials are ORed on one GPU
and copied to the others. Every partial uses one shared geometry, sized from a build row count
known before any key is inserted. The proposal moves that agreement into the plan.

A top-N also publishes the current bound of its leading sort key into a filter object the host
supplies, and tightens it as better rows arrive. It publishes only once it holds limit plus offset
rows, only for a sort that puts nulls last, and never a null bound. With several sort keys the
bound is inclusive, so rows that tie on the leading key stay in. The
bound is a refinable value, which the Plan IR lists as
[additive later](../reference/extension-points.md#additive-later).

A local planner pass connects the join to eligible probe scans through a shared filter object.
In distributed mode, the publisher can all-gather compatible Bloom filters across ranks and OR
the shares. If a rank cannot supply a usable share, the key's filter is skipped. In the proposal,
the merge between one process's GPUs is a `ValueExchange` in the plan, and the merge across ranks
goes through value ports: each rank's plan sends its shares through a value sink and merges the
shares of every rank through a value source. The source publishes only a complete merge. It skips
on a known unavailable share or when its last consumer finishes, so missing shares never hold
execution open.
[Upstream cross-rank filter protocol](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/distributed-sirius.md#dynamic-filters-across-ranks)
