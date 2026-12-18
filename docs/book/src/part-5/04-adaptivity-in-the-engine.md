# Adaptivity in the engine

Today's in-process hash join measures its build input before choosing how to route rows
across GPUs. In the proposed Q5 plan, an `Observe` records build bytes and a `Decide` selects
broadcast or hash distribution. Workers can still choose how to execute their local joins.
[Adaptive join](../part-3/05-adaptive-join.md)

## How the engine adapts today

The `PARTITION` operators feeding a consumer share a `partition_exchange` that coordinates their
choice of layout. [Partition exchange
implementation](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/src/op/partition/partition_exchange.hpp)

One input is the **sizing input**, for a hash join its build side. A `FULL` barrier in front of
its `PARTITION` makes the input complete before the operator runs. The operator then calls
`choose_layouts` with the measured bytes and rows, which calls the consumer's
`get_partition_strategy`. For a hash join that is `compute_hash_join_partition_strategy` in
`src/op/sirius_physical_hash_join.hpp`, which decides four things at once:

- **Broadcast or hash.** The build is a broadcast candidate when it is below a small-table
  threshold, or when it is below `max_broadcast_join_size` and the probe side is estimated to be at
  least `num_gpus * 1.25` times larger. A candidate is replicated only if it also qualifies for
  `BUILD_PROBE`.
- **Partition count.** Otherwise the "natural" count is the measured bytes divided by a
  per-partition byte target, rounded up. The GPU-count minimum applies once the input clears the
  small-table threshold.
- **Join algorithm.** `BUILD_PROBE`, which builds one resident hash table per partition, when the
  table fits and the join type allows it; otherwise `STANDARD`.
- **Placement.** Which GPU each partition runs on.

The choice is applied atomically: the join changes its mode and resizes the repositories behind
its operator ports. Until then the non-sizing inputs wait, and `partition_exchange::hint`
nominates the sizing input first.

The problem is that a decision about where rows go lives inside an operator, where the host can
neither see nor replay it.

## Where each decision goes

A decision that changes what each receiving worker gets belongs in the plan. Placement goes to the
bindings. The rest stays with the engine.

| Decided today by `compute_hash_join_partition_strategy` | Home in the explicit design |
|---|---|
| Broadcast or hash across GPUs | Exchange modes; adaptively, a `Decide` node and decided exchanges |
| Partition count across GPUs | Worker set size, `Partitions::fixed`, or `Partitions::decided_by` |
| `BUILD_PROBE` or `STANDARD` | Engine-owned: a local algorithm on one worker |
| Partition count inside one GPU, for memory | Engine-owned: local sub-partitioning |
| Placement on GPUs | The default or explicit partition map selects the worker. `Bindings::local()` selects its GPU. |

Partition count appears twice because today's count does two jobs. It **routes**: partition *p*
runs on one GPU, so the count decides which GPU sees which rows. It also **targets an average
partition size**: a merge or join task processes one whole partition, which is why the count
derives from a per-partition byte target. `MERGE_GROUP_BY` raises it further so that an average partition holds at
most 2^30 rows; a cuDF column must hold fewer than 2^31.

The explicit design separates the two. Every sender must agree on how many pieces the *exchange*
produces, so that count is in the plan. On a port the count is part of the port contract, and
Sirius checks both ends when the edge connects. How finely one worker slices its own share to fit
in memory concerns no other worker, so it stays with the engine.

So the engine does not bound a worker's share: it is whatever the plan routes there. Local
operators must handle a share larger than GPU memory
([Out-of-core local operators](06-memory.md#out-of-core-local-operators)).

## Lowering Observe and Decide

Q5 uses four workers. Each has orders and lineitem rows, but only the filtered orders count
toward the broadcast threshold. [Q5 builder and plan](../part-3/05-adaptive-join.md)

1. **`Observe bytes ~> s1`** is a tap on the orders pipeline. It counts the logical bytes that pass
   on this worker and publishes at the input's end of stream. It replaces the measurement in
   `partition_input_stats` at today's sizing `PARTITION`, but it never blocks: the build rows flow
   on to x2's router, which has no mode yet, and wait in its input repository.
2. **`s2 = ValueExchange merge s1`** sums the four per-worker counts and delivers the total to
   every worker of the four-worker set. The plan runs in one process, so this is a sum over local
   channels, as in [Runtime values in the engine](03-runtime-values-in-the-engine.md).
3. **`d1 = Decide threshold(...)`** is a pure function from `s2` to a label. Each worker evaluates
   it where `choose_layouts` runs today: when a router of a decided exchange first needs a mode.
4. **The decided exchanges** lower to routers whose mode is unset until `d1` arrives. Both wait on
   the value channel through `on_signal`, so no thread blocks. Under `broadcast`, x2's router
   becomes `partition_mode::broadcast` and x1's router becomes a forward, which inside one process
   means each probe batch stays on its logical worker. Under `partitioned`, both routers become
   `partition_mode::hash`.

Inside one worker:

```mermaid
flowchart LR
  OB["orders pipeline with Observe tap"] -->|"build rows"| R2["x2 router"]
  LI["lineitem pipeline"] -->|"probe rows wait in router input repository"| R1["x1 router"]
  OB -.->|"s1 → s2 merge"| DE["Decide d1"]
  DE -.->|"d1"| R1
  DE -.->|"d1"| R2
```

### Where the lineitem rows wait

`d1` is unknown until the orders side finishes, but the lineitem scan does not wait for it. Its
batches queue in x1's router input repository, which can spill.

Today's non-sizing inputs wait behind the sizing input the same way. In the explicit plan, the
reason for the wait is a dotted edge that anyone reading the plan can see.

### Every worker computes the same label

Within one process the `partition_exchange` resolves its layout once, under a mutex. In
the proposed Q5 plan every worker evaluates the same threshold on the same merged byte count.
`Observe` measures logical bytes so compression and spill format cannot affect the choice.
A digest on the decided exchange detects disagreement. An alternative is to evaluate the policy
once on a leader and distribute its label. [Decision agreement](../part-2/06-adaptive-plans.md#why-every-worker-picks-the-same-label)

## What the report records

The report records the label in `ExecutionReport::decisions()` and in `resolved_plan()` (see
[After the run](../part-2/06-adaptive-plans.md#after-the-run-decisions-and-the-resolved-plan)):

```cpp
SIRIUS_TRY(prepared, context.prepare(plan, Bindings::local()));
SIRIUS_TRY(result, std::move(prepared).collect());
std::cout << result.report.resolved_plan().explain();
```

```rust
let prepared = context.prepare(&plan, Bindings::local())?;
let result = prepared.collect()?;
println!("{}", result.report.resolved_plan().explain(&ExplainOptions::default()));
```

On a day with few orders, the join and its inputs in the resolved plan read:

```text
Join inner keys=[l_orderkey == o_orderkey] build=right  mode=broadcast_build
├─ Exchange x1 forward -> set1[4]
│  └─ Scan lineitem [l_orderkey, l_extendedprice, l_discount]  on set1[4]  shards=files_round_robin
└─ Exchange x2 broadcast -> set1[4]
   └─ Observe bytes ~> s1
      └─ Filter o_orderdate == 1995-03-15
         └─ Scan orders [o_orderkey, o_orderdate]  on set1[4]  shards=files_round_robin
```

Comparing two resolved plans would show whether their joins took different paths.

## Deciding the partition count

Q5's variant decides the partition count: `d2 = Decide partition_count(s2.bytes,
target=1GiB, min=4, max=64)`, used as `partitions=<~d2` on both x1 and x2. The rule is ceil(bytes /
target), clamped to the range. Today's sizing function also rounds up. It applies its GPU-count
floor only above a small-table threshold. [Partition
sizing](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/src/op/partition/partition_sizing.hpp)

Both sides must use the same Decision (V20), or matching keys would land in different partitions.
Today the shared `partition_exchange` enforces that by binding the build and probe routers to one
decision. V20 checks it inside a plan, when the plan is built.

A decided exchange never sits on a port: its Decision would have to cross plans. Across processes,
the partition count of a port is a fixed field of its contract, and Sirius checks both ends when the
edge connects. A host that wants an adaptive choice across processes measures and decides itself,
then writes the chosen exchanges into each plan.

## Lowering Choose

Today's engine has no counterpart to
[`Choose`](../part-2/06-adaptive-plans.md#choosing-between-subtrees): the pipeline graph is built
once, from one operator tree. Lowering a `Choose` reuses the pieces that decided exchanges need.
The linked section builds one for Q2 (pricing summary).

- **Every arm is built.** The pipelines, exchanges and ports of every arm exist from `prepare`, so
  first contact on a port and scheduling do not depend on the label.
- **Pipelines of a losing arm wait, then close.** They depend on the Decision's value channel, as a
  decided router does. When the label names another arm, they close their exchange streams without
  executing the unused operators. Their sink ports, if any, send end of stream with no rows, so a
  plan at the other end of the port sees an empty edge and finishes as usual.
- **Shared nodes buffer until the label arrives.** Nodes below the `Choose` that feed several arms
  run as usual, and their output waits in a spillable repository. Then the engine connects the
  chosen arm's pipelines to that repository, and the other arms' sinks send end of stream with no
  rows.
- **Nothing runs on empty input.** A losing arm is never run on zero rows to make it finish,
  because an ungrouped aggregate would turn zero rows into one.
- **Every exchange inside an arm carries the label digest**, like a decided exchange, so a worker
  that ran the wrong arm fails the execution and never mixes rows from two arms. The digest stays
  inside the plan. A port in an arm carries no label: the plan at its other end sees rows from the
  chosen arm, or end of stream from a losing one.

The `Decide` itself lowers as above, evaluated where its input is global. For Q2 that is the worker
of the one-worker set, `set0#0`, which delivers the label to the four-worker set through a
one-sender `ValueExchange`.

## What does not map one to one

The in-process join considers the probe-to-build ratio and estimated hash table size. Q5's threshold
uses only total build bytes, so it need not choose the same route. A richer policy would need a way
to name and compare both inputs. [Decision
policies](../reference/open-questions.md#11-choose-limits-and-richer-policies)

Each worker can choose a local join algorithm such as `BUILD_PROBE` after routing. Q5's
two-phase aggregate, however, must work for either distribution the join can produce.
[Distribution after an adaptive join](../part-2/06-adaptive-plans.md#the-other-cost-a-weaker-distribution)
