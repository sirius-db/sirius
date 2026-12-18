# Running at scale

At 1,000 GPUs, a query runs as 125 plans, one per eight-GPU process, joined by ports. One
all-to-all port edge then has a million logical streams. Does it need a million network
connections? Could an idle GPU help a worker with a large partition? Those questions have different
answers. The engine can pool streams without changing the plans. Moving a partition to another
worker changes the partitions that both sides of a join must use.

## Three hosts, three scales

| Proposed integration | Who places work | Where the costs fall |
|---|---|---|
| Embedded DuckDB | The extension builds one plan for its process. | The process shares memory and I/O resources across its GPUs. |
| Distributed Sirius | Its coordinator writes one plan per process, joined by ports. | The coordinator plans once. Each process checks the contracts of the edges it connects. |
| StarRocks or another coordinator | The scheduler gives each fragment instance a plan with ports. | The coordinator handles placement and tracks failures. Each plan checks the edges it connects. |

Every scale uses the same form: one plan per process, with ports where the query crosses
processes. Where adding processes pays off is a measurement question. The merged distributed SQL
engine runs one process per GPU. Its upstream guide documents single-host testing. A separate
four-host experiment on a development branch used 16 GPUs. Doubling from 8 to 16 helped scan-heavy
TPC-H Q1 and Q6, while warm Q3, Q5 and Q9 slowed. Those results describe the tested software and
network. [Merged execution path](https://github.com/sirius-db/sirius/pull/2337) · [Four-host
measurements](https://github.com/sirius-db/sirius/issues/2465)

## What grows with the worker count

Consider 1,000 GPUs on 125 machines, eight GPUs and one hypothetical engine process per machine.
Each process runs a plan over its eight GPUs, on a set of eight workers, and the plans meet at
ports. These are cost estimates for the proposed model. Today's distributed SQL engine runs one
process per GPU.

| Item | Count in this example | Possible reduction |
|---|---|---|
| Streams of one all-to-all port edge | 1,000 sender positions × 1,000 partitions, including self-delivery | Pool the 64 logical streams between a pair of processes on one connection. |
| One broadcast batch | 125 receiving ports, each delivering to 8 workers | Send one copy to each receiving process; its plan fans it out to its GPUs. |
| One 8 MiB Bloom filter across all plans | 125,000 shares of 8 MiB, about 977 GiB, if every worker sends its own share to every value source | Merge each plan's 8 shares inside the plan first: 15,625 shares, about 122 GiB. |
| Five port edges | Up to 77,500 contract comparisons if all five span every ordered cross-process pair | Batch the contracts for each process pair. |
| One million splits | About 800 KB per plan at an assumed 100 bytes per split, because each plan carries only its 8,000 | List the table once on the host, and give each plan its share as a manifest cached by digest. |

### Exchanges: N squared streams

Each process's plan sends on a sink port of the all-to-all edge, and each receives on a source
port. The contract numbers the senders and partitions across the whole edge: plan k's sink port is
`senders=8k..8k+7/1000`, and its source port receives `partitions=8k..8k+7/1000`. Every sender
position has a stream to every partition. The
[protocol](02-exchanges-in-the-engine.md#the-protocol) ends each with its own end of stream, even
when it carried zero rows. The plans cannot remove those streams, because every sender may hold
rows for every partition.

Several transport choices reduce the cost per stream:

- It pools streams per process pair and reuses connections across executions: 7,750 connections if
  each carries both directions.
- One message on a pooled connection may carry many end-of-stream markers for its process pair,
  under their original logical ids, so the receiver still counts one per sender and partition.

These are [physical shapes](02-exchanges-in-the-engine.md#the-logical-edge-and-its-physical-shape);
neither changes what a receiver ends up with.

A **two-level shuffle** does change what each port receives, so the host writes it into the plans.
The port edge hashes on 125 partitions, one per process. Each receiving plan receives its partition
on one worker and hashes it again among its eight GPUs with an in-plan exchange, which moves rows
over NVLink. The edge then has 1,000 sender positions and 125 partitions, 125,000 logical streams.
The cost is that each process's share of the rows enters through one of its GPUs. Both inputs of a
join must be shuffled the same way to stay co-partitioned.

### Value merges: all to all in the plan, a tree on the wire

Inside one plan, a `ValueExchange` that merges a partial runtime filter into a global one on every
worker is all to all *logically*. Every receiver needs the merge of every sender's share. For an
8 MiB Bloom filter with identical geometry and key hashing, bitwise OR gives the same result in any
merge order, so the engine is free to choose the shape on the wire. On eight GPUs of one process,
it can OR the shares up a tree over NVLink and send the result back down: 14 transfers of 8 MiB
instead of 64, counting self-delivery. The engine chooses the shape per value.

Across processes, a filter travels through value ports
([Value ports](../part-2/04-ports-and-bindings.md#value-ports)). Each value source merges the
shares of every sender on its edge, so the number of shares is a choice the host makes when it
writes the plans:

- **Every worker sends its own share:** 1,000 senders to each of 125 value sources, 125,000 shares
  of 8 MiB, about 977 GiB.
- **Each plan merges first:** each plan ORs its eight shares inside the plan onto one worker, and
  its value sink sends one share. Each value source merges 125 shares: 15,625 transfers, about
  122 GiB.

Fewer transfers need a tree across processes, in which plans relay shares for each other. A relay
between processes is the host's: it can collect the filters itself and hand them on. A filter that
crosses plans stays optional, so a host may also leave it out where it would cost more than it
saves.

The [leader pattern](../part-2/06-adaptive-plans.md#deciding-on-a-leader) is a plan choice inside
one plan: merging to the one-worker set and delivering the result through a one-sender
`ValueExchange` costs 2N messages. [What it costs](#what-it-costs) uses it for a partition
assignment.

### First contact at scale

At first contact, each connected edge compares the port contracts at its ends
([First contact](../part-2/04-ports-and-bindings.md#first-contact)). Batching those records per
process pair saves round trips. The host supplies the full ordered receiver membership when it
connects the edge, so routing and credit bookkeeping use the same receiver positions at every end.
All ports stream. A host that needs materialization collects an `Output`, stores the rows and feeds
a later plan through an `Input`, owning retention and replay. Success on one edge proves agreement
only for that edge. No process compares whole plans.

### Plan size and build cost

If 125 processes each expanded the same file glob, the storage service would return the listing
125 times, and a file that appeared between two listings would reach some plans and not others.
The host lists the table once and gives each process's plan its share.

## Split manifests

A **split manifest** identifies a list of file or byte-range splits by its content digest.
The host lists the table once, builds the manifests, then distributes them. The proposed
`SplitManifest::from_bytes` reads a manifest and checks its digest. Each process can cache the
verified list by digest.

Process k's plan scans a manifest of its 8,000 splits. With `files_round_robin`, entry *i* belongs
to worker *i mod 8*. A manifest of byte ranges already specifies the cuts. Changing the number of
workers changes the assignment without requiring another listing. The scan prints its rule, then
the manifest's short digest and size:

```text
Scan lineitem [l_orderkey, l_extendedprice, l_discount]
              on set1[8]  shards=files_round_robin  manifest=7c41d09b (8000 splits)
```

With `ExplainOptions::defaults().with_shards(true)`, each worker's slice prints as indices into the
manifest. This is `set1#2`:

```text
set1#2: manifest=7c41d09b  splits=[2, 10, 18, ..., 7994] (1000 of 8000)
```

The digest keeps the plan text small. Creating or verifying a new manifest still requires
reading every entry. A host can also give a plan its splits inline, with `Shards::splits`: the plan
reads exactly those splits, dealt round-robin over its workers. A split list identifies which
inputs to open. Replaying exactly the same bytes also requires a stable version of each underlying
object. [How plans travel](../reference/open-questions.md#1-how-plans-travel)

## Dynamic splits

With fixed split lists, a worker that finishes early cannot help a peer with more work.

With `Shards::dynamic()`, the scan's splits, from the file list or the manifest, are **assigned to
the workers of the plan's set at run time, with one logical owner per split**. Today's engine also
balances scans inside one process. `eight` is the plan's eight-worker set:

```cpp
SIRIUS_TRY(claimed, Relation::scan(lineitem, ScanOptions::on(eight)
                                                 .with_columns({"l_orderkey", "l_extendedprice",
                                                                "l_discount"})
                                                 .with_shards(Shards::dynamic())));
```

```rust
let claimed = Relation::scan(&lineitem, ScanOptions::on(&eight)
                                            .with_columns(&["l_orderkey", "l_extendedprice",
                                                            "l_discount"])
                                            .with_shards(Shards::dynamic()))?;
```

The plan prints the shard kind, and no worker's slice, because no worker's splits are known until
it runs:

```text
Scan lineitem [l_orderkey, l_extendedprice, l_discount]
              on set1[8]  shards=dynamic  manifest=7c41d09b (8000 splits)
```

Claims stay inside one plan. Balancing scan work across processes is the host's job: it can give
later or faster plans more splits, or split the table into more, smaller plans.

### Why it is legal

A dynamic scan on multiple workers produces `arbitrary(W)`. No downstream operator may assume that
particular keys are on particular workers. So the plan may leave open which worker reads which
split, as it leaves open which rows a `round_robin` exchange sends where.

The workers of a dynamic scan are all in one plan, in one process. They share the split list, the
set, and the rule that every split contributes once to a complete successful scan. How claims are
served (how many splits a claim takes, how far a worker prefetches) is physical shape.

`report.split_claims()` identifies the splits each worker claimed. The resolved plan replaces
`shards=dynamic` with explicit worker lists so a later execution can reuse the assignment. A claim
records ownership within one execution. If the execution fails, its output is discarded with it,
and a rerun is a new execution that claims afresh
([Recovery belongs to the host](07-failure-cancellation-and-recovery.md#recovery-belongs-to-the-host)).

### Where it does not apply

Dynamic claiming fits only where no per-worker property is relied on:

- `replicated` scans have nothing to claim.
- A future source-declared partitioning, where split *i* must land on a given worker for the rows
  to count as `hashed`, needs a fixed assignment. On a multi-worker set, a dynamic scan offers only
  `arbitrary(W)`.

The dynamic shard kind gives a host an explicit choice between balancing scan work and fixing the
assignment in advance. [Dynamic split
assignment](../reference/open-questions.md#22-dynamic-split-assignment)

## Skew: more partitions than workers

Hash partitioning sends equal keys to the same partition. Even a uniform hash of distinct keys can
give one worker most of the rows when a single key is frequent.

The first answer is **over-partitioning**: `Partitions::fixed(P)` with P greater than |T|, so that
each worker holds several partitions. With the default rule, partition *p* still goes to worker
*p mod |T|* wherever the heavy partitions fall. `Partitions::assigned_by` chooses the
partition-to-worker map at run time instead, from the observed partition sizes.

An **assignment** is a runtime value, like `Boundaries`. An `AssignPartitions` node computes it
from a global histogram of bytes per partition. The assignment is required, and global on the set
it controls. Value ids for assignments use the letter `a`.

Take a join of orders and customers on the customer key, in one process with four GPUs, where a
few customers have far more orders than the rest. `four` is the four-worker set:

```cpp
// orders_scan and customer_scan are scans of orders and customer on four
SIRIUS_TRY(spec, StatisticsSpec::partition_bytes({"o_custkey"}, 16));   // HashScheme::v1()
SIRIUS_TRY(observed, orders_scan.observe(spec));
SIRIUS_TRY(s2, observed.statistics.merge_to(four));
SIRIUS_TRY(a1, Assignment::balanced(s2, four));
SIRIUS_TRY(left, observed.relation.exchange(
    Exchange::hash({"o_custkey"}, four, Partitions::assigned_by(a1))));
SIRIUS_TRY(right, customer_scan.exchange(
    Exchange::hash({"c_custkey"}, four, Partitions::assigned_by(a1))));
SIRIUS_TRY(on, JoinOn::keys({{"o_custkey", "c_custkey"}}));
SIRIUS_TRY(joined, left.join(right, JoinType::inner, std::move(on), JoinOptions::defaults()));
```

```rust
// orders_scan and customer_scan are scans of orders and customer on four
let spec = StatisticsSpec::partition_bytes(&["o_custkey"], 16, HashScheme::v1())?;
let observed = orders_scan.observe(spec)?;
let s2 = observed.statistics.merge_to(&four)?;
let a1 = Assignment::balanced(&s2, &four)?;
let left = observed.relation.exchange(&Exchange::hash(&["o_custkey"], &four,
                                                      Partitions::assigned_by(&a1),
                                                      HashScheme::v1()))?;
let right = customer_scan.exchange(&Exchange::hash(&["c_custkey"], &four,
                                                   Partitions::assigned_by(&a1),
                                                   HashScheme::v1()))?;
let on = JoinOn::keys(&[("o_custkey", "c_custkey")])?;
let joined = left.join(&right, JoinType::Inner, on, JoinOptions::default())?;
```

`partition_bytes` counts logical bytes per partition, hashing the keys with the same scheme and
partition count the exchange will use. The merge sums the histograms element by element. An
exchange built with `assigned_by(a1)` takes its partition count from the histogram behind `a1`;
building it fails with `invalid_plan` if its key types or hash scheme differ from the histogram's.
Adding a group aggregate and a gather gives this plan:

```text
Plan "orders_per_customer"
worker sets: set0[1], set1[4]
values:
  s2 = ValueExchange merge s1 -> set1[4]
  a1 = AssignPartitions balanced(s2) -> set1[4]
Output "result" on set0[1]
└─ Exchange x3 gather -> set0[1]
   └─ Aggregate keys=[c_custkey, c_name] measures=[order_count = count_star()]
      └─ Join inner keys=[o_custkey == c_custkey] build=right  mode=co_partitioned(x1, x2)
         ├─ Exchange x1 hash(o_custkey) partitions=16 assign=<~a1 -> set1[4]
         │  └─ Observe partition_bytes(o_custkey, 16) ~> s1
         │     └─ Scan orders [o_orderkey, o_custkey]  on set1[4]  shards=files_round_robin
         └─ Exchange x2 hash(c_custkey) partitions=16 assign=<~a1 -> set1[4]
            └─ Scan customer [c_custkey, c_name]  on set1[4]  shards=files_round_robin
```

The join is still co-partitioned, because both exchanges have the same
[partitioning signature](../part-2/03-exchanges.md#the-partitioning-signature-and-co-partitioning),
which includes the assignment `a1`. Exchanges with different assignments are not co-partitioned,
and V20 rejects a join over them. The inner join's output is hashed on either key, so the
single-phase aggregate on `c_custkey` needs no further exchange (V6).

### The policy

`balanced` takes the largest partition first, breaking ties by partition index, and assigns
it to the least-loaded worker so far, breaking ties by worker index. Integer weights and explicit
tie rules make the map reproducible from the same histogram. A digest on each assigned exchange
checks that its sender and receiver use the same map.

Suppose partition 0 holds 40 GiB and each of the other 15 holds 4 GiB: 100 GiB in total, 25 GiB
per worker on average.

| Worker | `p mod 4` | `balanced` |
|---|---|---|
| `set1#0` | partitions 0, 4, 8, 12: 52 GiB | partition 0: 40 GiB |
| `set1#1` | partitions 1, 5, 9, 13: 16 GiB | partitions 1, 4, 7, 10, 13: 20 GiB |
| `set1#2` | partitions 2, 6, 10, 14: 16 GiB | partitions 2, 5, 8, 11, 14: 20 GiB |
| `set1#3` | partitions 3, 7, 11, 15: 16 GiB | partitions 3, 6, 9, 12, 15: 20 GiB |

The most loaded worker drops from 52 GiB to 40 GiB. It cannot drop further, because partition 0 is
one unit.

If those 40 GiB belong to a single customer key, no choice of P helps: a hash exchange puts every
row of one key on one worker. Splitting a heavy key across workers, and replicating the matching
rows of the other side, changes which rows each worker ends up with in a way no partition map can
express. Such skew-aware exchanges are
[open question 26](../reference/open-questions.md#26-skew-aware-exchanges).

### Across processes

An assignment is a runtime value, and runtime values other than filters stay inside one plan. So
`assigned_by` never sits on a port. A source port's partitions are part of its contract, fixed
when the host writes the plan: the i-th partition it receives goes to worker `i mod |set|`
([Port contracts](../part-2/04-ports-and-bindings.md#port-contracts)).

A host that wants to balance partitions across processes computes the map itself, from its own
statistics or an earlier run, and writes each source port's partitions into its contract. With 16
partitions over four processes of one GPU each, the process that receives the heavy partition 0
can be given `edge.source({0})` and the others five partitions each, as in the `balanced` column
above. Both inputs
of a join must use the same map, so the host writes the same partition lists into both source
ports of each plan, and the join's co-partitioning check sees equal partition-to-worker maps.

### What it costs

Inside one plan, an assignment is a required value, so x1's rows wait for `a1` in the router's
input repository, as a range exchange waits for its boundaries. The whole observed side waits until
every worker has published its histogram, and the waiting rows can spill
([Memory](06-memory.md#every-place-data-waits-is-a-repository)).

The histogram has P buckets, with an 8-byte counter each. With 16 partitions per worker on eight
workers, P is 128 and one share is 1 KiB, so merging it to every worker of the plan is cheap.

An alternative is to send the histograms to the one worker of `set0[1]`, compute the map there
and distribute the map, with a 4-byte worker index per partition. Both inputs of the join must
receive the same final assignment. The worker set being assigned partitions and the worker that
evaluates the assignment play different roles.
[Leader decisions](../part-2/06-adaptive-plans.md#deciding-on-a-leader)

The resolved plan prints the map, for example
`partitions=16 assign={0:#0, 1:#1, ..., 15:#3}`. It can replay this choice without measuring
the histogram again.

## Worker granularity

Each worker binds to one GPU of its process. The plan names the worker that owns a partition, and
the bindings identify its GPU. This has two costs.

Inside a process, the plan routes rows between its GPUs, one logical stream per sender and
partition. Across processes, the transport carries the streams of each port edge between pairs of
processes: 125², or 15,625 pairs, for an all-to-all edge over 125 processes. Connection pooling
reduces network state, but logical streams still need identities and completion tracking.

A coarser worker would give the engine more freedom to move work between local GPUs. A worker
bound to one GPU makes the placement of a large hash table explicit. Dynamic splits can help
balance the scan, and partition assignments can spread distinct partitions. Neither can divide
the join state for a single heavy key. The current proposal keeps one GPU per worker while
allowing workers to share a GPU. [Worker granularity](../reference/open-questions.md#2-worker-granularity)

### One machine: one process or one per GPU

On a single machine, one process can drive every GPU, as sirius-duckdb does, or each GPU can have
its own process, as a Distributed Sirius launcher may start. One process runs one plan, with
exchanges between its GPUs. One process per GPU runs four plans on a machine with four GPUs, and
the exchanges between GPUs become ports between plans. The results are the same; the plans
differ.

| | One process, every GPU | One process per GPU |
|---|---|---|
| Plans | One plan over a set of four workers. | Four plans of one worker each, joined by ports. |
| Engines | One engine shares the memory tiers, the pinned host memory of each NUMA node, the table cache and the I/O reactors. | One engine per GPU. Each process gets its own share of host memory and its own cache. |
| Moves between GPUs | An exchange inside the plan: a peer copy or host staging inside the process. | A port edge, carried by the transport between processes, which may still copy over NVLink. Each edge compares contracts at first contact. |
| Scheduling | One scheduler runs the tasks of every plan on its GPUs. | Each process schedules its own plans ([Admission across processes](#admission-across-processes)). |
| A fatal device error | The shared engine stops accepting GPU work until restart. | Other processes can still serve local work. Today, after a transport failure, distributed queries need every rank restarted. |
| Hosts | Hosts that live in one process, such as sirius-duckdb. | Hosts that already launch processes, such as Distributed Sirius. |

The choice is made per deployment. It changes the plans the host writes, and it leaves the results
as they are.

## Admission across processes

Today each engine admits queries on its own, first come, first served, up to
`max_concurrent_queries` (1 by default). A query holds its slot until it ends. Across processes,
slots can deadlock. Two processes, A and B, both run two queries, X and Y, with an admission limit
of one each:

```mermaid
sequenceDiagram
  participant A as process A
  participant B as process B
  Note over A,B: admission limit 1 on each process
  A->>A: admit X (it reached A first)
  B->>B: admit Y (it reached B first)
  A->>B: X: first contact on its ports
  Note over B: X waits behind Y
  B->>A: Y: first contact on its ports
  Note over A: Y waits behind X
  Note over A,B: each process holds the slot the other needs
```

Neither query can make progress, and neither slot is released until a deadline aborts one.

The proposed scheduler runs work like an async runtime. Many tasks of many plans share a process
and its GPUs. A task runs when its inputs and resource reservation are ready. A task waiting on an
empty source port, a join's build side or a required value yields its GPU and memory reservation.
Arrived batches and operator state still occupy memory, and idle batches can spill
([Scheduling and admission](../part-2/04-ports-and-bindings.md#scheduling-and-admission)).

The goal is to run without cross-plan fusion, query grouping or a query-count limit. Each plan is
its own execution. Removing query admission slots removes the slot cycle above. Progress also
requires the following scheduler and transport behavior:

- A waiting consumer leaves its producer able to run, in the same process or another. A host may
  submit the consumer first, and its source ports wait for first contact within the deadline.
- Work that unblocks other work gets priority, including join builds and required-value producers.
  Speculative probe production stays bounded while its build is pending, with limits that let the
  build and its dependencies finish and return credits.
- Ready plans receive fair access to execution and memory under pressure. Spill and reload work,
  control messages and transport retain the resources they need to make progress.
- Exhausted memory, spill capacity or quotas cause the affected execution to fail cleanly with
  `execution`. Error reporting and cancellation remain runnable, and failed executions release
  their resources.

The scheduling and eviction policies remain
[open](../reference/open-questions.md#38-scheduling-and-spilling-across-concurrent-plans).
These obligations still need implementation and measurement. Early probe batches can cause extra
spill traffic, and a join split across plans may perform differently from the same join in one plan.

### Quotas and priority

Quotas and priority change neither what any worker ends up with nor what two plans must agree on
about an edge, so they are prepare options, never plan facts:

```cpp
auto options = PrepareOptions::defaults()
                   .with_priority(10)
                   .with_memory_quota(48ull << 30)    // per worker, on its GPU
                   .with_spill_quota(512ull << 30);   // on this process, host and disk
SIRIUS_TRY(prepared, context.prepare_with(plan, Bindings::local(), std::move(options)));
```

```rust
let options = PrepareOptions::default()
    .with_priority(10)
    .with_memory_quota(48 << 30)    // per worker, on its GPU
    .with_spill_quota(512 << 30);   // on this process, host and disk
let prepared = context.prepare_with(&plan, Bindings::local(), options)?;
```

A memory quota caps this execution's reservations on each of its workers' GPUs. A spill quota caps
what it may move to host memory and disk on this process. When an execution hits a quota, its tasks
reschedule and spill as they do under memory pressure. If that does not help, the execution fails
with `execution`.

Quotas and priority apply to this process's plan. Priority orders its tasks against the tasks of
other plans in the same process. Its exact effect is part of the open scheduling question, subject
to the progress and fairness requirements above. The plans of one query may use different quotas
and priorities in different processes. None of these options is part of a port contract.

## Credits and deadlock freedom

Between processes, transports use receiver credits: a receiver grants a sender room for a bounded
amount of data, and the sender moves no more than it was granted. Spilling is the buffer behind the
credits ([Memory](06-memory.md#queues-backpressure-and-progress)). Buffering and credit policy are
physical choices internal to the engine.

Credits are granted per logical stream: one edge, one sender, one partition. On a pooled
connection, one stream's missing credit must never hold up another's bytes. A receiver waiting to
read one edge could otherwise stall a second edge on the same connection and close a dependency
cycle. Control messages, credit returns, errors and cancellation must remain serviceable when data
credits run out.

Credits also add waits. Once buffers are bounded, a sender can wait for its receiver, *against* the
direction of the data. That can close a cycle that the plan's data and value edges do not show.
Here is Q5 from [Adaptive plans](../part-2/06-adaptive-plans.md), seen from one worker, with every
arrow meaning "waits for":

```mermaid
flowchart LR
  R["x2 router on set1#2"] -->|"required value"| D["d1 = Decide(s2)"]
  D --> M["s2 = merge of s1 from all four workers"]
  M --> O["Observe on set1#2: publishes s1 at end of input"]
  O -->|"if credits wait for routing"| R
```

If the router's input queue on `set1#2` withheld room until routing began, `Observe` would wait,
`s1` would never be published, and every worker would wait forever.

Queue policy must account for the consumer's dependencies:

- A **streaming queue** has a consumer ready to drain it. Credits may bound its backlog.
- A **barrier queue** has a consumer waiting on another dependency. It must admit and spill the
  data needed for that dependency to complete, within available capacity. Transfer credits pace
  movement into spillable storage and must return without waiting for the blocked consumer.

Barrier queues include the router of an exchange that needs a required value, a join's build
input, its probe input while the build is incomplete, and each per-sender queue of an ordered
gather. A by-worker gather waits for earlier workers. A merge gather may need the next key or end
of stream from each sender. A source port inherits the dependencies of its consuming operators.

These queues need distinct production policies. In Q5, `Observe` must reach end of input to
release the router, so its output needs spillable capacity throughout. Independent probe producers
can be throttled while a join build is pending, provided the throttle leaves the build, its
producers and their credit returns able to run. A fixed queue cap is safe only when the added wait
cannot close a dependency cycle. Finite spill capacity bounds how much data any queue can retain.
Capacity exhaustion must fail the execution cleanly.

V1 checks the dependencies declared inside one plan. Runtime credit waits must also be accounted
for when choosing queue limits. V1 includes local delivery when one plan holds
both ends of a data edge. The host must rule out cycles that span plans. Supplying receiver membership at connection does not
supply those cross-plan dependencies to the validator.

Acyclic dependencies alone cannot guarantee progress. In Q5, `Observe` must be scheduled, its
output must be able to spill, and its statistic must travel when data credits run out. Scheduling
must give ready plans and spill work fair access under memory pressure while prioritizing work
that releases dependencies. Transport and control must retain enough resources to return credits,
report exhausted capacity and cancel work. These are implementation obligations beyond plan
validation. Their scheduling policies and performance remain open.
[Backpressure discussion](../reference/open-questions.md#5-backpressure)

## Observability at scale

Across all 1,000 workers, full reporting for one all-to-all port edge can produce a million
sender-partition records. Each plan's report covers its own workers and ports, and a host that
wants the whole query combines them.
`report.exchange_summaries()` returns one record per exchange and port instead, with totals,
quantiles of the bytes per receiver and per sender-receiver pair, and the heaviest receivers. The
ratio of the largest receiver to the mean is the skew from the table in [The policy](#the-policy),
as one number:

```cpp
for (const ExchangeSummary& summary : report.exchange_summaries()) {
  const Quantiles& per_receiver = summary.bytes_per_receiver;
  std::cout << "p50 " << per_receiver.p50 << ", p99 " << per_receiver.p99 << ", max "
            << per_receiver.max << " bytes per receiver\n";
}
```

```rust
for summary in report.exchange_summaries() {
    let per_receiver = &summary.bytes_per_receiver;
    println!("p50 {}, p99 {}, max {} bytes per receiver", per_receiver.p50, per_receiver.p99,
             per_receiver.max);
}
```

A prepare option chooses the detail: `with_report_detail(ReportDetail::full())`, the default,
keeps per-pair records and summaries; `ReportDetail::summary()` keeps only the summaries.

Stragglers must be seen while the execution runs. `Execution::progress()` returns a snapshot of
this process's plan: per pipeline and per port, rows and bytes consumed and produced, splits
claimed and finished, and what it waits for right now (a value, credits on an edge, first contact
on a port, or nothing). Polled every second, it gives a live view.

A host could combine the snapshots of its plans to find a lagging worker and distinguish slow
scans, credit waits and missing required values. Slow progress is no failure. Whether to cancel a
slow plan and rerun its query is the host's decision
([Recovery belongs to the host](07-failure-cancellation-and-recovery.md#recovery-belongs-to-the-host)).

## How other systems do it

Spark can start a speculative copy of a task and replan from materialized shuffle output. Trino
schedules splits as workers have room. Snowflake describes scan workers stealing files and an
adaptive exchange that can redistribute work under skew. In this proposal a dynamic scan allows late
split assignment among the GPUs of one plan, and the host assigns splits across processes. A
co-partitioned join needs a placement rule shared by both inputs. Splitting a single heavy key
across workers would need an additional exchange rule. [Related
designs](../appendix/related-designs.md#spark-trino-and-snowflake) · [Skew-aware
exchanges](../reference/open-questions.md#26-skew-aware-exchanges)
