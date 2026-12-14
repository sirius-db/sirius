# Failure, cancellation and recovery

The distributed SQL engine generally aborts a failed query across ranks. When the transport loses a
peer, subsequent distributed queries can fail until all ranks restart. [Current failure
handling](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/distributed-sirius.md#limits)
· [Lost-peer recovery](https://github.com/sirius-db/sirius/issues/2373)

The proposal keeps Sirius simple. A failure ends the executions it touches, cleanly: every worker
stops, every port closes, and every `wait()` returns an error that names where the failure began.
Nothing hangs and no reader sees a partial answer as a complete one. What to rerun is the host's
choice. A host that wants to recover part of a query carries the edges it wants to recover itself.

## How an execution ends

An execution has one outcome, and so does each of its workers.

| Outcome | A worker | An execution | `wait()` returns |
|---|---|---|---|
| `succeeded` | Produced its full output, sent end of stream on every exchange and sink port it feeds, and ended every value edge it produces. | Every output was read to its end, and every sink port sent end of stream. | The report |
| `closed` | Stopped early because every receiver of its output closed, or never ran because it belongs only to arms of a `Choose` that were not chosen. It still sent end of stream and ended every value edge it produces. | The host closed every output before its end, by dropping its `BatchReader`, or every receiving port of its sink ports closed. | The report |
| `failed` | Hit an error of its own. | Some worker failed, or a source port lost a sender that did not succeed. | The originating error, such as `execution`, `source_mismatch`, `transport`, `binding_mismatch` or `runtime_unavailable` |
| `cancelled` | Stopped because the execution was cancelled, or because a failure elsewhere in the execution reached it. | `request_cancel()` was called, or the `Execution` was dropped. | A `cancelled` error |

`report.workers()` gives each worker's outcome, with its rows, bytes and time. A query that runs as
several plans has one execution per plan. The host combines their reports with
`ExecutionReport::combine` and decides what their outcomes mean for the query.

The proposal defines the cases where all readers drain or all close early. The outcome for a mixture
of drained and early-closed readers still needs a rule.

In Q6c (any 100 orders), the final `Limit 100` on `set0#0` closes `x1` as soon as it has its rows. A
worker of the four-worker set that was still scanning ends `closed`; one whose local `Limit` had
already produced its 100 rows ends `succeeded` (see
[How the plan stops work](../part-3/06-sort-top-n-and-limit.md#how-the-plan-stops-work)). A worker
that belongs only to an arm that a
[`Choose`](../part-2/06-adaptive-plans.md#choosing-between-subtrees) did not pick waits for the
label, then ends `closed` without reading anything, and sends end of stream on its sink ports.

Today's engine has the in-process half: an operator that has exhausted its limit lets its pipeline
finish early (`is_limit_exhausted()` in `src/op/sirius_physical_operator.hpp`).

If a worker fails, the error names the plan, the worker, and the node or port where it failed.
Workers stopped by that failure end `cancelled`. If two plans fail independently, each `wait()`
returns its own error, and the two may differ. The proposal still needs to say what a combined
report returns in that case. [Coordination and failure](../reference/open-questions.md#4-coordination-and-failure)

## Close is not end of stream

**Close** goes upstream, from a receiver to its senders: "I need nothing more from you." **End of
stream** goes downstream, from a sender to each receiver: "you have everything I will ever send
you."

A closed sender drops whatever it has not sent and still sends end of stream, because a receiver
is complete only after one end of stream from every sender (see
[Exchanges](../part-2/03-exchanges.md#the-exchange-protocol)). A receiver that closed one input may
still be waiting on others. The same holds on a port edge: a source port that closes, such as one
under a satisfied `Limit`, tells every sender position on its edge, and each sending plan still
sends end of stream.

Value consumers can outlive the data consumers of the same worker. A worker closing early must
therefore settle each value it promised.

| Value | What happens on early close |
|---|---|
| Filter | An incomplete build ends `skipped`. Its missing keys could otherwise cause the probe to discard matches. A missing share disables the merged filter. A value sink port sends no share, and the value source publishes no filter. |
| Statistics | `Observe` publishes the prefix it saw, marked `truncated`. The merge retains that flag if any producer closed early. |
| Boundaries, Decision, Assignment | A consumer that still needs one of these values must receive a valid result or fail. |

A truncated count of zero cannot prove the build side of a mark join is empty. A consumer that
needs that fact must see a complete count or fail. [Mark join requirements](../part-2/03-exchanges.md#mark-joins-need-the-whole-build)

## Fail-stop, along the edges

Inside a plan, any failure fails the execution. The failing worker stops, and the failure travels
along the plan's exchange and value edges to every other worker of the execution, which ends
`cancelled`.

Across plans, a plan has no list of peers, only its ports, so failure travels along the connected
edges:

- **Downstream, a failed sender fails its receivers.** Each plan that receives on a source port of
  that edge fails too, with an error located at its source port. A receiver can never finish with
  a sender's rows missing.
- **Upstream, a failed receiver closes its senders.** When a plan fails, its ports close. A sending
  plan sees the close on its sink port and stops sending on that edge. If every receiver of its
  output closed, it ends `closed`.

A value port edge is the exception. A failed sender of a filter share does not fail the receiver;
the value source publishes no filter and the apply lets every row through
([Value ports](../part-2/04-ports-and-bindings.md#value-ports)).

Cancellation uses the same path. `request_cancel()` cancels one execution, and its ports close. A
sender that was cancelled before its end of stream fails its receivers like any other sender that
did not succeed. A host usually cancels every plan of its query itself, as the StarRocks frontend
does; a cancel that arrives twice does no harm. Plans of one query that share no edge never hear of
each other's failure, so the host handles those.

Here is a failure in Q4 (urgent March revenue) across two processes, from
[Conventions](../conventions.md#mermaid-diagrams): process B scans `orders` and sends the urgent
orders on port `x2` and a filter on value port `f1` to process A, which joins. A worker of B's
plan runs out of memory. Each arrow is labelled with the edge that carries the failure:

```mermaid
flowchart LR
  subgraph B["process B"]
    b1["q4_orders_side · set0[4]<br/>set0#2 failed"]
  end
  subgraph A["process A"]
    a1["q4_lineitem_side · set0[1], set1[4]<br/>fails at x2"]
  end
  HOST["host: wait() on both plans"]
  b1 -->|"x2: a failed sender fails its receivers"| a1
  b1 -.->|"f1: no filter, never a failure"| a1
  b1 --> HOST
  a1 --> HOST
```

`q4_orders_side` fails, and its own `wait()` returns the original error. `q4_lineitem_side` fails at
its source port `x2`, and its error keeps the original one:

```text
execution: port x2 in plan "q4_lineitem_side": sender 2 failed:
out of memory after 100 reservation retries in RuntimeFilterBuild keys=[o_orderkey] on set0#2
```

If the join in process A fails instead, A's ports close. B's sink port `x2` sees the close, and B
stops sending and ends `closed`. The host learns of the failure from A's `wait()`.

A filter that fails degrades to absent and does not fail the execution. A required value that
fails or is skipped fails it with `execution` (see
[Optional and required values](../reference/node-catalog.md#optional-and-required-values)).

Today, inside one process, an error fails only the affected query: a failed stream is poisoned, and
the first failure wins (`exec::batch_stream::fail`, contracts P1-P4 in
`docs/super-sirius/streaming-sessions.md`). Cancellation is polled every 25 ms while a query runs,
but kernels already submitted are not preempted, and a query blocked on a memory reservation or a
spill is not cancelled promptly. The design makes spills cancellable
([Memory](06-memory.md#the-downgrade-executor)). In the distributed engine, a rank aborts a
numbered, attached query on its peers. Some failures before the query is attached can leave peers
waiting for a timeout.

### The first-contact deadline

At `start`, each port contacts the other ends of its edge and compares contracts
([First contact](../part-2/04-ports-and-bindings.md#first-contact)). The other end may never
answer: its plan was never started, its process crashed before `start`, or the host connected the
edge to more senders than it runs. A receiver would then wait forever for an end of stream.

So every data port has a **first-contact deadline**. After `start`, every other end of the edge
must answer within it, or the port fails with `transport`. It is a prepare option, because it
describes the deployment. `with_first_contact_deadline` is proposed:

```cpp
auto options = PrepareOptions::defaults()
                   .with_first_contact_deadline(std::chrono::seconds{30});   // proposed
SIRIUS_TRY(prepared, context.prepare_with(plan, Bindings::local(), std::move(options)));
```

```rust
let options = PrepareOptions::default()
    .with_first_contact_deadline(Duration::from_secs(30));   // proposed
let prepared = context.prepare_with(&plan, Bindings::local(), options)?;
```

The deadline is always finite; `PrepareOptions::defaults()` sets 60 seconds. It covers first
contact only. Whether a peer that answered is still alive later is the transport's business, and
whether that needs heartbeats is
[open question 4](../reference/open-questions.md#4-coordination-and-failure). Value ports have no
deadline: a filter that never arrives is skipped.

The typical case is a host whose plans disagree on a count. Suppose a host writes a source port
`x11` whose contract expects six senders, then starts only five sending plans of one worker each.
Every contract that does exist matches, so first contact finds no difference, and sender position 5
never answers:

```text
transport: first-contact deadline (30s) expired on port x11 in plan "q7_join_side", partition 2:
heard from 5 of 6 senders; sender 5 never answered
```

### When the device itself fails

A recoverable query error leaves the engine available. A fatal CUDA error or unconfirmed
cleanup of GPU work can latch the local engine until the process restarts. The proposed public
error is `runtime_unavailable`. Operations that require that engine fail. Building a plan can
still proceed without a context. [Context lifetime](../part-1/03-context-and-session.md#how-long-a-context-lives)

A host can fall back to its own engine for later queries. Replaying the **current** query needs a
separate check. The host may already have seen rows, or a write may already have taken effect. The
DuckDB extension checks these conditions before CPU replay.
[Replay
admission](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/src/transparent/replay_admission.hpp)

When a sending plan's engine becomes unavailable, its receivers in other processes fail at their
source ports, with an error that names the port and the sender position. Their own engines stay
healthy. A host that reruns the query must account for the lost process and anything it held,
including spooled output.

## Every message has a key

[Exchanges](../part-2/03-exchanges.md#the-exchange-protocol) and
[Exchanges in the engine](02-exchanges-in-the-engine.md#the-protocol) address a **stream** by its
execution id, its edge id, its sender and its partition. A sequence number names a message within
the stream:

`(execution id, edge id, sender, partition, sequence)`

| Field | Set by | What it is for |
|---|---|---|
| execution id | The host: an opaque `ExecutionId`, shared by every plan of one host query | Keeps two executions apart, even of the same plans. |
| edge id | The host for a port (`x2`, `f1`); `Plan::create` for an edge inside one plan | Which exchange or value edge. |
| sender | The sender position: on a port, from the port contract; inside a plan, the sending worker's index | Which sending worker. A receiver counts one end of stream per position. |
| partition | The partition the message is for; on a broadcast or gather edge, the receiver's position | Which receiving stream. |
| sequence | The sender, counting from 0 per stream | Makes duplicates and gaps detectable. |

On Q4's port `x2`, the batch that `set0#0` of the orders side sends for partition 2 might be keyed
`(E, x2, 0, 2, 17)`. End of stream carries a sequence number too, so a receiver can tell a complete
stream from one with a gap. When a transport redelivers a message after a reconnect, the receiver
already has that sequence number and drops the copy.

Edges inside a plan never leave its process. The engine routes them within the plan's own
execution, so two plans of one query that both number an in-plan exchange `x1` never mix rows. Port
edge ids are the host's, and the host keeps them distinct within a query.

Within one context, each sender position and each received partition of a port edge can be bound
once per execution id. One process may hold both ends of an edge, as process B does for Q2's `x1`
in [Ports and bindings](../part-2/04-ports-and-bindings.md#running-it). A plan prepared with a port
that claims a position or partition already bound under the same execution id fails, because a
delayed message could otherwise reach the wrong plan:

```text
binding_mismatch: port x2 of execution 3f9c0a1e...: sender positions 0..3 are already bound in
this context; a rerun needs a new ExecutionId
```

A rerun of a query, or of any of its plans, is a new execution and takes a new `ExecutionId`.

## Durability: pipelined or spooled

Every port contract has a **durability**, and so does every exchange inside a plan:

- **`Durability::pipelined`**, the default. Rows flow to receivers as they are produced. A
  receiver may be consuming a sender's batches while the sender is still running.
- **`Durability::spooled`**. A receiver consumes a sender's output **only after that sender
  finished**, like a shuffle file. The sender **keeps its output until its execution ends**.

Durability is part of the port contract, so both ends of a port edge must agree; first contact
compares it with the other fields. It is a setting of the edge, and it never changes the plan's
shape: streaming and materialized edges connect the same plans.

Spooling gives a host an edge that behaves like a materialized one: a consumer never sees part of a
sender's output while the sender still runs. A host that wants its edges materialized, such as one
used to running a fragment's producers to the end first, asks for it in the contract and keeps the
same plans.

Where the spool lives is the engine's business. It is an ordinary send repository that is not
emptied when its batches are sent, so it spills to host memory and disk like every other
repository (see [Memory](06-memory.md)). Today nothing in the engine retains an exchange's output
after it is consumed.

For example, Q4's join plan in process A could read the orders through a spooled source port. Its
contract and the sink port's in process B both state `Durability::spooled()`:

```cpp
SIRIUS_TRY(by_order, PortMode::hash({"o_orderkey"}, 4, HashScheme::v1()));
SIRIUS_TRY(x2_in, PortContract::builder(by_order)
                      .senders(4)
                      .receives({0, 1, 2, 3})
                      .durability(Durability::spooled())
                      .source());
```
```rust
let by_order = PortMode::hash(&["o_orderkey"], 4, HashScheme::v1())?;
let x2_in = PortContract::builder(&by_order)
    .senders(4)
    .receives([0, 1, 2, 3])
    .durability(Durability::spooled())
    .source()?;
```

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
            └─ ExchangeSource x2 hash(o_orderkey) partitions=0..3/4 <- 4 senders  on set1[4]  durability=spooled
```

In process B the sink port prints
`ExchangeSink x2 hash(o_orderkey) partitions=4 -> port  durability=spooled`. On an in-plan exchange,
use `with_durability(Durability::spooled())`; on a decided exchange the setting applies to all
alternatives. [Full Q4 plan](../part-3/04-partitioned-join-and-runtime-filters.md)

A receiver can consume output from a sender that finished while another sender is still running.
The costs are storage and the wait for each sender to finish.

The cost varies by edge. Here the join builds on `x2`, and a build waits for all of its input in
any case, so spooling `x2` costs little time. Spooling the probe side `x1` would keep the join from
probing any sender's rows while that sender's scan still runs.

Value edges have no durability property. Values are small and bounded, so the engine keeps every
value share until the execution ends.

## Recovery belongs to the host

Sirius never reruns an execution. A failure ends the executions it reaches, as described above,
and the host reruns what it chooses, as new executions with a new `ExecutionId`.

The engine's task retry after a failed memory reservation (see
[Memory](06-memory.md#reservations-and-retries)) is unrelated. It happens inside one execution,
before the task has produced anything, and no receiver notices it.

### Rerunning a query

The simplest recovery reruns every plan of the query. The host prepares the same plans again, gives
them a new execution id, connects their ports and starts them. Nothing from the failed run is
reused, so the rerun needs no rule about what its receivers already consumed.

Moving work to another process is the same step: the host starts the plan there, in that
process's context, and connects its ports again. Bindings stay local to each process.

### Recovering part of a query: host-carried edges

A host that wants to rerun only part of a query carries the edges between the parts itself. Rows
leave the producing plan through an `Output`, the host stores them in its own exchange storage, and
the consuming plan reads them through an `Input`
([Host-carried edges](../part-2/04-ports-and-bindings.md#host-carried-edges)). If the consumer
fails, the host reruns the consumer alone, as a new execution that binds the stored rows again as a
[completed input](../part-1/06-prepare-and-execute.md#feeding-completed-inputs). Its producers
never rerun.

This is how Trino's fault-tolerant execution and Spark recover: the exchange storage belongs to
the engine's host, which also decides what to retry. Sirius sees ordinary plans with outputs and
inputs, and no port between them.

For Q4, a host could carry the urgent orders this way. The orders plan ends in an `Output` on its
four workers, and the host stores each worker's batches. The join plan reads them through an
`Input` on its four-worker set, one source per worker index, and hashes them on `o_orderkey` with an
in-plan exchange, as it hashes `lineitem`. With the orders inside the join plan, the plan builds
its runtime filter itself, as Q4 does in one process. If the join runs out of memory, the
host reruns only the join plan, perhaps on another GPU or with a larger memory quota.

Whether Sirius should also rerun a plan from its spooled ports is
[open question 41](../reference/open-questions.md#41-rerunning-from-spooled-ports).

### Who decides

The host knows whether another run is worth its cost. An overflow will recur with the same input,
while memory pressure might ease on a different GPU or after other queries finish. Sirius gives the
host what it needs to decide: each failed plan's `wait()` returns the originating error, located at
a plan, a worker and a node or port, and `report.workers()` gives each worker's outcome.

## Side effects decide what may rerun

Rerunning a plan reruns every node in it. Each node's
[side-effect class](../reference/extension-points.md#side-effect-classes) tells the host what a
rerun repeats:

| Node | Side-effect class | May the host rerun it? |
|---|---|---|
| Read-only relational nodes and Parquet scans | `none` | Yes, if its inputs still hold the same rows. A list of filenames alone cannot guarantee that. |
| A registered scan kind that holds a lease, keyed by the `ExecutionId`, on host state such as a snapshot | `idempotent`, while the lease holds | Yes, if the lease is still valid |
| `Input` | `effectful`: a channel is read once | Only with a new source; a host-carried edge supplies the stored rows again |
| `Output`, once its first batch has reached the host | `effectful` | Only if the host can discard the rows it already read |

A rerun need not be deterministic. If a rerun of Q4's lineitem scan gets the merged filter earlier
than the failed run did, it prunes more rows; the results are the same, because the filter is
optional.

The current DuckDB extension supports Parquet export through `COPY TO`. A write in the proposed
public plan would need to specify when output becomes visible and which effects can survive a failed
execution. [Parquet export](https://github.com/sirius-db/sirius/pull/2575)

The DuckDB extension checks whole-query CPU replay separately. A cancelled query, a changed
transaction, non-rollbackable effects or a result already emitted can each veto a replay. [CPU
replay
admission](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/src/transparent/replay_admission.hpp)

## How other systems recover

| System | Recovery unit and owner |
|---|---|
| Spark | The driver's scheduler can retry a failed task and recompute missing shuffle output from its inputs. |
| Trino | The coordinator can retry a query or, with task-level fault tolerance and an exchange manager, a failed task. |
| Ballista | The scheduler can retry failed tasks and regenerate missing shuffle output. |
| Proposed Sirius API | Sirius fails the connected executions cleanly. The host reruns the query or the plans it chooses, and recovers part of a query through host-carried edges. |

[Related designs](../appendix/related-designs.md) compares how these systems schedule stages and
transfer intermediate results.
