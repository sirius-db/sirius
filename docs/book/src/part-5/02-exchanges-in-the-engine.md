# Exchanges in the engine

For `Exchange x1 hash(l_orderkey) -> set1[4]`, each sender hashes the order key and routes the
batch fragments to their owners. Each receiver collects its fragments from every sender. Inside a
plan, an exchange moves rows between the GPUs of one process. Between processes, a sink port in one
plan connects to a source port in another, and the network carries the rows.

## Transport follows the edge

`Bindings::local()` places a plan's workers on this context's GPUs. The engine picks a transport
for each edge from where its two ends are.

| Edge | Current mechanism |
|---|---|
| Exchange, sender and receiver on the same GPU | A repository passes batches between pipelines. |
| Exchange, sender and receiver on different GPUs of the process | `PARTITION` routes batches. The consumer can copy a batch onto its own device. |
| Port pair between plans in different processes | `EXCHANGE_SINK` and `EXCHANGE_SOURCE` send frames over NIXL with a UCX backend. The current distributed path runs one process per GPU and supports hash, range, broadcast and gather. |

In Q7 on one machine, `set1#0` sends to `set1#1` by a peer copy, and its gather to `set0#0`, bound
to the same GPU, is a hand-off through a repository. When Q7 spans two processes, each edge between
them is a port pair, and its rows cross the network. The merged distributed SQL implementation
derives its exchanges from the single-GPU operator tree. [Distributed
execution](https://github.com/sirius-db/sirius/pull/2337) · [Q7](../part-3/07-a-three-table-query.md)

## The sender half: one router per mode

In-process routing uses `partition_spec`. The proposed exchange modes map to these mechanisms:

| Exchange mode | Sender-side lowering |
|---|---|
| `hash` | `partition_mode::hash`, with the key casts that `HashScheme::v1` canonicalization requires |
| `broadcast` | `partition_mode::broadcast`: output 0 keeps the original batch, the others get copies |
| `gather` | `partition_mode::single` to the one receiver |
| `forward` | Worker *i* keeps its batches; they go to its own downstream pipeline. Device-local routing suffices only if it identifies that same logical worker. |
| `range` | `SORT_PARTITION`, reading its splitters from a `Boundaries` value. Inside a plan only. |
| `round_robin` | An even split over the receivers. On a port, `EXCHANGE_SINK` spreads batches over the receiving ports the same way. |
| `decided_by` | A router whose mode is set when the Decision arrives ([Adaptivity in the engine](04-adaptivity-in-the-engine.md)). No current mechanism. Inside a plan only. |

A sink port lowers to the router of its `PortMode`, followed by an `EXCHANGE_SINK`. These
operators supply routing primitives. The proposed hash scheme and logical worker identities would
still need implementation.

A range router may sort its input first, route each sorted run by the splitters, and merge the runs
on the receiver. The plan fixes which interval each key falls in, ties included, so every receiver
gets the same rows either way.

The current distributed ordered gather buffers batches until all senders finish, then emits them by
rank and batch number. This suffices after a range sort when ranks own successive intervals. The
proposed `gather order=merge` must also support sorted streams with overlapping key ranges, on an
exchange and on a gather port. It needs a merge on the sort keys. [Exchange
source](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/src/op/sirius_physical_exchange_source.cpp)

`HashScheme::v1` would define how each key is represented before hashing, along with the hash
function and seed. For example, two senders hashing a decimal must use the same width and scale.
Today's in-process `PARTITION` has key casts. Matching the proposed scheme would require agreement
on every supported key type. A port names its hash scheme in its contract, so two engines that
meet at a port hash the same way. [Hash canonicalization](../reference/extension-points.md#hash-canonicalization-in-v1)

By default partition *p* belongs to worker *p mod |W|*. In Q4 with 16 partitions on four
workers, `set1#2` receives partitions 2, 6, 10 and 14 from both sides of the join.
It can run those partitions as separate tasks. A hash exchange using `assigned_by` instead
follows the recorded partition map. The two sides must agree on the mapping in either case.
Across processes, a source port's contract states which partitions it receives, and it deals them
to its workers in order. Sirius checks both ends when the edge connects.
[Partitioned join](../part-3/04-partitioned-join-and-runtime-filters.md) ·
[Port contracts](../part-2/04-ports-and-bindings.md#port-contracts)

## The seed rule

The engine often splits a worker's input further, for example to keep a join's hash table within
GPU memory. This **local sub-partitioning** is engine-owned, with one rule: its hash seed must
differ from the one `HashScheme::v1` uses.

Every row that reaches `set1#2` through x1 has `h(key) mod 4 = 2`. If the engine splits those
rows into eight local partitions with the same hash `h`, a row can only land in local partition
`h(key) mod 8`, which is 2 or 6. Six local partitions stay empty, leaving the other two to hold the
entire input. A different seed avoids reusing those same low bits. Repeated copies of a heavy key
will still land together. The rule holds for rows that arrive through a source port too.

The distributed SQL engine already uses different seeds for the cross-rank exchange and the rank's
local `PARTITION`. [Exchange
operators](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/distributed-sirius.md)

## The receiver half: repositories are the queues

In-process streaming provides one model for the proposed queues. A `STREAMING_SINK` can expose a
repository per destination. Its matching `batch_stream` tracks which senders have closed. When empty
it can distinguish a temporary wait from end of stream. Idle batches in repositories are eligible to
spill. [Streaming
sessions](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/streaming-sessions.md)

Between ranks the current transport uses fixed receive rings. Each peer owns a share of the frames.
A receiver returns a credit after copying data out of a frame, and a backlog can stop a sender. The
normal queued-send limit is 1 GiB. Batches waiting for an ordered gather or for a stream to attach
can occupy GPU memory outside the spillable repositories. [Distributed transport
limits](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/distributed-sirius.md#limits)

The proposal gives each logical stream credits and spillable queues. A batch waiting for network
credit stays in a send repository. A batch waiting for a routing decision belongs earlier, in the
router's input repository, because its destination is still unknown. A source port's receive
repository is spillable too, so a plan whose rows arrive before it can use them, such as a probe
side that arrives before its build, holds them in spillable memory. [Transport
buffers](06-memory.md#transport-buffers) · [Credit
waits](08-running-at-scale.md#credits-and-deadlock-freedom)

## The protocol

In the proposal, a stream is identified by the execution id, the edge id, the sender and the
partition. The execution id is the host's, shared by every plan of the query. Inside a plan the
edge id is the exchange's id; on a port it is the port's edge id, chosen by the host. The sender
is the sender's position on the edge. Each sender closes its stream with an end-of-stream message,
including a sender with no rows for that destination. A receiver can send a close upstream as soon
as it needs no more rows. A failure inside a plan fails its execution; across ports, a failed
sender fails its receivers. [Exchange protocol](../part-2/03-exchanges.md#the-exchange-protocol) ·
[Edge lifetime](../part-2/04-ports-and-bindings.md#edge-lifetime) · [Message
keys](07-failure-cancellation-and-recovery.md#every-message-has-a-key)

A receiver of partition 2 of `x1` with two senders, one of which sends nothing:

```mermaid
sequenceDiagram
  participant A as sender 0
  participant B as sender 1
  participant R as receiver of x1 partition 2
  Note over A,B: senders
  A->>R: batch (x1, partition 2)
  B->>R: end of stream (zero rows)
  A->>R: batch (x1, partition 2)
  A->>R: end of stream
  Note over R: 2 of 2 senders done, stream complete
```

The receiver counts one end of stream per sender. Inside a plan the senders are the workers of the
exchange's input set. On a source port they are the sender positions in the port's contract, which
may belong to several plans in several processes.

The distributed SQL engine implements the cross-process half with credit-based one-sided writes.
A sender writes each packed batch straight into the receiver's receive ring, and the batch is
unpacked on arrival. Each sender numbers its batches, and its end of stream carries the batch
count, so a receiver can tell a complete stream from one with a gap. A query that fails sends an
abort to every process.

These are transport details below the plan.

## Agreement before the first byte

The current distributed engine all-gathers a hash of its internal plan shape before execution.
The proposal checks each plan on its own and each port edge at first contact.

- **At prepare**, each plan is checked alone. A port's contract gives `Plan::create` and `prepare`
  every fact they need, such as co-partitioning between a source port and an in-plan exchange.
- **At first contact**, after `start`, each port contacts the other ends of its edge. Before any
  row crosses, both ends compare their contracts field by field: the schema with its state types,
  the mode and keys, the hash scheme, the partition count, the partitions received, the senders
  and their positions, the durability, and the IR and wire versions. First contact also checks the
  edge as a whole: each partition has exactly one receiving port, and each sender position belongs
  to exactly one sink port.

Any difference fails both ends with `binding_mismatch`, located at the port. A mismatch never hangs
and never returns wrong rows. Value ports compare their own contracts the same way. In the
engine, the comparison is a handshake between `EXCHANGE_SINK` and `EXCHANGE_SOURCE` on each
stream, before its first batch.

Sirius has no query-wide start barrier. The host decides which ports connect, and each edge is
checked when it first carries anything. Other edges of the same plan may already be running when
one edge fails. [First contact](../part-2/04-ports-and-bindings.md#first-contact)

## The logical edge and its physical shape

For an exchange or a port, [the ownership
rule](../part-2/01-everything-in-the-plan.md#the-ownership-rule) splits as follows:

| The plan owns the logical edge | The engine owns the physical shape |
|---|---|
| Mode, keys, hash scheme and partition count | Transport, chunking and compression |
| Null routing and durability | Flow control, credits and connection pooling; where a spool lives |
| Target set and ordered destinations; on a port, the partitions received and the senders | Direct delivery, a peer copy, or staging through host memory between the process's GPUs; a tree or ring broadcast over NVLink |
| For a value edge: kind, merge rule and wait policy | Tree, ring or root-GPU reduction of a value merge among the process's GPUs |

Every entry on the right leaves each receiver with the same rows, so none appears in the plan text.
A broadcast relayed through one GPU of the process still leaves every worker with every row. A
forwarded message keeps its original logical ids, so the receiver still counts end of stream per
sender: from the exchange's input set inside a plan, and from the senders in the port's contract on
a port.

Shapes that span processes, such as a relay broadcast through one GPU per host or a two-level
shuffle across hosts, involve several plans. The host writes them as plans and port edges.

Pre-aggregating partial states inside a process before they cross the network changes the rows
each receiver gets, so it belongs to the plan. A process's plan writes it as an explicit
`Aggregate combine` before its sink port. The state types are in the port contract, so the final
aggregate in the receiving plan finishes combined states as it finishes partial ones ([Everything
in the plan](../part-2/01-everything-in-the-plan.md#the-logical-edge-and-its-physical-shape)).

Where the plan says `arbitrary`, the engine chooses, so results are deterministic only up to the
nondeterminism SQL already allows ([Where the plan says
`arbitrary`](../part-2/01-everything-in-the-plan.md#where-the-plan-says-arbitrary)).
