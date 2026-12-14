# One IR, three integrations

Who decides where an order and its line items meet? In DuckDB, the extension can plan both
sides of the join. In StarRocks, the frontend may already have sent the two sides to different
compute nodes. The proposed API needs to express both arrangements.

## Who owns what

| In the proposed integration | DuckDB extension | Distributed Sirius | StarRocks compute node |
|---|---|---|---|
| Who supplies the plan? | The extension translates an optimized DuckDB plan. | A coordinator writes one plan per process. | The frontend schedules fragments. Each node translates the instances it receives, one plan per instance. |
| How much can one caller see? | The whole query. | The whole query; each plan covers one process. | One instance and the contracts of the edges it shares with other instances. |
| Who assigns scan work? | DuckDB supplies a snapshot or files. The extension chooses a shard rule. | The coordinator gives each plan its files and a shard rule. | The frontend supplies ranges for each instance. |
| What does the caller bind? | Its plan's workers to this process's GPUs, with `Bindings::local()`. | Its plan's workers to this process's GPUs, with `Bindings::local()`. The coordinator connects the ports under one execution id. | Its plan's worker to the node's GPU. The frontend connects the ports under its query id. |
| Who consumes the result? | The extension feeds batches into DuckDB. | The process whose plan has the `Output`. | The compute node that runs the result fragment answers the frontend. |

An **exchange** appears wherever Sirius carries rows across workers in one process. A **port**
appears wherever it carries rows to another execution, and its contract states what both ends must
share. A **binding** places each worker of a plan on one of this process's GPUs. The kernel,
transport and batch size can change without changing which worker receives an order.

## One query, three shapes

In [Q4](../part-3/04-partitioned-join-and-runtime-filters.md), four workers join March's urgent
orders to line items and compute revenue per order. The build side also produces a filter.
Applying it early saves shuffling line items that cannot match.

| Plan detail | DuckDB extension | Distributed Sirius, two hosts | StarRocks example |
|---|---|---|---|
| Plans built | One plan, in one process | One open plan per process: two | Thirteen open plans, one per fragment instance |
| Join inputs | Two hash exchanges to the four-worker set | Two hash edges, each a sink port and a source port in both plans; each plan receives two of the four partitions | Source ports `x11` and `x12`, each receiving one partition of four |
| Filter | A Bloom filter built at each orders scan, merged for all four lineitem workers | The same Bloom filter. Its shares cross a value port, and each plan merges all four. | An exact key list built *after* the orders exchange. Each join plan sees one partition, so each scan merges all four shares from a value port. |
| Filter wait | The scan starts immediately and uses the filter when available. | As in DuckDB | The frontend allows a 30-second wait. An oversized list falls back to key bounds. |
| Result | A gather to the one-worker set | A gather port to the one-worker set in the plan with the `Output` | A gather port to the one `frag0` plan |

DuckDB runs Q4 as one plan. Distributed Sirius cuts it per process, and the exchanges between hosts
become ports; the nodes are the same. In the StarRocks example, the frontend also changed the scan
ranges, filter placement and timeout. Those differences are in the plans, and `explain()` shows
them for each plan.

## Where the common API still needs work

- **A DuckDB snapshot needs an identity and a lifetime.** The host must keep the snapshot readable
  until Sirius finishes, and the plan's fingerprint needs a stable identity for it.
  [Host-registered scan kinds](../reference/open-questions.md#14-host-registered-scan-kinds)
- **StarRocks needs independently built plans to agree.** Port contracts catch a mismatch on a
  connected edge before any row crosses it. The first-contact deadline catches a plan that never
  started. The scheduler lets a node start its plans in any order: a plan waiting on an empty
  source never keeps its producer from running. How it orders tasks and chooses what to spill
  across many concurrent plans is open.
  [Open plans](02-starrocks.md#open-plans) · [Scheduling and admission](../part-2/04-ports-and-bindings.md#scheduling-and-admission) · [Scheduling across concurrent plans](../reference/open-questions.md#38-scheduling-and-spilling-across-concurrent-plans)
- **Distributed Sirius needs a recovery boundary.** A failed sender fails its receivers, so one
  failure ends every connected plan. If one process has delivered rows to a client, rerunning the
  plans could deliver the same rows twice. Recovery depends on which outputs have been committed
  and who can discard or replay them; a coordinator that wants partial recovery carries those edges
  itself. [Failure and recovery](../part-2/04-ports-and-bindings.md#failure-and-recovery)
- **A foreign shuffle needs compatible data.** Both sides must agree on partition IDs, nulls,
  types and any aggregate states on the wire. The name of a hash function alone is insufficient.
  Between two Sirius plans, a port contract carries the state types of partial aggregate state;
  how a state type is spelled for a host outside Sirius is open.
  [Hash scheme stability](../reference/open-questions.md#18-hash-scheme-stability) · [State types in port contracts](../reference/open-questions.md#39-state-types-in-port-contracts) · [Dialect semantics](05-plans-from-other-systems.md#dialect-semantics)

## Beyond three hosts

The amount of a query a host gives Sirius determines who owns each exchange.

| Boundary | What crosses it |
|---|---|
| Whole query in one process | One plan. Sirius owns every exchange in it. An Axiom runner that runs every fragment in one process could use this form for a supported multi-fragment plan. |
| Fragment instance or process | One open plan. The host connects its ports. Sirius checks both ends of every edge and carries the rows, if every plan on the edge is a Sirius plan. |
| Host task | Rows enter through an `Input` and leave through an `Output`. A Spark task could use this form while Spark keeps its shuffle, retries and task scheduling. |
| Operator | The host keeps the surrounding pipeline. Each offloaded segment must justify the cost of moving its inputs and outputs. |

Arrow can carry batches at any of these boundaries. It describes the buffers and schema.
The hosts still have to agree on what the values mean, including a partition ID or the state
of an unfinished aggregate. [Plans from other systems](05-plans-from-other-systems.md)
