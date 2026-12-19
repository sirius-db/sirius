# From plan to pipelines

A Sirius **pipeline** runs a sequence of operators on the GPU. **Lowering** chooses those
operators and connects their pipelines. Today Sirius executes its internal operator tree. The
public C API can also construct immutable physical plans. The proposal extends that vocabulary
to worker sets and exchanges between a process's GPUs, and to ports that connect a plan to other
executions. It also describes how to run them. In Q2, knowing the exchange partition count in
advance lets workers send aggregate states as soon as they produce them.
[C plan construction](https://github.com/sirius-db/sirius/pull/2500)

## What the engine runs today

A pipeline starts at a source and ends at a sink. A task runs that pipeline over one input.

A sink pushes its output into a **repository** (a `cucascade::shared_data_repository`), and the next
pipeline's source pulls from it. Each repository sits behind an **operator port** on the consuming
operator: `default` for most inputs, `build` for a hash join's build side. An operator port's
**barrier** determines when its consumer can run. A `FULL` barrier waits for the producer to
finish. `PARTIAL` allows the consumer to process batches as they arrive. `PIPELINE` needs no
synchronization between individual operators. Operators declare this per input in
`input_barrier_for`. Operator ports are engine internals; a plan's *ports* are its exchange and
value sinks and sources toward other executions. [Operator
implementation](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/src/op/sirius_physical_operator.cpp)

Scheduling is pull-based. The task creator asks an operator for `get_next_task_hint()`, which
answers `READY` or `WAITING_FOR_INPUT_DATA` and, when waiting, names the producer to schedule
first. Tasks reserve GPU memory before they run, and the downgrade executor can move idle batches
from repositories to host memory or disk (see [Memory](06-memory.md)).

### How today's operator tree gets its shape

For a query on one machine, `insert_gpu_pipeline_operators` adds operators that distribute work
across the process's GPUs. It puts a partition and merge after a partial aggregate, and a partition
and concatenation below each hash-join input. Windows need all rows of a group on one GPU. Sorts
need samples, range partitions and a merge. Top-N needs a final merge of the local candidates. With
one process per GPU, a second pass inserts exchanges between ranks. [Local
planner](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/src/planner/sirius_physical_plan_generator.cpp)
· [Distributed
planner](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/src/planner/distributed_plan.cpp)

Then `mark_fusable_merge_pipelines` decides which merges fold into their downstream pipeline. The
pipeline construction pass in `src/pipeline/` cuts the tree into pipelines, wires the
repositories, hands every `PARTITION` consumer the admitted GPU ids, and orders the pipelines
leaf first.

The brackets below enclose operators in the same pipeline. Each arrow labels the barrier on the
repository between two pipelines. A grouped aggregation can run as follows.

```text
[GPU_SCAN, FILTER, PROJECTION, HASH_GROUP_BY] -FULL-> [PARTITION] -FULL-> [MERGE_GROUP_BY, RESULT_COLLECTOR]
```

`PARTITION` sits behind a `FULL` barrier because it measures its complete input before it picks a
partition count and a placement. The explicit plan makes that choice, so the barrier relaxes (see
the [worked example](#worked-example-q2s-partial-aggregate)).

## What lowering receives

In the proposed API, `prepare` checks the plan and its bindings, resolves worker-local properties
marked `auto`, and lowers the whole plan. The resulting internal pipeline graph describes the
operators and their connections. Lowering sees every node and every worker of the plan at once.

[`start`](../part-1/06-prepare-and-execute.md#preparing-a-plan) instantiates the operators for
one execution. For example, `prepare` resolves a hash join's `auto` build side and records which
pipeline feeds the build input. At `start`, the engine creates the join operator with fresh
state. During execution, the operator builds its hash table from the build input before probing it.

This is Q2 (pricing summary) in one process with four GPUs, from
[Aggregation](../part-3/02-aggregation.md):

```text
Plan "q2_pricing_summary"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Exchange x2 gather order=merge[l_returnflag asc, l_linestatus asc] -> set0[1]
   └─ Sort [l_returnflag asc, l_linestatus asc]
      └─ Aggregate final keys=[l_returnflag, l_linestatus]
         └─ Exchange x1 hash(l_returnflag, l_linestatus) -> set1[4]
            └─ Aggregate partial keys=[l_returnflag, l_linestatus] ...
               └─ Project ...
                  └─ Filter l_shipdate <= 1998-09-02
                     └─ Scan lineitem ...  on set1[4]  shards=files_round_robin
```

`Bindings::local()` places `set1#0..3` on GPUs 0 to 3 and `set0#0` on GPU 0. Each worker of the
four-worker set scans its own files, so `set1#2` reads files 2, 6, 10, ..., 254, and it receives
partition 2 of `x1` from all four workers.

Across two processes, the same query is two or more plans that meet at ports
([Ports and bindings](../part-2/04-ports-and-bindings.md#worked-example-q2-across-two-processes)).
The scan side ends at a sink port, and the final side starts at a source port:

```text
ExchangeSink x1 hash(l_returnflag, l_linestatus) partitions=4 -> port  senders=4..7/8
```

```text
ExchangeSource x1 hash(l_returnflag, l_linestatus) partitions=0..3/4 <- 8 senders  on set1[4]
```

Each process lowers its own plans. A port line states the port's contract, so lowering has every
fact it needs without seeing the plan at the other end: the mode and keys for the router, the
partition count, which partitions this source receives, and how many ends of stream to count.

## The lowering rules

1. **Barriers.** A blocking input across pipelines needs `FULL`. A streaming input can use
   `PARTIAL`. For example, a join must finish its build before it can probe the hash table. A hash
   exchange with a fixed partition count can route its first batch immediately. An ordered limit
   needs a way to identify the first rows in order. [Node input contracts](../reference/node-catalog.md)
2. **Pipeline ends.** A partial aggregate, local top-N, sort, window input, join build, ordered
   limit, exchange, sink port or output can end a pipeline. Each arm of a union supplies a distinct
   input. An exchange inside the process can use a single-operator `PARTITION` pipeline. A sink
   port lowers to an `EXCHANGE_SINK`.
3. **Pipeline starts.** A scan, named input, values node, the receive side of an exchange, or a
   source port can supply the first batch. A source port lowers to an `EXCHANGE_SOURCE`. A
   downstream pipeline can also start by reading a preceding pipeline's repository.
4. **Merge fusion.** A grouped final aggregate or final top-N can run in a downstream pipeline
   when the intervening operators stream through one input and its sink supports fusion. A sort
   is such a sink. This saves a task launch and a trip through a repository.
5. **Scheduling.** Schedule ready build pipelines early so that optional filters can reach scans
   while there is still work to prune. A required value gates its consumers. An optional filter
   follows the wait policy on its apply node. A task waiting on input yields its GPU and memory
   reservation. Arrived batches remain in spillable repositories
   ([Several plans, one process](#several-plans-one-process)).
6. **Values.** A typed channel carries a filter, statistic or decision. A consumer waiting for a
   required value yields its task-creator slot. When the value arrives, the channel schedules
   the consumer again. A value port feeds the same kind of channel from another execution.
   [Value delivery](03-runtime-values-in-the-engine.md)
7. **Queues.** Data crossing a pipeline boundary waits in a repository. Exchange queues must
   distinguish the destination streams, even when several logical workers share a device.
   Idle batches can spill. Production limits must preserve dependency progress
   ([Credits and deadlock freedom](08-running-at-scale.md#credits-and-deadlock-freedom)).
8. **Tasks.** A task runs a pipeline on an input. If a partition has a resident hash table, its
   probe tasks must run on the GPU that holds it.

## Worked example: Q2's partial aggregate

On `set1#2`, bound to GPU 2, the scan starts a pipeline. Filter and projection stream through it.
The partial aggregate ends the pipeline and passes state rows to x1's router. A `PARTITION` task
routes them to the worker that owns each partition, on the same GPU or by a peer copy to another.

```mermaid
flowchart LR
  subgraph before["before x1 · set1#2 (illustrative)"]
    P1["[GPU_SCAN, FILTER, PROJECTION, HASH_GROUP_BY]"]
    P2["[PARTITION]"]
    P1 -->|"PARTIAL"| P2
  end
  subgraph after["after x1 · each worker of set1[4]"]
    S2n["x1 receive repository → MERGE_GROUP_BY → ORDER_BY"]
  end
  P2 -->|"x1 hash(l_returnflag, l_linestatus)"| S2n
```

The barrier in front of `PARTITION` has relaxed from today's `FULL` to `PARTIAL`. The plan fixes
the partitions, so there is nothing to measure, and partial states move as soon as they exist. The
engine may still collect several small batches before sending them. When `x1` is a sink port, the
same pipeline ends in an `EXCHANGE_SINK` in place of `PARTITION`, with the same `PARTIAL` barrier.

`HASH_GROUP_BY` aggregates each batch on its own, so one worker can emit several state rows for the
same group. The contract of `Aggregate partial` in the
[node catalog](../reference/node-catalog.md#aggregate) allows this, and the final aggregate merges
them. Accumulating states across batches inside the worker, so that fewer rows reach the sink, is
an engine optimization. The same holds when the states cross a port: the state types are in the
port contract, and the final aggregate in the other plan merges any number of state rows per group.

If the plan said `partitions=<~d2`, a partition count chosen at run time, the router would need the
Decision `d2` before it could route anything. That is a required value, so by lowering rule 6 the
`PARTITION` task waits on the value channel. Its input waits in the router's spillable input
repository, because no destination is known yet. The barrier is still `PARTIAL`: waiting for a
value differs from waiting for complete input. A decided partition count never sits on a port,
because the Decision would have to cross plans.

After x1, the receive repository is the source of the next pipeline, and `Aggregate final` has a
blocking input, so the edge from x1's receive repository is `FULL`. The final aggregate's
downstream path to the `Sort` is unary, so by lowering rule 4 `MERGE_GROUP_BY` fuses into the
sort's pipeline. A source port lowers the same way, with an `EXCHANGE_SOURCE` filling the receive
repository.

## Lowering a `Window`

For whole, ranking and running windows, Sirius places `PARTITION` and `CONCAT` below
`WINDOW`. With partition keys it hashes rows so that every group stays together. Without keys
the whole input is one group. `CONCAT` gathers a complete local partition for a window task.

```text
[GPU_SCAN, FILTER] -FULL-> [PARTITION] -PARTIAL-> [CONCAT] -FULL-> [WINDOW, ...]
```

Local partition sizing uses measured input bytes. If an explicit exchange already supplied complete
window groups, the engine could reuse those partitions. In either case, a window task must fit its
local table and results in GPU memory, within cuDF's row limit. Hashing again cannot divide one
oversized group. The planner checks supported functions and types, including floating-point running
minima and maxima. [Window
planner](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/src/planner/sirius_plan_window.cpp)
· [Floating-point support](https://github.com/sirius-db/sirius/pull/2542)

## One plan, several GPUs

A plan can use every GPU of its process. Lowering builds one pipeline graph for the plan, and each
task is pinned to the GPU of the worker it runs for. In Q2, the four workers of `set1[4]` each get
their own scan, partial aggregate and final aggregate pipelines, on GPUs 0 to 3. Two workers bound
to the same GPU, such as `set0#0` and `set1#0`, still own distinct logical streams, and the gather
from one to the other is a hand-off on the same device.

## Several plans, one process

A process can run many plans at once: plans of different queries, or several plans of one host
query, such as Q2's scan side and final side in the same process. Each plan lowers to its own
pipeline graph and runs as its own execution. Sirius does not fuse plans.

The proposed scheduler runs the tasks of all these plans like an async runtime. A task runs when
its inputs and resource reservation are ready. A task waiting on input, such as an empty source
port, a join's build side or a required value, yields its GPU and memory reservation. Arrived rows
and operator state still occupy memory, and idle batches can spill. The design requires that a
waiting consumer leave its producer able to run, including when the host starts the consumer first
([Scheduling and admission](../part-2/04-ports-and-bindings.md#scheduling-and-admission)).

The goal is to run concurrent plans without cross-plan fusion, query grouping or a query-count
limit. Progress requires priority for work that unblocks other work, such as join builds and
required-value producers. Speculative probe production must be bounded while a build is pending,
with limits that leave build and dependency-producing work able to run and return credits.
Scheduling must remain fair across ready plans under memory pressure, including spill and reload
work, control messages and transport. Resource exhaustion must fail the affected execution cleanly.

The scheduling and eviction policies remain
[open](../reference/open-questions.md#38-scheduling-and-spilling-across-concurrent-plans).
Performance of a join split across ports relative to the same join inside one plan still needs
measurement. Early probe batches can cause extra buffering and spill traffic.

## What lowering never does

The host specifies the exchange mode, partitioning, ordering, runtime filters and any decision that
changes what another worker receives. Validation checks whether the plan meets each node's input
requirements. `prepare` accepts any valid plan. If the engine cannot run part of it, `prepare`
fails with `unsupported`. A missing exchange that makes a join invalid is a plan error.

Within a worker the engine still chooses scheduling, batching and local subpartitioning. For a
worker-local property exposed in the API, such as the build side of a co-partitioned join,
`prepare` resolves `auto` and checks explicit choices. [Worker-local choices](../part-2/01-everything-in-the-plan.md#inside-one-worker)
