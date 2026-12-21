<div class="sirius-logo" role="img" aria-label="Sirius"></div>

# Introduction

Suppose four GPUs in one process are working on the same query. To compute total revenue, each
GPU sums the rows it has read. One GPU then needs the partial sum from each of the four. A plan
for the query ought to answer three questions. What crosses between GPUs? Which GPU receives it?
What does the receiver do with it?

Here is how the proposed **Sirius Plan IR** (intermediate representation) answers them. Read
the tree from the leaves up.

```text
Aggregate final
└─ Exchange x1 gather -> set0[1]
   └─ Aggregate partial measures=[total_revenue = sum(revenue)]
```

The partial aggregate produces a typed sum state on each worker. The exchange gathers those
states onto a single worker, and the final aggregate merges them. The plan specifies which states
reach the receiver. The engine moves them between the GPUs.

A plan covers one process. When the query spans processes, each process runs its own plan, and
the plan stops at the exchange: the partial side ends in a sink **port**, and the final side starts
at a source port. The host connects the two ports. Before any state crosses, Sirius checks that
both ends agree on the schema, the state types and the partitioning, and fails with an error if
they differ.

## What exists upstream

Sirius already runs GPU queries through DuckDB. Loading the extension lets it intercept
ordinary SQL, and DuckDB can run eligible queries on the CPU when Sirius cannot run them.
Distributed execution also exists. Each rank runs the same SQL in its own DuckDB process, the
planner inserts exchanges, and rank 0 returns the result. [DuckDB integration](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/gpu_execution.md) · [Distributed execution](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/super-sirius/distributed-sirius.md)

The public C API can build and inspect a small physical plan without a GPU. It supports
Boolean and 64-bit integer fields, a local Parquet scan with a supplied schema, column
references, literals, comparisons and filters. The public C++ API exposes configuration and
context creation. The safe Rust crate exposes configuration. There is also an older execution
bridge used by the experimental integrations. These are the interfaces on upstream
`main` at `ef7eb295` (20 November 2026). [C plan builder](https://github.com/sirius-db/sirius/pull/2500) · [Working C example](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/test/cmake/installed_consumer/plan.c) · [C++ headers](https://github.com/sirius-db/sirius/tree/ef7eb2951a370f4293784549bc05fc46c7cc64f6/include/sirius) · [Rust bindings](https://github.com/sirius-db/sirius/tree/ef7eb2951a370f4293784549bc05fc46c7cc64f6/rust/crates)

A follow-up adds preparation to the C and C++ APIs. `Context::prepare(plan, Bindings::local())`
and `Plan::prepare(context, bindings)` return a `PreparedPlan`, and `prepare_with` also takes
`PrepareOptions`, whose `SourceCheck` checks the bound files at open (the default) or at prepare.
`PreparedPlan::plan()` returns the plan as prepared. A prepared plan retains the engine. Three
status codes report what prepare rejects: `unsupported`, `binding_mismatch` and `source_mismatch`
(`SIRIUS_UNSUPPORTED`, `SIRIUS_BINDING_MISMATCH` and `SIRIUS_SOURCE_MISMATCH`, 8 to 10 in
`error.h`). [Prepare API](https://github.com/sirius-db/sirius/pull/3010)

**This book is a design proposal.** The C++ and Rust walkthroughs show what a caller could write
with a fuller plan API. Upstream proposes delivering execution with completed inputs and
materialized outputs first, then adding live streaming. The design is settled on one point: a plan
covers one process, and work across processes uses one plan per process, joined at ports that the
host connects ([Ports and bindings](part-2/04-ports-and-bindings.md)). The rest of the distributed
vocabulary, the validation rules and the failure protocols in these chapters are design material
for discussion.
[Plan construction](https://github.com/sirius-db/sirius/issues/1750) · [Execution API](https://github.com/sirius-db/sirius/issues/2461)

## From plan to result

You can build a plan without a context. A **worker** is a logical slot for work on one GPU.
An **exchange** says how to divide or replicate rows among workers. For a hash join, for
example, the senders on both inputs must agree on how a key maps to a receiving worker. The
plan records the hash scheme and partition assignment so that agreement can be checked. When the
two sides of an exchange are in different processes, each plan states a **port contract** on its
port: the schema, the hash scheme, the partition count and the partitions it sends or receives.
Sirius compares both ends when they first make contact and fails with an error if they differ.

```mermaid
flowchart LR
  cfg["ContextConfig"] --> ctx["Context"]
  plan["Plan"] -->|prepare| prep["PreparedPlan"]
  ctx --> prep
  bind["Bindings"] --> prep
  prep -->|start| exe["Execution"]
  prep -->|start| out["Output readers"]
  exe -->|wait| rep["ExecutionReport"]
  exe -.->|"ports, connected by the host"| other["Executions in other processes"]
```

Preparing a plan places its workers on this context's GPUs and binds named inputs to sources. A
caller that wants a different join or exchange builds or rewrites the plan before preparing it.
Starting it returns an execution handle and, by default, a reader for each worker of each
output. A reader delivers batches. Waiting on the execution gives its terminal outcome. A plan with ports also
exchanges rows with the executions the host connected it to.

## Where to start

- To follow one query from a scan to returned batches, start with [Your first plan](part-1/01-hello-plan.md).
  The examples have C++ and Rust tabs. [Conventions](conventions.md) explains the notation.
- To discuss where planning ends and execution begins, read [Everything in the plan](part-2/01-everything-in-the-plan.md).
  [Partitioned join and runtime filters](part-3/04-partitioned-join-and-runtime-filters.md)
  follows both the rows and the filter through a four-worker join.
- To run a query across processes, read [Ports and bindings](part-2/04-ports-and-bindings.md). It
  covers port contracts, how the host connects plans, and runtime filters that cross plans.
- To see what changes when another system schedules the work, compare
  [DuckDB, StarRocks and Distributed Sirius](part-4/04-one-ir-three-integrations.md).
- For the engine changes, start with [From plan to pipelines](part-5/01-from-plan-to-pipelines.md).
  [Open questions](reference/open-questions.md) records the choices the proposal still leaves
  to implementers and hosts.
