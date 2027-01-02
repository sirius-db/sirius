# Glossary

This document contains definitions of key terms and concepts used throughout the Sirius project.

## Navigation

[C](#c) | [D](#d) | [E](#e) | [F](#f) | [K](#k) | [M](#m) | [N](#n) | [O](#o) | [P](#p) | [R](#r) | [T](#t)

## C

**Constant List** - The distinct non-NULL constants of one IN list that have the type of the probe, passed to a fused NVRTC kernel as a device array and a count and searched there, so that neither the values nor their number are part of the kernel. Only lists longer than a measured limit are passed this way; shorter ones are compared value by value in the kernel.

**CPU Replay** - Re-running a query on DuckDB's CPU engine after its GPU execution failed at runtime. DuckDB's outcome, including any SQL error, is final. Avoid: "fallback" (ambiguous with Plan-time Fallback and Downgrade).

## D

**Data Batch** - The unit of data passed between pipelines (`cucascade::data_batch`). Its representation can be moved between memory tiers.

**Data Repository** - A container of Data Batches at one pipeline boundary (`cucascade::shared_data_repository`), which the producing pipeline's sink writes to and the consuming pipeline's tasks take their input from. A Data Batch held by a Pipeline Task is not in a repository.

**Downgrade Executor** - A component bound to one memory space that monitors it for memory pressure and moves Data Batches from it to a lower memory tier on its own thread pool (`downgrade_executor`).

**Downgrade** - Moving a Data Batch from its memory tier to a lower one (GPU to host, host to disk). Execution stays on the GPU; it is not CPU execution. Avoid: "CPU fallback".

## E

**Evaluated Operation** - An operation that DuckDB actually applies to a given row: one not inside a branch that a Row-exact Guard excluded for that row, nor an AND or OR operand that a filter predicate or CASE WHEN condition skipped because the row was already decided, nor in a filter of a Filter Set for a row that another filter of the set excludes. Only an evaluated operation can raise a SQL error.

**Expression Evaluator Strategy** - The per-query choice of how Sirius evaluates expressions on the GPU (`expression_evaluator_strategy`): `materialize`, `ast_interpret`, `ast_jit`, or `nvrtc_jit`.

## F

**Filter Set** - The filters DuckDB pushed into one scan, which it runs as separate filters, cheapest first, skipping row groups by zone map. Sirius evaluates their AND as the scan's predicate, in which a row that any filter excludes raises no Overflow Poison.

## I

**Island** - A set of GPUs whose memory pools all grant each other direct access, so that data can be copied from any GPU of the set to any other without passing through host memory. Direct pool access between GPUs in different Islands is not guaranteed. A machine whose GPUs all reach each other is one Island; a GPU that reaches no other is an Island by itself. Computed by `sirius::memory::peer_islands`.

**Island Chunk Owner** - For a given chunk of an accumulated dynamic filter, the member GPU of an Island (`members[chunk_seq % M]` in the order assigned by `sirius::op::detail::union_plan`) that reduces the Island's contributions for that chunk, exchanges that chunk with pinned host memory when multiple Islands participate, and fans the completed chunk out to the Island's other members.

## K

**Kernel** - A CUDA compute kernel.

## M

**Materialization Boundary** - A subexpression that a fused NVRTC kernel cannot compute itself; it is evaluated beforehand and supplied to the kernel as an input column, together with its Poison Mask.

**Memory Reservation** - A lease on memory. It means you are expected to be consuming that amount of memory during your execution.

**Memory Reservation Manager** - A module that can give memory reservations into one or more memory tiers (`sirius_memory_reservation_manager`). Its purpose is to be able to block executing threads from proceeding when the reservations are fully utilized (to prevent too many tasks running at the same time).

## N

**Nested Kernel** - An NVRTC kernel compiled for a subexpression while the materialize path evaluates a Materialization Boundary or an expression that no fused kernel computes. Inside a Poison Scope it reports Overflow Poison as a Poison Mask instead of raising.

**NVRTC Sink** - The final stage of a fused NVRTC expression kernel, which produces the projected columns or the filter selection and either raises per-row errors or, in a Nested Kernel, reports them as a Poison Mask. Avoid: "sink" alone (clashes with pipeline sink operators).

## O

**Operators** - Parts of the physical plan that are used to build a pipeline (`sirius_physical_operator`). Operators that can be pipelined are used to create a pipeline that then gets wrapped into a task and executed.

**Overflow Poison** - The per-value mark that an Evaluated Operation, or one of its inputs, overflowed or divided by zero where DuckDB raises for it. It flows to every value computed from it, and is a SQL error when it reaches an NVRTC Sink, or the end of the materialize path, outside every Poison Scope. Avoid: "poison" alone (clashes with stream failure).

**Overflow Site** - An operation in a fused NVRTC kernel that can raise Overflow Poison itself rather than only pass on its inputs' poison, such as an integer addition, a narrowing cast, or an integer division, which raises for a zero divisor too. Recorded on the host at translation so an overflow error can name its candidate operations, and carried with a Poison Mask to the kernel or evaluator step that finally raises.

## P

**Pipeline** - A chain of operators from a source to a sink that a task applies to its input data (`sirius_pipeline`). Sirius builds its pipelines and the dependencies between them from its own physical plan, grouping pipelines that share a sink into a `sirius_meta_pipeline`. That plan contains operators the DuckDB plan does not have, such as partition, concat and merge.

**Pipeline Executor** - A module that owns a thread pool that executes Pipeline Tasks on one GPU (`gpu_pipeline_executor`). Its thread count sets the parallelism of GPU compute.

**Pipeline Task** - A task that runs the operators of one pipeline on its input Data Batches (`gpu_pipeline_task`). Its output goes to the Data Repository of the next pipeline.

**Pipeline Task Queue** - The priority queue in `task_scheduler` that holds Pipeline Tasks until a Pipeline Executor runs them.

**Plan-time Fallback** - Sirius declines to build a GPU plan for a query, so DuckDB executes it on the CPU from the start. Avoid: "fallback" alone.

**Poison Mask** - The per-row Overflow Poison of values computed outside the kernel that consumes them: one bit per input row, plus its Overflow Sites.

**Poison Scope** - The Poison Mask collecting what Nested Kernels report while one guarded part of an expression is evaluated. With no scope current, Overflow Poison is a SQL error.

## R

**Register Value** - The value a fused NVRTC kernel holds in registers for one expression node of one row: its payload, its SQL validity, and its Overflow Poison (`reg_val<T>` in the device runtime).

**Row-exact Guard** - A construct (CASE, COALESCE, TRY) under which DuckDB guarantees that operations in branches not selected for a row are not evaluated for that row.

## T

**Task Creator** - A thread pool that creates Pipeline Tasks (`task_creator`). It processes requests from its creation queue, prioritizes table scan pipelines, and follows hints from operators to decide which task to create next.

---
