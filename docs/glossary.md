# Glossary

This document contains definitions of key terms and concepts used throughout the Sirius project.

## Navigation

[A](#a) | [B](#b) | [C](#c) | [D](#d) | [E](#e) | [F](#f) | [G](#g) | [H](#h) | [I](#i) | [J](#j) | [K](#k) | [L](#l) | [M](#m) | [N](#n) | [O](#o) | [P](#p) | [Q](#q) | [R](#r) | [S](#s) | [T](#t) | [U](#u) | [V](#v) | [W](#w) | [X](#x) | [Y](#y) | [Z](#z)

## A

## B

## C

**Constant List** - The distinct non-NULL constants of one IN list that have the type of the probe, passed to a fused NVRTC kernel as a device array and a count and searched there, so that neither the values nor their number are part of the kernel. Only lists longer than a measured limit are passed this way; shorter ones are compared value by value in the kernel.

**CPU Replay** - Re-running a query on DuckDB's CPU engine after its GPU execution failed at runtime. DuckDB's outcome, including any SQL error, is final. Avoid: "fallback" (ambiguous with Plan-time Fallback and Downgrade).

## D

**Data Batch** - A Data Wrapper in Sirius for input and output of a pipeline. It can be a wrapper of cudf::table (for pipeline output) or spilling::allocation (for downgrade output).

**Data Repository** - A container for Data Batches where all Scan Executors and Pipeline Executor tasks get output to. Data in the repository can have its underlying source of data moved between memory tiers. A Data Batch that is associated with a Pipeline Task/Downgrade Task will be removed from the Data Repository (a Data Batch only exist in a Data Repository in between pipeline).

**Downgrade Executor** - A module that owns a local thread pool which will operate on a Downgrade Task by copying a Data Batch associated with it from GPU to CPU.

**Downgrade Task** - A task that consists of a Data Batch whose memory resides in GPU that we are going to move to CPU.

**Downgrade Task Creator** - A thread which will iterate through Data Repository and Pipeline Task Queue to decide which Data Batch to downgrade in a Data Repository. It will then create a Downgrade Task and push it into the Downgrade Task Queue

**Downgrade Task Queue** - A task queue that stores Downgrade Tasks before it's being executed by the Downgrade Executor.

**Downgrade Thread Pool** - A pool of threads that exist in downgrade executor and are used to copy Data Batch from GPU to CPU.

**Downgrade** - Moving a Data Batch from GPU memory to a lower memory tier. Execution stays on the GPU; it is not CPU execution. Avoid: "CPU fallback".

## E

**Evaluated Operation** - An operation that DuckDB actually applies to a given row: one not inside a branch that a Row-exact Guard excluded for that row, nor an AND or OR operand that a filter predicate or CASE WHEN condition skipped because the row was already decided, nor in a filter of a Filter Set for a row that another filter of the set excludes. Only an evaluated operation can raise a SQL error.

**Expression Evaluator Strategy** - The per-query choice of how Sirius evaluates expressions on the GPU: `materialize`, `ast_interpret`, `ast_jit`, or `nvrtc_jit`.

## F

**Filter Set** - The filters DuckDB pushed into one scan, which it runs as separate filters, cheapest first, skipping row groups by zone map. Sirius evaluates their AND as the scan's predicate, in which a row that any filter excludes raises no Overflow Poison.

## G

**GPU Allocator** - A wrapper around RMM to allocate GPU memory.

**GPU Scheduling Thread** - A thread which has a stream associated with it and can be used to execute tasks on a GPU. It pulls from the pipeline queue in order to get tasks to process.

**GPU Thread Pool** - A pool of GPU Scheduling threads that exist in the pipeline executor and are used to process tasks as they are added to the queue. The number of threads here define the parallelism of gpu compute.

## H

## I

**Island** - A set of GPUs whose memory pools all grant each other direct access, so that data can be copied from any GPU of the set to any other without passing through host memory. Direct pool access between GPUs in different Islands is not guaranteed. A machine whose GPUs all reach each other is one Island; a GPU that reaches no other is an Island by itself. Computed by `sirius::memory::peer_islands`.

## J

## K

**Kernel** - A CUDA compute kernel.

## L

## M

**Materialization Boundary** - A subexpression that a fused NVRTC kernel cannot compute itself; it is evaluated beforehand and supplied to the kernel as an input column, together with its Poison Mask.

**Memory Reservation** - A lease on memory. It means you are expected to be consuming that amount of memory during your execution.

**Memory Reservation Manager** - A module that can give memory reservations into one or more memory tiers. Its purpose is to be able to block executing threads from proceeding when the reservations are full utilized (to prevent too many tasks running at the same time).

**Memory Resource Tracker** - A resource tracker which tracks the memory that has been allocated so far in a particular Pipeline Task.

## N

**Nested Kernel** - An NVRTC kernel compiled for a subexpression while the materialize path evaluates a Materialization Boundary or an expression that no fused kernel computes. Inside a Poison Scope it reports Overflow Poison as a Poison Mask instead of raising.

**NVRTC Sink** - The final stage of a fused NVRTC expression kernel, which produces the projected columns or the filter selection and either raises per-row errors or, in a Nested Kernel, reports them as a Poison Mask. Avoid: "sink" alone (clashes with pipeline sink operators).

## O

**Operators** - Parts of the physical plan that are used to build a pipeline. Operators that can be pipelined are used to create a pipeline that then gets wrapped into a task and executed.

**Overflow Poison** - The per-value mark that an Evaluated Operation, or one of its inputs, overflowed or divided by zero where DuckDB raises for it. It flows to every value computed from it, and is a SQL error when it reaches an NVRTC Sink, or the end of the materialize path, outside every Poison Scope. Avoid: "poison" alone (clashes with stream failure).

**Overflow Site** - An operation in a fused NVRTC kernel that can raise Overflow Poison itself rather than only pass on its inputs' poison, such as an integer addition, a narrowing cast, or an integer division, which raises for a zero divisor too. Recorded on the host at translation so an overflow error can name its candidate operations, and carried with a Poison Mask to the kernel or evaluator step that finally raises.

## P

**Pipeline** - A way of describing the transformations that a task is going to be applying to input data. It is built up by chaining the execute method of multiple operators together. Pipelines and dependencies across pipelines in a query plan is generated by DuckDB.

**Pipeline Executor** - A module that owns a local thread pool that uses GPU (via libcudf API) to execute all the operators in a Pipeline Task.

**Pipeline Task** - A task which will be executed by the pipeline executor. The task consists of a set of operators in a pipeline (generated by DuckDB) with a DataBatch associated with it. After a Pipeline Task is done, the output data batch will be pushed into the Data Repository and a Task Completion Message will be submitted to Task Completion Message Queue.

**Pipeline Task Queue** - A task queue that stores Pipeline Tasks that are going to be processed on the GPU by Sirius using the Pipeline executor. All Pipeline executor tasks are added to this queue for execution by the operators.

**Pipeline Metadata Hash Map** - A global data structure (hash map) that stores the logical plan and DuckDB pipeline information.

**Plan-time Fallback** - Sirius declines to build a GPU plan for a query, so DuckDB executes it on the CPU from the start. Avoid: "fallback" alone.

**Poison Mask** - The per-row Overflow Poison of values computed outside the kernel that consumes them: one bit per input row, plus its Overflow Sites.

**Poison Scope** - The Poison Mask collecting what Nested Kernels report while one guarded part of an expression is evaluated. With no scope current, Overflow Poison is a SQL error.

## Q

## R

**Register Value** - The value a fused NVRTC kernel holds in registers for one expression node of one row: its payload, its SQL validity, and its Overflow Poison (`reg_val<T>` in the device runtime).

**Row-exact Guard** - A construct (CASE, COALESCE, TRY) under which DuckDB guarantees that operations in branches not selected for a row are not evaluated for that row.

## S

**Scan Executor** - A module that uses DuckDB to scan data from sources and push into the Data Repository.

**Scan Task** - A task which will be executed by the scan executor. After a Scan Task is done, the data batch will be pushed into the Data Repository and a Task Completion Message will be submitted to Task Completion Message Queue.

**Scan Task Queue** - A Task Queue which uses the regular DuckDB execution model for storing tasks related to scanning data into the system.

## T

**Task Creator** - A thread that (1) poll the task completion message queue, (1) create Scan Tasks and pushed them into the Scan Task Queue, (2) iterates through Data Repository and creates Pipeline Tasks and pushed them into the Pipeline Task Queue. The Task Creator also keep tracks of when the query has finished.

**Task Completion Message Queue** - A message queue that stores the Task Completion Message from Scan Executor and Pipeline Executor.

**Thread Coordinator** - The main thread running Sirius extension on DuckDB. The thread coordinator will pass the logical plan information from DuckDB to the Pipeline Metadata Hash Map and signal Task Creator to start creating tasks.

## U

## V

## W

## X

## Y

## Z

---
