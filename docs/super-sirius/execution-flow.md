# Execution Flow

This document maps a Super Sirius query end-to-end, from SQL string to `QueryResult`, and links the subsystem docs that cover each stage.

## Entry Point

Users write plain SQL — transparent execution intercepts the query and routes it to the GPU:

```sql
SELECT * FROM lineitem WHERE l_quantity > 25;
```

The explicit `CALL gpu_execution('...')` function is also still supported.

## Step 1: Planning Hooks (Transparent Execution)

**Files:** `src/transparent/sirius_optimizer_extension.cpp`, `src/sirius_context.cpp`

Sirius hooks into DuckDB planning at these points (the two optimizer hooks are registered via `OptimizerExtension`):

1. **Optimizer mask (at extension load, not per query)**: `IN_CLAUSE`, `COMPRESSED_MATERIALIZATION`, `LATE_MATERIALIZATION`, and the [shared aggregate and scan exclusions](../../src/planner/unsupported_optimizers.hpp) are unioned into `disabled_optimizers` once when the extension loads, because those can produce DuckDB-internal plan shapes the transparent rebind path cannot yet execute. `STATISTICS_PROPAGATION` remains enabled; its folded `EXPRESSION_GET`/`COLUMN_DATA_SCAN` and `DUMMY_SCAN` sources are translated to `GPU_VALUES`.

2. **Pre-optimization** (`sirius_pre_optimizer_hook`): Decides whether the query is left to DuckDB before optimization can remove scans, adds Parquet footer statistics, applies the delim-CTE rewrites to plans headed to the GPU, and stages the delim-CTE proofs.

3. **Post-optimization** (`sirius_optimizer_hook`): Copies the optimized logical plan (`copy_logical_plan`), applies Sirius's logical rewrites to the copy, and stores it on the connection's per-connection state, stamped with the connection's current planning generation.

4. **OnFinalizePrepare** (`SiriusContext::OnFinalizePrepare`): After DuckDB generates its CPU physical plan, this hook:
   - Retrieves the stored logical plan copy
   - Acquires a planning permit after any logical-plan copying or SQL replanning
   - Calls `validate_gpu_plan()` to build the Sirius plan and verify that its scans match the CPU plan's bound read views
   - While still holding the permit, stashes DuckDB's CPU physical plan (kept for eligible SELECT runtime fallback) and replaces `prepared.physical_plan` with a `PhysicalSiriusExecution` operator (a DuckDB `PhysicalOperator` subclass)
   - If validation declines the plan and CPU fallback is allowed, DuckDB keeps its existing CPU plan unless Sirius applied a GPU rewrite. In that case, DuckDB prepares the statement again with GPU rewrites disabled. When `enable_duckdb_fallback` is false, Sirius returns the validation error.

5. DuckDB's executor runs `PhysicalSiriusExecution::GetData()`, which delegates to the Sirius GPU engine (Step 3 below).

## Step 1b: Explicit Table Function Path

**File:** `src/sirius_extension.cpp`

When using `CALL gpu_execution('SELECT ...')`, the flow is different:

1. `GPUExecutionBind()` plans the inner SQL only for its result types. The Sirius physical plan is not built at bind, so each execution sees the pin registry and configuration current at execute time.
2. `GPUExecutionFunction()` opens an execution window, plans the query with the optimizer hooks suppressed, generates the Sirius physical plan, and calls `sirius_interface::sirius_execute_query()`
3. On failure (if fallback enabled), gracefully falls back to DuckDB CPU execution

This path is still supported but is no longer the primary way to use Sirius.

## Step 2: GPU Execution via PhysicalSiriusExecution

**File:** `src/transparent/physical_sirius_execution.cpp`

For transparent execution, DuckDB's executor calls `PhysicalSiriusExecution::GetData()`, which runs the GPU query on the first call inside an execution window (`SiriusContext::StandaloneQueryScope`; see [Query lifetime](query-lifecycle.md)). The plan validated in `OnFinalizePrepare` is used once, and only while the pinned registry is unchanged; otherwise, and on every re-execution of a prepared statement, the Sirius plan is rebuilt from a copy of the captured logical plan or by replanning the SQL, and its read views must match the CPU plan's. The plan is wrapped in a `sirius_prepared_statement_data` and passed to `sirius_interface::sirius_execute_query()`.

For SELECT, a runtime GPU failure can run the stashed DuckDB CPU plan when `enable_duckdb_fallback` is true and replay policy permits it. Replay uses a private `duckdb::Executor` bound to the same `ClientContext`, preserving the transaction and MVCC snapshot, including its own uncommitted writes. The SELECT result is fully materialized before any row is emitted, so replay cannot duplicate delivered rows. S3-reading queries and user interrupts do not replay. A `runtime_fallbacks` counter and a WARN log record each runtime replay.

Accepted [Parquet COPY](parquet-output.md#failure-and-cleanup) never replays a runtime failure, even with fallback enabled: files may already be externally visible. After work retires and cleanup is attempted, the error surfaces to the client. Unsupported COPY options can still fall back during planning, before GPU export starts.

## Step 3: Engine Execution

**Files:** `src/sirius_interface.cpp`, `src/sirius_engine.cpp`

`sirius_interface::sirius_execute_query()` creates a `sirius_engine` for the window's query ID and then:

- **Result queries**: installs a `sirius_physical_materialized_collector` as the plan root, calls `sirius_engine::initialize()`, `execute()`, and returns `get_result()`, the materialized `QueryResult`.
- **Parquet COPY** (`COPY_TO_FILE` root): initializes with the `sirius_physical_parquet_sink` as root, prepares the sink, executes, and calls the sink's `finish()`, which returns the one-row count result. On failure the sink is aborted once plan users have quiesced; see [Parquet output](parquet-output.md#failure-and-cleanup).

Errors become an error-carrying `QueryResult`, except two typed failures that propagate unchanged: a begin-window failure (`SiriusBeginWindowFailureException`), which never falls back because the runtime may be partly mutated, and `SiriusRuntimeUnavailableException`, which the caller routes to its CPU fallback decision.

The engine stages:

1. **`initialize()`** (`initialize_internal()`): admits the query's GPUs, builds the meta-pipeline tree from the Sirius plan, converts it with `sirius_pipeline_converter`, and materializes the repository wiring into runtime repositories and ports. The plan generator has already inserted every GPU pipeline operator (scan rewrite, partition/merge chains, sort chain), so conversion is a topology pass. See [Physical Plan Generation](physical-plan-generation.md).
2. **`execute()`**: takes the window's completion handler, creates the query via `SiriusContext::create_query()`, sets its spill order, calls `task_scheduler::start_query()` (which schedules the first scan), and starts scan preparation. It then blocks on the completion future and retires the query's work before returning; an error drains in-flight work and rethrows. See [Query lifetime](query-lifecycle.md).
3. **Pipeline execution**: the [task creator](task-creator.md) turns ready operators into `gpu_pipeline_task`s, and the [GPU pipeline executor](pipeline-execution.md#gpu-pipeline-executor) reserves memory, runs each task on a CUDA stream, publishes its output, and schedules downstream operators. A task that throws a `task_reschedule_exception` (GPU OOM or a transient launch failure) is rescheduled with backoff, up to a retry cap, so contention and memory pressure can clear before the query fails; see `gpu_pipeline_executor` and [Pipeline Execution](pipeline-execution.md). Scans run as ordinary pipeline sources; see [Scan](scan.md).
4. **Completion**: a [query-terminal sink](pipeline-execution.md#downstream-scheduling) signals the completion handler when its pipeline finishes, which resolves the future `execute()` waits on. An `EXCHANGE_SINK` is terminal only at the root of a sender plan.

## Error Handling

If any task throws an exception during execution:

1. The GPU executor catches it and calls `completion_handler->report_error(exception)`
2. The query owner observes the error through its future and calls `SiriusContext::retire_query_work()`:
   - Closes the query's submission gate and waits for admitted publishers
   - Stops and joins that query's scan producers while retaining buffers
   - Discards that query's creator/scheduler queues and queued pool work
   - Leaves accepted GPU staging tasks for their managers to consume, preserving readiness
   - Waits for work leases before releasing query resources
3. The error surfaces as an error-carrying result at `PhysicalSiriusExecution::GetData()`.
   Shared pools and managers remain available for other queries.

On the transparent SELECT path, an error may trigger the same-transaction CPU replay described in Step 2, subject to the fallback setting and replay policy. User interrupts and S3-reading queries do not replay. Runtime COPY failures also never replay: after asynchronous work retires, Sirius attempts to clean up files owned by the export and returns the error. See [Parquet failure and cleanup](parquet-output.md#failure-and-cleanup).

## Sequence Diagram

```mermaid
sequenceDiagram
    participant User as DuckDB Client
    participant Hooks as Optimizer hooks
    participant Ctx as SiriusContext
    participant PSE as PhysicalSiriusExecution
    participant Iface as sirius_interface
    participant Engine as sirius_engine
    participant Sched as task_scheduler
    participant GPE as gpu_pipeline_executor

    User->>Hooks: SELECT ... (DuckDB optimizes)
    Hooks->>Hooks: store rewritten logical plan copy
    User->>Ctx: OnFinalizePrepare (after CPU physical plan)
    Ctx->>Ctx: validate_gpu_plan, stash CPU plan
    Ctx->>PSE: replace physical plan
    User->>PSE: GetData (first call)
    PSE->>PSE: open window, reuse or rebuild Sirius plan
    PSE->>Iface: sirius_execute_query(prepared)
    Iface->>Engine: initialize(collector)
    Engine->>Engine: build meta-pipelines, convert, wire repositories
    Iface->>Engine: execute()
    Engine->>Ctx: create_query(pipelines, handler)
    Engine->>Sched: start_query(query)
    Sched->>GPE: scan and downstream tasks via task_creator
    GPE-->>Engine: completion handler resolves future
    Engine->>Ctx: retire_query_work
    Iface->>Engine: get_result()
    Iface-->>PSE: materialized QueryResult
    PSE-->>User: rows (or CPU replay on failure)
```
