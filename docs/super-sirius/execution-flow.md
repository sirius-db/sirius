# Execution Flow

This document traces a Super Sirius query end-to-end, from SQL string to `QueryResult`, with file and line references.

## Entry Point

Users write plain SQL — transparent execution intercepts the query and routes it to the GPU:

```sql
SELECT * FROM lineitem WHERE l_quantity > 25;
```

The explicit `CALL gpu_execution('...')` function is also still supported.

## Step 1: Optimizer Extension Hook (Transparent Execution)

**Files:** `src/transparent/sirius_optimizer_extension.cpp`, `src/sirius_context.cpp`

DuckDB's optimizer calls one Sirius hook registered via `OptimizerExtension`:

1. **Optimizer mask (at extension load, not per query)**: `IN_CLAUSE`, `COMPRESSED_MATERIALIZATION`, `LATE_MATERIALIZATION`, and the [shared aggregate and scan exclusions](../../src/planner/unsupported_optimizers.hpp) are unioned into `disabled_optimizers` once when the extension loads, because those can produce DuckDB-internal plan shapes the transparent rebind path cannot yet execute. `STATISTICS_PROPAGATION` remains enabled; its folded `EXPRESSION_GET`/`COLUMN_DATA_SCAN` and `DUMMY_SCAN` sources are translated to `GPU_VALUES`.

2. **Post-optimization** (`sirius_optimizer_hook`): Copies the optimized logical plan via `LogicalOperator::Copy()` and stores it on the connection's per-connection state, stamped with the connection's current planning generation.

3. **OnFinalizePrepare** (`SiriusContext::OnFinalizePrepare`): After DuckDB generates its CPU physical plan, this hook:
   - Retrieves the stored logical plan copy, or plans the SQL again, as a `planning_candidate` (`src/transparent/gpu_plan_validation.hpp`)
   - Runs `gpu_plan_validation`, which takes the planning permit, calls `sirius_physical_plan_generator::create_plan()` — the single source of truth for GPU support — and checks that the Sirius plan reads what DuckDB's plan reads
   - If successful, stashes DuckDB's CPU physical plan (kept for eligible SELECT runtime fallback) and replaces `prepared.physical_plan` with a `PhysicalSiriusExecution` operator (a DuckDB `PhysicalOperator` subclass)
   - If planning declines (unsupported operator/type, read-view mismatch), `plan_decline_policy` (`src/transparent/plan_decline_policy.hpp`) leaves the CPU plan in place — plan-time fallback. The error is surfaced instead of silently running on CPU when `enable_duckdb_fallback` is false or when the source policy refuses CPU replay (Sirius-owned S3 sources or S3 SQL text, connectors that forbid replay, incomplete source discovery). A runtime-unavailable error falls back only for a local query with fallback enabled whose sources allow CPU replay. From an S3 source or with fallback disabled it surfaces with its own type and message; a connector that forbids replay raises the connector's refusal instead.

4. DuckDB's executor runs `PhysicalSiriusExecution::GetData()`, which delegates to the Sirius GPU engine (Step 3 below).

## Step 1b: Explicit Table Function Path

**File:** `src/sirius_extension.cpp`

When using `CALL gpu_execution('SELECT ...')`, the flow is different:

1. `GPUExecutionBind()` re-parses the inner SQL, optimizes it, and generates the Sirius physical plan
2. `GPUExecutionFunction()` creates a `sirius_interface` and calls `sirius_execute_query()`
3. On failure (if fallback enabled), gracefully falls back to DuckDB CPU execution

This path is still supported but is no longer the primary way to use Sirius.

## Step 2: GPU Execution via PhysicalSiriusExecution

**File:** `src/transparent/physical_sirius_execution.cpp`

For transparent execution, DuckDB's executor calls `PhysicalSiriusExecution::GetData()` which lazily triggers the Sirius GPU engine on the first call. It creates a `sirius_interface`, wraps the Sirius physical plan in a `sirius_prepared_statement_data`, and calls `sirius_execute_query()`.

For SELECT, a runtime GPU failure can run the stashed DuckDB CPU plan when `enable_duckdb_fallback` is true and replay policy permits it. Replay uses a private `duckdb::Executor` bound to the same `ClientContext`, preserving the transaction and MVCC snapshot, including its own uncommitted writes. The SELECT result is fully materialized before any row is emitted, so replay cannot duplicate delivered rows. S3-reading queries and user interrupts do not replay. A `runtime_fallbacks` counter and a WARN log record each runtime replay.

Accepted [Parquet COPY](parquet-output.md#failure-and-cleanup) never replays a runtime failure, even with fallback enabled: files may already be externally visible. After work retires and cleanup is attempted, the error surfaces to the client. Unsupported COPY options can still fall back during planning, before GPU export starts.

## Step 3: Query Lifecycle Setup

**File:** `src/sirius_interface.cpp`

`sirius_execute_query()` delegates to:

1. `sirius_pending_statement_or_prepared_statement()`:
   - Calls `begin_query_internal()` to set up the active query context
   - Calls `sirius_pending_statement_internal()` which:
     - Creates a `sirius_engine(context, query_id, query_label, session_label)` (the labels are optional telemetry names)
     - Creates a `sirius_physical_materialized_collector` as the result sink
     - Calls `engine.initialize(collector)` to build pipelines (see Step 4)
     - Returns a `PendingQueryResult`

2. `sirius_execute_pending_query_result(pending)`:
   - Calls `engine.execute()` to run the GPU pipelines (see Step 5)
   - On completion, calls `fetch_result_internal()` which extracts the materialized result

## Step 4: Pipeline Construction

**File:** `src/sirius_engine.cpp` — `initialize_internal()`

This is the core pipeline-building step (single-threaded, runs on the query thread):

### 4a. Build Meta-Pipelines

```
sirius_meta_pipeline root(engine, state, result_collector);
root.build(*sirius_physical_plan);  // Recursively builds pipeline graph
root.ready();                       // Reverses operator lists, marks pipelines ready
```

Each operator's `build_pipelines()` method is called recursively:
- **Streaming operators** (FILTER, PROJECTION): added as intermediate operators to the current pipeline
- **Blocking operators** (HASH_JOIN, ORDER_BY): become sinks, create child meta-pipelines for their build inputs
- **Source operators** (scans): set as pipeline source

### 4b. Operator-Specific Pipeline Splitting

After meta-pipeline construction, `initialize_internal()` applies Sirius-specific transformations:

- **TABLE_SCAN** → rewritten into a unified GPU scan source (`sirius_gpu_scan_operator`, type `GPU_SCAN`) with a per-table `gpu_ingestible`; the parquet table function maps to the parquet ingestible and `seq_scan` over a base table maps to the duckdb-native ingestible
- **HASH_JOIN** → inserts `PARTITION + CONCAT` on both probe and build sides
- **HASH_GROUP_BY** → inserts `PARTITION + MERGE_GROUP_BY`
- **UNGROUPED_AGGREGATE** → inserts `PARTITION + MERGE_AGGREGATE`
- **ORDER_BY** → creates the sort chain: `ORDER_BY → SORT_KEY_SAMPLE → SORT_SAMPLE → SORT_PARTITION → MERGE_SORT`
- **TOP_N** → adds `MERGE_TOP_N`

### 4c. Data Repository Wiring

`insert_repository()` creates `shared_data_repository` instances between pipelines and configures ports with barrier types:
- **FULL barrier**: downstream waits for upstream to complete (e.g., hash join build side)
- **PARTIAL barrier**: downstream can consume data incrementally
- **PIPELINE barrier**: streaming, no synchronization needed

### 4d. Pipeline Finalization

- Sinks are pushed into operator arrays
- Source references are set
- Parent-child dependencies are established
- The finalized pipeline list is stored in `new_scheduled`

## Step 5: Execution

**File:** `src/sirius_engine.cpp` — `execute()`

1. Creates this query's `completion_handler` and obtains its future
2. Calls `SiriusContext::create_query()` with the finalized pipelines and handler; query preparation makes the handler available to its pipeline tasks
3. Calls `task_scheduler::start_query(query)`, which schedules the initial scan operator
4. The main thread blocks on its future and validates completion before returning; an error drains in-flight work

## Step 6: Scan Execution

**Files:** `src/scan_manager/sirius_scan_manager.hpp`, `src/op/scan/sirius_gpu_scan_operator.cpp`, `src/io/path_utils.cpp` (I/O itself: cuCascade's `cucascade::io`)

Scans run as a normal pipeline source on the GPU executor — there is no separate scan executor. Two cooperating pieces drive them:

1. **Scan manager (per-query setup + I/O).** During `prepare_for_query()`, `sirius_scan_manager` walks the query's scan operators in order. A cache miss gets a disk-reading `split_provider`; a pinned-cache hit is served by a cached batch provider in that query's coalescer slot. The per-query sequencer coalesces metadata, balances each split, and pushes it into the connector the operator created at plan time. The operator retains the ingestible the plan generator created.
2. **I/O layer.** The split providers read bytes through the scan manager's `io_context`: io_uring for local disk and native REST for `s3://`, resolved by per-backend path checkers via the datasource factory. REST uses HTTP/1.1 over io_uring, with kTLS or user-space TLS for HTTPS endpoints. The prefetching cache fronts the uring and REST backends. There is no catch-all backend: raw `http://` / `https://` input paths fail explicitly; use `s3://` with an object-store endpoint.
3. **GPU scan source (materialization).** The unified `sirius_gpu_scan_operator` pulls splits from its `split_connector` (`get_next_task_input_data`) and, in `execute()`, delegates each split to the installed `gpu_ingestible`'s `materialize_table` (and conditional `post_filter_and_project`). This runs as a `gpu_pipeline_task` on a GPU executor worker thread and publishes GPU-ready batches to the data repository, scheduling downstream consumers via `task_creator->schedule()`.

## Step 7: GPU Pipeline Execution

**File:** `src/pipeline/gpu_pipeline_executor.cpp`

The GPU executor's manager loop:

1. **Acquire kiosk ticket** — blocks until a GPU worker is free
2. **Send task request** — signals the pipeline executor that it can accept work
3. **Pop task** — blocks until a `gpu_pipeline_task` is available
4. **Reserve memory** — acquires GPU memory reservation from `memory_space`
5. **Dispatch to worker thread** — on the thread pool with a CUDA stream:
   - Lock input batches and convert to GPU if needed (`lock_or_prepare_batch`)
   - `compute_task()`: iterate **all** operators in the pipeline (source through sink), calling `execute()` on each after stamping the input with its original task ID and retry count
   - `publish_output()`: call the sink's `sink()` method to push results to downstream ports
   - On OOM: catch `oom_reschedule_exception`, retry up to 10 times with 5ms backoff
   - On success: check if query is complete (`is_query_terminal()` sink + pipeline finished: RESULT_COLLECTOR, STREAMING_SINK, or COPY_TO_FILE)
   - If not complete: schedule downstream consumers via `task_creator->schedule()`
   - If complete: `completion_handler->mark_completed()`

The GPU epilogue usually signals completion. A query-terminal pipeline also signals from
`sirius_pipeline::update_pipeline_status()`, covering finish transitions driven by other threads.

## Step 8: Task Creation Cycle

**File:** `src/creator/task_creator.cpp`

After a GPU task completes and schedules downstream operators:

1. The task creator receives `schedule(operator*)` calls
2. Its manager loop calls `get_operator_for_next_task(operator)` which:
   - Calls `operator->get_next_task_hint()` to check data availability
   - If `READY`: the operator has data — create a task
   - If `WAITING_FOR_INPUT_DATA`: recursively follow the producer chain
3. Creates a `gpu_pipeline_task` (including for the unified GPU scan source)
4. Dispatches it to the GPU executor

## Step 9: Result Extraction

**File:** `src/sirius_interface.cpp`

After the future resolves:

1. `fetch_result_internal()` calls `engine.get_result()`
2. The result collector (`sirius_physical_materialized_collector`) returns its `ColumnDataCollection`
3. The materialized result is wrapped in a `MaterializedQueryResult` and returned to DuckDB
4. `cleanup_internal()` resets the progress bar and calls `end_query_internal()`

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
    participant Ext as sirius_extension
    participant Iface as sirius_interface
    participant Engine as sirius_engine
    participant Context as SiriusContext
    participant PE as task_scheduler
    participant SM as sirius_scan_manager
    participant GPE as gpu_pipeline_executor
    participant TC as task_creator
    participant CH as completion_handler

    User->>Ext: CALL gpu_execution('SELECT ...')
    Ext->>Ext: Parse, optimize, generate Sirius plan
    Ext->>Iface: sirius_execute_query(prepared)
    Iface->>Engine: initialize(result_collector)
    Engine->>Engine: Build pipelines, rewrite scans to GPU scan source, wire repos
    Iface->>Engine: execute()
    Engine->>CH: create completion_handler and future
    Engine->>Context: create_query(pipelines, handler)
    Context->>TC: prepare_for_query(query, handler)
    Context->>SM: prepare_for_query(query, GPUs)
    SM->>SM: drive splits through cuCascade ioctx + fs_cache
    Engine->>PE: start_query(query)
    PE->>TC: schedule initial scan operator
    TC->>GPE: schedule initial GPU scan tasks
    GPE->>SM: pull splits via split_connector
    GPE->>GPE: materialize via gpu_ingestible, publish to repos
    GPE->>TC: schedule(downstream_op)
    TC->>TC: get_next_task_hint() → READY
    TC->>GPE: schedule(gpu_pipeline_task)
    GPE->>GPE: reserve memory, execute on CUDA stream
    GPE->>CH: mark_completed()
    CH-->>Engine: future resolves
    Engine-->>Iface: get_result()
    Iface-->>User: MaterializedQueryResult
```
