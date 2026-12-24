# Architecture Overview

This document describes the high-level architecture of Super Sirius, including component ownership, thread model, and execution lifecycle.

## Component Diagram

```mermaid
graph TD
    DuckDB["DuckDB Client"] -->|"plain SQL"| OPT["optimizer hooks (src/transparent/)"]
    OPT -->|"OnFinalizePrepare"| PSE["PhysicalSiriusExecution"]
    PSE --> IFACE["sirius_interface"]
    DuckDB -->|"CALL gpu_execution(...)"| EXT["sirius_extension.cpp"]
    EXT --> IFACE
    IFACE --> ENGINE["sirius_engine"]
    ENGINE -->|"build pipelines"| PLANNER["sirius_physical_plan_generator"]
    ENGINE -->|"execute"| PE["task_scheduler"]

    PE --> GPE["gpu_pipeline_executor(s)"]
    PE --> TC["task_creator"]

    TC -->|"schedule GPU tasks"| GPE

    SM["sirius_scan_manager"] -->|"prepare per-scan state"| GPE
    SM -->|"I/O backends + fs_cache"| IO["cuCascade io ioctx (uring / rest)"]

    GPE -->|"unified GPU scan source"| SM
    GPE -->|"memory reservations"| MRM["sirius_memory_reservation_manager"]
    GPE -->|"consume/produce"| DRM["data_repository_manager_registry"]

    DE["downgrade_executor(s)"] -->|"monitor pressure"| MRM
    DE -->|"spill GPU→Host/Disk, Host→Disk"| DRM

    subgraph SiriusContext
        MRM
        DRM
        PE
        TC
        SM
        DE
    end
```

## Ownership Hierarchy

`SiriusContext` (`src/sirius_context.hpp`) is shared by connections to one DuckDB DatabaseInstance. Connection-local state holds settings and planning captures; each execution owns its engine and query:

```
SiriusContext
├── sirius_config                       # Configuration (thread counts, memory sizes, operator params)
├── sirius_memory_reservation_manager   # GPU/Host/Disk memory management via cuCascade
├── numa_small_pinned_mr                # Small pinned host allocations, one pool per NUMA node
├── data_repository_manager_registry    # One repository manager per query
├── query_admission                     # Query/planning/maintenance permits
├── query_lifecycle_registry            # Publication gates, work leases and retained plans
├── task_scheduler                      # Top-level executor (owns the GPU pipeline executors)
├── sirius_scan_manager                 # Scan-side preparation + I/O (cuCascade ioctxs + fs_cache, split providers)
├── downgrade_executor[]                # One per GPU space (GPU→Host/Disk) and per host space (Host→Disk)
├── task_creator                        # Creates GPU pipeline tasks based on data availability
└── per-query scan/creator state         # Registered and retired by query ID
```

`initialize()` acquires a process-wide exclusive runtime lease before touching telemetry,
CUDA, or global allocator settings. This covers all native entry points, including DuckDB,
the public C API and the older FFI. Overlapping initializers fail immediately. The native
context retains the lease through all of its shared owners and teardown; dropping only a
public context handle does not free the slot while a prepared plan, execution or reader
still owns the engine. Initialization rollback releases the lease after resource cleanup.

Key lifecycle methods on `SiriusContext`:
- `initialize()` — initializes all subsystems with config
- `release_resources()` — releases all resources
- `QueryBegin()` / `QueryEnd()` — DuckDB query lifecycle hooks
- `create_query()` — returns an execution-owned query with pipeline metadata
- `AdmittedQuery::open()` registers an independent query and returns its owner, `ActiveQuery`. DuckDB's `StandaloneQueryScope` binds a connection to the same window.

See [Concurrent queries](concurrent-queries.md) and [Query lifetime](query-lifecycle.md) for
work ownership, cancellation, and exclusive maintenance.

Scans are not a separate executor. A unified `sirius_gpu_scan_operator` (operator type `GPU_SCAN`) is the pipeline source: it pulls splits from a `split_connector` and delegates per-split materialization to an installed `gpu_ingestible` (parquet or duckdb-native today). The `sirius_scan_manager` prepares this state per query — it builds the per-table ingestible, installs the split connector, drives a `split_provider`, and owns the I/O contexts (cuCascade `cucascade::io::ioctx`s: io_uring for local files, native HTTP/1.1 REST over io_uring for `s3://`) and their `fs_cache`s.

## Thread Model

Super Sirius uses multiple dedicated thread pools, each with a specific role:

```
┌─────────────────────────────────────────────────────────────────┐
│  DuckDB Query Thread (main)                                     │
│  - Parses SQL, generates logical plan                           │
│  - Calls sirius_interface → sirius_engine                       │
│  - Builds pipelines (single-threaded)                           │
│  - Calls task_scheduler.start_query()                           │
│  - Blocks on future until query completes                       │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  Pipeline Executor Management Thread                            │
│  - Runs management_eventloop()                                  │
│  - Listens on task_request_channel for GPU executor requests    │
│  - Dequeues pipeline tasks and routes to GPU executors           │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  GPU Pipeline Executor (per GPU device)                         │
│  - Manager thread: reserves a worker slot → signals ready →     │
│    receives task → reserves memory → dispatches to worker       │
│  - Worker threads: execute GPU pipeline tasks (including the     │
│    unified GPU scan source) on dedicated CUDA streams           │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  Task Creator Thread Pool                                       │
│  - Manager loop: pops from task_creation_queue                  │
│  - Follows hint chain to find ready operators                   │
│  - Creates GPU pipeline tasks                                   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  Scan Manager                                                   │
│  - Worker thread pool: per-scan preparation                    │
│  - Driver thread: runs split providers sequentially, feeding    │
│    splits into each scan operator's split_connector            │
│  - cuCascade reactor threads: local io_uring, REST over         │
│    io_uring (HTTP/1.1, kTLS or user-space TLS)                  │
│  - Pinned fs_cache per context under cache.mode: cucs           │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  Downgrade Executor(s) (per GPU and host memory space)          │
│  - Monitor thread: polls memory pressure                        │
│  - Manager thread: dispatches downgrade tasks                   │
│  - Worker threads: move data GPU→Host/Disk or Host→Disk         │
└─────────────────────────────────────────────────────────────────┘
```

## Execution Lifecycle

A query through Super Sirius follows these steps:

1. **Parse & Optimize** — DuckDB parses the SQL string and produces an optimized logical plan. Sirius's optimizer hooks (`src/transparent/`) classify the query; for a supported query, `SiriusContext::OnFinalizePrepare` replaces DuckDB's physical plan with a `PhysicalSiriusExecution`, which runs the steps below through `sirius_interface` on its first `GetData` call and replays on the CPU on failure where allowed. The explicit `CALL gpu_execution(...)` table function reaches `sirius_interface` directly. See [Execution Flow](execution-flow.md)
2. **Physical Plan Generation** — `sirius_physical_plan_generator::create_plan()` converts the DuckDB logical plan into a Sirius physical operator tree
3. **Engine Initialization** — `sirius_engine::initialize()` builds the pipeline graph:
   - Constructs `sirius_meta_pipeline` from the physical plan via `build()` + `ready()`
   - Splits operators (TABLE_SCAN, joins, aggregates, sorts) into multiple pipelines
   - Converts each TABLE_SCAN source into a unified GPU scan source with a per-table `gpu_ingestible`
   - Injects PARTITION, CONCAT and MERGE_* operators at pipeline boundaries
   - Wires data repositories between pipelines with barrier types
4. **Query Preparation** — `sirius_engine::execute()` takes this query's `completion_handler` from its execution window and derives the future. `SiriusContext::create_query()` passes the handler to `task_creator::prepare_for_query()`, which makes it available to the query's pipeline tasks, while `sirius_scan_manager::prepare_for_query()` registers per-query scan state, builds split providers, and matches pinned-cache entries
5. **Query Start** — `task_scheduler::start_query(query)` schedules the initial scan operator; the engine waits on the future it already owns
6. **Scan Phase** — The scan manager drives split providers that pull bytes through the `io_context` (local io_uring, REST for `s3://`) and cuCascade's pinned `fs_cache`; the unified GPU scan source consumes splits and materializes GPU-ready batches into data repositories
7. **Pipeline Execution** — GPU executor threads pull tasks from the queue, acquire memory reservations, and call `execute()` on every operator in the pipeline (source through sink) on CUDA streams, then call the sink's `sink()` to push results downstream
8. **Task Creation** — After each task completes, the task creator is notified to schedule downstream consumers based on data availability in ports
9. **Memory Management** — Downgrade executors monitor memory pressure and spill GPU data to host or disk, and host data to disk, when thresholds are exceeded
10. **Completion** — A query-terminal pipeline signals the completion future when it transitions to finished; the GPU task epilogue may also signal it safely
11. **Result Extraction** — The main thread extracts the result from the result collector; on the transparent path `PhysicalSiriusExecution` returns it to DuckDB's executor

## Key Source Files

| File | Role |
|------|------|
| `src/sirius_context.hpp` | Ownership hierarchy, subsystem lifecycle |
| `src/transparent/` | Transparent interception: optimizer hooks, `PhysicalSiriusExecution`, source policy, CPU replay |
| `src/sirius_extension.cpp` | Extension registration, table functions, config |
| `src/sirius_interface.cpp` | DuckDB-facing API, query lifecycle |
| `src/sirius_engine.cpp` | Pipeline construction, execution orchestration |
| `src/planner/sirius_physical_plan_generator.cpp` | Logical-to-physical plan translation |
| `src/pipeline/task_scheduler.hpp` | Top-level executor (owns GPU executors) |
| `src/pipeline/gpu_pipeline_executor.hpp` | Per-GPU task executor |
| `src/creator/task_creator.hpp` | Task creation and scheduling |
| `src/op/scan/sirius_gpu_scan_operator.hpp` | Unified GPU scan source operator |
| `src/op/scan/gpu_ingestible.hpp` | Per-format split materialization (parquet, duckdb-native) |
| `src/scan_manager/sirius_scan_manager.hpp` | Per-scan preparation, split providers, I/O ownership |
| `src/io/` | Sirius I/O glue (path resolution, ioctx selection, parquet helpers, S3 credentials and scoping); the I/O layer itself (uring / native HTTP/1.1 REST backends, `fs_cache`) is cuCascade's `cucascade::io`, documented in the doc comments of its headers under `cucascade/include/cucascade/io/` |
| `src/downgrade/downgrade_executor.hpp` | Memory spilling |
| `src/memory/sirius_memory_reservation_manager.hpp` | Memory management |
