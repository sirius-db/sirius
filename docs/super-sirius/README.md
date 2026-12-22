# Super Sirius Documentation

Super Sirius is the task-based GPU execution engine in Sirius. It uses `namespace sirius` and a pipelined, multi-threaded architecture that partitions work across GPU and CPU thread pools.

Once the extension is loaded, GPU execution is **transparent** — users write plain SQL and supported queries automatically execute on the GPU. Unsupported queries silently fall back to CPU, except `s3://` scans and when `enable_duckdb_fallback` is `false`. The explicit `CALL gpu_execution('...')` function is still available but no longer required.

```sql
-- Just load the extension; sirius.yaml is optional (see Configuration).
LOAD 'sirius.duckdb_extension';

-- Plain SQL — transparently executed on GPU:
SELECT l_returnflag, SUM(l_quantity) FROM lineitem GROUP BY l_returnflag;
```

## Where to start

Read [Architecture Overview](architecture-overview.md) first, then the docs for the area you are
working on. The docs hold contracts, invariants and rationale; code details in them (names,
defaults, call order) can lag the source, so check those against the code.

| Area | Code | Docs |
|------|------|------|
| Components, ownership, threads | [`src/sirius_context.hpp`](../../src/sirius_context.hpp), [`src/sirius_context.cpp`](../../src/sirius_context.cpp), [`src/sirius_engine.hpp`](../../src/sirius_engine.hpp), [`src/sirius_engine.cpp`](../../src/sirius_engine.cpp) | [Architecture Overview](architecture-overview.md) |
| Query entry, transparent interception, CPU fallback | [`src/transparent/`](../../src/transparent/), [`src/sirius_interface.hpp`](../../src/sirius_interface.hpp), [`src/sirius_interface.cpp`](../../src/sirius_interface.cpp) | [Execution Flow](execution-flow.md) |
| Concurrent queries, admission, query lifetime | [`src/exec/query_admission.hpp`](../../src/exec/query_admission.hpp), [`src/exec/query_lifecycle_registry.hpp`](../../src/exec/query_lifecycle_registry.hpp) | [Concurrent Queries](concurrent-queries.md), [Query Lifecycle](query-lifecycle.md) |
| Logical-to-physical plans, pipeline construction | [`src/planner/`](../../src/planner/) | [Physical Plan Generation](physical-plan-generation.md) |
| Physical operators | [`src/op/`](../../src/op/) | [Operators](operators.md) |
| Expressions | [`src/expression_evaluator/`](../../src/expression_evaluator/), [`src/expression/`](../../src/expression/) | [Expression Evaluator](expression-executor.md) |
| Task scheduling, GPU executors | [`src/pipeline/`](../../src/pipeline/) | [Pipeline Execution](pipeline-execution.md), [Data Size Estimation](data-size-estimation.md) |
| Task creation | [`src/creator/`](../../src/creator/) | [Task Creator](task-creator.md) |
| Scans and I/O | [`src/op/scan/`](../../src/op/scan/), [`src/scan_manager/`](../../src/scan_manager/), [`src/io/`](../../src/io/) | [Scan](scan.md), [Scan Contracts](scan-contracts-design.md), [Lake Scan Request](lake-scan.md) |
| Dynamic filters | [`src/op/dynamic_filter/`](../../src/op/dynamic_filter/) | [Dynamic Filters](dynamic-filters.md) |
| Late materialization | [`src/late_mat/`](../../src/late_mat/) | [Late Materialization](late-materialization.md) |
| Memory tiers, reservations, spilling | [`src/memory/`](../../src/memory/), [`src/downgrade/`](../../src/downgrade/) | [Memory Management](memory-management.md) |
| Data batches, repositories, ports | [`src/data/`](../../src/data/) | [Data Management](data-management.md) |
| Compression | [`src/compression/`](../../src/compression/) | [Compressed Pinning](compressed-pinning.md), [Compressed Materialization](compressed-materialization.md) |
| Multiple GPUs on one node | cross-cutting | [Multi-GPU Architecture](multi-gpu-architecture.md) |
| Distributed execution | [`src/exchange/`](../../src/exchange/), [`gateway/`](../../gateway/) | [Distributed Quick Start](distributed-quickstart.md), [Distributed Execution](distributed-sirius.md), [Distributed Gateway](distributed-gateway.md) |
| Fragments, streaming, embedder API | [`src/exec/`](../../src/exec/), [`src/sirius_ffi.cpp`](../../src/sirius_ffi.cpp) | [Streaming Sessions](streaming-sessions.md), [Streaming Fragments](streaming-fragments.md) |
| Parquet `COPY` output | [`src/output/`](../../src/output/) | [Parquet Output](parquet-output.md) |
| Configuration and settings | [`src/config/`](../../src/config/), [`src/sirius_config.hpp`](../../src/sirius_config.hpp), [`src/sirius_config.cpp`](../../src/sirius_config.cpp) | [Configuration](configuration.md) |
| Telemetry | [`src/telemetry/`](../../src/telemetry/) | [Quent Telemetry](quent-telemetry.md) |
| Performance work | cross-cutting | [Optimizations](optimizations.md) |
| Sanitizers, core dumps | tooling | [Debugging](debugging.md) |
