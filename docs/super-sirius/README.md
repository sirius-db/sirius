# Super Sirius Documentation

Super Sirius is the task-based GPU execution engine in Sirius. It uses `namespace sirius` and a pipelined, multi-threaded architecture that partitions work across GPU and CPU thread pools.

Once the extension is loaded, GPU execution is **transparent** — users write plain SQL and supported queries automatically execute on the GPU. Unsupported queries silently fall back to CPU, except `s3://` scans and when `enable_duckdb_fallback` is `false`. The explicit `CALL gpu_execution('...')` function is still available but no longer required.

```sql
-- Just load the extension; sirius.yaml is optional (see Configuration).
LOAD 'sirius.duckdb_extension';

-- Plain SQL — transparently executed on GPU:
SELECT l_returnflag, SUM(l_quantity) FROM lineitem GROUP BY l_returnflag;
```

## Table of Contents

| Document | Description |
|----------|-------------|
| [Architecture Overview](architecture-overview.md) | Component diagram, thread model, ownership hierarchy, execution lifecycle |
| [Concurrent Queries](concurrent-queries.md) | Admission, maintenance, settings, error isolation, memory progress and qualification scope |
| [Query Lifecycle](query-lifecycle.md) | Per-query submission guards, work leases, spill borrows and retirement barriers |
| [Execution Flow](execution-flow.md) | End-to-end query trace with file:line references |
| [Physical Plan Generation](physical-plan-generation.md) | Logical-to-physical mapping, pipeline construction, splitting rules |
| [Parquet Output](parquet-output.md) | COPY directory export, parallel writing, ordering, and failure cleanup |
| [Operators](operators.md) | All physical operators: interface, GPU implementation, cuDF APIs |
| [Expression Evaluator](expression-executor.md) | `expression_evaluator`, Sirius AST hierarchy, GPU expression translator, cuDF AST |
| [Pipeline Execution](pipeline-execution.md) | GPU executor, task scheduling, completion, OOM handling, per-task-device contract under SCHED-RR |
| [Task Creator](task-creator.md) | Task creation: hint chain, per-operator scheduling behavior |
| [Scan](scan.md) | Scan subsystem: unified GPU scan operator, `gpu_ingestible` (parquet + DuckDB-native + iceberg), scan manager, pinned tables, DuckDB-native decode, iceberg deletes and deletion vectors, row-group pruning, and how Sirius uses cuCascade's IO layer (local io_uring, native HTTP/1.1 REST reactors with kTLS or user-space TLS, single-GPU local cuFile reads, `fs_cache`) |
| [Scan Contracts](scan-contracts-design.md) | How scans verify their inputs, protect native reads during checkpoints, and decide whether CPU fallback is allowed |
| [Memory Management](memory-management.md) | cuCascade tiers, reservations, downgrade executor |
| [Data Management](data-management.md) | Data batches, repositories, ports, barrier semantics |
| [Streaming Sessions](streaming-sessions.md) | Fragment boundaries for distributed queries: `exec::batch_stream`, streaming source/sink, the id-addressed `stream_session` |
| [Streaming Fragments](streaming-fragments.md) | Building and running one fragment: `stream_bind_catalog`, `exec::streaming_fragment`, and the embedder API (`sirius::ffi::Context` plus `Fragment`) |
| [Data Size Estimation](data-size-estimation.md) | Runtime projection of the total bytes that will reach an operator's input port |
| [Configuration](configuration.md) | sirius_config, operator_params, SET variables |
| [Optimizations](optimizations.md) | Performance optimizations with PRs, code paths, configs |
| [Compressed Pinning](compressed-pinning.md) | Simpatico-compressed pin_table on host/GPU tiers — which tier to compress on, plan selection vs the H2D link, GB300 SF1000 results |
| [Compressed Materialization](compressed-materialization.md) | Value-preserving narrow integer and DECIMAL carriers, restoration boundaries, and pin-cache invariants |
| [Distributed Onboarding](distributed-onboarding.html) | For newcomers: one page that summarizes the distributed documents below, how a query runs across ranks and how to start, with a shorter [slide set](distributed-onboarding-slides.html). Both are HTML files to open in a browser |
| [Distributed Quick Start](distributed-quickstart.md) | Sirius on several machines in three commands: `sirius-gateway`, `sirius-node` and `sirius-client`, the `sirius.distributed` config section, recovery, Slurm and troubleshooting |
| [Distributed Experiments](distributed-experiments.md) | Notes for agents running benchmarks on NVL4 and NVL72 nodes, under Slurm: rules, preflight, configs, one arm end to end, validating answers, dataset layout, reference numbers and known failures |
| [Distributed Experiments without Slurm](distributed-experiments-no-slurm.md) | A benchmark on one or several machines Slurm does not schedule, from an empty account: requirements, build, machine checks, one script that starts the gateway and the ranks and stops them, checking the answers, and what to do when it goes wrong |
| [Distributed Experiments on AWS g7e Instances](distributed-experiments-aws.md) | The same on one AWS `g7e` instance, without Slurm or NVLink: launch, instance storage, build, dataset generation, a config sized from the machine, checking the result, reference numbers at SF3000, and why scans there are bound by the disks |
| [Distributed Gateway](distributed-gateway.md) | One SQL endpoint over Quack for every rank: routing, query numbers, the DDL log, spawned and registered ranks, fail-stop and the cancel ladder |
| [Distributed Execution](distributed-sirius.md) | One query across processes and GPUs: `EXCHANGE_SINK`/`EXCHANGE_SOURCE`, the NIXL transport with per-peer credits, the plan rewrite, Bloom filters merged across ranks, and running TPC-H Q12 on 4 GPUs |
| [GDS Runbook](gds-runbook.md) | Running the ranks with `scan_manager.backend: gds`: config and environment, the log lines that prove GDS reads, and what to do when a storage NIC stops delivering data |
| [Multi-GPU Architecture](multi-gpu-architecture.md) | How Sirius executes SQL across every GPU on a node — tiers, pin tables, ready-device scheduling, cross-GPU transfers, downgrade, concurrency invariants |
| [Late Materialization](late-materialization.md) | Carrying a pin-order rowid instead of wide column values — the scan/port pair, group-by-rowid rides, riders, the pin-time uniqueness proof, the `enable_late_materialization` setting, and deferral thresholds |
| [Dynamic Filters](dynamic-filters.md) | Ordered hash-build publication, zone-map/IN-list/Bloom consumers, multi-GPU replicas, join-edge (SIP) endpoint placement, and the refinement design that remains future work |
| [Debugging](debugging.md) | Practical guide to debugging crashes and races — building/running with ASan & TSan, the `tsan.supp` file, and capturing/inspecting core dumps with gdb |

## Suggested Reading Order

1. **Architecture Overview** — understand the component layout and thread model
2. **Execution Flow** — trace a query end-to-end through the system
3. **Physical Plan Generation** — how DuckDB logical plans become Sirius pipelines
4. **Operators** — what each operator does on the GPU
5. **Expression Evaluator** — how expressions are evaluated on GPU
6. **Pipeline Execution** — how tasks are dispatched and executed
7. **Task Creator** — how the system decides when to create tasks
8. **Scan** — how data enters the system from storage
9. **Memory Management** — GPU memory tiers, reservations, spilling
10. **Data Management** — data batch lifecycle and port wiring
11. **Configuration** — tuning knobs and runtime settings
12. **Optimizations** — performance improvements and their mechanisms
