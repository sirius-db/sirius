# Code map and tests

To change d-Sirius you need to know where each part lives and which tests cover it.

## Files, by role

| Path | Role |
|----|----|
| `src/planner/distributed_plan.*` | The plan rewrite, the plan description and its check, each worker's share of a table's files |
| `src/op/sirius_physical_exchange_{sink,source}.*` | The two exchange operators |
| `src/exchange/wire.*`, `batch_io.*` | Batch layout on the wire; sending and landing a batch |
| `src/exchange/transport.*`, `messages.*` | Credits, landing, end of stream, failure |
| `src/exchange/fabric.*`, `nixl_fabric.*`, `fabric_memory.*`, `path_choice.*` | Rings, the NIXL fabric and its start-up, fabric memory for NVLink, the choice of path per peer |
| `src/exchange/exchange_service.*`, `all_gather.*`, `distributed_session.*` | A process's end of every exchange; collectives; query numbering, abort and retire |
| `src/op/distributed/` | What operators need from other workers: sort boundaries from every worker's sample, the Bloom merge |
| `src/exchange/worker_control.cpp` | `sirius_worker_info()`, `sirius_worker_exit()`, `sirius_worker_cancel()`, `sirius_worker_describe()` and `sirius_worker_use_plan()`, which the gateway calls |
| `gateway/src/statement_router.cpp`, `coordinator.cpp`, `shadow_catalog.cpp` | The gateway: routing; a statement's life, the passed-on result, the retry and the health monitor; the gateway's copy of the catalog and the bind |
| `gateway/src/gateway_state.cpp`, `statement_dispatcher.cpp`, `worker_supervisor.cpp` | Turn, query numbers, DDL log, registry and joins; the fan-out and the cancel ladder; starting and probing workers |
| `scripts/sirius_gateway.sh`, `sirius_node.sh`, `sirius_worker.sh`, `sirius_client.sh`, `sirius_slurm.sbatch` | The launchers behind the pixi tasks |
| `scripts/launcher_env.sh`, `sirius_net.sh`, `sirius_distributed_config.py`, `sirius_worker_cpus.py` | UCX defaults, address and interface choice, reading `sirius.distributed`, each worker's CPUs |

`scripts/distributed_run_sql.sh` is the one-host launcher without a gateway;
`distributed_test_nixl.sh` and `distributed_test_nixl_pairs.sh` run the transport tests on several
GPUs and on two nodes.

**To add a distributed behaviour** you add an implementation under `src/op/distributed/`, an
interface beside the operator if none fits, and a case in `distribute_plan()`, which also records
the decision in the plan description. You do not add an operator class.

## Tests, by tag

| Test tag or file | Covers |
|----|----|
| `[exchange][wire]`, `[exchange][batch_io]`, `[exchange][transport]` | Frames, credits, shuffled notifications, no room, failed writes, over an in-process loopback fabric |
| `[exchange][operators]`, `[exchange][collectives]`, `[exchange][byte_range]` | The four modes, ordered gather, all-gather, distributed sort sample, scan shares |
| `[exchange][planner]`, `[planner][one_worker_parity]` | Where exchanges go, refusals, the description check; one peer plans like none |
| `[exchange][nixl]`, `[exchange][path]` | Two workers in one process over NIXL; the path rule |
| `[nixl_multiprocess]`, `[nixl_bandwidth]`, `[nixl_pairs]` (hidden) | One worker per process and GPU: `pixi run scripts/distributed_test_nixl.sh 4`; GPU pairs on two nodes |
| `gateway/test/sql/*.test` | The gateway on CPU workers: fan-out, fail-stop, registry, joins, DDL log and replay, autostart, the coordinator, the catalog copy |
| `gateway/test/sql/distributed/*.test` | Queries on two GPU workers, each answer compared with DuckDB's: aggregates, joins, sorts, a pinned table, a cancel |

`pixi run build-distributed-tests` builds the unit tests of distributed execution.
`pixi run test-distributed` runs them with the gateway's SQL tests on CPU workers and the script
tests; `pixi run test-distributed-sql` runs the SQL tests on two GPU workers and needs one GPU.

Source: [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md), "Files" and "Tests"; [`distributed-gateway.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-gateway.md), "Files" and "Tests"
