# Run SQL and look at the cluster

The cluster is up and `pixi run sirius-client` shows a DuckDB prompt. Tables are views over Parquet
files, and every query and DDL statement you type runs on every worker.

```sql
CREATE VIEW lineitem AS FROM read_parquet('/data/tpch/lineitem/*.parquet');
SELECT l_shipmode, count(*) FROM lineitem GROUP BY ALL;   -- every worker runs it; worker 0 answers
FROM sirius_gateway_status();                             -- one row per worker, on the gateway
```

- The first statement waits until `gateway.min_workers` workers have registered (for at most
  `gateway.join_wait` seconds), then starts them. Set `min_workers` to the number of workers you
  expect: a worker that registers after the first statement restarts every worker.
- `sirius_gateway_status()` is the first thing to look at. It has one row per worker with its state,
  the cluster's state and `error`, and each worker's `last_error`. Its columns are
  `worker, name, registered, pid, gpu, host, uri, state, cluster, error, last_error, last_query_id, running_query_id, queued, health, worker_query`.
- For SQL with string literals pass a file (`pixi run sirius-client < queries.sql`) or call
  `pixi run scripts/sirius_client.sh -c "..."`: a pixi task drops quotes inside its arguments.
- Stop: Ctrl-D on the gateway's console, Ctrl-C on a node. With Slurm, `scancel` the job.

## Where things are

| Path | What |
|----|----|
| `~/.sirius/gateways/<cluster>/gateway.conf` | The gateway's address, token, TLS fingerprint and id. Nodes read it again every 10 s |
| `~/.sirius/gateways/<cluster>/ddl.sql` | The DDL log, replayed on every start of the workers. Remove the folder before a run that must not replay the last run's views |
| `/tmp/sirius_node_<user>_<cluster>/worker_<port>/worker.log` | The output of each worker's process, on its node; `register.log` beside it has the gateway's answers |
| `log/sirius_<date>.log` in the folder the node was started in, or `$SIRIUS_WORKER_LOG_ROOT/<host>-<port>/` | The engine log, where the `exchange:` lines are: one file shared by all workers, or one folder per worker when `SIRIUS_WORKER_LOG_ROOT` is set (the Slurm launcher sets it) |
| `/tmp/sirius_gateway_<user>_<cluster>` | Logs of workers the gateway started itself |

These folders hold the gateway's token: delete them when done.

Source: [`distributed-quickstart.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md), "Run" and "What the gateway keeps"
