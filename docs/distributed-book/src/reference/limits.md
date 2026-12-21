# Limits

Before you plan a workload on d-Sirius, check it against this list. A query that the plan rewrite
does not know is refused with an error; it never returns a wrong answer.

## Queries that are refused

- A DuckDB table (only Parquet through `read_parquet` is split), a `read_parquet` of one remote URI,
  and a remote table of fewer files than workers.
- `ORDER BY` on an expression; `COUNT(DISTINCT)` with grouping sets; grouped `STDDEV_SAMP` and
  ungrouped `COUNT(DISTINCT)` (their partial results are nested columns, which the wire does not
  carry).
- A nested-loop join that emits unmatched build rows (`RIGHT`, `OUTER`, `RIGHT_SEMI`, `RIGHT_ANTI`).
- A window function, `filename` or `file_index` of a split table, and any operator the rewrite does
  not know.
- `PREPARE` and `EXECUTE` through the gateway, and the functions that run SQL from a string.

## How it runs

- **One statement at a time** for the whole gateway, across all clients. A read whose rows the
  gateway passes on holds the turn until the client has read them.
- **One connection per process** runs distributed queries.
- **Every worker needs the same files and the same configuration.** Nothing copies data or settings
  between workers.
- **Recovery restarts every worker.** A lost peer or a failed transport is not repaired, and nothing
  reconnects. Only a read runs again, once.
- **Some buffers cannot spill:** arrivals before their consumer's pipeline is set, and batches of a
  stream that is not attached yet. An ordered gather's waiting batches spill, but its one task
  brings them all back to the GPU at once. Sends block once a worker's queued sends exceed 1 GiB.
- **A Bloom merge blocks** a GPU worker thread until every worker's contribution arrives. A sort
  sample no longer does.
- **Ring memory grows with the number of workers:** each peer has a fixed share of the receive ring
  (18.3 GiB per GPU at 72 workers with the sizes for NVLink between nodes). The documents report no
  run above 16 workers: grow in steps and check the path lines at each step.
- **The gateway cannot kill a registered worker.** One that hangs with its port open is reported as
  late while a statement runs, which then ends at its timeout; the health monitor finds it once no
  statement runs.
- **Nothing builds or tests `gateway/` in CI,** and the one-worker-per-process tests need several
  GPUs and run only on developer machines.

Source: [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md), "Limits" and "The plan rewrite"; [`distributed-gateway.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-gateway.md), "Limits"
