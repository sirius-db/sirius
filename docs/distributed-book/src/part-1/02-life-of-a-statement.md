# Life of a statement

A client types `SELECT l_shipmode, count(*) FROM lineitem GROUP BY ALL;` into a DuckDB shell that is
attached to the gateway. Four workers must run that statement together, under the same query
number. What does the gateway do before the first worker sees it, and what comes back?

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant W0 as Worker 0
    participant W as Workers 1 to N-1
    C->>G: SQL statement
    Note over G: route, bind (if it reads no table or file), wait for the turn
    G->>W0: describe the plan (a read)
    W0-->>G: description
    G->>W0: description for K, then query K and the SQL
    G->>W: description for K, then query K and the SQL
    W0->>W: exchange rows
    W->>W0: exchange rows
    W-->>G: done
    W0-->>G: result
    G-->>C: result rows
```

*One statement, top to bottom. The gateway holds the turn from before worker 0 describes the plan until worker 0's result is back or, for a read whose rows it passes on, until the client has read them.*

1. **Route.** Quack hands the client's statement to the gateway's router. Most statements are
    rewritten to run on every worker. A few stay on the gateway, and a few are refused (table
    below).
2. **Bind.** The coordinator binds a statement that reads no table and no file on the gateway's own
    copy of the catalog, which it keeps from the DDL log. Such a statement with an error of its own
    (its syntax, a wrong column) is refused here and reaches no worker. A statement that names a
    table, a file or a view over either is not bound, since the files are on the workers' hosts: its
    errors come from the workers. Nothing is bound before the workers first start.
3. **Wait for the turn.** The gateway runs one statement at a time, in arrival order across all
    clients, so every worker sees the same order.
4. **Number, share the plan, send.** The gateway takes the next query number K. For a read, worker
    0 first describes its distributed plan (`sirius_worker_describe`), and every worker is given
    that description for K (`sirius_worker_use_plan`). The gateway then sends
    `SET sirius_distributed_query_id = K` and the statement to every worker in parallel. The workers
    must run together: they wait on each other inside the exchanges.
5. **Return and record.** When every worker has answered without an error, worker 0's result goes
    to the client; the rows of a read that the gateway bound are passed on as they come. A statement
    that succeeded on every worker and changes state (DDL, `INSERT`, `COPY`, `SET`, `CALL`,
    `ATTACH`) is added to the DDL log.

`FROM sirius_gateway_queries()` shows each statement's phase, attempts and failure. On the gateway's
console, `SET GLOBAL sirius_gateway_coordinator = false` turns the coordinator and the shared plan
off: each worker then decides its own plan, and the workers compare before they run.

| Statement | Where it runs |
|----|----|
| Queries, DDL, `INSERT`, `COPY`, ordinary `SET` | Every worker |
| `sirius_gateway_status()`, `sirius_gateway_log()`, `sirius_gateway_queries()` | The gateway |
| `BEGIN`, `COMMIT`, `ROLLBACK` | The client's own gateway session. Each statement still commits on the workers as it runs |
| `SET` of a setting the gateway controls (`sirius_exchange_*`, `enable_duckdb_fallback`, `gpu_execution`, the query number) | Refused |
| `PREPARE`, `EXECUTE` | Refused: a prepared plan keeps the query number it was planned with |
| `query`, `query_table`, `json_execute_serialized_sql` | Refused: each runs SQL from a string, which the router does not read |
| Other `sirius_gateway_*`, `quack_*`, `sirius_worker_*` calls | Refused from clients: gateway console only. The exception is `sirius_gateway_add_worker` and `sirius_gateway_drop_worker` when the gateway was started without workers of its own, so that nodes can register theirs |

Things that surprise newcomers, all consequences of the workers sharing one session each:

- A client's `SET` reaches every client's later statements, and is replayed after a restart.
- `CREATE TABLE` and `INSERT` give one copy of the rows per worker. Use views over `read_parquet`
  for data that must be split.
- `now()` and `random()` evaluate on each worker. A `ROLLBACK` does not undo what ran on the
  workers.

Source: [`distributed-gateway.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-gateway.md), "How a statement runs", "The coordinator", "Shared plan" and "Routing"
