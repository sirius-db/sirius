# Failures and recovery

A worker's process dies in the middle of a query: the kernel killed it, or its node went away. The
other workers wait for rows that will never come. What happens to that query, to the next one, and
to the views the client had created?

The design is **fail-stop**. A worker's exchange peers are fixed once it connects, so a worker
process belongs to one set of workers only. Anything that may leave the workers out of step marks
the cluster `failed`, and the next statement restarts every worker and replays the DDL log. One
thing is tried again: a read that lost a worker runs once more on restarted workers. The cluster's
state is one of `stopped`, `starting`, `ready`, `failed`.

```mermaid
stateDiagram-v2
    [*] --> stopped
    stopped --> starting: statement
    starting --> ready: joined
    starting --> failed: start failed
    ready --> failed: worker or exchange lost
    failed --> starting: next statement
```

*The cluster state that `sirius_gateway_status()` reports. The next statement after a failure restarts every worker and replays the DDL log: there is no path from `failed` back to `ready` without that. After `sirius_gateway_stop`, a statement no longer starts the workers: only `sirius_gateway_start` or `sirius_gateway_restart` does.*

| Event | What happens |
|----|----|
| A query fails on one worker (an error) | That worker tells its peers and the query is aborted on every worker. The next query runs normally. |
| A statement fails on every worker | The client gets the error with its root cause. The workers keep serving. |
| The gateway refuses a statement when it binds it | The client gets the error. No worker saw the statement. |
| A worker dies during a statement | The cluster is `failed`. A read runs again once on restarted workers (`sirius_gateway_read_retries`); a statement that changes state fails, since some workers may have made the change. The next statement restarts every worker and replays the DDL log. |
| A worker dies between statements | Its node starts it again (after 1 s, doubling up to 30 s). Before each statement the gateway probes every worker's port for 2 s, and a monitor calls every worker every 5 s. A worker that is down, or that its node has restarted, makes the gateway restart every worker and replay the DDL log before the statement runs. |
| A worker stops answering | During a statement it is reported as late in `sirius_gateway_status()`, and the statement goes on until its timeout. With no statement running it is lost after `sirius_gateway_health_timeout` (60 s by default). |
| The gateway restarts | Start it again. Nodes register their workers again within 10 s, and the first statement restarts every worker and replays the saved `ddl.sql`. |
| A statement runs too long | After `gateway.statement_timeout` (3600 s by default) the gateway cancels it on every worker. The workers keep serving if they stop in time. |
| A node is added | Start `sirius-node` on it. Every worker restarts at the next statement. |
| A node is removed | Its workers stay registered and every restart fails until they are dropped on the gateway's console: `CALL sirius_gateway_drop_worker('<host>:<port>')`. |

> Statements that carry credentials (`CREATE SECRET`, a `SET` of a token or key) are not written to
> the saved `ddl.sql`. They are replayed when only the workers restart, and lost when the gateway
> itself restarts: run them again then, or put them in `sirius_gateway_worker_init`.

Source: [`distributed-gateway.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-gateway.md), "Failures and cancellation"; [`distributed-quickstart.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md), "Recovery"
