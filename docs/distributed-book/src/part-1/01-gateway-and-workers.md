# The gateway and the workers

Four GPUs in one machine, or sixteen in four machines, are to answer one `SELECT`. Three kinds of
process make that work: a gateway that every statement passes through, one worker per GPU that
plans and runs the statement, and the client that typed it.

```mermaid
flowchart LR
    C["Client<br/>DuckDB shell"] -->|SQL| G["Gateway, CPU only<br/>binds, queues, numbers<br/>restarts the workers<br/>after a failure"]
    G -.->|rows| C
    subgraph W["Workers, one per GPU"]
        direction TB
        W0["Worker 0<br/>returns the result"]
        W1["Worker 1<br/>plans and runs"]
        WN["Worker N-1<br/>this node or another"]
        W0 <-->|exchange| W1
        W1 <-->|exchange| WN
    end
    G -->|"each statement,<br/>over Quack"| W
    W -.->|"each worker scans<br/>its own share"| P[("Parquet<br/>same path on<br/>every node")]
```

*The gateway is the one piece every statement passes through. Workers exchange rows directly with each other, and each worker reads its own share of the files.*

| Part | What it does | What it does not do |
|----|----|----|
| **Gateway** | Orders statements across all clients, binds each statement that reads no table and no file before any worker sees it (the coordinator), gives each query a number, sends it to every worker in parallel, passes on worker 0's result, keeps the DDL log, checks the workers' health, restarts them after a failure. | It does not cut a plan into stages or execute queries: the workers do. |
| **Worker** | Plans the statement with DuckDB and Sirius, rewrites the plan for distribution, scans its share, exchanges rows with the other workers, runs every operator on its GPU. | It does not decide a read's distributed plan alone: worker 0 describes it, every worker builds that description, and the workers compare what they built before any row moves. |
| **Launch scripts** | `sirius_gateway.sh`, `sirius_node.sh`, `sirius_worker.sh`, `sirius_client.sh`, `sirius_slurm.sbatch`: start the processes, register workers with the gateway, restart a worker that exits. |  |

> **The one rule everything follows from:** every worker must run the same statements, in the same
> order, with the same query numbers. Exchange streams are numbered by query, so workers that
> disagree on the number could not find each other's data. The gateway exists to guarantee this.

Source: [`distributed-gateway.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-gateway.md), [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md)
