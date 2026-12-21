# Glossary

The documents, the commands and the logs use these words. Ten carry most of the meaning.

| Word | Meaning |
|----|----|
| **Worker** | One Sirius process (DuckDB with the Sirius extension) on one GPU. Workers are numbered from 0. Worker 0 returns the result of every query. The experimental branch called it a rank. |
| **Node** | A GPU machine. `sirius-node` starts one worker per GPU on it. |
| **Gateway** | A CPU-only DuckDB with the `sirius_gateway` extension. It is the one SQL endpoint: it puts statements in order, numbers the queries, sends them to every worker, and restarts the workers when something fails. It needs no GPU. |
| **Coordinator** | The part of the gateway that takes each statement from its text to its end: it binds it, queues it, runs it and passes the result on. For a read it has worker 0 describe the distributed plan and gives that description to every worker (the *shared plan*). |
| **Client** | A DuckDB shell attached to the gateway. Its statements run on the workers. |
| **Quack** | The DuckDB protocol (its `quack` extension) that clients use to reach the gateway, and that the gateway uses to reach each worker. |
| **Exchange** | The pair of plan operators `EXCHANGE_SINK` and `EXCHANGE_SOURCE` that move rows from one worker to others. Four modes: hash, range, broadcast, gather. |
| **NIXL** | The transfer library the exchange is built on (with a UCX backend). It writes GPU memory of one worker into GPU memory of another. |
| **DDL log** | The statements the gateway keeps (views, `SET`, `INSERT` …) and runs again on restarted workers. |
| **Fail-stop** | The failure rule: when a worker or the transport is lost, nothing is repaired in place. Every worker restarts, and a read that lost a worker runs again once. |

## Twelve more words

| Word | Meaning |
|----|----|
| **Frame, ring, credit** | Each worker has a send ring and a receive ring of fixed-size frames (8 MiB by default). A credit is the right to fill one frame of a peer's receive ring. |
| **NVLink between nodes (MNNVL)** | On GB200 NVL systems, GPUs on different nodes of one NVLink domain reach each other's memory over NVLink. |
| **TCP lanes** | The path between hosts that NVLink does not connect: several parallel TCP connections per worker. |
| **Dynamic filter** | A filter built from one side of a join while the query runs, and applied early to the other side's scan, so fewer rows are read and moved. Across workers it is a Bloom filter. |
| **Spill** | Data moved out of GPU memory to host memory, and from there to disk, when memory runs short. |
| **Build side, probe side** | A hash join keeps one input in a hash table (the build side) and streams the other past it (the probe side). |
| **Row group** | A Parquet file is stored as a sequence of row groups, each readable on its own. Scans are divided among workers by row group. |
| **Cold, warm** | In a benchmark each query runs twice in a row: "cold" is its first run in the job, "warm" its second. |
| **Cluster** | In the commands and settings, the name of one gateway and its set of workers (`SIRIUS_CLUSTER`; `default` if not set). |
| **Gateway console** | The DuckDB shell that `pixi run sirius-gateway` opens. Administrative calls such as `sirius_gateway_drop_worker` run there. |
| **UCX, `cuda_ipc`** | UCX is the communication library under NIXL. `cuda_ipc` is its transport that copies directly between two GPUs; it needs the two GPUs to have peer access to each other. |
| **GB200, NVL4, NVL72** | The hardware the documents' measurements come from. NVL4 is one node with 4 GPUs and 2 Grace CPU sockets. NVL72 is one rack of 18 such nodes in one NVLink domain. |
