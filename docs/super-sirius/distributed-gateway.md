# Distributed gateway: one SQL endpoint for every worker

A [distributed query](distributed-sirius.md) needs every worker to run the same statements, in the
same order, with the same query numbers. The gateway does that for its clients. A client attaches
to one DuckDB endpoint over [Quack](https://duckdb.org/docs/2.0/quack/overview) and runs plain
SQL. The gateway sends each statement to every worker, one statement at a time, and returns worker 0's
result. The workers still plan and execute; the gateway orders, numbers, guards and restarts them.

```mermaid
flowchart LR
    C1["Client"] --> G
    C2["Client"] --> G
    G["Gateway (CPU DuckDB + sirius_gateway): router, FIFO, query numbers, DDL log"] -->|"one Quack session per worker"| R0["Worker 0: DuckDB + Sirius, GPU"]
    G --> R1["Worker 1"]
    G --> RN["Worker N-1"]
    R0 <-->|NIXL exchange| R1
    R1 <-->|NIXL| RN
```

## Gateway, not coordinator

Like a query coordinator, the gateway is the process clients connect to, and it returns the
result. In between it only forwards the statement:

| | A coordinator | The gateway |
|---|---|---|
| Planning | Splits the plan into stages and schedules them | None. It parses a statement to route it, and each worker plans the whole statement |
| What a worker gets | A task of its own, over specific input files | The client's statement and a query number, the same text for every worker |
| Input files | The coordinator picks them | Each worker takes its share, from its number among the workers, so every worker must see the same files |
| Result | Collects it from the workers | Returns worker 0's result. The workers have combined rows among themselves, and the gateway is not on that path |
| Failure | Can run a failed task again | Fail-stop: the statement fails. If the workers may be out of step, the next statement restarts every worker and replays the DDL log |

## Quick path

For several machines, follow the [distributed quick start](distributed-quickstart.md):
`pixi run build-distributed` on every machine, then `pixi run sirius-gateway`,
`pixi run sirius-node` on each GPU machine, and `pixi run sirius-client`.

**One machine.** The gateway can start its workers itself, worker i on GPU i, or on entry i of its
own `CUDA_VISIBLE_DEVICES` when that is set:

```bash
pixi run build-distributed     # Sirius and the gateway
pixi run sirius-gateway 4      # 4 workers on this machine; serves clients on port 9494
pixi run sirius-client         # in another shell
```

```sql
CREATE VIEW lineitem AS FROM read_parquet('/data/tpch_sf1000/lineitem/*.parquet');
SELECT l_shipmode, count(*) FROM lineitem GROUP BY ALL;   -- every worker runs it; worker 0 answers
```

The gateway is a CPU-only DuckDB with `httpfs`, `quack` and `sirius_gateway`
(`make -C gateway release`, which `build-distributed` runs). A worker runs the same DuckDB and
loads Sirius as an extension, so the Sirius build itself links neither `httpfs` nor `quack`.
`scripts/sirius_gateway.sh` writes its address, token and TLS fingerprint to
`~/.sirius/gateways/<cluster>/gateway.conf`, and `sirius-client` attaches with them. Any DuckDB
with `quack` can do the same:

```sql
SET GLOBAL http_timeout = 86400;   -- Quack's TLS client stops every call at http_timeout
ATTACH 'quack:127.0.0.1:9494' AS sirius (TOKEN '<gateway_token>');
-- with TLS: (TOKEN '<gateway_token>', SSL_FINGERPRINT '<gateway_fingerprint>')
CONNECT sirius;
```

**Several machines.** With no workers of its own (the default), the gateway lets workers register
themselves (`sirius_gateway_allow_join`). On each node, `scripts/sirius_node.sh` runs one worker
per GPU, each under `scripts/sirius_worker.sh`. That script starts the worker again whenever it
exits. Once the worker listens, it registers it with the gateway, as one of its clients
(`sirius_gateway_add_worker`), after every start of the worker, and again whenever `gateway.conf`
names a new `gateway_id`. Without a gateway, it prints the `sirius_gateway_add_worker` call (also
in `<dir>/add_worker.sql`) for the gateway's console. To run one worker yourself (systemd, tmux),
give `sirius_worker.sh` a config file; the head of the script lists what it may set.

**Listen addresses.** The gateway listens on `SIRIUS_GATEWAY_HOST`, or on this host's first address in
`SIRIUS_GATEWAY_PRIORITY_NETWORKS` (CIDRs, as StarRocks' `priority_networks`). Otherwise it
listens on the address of the default route's interface with no workers of its own, and on
127.0.0.1 with spawned workers. On an address other than loopback it serves TLS with a key pair
kept in `~/.sirius/gateways/<cluster>/tls`. A registered worker listens on its node's first
address in its `priority_networks`, by default the gateway's subnet from `gateway.conf`, and
`UCX_NET_DEVICES` defaults to that address's interface. `scripts/launcher_env.sh` defaults
`UCX_TLS` to `cuda_copy,cuda_ipc,tcp,self`: left to itself, UCX picks InfiniBand ports that GB200
hosts cannot connect through. `SIRIUS_UCX_RAILS=1` takes the host's GPU rail NICs with
`UCX_TLS=rc,sm,self,cuda_copy,cuda_ipc` by default. With `auto` staging, that profile
enables direct NIXL writes to other hosts outside the NVLink fabric. Same-host staging
uses GPU topology. Use one UCX transport profile across all workers.

## How a statement runs

1. Quack hands every client statement to `sirius_gateway_route`, which rewrites it to
   `FROM sirius_gateway_run('<statement>')`, or keeps it on the gateway (see [Routing](#routing)).
2. The statement waits for its turn: the gateway runs one statement at a time, in arrival order
   across all clients, so every worker sees the same order.
3. It takes the next query number K and sends `SET sirius_distributed_query_id = K`, then the
   statement, to every worker in parallel. The workers must run together: they wait on each other
   inside the exchanges.
4. When every worker is done it returns worker 0's result. A statement that succeeded on every worker
   and is not a `SELECT`, `EXPLAIN` or transaction statement is appended to the DDL log: DDL, but
   also `INSERT`, `COPY`, `SET`, `CALL`, `ATTACH`. A `SELECT` whose CTE is DML or a `COPY`
   changes state and is logged too, as is an `EXPLAIN ANALYZE` of a statement that changes
   state. Every entry runs again on restarted workers.

The gateway holds one Quack session per worker, and every client's statements go through it:
Sirius runs a process's distributed queries on one connection only.

**Query numbers.** Exchange streams are numbered by query, so every worker must give a query the
same number. The gateway assigns K, strictly increasing for its whole life. A worker never plans
the numbers of statements that run no distributed query (`SET`, DDL); when it plans the next one,
it retires the numbers it skipped (`exchange_service::forget_range`). A prepared statement keeps
its own. K stays below 2^44, so a
stream id keeps every bit of it.

**Catalog reads**, SELECTs whose every table is a `duckdb_*()`, `pragma_*()` or
`sirius_worker_info()` function, like those Quack sends on every client's `ATTACH`, run on Sirius
workers with `gpu_execution` off: Sirius cannot plan some of them, and fallback is off on every
worker.

## Routing

| Statement | Where it runs |
|---|---|
| Anything else | Every worker, through `sirius_gateway_run` |
| `BEGIN`, `COMMIT`, `ROLLBACK` | The client's own gateway session: one client's transaction never holds the others' statements. Each statement still commits on the workers as it runs |
| `sirius_gateway_status()`, `sirius_gateway_log()` | The gateway |
| `SET` of a setting the gateway sets on each worker (`sirius_distributed_query_id`, `sirius_exchange_*`, `enable_duckdb_fallback`, `gpu_execution`) | Refused |
| `sirius_gateway_add_worker`, `sirius_gateway_drop_worker`, with `sirius_gateway_allow_join` on (`sirius_gateway.sh` with 0 workers sets it) | The gateway: a node registers its worker. A client's token already runs any SQL on every worker |
| Other `sirius_gateway_*`, `quack_*`, `sirius_worker_*` calls anywhere in a statement, and `SET` of such settings | Refused: gateway console only. A `CALL` or `SELECT` is searched as a tree, subqueries and CTEs included. Any other statement (`CREATE TABLE AS`, `INSERT`, `COPY`, a view, a macro) is searched by name: such a name before an opening parenthesis is refused, a table's or a column's too |
| `PREPARE`, `EXECUTE` | Refused: a prepared plan keeps the query number it was planned with |
| A batch of statements that does not parse | Refused whole, with the parser's error: none of its statements runs |

## Workers

A worker is **spawned** or **registered**.

- `sirius_gateway_start(N)` spawns N workers, processes on the gateway's host. The gateway owns
  their processes and restarts them itself. A spawned worker inherits none of the gateway's open
  files beyond stdin, stdout and stderr, so a worker that outlives the gateway does not hold the
  launch script's lock.
- `sirius_gateway_add_worker` registers a worker that a launcher started on its own node. Adding it
  waits for its turn, then connects to its Quack address, retrying for up to 10 s, so a wrong
  address, token or TLS fingerprint fails right away. That probe also records the process's boot
  id. Its exchange address is checked when the workers next start. Adding the same worker again, with
  the same addresses and credentials, does nothing, and does not wait for the turn. A different
  worker under a name already registered replaces it, once its probe succeeds.
  `sirius_gateway_drop_worker` unregisters it.

Spawned workers come first, then registered ones ordered by name (by default the Quack address,
`host:port`), so which worker is worker 0 does not depend on the order the nodes registered in.

**Starting registered workers.** Until `sirius_gateway_start` or `sirius_gateway_stop` is called,
a statement that finds no workers running starts the registered ones itself, with the current
`sirius_gateway_*` settings, as `sirius_gateway_start(0)` would, then replays the DDL log. While
fewer than `sirius_gateway_min_workers` (default 1) are registered, the statement first waits for
them, without holding the turn, for up to `sirius_gateway_join_wait` seconds (default 600; 0
fails at once; at most a year). Meanwhile `sirius_gateway_status()` says "waiting for N workers
(sirius_gateway_min_workers); M are registered". A client interrupt ends the wait. If too few have
registered by then, the statement fails. While no workers run, the gateway answers the catalog
reads a client's `ATTACH` sends from its own catalog, so attaching neither waits nor starts
anything, and a node can attach to register its worker. A worker registered after the first
statement restarts every worker. A start that fails is tried again by the next statement; so is
a failed `sirius_gateway_start`, with spawned workers or with registered ones only. After
`sirius_gateway_stop`, only `sirius_gateway_start` or `sirius_gateway_restart` starts workers.

**Restart-to-join.** A worker's exchange peers are fixed once it connects, so a worker process joins
one set of workers only. A spawned worker is restarted by the gateway. For a registered worker, the
gateway reads its boot id (`sirius_gateway_worker_boot_id_sql`, by default `sirius_worker_info()`).
While the worker still runs the process the gateway last saw (at its last join, or when it was
added), the gateway asks whether that process has joined (`sirius_gateway_worker_joined_sql`, by
default `SELECT joined FROM sirius_worker_info()`). A process that has never joined is used as it
is. One that has joined is sent `sirius_gateway_worker_exit_sql` (by default
`CALL sirius_worker_exit()`), and the gateway waits up to 10 minutes for the launcher to start a
new one. An empty `sirius_gateway_worker_joined_sql` counts every process as joined. So a worker's
first join uses the process that registered, and each later join restarts it. A gateway's only
worker connects to no peer: it reports `joined` once the gateway sets its `sirius_exchange_worker`,
so a later join restarts it too, and the DDL log replays into an empty catalog.
`sirius_worker_exit` is refused in a process that has not joined, so it cannot end a Sirius that
runs alone.
`sirius_worker_exit` replies, shuts the exchange down (freeing its port and shared-memory mirrors)
and exits with code 0; a watchdog ends it with code 1 if that hangs.

**CPUs.** `sirius_worker.sh` runs each worker on CPUs of its own (`node.cpus`, default `auto`):
the worker's GPU's share of the cores next to that GPU, divided among the GPUs there. A worker
started with fewer CPUs than the host has keeps those instead, and workers started together inside
one such set share it. The worker's DuckDB gets that many threads and does not bind them to single
CPUs (`pin_threads`). Workers that share CPUs while DuckDB binds its threads stall: with 143 bound
threads per worker on the 144 CPUs of a GB200 node, a thread of one worker waited behind a busy
thread of another on the same CPU, and 8 of 13 TPC-H runs at scale factor 3000 on 8 workers had a
query take 1 to 13 minutes instead of seconds. With `auto`, 0 of 14 runs did. `all` leaves the
host's CPUs shared and only stops the binding: 0 of 14 runs stalled, and the warm run took
85.5 s against 68.6 s. Spawned workers, and those of `scripts/distributed_run_sql.sh`, get neither
their own CPUs nor unbound threads: on a host with 64 CPUs or more, start several workers with the
node script.

Joins run in parallel. The first join that fails ends the others' retries, and its error is the
one reported.

A change of members takes effect at a statement boundary: the cluster goes to `failed`, and the
next statement restarts every worker and replays the DDL log first. Every change therefore restarts
every worker.

**Addresses.** Peers reach a worker at its exchange address: for a registered worker, `exchange_host`,
or else the host of its Quack address. The gateway resolves it to an IPv4 address (NIXL takes only
numeric ones). An address in 127.0.0.0/8 next to other hosts' addresses is refused, so on a node
whose name resolves to 127.0.1.1 pass a routable `exchange_host` or listen host. A registered worker on a listen host other than loopback serves Quack over TLS with a key
pair its launcher keeps, and the gateway pins its fingerprint; it also raises `http_timeout` to a
day, since Quack's TLS client applies it to every call.

## Failures and cancellation

The cluster's state is `stopped`, `starting`, `ready` or `failed`. The gateway is fail-stop:
anything that may leave the workers out of step makes the cluster `failed`, and the next
statement restarts every worker and replays the DDL log.

| Outcome of a statement | Result |
|---|---|
| Before the statement: a registered worker's Quack port took no connection within 2 s | `failed`; this statement restarts every worker and replays the DDL log, then runs |
| A worker exited, could not be reached, or still ran at the end of the cancel ladder | `failed` |
| The exchange failed on a worker (its transport is gone for every later query) | `failed` |
| A state change that only some workers made, cancelled or not | `failed` |
| A worker could not turn `gpu_execution` back on after a catalog read | `failed` |
| A DDL-log entry failed while it was replayed on restarted workers | `failed`, naming the entry. Except for the saved log that a fresh gateway replays: see [Limits](#limits) |
| Otherwise cancelled (client interrupt, `sirius_gateway_statement_timeout`) | Error; the workers keep serving |
| A statement that failed on every worker | Error with the root cause: from the lowest failing worker, each "failed on worker R" is followed to the worker that blames no other. The workers keep serving; nothing is logged |
| A read that failed on some workers only | Error; the workers keep serving, since every worker retired the query |

**Cancel ladder.** On a client interrupt or the statement timeout, no worker starts the next
statement in its list, and `quack_cancel` goes to each worker still running every 100 ms. After
`sirius_gateway_cancel_grace` the gateway kills each spawned worker still running; it cannot kill
a registered one. Every worker still running at that point, registered ones included, makes the
cluster `failed`. A call still stuck 10 s later is
abandoned.

## SQL surface

| Function | What |
|---|---|
| `sirius_gateway_start(workers, gpus :=, exchange_base_port :=, quack_base_port :=, replay_saved :=)` | Starts `workers` spawned workers on this host plus the registered ones. Without `gpus`, worker i takes GPU i; Sirius workers take entry i of the gateway's own `CUDA_VISIBLE_DEVICES` when that is set, and more workers than entries is refused. It clears the DDL log, and deletes `<state_dir>/ddl.sql` once the new workers run; if the start fails, the next statement's retry does not replay that file. With `replay_saved := true` it keeps the log instead, and replays `ddl.sql` on the new workers, as a restarted gateway's first start does; `sirius_gateway.sh` with N > 0 workers uses it |
| `sirius_gateway_add_worker('host:port', exchange_port :=, token :=, fingerprint :=, name :=, exchange_host :=)` | Registers a worker started outside the gateway. `exchange_port` and `token` are required; `name` defaults to the address. Unless the cluster is stopped, every worker restarts at the next statement. The same worker again, with the same addresses and credentials, changes nothing; another under the same name replaces it |
| `sirius_gateway_drop_worker(name)` | Unregisters a registered worker, likewise |
| `sirius_gateway_restart()` | Restarts every worker and replays the DDL log |
| `sirius_gateway_stop()` | Stops spawned workers and disconnects registered ones |
| `sirius_gateway_run(sql)` | Runs `sql`, one statement, on every worker; what the router rewrites statements to. A text of several statements is refused |
| `sirius_gateway_status()` | One row per worker: process, name, state, cluster state and its `error` (why it is stopped or failed, what it waits for, or a note while it is `ready`: a skipped saved entry, or a log it could not save), `last_error` (the worker's last failure to join, to answer, or to keep running), query numbers, queue |
| `sirius_gateway_log()` | The DDL log. A statement that carries credentials shows as `-- not shown: this statement carries credentials` |
| `sirius_gateway_route(user, sql)` | Quack's authorization callback that routes each client statement: `SET GLOBAL quack_authorization_function = 'sirius_gateway_route'` |
| `sirius_gateway_test_signal(worker, signal)`, `sirius_gateway_test_serve(port, token, init)`, `sirius_gateway_test_worker_setup(peers, worker)` | Test hooks |

On the workers, Sirius adds `sirius_worker_info()`, which returns the process's `pid`, its
`boot_id`, and whether it has `joined` a set of workers (its exchange connected to its peers, or
the gateway set it up as its only worker), and `sirius_worker_exit()`
(`src/exchange/worker_control.cpp`).

The gateway reads the settings that shape a start (`sirius_gateway_duckdb_binary`,
`sirius_gateway_sirius_extension`, `sirius_gateway_worker_init`, the six
`sirius_gateway_exchange_*`, `sirius_gateway_log_dir` and the three
`sirius_gateway_worker_*_sql`) when `sirius_gateway_start` runs, or when a statement starts the
registered workers: the first statement, and a later one that finds no worker running after a
start that failed. `sirius_gateway_restart` and the gateway's own restarts of running workers
reuse what it read then; a restart before any start reads them. The other settings are read
when they are used, so a change applies from the next statement.

| Setting | Default | What |
|---|---|---|
| `sirius_gateway_duckdb_binary` | | DuckDB that runs each spawned worker |
| `sirius_gateway_sirius_extension` | | Sirius extension the workers load; empty runs CPU workers, for tests |
| `sirius_gateway_worker_init` | | SQL each worker's session runs after the exchange settings. It must not change them: a worker whose exchange settings differ from the ones it connected with fails every distributed query |
| `sirius_gateway_exchange_host_staging` | `auto` | `sirius_exchange_host_staging` for every worker: `auto` (the NVLink fabric where it reaches, else direct RDMA or TCP lanes based on `UCX_TLS`), `always` (stage every peer), or `never` (the fabric, else NIXL to every peer) |
| `sirius_gateway_exchange_shared_memory` | true | `sirius_exchange_shared_memory` for every worker. Set to false to send same-host staged writes over NIXL lanes |
| `sirius_gateway_exchange_tcp_lanes` | 0 | `sirius_exchange_tcp_lanes` for every worker, at most 64; 0 shares 16 lanes among the workers of a host |
| `sirius_gateway_exchange_mnnvl` | `auto` | `sirius_exchange_mnnvl` for every worker: `auto`, `require` or `off` put the rings in fabric memory, for NVLink between nodes |
| `sirius_gateway_exchange_frame_bytes` | 8388608 | `sirius_exchange_frame_bytes` for every worker |
| `sirius_gateway_exchange_send_frames` | 16 | `sirius_exchange_send_frames` for every worker |
| `sirius_gateway_exchange_recv_frames_per_peer` | 8 | `sirius_exchange_recv_frames_per_peer` for every worker; over TCP lanes, one frame in flight per lane |
| `sirius_gateway_log_dir` | temporary | Worker init files and logs. One gateway per directory: the default is per process, so a program that opens two gateway databases must set it for each. The gateway creates it with mode 700; a directory that is already there must belong to the gateway's user |
| `sirius_gateway_allow_join` | false | Lets clients call `sirius_gateway_add_worker` and `sirius_gateway_drop_worker`, for nodes to register their workers |
| `sirius_gateway_min_workers` | 1 | Registered workers the first statement waits for before it starts them |
| `sirius_gateway_join_wait` | 600 | Seconds a statement waits for `sirius_gateway_min_workers` workers to register before it fails; 0 fails at once. Capped at one year |
| `sirius_gateway_state_dir` | | Directory for `ddl.sql`, the DDL log kept across the gateway's restarts; empty keeps it in memory only. `sirius_gateway.sh` sets `~/.sirius/gateways/<cluster>`. Created with mode 700, or the gateway's user's own, as the log directory |
| `sirius_gateway_statement_timeout` | 3600 | Seconds before a statement is cancelled; 0 is none. A worker waiting on a peer that never ran the query has no bound of its own |
| `sirius_gateway_cancel_grace` | 30 | Seconds a cancelled statement may keep running before its workers are killed |
| `sirius_gateway_worker_boot_id_sql` | `SELECT boot_id FROM sirius_worker_info()` | Names a registered worker's process |
| `sirius_gateway_worker_joined_sql` | `SELECT joined FROM sirius_worker_info()` | Says whether that process has joined a set of workers, so must restart to join another; empty restarts it every time, which needs a `sirius_gateway_worker_exit_sql` that a process that has not joined accepts: `sirius_worker_exit()` refuses there |
| `sirius_gateway_worker_exit_sql` | `CALL sirius_worker_exit()` | Ends it, for its launcher to restart it |
| `sirius_gateway_query_id_setting` | `sirius_distributed_query_id` | Setting that carries K to each worker; empty sends none |

## Limits

- **One statement at a time** for the whole gateway, including the catalog reads of each
  client's `ATTACH`.
- **Shared worker sessions:** a client's `SET` reaches every client's statements, and is logged and
  replayed. `CREATE TABLE` and `INSERT` give one copy of the rows per worker. `now()` and `random()`
  evaluate on each worker. A `ROLLBACK` does not undo what ran on the workers.
- **A statement that calls a gateway function** runs in the client's gateway session, so it may
  read nothing else there: a table, a file or another table function in it is refused, and so
  is DML or a `COPY` in one of its CTEs. The name of one of its own CTEs is not a table.
- **SQL in a string** is not routed: `query('FROM sirius_worker_exit()')` runs its text on every
  worker. The refusal of console-only calls guards against mistakes, not against a client, whose
  token already runs any SQL on every worker.
- **`sirius_gateway_run` runs at bind time:** on the gateway's console, a `PREPARE` or an
  `EXPLAIN` of a `sirius_gateway_run` call runs its statement on every worker.
- **`nextval` in a `SELECT`:** `SELECT nextval('s')` changes state but is not logged, so it is
  not replayed: the gateway parses a statement and does not bind it, and sees a read.
- **State across gateway restarts:** with `sirius_gateway_state_dir` set (`sirius_gateway.sh`
  sets it), the DDL log is also written to `<state_dir>/ddl.sql`, mode 600, after each statement
  that adds to it. If that write fails, the statement still succeeds, and the status `error`
  column says "cannot save the DDL log: ..." while the cluster stays `ready`. A gateway that
  restarts replays the file when it first starts the workers. Statements that carry credentials
  are not written: `CREATE SECRET`, a `SET` of a setting whose name contains `secret`, `token`,
  `password`, `key_id`, `access_key`, `connection_string` or `credential`, and an `ATTACH` with
  such an option. After a restart, run them again, or set them in `sirius_gateway_worker_init`,
  which every worker's session runs before the replay.
- **Skipped saved entries:** when a fresh gateway replays `ddl.sql`, an entry that fails alike on
  every worker (a file deleted since, a secret that is not there) is skipped rather than failing
  the cluster. The cluster still becomes `ready`, the status `error` column says "skipped saved
  DDL entry N: ...", and the entry is dropped from `ddl.sql`. So a saved view that needs a secret
  is skipped when the secret is missing at replay: create the view again after the secret.
  Replaying the in-memory log on restarted workers is still fail-stop.
- **Replay into an attached database:** the log is also replayed into state outside a worker's
  memory catalog. A database file a worker `ATTACH`es keeps what was written to it, so each
  restart of the workers repeats the logged writes in that file.
- **Catalog reads with no workers:** while no workers run, any read of `duckdb_*()` or `pragma_*()`
  functions only, not just those of a client's `ATTACH`, is answered from the gateway's own
  catalog.
- **Registered workers** are kept in memory only: nodes register them again when `gateway.conf`
  names a new `gateway_id`, which `sirius_gateway.sh` writes at each start. A node given
  `gateway` and `gateway_token` instead of `gateway_conf` registers again only when its worker
  restarts: restart its script, or run its `<dir>/add_worker.sql` on the gateway's console.
- **Dead workers:** a spawned worker that exits is found by its process. Before each statement, while
  the workers are ready, the gateway probes every registered worker's Quack port in parallel, for up
  to 2 s; a port that takes no connection makes it restart every worker and replay the DDL log
  before the statement runs. The 2 s cover every address of a worker's host, but not the lookup of
  a host name: a worker that registers under a name is looked up by the system's resolver, with
  its timeout. `sirius_node.sh` registers an IP address unless the gateway itself was given a
  name. The probe only checks that the port takes a TCP connection. It
  misses a worker that hangs with its port open, which only the statement timeout finds, and a worker
  that its launcher has already started again on the same port. The gateway cannot kill a
  registered worker; a cancel it ignores holds the gateway's turn for up to the grace period plus
  15 s, and the cluster is then `failed`.
- **Joins** wait up to 10 minutes each, and a registered worker whose launcher is gone fails every
  restart until it is dropped.
- **A cancel during planning** (the shape all-gather ignores interrupts) can escalate to killing
  the workers.
- **CI:** nothing builds or tests `gateway/` automatically. `pixi run test-gateway` runs its SQL
  tests on CPU workers, `pixi run test-distributed-sql` those on GPU workers, and
  `pixi run test-scripts` the tests of the launch scripts.

## Tests

On CPU workers (plain DuckDB serving Quack, no Sirius), from `gateway/`:

```bash
build/release/test/unittest "test/sql/*"
```

| File | Covers |
|---|---|
| `sirius_gateway.test` | Fan-out, query numbers, DDL log and replay, concurrent clients, timeout, routing |
| `sirius_gateway_failstop.test` | Which outcomes fail the cluster, the root cause, a killed worker, the cancel ladder |
| `sirius_gateway_registry.test` | Adding, joining, restarting, replacing and dropping registered workers, ordered by name, with stand-ins for `sirius_worker_info` and `sirius_worker_exit` |
| `sirius_gateway_join.test` | A process that never joined serves as it is; one that has joined restarts; a registered worker that died between statements restarts the workers before the next one |
| `sirius_gateway_state.test` | The DDL log in `sirius_gateway_state_dir`, without credential statements, replayed by a gateway that restarted; `sirius_gateway_start` clearing it |
| `sirius_gateway_replay.test` | A saved entry that fails on replay skipped and dropped; `replay_saved := true`; a state dir the gateway cannot write |
| `sirius_gateway_autostart.test` | The first statement starting the registered workers, `sirius_gateway_min_workers` and `sirius_gateway_join_wait`, a worker registered by a client while a statement waits, no start after a stop |

On two GPU workers that the gateway starts on GPU 0, the files of `gateway/test/sql/distributed/`,
with `pixi run test-distributed-sql` (it needs `pixi run build-distributed` and one GPU; the command
above and `pixi run test-gateway` skip these files):

| File | Covers |
|---|---|
| `distributed/aggregate.test` | Grouped, global and filtered aggregates |
| `distributed/join.test` | A small build side, both sides exchanged by the key, a filtered build side |
| `distributed/sort.test` | A full sort, a limit above a sort, a sort of an aggregate |

Each file writes its Parquet files, runs a query through `sirius_gateway_run` and again on the
runner's own DuckDB, and the two answers must be equal. A new behaviour that shows in a query's
answer gets a file there: it needs no compile. Wire formats, credits, failed writes and the shape of
a plan stay C++ unit tests.

The query-number rules, and `sirius_worker_info`'s boot id and `joined`, are unit-tested in
`test/cpp/exchange/test_exchange_query_windows.cpp` and `test_exchange_plan_reuse.cpp`.
`pixi run build-distributed-tests` builds the unit tests of distributed execution, and
`pixi run test-distributed` runs them with the SQL tests above on CPU workers and the script tests.

## Files

| Path | What |
|---|---|
| `gateway/src/statement_router.cpp` | Routing |
| `gateway/src/gateway_state.cpp` | FIFO turn, query numbers, fan-out and cancel ladder, outcomes, DDL log and its file, registry, joins, the wait for workers |
| `gateway/src/worker_supervisor.cpp` | Starting and ending spawned workers; the port probe |
| `gateway/src/sirius_gateway_extension.cpp` | SQL functions and settings |
| `scripts/sirius_gateway.sh` | Starts a gateway (`pixi run sirius-gateway`), and its spawned workers if asked; writes `~/.sirius/gateways/<cluster>/` |
| `scripts/sirius_node.sh` | Runs one registered worker per GPU on a node (`pixi run sirius-node`); `--check` checks the node |
| `scripts/sirius_client.sh` | A DuckDB shell attached to the gateway (`pixi run sirius-client`), through `~/.sirius/gateways/<cluster>/client.init.sql` (mode 600, with the token) |
| `scripts/sirius_slurm.sbatch` | A gateway and one worker per task in a Slurm job |
| `scripts/sirius_distributed_config.py` | Reads `sirius.distributed` from `sirius.yaml` for the scripts |
| `scripts/sirius_worker_cpus.py` | Picks the CPUs a worker runs on, for `sirius_worker.sh` |
| `scripts/sirius_worker.sh` | Runs a registered worker, restarts it when it exits, and registers it with the gateway by feeding `<dir>/register.sql` (mode 600, with both tokens) to DuckDB on stdin |
| `scripts/sirius_net.sh` | Picks this host's address and interface in `priority_networks` |
| `src/exchange/worker_control.cpp` | `sirius_worker_info` (pid, boot id, joined), `sirius_worker_exit` |
