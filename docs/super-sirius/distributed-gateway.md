# Distributed gateway: one SQL endpoint for every worker

A [distributed query](distributed-sirius.md) needs every worker to run the same statements, in the
same order, with the same query numbers. The gateway does that for its clients. A client attaches
to one DuckDB endpoint over [Quack](https://duckdb.org/docs/2.0/quack/overview) and runs plain
SQL. The gateway sends each statement to every worker, one statement at a time, and returns worker 0's
result. The workers still plan and execute; the gateway orders, numbers, guards and restarts them.
A [coordinator](#the-coordinator) in the gateway takes each statement through one life, from its
text to its end: it binds and plans the statement before any worker sees it, queues it, runs it,
and passes the result on.

```mermaid
flowchart LR
    C1["Client"] --> G
    C2["Client"] --> G
    G["Gateway (CPU DuckDB + sirius_gateway): router, coordinator, FIFO, query numbers, DDL log"] -->|"up to three Quack sessions per worker"| R0["Worker 0: DuckDB + Sirius, GPU"]
    G --> R1["Worker 1"]
    G --> RN["Worker N-1"]
    R0 <-->|NIXL exchange| R1
    R1 <-->|NIXL| RN
```

## What the coordinator does, and what it leaves to the workers

The coordinator is a first step (issue 2855). It does not yet cut a plan into stages:

| | A coordinator of stages | The gateway |
|---|---|---|
| Planning | Splits the plan into stages and schedules them | Binds each statement that reads no table and no file on its own copy of the catalog: to refuse a statement that has an error of its own, to know whether it changes state, and to know a read's result schema. It cuts nothing from a plan: each worker plans the whole statement |
| What a worker gets | A task of its own, over specific input files | The client's statement and a query number, the same text for every worker, and for a read worker 0's description of its plan |
| Input files | The coordinator picks them | Each worker takes its share, from its number among the workers, so every worker must see the same files. A worker compares its list of each scan with worker 0's, through the plan's description, and stops on a difference |
| Result | Collects it from the workers | Returns worker 0's result, chunk by chunk for a read it planned. The workers have combined rows among themselves, and the gateway is not on that path |
| Failure | Can run a failed task again | A read that lost a worker runs again once, on restarted workers. Anything else is fail-stop: the statement fails, and if the workers may be out of step, the next statement restarts every worker and replays the DDL log |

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
`UCX_TLS=all` instead, which the exchange over the NVLink fabric needs for its notifications at
full speed. `scripts/sirius_gateway.sh` then starts the gateway with
`sirius_gateway_exchange_host_staging = 'never'`, unless `SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING`
is set: workers on other hosts then get GPU memory written directly over RDMA, about twice as fast
as lanes when every worker sends to every other.

## Quent telemetry

Enable Quent on **both the gateway and the workers**. The gateway records client statements
and retries. Each Sirius worker records its plans, GPU resources and tasks. Use the same
Sirius revision for the gateway, workers and analyzer. Older traces without `QueryAttempt`
use a different schema. Keep them in a separate directory.

### Capture to files

For a local run, add this section to `sirius.yaml` at the repository root. Replace
`/absolute/path/to/telemetry_data` with the value of `$PWD/telemetry_data` on your machine.

```yaml
sirius:
  telemetry:
    enable_quent: true
    output_directory: /absolute/path/to/telemetry_data
```

Start the gateway with two local workers, one per GPU. Use `1` for one GPU.

```bash
export SIRIUS_CONFIG_FILE="$PWD/sirius.yaml"
export SIRIUS_GATEWAY_TELEMETRY_ENABLE_QUENT=true
export SIRIUS_GATEWAY_TELEMETRY_TARGET="$PWD/telemetry_data"
pixi run sirius-gateway 2
```

Run your workload through `pixi run sirius-client` in another terminal. Exit the client
and then the gateway console with `.quit` so the processes can flush their traces.
Run `pixi run quent` from the repository root and open [Quent](http://localhost:8080).
Select `sirius-gateway-<pid>` and the SQL statement. Traces can contain SQL text and
literals. Restrict access to the files and server.

For [multiple machines](distributed-quickstart.md), set `SIRIUS_CONFIG_FILE` on each GPU
host before starting `pixi run sirius-node`. Use a shared output directory or copy each
host's complete context directories (`<uuid>/`) into one directory after capture.
Run `pixi run quent /path/to/combined` on that directory. Quent joins contexts by engine
UUID. Synchronize host clocks to compare worker timestamps.

### Gateway settings

Set these environment variables before launching the gateway. Worker
[telemetry settings](configuration.md#telemetry) come from YAML.

| Variable | Default | Meaning |
|---|---|---|
| `SIRIUS_GATEWAY_TELEMETRY_ENABLE_QUENT` | `false` | Enable with `true` or `1`. Disable with `false` or `0`. |
| `SIRIUS_GATEWAY_TELEMETRY_EXPORTER` | `ndjson` | Write files with `ndjson` or send gateway events to `collector`. |
| `SIRIUS_GATEWAY_TELEMETRY_TARGET` | `telemetry_data` for files | Output directory or required collector URI, including the scheme. |
| `SIRIUS_GATEWAY_TELEMETRY_ENGINE_NAME` | `sirius-gateway` | Quent displays the name with the gateway PID appended. |

The gateway warns and emits no events if the enable flag is invalid or other gateway
telemetry variables are set without it.

The launchers set `SIRIUS_TELEMETRY_ENGINE_BINDING=gateway` on workers. Set it yourself
if you start a worker without the launchers. The gateway reserves the telemetry SQL
settings to bind workers and correlate queries. Each worker binds once. Restart a
manually managed worker if the gateway engine UUID changes or the worker ran a Sirius
query before binding and created a local engine.

### Use a collector

Start `pixi run quent` first. It also listens for collector traffic on port `7836`.
In the gateway terminal, replace the file target with the collector URI before startup.

```bash
export SIRIUS_GATEWAY_TELEMETRY_ENABLE_QUENT=true
export SIRIUS_GATEWAY_TELEMETRY_EXPORTER=collector
export SIRIUS_GATEWAY_TELEMETRY_TARGET=http://127.0.0.1:7836
pixi run sirius-gateway 2
```

For a remote collector, replace `127.0.0.1` with its host. **Workers still write NDJSON**.
Keep the worker YAML above and make those context directories available in the collector's
output directory. Restart Quent after copying completed traces.

### Read a distributed trace

```text
Engine (gateway)
├── QueryGroup (connection-<id>)
│   └── Query (client statement)
│       └── QueryAttempt (one per execution)
│           └── WorkerQuery (one per participating Sirius worker)
│               └── Plan
└── Worker (name-PID)
    └── GPU resources
```

Attempt numbers start at 1 for each query. Each retry gets a new gateway execution
number [K](#how-a-statement-runs) and may have new worker UUIDs. Recovery replays
logged statements as separate queries in the `ddl-replay` group. A statement refused
before execution can have zero attempts.

The query attributes report `success`, `attempt_count`, and, when available, `attempts`
and `worker_queries`. Failure and cancellation both give `success=false`. The analyzer
counts complete attempts and skips incomplete attempts and their plans. The UI groups
multiple plans under an empty virtual root. Query, attempt and worker query phases do
not yet have dedicated timeline rows.

For example, `1 (K=9) unsuccessful, 2 (K=18) successful` means the query succeeded
on retry. The eight executions in between can be replayed statements. Check the
`ddl-replay` group to confirm. A worker that exits before flushing its trace can
be missing from `worker_queries` even when the gateway recorded the failed attempt.

[Standalone Sirius](quent-telemetry.md) owns its engine and records one attempt per
query with no gateway execution number.

## How a statement runs

1. Quack hands every client statement to `sirius_gateway_route`, which rewrites it to
   `FROM sirius_gateway_run('<statement>')`, or keeps it on the gateway (see [Routing](#routing)).
2. The coordinator binds and plans the statement on the gateway (see
   [The coordinator](#the-coordinator)). A statement with an error of its own is refused here. A
   catalog read that changes nothing is answered by worker 0 at once, on a second session.
3. The statement waits for its turn: the gateway runs one statement at a time, in arrival order
   across all clients, so every worker sees the same order.
4. It takes the next query number K. For a read, worker 0 first describes its plan, and every
   worker is given the description for K (see [Shared plan](#shared-plan)). It then sends
   `SET sirius_distributed_query_id = K`, then the statement, to every worker in parallel. The
   workers must run together: they wait on each other inside the exchanges.
5. When every worker has answered without an error, worker 0's result goes to the client. A
   statement that succeeded on every worker and changes state is appended to the DDL log: DDL, but
   also `INSERT`, `COPY`, `SET`, `CALL`, `ATTACH`. A `SELECT` whose CTE is DML or a `COPY`
   changes state and is logged too, as is an `EXPLAIN ANALYZE` of a statement that changes
   state, and a `SELECT` that the bind shows to move a sequence. Any other `EXPLAIN` runs
   nothing, whatever it explains, and is not logged. Every entry runs again on restarted workers.

The gateway holds one Quack session per worker for statements, and every client's statements go
through it: Sirius runs a process's distributed queries on one connection only. Two second
sessions per worker, each opened when first needed, carry what must not wait for that statement.
One carries health calls, cancels and the plan description of a read, which each worker is given
before the read is sent. The other carries catalog reads, so neither kind waits for the other.
A session runs one call at a time: a cancel waits for a health call that has no answer yet, and
gets the session within 100 ms of that call's return. Worker 0 makes the description on its
statement session.

**Query numbers.** Exchange streams are numbered by query, so every worker must give a query the
same number. The gateway assigns K, strictly increasing for its whole life. A worker never plans
the numbers of statements that run no distributed query (`SET`, DDL); when it plans the next one,
it retires the numbers it skipped (`exchange_service::forget_range`). A prepared statement keeps
its own. K stays below 2^44, so a
stream id keeps every bit of it.

**Catalog reads**, SELECTs whose every table is a `duckdb_*()`, `pragma_*()` or
`sirius_worker_info()` function, like those Quack sends on every client's `ATTACH`, run on Sirius
workers with `gpu_execution` off: Sirius cannot plan some of them, and fallback is off on every
worker. The gateway binds a catalog read first. One that the bind shows to change state (a
`nextval`), or that the copy cannot bind, takes a turn and runs on every worker; a plain read of
`sirius_worker_info()`, which the copy does not have, is the exception. Worker 0 answers any
other on its second
session for catalog reads, without a turn and without a query number, while the workers are
ready and are not replaying the DDL log after a start. Otherwise the read takes a turn like any
statement.

## The coordinator

`gateway/src/coordinator.cpp`. `sirius_gateway_coordinator = false` turns it off: each statement
then runs as it did before the gateway had a coordinator, with nothing of this section.

**The life of a query.** Each statement is a query with a record, which
`sirius_gateway_queries()` shows for the statements that have not ended and the last 32 that have:

| Phase | What happened |
|---|---|
| `received` | The gateway has the text |
| `bound` | It bound against the gateway's copy of the catalog, and the gateway has its result schema. A statement that names a table, a file or anything else the gateway's copy lacks skips it, and `unbound` says why |
| `queued` | It waits for the turn. A read that lost a worker comes back here |
| `running` | It has the turn: the workers run it, and worker 0's rows go to the client |
| `done`, `failed`, `cancelled` | Its end. `failure` is `refused`, `statement_error`, `worker_lost`, `partial_change` or `cancelled` |

**Binding.** The gateway keeps its own copy of what a statement needs to bind, in a DuckDB instance
of its own (`gateway/src/shadow_catalog.cpp`): the workers' views, macros, types, sequences,
schemas and variables. It makes the copy from the DDL log, and from
`sirius_gateway_worker_init` before it, and brings it up to the log before each bind. It keeps no
tables and no secrets, and it reads no file (`enable_external_access = false`): the files are on
the workers' hosts. Of the `SET` statements it applies only `SET VARIABLE` and the settings a
bind reads: `schema` (which `USE` sets), `search_path`, `default_collation`, `default_order`,
`default_null_order`, `null_order`, `integer_division`, `lambda_syntax`, `max_expression_depth`,
`old_implicit_casting`, `order_by_non_integer_literal` and `pivot_limit`. A `SET` that fails on
the copy resets that name there. A statement that runs for more than 2 s on the copy (a variable
set from a long query, an enum made from one) is interrupted and counts as failed: every
client's bind waits for the copy meanwhile. It parses each entry with its own session's settings, one
statement after the other, as the workers do, so a setting that acts at parse time
(`integer_division`) gives a view or a macro the workers' meaning. A plain `EXPLAIN` is not
applied. A log entry that fails to parse with an error that is not the statement's (no memory)
makes the copy start over. So:

- A statement over views that read neither a table nor a file, or over no table at all, is bound
  and planned.
- A statement with an error of its own, in its syntax or against what it names (a column, a type),
  is **refused**: it gets no query number and reaches no worker. If a statement that may change
  state arrived before it and has not ended, the refusal is held, and the statement is bound
  again when it gets its turn: that statement may define what it lacks. Turns go in the order
  statements ask for them, so the one before may or may not have run by then.
- A statement that names a table, a file, a view over either, or anything else the copy does not
  have, is **not bound**. It runs as it does without a coordinator, and its errors are the
  workers'. The copy remembers the names of the tables that the DDL log creates or renames to,
  and a statement with such a name in it is not bound either: on the workers that table can
  stand in front of a view of its name (a temporary table, or one in a schema earlier in the
  search path). For the same reason the copy drops its view of such a name, and does not make a
  view, a macro or a variable whose statement holds one. The copy attaches no database either:
  it remembers the names that the log's `ATTACH` statements give, and a statement with such a
  name in it is not bound.
- After a `LOAD` in the log or in `sirius_gateway_worker_init` (or an `ATTACH` that gives its
  database no name), a statement that does not bind is no longer refused, only one that does
  not parse: an extension can add an overload to a function the copy has, so the copy cannot
  tell such a statement from one with a mistake. It is not bound, and its errors are the
  workers'. The same holds for a statement that has in its text the name of a variable whose
  `SET` failed on the copy (the variable is a NULL without a type there), and for every
  statement while a setting whose `SET` failed on the copy stands.
- Before the gateway first starts its workers it binds nothing: it learns their init statement
  (`sirius_gateway_worker_init`) and a saved DDL log only then. The first statement after a
  launch with registered workers runs as without a coordinator, and starts them.
- If the DDL log changed while a bound statement waited, it is bound again when it gets the turn.
  A read that is passed on (below) then fails with "the catalog changed while the statement
  waited", unless the new bind gives the column names and types that the client was told.

**The result.** A read that the gateway planned has its schema from that plan, so it runs when
the client starts to read it, and worker 0's rows are passed on as they come, without a copy of
the whole result on the gateway. It holds the turn until its last row, or until the client stops
reading, which cancels it on worker 0. The monitor's thread checks such a result every second,
also with health calls off. Once the statement timeout is past or worker 0 is lost, it ends the
result and gives the turn back, even if the client does not fetch; the client's next fetch gets
that error. Any other statement runs when it is accepted, and its result is kept whole, as
before: one that the gateway did not bind, such as a read of a file (only worker 0's result has
its schema), one that changes state, a catalog read, and one with a column whose type only the
workers know. When a passed-on read is opened, worker 0's column names and types must be the
planned ones. Otherwise the read fails: the copy lacks something of the workers (a variable it
could not set, a table made outside the log), so the planned type was a guess, and a cast to it
could round or cut a value. A cast of that column in the statement gives it one type on both
sides.

**File lists.** The gateway compares no file lists. Every worker compares its own lists with
worker 0's, through the plan's description (see "Same files on every worker" in
[The plan rewrite](distributed-sirius.md#the-plan-rewrite)).

**The queue.** One statement has the turn at a time. A catalog read that worker 0 answers on its
second session and a refused statement take none, so they do not wait behind a long query.
`sirius_gateway_status()` counts the queue, and `sirius_gateway_queries()` shows who is in it.

**Health.** A monitor, which starts with `sirius_gateway_start`, `sirius_gateway_restart` or the first
statement that the coordinator takes,
calls every worker on its second session every
`sirius_gateway_health_interval` seconds (`sirius_gateway_worker_health_sql`, by default
`sirius_worker_info()`, which names the worker's process and the distributed query it runs). The
status shows each worker's answer as `health` and `worker_query`. A worker that gives no answer
in time while its port still takes a connection (for a spawned worker: while its process runs)
is late: the status says for how long, the gateway's stderr has one line when that starts and
one when the worker answers again, and a statement that runs goes on, bounded by its own
timeout, or by nothing if that is 0. A worker that cannot be reached, or one that has not
answered for `sirius_gateway_health_timeout` seconds (default 60) while no statement had the
turn, counted from the end of the last turn of a statement that was sent to the workers at the
earliest, is lost (a read that was not sent, because a worker did not take the plan, does not
start the count again, and while it waits for the workers to take the plan it excuses no
worker that gives no answer):
the cluster fails, a spawned worker is killed, and the statement that runs is cancelled as one
that lost a worker. So is a registered worker whose answer has another `boot_id` than the
process that joined: its launcher restarted it. The two ids come from two settings
(`sirius_gateway_worker_boot_id_sql` and `sirius_gateway_worker_health_sql`), so another id
counts only after the two agreed once for that worker since the workers started: a restart
before the first health answer is not seen. With a timeout of 0 the monitor only reports.
`sirius_gateway_check_workers()` makes one round at once.

**Retry.** A read that lost a worker, or the exchange between the workers, runs again
`sirius_gateway_read_retries` times (default 1): the workers restart and replay the DDL log, and
the read takes a new number, all under the same turn. The statement timeout counts from the
first run: the read that runs again has the time that is left, and ends as timed out if the
restart used it up. A statement that changes state does not run
again, since some workers may have made the change. A read that is passed on does not run again
once worker 0 has answered: if its result breaks after that, also before its first row, the read
fails.

**Cancel.** On Sirius workers the cancel names the query: `CALL sirius_worker_cancel(K)` on each
worker's second session, every 100 ms while the worker still runs it
(`sirius_gateway_worker_cancel_sql`). The worker interrupts only the statement that holds number
K or runs distributed query K, and fails that query on every worker. A statement holds the
number its session has when it starts. A number is held once: a `SET` or a describe leaves it to
the next statement, and after a statement that held it has ended, no later one holds it. So a
cancel that comes late stops nothing. A `SET` holds the number until it ends, so a
`SET VARIABLE` that runs a query is cancelled as a read is; a `SET` that was cancelled does not
leave the number to the next statement. The planner checks for the cancel between its steps:
before it lowers each scan, before it distributes or describes the plan, and once the plan is
made. A cancel during planning therefore takes effect when the current step ends. On workers
without Sirius the gateway sends `quack_cancel`, which has no number.

**Finding the feature that fails.** A read that fails with the coordinator on, and runs with it
off, is narrowed with the settings that take single features out. Run the read at each step on
the gateway's console; the first step that fails names the feature.

| Step | Settings | What the step adds |
|---|---|---|
| 0 | `SET GLOBAL sirius_gateway_coordinator = false` | Nothing: the gateway without a coordinator. A failure here is not the coordinator's |
| 1 | The coordinator on, with `sirius_gateway_worker_describe_sql = ''`, `sirius_gateway_read_retries = 0` and `sirius_gateway_health_interval = 0` | The statement's life: its record, the bind on the gateway, the queue, the passed-on result |
| 2 | Step 1 with `sirius_gateway_worker_describe_sql = 'auto'` | The shared plan: the describe, the workers taking the description, and the comparison before the run |
| 3 | Every setting at its default | The retry and the rounds of health calls |

`sirius_gateway_queries()` shows what the failing run did: `attempts`, `failure`, `shared_plan`
and `error`.

## Shared plan

One worker decides the distributed plan of a read, and every worker builds it. Otherwise each
worker decides for itself, and the workers compare what they decided before they run (the
description check in [distributed-sirius.md](distributed-sirius.md#the-plan-rewrite)).
It is part of the coordinator: `sirius_gateway_coordinator = false` turns it off too.

**What worker 0 describes, and when.** Before a read first runs, the gateway asks worker 0 to
describe its plan: `SELECT description FROM sirius_worker_describe('<the read>')`, on the session
that statements run on, with `gpu_execution` off around the call as for a catalog read. Worker 0
plans the read as that session would run it, and runs nothing. So worker 0 plans a shared read
twice. The description is one BLOB of what a distributed plan decides: each exchange, join and
sort decision, each Parquet scan's files, sizes and shards, and a fingerprint of the plan it was
made for (see "Description check" in [The plan rewrite](distributed-sirius.md#the-plan-rewrite)).

The statement timeout counts from the start of the describe. A cancel or the timeout during the
describe ends the statement. Worker 0's statement session holds the query's number during the
describe, so the describe is cancelled by number, as a run is.

**What a worker does with a description.** Each run gives the description to every worker with
the query's number: `CALL sirius_worker_use_plan(K, description)` on the second sessions, before
the gateway sends the number and the read. If a health call on that session has had no answer
yet, the call waits for it within its own time (10 s, or what is left of the statement
timeout): the worker may only have been slow for that one call. The worker refuses bytes that are not a description,
and keeps a description for K. When it then plans query K, it builds what the description says:
it decides nothing. Before it runs, it compares the description that it built with every other
worker's, as workers that plan alone do (the description check in
[distributed-sirius.md](distributed-sirius.md#the-plan-rewrite)): no worker moves a row of the
query before every worker has built the plan. A worker that was given a description for K and no
longer has it when it plans K fails the query: it does not plan K alone. That holds for the sizes too: a worker builds the Bloom filter and sort sample
sizes that worker 0 chose from its own configuration, so every worker needs the same
configuration (`scan_task_batch_size` sets the Bloom budget; a worker refuses a Bloom size that
its own budget does not hold). `shared_plan` in `sirius_gateway_queries()` says whether every worker took the
description for the last run.

**A worker whose plan does not match.** Each worker still binds and plans the statement itself.
If its plan has another fingerprint than the description, the worker fails the statement with
"the plan's description was made for another plan than this worker's", and fails query K on
every worker. The statement fails, and the workers keep serving. A worker that lists other files
for a scan than the description, or a file of another size, does the same. So does a worker
whose description holds a join record that no worker's planner makes: one that neither merges
nor cancels the dynamic filters of a join that publishes them, one that merges the filters of a
join that publishes none or of a right semi or anti join, or one that sizes the merged Bloom
filters outside 2^16 to 2^30 keys. A worker also refuses merged Bloom filters that its own Bloom
budget does not hold: the error names the size, the worker's budget and the size it holds. That
worker's `scan_task_batch_size` is smaller than worker 0's; turning the coordinator off does not
help, since workers with different budgets plan differently.

**A worker that does not take the description.** A worker that takes it answers with the query
it keeps the plan for and the plan's size in bytes (the columns `query` and `bytes`, which
`sirius_worker_use_plan` returns): the plan is stored then, not built. If the call fails on a
worker, a worker does not answer it within 10 s, or its answer is not that query and that size,
the read fails before it is sent, and the workers keep serving: no worker follows a plan that the
others lack, and none plans the read alone. The error names the worker and its reason, and says
how to run the read with each worker's own plan: `SET GLOBAL sirius_gateway_coordinator = false`
on the gateway's console. The gateway never turns the coordinator off by itself. A worker that
is gone is lost, as when a read loses it while it runs: the read runs again on restarted workers.
The calls wait no longer than the time the statement has left: once its timeout has passed, or
the client has left, the read is not sent.

**No description.** The describe returns one row with one BLOB. If it fails, or returns anything
else (no row, a NULL, another type, several rows), the read fails with worker 0's error and the
same advice, and the workers keep serving; if worker 0 is gone, the read runs again as above. A
read that does not parse or bind on worker 0 (a wrong column name, a table that does not exist)
fails with that error alone, as it does when it runs: each worker's own plan fails alike. An
empty BLOB is worker 0's word that the read has no distributed plan, which
`sirius_worker_describe` gives for a statement that Sirius leaves to DuckDB (one over a hidden
catalog, for example): that read runs as any statement does, and shares no plan. Only a read
gets a description: one `SELECT` that
changes nothing. A statement that changes state, an `EXPLAIN`, a catalog read, a single worker,
workers without Sirius, and a statement that runs with the coordinator off share no plan. A read
that the gateway did not bind (one over a table or a file) is described like any other.

**Retry.** A read that runs again after it lost a worker is given the same bytes under its new
number. Worker 0 is not asked again, unless the read has no description yet: it is then described
again.

## Routing

| Statement | Where it runs |
|---|---|
| Anything else | Every worker, through `sirius_gateway_run` |
| `BEGIN`, `COMMIT`, `ROLLBACK` | The client's own gateway session: one client's transaction never holds the others' statements. Each statement still commits on the workers as it runs |
| `sirius_gateway_status()`, `sirius_gateway_log()`, `sirius_gateway_queries()` | The gateway |
| `SET` of a setting the gateway sets on each worker (`sirius_distributed_query_id`, `sirius_exchange_*`, `enable_duckdb_fallback`, `gpu_execution`) | Refused |
| `sirius_gateway_add_worker`, `sirius_gateway_drop_worker`, with `sirius_gateway_allow_join` on (`sirius_gateway.sh` with 0 workers sets it) | The gateway: a node registers its worker. A client's token already runs any SQL on every worker |
| Other `sirius_gateway_*`, `quack_*`, `sirius_worker_*` calls anywhere in a statement, and `SET` of such settings | Refused: gateway console only. A `CALL` or `SELECT` is searched as a tree, subqueries and CTEs included. Any other statement (`CREATE TABLE AS`, `INSERT`, `COPY`, a view, a macro) is searched by name: such a name before an opening parenthesis is refused, an alias's or a CTE's too, except right after `TABLE`, `INTO`, `VIEW`, `ON`, `EXISTS` or `COPY`, where it names a table or a view, with or without its schema |
| `query`, `query_table`, `json_execute_serialized_sql` called anywhere in a statement | Refused: each runs SQL from a string, which the router does not read. Searched as in the row above |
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
| A read that lost a worker or the exchange, with the coordinator on | `failed`, then the read runs again once on restarted workers; its second failure is the statement's |
| The gateway refused the statement when it bound it | Error; no worker saw the statement |
| A state change that only some workers made, cancelled or not | `failed` |
| A worker's plan does not match the description it was given | Error on every worker; the workers keep serving |
| A worker has other files for a scan than the description, or a file of another size | Error on every worker; the workers keep serving |
| A file changed its size after the query was planned | Error from the worker that opens it; the workers keep serving |
| Worker 0 could not describe a read, or returned no description | Error naming worker 0; the read is not sent, and the workers keep serving. Worker 0 gone: `failed`, and the read runs again |
| A worker did not take the description of a read | Error naming the worker; the read is not sent, and the workers keep serving. A worker that is gone: `failed`, and the read runs again |
| A worker could not turn `gpu_execution` back on after a catalog read or a describe | `failed` |
| A DDL-log entry failed while it was replayed on restarted workers | `failed`, naming the entry. Except for the saved log that a fresh gateway replays: see [Limits](#limits) |
| Otherwise cancelled (client interrupt, `sirius_gateway_statement_timeout`) | Error; the workers keep serving |
| A statement that failed on every worker | Error with the root cause: from the lowest failing worker, each "failed on worker R" is followed to the worker that blames no other. The workers keep serving; nothing is logged |
| A read that failed on some workers only | Error; the workers keep serving, since every worker retired the query |

**Cancel ladder.** On a client interrupt or the statement timeout, no worker starts the next
statement in its list, and the cancel goes to each worker still running every 100 ms:
`sirius_worker_cancel(K)` on a Sirius worker's second session, `quack_cancel` otherwise. Worker 0
of a read that is passed on counts as running until the gateway takes its result: it has
answered, and still computes the rows. After `sirius_gateway_cancel_grace` the gateway kills
each spawned worker still running; it cannot kill a registered one. Every worker still running
at that point, registered ones included, makes the cluster `failed`. A call still stuck 10 s
later is abandoned.

## SQL surface

| Function | What |
|---|---|
| `sirius_gateway_start(workers, gpus :=, exchange_base_port :=, quack_base_port :=, replay_saved :=)` | Starts `workers` spawned workers on this host plus the registered ones. Without `gpus`, worker i takes GPU i; Sirius workers take entry i of the gateway's own `CUDA_VISIBLE_DEVICES` when that is set, and more workers than entries is refused. It clears the DDL log, and deletes `<state_dir>/ddl.sql` once the new workers run; if the start fails, the next statement's retry does not replay that file. With `replay_saved := true` it keeps the log instead, and replays `ddl.sql` on the new workers, as a restarted gateway's first start does; `sirius_gateway.sh` with N > 0 workers uses it |
| `sirius_gateway_add_worker('host:port', exchange_port :=, token :=, fingerprint :=, name :=, exchange_host :=)` | Registers a worker started outside the gateway. `exchange_port` and `token` are required; `name` defaults to the address. Unless the cluster is stopped, every worker restarts at the next statement. The same worker again, with the same addresses and credentials, changes nothing; another under the same name replaces it |
| `sirius_gateway_drop_worker(name)` | Unregisters a registered worker, likewise |
| `sirius_gateway_restart()` | Restarts every worker and replays the DDL log |
| `sirius_gateway_stop()` | Stops spawned workers and disconnects registered ones |
| `sirius_gateway_run(sql)` | Runs `sql`, one statement, on every worker; what the router rewrites statements to. A text of several statements is refused |
| `sirius_gateway_status()` | One row per worker: process, name, state, cluster state and its `error` (why it is stopped or failed, what it waits for, or a note while it is `ready`: a skipped saved entry, or a log it could not save), `last_error` (the worker's last failure to join, to answer, or to keep running), query numbers, queue, `health` (the worker's last answer to the health call) and `worker_query` (the query it said it runs) |
| `sirius_gateway_queries()` | One row per query that has not ended, in order of arrival, then the last 32 that have: `query` (its number, NULL if it got none), `phase`, `attempts`, `failure`, `unbound` (why the gateway did not bind it), `shared_plan` (whether every worker took worker 0's description for its last run), `sql`, `error` (why it failed or was cancelled, as its client was told). A statement that carries credentials is not shown, nor is its error. `sql`, `unbound` and `error` show on the gateway's console only: a client gets NULL there |
| `sirius_gateway_check_workers()` | One round of health calls now, then the status |
| `sirius_gateway_log()` | The DDL log. A statement that carries credentials shows as `-- not shown: this statement carries credentials` |
| `sirius_gateway_route(user, sql)` | Quack's authorization callback that routes each client statement: `SET GLOBAL quack_authorization_function = 'sirius_gateway_route'` |
| `sirius_gateway_test_signal(worker, signal, at_next_statement :=, resume_after_ms :=)`, `sirius_gateway_test_serve(port, token, init)`, `sirius_gateway_test_worker_setup(peers, worker)` | Test hooks |

On the workers, Sirius adds `sirius_worker_info()`, which returns the process's `pid`, its
`boot_id`, whether it has `joined` a set of workers (its exchange connected to its peers, or
the gateway set it up as its only worker), and the distributed `query` it runs; `sirius_worker_exit()`; `sirius_worker_cancel(K)`;
`sirius_worker_describe(sql)`, which returns the decisions of the calling session's distributed
plan of `sql` as one BLOB, `description`, and runs nothing; and
`sirius_worker_use_plan(K, description)`, which keeps such a description for query K, whose
planner then follows it (`src/exchange/worker_control.cpp`; see [Shared plan](#shared-plan)).
A released extension has none of these.

The gateway reads the settings that shape a start (`sirius_gateway_duckdb_binary`,
`sirius_gateway_sirius_extension`, `sirius_gateway_worker_init`, the six
`sirius_gateway_exchange_*`, `sirius_gateway_log_dir`, `sirius_gateway_worker_boot_id_sql`,
`sirius_gateway_worker_joined_sql` and `sirius_gateway_worker_exit_sql`) when
`sirius_gateway_start` runs, or when a statement starts the
registered workers: the first statement, and a later one that finds no worker running after a
start that failed. `sirius_gateway_restart` and the gateway's own restarts of running workers
reuse what it read then; a restart before any start reads them. The other settings are read
when they are used, so a change applies from the next statement.

| Setting | Default | What |
|---|---|---|
| `sirius_gateway_duckdb_binary` | | DuckDB that runs each spawned worker |
| `sirius_gateway_sirius_extension` | | Sirius extension the workers load; empty runs CPU workers, for tests |
| `sirius_gateway_worker_init` | | SQL each worker's session runs after the exchange settings. It must not change them: a worker whose exchange settings differ from the ones it connected with fails every distributed query. On Sirius workers `SET gpu_execution = true` follows it: the gateway turns that setting off and on around a describe and a catalog read |
| `sirius_gateway_exchange_host_staging` | `auto` | `sirius_exchange_host_staging` for every worker: `auto` (the NVLink fabric where it reaches, else TCP lanes to workers on other hosts), `always`, `never` (the fabric, else NIXL to every peer) or `remote` |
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
| `sirius_gateway_statement_timeout` | 3600 | Seconds before a statement is cancelled, counted from the start of its describe if it has one; 0 is none. A worker waiting on a peer that never ran the query has no bound of its own |
| `sirius_gateway_cancel_grace` | 30 | Seconds a cancelled statement may keep running before its workers are killed |
| `sirius_gateway_worker_boot_id_sql` | `SELECT boot_id FROM sirius_worker_info()` | Names a registered worker's process |
| `sirius_gateway_worker_joined_sql` | `SELECT joined FROM sirius_worker_info()` | Says whether that process has joined a set of workers, so must restart to join another; empty restarts it every time, which needs a `sirius_gateway_worker_exit_sql` that a process that has not joined accepts: `sirius_worker_exit()` refuses there |
| `sirius_gateway_worker_exit_sql` | `CALL sirius_worker_exit()` | Ends it, for its launcher to restart it |
| `sirius_gateway_query_id_setting` | `sirius_distributed_query_id` | Setting that carries K to each worker; empty sends none, and then no plan is shared and a cancel is `quack_cancel` |
| `sirius_gateway_coordinator` | true | Runs each statement through the coordinator, which also shares worker 0's plan of each read; false runs it as the gateway did without one |
| `sirius_gateway_worker_describe_sql` | `auto` | Query that returns worker 0's description of its plan of the read `{sql}`, as one row with one BLOB; an empty BLOB says that the read has no plan to share. `auto` is `SELECT description FROM sirius_worker_describe({sql})` for Sirius workers, and no shared plan for workers without Sirius, as is an empty value |
| `sirius_gateway_worker_use_plan_sql` | `CALL sirius_worker_use_plan({query}, {description})` | Statement that gives a worker the plan `{description}` to follow for query `{query}`, on the worker's second session. It returns the columns `query` and `bytes`: the query it keeps the plan for and the plan's size. Empty shares no plan |
| `sirius_gateway_read_retries` | 1 | Times a read runs again after it lost a worker |
| `sirius_gateway_health_interval` | 5 | Seconds between the monitor's rounds of health calls; 0 makes none |
| `sirius_gateway_worker_health_sql` | `FROM sirius_worker_info()` | The health call; a column named `query` is taken as the query the worker runs, and one named `boot_id` as its process, which must be the id that `sirius_gateway_worker_boot_id_sql` gives for a restart to be seen |
| `sirius_gateway_health_timeout` | 60 | Seconds without an answer after which a worker that runs no statement is lost. A worker whose port takes no connection is lost at once, and a worker that answers late during a statement is only reported; 0 only reports. `sirius_gateway.sh` sets it from `SIRIUS_GATEWAY_HEALTH_TIMEOUT` |
| `sirius_gateway_worker_cancel_sql` | `auto` | Statement that cancels query `{query}` on a worker's second session. `auto` is `CALL sirius_worker_cancel({query})` for Sirius workers, and `quack_cancel` on the first session for workers without Sirius, as is an empty value |

## Limits

- **One statement at a time** for the whole gateway. Without the coordinator that includes the
  catalog reads of each client's `ATTACH`.
- **What the gateway binds:** only statements over what its copy of the catalog keeps. A
  statement over a table, a file or a view over either is not bound: it is not refused early,
  and its result is kept whole on the gateway. A change that does not go through the DDL log is
  not in the copy: an object a worker's own launcher made, or the effect of `ALTER` on anything
  but a view. A variable takes its value in the copy from the copy's own run of its query, under
  the catalog lock that every bind takes: a costly query delays the other clients' binds once,
  and a value that depends on `random()`, `now()` or a table is not the workers'.
- **Files of a statement that DuckDB runs:** the rule that every worker has the same files (see
  "Same files on every worker" in [The plan rewrite](distributed-sirius.md#the-plan-rewrite)) is
  checked only where Sirius plans the
  statement: a `SELECT`, and a `COPY` that the GPU takes. `CREATE TABLE AS`, `INSERT ... SELECT`,
  `EXPLAIN ANALYZE` and any other `COPY` run on DuckDB on every worker, each over all the files
  that worker lists, and nothing compares those lists.
- **Catalog reads on the second session:** that session is not the one statements run on. It has
  neither their temporary objects nor the settings and variables a client set, so `duckdb_settings()`
  shows a worker's defaults there. A catalog read that gives no answer in 10 s (or the statement
  timeout, if that is shorter) is cancelled there with `quack_cancel`, and the statement runs
  again through its turn.
- **A read that is passed on holds the turn** until the client has read it or stopped, or the
  statement timeout ends it. The monitor ends it after its round of health calls, so a worker
  that newly gives no answer delays that end by about 2 s (4 s for a registered worker). On the
  console, a statement with two passed-on reads fails if its second read starts while the first
  still holds the turn, as in a `UNION ALL` of the two: the second could wait for the statement
  timeout. A plan that reads the first to its end before it starts the second, such as a hash
  join of the two, runs. Run them as two statements.
- **Shared worker sessions:** a client's `SET` reaches every client's statements, and is logged and
  replayed. `CREATE TABLE` and `INSERT` give one copy of the rows per worker. `now()` and `random()`
  evaluate on each worker. A `ROLLBACK` does not undo what ran on the workers.
- **A statement that calls a gateway function** runs in the client's gateway session, so it may
  read nothing else there: a table, a file or another table function in it is refused, and so
  is DML or a `COPY` in one of its CTEs. The name of one of its own CTEs is not a table.
- **SQL in a string:** the router refuses `query`, `query_table` and
  `json_execute_serialized_sql`, but not `gpu_execution('<sql>')`, which also takes SQL in a
  string. In a statement that it searches by name, an alias or a CTE of such a name before a
  parenthesis is refused too (`CREATE VIEW v AS SELECT * FROM (VALUES (1)) query(a)`), which errs
  on the safe side. The refusal of
  console-only calls guards against mistakes, not against a client, whose token already runs any
  SQL on every worker.
- **`sirius_gateway_run` runs at bind time**, except for a read the gateway planned: on the
  gateway's console, a `PREPARE` or an `EXPLAIN` of a `sirius_gateway_run` call runs any other
  statement on every worker. A prepared read that the gateway planned can be executed once: its
  result is passed on and not kept, and a second `EXECUTE` fails with "this result was read
  already".
- **`nextval` in a `SELECT`:** the bind sees that `SELECT nextval('s')` changes state, so it is
  logged and replayed. Without the coordinator, or in a statement the gateway does not bind, the
  parser sees a read, and it is not.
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
  restart of the workers repeats the logged writes in that file. A read that runs again after it
  lost a worker repeats what it changed there too, such as a `nextval` of a sequence in that
  file.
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
  misses a worker that hangs with its port open, and a worker that its launcher has already
  started again on the same port. Unless `sirius_gateway_health_timeout` is 0, the monitor's
  health calls find the second at once, and the first once no statement runs: during a statement
  such a worker is only reported as late, and the statement timeout ends the statement. The
  monitor makes no health calls with the coordinator off or with
  `sirius_gateway_health_interval` at 0: nothing then finds either worker. The
  gateway cannot kill a registered worker; a cancel it ignores holds the gateway's turn for up to
  the grace period plus 15 s, and the cluster is then `failed`.
- **Joins** wait up to 10 minutes each, also for a worker that takes the connection and gives no
  answer, and a registered worker whose launcher is gone fails every restart until it is dropped.
- **Cancel tests on GPU workers:** `distributed/cancel.test` cancels a read while its plan is
  made. No other phase of a query has such a test.
- **Health calls** tell whether a worker answers and which query it runs, not how loaded it is.
- **A second session that is busy when the workers stop** keeps its attachment in the gateway
  (`sirius_control_<i>_<n>`) until the gateway exits: one for each call that is stuck at a stop.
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
| `sirius_gateway_coordinator.test` | The coordinator: a query's record, a refused statement that reaches no worker, what is and is not bound, a result of many chunks passed on, a client that stops reading, a catalog read without a turn, health calls, a late worker and a lost one, a read that runs again after a kill, the cancel by number, a plan that worker 0 describes and every worker follows, the statements that share none, the timeout counted from the describe, and the switch that turns the coordinator off |
| `sirius_gateway_catalog_copy.test` | What the gateway's copy of the catalog applies and what it does not: a plain `EXPLAIN`, a variable that cannot be set there, a statement that reads a file, the schema that `USE` sets |

On two GPU workers that the gateway starts on GPU 0, the files of `gateway/test/sql/distributed/`,
with `pixi run test-distributed-sql` (it needs `pixi run build-distributed` and one GPU; the command
above and `pixi run test-gateway` skip these files):

| File | Covers |
|---|---|
| `distributed/aggregate.test` | Grouped, global and filtered aggregates |
| `distributed/join.test` | A small build side, a join of a table with itself, a filtered build side, a full outer join; `shared_plan` is true |
| `distributed/sort.test` | A full sort, a limit above a sort, a sort of an aggregate; `shared_plan` is true |
| `distributed/pin_byte_range.test` | A pin of a one-file table that both workers split by byte range: each row once, with and without the coordinator |
| `distributed/cancel.test` | A read cancelled while its plan is made, with and without a shared plan; the workers keep serving |

Each file writes its Parquet files, runs a query through `sirius_gateway_run` and again on the
runner's own DuckDB, and the two answers must be equal. A new behaviour that shows in a query's
answer gets a file there: it needs no compile. Wire formats, credits, failed writes and the shape of
a plan stay C++ unit tests. `pixi run test-distributed-sql` sets `SIRIUS_ENABLE_TEST_OPTIONS=1`,
which `cancel.test` needs for the test option that holds its plan.

The query-number rules, `sirius_worker_info`'s boot id, `joined` and running query, and
`sirius_worker_cancel` are unit-tested in `test/cpp/exchange/test_exchange_query_windows.cpp` and
`test_exchange_plan_reuse.cpp`; a worker's refusal of another file list in
`test/cpp/planner/test_distributed_scan_refusals.cpp`. For the shared plan: what
`sirius_worker_describe` and `sirius_worker_use_plan` refuse, and the descriptions a worker
keeps, in `test_exchange_query_windows.cpp`; that `sirius_worker_describe` describes the plan the
statement runs in `test/cpp/planner/test_describe_run_plan.cpp`; a worker that plans query K from
the description it was given, and one that refuses a description of other files, in
`test_exchange_plan_reuse.cpp`; a worker that builds another worker's description, and one that
refuses a description of another plan, in `test_exchange_distribute_plan.cpp`; a description that
is the same after its bytes in `test_distributed_scan_refusals.cpp`.
`pixi run build-distributed-tests` builds the unit tests of distributed execution, and
`pixi run test-distributed` runs them with the SQL tests above on CPU workers and the script tests.

## Files

| Path | What |
|---|---|
| `gateway/src/statement_router.cpp` | Routing |
| `gateway/src/coordinator.cpp` | The coordinator: a query's record and life, the bind before the queue, the result passed on, the retry, the monitor |
| `gateway/src/shadow_catalog.cpp` | The gateway's copy of the workers' catalog, made from the DDL log; and the bind |
| `gateway/src/statement_dispatcher.cpp` | How a query runs on the workers today: the same statement to each (`statement_dispatcher`), over the fan-out and the cancel ladder (`worker_calls`). The gateway holds a `dispatcher`, so a dispatcher of stages is to stand beside it |
| `gateway/src/gateway_state.cpp` | FIFO turn, query numbers, one run of a statement in phases, outcomes and their kinds, DDL log and its file, registry, joins, the wait for workers, the second sessions |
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
| `src/exchange/worker_control.cpp` | `sirius_worker_info` (pid, boot id, joined, running query), `sirius_worker_exit`, `sirius_worker_cancel`, `sirius_worker_describe`, `sirius_worker_use_plan` |
