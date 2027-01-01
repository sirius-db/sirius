# Distributed quick start: Sirius on several machines

Three commands put the GPUs of several machines behind one SQL endpoint: a gateway, one node
per GPU machine, and a client. The client runs plain SQL. The gateway sends each statement to
every worker (one process per GPU), and worker 0 returns the result. Every worker runs the whole
statement, and for a read worker 0 decides the distributed plan for all of them
([what the coordinator does](distributed-gateway.md#what-the-coordinator-does-and-what-it-leaves-to-the-workers)).
How the gateway works is in
[Distributed Gateway](distributed-gateway.md); how a query runs across workers is in
[Distributed Execution](distributed-sirius.md).

One machine does not need any of this, even with several GPUs: `pixi run duckdb` uses every
visible GPU in one process.

Through the gateway, CPU fallback is off on every worker: a query that Sirius cannot run on the GPU
fails instead of running on the CPU.

```bash
pixi run sirius-gateway           # on one machine; it needs no GPU
pixi run sirius-node              # on each GPU machine
pixi run sirius-client            # a DuckDB shell whose statements go to the gateway
```

## Contents

- [Prerequisites](#prerequisites)
- [Configure](#configure)
- [Run](#run)
- [What the gateway keeps](#what-the-gateway-keeps)
- [Recovery](#recovery)
- [Slurm](#slurm)
- [Benchmark run](#benchmark-run)
- [Troubleshooting](#troubleshooting)

## Prerequisites

| What | Why |
|---|---|
| The same Sirius checkout at the same path on every machine, built there with `pixi run build-distributed` | Every worker runs the same build. A checkout on a shared file system is built once. The Slurm script starts every node from the submit directory |
| The data at the same path on every machine | Every worker runs the same SQL, so `read_parquet('/data/...')` must resolve on each |
| A shared `$HOME`, or `pixi run sirius-node --gateway HOST:PORT --token-file FILE --fingerprint F` on a node without it (or export `SIRIUS_GATEWAY_TOKEN` instead of `--token-file`) | Nodes and clients read the gateway's address, token and TLS fingerprint from `~/.sirius/gateways/<cluster>/gateway.conf`. For a node without it, `FILE` holds that file's `gateway_token` and `F` is its `gateway_fingerprint` |
| Free TCP ports, open between the machines | The gateway listens on 9494. The worker on a node's i-th GPU listens on 9500 + i (Quack) and 27000 + i (exchange) |

`pixi run build-distributed` builds Sirius, which includes NIXL, and the gateway
(`make -C gateway release`). It leaves the unit tests out: `pixi run build-distributed-tests` also
builds those of distributed execution, and `pixi run make` builds all of them. See
[Settings and build](distributed-sirius.md#settings-and-build).

Distributed execution needs a build from source. The released extension (`INSTALL sirius`) does
not register the settings and functions of distributed execution, so it cannot be a worker.

## Configure

One file, `~/.sirius/sirius.yaml`, configures every machine when `$HOME` is shared. The launch
scripts read its `sirius.distributed` section; Sirius ignores that section, and the rest of the
file configures Sirius on each worker as usual. The scripts look for the file where Sirius does:
`$SIRIUS_CONFIG_FILE` when it is set, and a missing file there is an error; otherwise
`./sirius.yaml`, then `~/.sirius/sirius.yaml`. Every key is optional.

```yaml
sirius:
  distributed:
    cluster: tpch               # the gateway's name
    gateway:
      port: 9494
      min_workers: 8            # the first statement waits for this many workers
      join_wait: 600            # for at most this many seconds
      networks: 10.87.140.0/24  # listen on this host's first address in these CIDRs
      # host: 10.87.140.52      # or on this address; wins over networks
    node:
      gpus: all                 # all, a list such as [0, 1], or slurm
      cpus: auto                # auto: each worker on its own CPUs, next to its GPU; all: shared
      networks: 10.87.140.0/24  # each worker's listen and exchange address
      quack_port: 9500          # worker i: 9500 + i
      exchange_port: 27000      # worker i: 27000 + i
    exchange:                   # the gateway gives every worker these
      # host_staging: auto      # auto: NVLink where the fabric reaches (mnnvl), else TCP lanes
      #                         # to workers on other hosts. Leave it unset with ucx.rails: true,
      #                         # which makes it never (RDMA from the GPU)
      tcp_lanes: 0              # 0: 16 shared by the workers of a host
      mnnvl: auto               # auto | require | off: NVLink between nodes (fabric memory)
      # For NVLink between nodes: larger rings (2.25 GiB of GPU memory per worker at 8 workers,
      # against 576 MiB) and, under ucx, rails: true
      # frame_bytes: 16777216
      # send_frames: 32
      # recv_frames_per_peer: 16  # over TCP lanes, one frame in flight per lane
      # max_queued_bytes: 4294967296  # the send queue; the batches in it hold GPU memory
    # ucx:                      # default: tcp on the interface that holds the worker's address
    #   rails: true             # every transport on the GPU rail NICs
```

Each key sets an environment variable that the scripts read. A variable you export wins over
the file. Any error in the section, such as an unknown key or a value that is not a string,
number or list, stops the scripts before they apply any of it. `gateway.min_workers`,
`gateway.join_wait` and `gateway.statement_timeout` must be whole numbers.

| Key | Variable | Default | What |
|---|---|---|---|
| `cluster` | `SIRIUS_CLUSTER` | `default` | Names the gateway and its state directory. One gateway per name runs at a time |
| `gateway.port` | `SIRIUS_GATEWAY_PORT` | 9494 | The gateway's client port. The gateway script's second argument wins over it |
| `gateway.min_workers` | `SIRIUS_GATEWAY_MIN_WORKERS` | 1 | `sirius_gateway_min_workers`: registered workers the first statement waits for |
| `gateway.join_wait` | `SIRIUS_GATEWAY_JOIN_WAIT` | 600 | `sirius_gateway_join_wait`: seconds a statement waits for them before it fails, at most a year |
| `gateway.statement_timeout` | `SIRIUS_GATEWAY_STATEMENT_TIMEOUT` | 3600 | `sirius_gateway_statement_timeout`: seconds a statement runs before the gateway cancels it on every worker; 0 is none. Clients cannot set it |
| `gateway.host` | `SIRIUS_GATEWAY_HOST` | | The address the gateway listens on |
| `gateway.networks` | `SIRIUS_GATEWAY_PRIORITY_NETWORKS` | | Or this host's first address in these CIDRs (`;` or `,` between them). Without either, the address of the default route's interface; with workers spawned on this host, 127.0.0.1 |
| `node.gpus` | `SIRIUS_NODE_GPUS` | `all` | The GPUs that get a worker: `all` (the entries of `CUDA_VISIBLE_DEVICES` when that is set), a list, or `slurm` (the GPU Slurm gave the task) |
| `node.cpus` | `SIRIUS_NODE_CPUS` | `auto` | The CPUs of each worker. `auto`: its GPU's share of the cores next to that GPU (on a GB200 node, 36 of the 72 on the GPU's socket), or the CPUs the node script was started with when those are fewer than the host's, as under a Slurm that binds tasks to cores. `all`: every CPU the script was started with, shared by the host's workers |
| `node.networks` | `SIRIUS_NODE_NETWORKS` | the gateway's subnet | Each worker listens on this node's first address in these CIDRs, and UCX uses that address's interface unless `ucx.net_devices` names others or `ucx.rails` takes the rail NICs |
| `node.quack_port` | `SIRIUS_NODE_QUACK_PORT` | 9500 | First worker's Quack port |
| `node.exchange_port` | `SIRIUS_NODE_EXCHANGE_PORT` | 27000 | First worker's exchange port |
| `exchange.host_staging` | `SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING` | `auto`; `never` with `ucx.rails: true` | `sirius_gateway_exchange_host_staging`, which the gateway sets as `sirius_exchange_host_staging` on every worker. `auto` reaches workers on other hosts over the NVLink fabric where it reaches, else over TCP lanes. With RDMA between hosts on other devices than the rails, set `never` |
| `exchange.tcp_lanes` | `SIRIUS_GATEWAY_EXCHANGE_TCP_LANES` | 0 | `sirius_gateway_exchange_tcp_lanes`: TCP lanes per worker, at most 64. 0 shares 16 among the workers of a host, at least 2 each |
| `exchange.mnnvl` | `SIRIUS_GATEWAY_EXCHANGE_MNNVL` | `auto` | `sirius_gateway_exchange_mnnvl`, which the gateway sets as `sirius_exchange_mnnvl` on every worker: workers on other nodes of the NVLink domain exchange over NVLink |
| `exchange.frame_bytes` | `SIRIUS_GATEWAY_EXCHANGE_FRAME_BYTES` | 8388608 | `sirius_gateway_exchange_frame_bytes`: the exchange's frame size |
| `exchange.send_frames` | `SIRIUS_GATEWAY_EXCHANGE_SEND_FRAMES` | 16 | `sirius_gateway_exchange_send_frames`: send frames shared by a worker's peers |
| `exchange.recv_frames_per_peer` | `SIRIUS_GATEWAY_EXCHANGE_RECV_FRAMES_PER_PEER` | 8 | `sirius_gateway_exchange_recv_frames_per_peer`: receive frames each peer may fill; over TCP lanes, one frame in flight per lane |
| `exchange.max_queued_bytes` | `SIRIUS_GATEWAY_EXCHANGE_MAX_QUEUED_BYTES` | 1073741824 | `sirius_gateway_exchange_max_queued_bytes`: bytes queued to a worker's peers before its exchange sinks wait |
| `ucx.tls` | `UCX_TLS` | `cuda_copy,cuda_ipc,tcp,self`; `all` with `ucx.rails: true` | UCX transports; the default is `scripts/launcher_env.sh`'s |
| `ucx.net_devices` | `UCX_NET_DEVICES` | the interface of the worker's address; the rail NICs with `ucx.rails: true` | UCX devices, for example `mlx5_0:1`. Never list bond0 with rail NICs: UCX then hangs reaching a peer's bond0 address from a rail NIC |
| `ucx.rails` | `SIRIUS_UCX_RAILS` | `false` | `true` puts UCX on the host's GPU rail NICs: `ucx.tls` then defaults to `all` and `ucx.net_devices` to the active RDMA ports in no bond at the highest link speed (on GB200 nodes `mlx5_0:1,mlx5_1:1,mlx5_4:1,mlx5_5:1`). Notifications over RC on them let the exchange over NVLink reach full speed. A launcher that starts workers fails on a host without such NICs; a gateway that starts none only takes `exchange.host_staging: never` from it |

A gateway on an address other than loopback serves TLS. It writes the subnet of its address to
`gateway.conf`, and nodes without `node.networks` pick their address in that subnet.

## Run

**1. Gateway**, on a machine with the build that shares `$HOME` with the others:

```bash
pixi run sirius-gateway
```

It prints its address and what to run next, then opens its console, a DuckDB shell where
`FROM sirius_gateway_status()` shows the workers. It serves until the console's stdin closes
(Ctrl-D). `pixi run sirius-gateway --serve` has no console and serves until it is killed.
`pixi run sirius-gateway N` instead starts N workers on this machine, worker i on GPU i, or on
entry i of the gateway's `CUDA_VISIBLE_DEVICES` when that is set; it also replays the saved DDL
log when it restarts.

**2. Nodes.** On each GPU machine, check it, then start its workers:

```bash
pixi run sirius-node --check                      # the build, the GPUs, the gateway
pixi run sirius-node --check --data /data/tpch    # also a path every worker reads
pixi run sirius-node
```

`--check` prints one `ok` or `FAIL` line per check, each failure with a fix, and ends with
`node ready for gateway <cluster>`. `sirius-node` starts one worker per GPU, each under
`scripts/sirius_worker.sh`, which starts the worker again whenever it exits and registers it
with the gateway. Workers started before the gateway wait for its `gateway.conf`. Logs are in
`/tmp/sirius_node_<user>_<cluster>/worker_<port>/worker.log` and `register.log`. Sirius's own log
of every worker goes to `log/` under the directory the node was started in; export
`SIRIUS_WORKER_LOG_ROOT=<dir>` to give each worker `<dir>/<short hostname>-<quack port>/`, which
nodes that share a file system need (the Slurm launcher sets it). Ctrl-C stops the
node's workers. If one worker's script exits on an error it cannot retry, the node stops all its
workers.

Each worker sizes its host memory on its own. By default it takes 0.9 of the RAM of its GPU's NUMA
node (`memory.host.capacity_fraction`), so several workers on one machine together ask for more
than the machine has, and the kernel can kill workers. With N workers on a machine, set
`memory.host.capacity_bytes` to about `0.6 x RAM / N` in `sirius.yaml`. Do not divide by the
machine's NUMA nodes as well: a worker has a host memory space only for the NUMA node of its own
GPU.

**3. Client**, on any machine with the build and the shared `$HOME`:

```bash
pixi run sirius-client
```

```sql
CREATE VIEW lineitem AS FROM read_parquet('/data/tpch/lineitem/*.parquet');
SELECT l_shipmode, count(*) FROM lineitem GROUP BY ALL;   -- every worker runs it; worker 0 answers
FROM sirius_gateway_status();                             -- one row per worker, on the gateway
```

The first statement waits until `gateway.min_workers` workers are registered, for at most
`gateway.join_wait` seconds, then starts them. While it waits, `sirius_gateway_status()` says
`waiting for N workers (sirius_gateway_min_workers); M are registered`. Other arguments go to
DuckDB: `pixi run sirius-client -c 'FROM sirius_gateway_status()'` runs one statement and exits.
A pixi task parses its extra arguments again and drops quotes inside them, so for SQL with
string literals call the script itself, `pixi run scripts/sirius_client.sh -c "..."`, or pass a
file: `pixi run sirius-client < queries.sql`.
The client keeps the token off its command line: it writes the `ATTACH` to `client.init.sql`
next to `gateway.conf` and passes that file with `-init`. That file reads `~/.duckdbrc` first,
which `-init` would otherwise skip.

To run another cluster, set `SIRIUS_CLUSTER=<name>` for the gateway, and pass
`--cluster <name>` to `sirius-node` and `sirius-client` (for the client, as the first argument).

## What the gateway keeps

`scripts/sirius_gateway.sh` keeps its state in `~/.sirius/gateways/<cluster>/`, mode 700:

| File | What |
|---|---|
| `gateway.conf` | `gateway=<host>:<port>`, `gateway_token`, `gateway_fingerprint` (with TLS), `gateway_id` (new at each start), `networks` (the subnet of the gateway's address). Rewritten at each start; nodes read it again every 10 s |
| `token` | The client token, made once and kept, so it stays valid across restarts. `SIRIUS_GATEWAY_TOKEN` overrides it |
| `tls/` | The gateway's TLS key pair, kept, so its fingerprint stays valid |
| `ddl.sql` | The DDL log, mode 600, replayed on every start of the workers. Statements that carry credentials are not saved |
| `client.init.sql` | Mode 600: the `ATTACH` with the token that `sirius-client` passes to DuckDB with `-init` |
| `lock` | Held by the running gateway, so a second one with the same name refuses to start |

The gateway also holds `~/.sirius/gateways/port_<hostname>_<port>.lock`, so a second gateway of
yours on the same machine and port refuses to start, whatever its name.

Worker init files and the logs of spawned workers are in `/tmp/sirius_gateway_<user>_<cluster>`,
mode 700, or the gateway script's third argument, whose mode the script leaves as it is. Each
node keeps its worker configs and state in
`/tmp/sirius_node_<user>_<cluster>/`, mode 700. Each worker's directory, `worker_<port>/`, holds
`worker.log`, `register.log`, the worker's token, and `register.sql` (mode 600): the
`sirius_gateway_add_worker` call that registers the worker, which `sirius_worker.sh` feeds to
DuckDB on stdin so that no token is on a command line. Its `lock` is held by the worker's
`sirius_worker.sh`, so a second one on the same directory refuses to start.

## Recovery

| Event | What happens |
|---|---|
| A worker dies between statements | Its node starts it again, after 1 s, doubling up to 30 s. Before the next statement the gateway probes each registered worker's Quack port for 2 s. If the worker is still down, the gateway restarts every worker, replays the DDL log, then runs the statement. The probe does not catch a worker that is already back ([Limits](distributed-gateway.md#limits)) |
| A worker dies during a statement | The statement fails and the cluster is `failed`. The next statement restarts every worker and replays the DDL log |
| The gateway restarts | Start it again with `pixi run sirius-gateway`. Its new `gateway_id` tells the nodes to register their workers again, within 10 s. The first statement waits for `gateway.min_workers`, restarts every worker (each worker process that joined the old gateway's workers exits, and its node starts it again), and replays `ddl.sql`. A saved entry that now fails on every worker is skipped and dropped from `ddl.sql`; the status `error` column says `skipped saved DDL entry N: ...`. Statements with credentials, such as `CREATE SECRET`, are not saved: run them again, or put them in `sirius_gateway_worker_init` (`SET GLOBAL` on the gateway's console). A saved view that needs a missing secret is skipped, so create it again after the secret |
| `ddl.sql` cannot be written | The statement still succeeds. The status `error` column says `cannot save the DDL log: ...`, while the cluster stays `ready` |
| A node is added | Start `sirius-node` on it. Its workers register, and every worker restarts at the next statement |
| A node is removed | Stopping it leaves its workers registered, and every restart fails until they are dropped: `CALL sirius_gateway_drop_worker('<host>:<port>')` on the gateway's console |

A node started with `--gateway` has no `gateway.conf` to watch: after the gateway restarts,
restart `sirius-node` there.

## Slurm

```bash
sbatch -N2 scripts/sirius_slurm.sbatch               # from the Sirius checkout
SIRIUS_CLUSTER=<job id> pixi run sirius-client
```

The job runs the gateway on its first node, without a GPU, named after the job id, with
`min_workers` equal to the job's task count. Each task is one worker on one GPU
(`--gpus-per-task=1`): `sirius_node.sh --gpus slurm`, with Quack port 9500 + `SLURM_LOCALID` and
exchange port 27000 + `SLURM_LOCALID`. The script asks for 4 tasks per node;
`sbatch -N2 --ntasks-per-node=2 scripts/sirius_slurm.sbatch` uses 2 GPUs per node. The gateway
serves until the job ends. If either the gateway's step or the workers' step exits, the job stops
the other and ends with exit code 1. At exit the script removes `~/.sirius/gateways/<job id>/`,
so the job's token, keys and DDL log go with it. It needs a shared `$HOME`. Each worker's
Sirius log goes to `log/<short hostname>-<quack port>/` under the submit directory; an exported
`SIRIUS_WORKER_LOG_ROOT` names another root.

Tested on two GB200 nodes with 2 GPUs each (`sbatch -N2 --ntasks-per-node=2`): a count at SF100
and TPC-H Q12 were correct, and cancelling the gateway's step ended the job with exit code 1.

## Benchmark run

How to run a benchmark on a machine Slurm does not schedule, such as a standalone NVL4 node
(4 GPUs), to checked numbers. On a node Slurm schedules, use the [Slurm launcher](#slurm)
instead: a process started outside Slurm there can get the node drained. One script starts a
gateway and one worker per GPU, on one machine or on several, sends the SQL through the client,
and stops everything. The steps were run on 2026-11-10 at SF100, on one machine and on two
(8 workers).

The machine needs `nvidia-smi` and `ss` on `PATH`, the build of [Prerequisites](#prerequisites),
and the dataset as Parquet, one folder per table: `lineitem/*.parquet`, `orders/*.parquet`, ...
Export three absolute paths:

```bash
export CHECKOUT=<the checkout> DATA=<the dataset> OUT=<a new run folder>
```

### 1. Check the machine

```bash
ls -d "$CHECKOUT/build/release/libsirius.so" "$DATA/lineitem"       # prints both paths
nvidia-smi -q | grep -A4 "^ *Fabric$"                               # State: Completed, per GPU
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader   # prints nothing
ss -ltn | grep -E ':(9494|950[0-9]|2700[0-9]) '                     # prints nothing
```

The last two show that no process holds a GPU and that the ports are free: the gateway takes
9494, and worker i takes 9500 + i and 27000 + i. If they print something, see
[When it goes wrong](#when-it-goes-wrong). With several machines, run the four checks on each.

### 2. Config and queries

Use a new `$OUT` for every run: the worker logs append, the other files are overwritten.

```bash
mkdir -p "$OUT/spill"
cat > "$OUT/config.yaml" << EOF
sirius:
  memory:
    gpu:
      usage_limit_fraction: 0.8841
      downgrade_trigger_fraction: 0.9089
      downgrade_stop_fraction: 0.6786
    host: { capacity_bytes: 200Gi }    # per worker: about 0.6 x RAM / the machine's workers
    disk: { disk_id: 0, capacity_bytes: 1000000000000, downgrade_root_dirs: "$OUT/spill" }
  executor:
    pipeline: { num_threads: 7 }
    task_creator: { num_threads: 1 }
    downgrade: { num_threads: 2 }
    scan_manager: { num_threads: 9, uring_n_reactors: 1, cache: { mode: none } }
  operator_params:
    scan_task_batch_size: 901Mi
    hash_partition_bytes: 1067Mi
    concat_batch_bytes: 2552Mi
    sort_sample_bytes: 201Mi
    max_build_hash_table_bytes: 6358Mi
    max_build_probe_resident_bytes: 16Gi
    max_sort_partition_memory_fraction: 0.4330
    mark_join_build_switch_ratio: 10.1054
    dynamic_filter_domain_coverage_threshold: 0.6257
    dynamic_filter_keep_threshold: 0.8144
EOF
```

The config was tuned at SF10000 on GB200 nodes with 4 workers each, and runs SF100 unchanged;
[Configuration](configuration.md) explains the keys.

`run.sql` creates a view per table and runs each query twice, here five queries:

```bash
# The TPC-H validation texts, with Q11's fraction (0.0001 / SF) set for SF100
q=$(python3 "$CHECKOUT/test/performance/queries.py" render 100)
{
  printf '.mode csv\n.timer on\n'
  for t in customer lineitem nation orders part partsupp region supplier; do
    echo "CREATE OR REPLACE VIEW $t AS FROM read_parquet('$DATA/$t/*.parquet');"
  done
  for n in 1 3 6 11 12; do                              # $(seq 1 22) for all
    for run in 1 2; do
      echo "SELECT 'Q$n run $run' AS marker;"
      cat "$q/q$n.sql"
    done
  done
  echo "FROM sirius_gateway_status();"                  # every worker up, no last_error
} > "$OUT/run.sql"
```

Start narrow: the few queries the question is about. "Cold" is a query's first run, "warm" the
second; the first query of a script is slower still, so keep the query order when comparing
runs. On a machine other people use, repeat a run before quoting it.

### 3. Run

Save this script as `$OUT/run.sh`. One run of it is one arm, with fresh workers.

```bash
: "${CHECKOUT:?} ${DATA:?} ${OUT:?}"                      # exported, absolute paths
NODES=""                                                  # other machines, as "node2 node3": see More machines
export SIRIUS_CLUSTER=bench SIRIUS_GATEWAY_MIN_WORKERS=4  # the workers of all machines together
export SIRIUS_CONFIG_FILE=$OUT/config.yaml
export SIRIUS_GATEWAY_JOIN_WAIT=120                       # seconds the first statement waits for the workers
state=$HOME/.sirius/gateways/$SIRIUS_CLUSTER
if ss -ltn | grep -E ':(9494|950[0-9]|2700[0-9]) '; then   # an old gateway or worker, or another user's
  echo "ports in use"; exit 1
fi
cd "$CHECKOUT" && git log -1 --oneline > "$OUT/env.txt"
if [ -e "$state/lock" ] && ! flock -n "$state/lock" true; then   # a running gateway holds it
  echo "a gateway still runs"; exit 1
fi
rm -rf "$state"                                           # or the gateway replays the last run's views
mapfile -t vars < <(env | grep '^SIRIUS_')                # %q: a ; or a space in a value cannot split the command
on_node="cd $CHECKOUT && env $(printf '%q ' "${vars[@]}")$(command -v pixi) run scripts/sirius_node.sh"
stop()
{
  for n in $NODES; do ssh "$n" "pkill -u $USER -f 'sirius_node_${USER}_${SIRIUS_CLUSTER}[/]'"; done
  kill $(jobs -p) 2> /dev/null; wait; rm -rf "$state"
}
trap 'exit 1' INT TERM
trap stop EXIT                                            # stops everything, also on Ctrl-C
scripts/sirius_gateway.sh --serve > "$OUT/gateway.out" 2>&1 &
gateway=$!
until (. "$state/gateway.conf" && exec 3<> "/dev/tcp/${gateway%:*}/${gateway##*:}") 2> /dev/null; do
  kill -0 $gateway 2> /dev/null || { echo "no gateway: see $OUT/gateway.out"; exit 1; }
  sleep 1                                                 # the file is there before the port listens
done
scripts/sirius_node.sh --check --data "$DATA" || exit 1
for n in $NODES; do ssh "$n" "$on_node --check --data $DATA" || exit 1; done
scripts/sirius_node.sh > "$OUT/node.out" 2>&1 &           # one worker per GPU
for n in $NODES; do ssh "$n" "$on_node" > "$OUT/node-$n.out" 2>&1 & done
scripts/sirius_client.sh -bail < "$OUT/run.sql" > "$OUT/client.txt" 2>&1 &
wait $!; rc=$?                                            # waited for, so that Ctrl-C stops the script at once
sleep 5                                                   # the workers flush their logs every 3 s
[ $rc -eq 0 ] || { echo "the client failed: see $OUT/client.txt"; exit 1; }
```

Run it in a shell that has `CHECKOUT`, `DATA` and `OUT` exported:

```bash
cd "$CHECKOUT" && pixi run bash "$OUT/run.sh"
```

The script prints the node check (`ok` lines, then `node ready for gateway bench`) and returns
when the client is done; the workers need about 10 s to start. `-bail` stops the client at the
first failed statement, and the script then exits 1. Ctrl-C, or `kill` of the script, stops the
gateway and every worker within seconds.

| File in `$OUT` | What |
|---|---|
| `client.txt` | For each run: the marker, the answer, then the query's `Run Time` (the second after the marker). Lines end in CR. Large when a query returns many rows |
| `node.out`, `node-<machine>.out`, `gateway.out` | Launch output: `registered with the gateway`, `worker exited` |
| `env.txt` | The commit |

Each worker's output is in `/tmp/sirius_node_<user>_bench/worker_<port>/worker.log` on its machine.
That folder and `/tmp/sirius_gateway_<user>_bench` hold the gateway's token: delete them when
done.

### 4. Check the result

```bash
grep -c "Error" "$OUT/client.txt"                                   # 0
grep -c ",up,ready," "$OUT/client.txt"                              # the number of workers
nvidia-smi --query-compute-apps=pid --format=csv,noheader           # nothing: every worker is gone
tr -d '\r' < "$OUT/client.txt" |                                    # seconds per run
  awk '/^Q[0-9]+ run [12]$/ { q = $0; n = 0 } /^Run Time/ && q != "" && ++n == 2 { print q, $5; q = "" }'
```

Then compare every answer with an independent engine on the same data. The build's shell,
started without Sirius, is a plain DuckDB on the CPU:

```bash
sed '$d' "$OUT/run.sql" > "$OUT/ref.sql"                            # without the gateway status
cd "$CHECKOUT" && pixi run sirius-duckdb/build/release/duckdb -no-agent < "$OUT/ref.sql" > "$OUT/ref.txt" 2>&1
```

Compare the rows after each `Q<n> run <k>` marker of `client.txt` with those of `ref.txt`, in any
order and with numbers as numbers: a text `diff` does not work, because float digits and the
order of equal rows differ between engines. Q3 and Q18 end in `ORDER BY ... LIMIT` and may return
different rows that tie at the cut. At SF10000 the plain DuckDB needs about 15 minutes for 22
queries and 1 TB of memory.

With every number, report the commit (`env.txt`), the config, the machines, the dataset and its
lineitem layout, cold and warm seconds per query, and how the answers were checked. Row-group
size changes scan times by 2x and more; in the plain DuckDB:

```sql
SELECT count(DISTINCT file_name) AS files, count(*) AS row_groups, median(row_group_num_rows) AS rows
FROM (SELECT DISTINCT file_name, row_group_id, row_group_num_rows
      FROM parquet_metadata('<DATA>/lineitem/*.parquet'));
```

**LIMIT ties in Q3 and Q18 are expected, not rare.** TPC-H's generator repeats its random
streams after 2^31 - 2 orders, so above about SF1430 whole orders repeat with identical line
items (order keys about 2^33 apart). Rows that tie at the cut can differ between Sirius and the
reference, and between a cold and a warm run. Such a difference is a tie only when the
differing rows have the order-column values of the last row.

### Variations

- **Fewer GPUs:** in `run.sh`, set `SIRIUS_GATEWAY_MIN_WORKERS=2` and add `--gpus 0,1` to both
  `scripts/sirius_node.sh` lines.
- **Other ports**, when someone else holds the defaults: add
  `export SIRIUS_GATEWAY_PORT=19494 SIRIUS_NODE_QUACK_PORT=19500 SIRIUS_NODE_EXCHANGE_PORT=37000`
  to the top of `run.sh` (worker i adds i to the last two), and use
  `':(19494|1950[0-9]|3700[0-9]) '` in its `ss` line and in step 1.
- **More machines:** in `run.sh`, set `NODES` to the other machines and
  `SIRIUS_GATEWAY_MIN_WORKERS` to the workers of all machines together (8 for two machines with 4
  GPUs each). The script then checks each machine, starts its workers over `ssh`, and stops them
  at the end. It needs `ssh` without a password, and on every machine the same `$HOME`, and the
  checkout, the data, `$OUT` and Pixi at the same paths. A machine with another `$HOME` takes
  `--gateway`, `--token-file` and `--fingerprint` instead
  ([Prerequisites](#prerequisites)).

### When it goes wrong

| Symptom | Cause and fix |
|---|---|
| `ports in use`, after `LISTEN` lines | A gateway or worker of an earlier run that was killed, or another user. Yours: [stop them](#stop-what-a-killed-run-left). Another user's: other ports |
| `a gateway still runs` | A gateway named `bench` holds `~/.sirius/gateways/bench/lock`: [stop it](#stop-what-a-killed-run-left) |
| `no gateway: see .../gateway.out` | That file says why: `config.yaml` is not valid YAML, `gateway bench already runs`, `another gateway of yours is starting or serving on port 9494`, or `port 9494 on ... is in use` (another user's gateway or another program holds it) |
| A `FAIL` line from the node check | The line under it names the fix |
| `client.txt`: `the gateway starts once 4 workers are registered ...; 3 are` | Fewer workers than `SIRIUS_GATEWAY_MIN_WORKERS` joined within `SIRIUS_GATEWAY_JOIN_WAIT`. `worker exited` in `node.out` means a worker dies at start (usually the config): read `/tmp/sirius_node_<user>_bench/worker_<port>/worker.log` |
| The script was killed with `kill -9` | Its gateway and workers still run and hold the GPUs: [stop them](#stop-what-a-killed-run-left) |
| Q3 or Q18 differ from the reference | A LIMIT tie, when the differing rows have the order-column values of the last row |
| Q11 returns no or too few rows | `queries.py render` in step 2 must get the dataset's scale factor |

### Stop what a killed run left

```bash
mine="sirius_(gateway|node)_${USER}_bench/|[.]sirius/gateways/bench/"
pkill -u "$USER" -f "$mine"; sleep 5                     # the gateway, the client, every worker
pkill -9 -u "$USER" -f "$mine"                           # whatever did not stop
```

Then repeat the last two checks of step 1; with several machines, do both on each. The pattern
names the cluster's own folders, which the command line of its gateway, of its client and of
every worker holds: `/tmp/sirius_gateway_<user>_bench/`, `/tmp/sirius_node_<user>_bench/` and
`~/.sirius/gateways/bench/`. The launcher scripts themselves exit once those are gone. Another
cluster of yours, from this checkout or not, keeps running.

## Troubleshooting

| Message | Cause and fix |
|---|---|
| `FAIL no Sirius build at ...` | Run `pixi run build-distributed` on that machine |
| `FAIL no GPU visible to nvidia-smi -L`, `FAIL no GPU N: this node has M` | Run on a GPU machine, and give `--gpus` (or `node.gpus`) GPUs that exist |
| `FAIL --gpus slurm, but Slurm gave this task no GPU` | Ask Slurm for `--gpus-per-task=1` |
| `FAIL no ~/.sirius/gateways/<cluster>/gateway.conf`, `no ... gateway.conf: start the gateway first` | Start the gateway on a host that shares `$HOME`, with the same cluster name; or pass `--gateway`, `--token-file` and `--fingerprint` to `sirius-node` |
| `--token would show the token to every user in ps` | `sirius-node` has no `--token`: use `--token-file FILE`, or export `SIRIUS_GATEWAY_TOKEN` |
| `bad --gateway HOST:PORT, token ...`, `bad gateway token`, `bad worker token` | Tokens are letters, digits, `_` and `-` only |
| `SIRIUS_GATEWAY_MIN_WORKERS, SIRIUS_GATEWAY_JOIN_WAIT and SIRIUS_GATEWAY_STATEMENT_TIMEOUT take a number` | Give whole numbers for `gateway.min_workers`, `gateway.join_wait` and `gateway.statement_timeout` |
| `FAIL cannot reach the gateway at <host>:<port>` | Start the gateway, or open its TCP port between the two machines |
| `FAIL no address of this node is in <CIDRs>`, `no address of this host is in priority_networks <CIDRs>` | The node has no address in the gateway's subnet, or in `node.networks`. Set `node.networks` (or `--networks`) to the CIDR of the address the other machines reach |
| `gateway <cluster> already runs (lock ...)` | One gateway per name: stop the other one, or set another `SIRIUS_CLUSTER` |
| `no gateway build at ...` | `pixi run build-distributed`, or `pixi run make -C gateway release` |
| `the gateway starts once N workers are registered (sirius_gateway_min_workers); M are` | Fewer workers registered within `gateway.join_wait`. Check the nodes' `register.log` and `worker.log`, or lower `gateway.min_workers` |
| `registering with the gateway at ... failed (see .../register.log)` | The worker cannot reach the gateway, or holds an old token or fingerprint. The script retries; `register.log` has the gateway's answer |
| `sirius_gateway_add_worker can only be called on the gateway's console` in `register.log` | The gateway does not let workers register: it was started with workers of its own. Set `SIRIUS_GATEWAY_ALLOW_JOIN=1` |
| `worker N (<name>) did not answer at quack:...` | The gateway cannot reach that worker's Quack port, or the worker did not come up within 10 minutes. See its `worker.log`; drop it if its node is gone |
| `worker N (<name>) still runs the process the gateway asked to exit` | The worker was asked to exit to join the new set of workers, and did not within 10 minutes. See its `worker.log` |
| `worker <name>'s exchange address 127.x.x.x is a loopback address, which the other workers cannot reach` | The node's name resolves to a loopback address, which happens with `--gateway` and no networks. Pass `--networks` (or set `node.networks`) to pick a routable address |
| `worker N failed its session setup: ...` | Usually the exchange: the workers could not connect to each other. Check that the exchange ports are open, and `ucx.tls` and `ucx.net_devices` |
| `Endpoint timeout` in a worker's log | UCX picked a port that the workers cannot connect through. Keep the default `ucx.tls` and `ucx.net_devices`, or set `ucx.net_devices` to ports that reach every node |
| `unrecognized configuration parameter "sirius_exchange_peers"` in a worker's log (or `sirius_exchange_worker`, `sirius_distributed_query_id`) | That worker runs a released Sirius, which has no distributed settings. Build from source with `pixi run build-distributed` |
| `unknown key sirius.distributed.<key>`, `sirius.distributed.<key> must be a string, a number or a list of them` | Fix that key in `sirius.yaml`; the scripts apply none of the section until it is right. The first message lists the known keys |

`sirius_gateway_status()` has a `last_error` column with each worker's last failure to join, to
answer, or to keep running.
