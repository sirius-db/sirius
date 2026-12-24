#!/usr/bin/env bash
# Runs one Sirius worker for a distributed gateway, and starts it again whenever it exits: when the
# gateway restarts its workers (sirius_worker_exit), or after a crash. sirius_node.sh starts one per
# GPU; to run one yourself (systemd, srun, tmux):
#   pixi run scripts/sirius_worker.sh [--config <file>] [--cluster <name>] <gpu> <quack port> \
#     <exchange port> [listen host=$(hostname -f)] [dir=/tmp/sirius_worker_<quack port>]
# <gpu> "slurm" keeps the CUDA_VISIBLE_DEVICES the worker inherits. The config file is sourced by
# bash and may set every argument, as gpu, quack_port, exchange_port, listen_host, dir; arguments
# given here win over it. sirius_node.sh writes one per GPU. It may also set:
#   ucx_tls, ucx_net_devices  UCX_TLS, UCX_NET_DEVICES, unless exported
#                      (defaults: scripts/launcher_env.sh)
#   ucx_rails          SIRIUS_UCX_RAILS, unless exported: 1 puts UCX on the GPU rail NICs
#   cpus               the worker's CPUs, unless SIRIUS_NODE_CPUS is exported. auto (default): its
#                      GPU's share of the cores next to that GPU, or the CPUs it was started
#                      with when those are fewer than the host's (sirius_worker_cpus.py). all:
#                      every CPU it was started with, which the host's other workers then share
#   priority_networks  CIDRs, e.g. 10.87.140.0/24; this host's first address in them is the listen
#                      host, and its interface UCX_NET_DEVICES, unless those are set. Default: the
#                      gateway's networks
#   gateway_conf       the gateway's file (--cluster <name> means ~/.sirius/gateways/<name>/
#                      gateway.conf): its address, token, TLS fingerprint, id and networks. The
#                      script waits for it, and re-reads it to follow a restarted gateway
#   gateway, gateway_token, gateway_fingerprint  or these, for a node without that file (then
#                      keep the config file mode 600: it holds the token)
# Once the worker listens, the script writes the sirius_gateway_add_worker call that registers it to
# <dir>/add_worker.sql. With a gateway, it runs that call itself after every start of the worker,
# retrying until it succeeds, and again whenever gateway.conf names a new gateway_id; the gateway
# must SET GLOBAL sirius_gateway_allow_join = true. Without one, it prints the call, for the
# gateway's console.
# SIRIUS_WORKER_LOG_ROOT: each worker's Sirius log goes to <root>/<short hostname>-<quack port>/
# (SIRIUS_LOG_DIR). Without it, workers started from one directory share its log/ folder, and
# workers of several nodes on a shared file system lose lines appending to one file.
# SIRIUS_WORKER_TOKEN sets the worker's token; otherwise a random one is kept in <dir>/token. On a
# listen host other than this machine's loopback, Quack serves TLS with a key pair kept in
# <dir>/tls, whose fingerprint the gateway pins.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
while :; do
  case ${1:-} in
    --config)
      # shellcheck source=/dev/null
      source "$2"
      shift 2
      ;;
    --cluster)
      gateway_conf=$HOME/.sirius/gateways/$2/gateway.conf
      shift 2
      ;;
    *) break ;;
  esac
done
gpu=${1:-${gpu:-}}
port=${2:-${quack_port:-}}
exchange_port=${3:-${exchange_port:-}}
if [ -z "$gpu" ] || [ -z "$port" ] || [ -z "$exchange_port" ]; then
  echo "usage: $0 [--config <file>] [--cluster <name>] <gpu> <quack port> <exchange port> [listen host] [dir]" >&2
  exit 2
fi

# Its values win over the config's: a restarted gateway may have a new address or token.
reload_gateway_conf()
{
  [ -n "${gateway_conf:-}" ] && [ -r "$gateway_conf" ] || return 0
  unset gateway_fingerprint gateway_id networks
  # shellcheck source=/dev/null
  source "$gateway_conf"
}
if [ -n "${gateway_conf:-}" ]; then
  # The listen address comes from the gateway's networks, so wait for the gateway's file.
  [ -r "$gateway_conf" ] || echo "waiting for $gateway_conf: start the gateway (pixi run sirius-gateway)" >&2
  until [ -r "$gateway_conf" ]; do sleep 2; done
  reload_gateway_conf
fi

[ -n "${ucx_tls:-}" ] && export UCX_TLS=${UCX_TLS:-$ucx_tls}
[ -n "${ucx_net_devices:-}" ] && export UCX_NET_DEVICES=${UCX_NET_DEVICES:-$ucx_net_devices}
[ -n "${ucx_rails:-}" ] && export SIRIUS_UCX_RAILS=${SIRIUS_UCX_RAILS:-$ucx_rails}
# Before priority_networks names an interface: with SIRIUS_UCX_RAILS=1 the GPU rail NICs win.
source "$here/launcher_env.sh"
priority_networks=${priority_networks:-${networks:-}}
if [ -n "$priority_networks" ]; then
  source "$here/sirius_net.sh"
  if ! picked=$(sirius_pick_address "$priority_networks"); then
    echo "no address of this host is in priority_networks $priority_networks" >&2
    exit 1
  fi
  export UCX_NET_DEVICES=${UCX_NET_DEVICES:-${picked% *}}
  listen_host=${listen_host:-${picked#* }}
  echo "priority_networks: listening on ${picked#* }, UCX_NET_DEVICES=$UCX_NET_DEVICES" >&2
fi
host=${4:-${listen_host:-$(hostname -f)}}
dir=${5:-${dir:-/tmp/sirius_worker_$port}}
build="$here/../sirius-duckdb/build/release"
duckdb="$here/../gateway/build/release/duckdb"
# Under Slurm the task's own binding is already in CUDA_VISIBLE_DEVICES.
[ "$gpu" = slurm ] || export CUDA_VISIBLE_DEVICES=$gpu
mkdir -p "$dir"
chmod 700 "$dir"
# One launcher per directory. The worker inherits fd 8, so one that outlives this script keeps
# the lock.
exec 8> "$dir/lock"
flock -n 8 || {
  echo "a worker already runs from $dir" >&2
  exit 1
}
# Each worker gets CPUs of its own. On CPUs that workers share, a thread of one worker that is bound to
# one CPU can wait for minutes behind a busy thread of another worker, and the query with it.
visible=${CUDA_VISIBLE_DEVICES:-}
worker_cpus=$(python3 "$here/sirius_worker_cpus.py" "${SIRIUS_NODE_CPUS:-${cpus:-auto}}" "${visible%%,*}")
worker_threads=${worker_cpus% *}
worker_cpus=${worker_cpus#* }
echo "cpus: $worker_threads ($worker_cpus)" >&2

token=${SIRIUS_WORKER_TOKEN:-}
if [ -z "$token" ]; then
  [ -s "$dir/token" ] || (umask 077 && head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$dir/token")
  token=$(cat "$dir/token")
fi
# It goes into SQL as it is.
[[ $token =~ ^[A-Za-z0-9_-]+$ ]] || {
  echo "bad worker token: letters, digits, _ and - only (SIRIUS_WORKER_TOKEN or $dir/token)" >&2
  exit 2
}
serve="token := '$token'"
pin=
case $host in
  localhost | 127.* | ::1) ;;
  *)
    # One key pair for every restart, so the fingerprint the gateway pins stays valid.
    # -init /dev/null: output a ~/.duckdbrc prints (.timer on) would end up in the fingerprint.
    fingerprint=$("$duckdb" -no-agent -init /dev/null -noheader -list \
      -c "SELECT fingerprint FROM quack_generate_keys(directory := $(sirius_sql_quote "$dir/tls"))")
    [[ $fingerprint =~ ^[0-9A-F]{2}(:[0-9A-F]{2})+$ ]] || {
      echo "unexpected TLS fingerprint from quack_generate_keys: '$fingerprint'" >&2
      exit 1
    }
    serve+=", allow_other_hostname := true, ssl_cert_file := $(sirius_sql_quote "$dir/tls/server.pem")"
    serve+=", ssl_key_file := $(sirius_sql_quote "$dir/tls/private_key.pem")"
    pin=", fingerprint := '$fingerprint'"
    ;;
esac
# DuckDB binds each worker thread to one CPU when it has 64 or more. pin_threads off stops that
# for new threads only, so the pool is emptied (threads = 1) and filled again at the worker's size.
(
  umask 077
  cat > "$dir/init.sql" <<SQL
LOAD $(sirius_sql_quote "$build/extension/sirius/sirius.duckdb_extension");
SET pin_threads = 'off';
SET threads = 1;
SET threads = $worker_threads;
SELECT listen_uri FROM quack_serve('quack:$host:$port', $serve);
SQL
)
add_worker="CALL sirius_gateway_add_worker('$host:$port', exchange_port := $exchange_port, token := '$token'$pin);"
(umask 077 && echo "$add_worker" > "$dir/add_worker.sql")

# Runs the add_worker call on the gateway, as one of its clients. The call waits for the gateway's
# turn, which a start of the workers holds for minutes, past Quack's TLS client's 30 s default.
# The SQL holds both tokens: it goes on stdin from a file in the 700 worker dir, not in argv, where
# ps would show it to every user for those minutes. The client runs in the background so that the
# announcer's TERM trap can stop it at once.
register_client=
register()
{
  [ -n "${gateway:-}" ] || {
    echo "no gateway in $gateway_conf yet"
    return 1
  }
  local tls=
  [ -n "${gateway_fingerprint:-}" ] && tls=", SSL_FINGERPRINT '$gateway_fingerprint'"
  (
    umask 077
    cat > "$dir/register.sql" <<SQL
SET GLOBAL http_timeout = 86400;
ATTACH 'quack:$gateway' AS sirius_gateway (TOKEN '${gateway_token:-}'$tls);
CONNECT sirius_gateway;
$add_worker
SQL
  )
  # -bail: stdin does not stop at the first error, and add_worker must not run without the ATTACH.
  "$duckdb" -no-agent -batch -bail -init /dev/null < "$dir/register.sql" &
  register_client=$!
  wait "$register_client"
}

# Once worker <pid> listens: registers it with the gateway, or prints the add_worker call. Gives up
# when the worker exits; the next start tries again.
announce()
{
  local worker=$1 first=$2 backoff=1 seen
  # Stops an in-flight registration with the announcer. Sleeps run in the background for the same
  # reason: bash runs the trap only once a foreground child returns.
  trap '[ -z "$register_client" ] || kill "$register_client" 2> /dev/null; exit 0' TERM
  until (exec 3<> "/dev/tcp/$host/$port") 2> /dev/null; do
    kill -0 "$worker" 2> /dev/null || return 0
    sleep 1
  done
  if [ -z "${gateway:-}" ] && [ -z "${gateway_conf:-}" ]; then
    [ "$first" = 1 ] && echo "worker listening on $host:$port; register it on the gateway's console:" >&2 &&
      echo "$add_worker" >&2
    return 0
  fi
  reload_gateway_conf
  until register >> "$dir/register.log" 2>&1; do
    kill -0 "$worker" 2> /dev/null || return 0
    echo "registering with the gateway at ${gateway:-?} failed (see $dir/register.log); again in ${backoff}s" >&2
    sleep "$backoff" &
    wait $!
    backoff=$((backoff < 30 ? backoff * 2 : 30))
    reload_gateway_conf
  done
  echo "worker on $host:$port registered with the gateway at $gateway" >&2
  [ -n "${gateway_conf:-}" ] || return 0
  # add_worker waits for the gateway's turn, behind every query: call it only for a new gateway.
  seen=${gateway_id:-}
  while kill -0 "$worker" 2> /dev/null; do
    sleep 10 &
    wait $!
    reload_gateway_conf
    [ "${gateway_id:-}" != "$seen" ] || continue
    if register >> "$dir/register.log" 2>&1; then
      seen=${gateway_id:-}
      echo "worker on $host:$port registered with the new gateway at $gateway" >&2
    else
      echo "registering with the new gateway at $gateway failed (see $dir/register.log); again in 10s" >&2
    fi
  done
}

# A worker reads its stdin until EOF; a FIFO opened read-write never reaches it.
[ -p "$dir/stdin" ] || mkfifo -m 600 "$dir/stdin"
child=
announcer=
stop_grace=30
# Waits until child $1 is gone. Not a bare `wait`: if a trapped signal reaches bash just as the
# child exits, bash 5.2 loses track of it, and `wait` then blocks for as long as this script has
# another child. It always has one: the sed that sirius_node.sh attaches.
reap()
{
  while kill -0 "$1" 2> /dev/null; do
    wait "$1" 2> /dev/null || true
  done
}

# Removes the receive mirrors /dev/shm/sirius-exchange-$1* whose worker is gone: its process id is
# not in /proc here, and the lock that a worker holds on its mirror is free. The process id alone
# does not say it: launchers that share /dev/shm may not share a PID namespace, and another one's
# worker is then not in /proc here, or has the id of this one's.
remove_dead_mirrors()
{
  local f owner
  for f in /dev/shm/sirius-exchange-"$1"*; do
    [ -f "$f" ] || continue
    owner=${f#/dev/shm/sirius-exchange-}
    [ -d "/proc/${owner%%-*}" ] && continue
    # The name is removed only while it still names the object that is locked: another launcher
    # may have removed that one, and a new worker taken the name, since the open.
    (exec 9< "$f" && flock -n 9 && [ "$f" -ef /dev/fd/9 ] && rm -f "$f") 2> /dev/null || true
  done
}

# Stops the announcer (and its registration client) and the worker, and waits for the worker, so that
# its shared-memory mirrors can be removed.
stop()
{
  if [ -n "$announcer" ]; then
    kill "$announcer" 2> /dev/null || true
    reap "$announcer"
  fi
  if [ -n "$child" ]; then
    kill "$child" 2> /dev/null || true
    # A worker that does not end on TERM (stopped, or hung) would keep this script and its node
    # waiting. Without fd 8 and this script's output: the sleep may outlive the script.
    (sleep "$stop_grace" && kill -KILL "$child") 8>&- < /dev/null > /dev/null 2>&1 &
    killer=$!
    reap "$child"
    kill "$killer" 2> /dev/null || true
    remove_dead_mirrors "$child-"
  fi
  exit 0
}
if [ -n "${SIRIUS_WORKER_LOG_ROOT:-}" ]; then
  export SIRIUS_LOG_DIR=$SIRIUS_WORKER_LOG_ROOT/$(hostname -s)-$port
  mkdir -p "$SIRIUS_LOG_DIR"
fi
# A worker killed together with its launcher leaves its mirrors too.
remove_dead_mirrors ''
# SIRIUS_GDS=1 (set it with scan_manager.backend: gds): give the worker a cuFile configuration
# that cannot fall back to POSIX reads, with its log in the worker's node-local folder.
if [ "${SIRIUS_GDS:-0}" = 1 ]; then
  CUFILE_ENV_PATH_JSON=$("$here/gds/cufile_json.sh" "$dir/cufile") || exit 1
  export CUFILE_ENV_PATH_JSON
fi
trap stop TERM INT
backoff=1
first=1
while :; do
  taskset -c "$worker_cpus" "$duckdb" -unsigned -init "$dir/init.sql" <> "$dir/stdin" >> "$dir/worker.log" 2>&1 &
  child=$!
  # Without fd 8: only the worker may outlive this script with the directory's lock. The
  # announcer's background sleeps would hold it for up to 30 s after a stop.
  announce "$child" "$first" 8>&- &
  announcer=$!
  first=0
  rc=0
  wait "$child" || rc=$?
  # A worker that crashed leaves its shared-memory mirrors behind.
  remove_dead_mirrors "$child-"
  # Reaped: a TERM from here on must not signal whatever has its pid by then.
  child=
  kill "$announcer" 2> /dev/null || true
  wait "$announcer" 2> /dev/null || true
  announcer=
  if [ "$rc" -eq 0 ]; then
    backoff=1
    continue
  fi
  # 70: the GDS backend gave up on a cuFile read that never returned. A new worker would read from
  # the same filesystem that just stopped answering, so it stays down.
  if [ "$rc" -eq 70 ]; then
    echo "worker exited with 70 (GDS read stalled); not starting it again" >&2
    exit 70
  fi
  echo "worker exited with $rc; starting it again in ${backoff}s" >&2
  # In the background, so that the TERM trap runs at once, not after the sleep.
  sleep "$backoff" 8>&- &
  wait $! || true
  backoff=$((backoff < 30 ? backoff * 2 : 30))
done
