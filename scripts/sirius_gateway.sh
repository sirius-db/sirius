#!/usr/bin/env bash
# Starts a distributed gateway: one SQL endpoint, over Quack, for workers that register with it
# (sirius_node.sh) or that it starts on this host. See docs/super-sirius/distributed-gateway.md.
set -euo pipefail

usage()
{
  cat <<'USAGE'
usage: sirius_gateway.sh [--serve] [workers=0] [client port=9494] [log dir]

With 0 workers (the default), workers run by sirius_node.sh on any host register themselves, and the
first client statement waits for them. With N > 0 it starts N workers on this host, worker i on GPU i.

  --serve     no console: serve until killed (for Slurm and services). Otherwise the gateway serves
              until its console's stdin closes (Ctrl-D).
  log dir     worker init files and logs; default /tmp/sirius_gateway_<user>_<cluster>

Environment:
  SIRIUS_CLUSTER                    the gateway's name (default: default). Its state is in
                                    ~/.sirius/gateways/<name>: gateway.conf (address, token,
                                    TLS fingerprint, for nodes and clients), token, tls/, the
                                    DDL log. One gateway per name runs at a time.
  SIRIUS_GATEWAY_HOST               the address to listen on
  SIRIUS_GATEWAY_PRIORITY_NETWORKS  or this host's first address in these CIDRs (e.g.
                                    10.87.140.0/24). Otherwise: with 0 workers the address of the
                                    default route's interface, else 127.0.0.1. Any address
                                    other than loopback serves TLS.
  SIRIUS_GATEWAY_PORT               the client port when no argument gives it (default 9494)
  SIRIUS_GATEWAY_TOKEN              the client token (default: one made once and kept)
  SIRIUS_GATEWAY_MIN_WORKERS          workers the first statement waits for (default 1)
  SIRIUS_GATEWAY_JOIN_WAIT          sets sirius_gateway_join_wait
  SIRIUS_GATEWAY_STATEMENT_TIMEOUT  sets sirius_gateway_statement_timeout (default 3600 s; 0 is
                                    none): a client cannot set it
  SIRIUS_GATEWAY_HEALTH_TIMEOUT     sets sirius_gateway_health_timeout (default 60 s; 0 only
                                    reports): a worker that runs no statement and has not
                                    answered for that long is lost, and the workers restart. One
                                    whose port takes no connection is lost at once, and one that
                                    answers late during a statement is only reported
  SIRIUS_GATEWAY_ALLOW_JOIN         1 lets workers register themselves (default: 1 with 0 workers)
  SIRIUS_GATEWAY_GPUS               with N workers, each worker's GPU (e.g. 0,0)
  SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING, SIRIUS_GATEWAY_EXCHANGE_TCP_LANES,
  SIRIUS_GATEWAY_EXCHANGE_MNNVL, SIRIUS_GATEWAY_EXCHANGE_FRAME_BYTES,
  SIRIUS_GATEWAY_EXCHANGE_SEND_FRAMES, SIRIUS_GATEWAY_EXCHANGE_RECV_FRAMES_PER_PEER
                                    set sirius_gateway_exchange_*, which every worker takes

Needs the gateway build (make -C gateway release).
USAGE
}

serve_only=0
args=()
for arg; do
  case $arg in
    -h | --help) usage && exit 0 ;;
    --serve) serve_only=1 ;;
    -*) usage >&2 && exit 2 ;;
    *) args+=("$arg") ;;
  esac
done
# Defaults from the distributed: section of sirius.yaml; exported variables win. Captured first:
# eval would ignore the script's failure and run with half the file applied.
defaults=$(python3 "$(dirname "$0")/sirius_distributed_config.py") || exit 1
eval "$defaults"
workers=${args[0]:-0}
port=${args[1]:-${SIRIUS_GATEWAY_PORT:-9494}}
cluster=${SIRIUS_CLUSTER:-default}
logs=${args[2]:-/tmp/sirius_gateway_${USER:-$(id -un)}_$cluster}
if ! [[ $workers =~ ^[0-9]+$ && $port =~ ^[0-9]+$ && $cluster =~ ^[A-Za-z0-9._-]+$ ]]; then
  usage >&2
  exit 2
fi
# These go into the gateway's init SQL as they are.
if ! [[ ${SIRIUS_GATEWAY_MIN_WORKERS:-1} =~ ^[0-9]+$ && ${SIRIUS_GATEWAY_JOIN_WAIT:-0} =~ ^[0-9]+$ &&
  ${SIRIUS_GATEWAY_STATEMENT_TIMEOUT:-0} =~ ^[0-9]+$ && ${SIRIUS_GATEWAY_GPUS:-} =~ ^[0-9,]*$ ]]; then
  echo "SIRIUS_GATEWAY_MIN_WORKERS, SIRIUS_GATEWAY_JOIN_WAIT and SIRIUS_GATEWAY_STATEMENT_TIMEOUT take a number, SIRIUS_GATEWAY_GPUS a list such as 0,1" >&2
  exit 2
fi

if ! [[ ${SIRIUS_GATEWAY_EXCHANGE_MNNVL:-auto} =~ ^(auto|require|off)$ &&
  ${SIRIUS_GATEWAY_EXCHANGE_FRAME_BYTES:-0} =~ ^[0-9]+$ &&
  ${SIRIUS_GATEWAY_EXCHANGE_SEND_FRAMES:-0} =~ ^[0-9]+$ &&
  ${SIRIUS_GATEWAY_EXCHANGE_RECV_FRAMES_PER_PEER:-0} =~ ^[0-9]+$ ]]; then
  echo "SIRIUS_GATEWAY_EXCHANGE_MNNVL takes auto, require or off; _FRAME_BYTES, _SEND_FRAMES and _RECV_FRAMES_PER_PEER a number" >&2
  exit 2
fi
if ! [[ ${SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING:-auto} =~ ^(auto|always|never|remote)$ &&
  ${SIRIUS_GATEWAY_EXCHANGE_TCP_LANES:-0} =~ ^[0-9]+$ ]]; then
  echo "SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING takes auto, always, never or remote; SIRIUS_GATEWAY_EXCHANGE_TCP_LANES a number" >&2
  exit 2
fi

here=$(cd "$(dirname "$0")" && pwd)
source "$here/sirius_net.sh"
# A gateway that starts no worker runs no UCX: on a host without rail NICs it takes only the rails'
# host_staging.
if [ "$workers" -eq 0 ] && [[ ${SIRIUS_UCX_RAILS:-0} =~ ^(1|true)$ ]] && ! sirius_rail_devices > /dev/null; then
  export SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING=${SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING:-never}
  SIRIUS_UCX_RAILS=0
fi
source "$here/launcher_env.sh"
build="$here/../sirius-duckdb/build/release"
gateway="$here/../gateway/build/release/duckdb"
[ -x "$gateway" ] || {
  echo "no gateway build at $gateway: run make -C gateway release" >&2
  exit 1
}

# Everything here holds the token or the worker logs.
umask 077
state=$HOME/.sirius/gateways/$cluster
mkdir -p "$state" "$logs"
chmod 700 "$state"
# A log dir given as an argument may be shared: only the default one is made private.
[ -n "${args[2]:-}" ] || chmod 700 "$logs"
# The lock is fd 9, which the gateway inherits through exec: it holds the lock for its whole life.
exec 9> "$state/lock"
flock -n 9 || {
  echo "gateway $cluster already runs (lock $state/lock); set SIRIUS_CLUSTER for another" >&2
  exit 1
}

host=${SIRIUS_GATEWAY_HOST:-}
if [ -z "$host" ] && [ -n "${SIRIUS_GATEWAY_PRIORITY_NETWORKS:-}" ]; then
  picked=$(sirius_pick_address "$SIRIUS_GATEWAY_PRIORITY_NETWORKS") || {
    echo "no address of this host is in $SIRIUS_GATEWAY_PRIORITY_NETWORKS" >&2
    exit 1
  }
  host=${picked#* }
fi
# Workers that register come from other hosts, so they need a routable address.
if [ -z "$host" ] && [ "$workers" -eq 0 ] && picked=$(sirius_default_address); then
  host=${picked#* }
fi
host=${host:-127.0.0.1}
# The host and token go into SQL and gateway.conf: refuse anything but a plain address or name.
[[ $host =~ ^[A-Za-z0-9.:-]+$ ]] || {
  echo "bad gateway host '$host': an IP address or host name" >&2
  exit 2
}
# Nodes pick their own address in the gateway's subnet; empty if the host is a name.
networks=$(sirius_address_network "$host") || networks=
# The server binds with SO_REUSEPORT, so a second gateway on a port in use would start, and the
# kernel would then hand each client and worker to one gateway or the other. The probe below does
# not see a gateway that has not bound yet, and the cluster lock does not cover another cluster
# name: a lock per port does. fd 8 is inherited through exec, as fd 9 is.
exec 8> "$HOME/.sirius/gateways/port_$(hostname)_$port.lock"
flock -n 8 || {
  echo "another gateway of yours is starting or serving on port $port: stop it, or set SIRIUS_GATEWAY_PORT" >&2
  exit 1
}
# shellcheck disable=SC2016 # $0 and $1 expand in the inner bash
if timeout 3 bash -c 'exec 3<> "/dev/tcp/$0/$1"' "$host" "$port" 2> /dev/null; then
  echo "port $port on $host is in use, by another gateway or another program: stop it, or set SIRIUS_GATEWAY_PORT" >&2
  exit 1
fi

new_hex()
{
  head -c "$1" /dev/urandom | od -An -tx1 | tr -d ' \n'
}
# Kept across restarts, so nodes and clients holding it stay valid.
[ -s "$state/token" ] || new_hex 16 > "$state/token"
token=${SIRIUS_GATEWAY_TOKEN:-$(cat "$state/token")}
[[ $token =~ ^[A-Za-z0-9_-]+$ ]] || {
  echo "bad gateway token: letters, digits, _ and - only (SIRIUS_GATEWAY_TOKEN or $state/token)" >&2
  exit 2
}

serve="allow_other_hostname := true, token := '$token'"
fingerprint=
case $host in
  localhost | 127.* | ::1) ;;
  *)
    # A key pair kept across restarts, so the fingerprint clients and workers pin stays valid.
    # -init /dev/null: output a ~/.duckdbrc prints (.timer on) would end up in the fingerprint.
    fingerprint=$("$gateway" -no-agent -init /dev/null -noheader -list \
      -c "SELECT fingerprint FROM quack_generate_keys(directory := $(sirius_sql_quote "$state/tls"))")
    [[ $fingerprint =~ ^[0-9A-F]{2}(:[0-9A-F]{2})+$ ]] || {
      echo "unexpected TLS fingerprint from quack_generate_keys: '$fingerprint'" >&2
      exit 1
    }
    serve+=", ssl_cert_file := $(sirius_sql_quote "$state/tls/server.pem")"
    serve+=", ssl_key_file := $(sirius_sql_quote "$state/tls/private_key.pem")"
    ;;
esac
# Replaced in one rename: nodes re-read it every 10 s. A new gateway_id tells them to register again.
# Nodes and clients source it: %q keeps every value one shell word.
{
  printf '%s=%q\n' gateway "$host:$port" gateway_token "$token" gateway_id "$(new_hex 8)"
  [ -z "$fingerprint" ] || printf '%s=%q\n' gateway_fingerprint "$fingerprint"
  [ -z "$networks" ] || printf '%s=%q\n' networks "$networks"
} > "$state/gateway.conf.tmp"
mv -f "$state/gateway.conf.tmp" "$state/gateway.conf"

allow_join=${SIRIUS_GATEWAY_ALLOW_JOIN:-$([ "$workers" -eq 0 ] && echo 1 || echo 0)}
[[ $allow_join =~ ^[01]$ ]] || {
  echo "SIRIUS_GATEWAY_ALLOW_JOIN takes 0 or 1" >&2
  exit 2
}
init="$logs/gateway.init.sql"
{
  echo "SET GLOBAL sirius_gateway_duckdb_binary = $(sirius_sql_quote "$gateway");"
  echo "SET GLOBAL sirius_gateway_sirius_extension = $(sirius_sql_quote "$build/extension/sirius/sirius.duckdb_extension");"
  echo "SET GLOBAL sirius_gateway_log_dir = $(sirius_sql_quote "$logs");"
  echo "SET GLOBAL sirius_gateway_state_dir = $(sirius_sql_quote "$state");"
  echo "SET GLOBAL sirius_gateway_min_workers = ${SIRIUS_GATEWAY_MIN_WORKERS:-1};"
  # The gateway's own default applies to each exchange setting whose variable is not set.
  [ -z "${SIRIUS_GATEWAY_EXCHANGE_MNNVL:-}" ] ||
    echo "SET GLOBAL sirius_gateway_exchange_mnnvl = '$SIRIUS_GATEWAY_EXCHANGE_MNNVL';"
  [ -z "${SIRIUS_GATEWAY_EXCHANGE_FRAME_BYTES:-}" ] ||
    echo "SET GLOBAL sirius_gateway_exchange_frame_bytes = $SIRIUS_GATEWAY_EXCHANGE_FRAME_BYTES;"
  [ -z "${SIRIUS_GATEWAY_EXCHANGE_SEND_FRAMES:-}" ] ||
    echo "SET GLOBAL sirius_gateway_exchange_send_frames = $SIRIUS_GATEWAY_EXCHANGE_SEND_FRAMES;"
  [ -z "${SIRIUS_GATEWAY_EXCHANGE_RECV_FRAMES_PER_PEER:-}" ] ||
    echo "SET GLOBAL sirius_gateway_exchange_recv_frames_per_peer = $SIRIUS_GATEWAY_EXCHANGE_RECV_FRAMES_PER_PEER;"
  [ -z "${SIRIUS_GATEWAY_EXCHANGE_MAX_QUEUED_BYTES:-}" ] ||
    echo "SET GLOBAL sirius_gateway_exchange_max_queued_bytes = $SIRIUS_GATEWAY_EXCHANGE_MAX_QUEUED_BYTES;"
  echo "SET GLOBAL sirius_gateway_allow_join = $([ "$allow_join" = 1 ] && echo true || echo false);"
  [ -z "${SIRIUS_GATEWAY_JOIN_WAIT:-}" ] || echo "SET GLOBAL sirius_gateway_join_wait = $SIRIUS_GATEWAY_JOIN_WAIT;"
  [ -z "${SIRIUS_GATEWAY_STATEMENT_TIMEOUT:-}" ] ||
    echo "SET GLOBAL sirius_gateway_statement_timeout = $SIRIUS_GATEWAY_STATEMENT_TIMEOUT;"
  echo "SET GLOBAL sirius_gateway_health_timeout = ${SIRIUS_GATEWAY_HEALTH_TIMEOUT:-60};"
  [ -z "${SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING:-}" ] ||
    echo "SET GLOBAL sirius_gateway_exchange_host_staging = '$SIRIUS_GATEWAY_EXCHANGE_HOST_STAGING';"
  [ -z "${SIRIUS_GATEWAY_EXCHANGE_TCP_LANES:-}" ] ||
    echo "SET GLOBAL sirius_gateway_exchange_tcp_lanes = $SIRIUS_GATEWAY_EXCHANGE_TCP_LANES;"
  # replay_saved: a restarted gateway replays the DDL saved in the state dir, instead of
  # deleting it as an explicit start from the console does.
  [ "$workers" -eq 0 ] ||
    echo "FROM sirius_gateway_start($workers, gpus := '${SIRIUS_GATEWAY_GPUS:-}', replay_saved := true);"
  echo "SET GLOBAL quack_authorization_function = 'sirius_gateway_route';"
  # Its result holds the token: print only the address.
  echo "SELECT listen_uri FROM quack_serve('quack:$host:$port', $serve);"
} > "$init"

opt=
[ "$cluster" = default ] || opt=" --cluster $cluster"
echo "gateway $cluster: quack:$host:$port${fingerprint:+ (TLS)}; logs in $logs" >&2
if [ "$workers" -eq 0 ]; then
  echo "next: on each GPU node, pixi run sirius-node$opt; then pixi run sirius-client$opt" >&2
else
  echo "next: pixi run sirius-client$opt" >&2
fi
if [ "$serve_only" = 1 ]; then
  # A FIFO opened read-write never reaches EOF, so the gateway serves until it is killed.
  [ -p "$logs/serve.stdin" ] || mkfifo "$logs/serve.stdin"
  # The DuckDB shell takes SIGINT as "cancel the statement" and goes on serving, so Ctrl-C would
  # never stop a gateway without a console. This script stays as its parent and stops it.
  "$gateway" -init "$init" <> "$logs/serve.stdin" &
  server=$!
  trap 'kill "$server" 2> /dev/null || true; wait "$server" || true; exit 0' INT TERM
  rc=0
  wait "$server" || rc=$?
  exit "$rc"
fi
exec "$gateway" -init "$init"
