# Sourced by tpch-4cn-run.sh: the paths and ports of a StarRocks FE with 4 Sirius CNs on
# 127.0.0.1, and the helpers to start and stop them.
# Sourcing it installs a trap that stops every process added to `pids` on any exit.

CN_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)   # experimental/starrocks
REPO=$(cd "$CN_DIR/../.." && pwd)
# An unpacked StarRocks release: the folder that holds fe/.
SR_RELEASE=${SR_RELEASE:?set SR_RELEASE to an unpacked StarRocks release}
SCRATCH=${SCRATCH:-${TMPDIR:-/tmp}/sirius-starrocks/cluster}
JAVA_HOME=${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}
# A directory holding the pymysql package, when python3 does not find it by itself.
PYMYSQL_DIR=${PYMYSQL_DIR:-}
# The mysql command-line client, which the experimental/starrocks pixi environment `client` holds.
MYSQL=${MYSQL:-$CN_DIR/.pixi/envs/client/bin/mysql}
# Sourced when set: puts the x86_64 pixi on PATH on hosts whose default pixi is another arch.
TOOL_ENV=${TOOL_ENV:-}
CN_BIN=$CN_DIR/target/release/sirius-starrocks-cn
FE_HOME=$SCRATCH/fe
FE_QUERY_PORT=9030   # conf/fe.conf's query_port
CN_COUNT=4
# CN i (0-based) listens on these plus 100 * i.
HEARTBEAT_PORT=9050 THRIFT_PORT=9060 HTTP_PORT=8040 BRPC_PORT=8060 STARLET_PORT=9070
# In exchange mode, CN i's engine exchange listens on this plus 100 * i.
EXCHANGE_PORT=27000

[[ -f $TOOL_ENV ]] && source "$TOOL_ENV"
export JAVA_HOME

pids=() cn_pids=()
# Stops the FE and the CNs and waits until they are gone, so their ports are free again.
stop_cluster() {
    kill "${pids[@]}" 2>/dev/null || true
    # `kill -0` succeeds while any of them is still running.
    for _ in $(seq 30); do
        kill -0 "${pids[@]}" 2>/dev/null || break
        sleep 1
    done
    kill -9 "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
    pids=() cn_pids=()
}
cleanup() {
    status=$?
    trap - EXIT INT TERM
    stop_cluster
    exit "$status"
}
trap cleanup EXIT INT TERM

# sql <statement>...: runs the statements on one FE session and prints each result as a header
# line and its rows. A failed statement prints the FE's error instead and returns 1.
sql() {
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PYMYSQL_DIR python3 -c '
import sys, pymysql
try:
    con = pymysql.connect(host="127.0.0.1", port=int(sys.argv[1]), user="root", password="", autocommit=True)
    with con.cursor() as cur:
        for statement in sys.argv[2:]:
            cur.execute(statement)
            if cur.description:
                print("\t".join(d[0] for d in cur.description))
            for row in cur.fetchall() or []:
                print("\t".join("" if c is None else str(c) for c in row))
except pymysql.MySQLError as err:
    sys.exit("ERROR %s: %s" % err.args[:2])
' "$FE_QUERY_PORT" "$@"
}

wait_for() {   # wait_for <seconds> <what> <command>...
    local seconds=$1 what=$2
    shift 2
    for _ in $(seq "$seconds"); do
        "$@" >/dev/null 2>&1 && return 0
        sleep 1
    done
    echo "timed out after ${seconds}s waiting for $what" >&2
    return 1
}

alive_cns() {
    sql "SHOW COMPUTE NODES" | awk -F'\t' -v want="$CN_COUNT" '
        NR == 1 { for (i = 1; i <= NF; i++) if ($i == "Alive") col = i; next }
        $col == "true" { n++ }
        END { exit n == want ? 0 : 1 }'
}

# Starts the FE in a fresh home and waits for its query port.
start_fe() {
    # `sql` would reach an FE that is already there, and the CNs would register with it.
    if (exec 3<>"/dev/tcp/127.0.0.1/$FE_QUERY_PORT") 2>/dev/null; then
        echo "port $FE_QUERY_PORT is in use: another FE runs on this host" >&2
        return 1
    fi
    # A fresh FE home per run: the release's jars, its own conf, meta, log and pid file.
    rm -rf "${SCRATCH:?}/fe" "$SCRATCH/cn-logs"
    mkdir -p "$FE_HOME"/{bin,conf,meta,log} "$SCRATCH/cn-logs"
    cp "$SR_RELEASE"/fe/bin/*.sh "$FE_HOME/bin/"
    for dir in lib webroot spark-dpp hive-udf; do ln -s "$SR_RELEASE/fe/$dir" "$FE_HOME/$dir"; done
    cp "$SR_RELEASE"/fe/conf/{core-site.xml,hadoop_env.sh,udf_security.policy,cluster_snapshot.yaml} "$FE_HOME/conf/"
    cp "$CN_DIR/conf/fe.conf" "$FE_HOME/conf/fe.conf"

    # Not --daemon: start_fe.sh then execs java, so $! is the FE itself.
    "$FE_HOME/bin/start_fe.sh" &
    pids+=($!)
    wait_for 180 "the FE's query port" sql "SELECT 1"
}

# The port flags of CN i (0-based).
cn_ports() {
    local i=$1
    echo --bind-host 127.0.0.1 --fe-query-port "$FE_QUERY_PORT" \
        --heartbeat-port $((HEARTBEAT_PORT + 100 * i)) --thrift-port $((THRIFT_PORT + 100 * i)) \
        --http-port $((HTTP_PORT + 100 * i)) --brpc-port $((BRPC_PORT + 100 * i)) \
        --starlet-port $((STARLET_PORT + 100 * i))
}

# Builds the CN against libsirius, which must be built already.
build_engine_cn() {
    [[ -f $REPO/build/release/libsirius.so ]] || { echo "no $REPO/build/release/libsirius.so" >&2; return 1; }
    (cd "$CN_DIR" && export THRIFT=$CN_DIR/.pixi/envs/cn/bin/thrift &&
        pixi run --manifest-path "$REPO/pixi.toml" --locked \
            cargo build --release -p sirius-starrocks-cn --no-default-features --features sirius-engine)
}

# The indexes of the CNs in `cn_pids` that are no longer running.
dead_cns() {
    local i
    for i in "${!cn_pids[@]}"; do
        # Not `kill -0`: a CN that died is a zombie until the shell that started it reaps it.
        [[ $(ps -o stat= -p "${cn_pids[i]}") == [!Z]* ]] || echo "$i"
    done
}

# start_exchange_cns <engine config yaml>: starts the engine-linked CNs in exchange mode, CN i on
# GPU i, and waits until the FE sees them all alive. Their pids are in `cn_pids`.
start_exchange_cns() {
    local engine_config=$1 exchange_peers= brpc_peers= i
    for i in $(seq 0 $((CN_COUNT - 1))); do
        exchange_peers+=${exchange_peers:+,}127.0.0.1:$((EXCHANGE_PORT + 100 * i))
        brpc_peers+=${brpc_peers:+,}127.0.0.1:$((BRPC_PORT + 100 * i))
    done

    # Every CN is on this host. Left to itself, UCX also picks the host's InfiniBand ports, and a
    # CN can then crash in its first write to a peer (ucp_worker_add_rkey_config, under
    # ucp_put_nbx).
    export UCX_TLS=${UCX_TLS:-cuda_copy,cuda_ipc,tcp,self}

    # The CNs connect to each other before they register with the FE, so they start together.
    cn_pids=()
    for i in $(seq 0 $((CN_COUNT - 1))); do
        echo "$engine_config" >"$SCRATCH/cn$i.yaml"
        # The engine logs only when asked to: SIRIUS_LOG_LEVEL=debug writes cn-logs/engine<i>/.
        env ${SIRIUS_LOG_LEVEL:+SIRIUS_LOG_DIR="$SCRATCH/cn-logs/engine$i"} \
            CUDA_VISIBLE_DEVICES=$i NO_COLOR=1 \
            LD_LIBRARY_PATH=$REPO/build/release:$REPO/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
            "$CN_BIN" $(cn_ports "$i") --sirius-config "$SCRATCH/cn$i.yaml" \
            --exchange-peers "$exchange_peers" --brpc-peers "$brpc_peers" \
            >"$SCRATCH/cn-logs/cn$i.log" 2>&1 &
        pids+=($!) cn_pids+=($!)
    done
    # A CN whose engine cannot start exits, and its peers follow at their connect timeout.
    cns_alive_or_one_exited() { alive_cns || [[ -n $(dead_cns) ]]; }
    wait_for 300 "$CN_COUNT alive compute nodes" cns_alive_or_one_exited || return 1
    if ! alive_cns >/dev/null; then
        echo "a CN exited before all $CN_COUNT were alive:" >&2
        tail -n 1 "$SCRATCH"/cn-logs/cn*.log >&2
        return 1
    fi
}
