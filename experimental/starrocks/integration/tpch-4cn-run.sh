#!/usr/bin/env bash
# Runs TPC-H queries over Parquet files on a StarRocks FE and 4 engine-linked Sirius CNs in
# exchange mode, one GPU each, and compares each result with DuckDB's over the same files.
# Prints `qNN PASS <ms>` or `qNN FAIL <first error line>` per query, writes
# $SCRATCH/results/summary.tsv, and exits 1 if a query failed. A CN that dies fails its query,
# and the whole cluster starts again before the next one.
#
#   TPCH_QUERIES="q03 q05" TPCH_SOURCE=/scratch/sirius/datasets/tpch_sf10 tpch-4cn-run.sh
set -euo pipefail

# A checkout with tests/tpch/qNN.sql, which read FILES() under __TPCH_DATA__, and
# tests/tpch_files_compare.py.
TOOLS_REPO=${TOOLS_REPO:-/tmp/aocsa-integ-tools/starrocks-setup-test-tools}
SCRATCH=${SCRATCH:-/tmp/aocsa-integ-tools/tpch}
# One directory of Parquet files per table. The queries read a copy of it on local disk, made on
# the first run: a read from the shared file system under /scratch can stall for seconds, which
# then shows up as a query that takes tens of seconds.
TPCH_SOURCE=${TPCH_SOURCE:-/scratch/sirius/datasets/tpch_sf1}
TPCH_DATA=${TPCH_DATA:-$SCRATCH/data/$(basename "$TPCH_SOURCE")}
TPCH_QUERIES=${TPCH_QUERIES:-$(printf 'q%02d ' $(seq 22))}
QUERY_TIMEOUT_S=${QUERY_TIMEOUT_S:-120}

source "$(dirname "${BASH_SOURCE[0]}")/cluster-lib.sh"
RESULTS=$SCRATCH/results
# DuckDB's answers, kept between runs, by query text (which names the data).
ORACLE=$SCRATCH/oracle
SESSION=("SET query_timeout = $QUERY_TIMEOUT_S" "SET pipeline_dop = 1" "SET parallel_fragment_exec_instance_num = 1")
# One more session statement, for queries written with join hints:
#   TPCH_SESSION="SET disable_join_reorder = true"
[[ -n ${TPCH_SESSION:-} ]] && SESSION+=("$TPCH_SESSION")
# A fragment holds an admission permit from its start to its end, also while it waits for its
# senders, so a CN needs a permit for every fragment of a query it runs: with fewer, a receiver
# waits forever for a sender that is never admitted. A CN runs at most one instance of a
# fragment, and the FE cuts these queries into up to 12 fragments (q02 at SF10, where a CN ran up
# to 8 at once). The memory limits keep four engines on one host from each claiming a whole GPU
# and 90% of a NUMA node's RAM, the engine's defaults.
ENGINE_CONFIG=${ENGINE_CONFIG:-'sirius:
  max_concurrent_queries: 16
  memory:
    gpu: { usage_limit_bytes: 16Gi }
    host: { capacity_bytes: 16Gi }'}
export RUST_BACKTRACE=1

start_cluster() {
    start_fe
    start_exchange_cns "$ENGINE_CONFIG"
}

# fe_query <sql file> <result tsv>: runs the file's query in a session with SESSION, writes its
# header and rows, and prints the milliseconds from the client's start to its last row written.
# NULL is written as NULL, and a result without rows writes nothing. The client is the mysql
# command line: a client that parses rows in Python takes 15 s for the 9 million rows of q11 at
# SF10000, which the engine produces in 4 s.
fe_query() {
    local started ended status wait_s=$((QUERY_TIMEOUT_S + 30))
    started=$(date +%s%N)
    { printf '%s;\n' "${SESSION[@]}"; cat "$1"; } |
        timeout "$wait_s" "$MYSQL" --host 127.0.0.1 --port "$FE_QUERY_PORT" --user root \
            --batch --quick >"$2"
    status=$?
    ended=$(date +%s%N)
    if [[ $status -eq 124 ]]; then
        echo "ERROR no answer from the FE in $wait_s s" >&2
    fi
    [[ $status -eq 0 ]] || return 1
    echo $(((ended - started) / 1000000))
}

# run_query <qNN>: prints `PASS <ms>` or `FAIL <first error line>`. $RESULTS/<qNN> keeps the
# query, its rows, and what the FE and each CN logged while it ran.
run_query() {
    local q=$1 dir=$RESULTS/$1 ms log i verdict run=1
    local logs=("$FE_HOME/log/fe.log" "$SCRATCH"/cn-logs/cn*.log) starts=()
    # A query listed again keeps its earlier runs.
    while [[ -e $dir ]]; do
        run=$((run + 1)) dir=$RESULTS/$q.$run
    done
    mkdir -p "$dir"
    sed "s|__TPCH_DATA__|$TPCH_DATA|g" "$TOOLS_REPO/tests/tpch/$q.sql" >"$dir/query.sql"
    for log in "${logs[@]}"; do starts+=($(wc -l <"$log")); done

    if ms=$(fe_query "$dir/query.sql" "$dir/result.tsv" 2>"$dir/error"); then
        if (cd "$REPO" && pixi run --locked python3 "$TOOLS_REPO/tests/tpch_files_compare.py" \
            "$TOOLS_REPO/tests/tpch/$q.sql" "$TPCH_DATA" "$dir/result.tsv" \
            "$ORACLE/$q-$(sha1sum <"$dir/query.sql" | cut -c1-12).json") >"$dir/compare" 2>&1; then
            verdict="PASS $ms"
        else
            verdict="FAIL $(tail -n 1 "$dir/compare")"
        fi
    else
        verdict="FAIL $(head -n 1 "$dir/error")"
    fi
    for i in "${!logs[@]}"; do
        tail -n +$((starts[i] + 1)) "${logs[i]}" >"$dir/$(basename "${logs[i]}")"
    done
    # The FE runs a failed query again on the CNs that are left, so the rows alone do not show
    # a first attempt that failed.
    local attempts
    attempts=$(grep -ho 'ExchangeEdges { query: [0-9]*' "$dir"/cn*.log | sort -u | wc -l)
    if [[ $verdict == PASS* && $attempts -gt 1 ]]; then
        verdict="FAIL the CNs ran fragments of $attempts queries, not of one"
    fi
    local dead
    dead=$(dead_cns | tr '\n' ' ')
    if [[ -n $dead ]]; then
        verdict="FAIL CN ${dead% } died (${verdict#FAIL })"
    fi
    echo "$verdict"
}

if [[ ! -d $TPCH_DATA ]]; then
    mkdir -p "$TPCH_DATA.partial"
    rsync -a --include='*/' --include='*.parquet' --exclude='*' --prune-empty-dirs "$TPCH_SOURCE/" "$TPCH_DATA.partial/"
    mv "$TPCH_DATA.partial" "$TPCH_DATA"
fi
for table in customer lineitem nation orders part partsupp region supplier; do
    compgen -G "$TPCH_DATA/$table/*.parquet" >/dev/null || { echo "no Parquet files under $TPCH_DATA/$table" >&2; exit 1; }
done
[[ -x $MYSQL ]] || (cd "$CN_DIR" && pixi install -e client) || { echo "no mysql client at $MYSQL" >&2; exit 1; }
build_engine_cn
rm -rf "$RESULTS"
mkdir -p "$RESULTS" "$ORACLE"
start_cluster

failed=0 restarts=0
printf 'query\tstatus\tms\tdetail\n' >"$RESULTS/summary.tsv"
for q in $TPCH_QUERIES; do
    if [[ -n $(dead_cns) ]]; then
        restarts=$((restarts + 1))
        echo "restarting the cluster before $q: its logs until now are in $RESULTS/cluster.$restarts" >&2
        stop_cluster
        mkdir "$RESULTS/cluster.$restarts"
        mv "$SCRATCH/cn-logs" "$FE_HOME/log" "$RESULTS/cluster.$restarts/"
        start_cluster
    fi
    verdict=$(run_query "$q")
    echo "$q $verdict"
    case $verdict in
        PASS*) printf '%s\tPASS\t%s\t\n' "$q" "${verdict#PASS }" ;;
        *)     printf '%s\tFAIL\t\t%s\n' "$q" "${verdict#FAIL }"; failed=$((failed + 1)) ;;
    esac >>"$RESULTS/summary.tsv"
done
echo "$(( $(wc -w <<<"$TPCH_QUERIES") - failed )) passed, $failed failed: $RESULTS/summary.tsv"
[[ $failed -eq 0 ]]
