#!/usr/bin/env bash
# Run TPC-H queries against Parquet files and emit Quent telemetry.
#
# Each iteration gets a query label. Runs use one Sirius process by default.
# With --workers, a local gateway sends each iteration to all workers.
#
# Usage:
#   ./run_tpch_parquet_and_generate_telemetry.sh [options] <scale_factor> [query_numbers...]
#
# If no query numbers are given, all 22 TPC-H queries are run.
#
# Options:
#   --config <path>        Full Sirius YAML config to use
#                          (default: bundled telemetry-only config)
#   --parquet-dir <path>   Directory containing TPC-H parquet files
#                          (default: $PROJECT_DIR/test_datasets/tpch_parquet_sf<SF>)
#   --iterations <N>       Iterations per query (default: 2)
#   --workers <N>          Start N local GPU workers behind a gateway
#   --note <text>          Free-form annotation prefixed onto each query label
#
# Example:
#   ./run_tpch_parquet_and_generate_telemetry.sh 1
#   ./run_tpch_parquet_and_generate_telemetry.sh --note before_change 100 1 6 9

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DUCKDB="$PROJECT_DIR/sirius-duckdb/build/release/duckdb"
GATEWAY="$PROJECT_DIR/gateway/build/release/duckdb"
SIRIUS_EXTENSION="${SIRIUS_EXTENSION_PATH:-$PROJECT_DIR/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension}"
DUCKDB_ARGS=(-unsigned -bail -cmd "LOAD '${SIRIUS_EXTENSION//\'/\'\'}';")
QUERY_DIR="$PROJECT_DIR/test/tpch_performance/tpch_queries/orig"
DEFAULT_SIRIUS_TELEMETRY_CONFIG="$SCRIPT_DIR/tpch_telemetry_sirius.yaml"
SIRIUS_CONFIG="$DEFAULT_SIRIUS_TELEMETRY_CONFIG"

PARQUET_DIR=""
NUM_ITERATIONS=2
RUN_NOTE=""
CUSTOM_CONFIG=0
NUM_WORKERS=""
while [ $# -gt 0 ]; do
    case "${1:-}" in
        --config)       SIRIUS_CONFIG="$2"; CUSTOM_CONFIG=1; shift 2 ;;
        --parquet-dir)  PARQUET_DIR="$2";    shift 2 ;;
        --iterations)   NUM_ITERATIONS="$2"; shift 2 ;;
        --workers)
            if ! [[ ${2:-} =~ ^[1-9][0-9]*$ ]]; then
                echo "ERROR: --workers requires a positive integer" >&2
                exit 1
            fi
            NUM_WORKERS="$2"; shift 2 ;;
        --note)         RUN_NOTE="$2";       shift 2 ;;
        *) break ;;
    esac
done

if [ $# -lt 1 ]; then
    echo "Usage: $0 [--config <path>] [--parquet-dir <path>] [--iterations <N>] [--workers <N>] [--note <text>] <scale_factor> [query_numbers...]"
    exit 1
fi

SF="$1"; shift
QUERIES=("$@")
if [ ${#QUERIES[@]} -eq 0 ]; then
    QUERIES=($(seq 1 22))
fi

if [ -z "$PARQUET_DIR" ]; then
    PARQUET_DIR="$PROJECT_DIR/test_datasets/tpch_parquet_sf${SF}"
fi

if [ -n "$NUM_WORKERS" ] && [ ! -x "$GATEWAY" ]; then
    echo "ERROR: Gateway binary not found at $GATEWAY. Build it with 'pixi run build-distributed'." >&2
    exit 1
fi
if [ -z "$NUM_WORKERS" ] && [ ! -x "$DUCKDB" ]; then
    echo "ERROR: DuckDB binary not found at $DUCKDB"
    exit 1
fi
if [ ! -f "$SIRIUS_CONFIG" ]; then
    echo "ERROR: Sirius config not found: $SIRIUS_CONFIG"
    exit 1
fi
if [ ! -d "$PARQUET_DIR" ]; then
    echo "ERROR: Parquet directory not found: $PARQUET_DIR"
    exit 1
fi

sql_quote() {
    printf "'%s'" "${1//\'/\'\'}"
}

emit_sql() {
    if [ -n "$NUM_WORKERS" ]; then
        printf 'FROM sirius_gateway_run(%s);\n' "$(sql_quote "$1")"
    else
        printf '%s\n' "$1"
    fi
}

LABEL_PREFIX="tpch_"
[ -n "$RUN_NOTE" ] && LABEL_PREFIX="${RUN_NOTE}_${LABEL_PREFIX}"

RUN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/tpch_telemetry_XXXXXX") || exit 1
TEMP_SQL="$RUN_DIR/run.sql"
trap 'rm -f "$TEMP_SQL"; rmdir "$RUN_DIR" 2>/dev/null || true' EXIT
if [ -n "$NUM_WORKERS" ]; then
    DUCKDB="$GATEWAY"
    # Agent mode probes result schemas, which can execute gateway calls twice.
    DUCKDB_ARGS=(-unsigned -bail -no-agent)
fi
{
    if [ -n "$NUM_WORKERS" ]; then
        printf 'SET GLOBAL sirius_gateway_duckdb_binary = %s;\n' "$(sql_quote "$GATEWAY")"
        printf 'SET GLOBAL sirius_gateway_sirius_extension = %s;\n' "$(sql_quote "$SIRIUS_EXTENSION")"
        printf 'SET GLOBAL sirius_gateway_log_dir = %s;\n' "$(sql_quote "$RUN_DIR/workers")"
        printf 'FROM sirius_gateway_start(%s);\n' "$NUM_WORKERS"
    fi

    # The gateway creates the same views on every worker.
    for table in customer lineitem nation orders part partsupp region supplier; do
        files=()
        for f in "$PARQUET_DIR/${table}.parquet" \
                 "$PARQUET_DIR/${table}_"*.parquet \
                 "$PARQUET_DIR/${table}/"*.parquet; do
            [ -f "$f" ] && files+=("$(sql_quote "$f")")
        done
        file_list=$(IFS=,; printf '%s' "${files[*]}")
        emit_sql "CREATE VIEW ${table} AS SELECT * FROM read_parquet([${file_list}]);"
    done
    # `.timer on` prints a `Run Time` line after every statement, including the
    # label CALLs interleaved with each query.
    printf ".timer on\n"
    for q in "${QUERIES[@]}"; do
        QUERY_FILE="$QUERY_DIR/q${q}.sql"
        if [ ! -f "$QUERY_FILE" ]; then
            echo "WARNING: Query file not found: $QUERY_FILE, skipping Q${q}" >&2
            continue
        fi
        for ((iter = 1; iter <= NUM_ITERATIONS; iter++)); do
            printf ".print =============== Q%d iter %d ===============\n" "$q" "$iter"
            emit_sql "CALL sirius_set_query_label($(sql_quote "${LABEL_PREFIX}q${q}_iter${iter}"));"
            emit_sql "$(< "$QUERY_FILE")"
        done
    done
    if [ -n "$NUM_WORKERS" ]; then
        printf 'FROM sirius_gateway_stop();\n'
    fi
} > "$TEMP_SQL"

echo "Running TPC-H SF${SF} queries with telemetry export"
echo "  Parquet dir:  $PARQUET_DIR"
echo "  Queries:      ${QUERIES[*]}"
echo "  Iterations:   $NUM_ITERATIONS"
[ -n "$NUM_WORKERS" ] && echo "  Workers:      $NUM_WORKERS (local gateway)"
echo "  Config:       $SIRIUS_CONFIG"
if [ "$CUSTOM_CONFIG" -eq 1 ]; then
    echo "  Telemetry:    using custom config; ensure sirius.telemetry.enable_quent=true"
else
    echo "  Telemetry:    enabled by bundled telemetry config"
fi
[ -n "$RUN_NOTE" ] && echo "  Note:         $RUN_NOTE"
echo "=========================================="

SIRIUS_DISABLE=0 SIRIUS_CONFIG_FILE="$SIRIUS_CONFIG" "$DUCKDB" "${DUCKDB_ARGS[@]}" -f "$TEMP_SQL"
EXIT=$?
if [ -n "$NUM_WORKERS" ]; then
    if [ "$EXIT" -eq 0 ]; then
        rm -rf -- "$RUN_DIR/workers"
    else
        echo "Gateway worker logs: $RUN_DIR/workers" >&2
    fi
fi

echo ""
if [ -n "${SIRIUS_TELEMETRY_COLLECTOR:-}" ]; then
    echo "Telemetry collector: $SIRIUS_TELEMETRY_COLLECTOR"
else
    echo "Telemetry output directory is controlled by sirius.telemetry.output_directory in the selected config"
fi
exit "$EXIT"
