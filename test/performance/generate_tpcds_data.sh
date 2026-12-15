#!/usr/bin/env bash
# =============================================================================
# Generate TPC-DS data using DuckDB's dsdgen() extension.
#
# The queries are not written out: performance_test.py --benchmark tpcds reads
# them from the tpcds extension's tpcds_queries().
#
# Usage:
#   ./generate_tpcds_data.sh <scale_factor> [--format duckdb|parquet] [--output <path>]
#                            [--row-group-size <rows>]
#
# Options:
#   --format          'duckdb' (default) or 'parquet' (one <table>.parquet per table)
#   --output          Output path (default: test_datasets/tpcds_sf<SF>.duckdb or
#                     test_datasets/tpcds_parquet_sf<SF>)
#   --row-group-size  Rows per parquet row group (parquet only; DuckDB's default otherwise).
#                     DuckDB rounds it up to a multiple of 2048.
#
# Examples:
#   ./generate_tpcds_data.sh 1
#   ./generate_tpcds_data.sh 10 --format parquet
#   ./generate_tpcds_data.sh 100 --format duckdb --output /data/tpcds_sf100.duckdb
#   ./generate_tpcds_data.sh 100 --format parquet --output /data/tpcds_sf100_rg1m --row-group-size 1048576
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DUCKDB="$PROJECT_DIR/sirius-duckdb/build/release/duckdb"

# --- Parse arguments ---
if [ $# -lt 1 ]; then
    echo "Usage: $0 <scale_factor> [--format duckdb|parquet] [--output <path>] [--row-group-size <rows>]"
    exit 1
fi

SF="$1"
shift

FORMAT="duckdb"
OUTPUT=""
ROW_GROUP_SIZE=""

while [ $# -gt 0 ]; do
    case "$1" in
        --format)
            FORMAT="$2"
            shift 2
            ;;
        --output)
            OUTPUT="$2"
            shift 2
            ;;
        --row-group-size)
            ROW_GROUP_SIZE="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

if [ "$FORMAT" != "duckdb" ] && [ "$FORMAT" != "parquet" ]; then
    echo "ERROR: format must be 'duckdb' or 'parquet', got: $FORMAT"
    exit 1
fi
if [ -n "$ROW_GROUP_SIZE" ]; then
    if [ "$FORMAT" != "parquet" ]; then
        echo "ERROR: --row-group-size applies to --format parquet only"
        exit 1
    fi
    if ! [[ "$ROW_GROUP_SIZE" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: --row-group-size must be a positive integer, got: $ROW_GROUP_SIZE"
        exit 1
    fi
fi

# --- Set default output path ---
if [ -z "$OUTPUT" ]; then
    if [ "$FORMAT" = "duckdb" ]; then
        OUTPUT="$PROJECT_DIR/test_datasets/tpcds_sf${SF}.duckdb"
    else
        OUTPUT="$PROJECT_DIR/test_datasets/tpcds_parquet_sf${SF}"
    fi
fi

# --- Validate prerequisites ---
if [ ! -x "$DUCKDB" ]; then
    echo "ERROR: DuckDB binary not found at $DUCKDB"
    echo "Build first: pixi run make"
    exit 1
fi

# --- Generate TPC-DS data ---
if [ "$FORMAT" = "duckdb" ]; then
    echo "Generating TPC-DS data at SF${SF} into $OUTPUT ..."
    if [ -f "$OUTPUT" ]; then
        echo "WARNING: Database file already exists, will overwrite tables"
    fi

    "$DUCKDB" "$OUTPUT" -c "INSTALL tpcds; LOAD tpcds; CALL dsdgen(sf=${SF}, overwrite=true);"
    echo "Done. Database saved to: $OUTPUT"

else
    echo "Generating TPC-DS data at SF${SF} (parquet export to $OUTPUT) ..."
    mkdir -p "$OUTPUT"

    EXPORT_OPTIONS="FORMAT PARQUET"
    [ -n "$ROW_GROUP_SIZE" ] && EXPORT_OPTIONS+=", ROW_GROUP_SIZE ${ROW_GROUP_SIZE}"

    TEMP_DB="$(mktemp -u "$PROJECT_DIR/tpcds_gen_tmp.XXXXXX").duckdb"
    trap 'rm -f "$TEMP_DB" "$TEMP_DB.wal"' EXIT
    "$DUCKDB" "$TEMP_DB" <<EOF
INSTALL tpcds;
LOAD tpcds;
CALL dsdgen(sf=${SF});
EXPORT DATABASE '${OUTPUT//\'/\'\'}' (${EXPORT_OPTIONS});
EOF
    echo "Done. Parquet files saved to: $OUTPUT"
fi

echo ""
echo "Summary:"
echo "  Scale factor: $SF"
echo "  Format:       $FORMAT"
echo "  Output:       $OUTPUT"
[ -n "$ROW_GROUP_SIZE" ] && echo "  Row groups:   $ROW_GROUP_SIZE rows"
exit 0
