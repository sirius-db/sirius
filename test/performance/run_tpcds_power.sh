#!/usr/bin/env bash
# Run the TPC-DS power and throughput tests (tpcds_power_throughput.py) with run_tpcds.sh's
# settings.
# Usage: DATA=<tpcds parquet dir or .duckdb file> SF=<scale factor> \
#          pixi run bash test/performance/run_tpcds_power.sh [tpcds_power_throughput.py args]
#
# If <dataset>_duckdb_results/ exists next to DATA and --duckdb-results is not given, every
# stream is validated against those saved results; otherwise a DuckDB CPU pass runs after the
# timed tests. Override with REF=<dir>. Relative paths are relative to the caller's working
# directory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATA="${DATA:?set DATA to a TPC-DS parquet directory or .duckdb file}"
SF="${SF:?set SF to the scale factor of DATA}"
CFG="${CFG:-$HERE/tpcds_sirius.yaml}"
DATA_BASE="${DATA%/}"
REF="${REF:-${DATA_BASE%.duckdb}_duckdb_results}"

source "$HERE/tpcds_settings.sh"

source_args=(--input "$DATA")
[[ "$DATA" == *.duckdb ]] && source_args+=(--data-source duckdb)

ref_args=()
if [[ -d "$REF" && " $* " != *" --duckdb-results"* ]]; then
  echo "run_tpcds_power.sh: validating against saved DuckDB results in $REF"
  ref_args=(--duckdb-results "$REF")
fi

python3 "$HERE/tpcds_power_throughput.py" --sf "$SF" "${source_args[@]}" \
  --config "$CFG" "${ref_args[@]}" "$@"
