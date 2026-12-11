#!/usr/bin/env bash
# Run the TPC-DS benchmark tests (tpcds_power_throughput.py) with run_tpcds.sh's settings.
# Usage: DATA=<tpcds parquet dir, .duckdb file, or generate_tpcds_flat.sh output> \
#          SF=<scale factor> pixi run bash test/performance/run_tpcds_power.sh [args]
#
# A DATA directory with base/ and refresh/ runs the load and data maintenance tests too
# (--flat-data). Otherwise, if <dataset>_duckdb_results/ exists next to DATA and
# none of --duckdb-results, --reference or --save-reference is given, every stream is validated against those saved results, and
# without them a DuckDB CPU pass runs after the timed tests. Override with REF=<dir>.
# Relative paths are relative to the caller's working directory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATA="${DATA:?set DATA to a TPC-DS parquet directory, .duckdb file or flat-file directory}"
SF="${SF:?set SF to the scale factor of DATA}"
CFG="${CFG:-$HERE/tpcds_sirius.yaml}"
DATA_BASE="${DATA%/}"
REF="${REF:-${DATA_BASE%.duckdb}_duckdb_results}"

source "$HERE/tpcds_settings.sh"

source_args=(--input "$DATA")
[[ "$DATA" == *.duckdb ]] && source_args+=(--data-source duckdb)
[[ -d "$DATA/base" && -d "$DATA/refresh" ]] && source_args=(--flat-data "$DATA")

ref_args=()
if [[ "${source_args[0]}" == --input && -d "$REF" && " $* " != *" --duckdb-results"* &&
      " $* " != *" --reference"* && " $* " != *" --save-reference"* ]]; then
  echo "run_tpcds_power.sh: validating against saved DuckDB results in $REF"
  ref_args=(--duckdb-results "$REF")
fi

python3 "$HERE/tpcds_power_throughput.py" --sf "$SF" "${source_args[@]}" \
  --config "$CFG" "${ref_args[@]}" "$@"
