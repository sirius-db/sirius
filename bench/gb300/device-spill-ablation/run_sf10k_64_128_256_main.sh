#!/usr/bin/env bash
# SF10k / 64, 128, 256 GB GPU-budget ablation on a built Sirius main checkout.
# Runs one fresh Sirius process per query, with the DuckDB external file cache off.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
runtime_root="${RUNTIME_ROOT:-$repo}"
runtime_root="$(cd "$runtime_root" && pwd)"
run_id="$(date -u +%Y%m%dT%H%M%SZ)"
output_root="${SWEEP_OUTPUT:-$runtime_root/test_datasets/gb300-device-spill-ablation/reproductions/$run_id}"
mkdir -p "$output_root"
output_root="$(cd "$output_root" && pwd)"
pixi_bin="${PIXI_BIN:-$(command -v pixi)}"
if [[ ! -x "$pixi_bin" ]]; then
  echo "Pixi executable missing: $pixi_bin" >&2
  exit 2
fi
if [[ ! -d "$runtime_root/test_datasets/tpch_parquet_sf10000" ]]; then
  echo "SF10k dataset missing under $runtime_root/test_datasets" >&2
  exit 2
fi
if [[ ! -f "$runtime_root/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension" ]]; then
  echo "Built Sirius extension missing in $runtime_root" >&2
  exit 2
fi

# The performance harness executes this for each new GPU connection before timing.
export SIRIUS_PRE_SQL='SET enable_external_file_cache = false;'
ulimit -Sn 65536
cd "$runtime_root"

{
  echo "SF10000 / 64, 128, 256 GB GPU-budget ablation"
  echo "Code: $(git -C "$runtime_root" rev-parse HEAD)"
  echo "Submodules:"
  git -C "$runtime_root" submodule status cucascade duckdb sirius-duckdb/duckdb
  echo "Pixi: $("$pixi_bin" --version)"
  echo "Sirius extension: $(sha256sum "$runtime_root/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension")"
  echo "Input: $(readlink -f "$runtime_root/test_datasets/tpch_parquet_sf10000")"
  echo "Output: $output_root"
  echo "CPU governor: $(sort -u /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | tr '\n' ' ')"
  echo "GPU budgets: 64, 128, 256 decimal GB, in that order; host budget: 384 GiB"
  echo "DuckDB pre-SQL: $SIRIUS_PRE_SQL"
  echo "All conditions: cold/unpinned, one process per query, 22 queries"
} | tee -a "$output_root/run.log"

for cap in 64 128 256; do
  for condition in no-proactive-no-compression proactive-no-compression proactive-compression; do
  case "$condition" in
    no-proactive-no-compression) monitor_period=0ms; spill_compression=false ;;
    proactive-no-compression) monitor_period=10ms; spill_compression=false ;;
    proactive-compression) monitor_period=10ms; spill_compression=true ;;
  esac
  condition_output="$output_root/gpu${cap}GB/$condition"
  mkdir -p "$condition_output"
  echo "$(date -u +%FT%TZ) starting gpu${cap}GB $condition (monitor_period=$monitor_period, spill_compression=$spill_compression)" | tee -a "$output_root/run.log"
  set +e
  "$pixi_bin" run --locked python \
    "$repo/bench/gb300/device-spill-sweep/run.py" \
    --runtime-root "$runtime_root" \
    --sf 10000 --caps "$cap" --host-cap-gib 384 \
    --monitor-period "$monitor_period" --spill-compression "$spill_compression" \
    --timeout "${QUERY_TIMEOUT:-3600}" --output "$condition_output" "$@" \
    >> "$condition_output/progress.log" 2>&1
  status=$?
  set -e
  printf '%s\n' "$status" > "$condition_output/exit-code"
  echo "$(date -u +%FT%TZ) finished gpu${cap}GB $condition (runner exit=$status)" | tee -a "$output_root/run.log"
  if (( status != 0 )); then
    exit "$status"
  fi
  done
done
