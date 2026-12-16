#!/usr/bin/env bash
# Attempt the previously unavailable SF10k per-query host pin on the matching build.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime_root="${RUNTIME_ROOT:?Set RUNTIME_ROOT to the built Sirius checkout}"
runtime_root="$(cd "$runtime_root" && pwd)"
pixi_bin="${PIXI_BIN:-pixi}"
run_root="${RUN_OUTPUT:-$runtime_root/test_datasets/gb300-main13470-rerun-20261216}"
output="$run_root/tpch/sf10000-pinned-attempt"
expected_commit=13470d33b90ec4f23063854fa9dd5f47139c513c
expected_extension=8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f
extension="$runtime_root/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension"
[[ "$(git -C "$runtime_root" rev-parse HEAD)" == "$expected_commit" ]]
[[ "$(sha256sum "$extension" | cut -d' ' -f1)" == "$expected_extension" ]]
[[ "$(sort -u /sys/devices/system/cpu/cpufreq/policy*/scaling_governor)" == performance ]]
[[ -d "$runtime_root/test_datasets/tpch_parquet_sf10000" ]]
[[ ! -e "$output" ]] || { echo "Output already exists: $output" >&2; exit 2; }
mkdir -p "$output"
trap 'status=$?; printf "%s\n" "$status" > "$output/exit-code"' EXIT
ulimit -Sn 65536

export SIRIUS_BUILD_PATH="$runtime_root/sirius-duckdb/build/release"
export SIRIUS_PRE_SQL='SET enable_duckdb_fallback = false; SET enable_external_file_cache = false;'
export SIRIUS_PIN_COMPRESSION_TABLES=lineitem,orders
export SIRIUS_LOG_BACKEND=spdlog
export SIRIUS_LOG_LEVEL=info

cd "$runtime_root"
{
  echo "Main: $expected_commit"
  echo "Extension SHA-256: $expected_extension"
  echo "Runner: $(git -C "$repo" rev-parse HEAD)"
  echo "Pixi: $("$pixi_bin" --version)"
  echo "CPU governor: $(sort -u /sys/devices/system/cpu/cpufreq/policy*/scaling_governor)"
  echo "Dataset: $(readlink -f test_datasets/tpch_parquet_sf10000)"
  echo "Output: $output"
  "$pixi_bin" run --locked python "$repo/test/tpch_performance/performance_test.py" \
    --input "$runtime_root/test_datasets/tpch_parquet_sf10000" \
    --scale-factor 10000 --engine gpu --profile hot --iterations 1 \
    --queries "$(seq -s, 1 22)" --pin host --pin-compression \
    --config "$repo/bench/gb300/configs/pinned.yaml" \
    --output "$output/benchmark" --name sf10000-pinned-attempt
} > >(tee -a "$output/run.log") 2>&1
