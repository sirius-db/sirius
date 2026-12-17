#!/usr/bin/env bash
# Replay the SF1000 host-pin compression-first ablation on the matching main build.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
runtime_root="${RUNTIME_ROOT:?Set RUNTIME_ROOT to the built Sirius checkout}"
runtime_root="$(cd "$runtime_root" && pwd)"
cd "$runtime_root"
pixi_bin="${PIXI_BIN:-pixi}"
output="${ABLATION_OUTPUT:-$runtime_root/test_datasets/gb300-main13470-host-pin-ablation-20261217}"
extension="$runtime_root/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension"

[[ "$(git -C "$runtime_root" rev-parse HEAD)" == 13470d33b90ec4f23063854fa9dd5f47139c513c ]]
[[ "$(sha256sum "$extension" | cut -d' ' -f1)" == 8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f ]]
[[ "$(sort -u /sys/devices/system/cpu/cpufreq/policy*/scaling_governor)" == performance ]]
[[ -d /mnt/datasets/tpch_parquet_sf1000 ]]
[[ ! -e "$output" ]] || { echo "Output already exists: $output" >&2; exit 2; }
ulimit -Sn 65536

export RUNTIME_ROOT="$runtime_root" PIXI_BIN="$pixi_bin"
export DATASET_ROOT=/mnt/datasets ABLATION_OUTPUT="$output"
bash "$repo/bench/gb300/ablation/run_sf1000_host.sh" --compressed-first-order

"$pixi_bin" run --locked python "$repo/bench/gb300/ablation/summarize.py" \
  --compressed-first-order "$output" > "$output/summarize.log" 2>&1

bash "$repo/bench/gb300/ablation/diagnose_sf1000_host.sh" \
  --compressed-first-order "$output" > "$output/diagnostics.log" 2>&1

echo "Validated six timed stages and three untimed path checks: $output"
