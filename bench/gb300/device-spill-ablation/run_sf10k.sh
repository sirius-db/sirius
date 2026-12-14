#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
runtime_root="${RUNTIME_ROOT:-$repo}"
runtime_root="$(cd "$runtime_root" && pwd)"
run_id="$(date -u +%Y%m%dT%H%M%SZ)"
output_root="${SWEEP_OUTPUT:-$runtime_root/test_datasets/gb300-device-spill-ablation/reproductions/$run_id}"
mkdir -p "$output_root"
output_root="$(cd "$output_root" && pwd)"
pixi="$runtime_root/test_datasets/.generation-tools/pixi"
if [[ ! -x "$pixi" ]]; then
  echo "Pixi executable missing: $pixi" >&2
  exit 2
fi

export PATH="$runtime_root/test_datasets/.generation-tools:$PATH"
ulimit -Sn 65536
cd "$runtime_root"

{
  echo "SF10000 GPU-budget ablation"
  echo "Code: $(git -C "$runtime_root" rev-parse HEAD)"
  echo "Sirius extension: $(sha256sum "$runtime_root/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension")"
  echo "Input: $(readlink -f "$runtime_root/test_datasets/tpch_parquet_sf10000")"
  echo "Output: $output_root"
  echo "GPU budgets: 256,128,64,32 decimal GB; host budget: 384 GiB"
  echo "Both variants: spill compression disabled, cold/unpinned, one process per query"
} | tee -a "$output_root/run.log"

for condition in no-proactive proactive; do
  if [[ "$condition" == no-proactive ]]; then
    monitor_period=0ms
  else
    monitor_period=10ms
  fi
  condition_output="$output_root/$condition"
  mkdir -p "$condition_output"
  echo "$(date -u +%FT%TZ) starting $condition (monitor_period=$monitor_period)" | tee -a "$output_root/run.log"
  set +e
  "$pixi" run --locked python \
    "$repo/bench/gb300/device-spill-sweep/run.py" \
    --runtime-root "$runtime_root" \
    --sf 10000 --caps 256,128,64,32 --host-cap-gib 384 \
    --monitor-period "$monitor_period" --spill-compression false \
    --timeout "${QUERY_TIMEOUT:-3600}" --output "$condition_output" "$@" \
    >> "$condition_output/progress.log" 2>&1
  status=$?
  set -e
  printf '%s\n' "$status" > "$condition_output/exit-code"
  echo "$(date -u +%FT%TZ) finished $condition (runner exit=$status)" | tee -a "$output_root/run.log"
  if (( status != 0 )); then
    exit "$status"
  fi
done
