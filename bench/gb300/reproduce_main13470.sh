#!/usr/bin/env bash
# Replay GB300 studies on the exact Sirius build used by the 2026-12-15 SF10k ablation.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime_root="${RUNTIME_ROOT:?Set RUNTIME_ROOT to the built Sirius checkout}"
runtime_root="$(cd "$runtime_root" && pwd)"
pixi_bin="${PIXI_BIN:-pixi}"
run_root="${RUN_OUTPUT:-$runtime_root/test_datasets/gb300-main13470-rerun-20261216}"
mkdir -p "$run_root"
run_root="$(cd "$run_root" && pwd)"

expected_commit=13470d33b90ec4f23063854fa9dd5f47139c513c
expected_extension=8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f
extension="$runtime_root/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension"
[[ "$(git -C "$runtime_root" rev-parse HEAD)" == "$expected_commit" ]] || {
  echo "Sirius checkout is not at $expected_commit" >&2; exit 2;
}
[[ "$(sha256sum "$extension" | cut -d' ' -f1)" == "$expected_extension" ]] || {
  echo "Sirius extension does not match the SF10k ablation binary" >&2; exit 2;
}
[[ "$(sort -u /sys/devices/system/cpu/cpufreq/policy*/scaling_governor)" == performance ]] || {
  echo "CPU governor is not performance" >&2; exit 2;
}
for sf in 100 300 1000 3000 10000; do
  [[ -d "$runtime_root/test_datasets/tpch_parquet_sf$sf" ]] || {
    echo "Missing SF$sf dataset link in $runtime_root/test_datasets" >&2; exit 2;
  }
done
ulimit -Sn 65536
export SIRIUS_PRE_SQL='SET enable_external_file_cache = false;'
exec > >(tee -a "$run_root/run.log") 2>&1
echo "$(date -u +%FT%TZ) begin: main=$expected_commit extension=$expected_extension"
echo "Runner checkout: $(git -C "$repo" rev-parse HEAD); Pixi: $("$pixi_bin" --version)"
echo "Output: $run_root"

validate_sweep() {
  python3 - "$1" "$2" "$3" <<'PY'
import csv, sys
path, cap_field, wanted = sys.argv[1], sys.argv[2], set(map(int, sys.argv[3].split(',')))
with open(path, newline='') as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 22 * len(wanted), (path, len(rows))
assert {int(row[cap_field]) for row in rows} == wanted
assert all(row['status'] == 'success' for row in rows), path
assert len({(row[cap_field], row['query']) for row in rows}) == len(rows)
print(f"Validated {len(rows)}/{len(rows)} query results: {path}")
PY
}

cd "$runtime_root"
if [[ "${ONLY_TPCH:-0}" != 1 ]]; then
for sf in 1000 3000 10000; do
  echo "$(date -u +%FT%TZ) host sweep SF$sf: start"
  "$pixi_bin" run --locked python "$repo/bench/gb300/spill-sweep/run.py" \
    --runtime-root "$runtime_root" --sf "$sf" --caps 32,64,128,256,450 \
    --timeout 3600 --output "$run_root/host" \
    >> "$run_root/host-sf$sf.log" 2>&1
  validate_sweep "$run_root/host/sf$sf/per-query.csv" host_cap_gib 32,64,128,256,450
  echo "$(date -u +%FT%TZ) host sweep SF$sf: complete"
done

for sf in 1000 3000; do
  echo "$(date -u +%FT%TZ) GPU sweep SF$sf: start"
  "$pixi_bin" run --locked python "$repo/bench/gb300/device-spill-sweep/run.py" \
    --runtime-root "$runtime_root" --sf "$sf" --caps 32,64,128,256 \
    --host-cap-gib 384 --monitor-period 10ms --spill-compression true \
    --timeout 3600 --output "$run_root/gpu" \
    >> "$run_root/gpu-sf$sf.log" 2>&1
  validate_sweep "$run_root/gpu/host384Gi/sf$sf/per-query.csv" gpu_cap_gb 32,64,128,256
  echo "$(date -u +%FT%TZ) GPU sweep SF$sf: complete"
done
fi

for sf in 100 300 1000 3000 10000; do
  for profile in cold hot pinned; do
    if [[ "$sf" == 10000 && "$profile" == pinned ]]; then continue; fi
    output="$run_root/tpch/sf$sf-$profile"
    if [[ -f "$output/summary.json" ]] && python3 - "$output/summary.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
sys.exit(0 if report.get('complete') else 1)
PY
    then
      echo "$(date -u +%FT%TZ) TPC-H SF$sf $profile: already complete"
      continue
    fi
    if [[ -e "$output" ]]; then
      mv "$output" "$output.incomplete-$(date -u +%Y%m%dT%H%M%SZ)"
    fi
    echo "$(date -u +%FT%TZ) TPC-H SF$sf $profile: start"
    "$pixi_bin" run --locked python "$repo/bench/common/replay.py" \
      --hardware gb300 --sf "$sf" --profile "$profile" \
      --source-dir "$runtime_root" --input "/mnt/datasets/tpch_parquet_sf$sf" \
      --output "$output" --worker-timeout 3600 \
      >> "$run_root/tpch-sf$sf-$profile.log" 2>&1
    echo "$(date -u +%FT%TZ) TPC-H SF$sf $profile: complete"
  done
done
echo "$(date -u +%FT%TZ) requested GB300 stages completed"
