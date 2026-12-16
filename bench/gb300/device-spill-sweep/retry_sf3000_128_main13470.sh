#!/usr/bin/env bash
# Re-measure the complete SF3000/128 GB point on the 2026-12-15 main build.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
runtime_root="${RUNTIME_ROOT:?Set RUNTIME_ROOT to the built Sirius checkout}"
runtime_root="$(cd "$runtime_root" && pwd)"
pixi_bin="${PIXI_BIN:-pixi}"
output="${RUN_OUTPUT:-$runtime_root/test_datasets/gb300-main13470-sf3000-gpu128-rerun-20261216}"
mkdir -p "$output"
output="$(cd "$output" && pwd)"
extension="$runtime_root/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension"

[[ "$(git -C "$runtime_root" rev-parse HEAD)" == 13470d33b90ec4f23063854fa9dd5f47139c513c ]]
[[ "$(sha256sum "$extension" | cut -d' ' -f1)" == 8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f ]]
[[ "$(sort -u /sys/devices/system/cpu/cpufreq/policy*/scaling_governor)" == performance ]]
[[ -d "$runtime_root/test_datasets/tpch_parquet_sf3000" ]]
ulimit -Sn 65536
export SIRIUS_PRE_SQL=''
trap 'status=$?; printf "%s\n" "$status" > "$output/exit-code"' EXIT
exec > >(tee -a "$output/run.log") 2>&1

echo "$(date -u +%FT%TZ) begin: source=$(git -C "$runtime_root" rev-parse HEAD) extension=$(sha256sum "$extension" | cut -d' ' -f1)"
echo "Runner: $(git -C "$repo" rev-parse HEAD); Pixi: $("$pixi_bin" --version)"
echo "Output: $output"
cd "$runtime_root"
"$pixi_bin" run --locked python "$repo/bench/gb300/device-spill-sweep/run.py" \
  --runtime-root "$runtime_root" --sf 3000 --caps 128 --queries "$(seq -s, 1 22)" \
  --host-cap-gib 384 --monitor-period 10ms --spill-compression true \
  --timeout 3600 --output "$output/gpu"

python3 - "$output/gpu/host384Gi/sf3000/per-query.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], newline="")))
assert len(rows) == 22 and [r["query"] for r in rows] == [f"q{i}" for i in range(1, 23)]
assert all(r["status"] == "success" and int(r["gpu_cap_gb"]) == 128 for r in rows)
print("Validated 22/22 SF3000 queries at 128 GB, including GPU plans and Quent transfers")
PY
echo "$(date -u +%FT%TZ) complete"
