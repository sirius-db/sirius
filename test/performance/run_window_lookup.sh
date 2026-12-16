#!/usr/bin/env bash
# From the repository root after pixi run make, with one visible GPU:
#   pixi run bash test/performance/run_window_lookup.sh lookup OUTPUT
#   pixi run bash test/performance/run_window_lookup.sh baseline OUTPUT SF3K
#   pixi run bash test/performance/run_window_lookup.sh peaks OUTPUT SF3K
#   pixi run bash test/performance/run_window_lookup.sh profile OUTPUT SF3K
# SF3K is the directory containing orders/*.parquet. Use a fresh OUTPUT per build.
# The default config enables Quent and NVTX. To retain custom SF3K settings,
# export SIRIUS_CONFIG_FILE with both enabled and one output_directory entry.
set -euo pipefail

mode=${1:?expected lookup, baseline, peaks or profile}
root=${2:?expected results directory}
case "$mode" in
    lookup) ;;
    baseline|peaks|profile)
        compgen -G "${3:?expected TPC-H scale directory}/orders/*.parquet" >/dev/null ||
            { echo "Missing orders Parquet files in $3" >&2; exit 1; }
        ;;
    *) echo "Unknown mode $mode" >&2; exit 1 ;;
esac

mkdir -p "$root"
out="$(cd "$root" && pwd)/$mode"
mkdir "$out"
echo "Writing $out"
git rev-parse HEAD > "$out/revision.txt"
git diff HEAD -- test/cpp/operator/window/test_window_index_and_intervals.cpp > "$out/benchmark.patch"
nvidia-smi > "$out/gpu.txt"
export SIRIUS_LOG_DIR="$out/logs"
mkdir "$SIRIUS_LOG_DIR"

if [[ $mode == lookup ]]; then
    build/release/test/cpp/sirius_unittest '[range_endpoint_bench]' | tee "$out/lookup.log"
    awk -F, '
        BEGIN {
            types = split("int32 int64 decimal64 decimal128 timestamp_us", a, " ")
            for (i in a) type[a[i]] = 1
            sizes = split("1048576 16777216 67108864", a, " ")
            for (i in a) size[a[i]] = 1
            spacings = split("1 10 16 100 10000", a, " ")
            for (i in a) spacing[a[i]] = 1
            distributions = split("uniform clustered repeated", a, " ")
            for (i in a) distribution[a[i]] = 1
            shifts = split("0 32768", a, " ")
            for (i in a) shift[a[i]] = 1
            expected = types * sizes * spacings * distributions * shifts
        }
        /^key_type,owner_rows,/ {
            headers++
            if (NF != 9 || $8 != "strategy" || $9 != "median_ms") invalid = 1
            print
        }
        $1 in type {
            key = $1 SUBSEP $2 SUBSEP $4 SUBSEP $5 SUBSEP $7
            if (NF != 9 || !($2 in size) || !($4 in spacing) ||
                !($5 in distribution) || !($7 in shift) || $8 != "typed_raw" ||
                $3 != int($2 / $4) || $9 !~ /^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ || visited[key]++) {
                invalid = 1
                print "Invalid or duplicate lookup scenario: " $0 > "/dev/stderr"
                exit 1
            }
            rows++
            print
        }
        END {
            if (invalid || headers != 1 || rows != expected) {
                print "Incomplete lookup matrix: " rows " scenarios, expected " expected > "/dev/stderr"
                exit 1
            }
        }' "$out/lookup.log" > "$out/lookup.csv"
    exit 0
fi

# Keep each Quent engine and its config alongside the corresponding SQL run.
config=${SIRIUS_CONFIG_FILE:-test/performance/tpch_telemetry_sirius.yaml}
awk -v dir="$out/telemetry" '
    /^[[:space:]]+output_directory:/ {
        $0 = substr($0, 1, index($0, "output_directory:") - 1) "output_directory: " dir
        found++
    }
    { print }
    END { if (found != 1) exit 1 }
' "$config" > "$out/sirius.yaml" || { echo "Expected one telemetry output_directory in $config" >&2; exit 1; }
export SIRIUS_CONFIG_FILE="$out/sirius.yaml"
ldd sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension > "$out/libraries.txt"
bench=(python test/performance/benchmark_framed_windows.py --input "$3"
       --sort-partition-mib 1024 --case range_displaced_suffix)
groups=(--case partitioned_status_range_displaced_suffix
        --case partitioned_customer_range_displaced_suffix)

case "$mode" in
    baseline)
        "${bench[@]}" "${groups[@]}" --warmups 1 --iterations 3 | tee "$out/times.csv"
        ;;
    peaks)
        # The history log subtracts estimated input materialization from the stream peak.
        export SIRIUS_LOG_BACKEND=spdlog SIRIUS_LOG_LEVEL=trace
        "${bench[@]}" "${groups[@]}" --warmups 0 --iterations 1 | tee "$out/checksums.csv"
        grep -rhF 'memory history record' "$SIRIUS_LOG_DIR" > "$out/peaks.log" ||
            { echo "Missing memory history records. Check trace logging." >&2; exit 1; }
        ;;
    profile)
        # The harness launches DuckDB as a child. Include the process tree.
        report="$out/sf3k-range-suffix-1g-ordered"
        nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$report" \
            "${bench[@]}" --warmups 1 --iterations 1 | tee "$out/profile.log"
        nsys export --type=sqlite --output="$report.sqlite" "$report.nsys-rep"
        ;;
esac
