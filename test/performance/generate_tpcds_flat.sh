#!/usr/bin/env bash
# Generate TPC-DS flat files with the TPC-DS kit's dsdgen, for
# tpcds_power_throughput.py --flat-data.
#
# Writes <output-dir>/base/ (the load test's input) and <output-dir>/refresh/ with refresh
# data sets 1..<streams> (one per refresh run; Sq/2 per data maintenance test). Neither is
# timed by the benchmark (TPC-DS clauses 5.2.3 and 7.4.3.2).
#
# Usage:
#   ./test/performance/generate_tpcds_flat.sh [--kit-dir <dir>] [--output-dir <dir>] \
#       [--jobs <n>] <SF> <streams>
#
# Defaults:
#   --kit-dir     <project>/test_datasets/tpcds-kit, cloned from github.com/gregrahn/tpcds-kit
#                 at a pinned commit and built if missing. The kit is licensed under the TPC
#                 EULA (EULA.txt), so it is fetched here rather than kept in the repository.
#                 Point --kit-dir at an official DSGen download from tpc.org instead to use
#                 that version.
#   --output-dir  <project>/test_datasets/tpcds_flat_sf<SF>
#   --jobs        1; more runs that many dsdgen children for the base data
#                 (<table>_<child>_<n>.dat files; small tables come from child 1 only)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
KIT_URL="https://github.com/gregrahn/tpcds-kit.git"
KIT_COMMIT="5a3a81796992b725c2a8b216767e142609966752"

KIT_DIR=""
OUTPUT_DIR=""
JOBS=1
while [[ "${1:-}" == --* ]]; do
    case "$1" in
        --kit-dir) KIT_DIR="$2" ;;
        --output-dir) OUTPUT_DIR="$2" ;;
        --jobs) JOBS="$2" ;;
        *) echo "Unknown option $1" >&2; exit 1 ;;
    esac
    shift 2
done

if [ $# -ne 2 ]; then
    echo "Usage: $0 [--kit-dir <dir>] [--output-dir <dir>] [--jobs <n>] <SF> <streams>"
    echo "Example: $0 1 4   # SF1 base data and refresh sets 1..4 -> test_datasets/tpcds_flat_sf1/"
    exit 1
fi
SF="$1"
STREAMS="$2"

KIT_DIR="${KIT_DIR:-$PROJECT_DIR/test_datasets/tpcds-kit}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/test_datasets/tpcds_flat_sf${SF}}"

if [ ! -d "$KIT_DIR/tools" ]; then
    echo "Cloning the TPC-DS kit into $KIT_DIR"
    git clone -q "$KIT_URL" "$KIT_DIR"
    git -C "$KIT_DIR" checkout -q "$KIT_COMMIT"
fi
TOOLS="$KIT_DIR/tools"
if [ ! -x "$TOOLS/dsdgen" ] || [ ! -x "$TOOLS/dsqgen" ]; then
    echo "Building dsdgen and dsqgen in $TOOLS"
    # The kit's sources use pre-C23 declarations and tentative definitions in headers.
    make -C "$TOOLS" -j"$(nproc)" OS=LINUX \
        CFLAGS="-g -O2 -std=gnu17 -fcommon -DYYDEBUG -DLINUX" >/dev/null 2>&1
fi

mkdir -p "$OUTPUT_DIR/base" "$OUTPUT_DIR/refresh"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
# dsdgen truncates option values to 80 characters, so it writes through a short link.
LINK="$(mktemp -u /tmp/tpcds_flat.XXXXXX)"
ln -s "$OUTPUT_DIR" "$LINK"
trap 'rm -f "$LINK"' EXIT
cd "$TOOLS"  # dsdgen reads tpcds.idx from its working directory

echo "Generating SF$SF base data -> $OUTPUT_DIR/base ($JOBS job(s))"
if [ "$JOBS" -gt 1 ]; then
    pids=()
    for child in $(seq 1 "$JOBS"); do
        ./dsdgen -scale "$SF" -dir "$LINK/base" -parallel "$JOBS" -child "$child" \
            -terminate n -force y -quiet y >/dev/null &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
else
    ./dsdgen -scale "$SF" -dir "$LINK/base" -terminate n -force y -quiet y >/dev/null
fi

echo "Generating refresh data sets 1..$STREAMS -> $OUTPUT_DIR/refresh"
for n in $(seq 1 "$STREAMS"); do
    ./dsdgen -scale "$SF" -dir "$LINK/refresh" -update "$n" \
        -terminate n -force y -quiet y >/dev/null
done

if [ -z "$(ls -A "$OUTPUT_DIR/base")" ]; then
    echo "ERROR: dsdgen wrote no base data (the smallest scale factor is 1)" >&2
    exit 1
fi
du -sh "$OUTPUT_DIR/base" "$OUTPUT_DIR/refresh"
