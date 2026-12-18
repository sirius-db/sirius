#!/bin/bash
# Minimal build of the checkout at its current commit for benchmark runs: the engine library
# (build/release/libsirius.so), the DuckDB wrapper with the Sirius extension (sirius-duckdb/build/release) and the
# gateway (gateway/build/release/duckdb). No unit tests are built or run.
# The binaries are aarch64: submit it from the head node to one idle GB200 node, for example
#   sbatch -p nvidia-part -N1 --exclusive -w <idle node> -t 120 -o $HOME/d-sirius-tpch-runs/build-%j.out $HOME/dsirius-tpch/distributed/build_min.sh
# Settings: CHECKOUT, OUT_ROOT, CACHE_ROOT, PIXI_HOME in settings.sh; KIT if this folder is not
# $HOME/dsirius-tpch/distributed (sbatch runs a copy of this script, so it cannot find the folder by its own path).
# The full build log is $OUT_ROOT/build-min.log.
KIT=${KIT:-$HOME/dsirius-tpch/distributed}
. "$KIT/settings.sh" || exit 2
[ -n "$CHECKOUT" ] || { echo "set CHECKOUT in $KIT/settings.sh"; exit 2; }
export PATH=${PIXI_HOME:-$HOME/.pixi}/bin:$PATH
if [ -n "$CACHE_ROOT" ]; then
  mkdir -p "$CACHE_ROOT"
  export PIXI_CACHE_DIR=$CACHE_ROOT/pixi RATTLER_CACHE_DIR=$CACHE_ROOT/pixi
  export SCCACHE_DIR=$CACHE_ROOT/sccache CARGO_HOME=$CACHE_ROOT/cargo
fi
mkdir -p "$OUT_ROOT"
L=$OUT_ROOT/build-min.log
cd "$CHECKOUT" || exit 1
echo "start $(date -u +%H:%M:%S) on $(hostname) at $(git log -1 --format='%h %s'), $(pixi --version 2>&1)"
# The submodules the build needs, for a fresh clone: those of the list that the branch has and that are still empty.
subs=
for s in duckdb substrait cucascade sirius-duckdb/duckdb sirius-duckdb/extension-ci-tools; do
  git config -f .gitmodules --get-regexp '^submodule\..*\.path$' | grep -qx ".* $s" && [ -z "$(ls -A "$s" 2> /dev/null)" ] && subs="$subs $s"
done
[ -n "$subs" ] && { git submodule update --init --depth=1 --jobs 5 $subs || { echo "SUBMODULES FAILED"; exit 1; }; }
pixi run build-distributed > "$L" 2>&1 \
  || { echo "BUILD FAILED $(date -u +%H:%M:%S), log $L"; grep -n "error" "$L" | head -40; tail -15 "$L"; exit 1; }
ls -la --time-style=+%H:%M:%S build/release/libsirius.so sirius-duckdb/build/release/duckdb gateway/build/release/duckdb | cut -c1-160
echo "BUILD OK $(date -u +%H:%M:%S)"
