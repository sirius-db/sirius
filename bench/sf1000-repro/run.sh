#!/usr/bin/env bash
# Reproduce the TPC-H SF1000 result: 7.00 s suite best-of-3, 22/22 byte-identical (unpatched
# libcudf, late-materialization + fused decode-time filtering on).
# Run from the repo root:  pixi run bash bench/sf1000-repro/run.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

DATA="${DATA:-$HOME/tpch_parquet_sf1000}"          # SF1000 parquet, one dir per table
CUDF_SO="${CUDF_SO:-}"                             # leave unset to use pixi-provided libcudf
CFG="${CFG:-$HERE/sirius-sf1000.yaml}"
NAME="${NAME:-sf1000_repro}"

# Late materialization, fused decode-time filtering and low-cardinality group-by default on.
# Override them in CFG under sirius.operator_params when comparing policies.
# The ride's uniqueness proof comes from the pin itself (pin_table_prove_unique_keys, on by default).
# See docs/super-sirius/late-materialization.md.

[ -d "$DATA" ] || { echo "ERROR: no SF1000 parquet at $DATA (set DATA=)"; exit 1; }

# LD_PRELOAD the patched libcudf only when explicitly provided. When unset the loader finds
# libcudf via the extension's DT_RPATH (pixi env). Do NOT use LD_LIBRARY_PATH — DT_RPATH
# wins over it, so it silently loads the wrong lib. Verify with LD_DEBUG=libs if unsure.
if [ -n "$CUDF_SO" ]; then
  [ -f "$CUDF_SO" ] || { echo "ERROR: CUDF_SO set but not found at $CUDF_SO"; exit 1; }
  export LD_PRELOAD="$CUDF_SO"
fi

# Settings that do the work here:
#   pin_table_compression=true -> Simpatico plans selected automatically per pinned table; GPU pins
#     small next to GPU memory stay uncompressed (pin_table_compression_min_table_device_fraction).
#   expression_evaluator_strategy=nvrtc_jit -> each projection list or filter predicate compiles
#     with NVRTC into one fused CUDA kernel. Default is ast_interpret; cuDF's ast_jit was worth
#     -4.17% suite over it, and nvrtc_jit is another -6% hot suite over ast_jit (GB300 nightly,
#     SF100-SF1000). nvrtc_jit_fuse_multiply_add stays off: it makes DOUBLE results differ from
#     DuckDB.
#   parquet_metadata_cache=true -> DuckDB keeps the parsed Parquet footers instead of re-parsing
#     them at every bind (2-4 ms per query on the short queries). Inputs that are not Parquet
#     ignore it.
#   enable_dictionary_carrier=true -> VARCHAR columns of a dictionary-encoded pin travel past the
#     scan as keys plus codes, so grouped aggregates group on codes instead of decoded strings.
#     Off by default.
export SIRIUS_PRE_SQL="SET pin_table_compression = true; \
SET expression_evaluator_strategy = 'nvrtc_jit'; \
SET parquet_metadata_cache = true; \
SET enable_dictionary_carrier = true"

# All eight tables pinned GPU-tier compressed. partsupp included: no TPC-H query ever
# materialises ps_comment, so the union across q2/q9/q11/q16/q20 is 4 narrow columns (~20-25 GB).
for t in LINEITEM ORDERS PART CUSTOMER SUPPLIER NATION REGION PARTSUPP; do
  export "SIRIUS_PIN_TIER_$t=gpu"
done

# The first run compiles the nvrtc_jit kernels into $SIMPATICO_JIT_CACHE_DIR (default
# ${XDG_CACHE_HOME:-$HOME/.cache}/simpatico/jit). That cache persists across processes, so run
# twice if you want warm numbers; steady-state per-iteration timings are unaffected either way
# because we report best-of-3.
echo "data      : $DATA"
echo "libcudf   : ${CUDF_SO:-<pixi-provided>}"
echo "config    : $CFG"
echo

cd "$REPO"
python3 test/performance/performance_test.py \
  --input "$DATA" \
  --scale-factor 1000 \
  --mode grouped --iterations 3 --engine gpu --pin host \
  --queries 1-22 --config "$CFG" --name "$NAME"
