#!/usr/bin/env bash
# Exercise queued gather uploads with four GPU executor streams and a nullable sort key.
# Usage: pixi run bash test/scripts/windowed_gather_regression.sh <duckdb> <extension> <out-dir>
set -euo pipefail

cli=${1:?DuckDB CLI path}
extension=${2:?Sirius extension path}
mkdir -p "${3:?output directory}"
out=$(cd "$3" && pwd)
mkdir -p "$out/data"
unset CUDA_LAUNCH_BLOCKING

cat > "$out/config.yaml" <<'YAML'
sirius:
  topology:
    num_gpus: 1
  executor:
    pipeline:
      num_threads: 4
  memory:
    gpu:
      usage_limit_bytes: 12Gi
    host:
      capacity_bytes: 32Gi
  telemetry:
    enable_quent: false
YAML

for i in {0..7}; do
  cat <<SQL
COPY (
  SELECT CASE WHEN i % 97 = 0 THEN NULL ELSE (hash(i) % 5000000)::BIGINT END AS k,
         i::BIGINT AS v,
         'row-' || (hash(i + 7) % 100003)::VARCHAR AS s
  FROM range($((i * 250000)), $(((i + 1) * 250000))) AS t(i)
) TO '$out/data/p$i.parquet' (FORMAT parquet, ROW_GROUP_SIZE 65536);
SQL
done > "$out/generate.sql"
"$cli" -bail -f "$out/generate.sql" > "$out/generate.log" 2>&1

query="SELECT k, v FROM read_parquet('$out/data/*.parquet') ORDER BY k, v;"
"$cli" -bail -csv -noheader -c "$query" > "$out/expected.csv"
cat > "$out/query.sql" <<SQL
LOAD '$extension';
SET enable_duckdb_fallback = false;
SET max_sort_partition_bytes = 2097152;
SET sort_merge_output_bytes = 1048576;
SET sort_merge_mode = 'windowed';
$query
SQL

# Each process gets fresh stream and allocator state. Corruption on a single trial fails the check.
failed=0
for trial in {1..10}; do
  logdir="$out/trial-$trial"
  mkdir -p "$logdir"
  if ! SIRIUS_CONFIG_FILE="$out/config.yaml" SIRIUS_LOG_DIR="$logdir" SIRIUS_LOG_LEVEL=info \
    timeout 120s "$cli" -unsigned -bail -csv -noheader -f "$out/query.sql" \
      > "$logdir/got.csv" 2> "$logdir/stderr"; then
    echo "Trial $trial failed to run. See $logdir/stderr."
    failed=1
  elif ! grep -q 'windowed_partitions=[1-9][0-9]*' "$logdir"/*.log; then
    echo "Trial $trial did not execute a windowed merge."
    failed=1
  elif ! cmp "$out/expected.csv" "$logdir/got.csv"; then
    echo "Trial $trial returned different rows."
    failed=1
  else
    echo "Trial $trial matched DuckDB."
  fi
done
exit "$failed"
