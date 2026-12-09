#!/usr/bin/env bash
# Compare pinned distributed Parquet scans with DuckDB CPU results on one host.
# Usage: pixi run scripts/distributed_test_pinning.sh [first exchange port=27100]
set -euo pipefail

port=${1:-27100}
root=$(cd "$(dirname "$0")/.." && pwd)
build="$root/sirius-duckdb/build/release"
duck="$build/duckdb"
ext="$build/extension/sirius/sirius.duckdb_extension"
if [[ ! -x $duck || ! -f $ext ]]; then
  echo "Build the Sirius DuckDB CLI and extension first" >&2
  exit 2
fi
if ! gpu_list=$(nvidia-smi -L) || [[ -z $gpu_list ]]; then
  echo "Distributed pinning tests need a visible NVIDIA GPU" >&2
  exit 2
fi
devices=(0 1)
if [[ $(wc -l <<< "$gpu_list") -lt 2 ]]; then
  devices[1]=0
  echo "Both workers use GPU 0 with host-staged exchange"
fi

export SIRIUS_CONFIG_FILE=${SIRIUS_CONFIG_FILE:-"$root/test/cpp/integration/integration.yaml"}
export UCX_TLS=${UCX_TLS:-cuda_copy,cuda_ipc,tcp,self}
work=$(mktemp -d "${TMPDIR:-/tmp}/sirius-distributed-pinning.XXXXXX")
pids=()
cleanup() {
  local status=$?
  if ((${#pids[@]})); then kill "${pids[@]}" 2>/dev/null || true; fi
  if ((status == 0)); then rm -rf "$work"; else echo "Test files kept in $work" >&2; fi
}
trap cleanup EXIT

# Lexicographic and natural order cut these three files at different positions.
# 'shared' has several row groups in one file and different carrier opportunities
# on either side of the split. 'tiny' has one row group so one rank has no rows.
mkdir "$work/numbered"
SIRIUS_DISABLE=1 "$duck" -no-agent -batch -bail <<SQL
COPY (SELECT i % 11 AS k, 'first' AS s FROM range(8192) t(i))
  TO '$work/numbered/part-1.parquet' (FORMAT PARQUET, ROW_GROUP_SIZE 2048);
COPY (SELECT 1099511627776 + i % 127 AS k, 'tenth' AS s FROM range(8192) t(i))
  TO '$work/numbered/part-10.parquet' (FORMAT PARQUET, ROW_GROUP_SIZE 2048);
COPY (SELECT i % 13 AS k, 'second' AS s FROM range(8192) t(i))
  TO '$work/numbered/part-2.parquet' (FORMAT PARQUET, ROW_GROUP_SIZE 2048);
COPY (
  SELECT CASE WHEN i < 8192 THEN i % 7 ELSE 1099511627776 + i % 127 END AS k,
         CASE WHEN i < 8192 THEN 'xxxxx' ELSE lpad(i::VARCHAR, 5, '0') END AS s,
         CASE WHEN i < 8192 THEN lpad(i::VARCHAR, 64, 'x') ELSE 'pad' END AS split_padding
  FROM range(16384) t(i)
) TO '$work/shared.parquet' (FORMAT PARQUET, ROW_GROUP_SIZE 2048, COMPRESSION uncompressed);
COPY (SELECT 456::BIGINT AS k, 'tiny' AS s)
  TO '$work/tiny.parquet' (FORMAT PARQUET);
SQL

scan_sql() {
  printf "SELECT count(k), sum(k), sum(length(s)) FROM read_parquet('%s');\n" "$1"
}

paths=("$work/numbered/*.parquet" "$work/shared.parquet" "$work/tiny.parquet")
for path in "${paths[@]}"; do
  scan_sql "$path"
  scan_sql "$path"
  scan_sql "$path"
done | SIRIUS_DISABLE=1 "$duck" -no-agent -batch -bail -csv -noheader > "$work/expected.csv"

run_case() {
  local label=$1 ranks=$2 tier=$3 compress=$4
  local rank i name path peers="127.0.0.1:$port" status=0
  if ((ranks == 2)); then peers+=",127.0.0.1:$((port + 1))"; fi
  port=$((port + ranks))
  for ((rank = 0; rank < ranks; ++rank)); do
    {
      echo '.output /dev/null'
      cat <<SQL
LOAD '$ext';
SET enable_duckdb_fallback = false;
SET enable_compressed_materialization = true;
SET enable_dictionary_carrier = true;
SET pin_table_compression_min_batch_size_bytes = 0;
SET pin_table_compression_min_table_device_fraction = 0;
SET pin_table_compression_max_compressed_fraction = 1;
SET sirius_log_backend = 'duckdb';
CALL enable_logging(storage = 'memory');
SQL
      if ((ranks == 2 && rank == 0)); then
        # This preexisting whole-file pin must neither change the rank's plan
        # schema nor serve a byte-range scan of the same path.
        echo "CALL pin_table('$work/tiny.parquet', name => 'whole_tiny', tier => 'gpu', compression => false);"
      fi
      if ((ranks == 2 && devices[0] == devices[1])); then
        echo "SET sirius_exchange_host_staging = 'always';"
      fi
      cat <<SQL
SET sirius_exchange_peers = '$peers';
SET sirius_exchange_worker = $rank;
SQL
      for i in "${!paths[@]}"; do
        name="pin_${i}"
        path=${paths[$i]}
        for attempt in 1 2; do
          echo ".output /dev/null"
          echo "CALL pin_table('$path', name => '$name', tier => '$tier', cols => ['k', 's'], compression => $compress);"
          echo ".output stdout"
          scan_sql "$path"
        done
        echo ".output /dev/null"
        echo "CALL unpin_table('$name');"
        echo ".output stdout"
        scan_sql "$path"
      done
      echo ".output /dev/null"
      echo "SET gpu_execution = false;"
      for i in "${!paths[@]}"; do
        # Match the source location so QueryBegin's copy of this SQL cannot count as a hit.
        echo "SELECT CASE WHEN count(*) = 2 THEN true ELSE error('expected two cache hits for pin_$i') END
          FROM duckdb_logs WHERE type = 'Sirius' AND message LIKE
          '[sirius_scan_manager.cpp:%] [sirius_scan_manager] assigned pinned entry ''pin_$i'' to operator %';"
      done
      echo "SELECT CASE WHEN count(*) = 0 THEN true ELSE error('whole-file pin served a shard') END
        FROM duckdb_logs WHERE type = 'Sirius' AND message LIKE
        '[sirius_scan_manager.cpp:%] [sirius_scan_manager] assigned pinned entry ''whole_tiny'' to operator %';"
      if [[ $compress == true ]]; then
        echo "SELECT CASE WHEN count(*) > 0 THEN true ELSE error('expected compressed chunks') END
          FROM duckdb_logs WHERE type = 'Sirius' AND message LIKE '[pin_table.cpp:%]%'
            AND regexp_matches(message, ': [1-9][0-9]*/[0-9]+ chunk[(]s[)] compressed');"
      fi
    } > "$work/$label-$rank.sql"
    CUDA_VISIBLE_DEVICES=${devices[$rank]} timeout "${EXCHANGE_TIMEOUT:-120}" "$duck" -unsigned -no-agent -batch -bail \
      -csv -noheader < "$work/$label-$rank.sql" > "$work/$label-$rank.csv" \
      2> "$work/$label-$rank.err" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  pids=()
  if ((status != 0)); then
    cat "$work/$label-"*.err >&2
    return 1
  fi
  diff -u "$work/expected.csv" "$work/$label-0.csv"
  echo "$label passed"
}

run_case distributed-host-compressed 2 host true
run_case distributed-gpu-compressed 2 gpu true
run_case distributed-gpu-raw 2 gpu false
run_case single-rank-host-compressed 1 host true
