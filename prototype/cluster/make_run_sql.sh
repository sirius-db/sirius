#!/usr/bin/env bash
# Writes the client script of a key-range split benchmark: views over <data>, then every query
# twice (cold, warm) with distributed_key_range_splits off, then the same with it on. After each
# query a gateway-only SELECT prints its label and its distributed query number, which
# summarize.py joins with the workers' exchange log lines.
#   make_run_sql.sh <data dir> <scale factor> [queries, default "1 2 ... 22"] > run.sql
set -euo pipefail
data=$1
sf=$2
queries=${3:-$(seq -s ' ' 1 22)}
here=$(cd "$(dirname "$0")" && pwd)
q=$here/../../test/performance/tpch_queries/orig
# A decimal literal, as in the original query: 1e-07 would be a DOUBLE.
frac=$(awk -v sf="$sf" 'BEGIN { s = sprintf("%.15f", 0.0001 / sf); sub(/0+$/, "", s); print s }')
printf '.mode csv\n.timer on\n'
for t in customer lineitem nation orders part partsupp region supplier; do
  echo "CREATE OR REPLACE VIEW $t AS FROM read_parquet('$data/$t/*.parquet');"
done
for arm in off on; do
  [ "$arm" = on ] && setting=true || setting=false
  echo "SET distributed_key_range_splits = $setting;"
  for n in $queries; do
    for run in 1 2; do
      sed "s/\* 0\.00001$/* $frac/" "$q/q$n.sql"
      echo "SELECT 'Q$n $arm run $run' AS label, max(last_query_id) AS k FROM sirius_gateway_status();"
    done
  done
done
# Retires the last query on the workers, which logs its exchange traffic.
echo "SELECT 1 AS done;"
echo "FROM sirius_gateway_status();"
