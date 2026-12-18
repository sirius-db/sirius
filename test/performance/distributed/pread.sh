#!/bin/bash
# 32 parallel direct reads of 2 GiB each from different lineitem files; prints the node's total rate.
# A read that fails (a missing file, a timeout) makes the rate 0, so the node does not pass the check.
n=$(hostname | grep -o '[0-9]*$'); base=$((10#$n * 500))
t0=$(date +%s.%N)
pids=()
for i in $(seq 0 31); do
  timeout 120 dd if=/scratch/nvidia/sirius_datasets/tpch_sf300000/lineitem/part.$((base + i * 3)).parquet of=/dev/null bs=16M count=128 iflag=direct 2> /dev/null &
  pids+=($!)
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=$((failed + 1)); done
t1=$(date +%s.%N)
if [ "$failed" -gt 0 ]; then
  echo "$(hostname) 64 GiB in $(echo "$t1 - $t0" | bc) s, $failed of 32 reads failed = 0 GB/s"
else
  echo "$(hostname) 64 GiB in $(echo "$t1 - $t0" | bc) s = $(echo "68.72 / ($t1 - $t0)" | bc -l | cut -c1-5) GB/s"
fi
