#!/bin/bash
# 32 parallel direct reads of 2 GiB each from different lineitem files; prints the node's total rate.
n=$(hostname | grep -o '[0-9]*$'); base=$((10#$n * 500))
t0=$(date +%s.%N)
for i in $(seq 0 31); do
  timeout 120 dd if=/scratch/nvidia/sirius_datasets/tpch_sf300000/lineitem/part.$((base + i * 3)).parquet of=/dev/null bs=16M count=128 iflag=direct 2> /dev/null &
done
wait
t1=$(date +%s.%N)
echo "$(hostname) 64 GiB in $(echo "$t1 - $t0" | bc) s = $(echo "68.72 / ($t1 - $t0)" | bc -l | cut -c1-5) GB/s"
