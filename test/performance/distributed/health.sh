#!/bin/bash
# Light node health check: no heavy I/O, safe to run beside a job.
# Usage: health.sh <dataset folder>; IB_DEVICES names the InfiniBand devices to report.
data=$1
h=$(hostname)
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader 2> /dev/null | wc -l)
ecc=$(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader 2> /dev/null | paste -sd+ | bc 2> /dev/null)
temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2> /dev/null | sort -n | tail -1)
fab=$(nvidia-smi -q 2> /dev/null | grep -A3 "Fabric" | grep -E "State|Status" | awk -F: '{print $2}' | sort | uniq -c | tr -s ' \n' ' ')
mem=$(free -g | awk '/^Mem/ {print $7 " of " $2 " GiB available"}')
load=$(cut -d' ' -f1 /proc/loadavg)
rails=""
for d in ${IB_DEVICES:-mlx5_0 mlx5_1 mlx5_4 mlx5_5}; do
  st=$(cut -d: -f2 /sys/class/infiniband/$d/ports/1/state 2> /dev/null | tr -d ' ')
  rt=$(cut -d' ' -f1 /sys/class/infiniband/$d/ports/1/rate 2> /dev/null)
  rails="$rails $d=$st/$rt"
done
nvfs=$(lsmod | grep -c '^nvidia_fs')
dataset=$(timeout 10 ls -d "$data/lineitem" > /dev/null 2>&1 && echo ok || echo MISSING)
root=$(df -h / | awk 'NR==2 {print $5}'); tmp=$(df -h /tmp | awk 'NR==2 {print $4}')
stray=$(pgrep -u $USER -c -f "duckdb" 2> /dev/null)
echo "$h | GPUs $gpus, uncorrected ECC ${ecc:-?}, max ${temp} C | fabric:$fab| $mem, load $load | rails:$rails | nvidia_fs $nvfs | dataset $dataset | / used $root, /tmp free $tmp | my duckdb processes $stray"
