#!/bin/bash
# Up to 64 GiB of direct reads from the dataset's lineitem files, 32 readers in parallel, each
# reading files until it has 2 GiB; prints the node's total rate. Each node starts at another file.
# A read that fails (a missing file, a timeout) makes the rate 0, so the node does not pass the check.
# Usage: pread.sh <dataset folder>
h=$(hostname)
mapfile -t files < <(ls -1 "$1"/lineitem/*.parquet 2> /dev/null)
n=${#files[@]}
[ "$n" -gt 0 ] || { echo "$h 0 GiB in 0 s, no Parquet files in $1/lineitem = 0 GB/s"; exit 0; }
num=$(echo "$h" | grep -o '[0-9]*$')
start=$((10#${num:-0} * 97 % n))
BS=$((16 << 20)) WANT=$((2 << 30))

reader() {  # files k, k+32, ... from the start, until 2 GiB; prints the bytes read
  local k=$1 got=0 f size blocks
  while [ "$got" -lt "$WANT" ] && [ "$k" -lt "$n" ]; do
    f=${files[$(((start + k) % n))]}
    size=$(stat -c %s "$f") || return 1
    blocks=$(((WANT - got + BS - 1) / BS))
    timeout 120 dd if="$f" of=/dev/null bs=16M count=$blocks iflag=direct 2> /dev/null || return 1
    got=$((got + (size < blocks * BS ? size : blocks * BS)))
    k=$((k + 32))
  done
  echo "$got"
}

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
t0=$(date +%s.%N)
pids=()
for i in $(seq 0 31); do
  reader "$i" > "$out/$i" &
  pids+=($!)
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=$((failed + 1)); done
t1=$(date +%s.%N)
bytes=$(cat "$out"/* | paste -sd+ | bc)
bytes=${bytes:-0}
gib=$(echo "$bytes / 2^30" | bc -l | cut -c1-5)
if [ "$failed" -gt 0 ]; then
  echo "$h $gib GiB in $(echo "$t1 - $t0" | bc) s, $failed of 32 readers failed = 0 GB/s"
else
  echo "$h $gib GiB in $(echo "$t1 - $t0" | bc) s = $(echo "$bytes / 10^9 / ($t1 - $t0)" | bc -l | cut -c1-5) GB/s"
fi
