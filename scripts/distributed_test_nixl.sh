#!/usr/bin/env bash
# Runs the exchange's one-worker-per-process NIXL test: N workers on this host, worker i on GPU i, or on
# the i-th GPU of GPUS (e.g. GPUS=0,2). TEST picks the Catch2 tag (default [nixl_multiprocess]).
#   scripts/distributed_test_nixl.sh [workers=2] [base port=27000]
set -euo pipefail
workers=${1:-2}
port=${2:-27000}
here=$(cd "$(dirname "$0")" && pwd)
source "$here/launcher_env.sh"
test_bin="$here/../build/release/test/cpp/sirius_unittest"

peers=""
for ((i = 0; i < workers; i++)); do peers+="${peers:+,}127.0.0.1:$((port + i))"; done

IFS=, read -r -a gpus <<< "${GPUS:-$(seq -s, 0 $((workers - 1)))}"
if ((${#gpus[@]} < workers)); then echo "GPUS lists ${#gpus[@]} GPUs for $workers workers" >&2; exit 2; fi
# A crashed worker leaves its receive mirror in /dev/shm: remove those whose process is gone and
# whose lock is free (see remove_dead_mirrors in sirius_worker.sh).
for f in /dev/shm/sirius-exchange-*; do
  [[ -f $f ]] || continue
  pid=${f#/dev/shm/sirius-exchange-}
  [[ -d /proc/${pid%%-*} ]] && continue
  (exec 9< "$f" && flock -n 9 && [[ $f -ef /dev/fd/9 ]] && rm -f "$f") 2> /dev/null || true
done

pids=()
# Interrupted: stop the workers too (timeout passes TERM on to each).
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
for ((i = 0; i < workers; i++)); do
  CUDA_VISIBLE_DEVICES=${gpus[$i]} SIRIUS_EXCHANGE_WORKER=$i SIRIUS_EXCHANGE_PEERS=$peers \
    timeout -s KILL 300 "$test_bin" "${TEST:-[nixl_multiprocess]}" > "/tmp/distributed_nixl_worker_$i.log" 2>&1 &
  pids+=($!)
done
status=0
for ((i = 0; i < workers; i++)); do
  if wait "${pids[$i]}"; then echo "worker $i: passed"; else status=1; echo "worker $i: FAILED (/tmp/distributed_nixl_worker_$i.log)"; fi
done
exit $status
