#!/bin/bash
# TPC-H on distributed Sirius on one GB200 node: one rank per GPU, queries sent through the gateway.
# It checks the candidate nodes, plans the run, and runs the queries in one Slurm job per session, each with
# fresh ranks. A query's answer is written as a Parquet file, so its time has no printing of rows in it. Then it
# removes the spill files the jobs left.
# Run it on the Slurm head node from a copy of test/performance under $HOME: the head node does not mount
# /scratch (README.md). With LAUNCHER=local it runs everything on the machine it runs on instead, for a run
# inside a Slurm job that already holds the node (the sirius-ci nightly).
#
# Usage: DATA=<dataset folder> REF=<expected answers> run_tpch.sh <run name> <scale: sf10k | sf30k | sf100k> [queries] [runs per query]
#   DATA: the TPC-H Parquet dataset of that scale, one subfolder per table, on a file system the node mounts.
#   REF: the expected answers of that dataset, q01.parquet to q22.parquet; every answer is compared with them.
#   queries: "all" (default: the 22 queries in the sessions below), or sessions of your own separated by
#            ";", for example "9" (Q9 alone), "1,6,12" or "1-8;9;10-22".
#   runs per query: default 2 at sf10k and sf30k, 1 at sf100k.
# Settings: DATA, REF, CHECKOUT, SPILL_ROOT, OUT_ROOT, ANSWERS_ROOT, BRANCH, COMMIT, CACHE_ROOT, PIXI_HOME, PARTITION,
#   NET_DEVICE, IB_DEVICES, LAUNCHER in settings.sh.
# Env: CONFIG (Sirius yaml; default per scale), TIMEOUT (statement timeout in s), TIME_LIMIT (Slurm limit of one
#   session; default 00:30:00 at sf10k, 01:00:00 above), CAND (candidate nodes, comma separated; default: idle nodes
#   of PARTITION), CLEAN=0 to keep the spill files, KEEP_ANSWERS=1 to keep the answers that match,
#   SIRIUS_PRE_SQL (engine settings, as performance_test.py takes it).
# Result: $OUT_ROOT/<run name>/full/summary.md, csv/runtimes.csv, metadata.json and validation.csv. Progress: $OUT_ROOT/progress.txt.
# Exit: 0 the run passed; 1 it failed, plan or preflight refused it, or its spill files were not removed; 2 wrong
#   arguments or settings; 75 not started, no healthy idle node (try again later); 128 + n stopped by signal n.
# To stop a run, send SIGTERM (or SIGINT): the running Slurm job is cancelled and the spill files are removed,
#   which can take minutes. After SIGKILL of this script the session cancels its job within a minute; when its
#   session is killed too, the job cancels itself within 11 minutes.
export PATH=/cm/local/apps/slurm/current/bin:$PATH
[ -z "${SLURM_CONF:-}" ] && [ -f /cm/shared/apps/slurm/etc/slurm/slurm.conf ] &&
  export SLURM_CONF=/cm/shared/apps/slurm/etc/slurm/slurm.conf
KIT=${KIT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
. "$KIT/settings.sh"
die() { echo "run_tpch: $*" >&2; exit 2; }
[ $# -ge 2 ] || { sed -n 2,27p "${BASH_SOURCE[0]}"; exit 2; }
N=$1 SCALE=$2 QUERIES=${3:-all}
[ -n "$DATA" ] || die "set DATA to the dataset folder of the scale (settings.sh)"
[ -n "$REF" ] || die "set REF to the folder of the expected answers (settings.sh)"
[ -n "$CHECKOUT" ] || die "set CHECKOUT (settings.sh)"
[ -n "$SPILL_ROOT" ] || die "set SPILL_ROOT (settings.sh)"
case $LAUNCHER in slurm | local) ;; *) die "LAUNCHER: slurm or local" ;; esac
case $SCALE in
  sf10k)
    SF=10000 DEF_TIMEOUT=300 DEF_RUNS=2
    DEF_CONFIG=sf10k-sf30k.yaml ALL="1-8,10-22,9" DEF_LIMIT=00:30:00 ;;
  sf30k)
    SF=30000 DEF_TIMEOUT=600 DEF_RUNS=2
    DEF_CONFIG=sf10k-sf30k.yaml ALL="1-8,10-22,9" DEF_LIMIT=01:00:00 ;;
  sf100k)
    SF=100000 DEF_TIMEOUT=900 DEF_RUNS=1
    DEF_CONFIG=sf100k.yaml ALL="1,2,3,4,6,7,8,10;11,13,14,15,16,17,19,20,22;5,18,21;12;9" DEF_LIMIT=01:00:00 ;;
  *) die "scale: sf10k, sf30k or sf100k" ;;
esac
[ "$QUERIES" = all ] && QUERIES=$ALL
RUNS=${4:-$DEF_RUNS}
CONFIG=${CONFIG:-$KIT/configs/$DEF_CONFIG}
TIMEOUT=${TIMEOUT:-$DEF_TIMEOUT}
TIME_LIMIT=${TIME_LIMIT:-$DEF_LIMIT}
[ -r "$CONFIG" ] || die "config $CONFIG is not readable here"
OUT=$OUT_ROOT/$N
[ -e "$OUT" ] && die "$OUT exists: pick a new run name"
mkdir -p "$OUT_ROOT" || die "cannot create $OUT_ROOT"
PROG=$OUT_ROOT/progress.txt H=$OUT_ROOT/health-$N.txt LOG=$OUT_ROOT/$N.log
B="python3 $KIT/bench.py"
log() { echo "$(date -u +%m-%dT%H:%M) $*" | tee -a "$PROG"; }
count() { echo "$1" | tr , '\n' | grep -c .; }
idle_nodes() { sinfo -N -h -p "$PARTITION" -o "%N %T" | sort -u | awk '$2 == "idle" {print $1}'; }

check_here() {  # LAUNCHER=local: this machine is the node; its check goes into the log only
  NODE=$(hostname -s)
  { "$KIT/health.sh" "$DATA"; "$KIT/pread.sh" "$DATA"; } > "$H" 2>&1
}

pick_node() {  # sets NODE to a healthy idle node; waits up to 12 minutes for the load of just-freed nodes to fall
  local try idle cand n
  for try in $(seq 12); do
    idle=$(idle_nodes)
    if [ -n "$CAND" ]; then   # only the idle ones of the named candidates: a job never goes to a node that is not idle
      cand=$(for n in $(echo "$CAND" | tr , ' '); do echo "$idle" | grep -x "$n"; done | paste -sd,)
    else
      cand=$(echo "$idle" | head -3 | paste -sd,)
    fi
    n=$(count "$cand")
    if [ "$n" -ge 1 ]; then
      IB_DEVICES=$IB_DEVICES srun -I300 -p "$PARTITION" -w "$cand" -N"$n" -n"$n" -c 64 --gpus-per-task=4 --time=8 \
        bash -c "$(printf '%q/health.sh %q; %q/pread.sh %q' "$KIT" "$DATA" "$KIT" "$DATA")" > "$H" 2>&1
      # The fastest node that reads 64 GiB at 30 GB/s or more, has 4 GPUs without uncorrected ECC errors and a load under 2.
      NODE=$(grep "GiB in" "$H" | awk '$(NF-1) + 0 >= 30 {print $(NF-1), $1}' | sort -rn | awk '{print $2}' | while read -r node; do
        line=$(grep "^$node |" "$H")
        echo "$line" | grep -q "GPUs 4, uncorrected ECC 0," || continue
        l=$(echo "$line" | grep -o 'load [0-9.]*' | awk '{print $2}')
        awk -v l="$l" 'BEGIN { exit !(l < 2) }' && echo "$node"
      done | head -1)
      [ -n "$NODE" ] && return 0
    else
      NODE="no idle candidate: ${cand:-none}"
    fi
    sleep 60
  done
  return 1
}

clean() {  # removes the spill files the jobs left, through a short CPU step on the node once it is idle again; 1 if any are left
  local dir=$SPILL_ROOT/$N qd i out remove
  printf -v qd %q "$dir"
  remove="[ -d $qd ] || { echo none; exit 0; }
    n=\$(find $qd -type f -name 'batch_*.cucascade' | wc -l)
    find $qd -type f -name 'batch_*.cucascade' -print0 | xargs -0 -r -P 16 -n 2000 rm -f || exit 1
    [ -z \"\$(find $qd -type f -name 'batch_*.cucascade' -print -quit)\" ] || exit 1
    echo \$n"
  if [ "$LAUNCHER" != local ]; then
    for i in $(seq 20); do
      [ "$(sinfo -h -n "$NODE" -o %t)" = idle ] && break
      sleep 30
    done
    [ "$(sinfo -h -n "$NODE" -o %t)" = idle ] || { log "$N spill files NOT removed ($NODE is not idle): remove the files under $dir yourself"; return 1; }
  fi
  if [ "$LAUNCHER" = local ]; then
    out=$(bash -c "$remove" 2>&1)
  else
    out=$(srun -I300 -p "$PARTITION" -w "$NODE" -N1 -n1 --time=120 bash -c "$remove" 2>&1)
  fi || { log "$N spill files NOT removed ($(echo "$out" | tail -1 | cut -c1-200)): remove the files under $dir yourself"; return 1; }
  log "$N spill files left by the sessions (now removed): $(echo "$out" | tail -1)"
}

log "$N: TPC-H $SCALE, queries $QUERIES, 1 node, $RUNS run(s) per query, limit $TIME_LIMIT per session, config $(basename "$CONFIG"), checkout $CHECKOUT ${COMMIT:+at $COMMIT}"
if [ "$LAUNCHER" = local ]; then
  check_here
else
  pick_node || { log "$N NOT STARTED: no healthy idle node: ${NODE:-none} (node check: $H)"; exit 75; }
fi
log "$N node: $NODE ($(grep "^$NODE " "$H" | grep 'GiB in' | awk '{print $(NF-1)}') GB/s)"
$B plan --branch "$BRANCH" ${COMMIT:+--commit "$COMMIT"} --checkout "$CHECKOUT" \
  --data "$DATA" --expected "$REF" --sf "$SF" --setup-sql "$KIT/setup/footer_statistics.sql" \
  --config "$CONFIG" \
  --env SIRIUS_PRIORITY_DOWNSTREAM_FIRST=1 --env UCX_TLS=cuda_copy,cuda_ipc,tcp,self --env 'UCX_MODULES=^ib,rdmacm' \
  --env UCX_NET_DEVICES="$NET_DEVICE" --env UCX_RCACHE_ENABLE=n \
  ${PIXI_HOME:+--env PIXI_HOME="$PIXI_HOME"} \
  ${CACHE_ROOT:+--env PIXI_CACHE_DIR="$CACHE_ROOT/pixi" --env RATTLER_CACHE_DIR="$CACHE_ROOT/pixi"} \
  --node "$NODE" --launcher "$LAUNCHER" --partition "$PARTITION" --time-limit "$TIME_LIMIT" --statement-timeout "$TIMEOUT" \
  --spill-dir "$SPILL_ROOT/$N" --sessions "$QUERIES" --runs "$RUNS" $([ "${KEEP_ANSWERS:-0}" = 1 ] && echo --keep-answers) \
  --out "$OUT" ${ANSWERS_ROOT:+--answers-dir "$ANSWERS_ROOT/$N"} > "$LOG" 2>&1 || { log "$N plan failed: $(tail -2 "$LOG" | tr '\n' ' ' | cut -c1-300)"; exit 1; }
$B preflight --out "$OUT" >> "$LOG" 2>&1 || { log "$N preflight failed: $(tail -3 "$LOG" | tr '\n' ' ' | cut -c1-400)"; exit 1; }
[ -n "$PIXI_HOME" ] && export PIXI_HOME
# In the background, so that a signal reaches the trap at once; bench.py cancels the running job.
stop() {
  trap - TERM INT HUP
  log "$N STOPPED by SIG$1"
  kill -TERM "$full" 2> /dev/null # a background job ignores SIGINT
  wait "$full"
  [ "${CLEAN:-1}" = 1 ] && clean
  exit $((128 + $(kill -l "$1")))
}
$B full --out "$OUT" >> "$LOG" 2>&1 &
full=$!
trap 'stop TERM' TERM
trap 'stop INT' INT
trap 'stop HUP' HUP
wait "$full"
rc=$?
trap - TERM INT HUP
log "$N rc=$rc: $(grep -E '^\| (Q[0-9]+|\*\*Total\*\*) ' "$OUT/full/summary.md" 2> /dev/null | awk -F'|' '{gsub(/[ *]/, "", $2); gsub(/ /, "", $3); printf "%s=%s ", $2, $3}') $(grep -A6 '^## Problems' "$OUT/full/summary.md" 2> /dev/null | sed -n 2,6p | tr '\n' ' ' | cut -c1-500)"
if [ "${CLEAN:-1}" = 1 ] && ! clean && [ $rc -eq 0 ]; then
  rc=1 # the run passed, but the spill files it left would fill the disk of the next one
fi
log "$N DONE: $OUT/full/summary.md"
exit $rc
