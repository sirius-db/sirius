#!/usr/bin/env bash
# One key-range split benchmark on a Slurm allocation: a gateway and one Sirius worker per GPU, as
# scripts/sirius_slurm.sbatch starts them, then every TPC-H query cold and warm with
# distributed_key_range_splits off and on, then the summary. Ends the job when done.
#   DATA=<tpch parquet dir> SF=<scale factor> OUT=<new run dir> \
#     sbatch -N<nodes> --ntasks-per-node=<GPUs per node> prototype/cluster/key_range.sbatch
# Optional: QUERIES="3 4 12 18 21" (default 1..22), CONFIG=<sirius.yaml> (default: the one
# below), LINK=<GB/s per worker for the transfer estimate> (default 65).
# Needs $HOME shared by the nodes, and the checkout, DATA and OUT at the same paths on every node.
#SBATCH --job-name=sirius-key-range
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --exclusive
set -euo pipefail
: "${DATA:?} ${SF:?} ${OUT:?}"
export PATH="$HOME/.pixi/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"
[ -f prototype/cluster/make_run_sql.sh ] || {
  echo "submit from the Sirius checkout" >&2
  exit 1
}
mkdir -p "$OUT/log"
git log -1 --oneline > "$OUT/env.txt"
echo "job $SLURM_JOB_ID: $SLURM_JOB_NUM_NODES nodes ($SLURM_JOB_NODELIST), $SLURM_NTASKS workers" >> "$OUT/env.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1 >> "$OUT/env.txt"

if [ -z "${CONFIG:-}" ]; then
  # docs/super-sirius/distributed-quickstart.md's config, tuned at SF10000 on GB200 nodes with four
  # workers each. host: about 0.6 x the node's RAM / its workers.
  CONFIG=$OUT/config.yaml
  cat > "$CONFIG" << EOF
sirius:
  memory:
    gpu:
      usage_limit_fraction: 0.8841
      downgrade_trigger_fraction: 0.9089
      downgrade_stop_fraction: 0.6786
    host: { capacity_bytes: 200Gi }
    disk: { disk_id: 0, capacity_bytes: 1000000000000, downgrade_root_dirs: "/tmp/sirius_spill_$USER" }
  executor:
    pipeline: { num_threads: 7 }
    task_creator: { num_threads: 1 }
    downgrade: { num_threads: 2 }
    scan_manager: { num_threads: 9, uring_n_reactors: 1, cache: { mode: none } }
  operator_params:
    scan_task_batch_size: 901Mi
    hash_partition_bytes: 1067Mi
    concat_batch_bytes: 2552Mi
    sort_sample_bytes: 201Mi
    max_build_hash_table_bytes: 6358Mi
    max_build_probe_resident_bytes: 16Gi
    max_sort_partition_memory_fraction: 0.4330
    mark_join_build_switch_ratio: 10.1054
    dynamic_filter_domain_coverage_threshold: 0.6257
    dynamic_filter_keep_threshold: 0.8144
EOF
fi
export SIRIUS_CONFIG_FILE=$CONFIG
export SIRIUS_CLUSTER=$SLURM_JOB_ID SIRIUS_GATEWAY_MIN_WORKERS=$SLURM_NTASKS
export SIRIUS_GATEWAY_JOIN_WAIT=600 SIRIUS_WORKER_LOG_ROOT=$OUT/log
state=$HOME/.sirius/gateways/$SIRIUS_CLUSTER
conf=$state/gateway.conf
rm -f "$conf"

prototype/cluster/make_run_sql.sh "$DATA" "$SF" "${QUERIES:-}" > "$OUT/run.sql"
pixi run python prototype/cluster/check_clustered.py "$DATA" | tee "$OUT/clustered.txt"

srun -N1 -n1 --gpus=0 --overlap pixi run scripts/sirius_gateway.sh --serve > "$OUT/gateway.out" 2>&1 &
gateway=$!
nodes=
trap 'kill "$gateway" $nodes 2> /dev/null || true; rm -rf "$state"' EXIT
until [ -s "$conf" ]; do
  kill -0 "$gateway" 2> /dev/null || {
    echo "the gateway exited before it wrote $conf: see $OUT/gateway.out" >&2
    exit 1
  }
  sleep 1
done
# shellcheck disable=SC2016 # SLURM_LOCALID expands in each task's shell
srun --kill-on-bad-exit=1 bash -c 'exec pixi run scripts/sirius_node.sh --gpus slurm \
  --quack-port $((9500 + SLURM_LOCALID)) --exchange-port $((27000 + SLURM_LOCALID))' \
  > "$OUT/nodes.out" 2>&1 &
nodes=$!

rc=0
pixi run scripts/sirius_client.sh --cluster "$SIRIUS_CLUSTER" -bail < "$OUT/run.sql" \
  > "$OUT/client.txt" 2>&1 || rc=$?
sleep 5 # the workers flush their logs every 3 s
[ $rc -eq 0 ] || echo "the client failed ($rc): see $OUT/client.txt" >&2
pixi run python prototype/cluster/summarize.py "$OUT/client.txt" "$OUT/log" --link "${LINK:-65}" \
  | tee "$OUT/summary.md"
exit $rc
