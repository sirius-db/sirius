# GB300 SF10000 GPU-budget spilling ablation

New Sirius runs must use **DuckDB external file cache OFF**; standalone DuckDB
runs keep it **ON**. See the [benchmark-wide policy](../../README.md#external-file-cache-policy). Historical results retain their original cache settings.

This study repeats the [device-memory sweep](../device-spill-sweep/README.md)
with spill compression disabled in both conditions. The only difference between
conditions is the downgrade monitor: `monitor_period: 0ms` disables periodic,
threshold-triggered spilling, while `monitor_period: 10ms` enables the original
proactive policy. Allocation-pressure spill requests remain available in the
no-proactive condition. The 10ms condition retains the original GPU
`downgrade_trigger_fraction: 0.8` and `downgrade_stop_fraction: 0.6`; host
trigger/stop remain 0.9/0.8 in both conditions.

The script runs SF10000 Q1–Q22 once per condition and GPU budget, using one
fresh process per query. It runs **256, 128, 64, then 32 decimal GB**, first
without proactive spilling and then with it. Both conditions retain the saved
GB300 cold configuration, 384 GiB host cap with 192 initial pools, unpinned
Parquet input, native scan backend, cuCascade I/O cache with idle eviction,
RA8, and Quent traces. No `--profile` override is used.

From the repository root, after building Sirius and making the SF10000 Parquet
dataset available at `test_datasets/tpch_parquet_sf10000`:

```bash
tmux new-session -d -s gb300-sf10k-device-ablation \
  'bash bench/gb300/device-spill-ablation/run_sf10k.sh'
```

Set `SWEEP_OUTPUT` to reuse a particular output directory after interruption.
The script writes a top-level `run.log`, separate `no-proactive/` and
`proactive/` progress logs and exit codes, and effective YAML, commands,
benchmark logs, Quent traces, and `result.json` for each query. Each condition
gets `host384Gi/sf10000/per-query.csv` and `totals.csv`; completed queries are
skipped when resumed, and `--retry-failed` reruns failures. `--queries` is
available for a small smoke run. The runner checks that each successful query
used a GPU plan and that `monitor_period: 0ms` produced no monitor requests.

The GPU budgets are Sirius-managed *decimal GB*, matching the original sweep.
They do not cap every device allocation reported by NVIDIA tools. Tier-movement
counts are cumulative DataBatch destination bytes, not peak occupancy. Compare
successful-query counts before comparing aggregate runtimes. The benchmark
requests OS page-cache clearing, but a fully cold cache is not guaranteed.

The completed 2026-12-14 run, comparison, and exact per-query data are in
[RESULTS.md](RESULTS.md).
