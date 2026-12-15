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

## Latest-main 32 GB cache-off repeat

The completed [results](RESULTS_MAIN32_CACHEOFF.md) and exact per-query data
are saved in this draft PR.

[`run_sf10k_32gb_main.sh`](run_sf10k_32gb_main.sh) runs three conditions at
32 decimal GB, in order: no proactive spilling/no spill compression, proactive
spilling/no spill compression, then proactive spilling/with spill compression.
It retains the 384 GiB host cap and the other saved GB300 cold settings. The
script sets `SIRIUS_PRE_SQL='SET enable_external_file_cache = false;'`, which
the benchmark harness executes on every fresh DuckDB connection before timing
the query. It records the Sirius commit, pinned submodules, extension hash,
Pixi version, CPU governor, and per-query Quent traces.

Point `RUNTIME_ROOT` at a built checkout of the Sirius main commit being tested.
The SF10k Parquet dataset must be at
`$RUNTIME_ROOT/test_datasets/tpch_parquet_sf10000`. Use a Pixi version accepted
by that checkout; set `PIXI_BIN` if it is not the `pixi` on `PATH`. For example:

```bash
RUNTIME_ROOT=/path/to/built/sirius PIXI_BIN=/path/to/pixi \
  bash bench/gb300/device-spill-ablation/run_sf10k_32gb_main.sh
```

Set `SWEEP_OUTPUT` to choose a persistent output directory. The script accepts
`--queries 1` for a small check, but the full experiment runs Q1–Q22 once per
condition. Each query uses a fresh process. As in the original sweep, no
`--profile` override is passed to the harness.

## Latest-main 64, 128, and 256 GB cache-off repeat

[`run_sf10k_64_128_256_main.sh`](run_sf10k_64_128_256_main.sh) extends the
latest-main 32 GB repeat to 64, 128, and 256 decimal GB, in that order. At
each budget it runs the same three conditions in order: no proactive spilling
and no compression; proactive spilling without compression; then proactive
spilling with compression. It uses the same built Sirius checkout, 384 GiB
host cap, GB300 cold settings, unpinned SF10k Parquet input, fresh process per
query, Q1–Q22, external file cache off, and Quent tracing. It records the
code, submodules, extension hash, CPU governor, and each condition’s logs.

```bash
RUNTIME_ROOT=/path/to/built/sirius PIXI_BIN=/path/to/pixi \
  bash bench/gb300/device-spill-ablation/run_sf10k_64_128_256_main.sh
```

Set `SWEEP_OUTPUT` to a persistent output directory. A repeated invocation
skips completed queries; pass `--retry-failed` to rerun failed ones. The completed [results](RESULTS_MAIN64_128_256_CACHEOFF.md) and exact per-query CSV are saved in this PR.
