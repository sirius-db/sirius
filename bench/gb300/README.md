# GB300 benchmarks

New Sirius runs must use **DuckDB external file cache OFF**; standalone DuckDB
runs keep it **ON**. See the [benchmark-wide policy](../README.md#external-file-cache-policy). Historical results retain their original cache settings.

Use the [shared replay entry point](../README.md) with this hardware's
[configs](configs/) and [selected results](results/README.md).

The [main `13470d33` result summary](results/RESULTS_MAIN13470_MATCHED.md)
combines the host- and GPU-memory sweeps with matched 21-query SF3000 totals
that exclude Q18. It links the cold, hot, and host-pinned TPC-H reruns on the
same build.

```bash
bash bench/gb300/replay.sh 1000 cold --dry-run
bash bench/gb300/replay.sh 1000 hot --dry-run
bash bench/gb300/replay.sh 1000 pinned --dry-run
```

GB300 replay requires CDMM (`driver`) mode. New cold runs start a fresh Sirius
process for every query iteration and clear both the local dataset-file OS
cache and Sirius cache before timing. They follow suite order, Q1(1) through
Q22(1), then Q1(2) through Q22(2). SF10000 cold applies its separate Q10 config
in that order without grouping Q10's iterations in one process.

Hot keeps one process for the suite and groups iterations by query; SF10000
hot runs Q10 separately with its own config. The selected historical cold
measurements reused one process and are unchanged: the new cold protocol is
not a rerun of those timings. The pinned protocol uses per-query host pinning inside one
session, with explicit compression plans only for `lineitem` and `orders`.
There is no successful selected SF10000 pinned run.

The existing GB300 material was moved from `bench/gb300-*` into this directory.
Configs, timing values, figures and measured source revisions are preserved.
Manifest repository paths and script paths now use the new layout; historical
on-machine paths and original hashes remain provenance.

Additional studies:

- [Host-cap spill sweep](spill-sweep/README.md)
- [GPU-cap spill sweep](device-spill-sweep/README.md)
- [Cumulative ablation](ablation/README.md)
- [Scale figures](scale-figures/README.md)
- [Concurrency and ablation figures](analysis-figures/README.md)
- [Spill figures](spill-figures/README.md)
- [Parquet, Simpatico and Vortex ingestion comparison](ingest-compare/README.md)

## Matching the SF10k spilling-ablation build

[`reproduce_main13470.sh`](reproduce_main13470.sh) reruns the host-memory sweep
(SF1000, SF3000, SF10000), then the GPU-memory sweep (SF1000 and SF3000 only),
then the cold, hot, and host-pinned TPC-H profiles (SF100 through SF10000;
SF10000 has no complete host-pinned result). The completed SF10000
proactive-spilling-with-compression GPU-budget points are already saved in
[`device-spill-ablation/`](device-spill-ablation/), so the campaign does not
repeat them. It requires the exact Sirius main commit `13470d33` and the
extension checksum from that study, sets DuckDB's external file cache off,
checks the performance governor, and saves per-query traces outside the PR.
It validates all 22 query results at every sweep point before advancing.
The SF3000 GPU sweep at 128 GB encountered a reproducible Q18 result-conversion
failure. Set `ONLY_TPCH=1` to resume the TPC-H profiles after inspecting such a
failed sweep; it bypasses the sweep loops and still checks the exact build and
machine state. The incomplete point is documented separately in the
[main-build GPU sweep](device-spill-sweep/RESULTS_MAIN13470_CACHEOFF.md).

Set `RUNTIME_ROOT` to the built Sirius checkout, `PIXI_BIN` to its matching
Pixi executable, and optionally `RUN_OUTPUT` to a persistent output directory.
The script can be restarted with the same `RUN_OUTPUT`: the sweep runners skip
completed queries and the TPC-H replay skips completed profiles.
