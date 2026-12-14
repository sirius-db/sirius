# GB300 SF10000 proactive spilling ablation

Measured on GB300 on 2026-12-14 with Sirius main
`26b5caba3e2c96290fdc63d4cf40ac42572eaab8` and extension SHA-256
`25a9c16319571926356c813bfbf145a3b2ed0d61c76771e83ee48f9e24389fa6`.
The input was `/mnt/datasets/tpch_parquet_sf10000`. The run used the saved GB300
device-memory sweep setup: cold, unpinned Parquet, one fresh Sirius process and
one iteration for each of Q1–Q22, 384 GiB host cap, and Quent telemetry. GPU
budgets are decimal GB. Both conditions had spill compression disabled. The
only difference between conditions was `executor.downgrade.monitor_period`:
`0ms` disables periodic threshold-triggered spilling, and `10ms` enables it.
Reactive allocation-pressure spilling remains available with `0ms`.

All **176/176** queries succeeded with GPU plans. Both runners exited 0. The
no-proactive condition recorded zero GPU and host monitor requests; the
proactive condition recorded monitor requests at all four budgets.

| GPU budget | No proactive time (s) | Proactive time (s) | Time change | No proactive GPU→host (GiB) | Proactive GPU→host (GiB) | No proactive into disk (GiB) | Proactive into disk (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 GB | 749.339 | 750.281 | +0.1% | 438.280 | 1,360.138 | 123.415 | 153.205 |
| 128 GB | 869.035 | 779.836 | −10.3% | 1,015.384 | 2,701.997 | 296.489 | 188.610 |
| 64 GB | 1,198.038 | 855.523 | −28.6% | 1,634.276 | 3,594.478 | 645.049 | 283.535 |
| 32 GB | 2,410.027 | 1,498.077 | −37.8% | 1,943.834 | 4,364.029 | 1,148.227 | 1,116.183 |

Time is the sum of 22 query runtimes, not end-to-end wall time. “Into disk” is
HOST→DISK plus direct GPU→DISK. In the no-proactive condition all recorded disk
movement was direct GPU→DISK; in the proactive condition most was HOST→DISK.
The cumulative transfer counts use destination representation bytes and are
not peak occupancy or unique data volume. The complete directional counts,
monitor request counts, and exact bytes are in the [totals CSV](results/totals.csv);
all 176 query results are in the [per-query CSV](results/per-query.csv).

The largest 32 GB changes were Q9 (416.022 s to 191.751 s) and Q18 (718.185 s
to 324.062 s). Proactive spilling did not improve every query; for example,
32 GB Q14 increased from 54.639 s to 67.553 s. These are single-iteration
measurements. The benchmark requests OS page-cache clearing, but a fully cold
cache is not guaranteed.

The effective YAML, query logs, and raw Quent traces remain on the GB300 at
`test_datasets/gb300-device-spill-ablation/run-20261214-clean/`. The
[reproduction script](run_sf10k.sh) runs both conditions in the same order as
this measurement: 256, 128, 64, then 32 GB.
