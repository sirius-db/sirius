# SF10k 64–256 GB spilling ablation on Sirius main, DuckDB file cache off

Run on the GB300 on 2026-12-15 with Sirius main `13470d33b90ec4f23063854fa9dd5f47139c513c` and extension SHA-256 `8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f`. The pinned cuCascade commit was `672f02e97e0662d38258fc40380cf726248dd673`. The input was `/mnt/datasets/tpch_parquet_sf10000`; CPU governor was `performance`. The [reproduction script](run_sf10k_64_128_256_main.sh) ran Q1–Q22 once per condition, using a fresh process per query. It used 64, 128, then 256 **decimal GB** Sirius GPU budgets, 384 GiB host cap, saved GB300 cold configuration, unpinned Parquet input, and Quent tracing. No `--profile` override was passed. Every benchmark connection executed `SET enable_external_file_cache = false;` before timing.

All **198/198** queries succeeded with GPU plans and usable Quent traces. All nine runner invocations exited 0, all 198 logs confirm the external file cache setting, and no runner log reports DuckDB fallback. The no-proactive conditions recorded zero monitor requests, as expected with `monitor_period: 0ms`. The proactive conditions used the 10 ms monitor interval.

| GPU budget (GB) | Condition | Sum query time (s) | GPU→host (GiB) | Host→disk (GiB) | GPU→disk (GiB) | Total into disk (GiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | No proactive, no compression | 624.833 | 1,527.867 | 0.000 | 355.597 | 355.597 |
| 64 | Proactive, no compression | 548.644 | 2,528.203 | 300.567 | 6.359 | 306.926 |
| 64 | Proactive, with compression | 559.656 | 1,576.866 | 209.031 | 18.606 | 227.637 |
| 128 | No proactive, no compression | 524.953 | 1,157.944 | 0.000 | 25.258 | 25.258 |
| 128 | Proactive, no compression | 513.386 | 1,914.070 | 88.825 | 0.472 | 89.297 |
| 128 | Proactive, with compression | 516.852 | 1,066.841 | 61.081 | 0.000 | 61.081 |
| 256 | No proactive, no compression | 503.285 | 434.770 | 0.000 | 49.306 | 49.306 |
| 256 | Proactive, no compression | 511.014 | 1,063.588 | 109.365 | 0.000 | 109.365 |
| 256 | Proactive, with compression | 500.447 | 545.048 | 41.066 | 0.000 | 41.066 |

At 64 GB, proactive spilling without compression reduced summed query time by **12.2%** relative to no proactive spilling; at 128 GB the reduction was **2.2%**. At 256 GB it instead increased summed time by **1.5%**. With proactive spilling held constant, compression increased summed time by **2.0%** at 64 GB and **0.7%** at 128 GB, but reduced it by **2.1%** at 256 GB. Compression reduced bytes placed in disk tier by **25.8%**, **31.6%**, and **62.5%**, respectively. These are observations from one iteration per query, not estimates of repeat-run variability.

The no-proactive condition disables the periodic downgrade monitor, not allocation-pressure spill requests. Times are summed query execution times rather than wall-clock experiment time. Movement counts are cumulative destination-representation bytes, not peak occupancy or unique data volume. Compressed and uncompressed bytes use different encodings. The harness requested local file-cache eviction with `posix_fadvise(DONTNEED)` before each run; a fully cold OS page cache is not guaranteed.

The exact [per-query CSV](results/main64-128-256-cacheoff-20261215/per-query.csv), [totals CSV](results/main64-128-256-cacheoff-20261215/totals.csv), [run metadata](results/main64-128-256-cacheoff-20261215/metadata.json), and [run log](results/main64-128-256-cacheoff-20261215/run.log) are saved here. Effective YAML, benchmark logs, and raw Quent traces remain on the GB300 at `test_datasets/gb300-device-spill-ablation/main64-128-256-cacheoff-20261215/` in the latest-main checkout. The matching [32 GB run](RESULTS_MAIN32_CACHEOFF.md) used the same Sirius build and dataset; the 64–256 GB results here used the current PR runner, which applies the cache-off `SET` twice before timing, with the same final setting.
