# GB300 GPU-memory spill sweep on Sirius main `13470d33`

Measured on the GB300 on 2026-12-16 with Sirius main
`13470d33b90ec4f23063854fa9dd5f47139c513c` and extension SHA-256
`8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f`.
The CPU governor was `performance` and DuckDB's external file cache was off.
Each query used a fresh Sirius process, one iteration, the saved GB300 cold
config without a `--profile` override, a 384 GiB host cap, a 10 ms proactive
downgrade monitor, and spill compression. GPU caps are decimal GB. Quent values
are cumulative destination-representation GiB, not peak occupancy or unique
data.

| Scale | GPU cap (GB) | Queries | Sum query time (s) | GPU→host (GiB) | Host→disk (GiB) | GPU→disk (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 32 | 22/22 | 49.765 | 72.672 | 0 | 0 |
| 1000 | 64 | 22/22 | 48.962 | 31.656 | 0 | 0 |
| 1000 | 128 | 22/22 | 48.547 | 31.826 | 0 | 0 |
| 1000 | 256 | 22/22 | 48.832 | 22.468 | 0 | 0 |
| 3000 | 32 | 22/22 | 157.687 | 382.323 | 0 | 0 |
| 3000 | 64 | 22/22 | 147.243 | 269.675 | 0 | 0 |
| 3000 | 128 | **21/22** | **137.442 (partial)** | **84.979 (partial)** | 0 | 0 |
| 3000 | 256 | 22/22 | 143.054 | 100.008 | 0 | 0 |
| 10000 | 32 | 22/22 | 704.256 | 2265.865 | 312.759 | 74.855 |
| 10000 | 64 | 22/22 | 559.656 | 1576.866 | 209.031 | 18.606 |
| 10000 | 128 | 22/22 | 516.852 | 1066.841 | 61.081 | 0 |
| 10000 | 256 | 22/22 | 500.447 | 545.048 | 41.066 | 0 |

SF1000 and SF3000 are new reruns; exact per-query timings and movement counts
are in [SF1000](results/main13470-cacheoff-20261216/sf1000/per-query.csv) and
[SF3000](results/main13470-cacheoff-20261216/sf3000/per-query.csv), with
exact-byte totals beside them. The SF10000 values reuse the
`proactive-compression` points from the
[2026-12-15 ablation](../device-spill-ablation/README.md), which
used the same engine, extension, caps, 384 GiB host setting, monitor interval,
compression, and external-cache setting. The SF10000 exact-byte totals are in
the ablation's `main32-cacheoff-20261215` and
`main64-128-256-cacheoff-20261215` results directories.

At SF3000/128 GB, Q18 failed twice when DuckDB converted its result to Python
rows, reporting invalid UTF-8. The isolated retry preserved the first attempt
as `q18.previous-*` in the measurement checkout. Both attempts used the same
configuration and binary. The partial time and movement totals exclude Q18 and
must not be compared to complete 22-query totals. All other SF1000 and SF3000
query runs passed the GPU-plan and Quent checks. Raw logs, effective YAML, and
Quent traces are under
`test_datasets/gb300-main13470-rerun-20261216/gpu/` in the measurement
checkout. The runner requested OS page-cache eviction but did not guarantee a
fully cold page cache.

## Fresh SF3000/128 GB full rerun

The [full-point rerun](retry_sf3000_128_main13470.sh) on 2026-12-16 used a
new output directory and the same source commit, extension, dataset, 128
decimal GB GPU cap, 384 GiB host cap, 10 ms monitor, spill compression, and
external-cache setting. Q1–Q17 and Q19–Q22 succeeded. Q18 failed again with
the same invalid UTF-8 error. The validation script exited 1, correctly
refusing to mark the point complete.

| Attempt | Successful queries | Sum query time (s) | GPU→host (GiB) | Host→disk (GiB) | GPU→disk (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original sweep | 21/22 | 137.442 (partial) | 84.979 (partial) | 0 | 0 |
| Fresh full rerun | 21/22 | 137.746 (partial) | 102.050 (partial) | 0 | 0 |

The new [per-query CSV](results/main13470-cacheoff-20261216/sf3000/gpu128-full-rerun-20261216/per-query.csv),
[exact-byte totals](results/main13470-cacheoff-20261216/sf3000/gpu128-full-rerun-20261216/totals.csv),
[runner log](results/main13470-cacheoff-20261216/sf3000/gpu128-full-rerun-20261216/run.log),
and [Q18 failure log](results/main13470-cacheoff-20261216/sf3000/gpu128-full-rerun-20261216/q18-runner.log)
are saved. Retrieving one result row at a time also failed before the first
row. A separate GPU-executed Parquet export completed, but 65 of its 100
`c_name` values contain invalid UTF-8; the
[output file](results/main13470-cacheoff-20261216/sf3000/gpu128-full-rerun-20261216/q18-invalid-output.parquet),
[diagnostic log](results/main13470-cacheoff-20261216/sf3000/gpu128-full-rerun-20261216/diagnostic-parquet-q18.log),
and [GPU plan log](results/main13470-cacheoff-20261216/sf3000/gpu128-full-rerun-20261216/diagnostic-parquet-sirius.log)
are preserved. That export has a different timed operation and provides no
substitute Q18 benchmark time. The 128 GB point remains incomplete on this
build because Q18's GPU output is invalid.
