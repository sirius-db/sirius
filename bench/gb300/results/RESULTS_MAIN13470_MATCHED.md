# GB300 memory-budget sweeps on Sirius main `13470d33`

These are the GB300 results measured with Sirius main
`13470d33b90ec4f23063854fa9dd5f47139c513c` and extension SHA-256
`8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f`.
The CPU governor was `performance`, DuckDB's external file cache was off,
and the input was the TPC-H Parquet data under `/mnt/datasets`. Each query
ran once in a fresh Sirius process. Times sum query execution only. Movement
columns are cumulative GiB at the destination tier, not peak occupancy or
unique data volume.

**SF3000 excludes Q18 at every budget in both tables.** Its rows therefore
compare the same 21 queries. SF1000 and SF10000 include all 22 queries. The
SF3000 GPU 128 GB row uses the fresh full-point rerun from 2026-12-16;
Q18 produced invalid GPU output on that run, so there is no valid 22-query
total for that point.

## Host-memory budget

This sweep changes the host capacity and proportional initial pool count.
The GPU limit remains the saved GB300 cold config's 0.95 usage fraction.
Spill compression and Quent tracing are enabled. See the
[host sweep report](../spill-sweep/RESULTS_MAIN13470_CACHEOFF.md) for the
original 22-query totals and per-query files.

| SF | Host cap (GiB) | Queries | Time (s) | GPU→host (GiB) | Host→disk (GiB) | GPU→disk (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 32 | 22 | 60.176 | 24.817 | 20.285 | 0.094 |
| 1000 | 64 | 22 | 54.394 | 23.803 | 0 | 0 |
| 1000 | 128 | 22 | 50.615 | 24.381 | 0 | 0 |
| 1000 | 256 | 22 | 48.631 | 24.368 | 0 | 0 |
| 1000 | 450 | 22 | 48.547 | 24.363 | 0 | 0 |
| 3000 | 32 | 21 | 161.286 | 43.761 | 26.018 | 40.678 |
| 3000 | 64 | 21 | 149.802 | 100.005 | 46.247 | 6.743 |
| 3000 | 128 | 21 | 143.133 | 106.771 | 13.472 | 0 |
| 3000 | 256 | 21 | 138.656 | 104.017 | 0 | 0 |
| 3000 | 450 | 21 | 137.007 | 103.737 | 0 | 0 |
| 10000 | 32 | 22 | 573.215 | 243.403 | 181.926 | 338.449 |
| 10000 | 64 | 22 | 542.397 | 389.279 | 262.675 | 148.650 |
| 10000 | 128 | 22 | 531.736 | 469.407 | 282.340 | 99.673 |
| 10000 | 256 | 22 | 510.567 | 566.324 | 136.379 | 0 |
| 10000 | 450 | 22 | 496.602 | 559.762 | 45.506 | 0 |

## GPU-memory budget

This sweep changes the GPU cap in **decimal GB** while keeping the host cap
at 384 GiB, the proactive downgrade monitor at 10 ms, and spill compression
enabled. SF10000 uses the saved `proactive-compression` points from the
matching-build ablation. See the [GPU sweep report](../device-spill-sweep/RESULTS_MAIN13470_CACHEOFF.md)
for the original 22-query totals where available and the SF3000 Q18 failure.

| SF | GPU cap (GB) | Queries | Time (s) | GPU→host (GiB) | Host→disk (GiB) | GPU→disk (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 32 | 22 | 49.765 | 72.672 | 0 | 0 |
| 1000 | 64 | 22 | 48.962 | 31.656 | 0 | 0 |
| 1000 | 128 | 22 | 48.547 | 31.826 | 0 | 0 |
| 1000 | 256 | 22 | 48.832 | 22.468 | 0 | 0 |
| 3000 | 32 | 21 | 146.376 | 282.435 | 0 | 0 |
| 3000 | 64 | 21 | 139.954 | 177.288 | 0 | 0 |
| 3000 | 128 | 21 | 137.746 | 102.050 | 0 | 0 |
| 3000 | 256 | 21 | 138.289 | 87.431 | 0 | 0 |
| 10000 | 32 | 22 | 704.256 | 2265.865 | 312.759 | 74.855 |
| 10000 | 64 | 22 | 559.656 | 1576.866 | 209.031 | 18.606 |
| 10000 | 128 | 22 | 516.852 | 1066.841 | 61.081 | 0 |
| 10000 | 256 | 22 | 500.447 | 545.048 | 41.066 | 0 |

The SF3000 128 GB rerun's [per-query CSV](../device-spill-sweep/results/main13470-cacheoff-20261216/sf3000/gpu128-full-rerun-20261216/per-query.csv)
records Q18 as failed. The other SF3000 GPU rows exclude Q18 from their
original per-query CSVs. For SF3000 host rows, Q18 was excluded from the
original host per-query CSVs. The [cold, hot, and host-pinned TPC-H profiles](RESULTS_MAIN13470_CACHEOFF.md)
on this same source commit are saved separately because they use different
cache and pinning protocols.
