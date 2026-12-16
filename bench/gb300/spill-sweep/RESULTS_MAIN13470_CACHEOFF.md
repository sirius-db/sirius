# GB300 host-memory spill sweep on Sirius main `13470d33`

Measured on the GB300 on 2026-12-16 with Sirius main
`13470d33b90ec4f23063854fa9dd5f47139c513c` and extension SHA-256
`8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f`.
The CPU governor was `performance`, DuckDB's external file cache was disabled,
and the datasets were the TPC-H Parquet files under `/mnt/datasets`. Each query
used a fresh Sirius process, one iteration, and the saved GB300 cold config
without a `--profile` override. Spill compression and Quent tracing were on.
Only the host capacity and proportional initial pool count changed. Values are
cumulative destination-representation GiB, not peak occupancy or unique data.

| Scale | Host cap (GiB) | Queries | Sum query time (s) | GPU→host (GiB) | Host→disk (GiB) | GPU→disk (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 32 | 22/22 | 60.176 | 24.817 | 20.285 | 0.094 |
| 1000 | 64 | 22/22 | 54.394 | 23.803 | 0 | 0 |
| 1000 | 128 | 22/22 | 50.615 | 24.381 | 0 | 0 |
| 1000 | 256 | 22/22 | 48.631 | 24.368 | 0 | 0 |
| 1000 | 450 | 22/22 | 48.547 | 24.363 | 0 | 0 |
| 3000 | 32 | 22/22 | 167.802 | 56.338 | 38.595 | 40.678 |
| 3000 | 64 | 22/22 | 155.540 | 112.583 | 46.247 | 6.743 |
| 3000 | 128 | 22/22 | 148.190 | 119.348 | 13.472 | 0 |
| 3000 | 256 | 22/22 | 143.378 | 116.594 | 0 | 0 |
| 3000 | 450 | 22/22 | 141.809 | 116.314 | 0 | 0 |

The exact [SF1000](results/main13470-cacheoff-20261216/sf1000/per-query.csv)
and [SF3000](results/main13470-cacheoff-20261216/sf3000/per-query.csv)
per-query timings and byte counts are saved alongside their totals CSVs.
SF10000 is still running and will be added after all five host limits validate.
The raw logs, effective YAML, and Quent traces remain in the measurement
checkout under `test_datasets/gb300-main13470-rerun-20261216/host/`.
