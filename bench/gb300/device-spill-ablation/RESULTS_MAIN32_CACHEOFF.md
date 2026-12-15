# SF10k 32 GB spilling ablation on latest main, DuckDB file cache off

Run on the GB300 on 2026-12-15 with Sirius main
`13470d33b90ec4f23063854fa9dd5f47139c513c` and extension SHA-256
`8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f`.
The pinned cuCascade commit was `672f02e97e0662d38258fc40380cf726248dd673`.
The input was `/mnt/datasets/tpch_parquet_sf10000`; the CPU governor was
`performance`. The [reproduction script](run_sf10k_32gb_main.sh) ran Q1–Q22
once per condition, in the order below, with a fresh process per query. It
used a 32 **decimal GB** Sirius GPU budget, 384 GiB host cap, saved GB300 cold
configuration, unpinned Parquet input, and Quent tracing. No `--profile`
override was passed. Every benchmark connection executed
`SET enable_external_file_cache = false;` before the timed query.

All **66/66** queries succeeded with GPU plans and usable Quent traces. The
runner exited 0 for all three conditions; none of the 66 logs reports DuckDB
fallback. The no-proactive condition recorded zero monitor requests, as
expected with `monitor_period: 0ms`. The two proactive conditions used the
10 ms monitor interval.

| Condition | Sum of 22 query times (s) | GPU→host (GiB) | Host→disk (GiB) | GPU→disk (GiB) | Total into disk (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| No proactive, no compression | 1,303.141 | 2,147.094 | 0 | 540.667 | 540.667 |
| Proactive, no compression | 665.032 | 3,254.340 | 399.019 | 0 | 399.019 |
| Proactive, with compression | 704.256 | 2,265.865 | 312.759 | 74.855 | 387.614 |

At this 32 GB budget, proactive spilling without compression reduced summed
query time by **49.0%** relative to no proactive spilling. With proactive
spilling held constant, enabling spill compression increased summed time by
**5.9%** while reducing total bytes placed in disk tier by **2.9%**. The largest
proactive gains without compression were Q13 (207.538 to 44.062 s) and Q18
(432.800 to 90.144 s); Q9 fell from 124.158 to 72.084 s.

Times are the sum of query execution times, not end-to-end wall time. The
movement counts are cumulative destination-representation bytes, not peak
occupancy or unique data volume. They should be read as directional traffic;
compressed and uncompressed destination bytes represent different encodings.
This is one iteration per query, so the time differences are observational.
The harness requested local file-cache eviction with `posix_fadvise(DONTNEED)`
before each run; a fully cold OS page cache is not guaranteed.

The exact [per-query CSV](results/main32-cacheoff-20261215/per-query.csv),
[totals CSV](results/main32-cacheoff-20261215/totals.csv), and
[run metadata](results/main32-cacheoff-20261215/metadata.json) are saved here.
Effective YAML, benchmark logs, and raw Quent traces remain on the GB300 at
`test_datasets/gb300-device-spill-ablation/main32-cacheoff-20261215/` in the
latest-main checkout. These results use a newer Sirius commit and a different
DuckDB cache setting from the [earlier ablation](RESULTS.md); compare the three
conditions within this run.
