# G7e SF10k 64 GiB — external file cache OFF, 1,800-second queries

December 14, 2026 (America/Chicago). One cold iteration per query and condition, in the order below. All three suites use the same clean built main `26b5caba3e2c96290fdc63d4cf40ac42572eaab8`, London g7e.8xlarge, direct same-region S3 SF10000 input and preserved baseline YAML family.

| Query | No proactive / no compression (s) | Proactive / no compression (s) | Proactive / compression (s) |
| --- | ---: | ---: | ---: |
| Q1 | 54.232586 | 53.362322 | 54.557455 |
| Q2 | 9.236896 | 9.253111 | 9.346728 |
| Q3 | 54.230659 | 54.979240 | 53.797858 |
| Q4 | 30.646213 | 30.678301 | 30.656179 |
| Q5 | 63.815034 | 64.521867 | 64.507162 |
| Q6 | 41.437079 | 42.860676 | 42.124488 |
| Q7 | 73.606837 | 73.356358 | 73.484543 |
| Q8 | 85.960612 | 86.953511 | 86.479512 |
| Q9 | >1800 | 271.575751 | 460.961185 |
| Q10 | 62.364983 | 64.826428 | 61.740527 |
| Q11 | 13.590017 | 12.983452 | 13.759868 |
| Q12 | 45.113062 | 46.762679 | 46.531597 |
| Q13 | 227.512950 | 257.473482 | 308.610118 |
| Q14 | 58.415074 | 62.431055 | 57.377453 |
| Q15 | 54.833438 | 55.493700 | 55.263105 |
| Q16 | 8.344601 | 8.720917 | 8.887852 |
| Q17 | 49.272732 | 50.237514 | 50.372947 |
| Q18 | 871.368376 | 877.502884 | 646.263557 |
| Q19 | 71.261321 | 70.629700 | 71.464890 |
| Q20 | 64.673576 | 66.878703 | 65.247610 |
| Q21 | 95.787647 | 99.893984 | 98.168786 |
| Q22 | 16.951312 | 17.042364 | 16.688279 |
| **Total or lower bound** | **>3852.655005** | **2378.417999** | **2376.291699** |

Every timeout is labeled **>1800 s**, retains a null measured runtime and contributes more than 1,800 seconds to its suite lower bound. A full-suite exact sum is available only when all 22 validate. The next query and condition still run after a query timeout.

| Condition | Validated | Timeouts | Successful-query subtotal (s) |
| --- | ---: | --- | ---: |
| No proactive / no compression | 21/22 | Q9 | 2052.655005 |
| Proactive / no compression | 22/22 | None | 2378.417999 |
| Proactive / compression | 22/22 | None | 2376.291699 |

For the 21 queries completed under all three conditions, the matched-query sums are No proactive / no compression: **2052.655005 s**; Proactive / no compression: **2106.842248 s**; Proactive / compression: **1915.330514 s**. Do not divide censored suite lower bounds to infer a speedup.

## Cache policy and exact setup

DuckDB external file cache is **OFF from connection creation for every Sirius worker**, explicitly reasserted after startup SQL, and read back with `current_setting` before timing. Each successful row has a runtime cache-policy event and proof. Standalone DuckDB CPU experiments and CPU references retain external cache ON. Parquet metadata cache is unchanged.

All other optimization settings retain the saved baseline: GPU usage 68,719,476,736 bytes (64 GiB), GPU reservation 0.85, trigger/stop 0.8/0.6; host capacity 200 GiB with 400 initial pools; REST8, RA16, pipeline4, scan threads16, native cuCascade scan cache with idle eviction, 24 session threads, and no CPU fallback. The three [YAMLs and SQL settings](configs) differ only in proactive monitor period (0ms versus 10ms) and spill compression (off/off/on). Both GPU and host proactive monitors follow that period.

Each query starts a fresh Sirius process after a Linux page/dentry/inode cache clear. No warmup or `--profile` YAML override is used. Query timeout is **1,800 seconds**, distinct from startup/export and CPU answer checking. The record saves the actual applied timeout. Same-region S3 inventory, kTLS, local NVMe spill capacity 1 TiB, effective YAML, GPU interception, Quent profiles and independent CPU answers are verified. The pinned engine binary/harness are unchanged; a separately saved adapter enforces the cache policy.

The prior inactive spill directory was preserved by an atomic rename on the same NVMe device; no earlier file was deleted. The new empty `/opt/dlami/nvme/spill` directory was claimed with an owner marker and inode check. Only new owned `batch_*.cucascade` files are removed after each worker exits, outside timing, so timeouts do not exhaust the next query's disk budget. The [scratch preservation proof](scratch-preservation.json) and per-query cleanup counts are retained.

## Reproduction and 32 GiB comparison

Use [the ablation launcher](../../README.md) with `--cache-off-64gib-from /path/to/original-ablation-output`, the same pinned source/input/reference arguments, and a fresh `--output`. This mode selects exactly these three 64 GiB cases and enforces cache OFF, the 1,800-second timer and continuation after query timeouts. It stops on other protocol or answer failures. No 32 GiB or full-baseline-budget case runs.

The [previous 32 GiB results](../20261214-cacheoff32-1800s/RESULTS.md) use the same cache-OFF policy and 1,800-second query limits. The [budget comparison CSV](32gib-vs-64gib-per-query.csv) preserves each condition and query separately; timeout bounds are never treated as completed measurements. Earlier source capsules, timings, configs, logs and traces remain unchanged.

## Saved evidence

Raw archive `g7e8-sf10k-spill-ablation-cacheoff-64gib-1800s-20261214-results.tar.gz`: 398,737,459 bytes; SHA256 `54c49e69629cba7a36c6b79a2b6abe606411074d27edfca743de5b02c463a539`. All 2430 payload hashes verified locally. The archive preserves all logs, exported answers, effective configs, Quent profiles, worker events, source capsule, cache/storage/kTLS evidence, timeout diagnostics and cleanup counts.

Validation includes 28 focused checks before launch (12 ablation and 16 guide tests), file-level formatting/shell checks and offline auditing of all completed measurements, source/config/reference/data fingerprints, sums, actual cache-OFF events, actual 1,800-second timers and fresh-engine/cache-clearing proofs. The instance remains running.

## Interpretation

The complete proactive suites are essentially tied in this single-iteration run: compression changes the sum by **-2.126300 s (-0.0894%)**. Q9 takes **460.961185 s** with compression versus **271.575751 s** without; Q13 takes **308.610118 s** versus **257.473482 s**; Q18 improves to **646.263557 s** from **877.502884 s**. These opposing changes largely cancel. One measurement per query does not establish a consistent difference between the suite totals.

## Suite totals by GPU budget

| Condition | 32 GiB sum or lower bound (s) | 64 GiB sum or lower bound (s) |
| --- | ---: | ---: |
| No proactive / no compression | >3820.776556 | >3852.655005 |
| Proactive / no compression | 2523.529596 | 2378.417999 |
| Proactive / compression | 2306.827818 | 2376.291699 |
