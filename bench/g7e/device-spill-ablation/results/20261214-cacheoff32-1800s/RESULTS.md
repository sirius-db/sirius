# G7e SF10k 32 GiB — external file cache OFF, 1,800-second queries

December 14, 2026 (America/Chicago). One cold iteration per query and condition, in the order below. All three suites use the same clean built main `26b5caba3e2c96290fdc63d4cf40ac42572eaab8`, London g7e.8xlarge, direct same-region S3 SF10000 input and preserved baseline YAML family.

| Query | No proactive / no compression (s) | Proactive / no compression (s) | Proactive / compression (s) |
| --- | ---: | ---: | ---: |
| Q1 | 53.639248 | 52.929854 | 53.504615 |
| Q2 | 9.057369 | 9.087501 | 9.454854 |
| Q3 | 58.218725 | 57.644378 | 56.527002 |
| Q4 | 30.719494 | 31.744808 | 32.166571 |
| Q5 | 66.862064 | 70.268010 | 68.476357 |
| Q6 | 41.735437 | 41.844313 | 41.231451 |
| Q7 | 78.487995 | 80.135957 | 77.546669 |
| Q8 | 85.341453 | 90.162066 | 88.580007 |
| Q9 | >1800 | 310.913372 | 210.115887 |
| Q10 | 62.723384 | 64.810721 | 63.633096 |
| Q11 | 13.681243 | 13.856133 | 13.370898 |
| Q12 | 44.590039 | 45.732430 | 45.358407 |
| Q13 | 85.433497 | 180.600387 | 394.776280 |
| Q14 | 62.243978 | 71.121797 | 62.797163 |
| Q15 | 57.594959 | 59.453329 | 58.657992 |
| Q16 | 9.679130 | 10.681371 | 9.550835 |
| Q17 | 49.396963 | 49.265055 | 50.054400 |
| Q18 | 950.572994 | 977.013523 | 714.398744 |
| Q19 | 70.928510 | 70.785019 | 70.330655 |
| Q20 | 65.635491 | 66.618196 | 66.056722 |
| Q21 | 106.596396 | 150.260876 | 103.019891 |
| Q22 | 17.638187 | 18.600500 | 17.219322 |
| **Total or lower bound** | **>3820.776556** | **2523.529596** | **2306.827818** |

Every timeout is labeled **>1800 s**, retains a null measured runtime and contributes more than 1,800 seconds to its suite lower bound. A full-suite exact sum is available only when all 22 validate. The next query and condition still run after a query timeout.

| Condition | Validated | Timeouts | Successful-query subtotal (s) |
| --- | ---: | --- | ---: |
| No proactive / no compression | 21/22 | Q9 | 2020.776556 |
| Proactive / no compression | 22/22 | None | 2523.529596 |
| Proactive / compression | 22/22 | None | 2306.827818 |

For the 21 queries completed under all three conditions, the matched-query sums are No proactive / no compression: **2020.776556 s**; Proactive / no compression: **2212.616224 s**; Proactive / compression: **2096.711931 s**. Do not divide censored suite lower bounds to infer a speedup.

Compression reduced the exact 22-query total by **8.59%** versus proactive spilling without compression (2,523.529596 s to 2,306.827818 s). It was not faster for every query: Q9 improved from 310.913372 s to 210.115887 s and Q18 from 977.013523 s to 714.398744 s, while Q13 regressed from 180.600387 s to 394.776280 s.

## Cache policy and exact setup

DuckDB external file cache is **OFF from connection creation for every Sirius worker**, explicitly reasserted after startup SQL, and read back with `current_setting` before timing. Each successful row has a runtime cache-policy event and proof. Standalone DuckDB CPU experiments and CPU references retain external cache ON. Parquet metadata cache is unchanged.

All other optimization settings retain the saved baseline: GPU usage 34,359,738,368 bytes (32 GiB), GPU reservation 0.85, trigger/stop 0.8/0.6; host capacity 200 GiB with 400 initial pools; REST8, RA16, pipeline4, scan threads16, native cuCascade scan cache with idle eviction, 24 session threads, and no CPU fallback. The three [YAMLs and SQL settings](configs) differ only in proactive monitor period (0ms versus 10ms) and spill compression (off/off/on). Both GPU and host proactive monitors follow that period.

Each query starts a fresh Sirius process after a Linux page/dentry/inode cache clear. No warmup or `--profile` YAML override is used. Query timeout is **1,800 seconds**, distinct from startup/export and CPU answer checking. The record saves the actual applied timeout. Same-region S3 inventory, kTLS, local NVMe spill capacity 1 TiB, effective YAML, GPU interception, Quent profiles and independent CPU answers are verified. The pinned engine binary/harness are unchanged; a separately saved adapter enforces the cache policy.

The prior inactive spill directory was preserved by an atomic rename on the same NVMe device; no earlier file was deleted. The new empty `/opt/dlami/nvme/spill` directory was claimed with an owner marker and inode check. Only new owned `batch_*.cucascade` files are removed after each worker exits, outside timing, so timeouts do not exhaust the next query's disk budget. The [scratch preservation proof](scratch-preservation.json) and per-query cleanup counts are retained.

## Reproduction and historical comparison

Use [the ablation launcher](../../README.md) with `--cache-off-32gib-from /path/to/original-ablation-output`, the same pinned source/input/reference arguments, and a fresh `--output`. This mode selects exactly these three 32 GiB cases and enforces cache OFF, the 1,800-second timer and continuation after query timeouts. It stops on other protocol or answer failures. No 64 GiB or full-baseline-budget case runs.

Earlier [no-proactive](../20261213-q10-q22/RESULTS.md) and [proactive](../20261214-proactive32/RESULTS.md) measurements remain **cache ON with 600-second query limits**. The [historical per-query CSV](historical-cache-on-comparison.csv) labels both cache setting and timeout difference. An old `>600` result is not an `>1800` result, and missing old completions must not be treated as exact times or silently replaced. Earlier source capsules, timings, configs, logs and traces remain unchanged.

## Saved evidence

Raw archive `g7e8-sf10k-spill-ablation-cacheoff-32gib-1800s-20261214-results.tar.gz`: 411,829,718 bytes; SHA256 `7dbaaafd86570ff75102a1be9ca1733acd7920cb677592a38477f042afb6a871`. All 2431 payload hashes verified locally. The archive preserves all logs, exported answers, effective configs, Quent profiles, worker events, source capsule, cache/storage/kTLS evidence, timeout diagnostics and cleanup counts.

Validation includes 56 focused checks before launch (11 ablation, 16 guide, 20 shared, nine harness tests), file-level formatting/shell checks and offline auditing of all completed measurements, source/config/reference/data fingerprints, sums, actual cache-OFF events, actual 1,800-second timers and fresh-engine/cache-clearing proofs. The instance remains running.
