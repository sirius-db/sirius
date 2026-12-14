# G7e SF10k all-GPU baseline budget: comparison with 32 and 64 GiB

December 14, 2026 (America/Chicago). One cold iteration per query and condition on the same clean main `26b5caba3e2c96290fdc63d4cf40ac42572eaab8`, London g7e.8xlarge and direct same-region S3 SF10000 dataset.

**All** retains the saved baseline `usage_limit_fraction: 0.85`, with no 32/64 GiB `usage_limit_bytes` cap. GPU reservation remains 0.85. It does not change the baseline usage fraction to 1.0.

## Suite outcomes and totals (seconds)

| Condition | 32 GiB | 64 GiB | All (0.85 fraction) |
| --- | ---: | ---: | ---: |
| No proactive / no compression | **>3820.776556** | **>3852.655005** | **OOM** |
| Proactive / no compression | **2523.529596** | **2378.417999** | **2245.343096** |
| Proactive / compression | **2306.827818** | **2376.291699** | **2171.520539** |

An **OOM** is an engine retry-exhaustion failure, not a timeout; its measured runtime and full-suite total are null. Validated-query subtotals are listed separately below. A `>` value is a lower bound: the validated-query subtotal plus 1,800 seconds per timed-out query. Timed-out queries retain null measured runtimes, are displayed as **>1800**, and are followed by the next query and condition. Do not treat bounds as exact suite times or divide them to infer an exact speedup.

## All-budget query timings (seconds)

| Query | No proactive / no compression | Proactive / no compression | Proactive / compression |
| --- | ---: | ---: | ---: |
| Q1 | 55.224395 | 54.168808 | 53.617980 |
| Q2 | 9.325454 | 9.368133 | 9.791313 |
| Q3 | 53.899108 | 55.380051 | 53.201924 |
| Q4 | 31.380641 | 30.980984 | 31.082543 |
| Q5 | 63.118760 | 63.940768 | 65.293502 |
| Q6 | 40.956247 | 44.571943 | 41.788990 |
| Q7 | 72.855676 | 72.901550 | 76.163041 |
| Q8 | 85.958738 | 86.407212 | 87.147645 |
| Q9 | OOM | 237.631411 | 309.464772 |
| Q10 | 62.280793 | 62.098537 | 61.799286 |
| Q11 | 14.058555 | 13.379670 | 15.474227 |
| Q12 | 46.265710 | 45.770677 | 45.274160 |
| Q13 | 68.525868 | 167.477501 | 264.861337 |
| Q14 | 56.408658 | 60.342421 | 59.350501 |
| Q15 | 55.918440 | 55.204701 | 55.702888 |
| Q16 | 9.119220 | 8.965529 | 8.920548 |
| Q17 | 49.756147 | 49.540368 | 50.857574 |
| Q18 | 803.027021 | 871.846386 | 631.342056 |
| Q19 | 70.764296 | 71.168001 | 70.784121 |
| Q20 | 65.447892 | 65.870239 | 66.863833 |
| Q21 | 93.993347 | 97.199661 | 94.688298 |
| Q22 | 17.043673 | 21.128545 | 18.050000 |
| **Full-suite outcome / total** | **OOM** | **2245.343096** | **2171.520539** |

| All-budget condition | Validated | Failed queries | Validated-query subtotal (s) |
| --- | ---: | --- | ---: |
| No proactive / no compression | 21/22 | Q9 OOM | 1825.328639 |
| Proactive / no compression | 22/22 | None | 2245.343096 |
| Proactive / compression | 22/22 | None | 2171.520539 |

The [per-query budget comparison CSV](budget-comparison-per-query.csv) compares every condition/query across 32, 64 and all budgets. The prior [32 GiB](../20261214-cacheoff32-1800s/RESULTS.md) and [64 GiB](../20261214-cacheoff64-1800s/RESULTS.md) snapshots are unchanged. Every compared run uses external file cache OFF and the same 1,800-second timer; older cache-ON runs are excluded.

## Matched completed queries across budgets

| Condition | Query count | 32 GiB sum (s) | 64 GiB sum (s) | All sum (s) |
| --- | ---: | ---: | ---: | ---: |
| No proactive / no compression | 21 | 2020.776556 | 2052.655005 | 1825.328639 |
| Proactive / no compression | 22 | 2523.529596 | 2378.417999 | 2245.343096 |
| Proactive / compression | 22 | 2306.827818 | 2376.291699 | 2171.520539 |

The comparison summary records the exact matched query lists. These subtotals exclude any query that failed or timed out under any compared budget. They are full-suite sums only when the count is 22. One measurement per query does not establish a statistically reliable performance difference.

## Exact setup and reproduction

External file cache is OFF from DuckDB connection creation, reasserted after startup SQL and read back before timing in every worker. Metadata-cache settings are unchanged; standalone DuckDB CPU runs/references keep external file cache ON. Every measurement starts a new Sirius process after a Linux page/dentry/inode cache clear; there is no warmup or `--profile` YAML rewrite. No CPU fallback is allowed.

The [three YAML and SQL snapshots](configs) preserve the baseline host 200 GiB / 400 pools, REST8, RA16, pipeline4, scan threads16, native backend, cuCascade idle eviction, 24 session threads and local NVMe spill capacity 1 TiB. Only proactive monitor period (0ms versus 10ms) and spill compression (off/off/on) differ between conditions. Both GPU and host proactive monitors follow this period; allocation-pressure spilling remains available when proactive monitoring is disabled. Compared with each matching 32/64 GiB YAML, only the GPU usage budget differs.

Use [the ablation launcher](../../README.md) with `--cache-off-all-from /path/to/original-ablation-output` and the pinned source/input/CPU-reference arguments. After the observed first-case Q9 failure, add `--continue-after-all-q9-from /path/to/failed-all-output` and choose a second fresh output directory. Prepare a fresh empty owned spill directory on verified EC2 NVMe instance storage; prior spill directories are preserved. The runner removes only its new owned `batch_*.cucascade` files after each worker exits, outside timing, checking directory inode and owner marker. It stops on non-timeout setup, answer or protocol failures. No 32/64 GiB cases are rerun.

The initial campaign preserved Q1–Q8 successes and stopped when Q9 exhausted 100 engine OOM retries after 749.134804 seconds. Its nine attempts remain in an immutable original archive. The continuation verifies that failure and source/config/data fingerprints, then runs only Q10–Q22 of the first condition and all 22 queries of each proactive condition: 57 new attempts. No query is measured twice. Known terminal engine OOMs are labeled OOM and do not receive an 1,800-second bound; timeout handling remains unchanged. Setup, answer and other protocol failures still stop the runner.

Same-region bucket/object inventory, generation manifest, kTLS connections, local-NVMe model/free capacity, effective YAML, GPU interception, Quent and independent CPU answers are audited. The source commit, binary/harness, baseline, inputs and references are fingerprinted before and after the campaign.

## Saved evidence

The initial raw archive `g7e8-sf10k-spill-ablation-cacheoff-all-1800s-20261214-results.tar.gz` has **16,071,493 bytes**, SHA256 `3df306865953c1a1b4aaf381c2b2f64bed4b25b42739f4c9d0e926e3682eb217`, with **374 payload hashes** verified locally. The continuation archive `g7e8-sf10k-spill-ablation-cacheoff-all-after-q9-1800s-20261214-results.tar.gz` has **387,167,245 bytes**, SHA256 `78953ccce24fe49938107b44de932ffe72227d7b6c76390cdbce9e5f9c4eb573`, with **2107 payload hashes** verified. Together they preserve all logs, exported answers, source/effective configs, Quent profiles, worker journals, cache/storage/kTLS proofs, source capsules and failure diagnostics. Both source receipts and the derived comparison manifest are saved here.

Sixteen ablation tests, sixteen guide tests and file-scoped repository checks pass. All completed answers and runtime cache/timeout/config/process/storage/kTLS/Quent proofs are audited. The instance remains running.

## Compression with proactive spilling enabled

| GPU budget | Compression ON minus OFF (s) | Change |
| --- | ---: | ---: |
| 32 GiB | -216.701778 | -8.5872% |
| 64 GiB | -2.126300 | -0.0894% |
| All (0.85 fraction) | -73.822557 | -3.2878% |
