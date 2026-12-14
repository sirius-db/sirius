# DuckDB 2.0.0 M9gd instance comparison

Published December 14, 2026 (America/Chicago). The 8/16/48xlarge matrix was measured December 12; the 24xlarge reference is the separately preserved November 25 native/64 KiB cohort. Both iterations are saved; every numeric table entry sums Q1-Q22 from the indicated iteration, without selecting per-query minima.

| Scale | m9gd.8xlarge I1 / I2 (s) | m9gd.16xlarge I1 / I2 (s) | m9gd.24xlarge I1 / I2 (s) | m9gd.48xlarge I1 / I2 (s) |
| --- | ---: | ---: | ---: | ---: |
| SF100 | 54.176177 / 13.391006 | 35.348228 / 9.002692 | 33.992618 / 8.177413 | 27.058645 / 6.973621 |
| SF300 | 143.543077 / 34.683671 | 80.447395 / 20.324526 | 67.280689 / 16.110636 | 44.657066 / 12.988715 |
| SF1000 | 503.577583 / 148.165022 | 247.998883 / 65.960645 | 375.285785 / 50.114462 | 156.632589 / 37.958272 |
| SF3000 | Forfeited (OOM) | 1233.975132 / 572.670584 | 1241.309344 / 325.166412 | 801.584844 / 109.717020 |
| SF10000 | Skipped | 6651.908766 / 5533.289306 | 5496.954199 / 3788.048400 | 4848.843821 / 2149.857616 |

All runs read S3 Parquet from a bucket in the same North Virginia region as EC2. DuckDB external-file cache and Parquet-metadata cache are explicitly **ON**. The protocol is **Q1 Q1, close DuckDB, sync/drop Linux caches, Q2 Q2, ... Q22 Q22**, with a cache clear before Q1 and no reset or extra warmup within a pair. Timings measure execute only; setup, fetching/export, and cache inspection are excluded. Temporary data spills to verified local NVMe instance storage.

## Settings and provenance

| Instance | Threads | Measured memory limit |
| --- | ---: | --- |
| m9gd.8xlarge | 32 | 100.4 GiB |
| m9gd.16xlarge | 64 | 201.1 GiB |
| m9gd.24xlarge | 96 | 296.7 GiB; SF10000 Q12 only: 256 GiB |
| m9gd.48xlarge | 192 | 603.7 GiB |

All use ARM64 Amazon Linux, a 65,536-byte page kernel, DuckDB 2.0.0 core `d54cbbe3df17e8e5ce68312f483b4155836112aa`, and a Release native build (`NATIVE_ARCH=ON`, verified `-mcpu=native`). The 8/16/48xlarge hosts each built a fresh binary from the same pinned source; the module hash matches across these three hosts. Raw build proofs show the stock metadata-cache default as false; timed workers explicitly enable and verify both caches. See [settings.json](settings.json), per-cell proofs, and [exact executed scripts](executed-scripts.json).

The **24xlarge SF10000 result combines retries and changes Q12 to a 256 GiB memory limit**. All other queries use 296.7 GiB. This is not a uniform-memory successful suite, and the earlier cohort is labeled separately rather than represented as a fresh matrix run. Its original [results and complete provenance](../20261125-native64k/RESULTS.md) remain unchanged.

## Failures and incomplete scales

The 8xlarge SF3000 first OOM occurred on Q3 iteration 2. Additional Q5/Q7/Q8 iteration-2 OOMs occurred before the user requested the cutoff; Q9 was canceled when that instruction was applied. The entire SF3000 cell is forfeited, and SF10000 was never started. Its 12 validated partial measurements remain in the CSV, but no full-suite sums are assigned. The same failure policy was installed for the remaining 16/48xlarge runs: stop a failing scale, skip larger scales, preserve evidence, and do not retry with a lower memory limit. Both larger instances completed all five scales.

## Saved data and verification

- [Per-query timings](per-query.csv): both iterations, missing/skipped outcomes and explicit source cohorts; 804 validated measurements total.
- [Iteration sums](iteration-sums.csv): all 40 requested instance/scale/iteration outcomes, including null sums for forfeited/skipped cells and separately labeled partial sums.
- [Matrix validation](final-verification.json): 13 complete suites, one forfeited scale and one skipped scale; all 584 available new-matrix answers independently validated. The previous 24xlarge contributes 220 already validated measurements.
- Per-cell native build, answer-validation, cache, archive and failure proofs under `proofs/`; original source hashes in [manifest.json](manifest.json).

The full original matrix archive remains saved locally as `m9gd-matrix-native64k-20261212-saved-results.tar.gz`, 814,134,200 bytes, SHA256 `97fcb13397caad7bbc6a93872cb2dfa247c12f6312563b8df9fa27033a2f47d4`. The archive and all 536 original package file hashes were verified before this publication. It retains the complete logs, answers, kernel/build evidence, scripts and per-scale archives. No benchmark was rerun to assemble this publication.

This is a CPU DuckDB comparison; Sirius is not loaded. The hardware sizes use their own core counts and default memory limits, and the older 24xlarge SF10000 cohort has the Q12 exception above. These measurements do not isolate CPU count, memory size, or kernel-page-size effects independently.
