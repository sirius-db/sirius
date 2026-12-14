# G7e SF10k 32 GiB feasibility gate — December 13, 2026

**The first gate did not finish under the guide's 600-second per-query limit.** Q1–Q8 completed and passed independent CPU answers; Q9 timed out. The other eight budget/condition combinations were not run. There is no full SF10k sum and no completed ablation comparison.

| Query | Runtime (s) | Outcome |
| --- | ---: | --- |
| Q1 | 54.357237 | CPU/GPU/config/kTLS validated |
| Q2 | 9.118669 | CPU/GPU/config/kTLS validated |
| Q3 | 56.938685 | CPU/GPU/config/kTLS validated |
| Q4 | 30.916981 | CPU/GPU/config/kTLS validated |
| Q5 | 65.620545 | CPU/GPU/config/kTLS validated |
| Q6 | 41.541562 | CPU/GPU/config/kTLS validated |
| Q7 | 79.010527 | CPU/GPU/config/kTLS validated |
| Q8 | 86.543123 | CPU/GPU/config/kTLS validated |
| Q9 | — | Incomplete: 600 s timeout |
| **Q1–Q8 partial sum** | **424.047329** | **8/22 complete** |

## What happened in Q9

The native REST scanner logged **114 host pinned-staging allocation-error lines** and **65 GPU_SCAN task reschedules**. These are pool allocation failures (`fixed_size_host_memory_resource`), rather than evidence of a Linux OOM kill. The largest recorded per-task retry index was 1. The query subsequently continued satisfying on-demand downgrade reservations; the final native line at 04:54:12 UTC still reports `reservation satisfied`. There were zero proactive-monitor messages, matching `monitor_period: 0ms`.

The worker was terminated by the supervisor at the configured query timeout (exit -15, `timed_out: true`). The kernel journal records no OOM kill for that PID. A read-only snapshot about 330 seconds into Q9 showed about 1.85 TB free on the spill mount, so disk capacity was not exhausted at that snapshot. The timeout establishes incompletion within this benchmark limit, not that 32 GiB could never finish with more time. No longer-timeout retry was performed.

## Exact setup

- London `g7e.8xlarge`, Amazon Linux 2023, direct same-region SF10000 S3 input; kTLS verified for every worker.
- Clean main `26b5caba`, with the existing built engine in a separate checkout from the runner.
- The saved guide balanced cold YAML, changing only GPU `usage_limit_bytes: 34359738368` (32 GiB), downgrade `monitor_period: 0ms`, and `enable_spill_compression: false`. The [measured config](configs/gpu32GiB-no-proactive-no-compression.yaml) is preserved byte for byte.
- GPU reservation 0.85 and trigger/stop 0.8/0.6 retained; host capacity 200 GiB, 400 initial pools, host trigger/stop 0.9/0.8 retained.
- Pipeline 4, downgrade 2, scan threads 16, REST reactors 8, RA16; idle cuCascade cache, native scan backend, and the original 24-thread session setting.
- Spill uses verified local NVMe instance storage at `/opt/dlami/nvme/spill`, capacity 1 TiB.
- One fresh engine, Linux cache clear, and one timed execution per query, without warmup or the harness `--profile` override. Query setup and CPU answer checking are excluded from timing.

## Reproduction and saved data

The [reproducer](../../README.md) plans 32 GiB, 64 GiB, then the unchanged full-baseline GPU budget (usage fraction 0.85), with no-proactive/raw, proactive/raw, and proactive/compressed conditions at each budget. The first 32 GiB no-proactive/raw suite is mandatory; any failure stops the matrix. The regular guide runner and saved preset remain unchanged.

The snapshot preserves all nine planned case statuses, the eight completed timings, the failed Q9 attempt, the exact measured config, source/binary/data hashes, failure evidence and protocol validation. The raw archive retains full logs, answers, effective configs, kTLS/storage/cache/process journals, eight complete Quent profiles and the partial Q9 trace.

Raw archive: `g7e8-sf10k-spill-ablation-20261213-results.tar.gz`, 6,924,879 bytes, SHA256 `4b969657d56417f642cc8750c7378304fc5cdab6607fcf45d9aab7b345e10e5d`. All 388 payload hashes were verified after download. The archive is retained locally, rather than committed as raw telemetry.

Validation: 5 gate/config tests and 16 existing guide tests passed, along with file-level pre-commit checks. Offline result auditing verified all eight completed answers/proofs, timing sums, binary/source/reference fingerprints, immutable YAMLs, fresh-process/cache-clearing evidence, local NVMe and kTLS. No completed query was repeated and no per-query minimum was selected. The instance was left running.
