# G7e SF10k 32 GiB proactive spilling — December 14, 2026

Comparison of the first two experiments: **spill compression off in both**, with the proactive downgrade monitor off versus on. One cold iteration per query on the same clean main `26b5caba3e2c96290fdc63d4cf40ac42572eaab8`, London g7e.8xlarge and verified same-region S3 SF10000 input.

| Query | No proactive spilling (s) | Proactive spilling (s) |
| --- | ---: | ---: |
| Q1 | 54.357237 | 53.269518 |
| Q2 | 9.118669 | 8.967339 |
| Q3 | 56.938685 | 56.617219 |
| Q4 | 30.916981 | 31.627750 |
| Q5 | 65.620545 | 68.619071 |
| Q6 | 41.541562 | 41.932958 |
| Q7 | 79.010527 | 80.710037 |
| Q8 | 86.543123 | 89.142264 |
| Q9 | >600 | 414.494254 |
| Q10 | 61.830464 | 64.055240 |
| Q11 | 13.329274 | 13.423739 |
| Q12 | 45.132374 | 44.906590 |
| Q13 | 84.901344 | 169.991546 |
| Q14 | 63.978734 | 71.540934 |
| Q15 | 59.103417 | 58.178839 |
| Q16 | 10.115066 | 10.316529 |
| Q17 | 49.347545 | 49.564766 |
| Q18 | >600 | >600 |
| Q19 | 70.271757 | 69.828134 |
| Q20 | 66.211659 | 65.379793 |
| Q21 | 105.129058 | 185.128168 |
| Q22 | 16.519329 | 15.985072 |
| **Total lower bound** | **>2269.917350** | **>2263.679760** |

Q9 completed in **414.494254 s** with proactive spilling, versus **>600 s** without it. Q18 timed out in both. The two suite totals are lower bounds and do not establish an overall speedup. Across the same **20 completed queries**, the sums are **1069.917350 s** without proactive spilling and **1249.185506 s** with it (**16.76% longer**). Notable regressions are Q13 and Q21.

The no-proactive successful-query subtotal is **1,069.917350 s** (20/22 validated); the proactive successful-query subtotal is **1,663.679760 s** (21/22 validated). Timeouts are reported as `>600`, contribute more than 600 seconds each to the reported total lower bound, and retain null measured runtimes. The original baseline is unchanged.

## Stop request and preserved partial run

The compression-on suite was stopped at the user's request during Q3 startup. Q1 and Q2 had completed and validated, totaling **61.744647 s**. Their partial measurements and traces are preserved but excluded from this two-condition comparison. Q3 is marked interrupted, rather than timed out. No later query ran. The instance remains running; it was not stopped or terminated.

## Exact configuration and reproduction

The proactive/raw YAML is byte-identical to the saved 32 GiB no-proactive/raw YAML except `executor.downgrade.monitor_period: 10ms` replacing `0ms`. This enables both GPU and host periodic monitors; native logs show their requests. Spill compression remains off. The compression-on config additionally changes only `enable_spill_compression: true`. Both [configs](configs) are saved.

GPU usage is 34,359,738,368 bytes (32 GiB), reservation 0.85 and trigger/stop 0.8/0.6. Host memory stays 200 GiB, 400 initial pools; REST8, RA16, pipeline4, scan threads16, idle cuCascade cache, native backend, 24 session threads and CPU fallback disabled. A fresh engine and Linux page/dentry/inode cache clear precede every query. There is no warmup or harness `--profile` YAML override. kTLS, local NVMe spill capacity 1 TiB at `/opt/dlami/nvme/spill`, Quent capture, immutable YAML and independent CPU answers are checked per completed worker.

The [reproducer](../../README.md) selects the two proactive 32 GiB cases with `--proactive-32gib-from /path/to/original-ablation-output` and a fresh output directory, preserving the usual pinned source/input/reference arguments. It runs Q1–Q22 per case and continues after query timeouts. No 64 GiB or full-baseline-budget case is selected.

## Saved evidence

Archive `g7e8-sf10k-spill-ablation-proactive-32gib-20261214-results.tar.gz`: 139,241,240 bytes, SHA256 `9a1aa2acd56c840cbbdd1fc06d5181cb647d5ac62ee88ce42022f62ee63894e7`. All 926 payload hashes verified locally. The archive retains full logs, answers, exact effective configs, Quent traces, worker events, cache/storage/kTLS proofs, source capsule, timeout and interruption records.

Nine focused ablation tests and sixteen guide tests passed before launch. Offline auditing verified all 23 completed measurements (21 proactive/raw and two partial proactive/compressed), protocol proofs, config/source/reference fingerprints and timing sums. The explicit post-stop check confirmed unchanged S3 inventory/manifest, engine binaries, baseline YAML, harness and CPU references. The normal end-of-campaign postflight was skipped by interruption, and the separate [post-stop proof](stopped-postflight.json) records the replacement check.
