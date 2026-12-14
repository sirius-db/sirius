# G7e SF10k 32 GiB Q10–Q22 continuation — December 13, 2026

The requested continuation attempts Q10–Q22 once each, retaining the original Q1–Q8 successes and Q9 timeout. The same 32 GiB GPU budget, proactive spilling off, and spill compression off are used. No query was repeated and no other budget/condition case was started.

| Query | Runtime (s) | Outcome |
| --- | ---: | --- |
| Q1 | 54.357237 | Validated |
| Q2 | 9.118669 | Validated |
| Q3 | 56.938685 | Validated |
| Q4 | 30.916981 | Validated |
| Q5 | 65.620545 | Validated |
| Q6 | 41.541562 | Validated |
| Q7 | 79.010527 | Validated |
| Q8 | 86.543123 | Validated |
| Q9 | >600 | Timeout |
| Q10 | 61.830464 | Validated |
| Q11 | 13.329274 | Validated |
| Q12 | 45.132374 | Validated |
| Q13 | 84.901344 | Validated |
| Q14 | 63.978734 | Validated |
| Q15 | 59.103417 | Validated |
| Q16 | 10.115066 | Validated |
| Q17 | 49.347545 | Validated |
| Q18 | >600 | Timeout |
| Q19 | 70.271757 | Validated |
| Q20 | 66.211659 | Validated |
| Q21 | 105.129058 | Validated |
| Q22 | 16.519329 | Validated |
| **Successful-query partial sum** | **1069.917350** | **20/22 validated** |
| **All 22 queries: total lower bound** | **>2269.917350** | **Two timeouts reported as >600 s each** |

Q10–Q22 successful-query subtotal: **645.870021 s**. Original Q1–Q8 subtotal: **424.047329 s**. Q9 and Q18 are reported as **>600 s** each, giving an **all-query total lower bound of >2,269.917350 s (>37 min 49.917 s)**. This is the 1,069.917350 s completed-query sum plus more than 1,200 s for the two timeouts. An exact completed-suite total remains unavailable; timeout limits are not treated as completed measurements.

The original [first attempt](../20261213/RESULTS.md) remains unchanged. This continuation is a separate attempt. The feasibility gate stays closed and all other eight configurations remain unrun. Each query uses a fresh engine, cleared Linux caches, no warmup, direct same-region London S3 input, kTLS, verified local NVMe spill storage, independent CPU answer validation, immutable YAML and Quent capture. The engine is clean main `26b5caba3e2c96290fdc63d4cf40ac42572eaab8`. The original 600-second query / 1800-second setup limits remain.

## Reproduction

Use the [ablation launcher](../../README.md) with the original source/input/reference arguments, a new output path, and `--continue-q10-q22-from /path/to/original-ablation-output`. This explicit option selects only Q10–Q22 and continues after an individual query failure. It verifies the original config, same instance, pinned engine/binary/harness fingerprints, dataset inventory, and CPU references before measurement. The regular matrix default still stops at its first failure.

The [measured YAML](configs/gpu32GiB-no-proactive-no-compression.yaml) is byte-identical to the first attempt. GPU usage is 34,359,738,368 bytes; downgrade monitor period is 0ms; compression is disabled. Other preset settings are unchanged.

## Saved evidence

Raw archive: `g7e8-sf10k-spill-ablation-q10-q22-20261213-results.tar.gz`, 114,839,914 bytes, SHA256 `f7d915585d0f885781a3a15c977ed074d950c2a75f691c913f08e4ec347a0ec6`. All 513 payload hashes verified locally. The archive retains logs, answers, effective configs, process/cache/storage/kTLS records, Quent profiles, source capsule, and failure diagnostics; raw telemetry is retained locally rather than committed.

The snapshot includes separate continuation timings, combined per-query coverage, explicitly labeled partial sums, exact config and manifest, validation, failure details, and archive receipt. Seven focused ablation tests, sixteen guide tests, and file-level pre-commit checks pass. Offline verification checks all successful answers/proofs, timing rows, immutable YAML, kTLS, local NVMe, fresh process/cache clear, and source/reference/data fingerprints. The instance remains running.

## Failure details

Q18 failed with `Worker exit -15; timeout=True`; Linux OOM kill: `False`. Native logs contain 0 host pinned-staging exhaustion lines, 673 successful on-demand downgrade reservations, and 0 explicit CUDA allocation-error lines. The available final native lines and exact worker timestamps are retained in [failures.json](failures.json). A timeout establishes incompletion within the benchmark limit, not infeasibility with a longer limit.
