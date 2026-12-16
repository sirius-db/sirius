# G7e SF10k spilling ablation

New runs follow the [benchmark-wide external-cache policy](../../README.md#external-file-cache-policy).
Sirius disables DuckDB's external file cache and standalone DuckDB enables it.
The metadata cache setting is unchanged. Historical snapshots retain their recorded settings.

## December 16 study on 13470d33

[Results and per-query tables](results/20261216-main13470d33/RESULTS.md) ·
[CSV](results/20261216-main13470d33/ablation.csv) ·
[Exact YAMLs](results/20261216-main13470d33/configs/) ·
[Session SQL](results/20261216-main13470d33/session.sql) ·
[Runner](run_13470d33.py)

The runner combines four measured campaigns into one portable protocol.
It uses the engine at `13470d33b90ec4f23063854fa9dd5f47139c513c` and extracts
the original timing harness from `26b5caba3e2c96290fdc63d4cf40ac42572eaab8`
in the runner checkout. It verifies the harness hashes and matching query
definitions. A shallow checkout may need the older commit fetched first.

Use a dedicated London `g7e.8xlarge`, a clean separate engine checkout with
recursive submodules, a matching DuckDB Python client, and an instance role
that can read the London SF10000 Parquet prefix and its generation manifest.
The measured client was DuckDB 2.0.1 at revision `8d78114e90`. Prepare an
empty, writable `/opt/dlami/nvme/spill` on EC2 instance storage with at least
1 TiB free. The supervisor uses noninteractive sudo to drop Linux caches.
The launcher requires unlimited locked memory and a file limit of 1,048,576.
It neither provisions instances nor formats storage.

Run from the PR checkout after setting the paths for your machine.

```bash
engine=/path/to/clean/sirius-13470d33
refs=/path/to/sf10000-cpu-references
input=s3://YOUR_LONDON_BUCKET/datasets/tpch_sf10000_regenerated/
out=/path/to/new-sf10k-study
runner=bench/g7e/device-spill-ablation/run_sf10k.sh
sudo modprobe tls
export CONDA_OVERRIDE_CUDA=13.5
(cd "$engine" && pixi run --locked make TEST_BUILD_TARGET=)
bash "$runner" --study-13470d33 --source-dir "$engine" \
    --input "$input" --references "$refs" --output "$out"
```

Use `--dry-run` to preview the plan and check the nine settings files and
session SQL without AWS, a GPU or an engine. The study selector must come
first. For an actual run, supply the [guide CPU references](../guide-26b5caba/README.md#host-pinning-and-answer-checks)
used for that dataset. If unavailable, add `--generate-references /mnt/datasets/cpu-temp`
with a new reference directory and a separate local NVMe scratch path.
This optional preparation uses standalone DuckDB with HTTPFS and external
caching enabled. It checks Q3 and Q18 against expanded LIMIT ties. Allow
additional time and disk space for the CPU runs.

The first switch in each filename controls proactive spilling (`0ms` or
`10ms` monitor), and the second controls compression. Reactive spilling
remains available. The 32 and 64 GiB limits are byte caps. The 96 GB preset
sets GPU usage to 0.95 and reservation to 0.85. The runner visits 32 then
64 GiB for each switch combination, then all three 96 GB cases. It runs a
separate untimed GPU check on the region table before each case.

Each case schedules Q1–Q22 twice in order with a fresh engine and cleared
OS caches for every query. The worker uses isolated mode without profile
overrides or a warmup. It checks kTLS, local NVMe, the effective config,
GPU execution, the cache policy, Quent and independent CPU answers. A timed
query exceeding 1,800 seconds contributes a lower bound and the next query
runs. Terminal engine OOM after 100 retries skips the rest of that case,
including any remaining pass. Other failures abort the run. Each output
directory retains worker evidence, settings, timings and `ablation.csv`.

### Repeat the recorded Q9 retry

Only if pass 1 of `96-off-off` stopped at Q9 with a terminal OOM, rerun the
following command after the matrix finishes. It requires the same instance,
binaries, settings, inputs and references. It preserves the original output,
retains Q1–Q8 and the other cases, then schedules Q9–Q22 and a second pass
under the same stop rule. The new CSV identifies the resumed pass. The
recorded retry timed out at Q9, so **>3,299.227 s** is a lower bound.

```bash
bash "$runner" --study-13470d33 --source-dir "$engine" \
    --input "$input" --references "$refs" --output "${out}-retry" \
    --retry-q9-from "$out"
```

## Earlier study on 26b5caba

This study derives every configuration from the existing
[SF10k guide cold preset](../results/guide-ktls-20261123/configs/balanced-cold.yaml).
The engine stays pinned to clean main commit
`26b5caba3e2c96290fdc63d4cf40ac42572eaab8`.

Run **32 GiB**, **64 GiB**, then **all baseline GPU memory**. At each budget,
run these conditions in order:

| Condition | `executor.downgrade.monitor_period` | Spill compression |
| --- | --- | --- |
| No proactive spilling, no compression | `0ms` | `false` |
| Proactive spilling, no compression | `10ms` | `false` |
| Proactive spilling and compression | `10ms` | `true` |

The first condition at 32 GiB is a required feasibility gate. All 22 queries
must complete on the GPU and pass independent CPU answer checks before any
other condition starts. The matrix stops at the first query, protocol, or
answer failure, preserving partial results and leaving later cases unrun.
There are no automatic retries. A fresh output directory is required.

GiB means binary units: the absolute GPU usage limits are **34,359,738,368**
and **68,719,476,736** bytes. The `all` case retains the baseline's
`usage_limit_fraction: 0.85`; it does not raise the physical-memory limit to
100%. GPU reservation remains 0.85, GPU trigger/stop remain 0.8/0.6, and
host trigger/stop remain 0.9/0.8. Setting the monitor period to zero disables
the periodic GPU and host downgrade monitors, while allocation-pressure
spill requests and their downgrade workers remain available. The no-proactive
condition also checks native logs for unexpected monitor requests. The
baseline's idle scan-cache eviction policy remains unchanged.

Host memory remains 200 GiB, with 400 initial pools; local NVMe spill capacity
remains 1 TiB at `/opt/dlami/nvme/spill`. Pipeline threads remain 4, downgrade
threads 2, REST reactors 8, and read-ahead 16. Session SQL retains 24 threads
and disables CPU fallback. The script changes only the GPU usage limit,
monitor period, and spill-compression switch in its derived YAMLs. The guide
supervisor adds a distinct Quent output directory to each effective copy.

Each query runs **once in a fresh Sirius process**, in Q1–Q22 order. Linux
page/dentry/inode caches are cleared before every process. There is no extra
warmup. The preserved guide worker uses the pinned harness's original timing
function and `--mode isolated`, without its `--profile` override. Startup,
cache clearing, export, and answer validation are outside query timing.
The guide's **600-second query timeout** and **1800-second setup timeout**
remain unchanged. A timeout means incomplete within that limit, not proof that
the query could never finish with a longer limit.

On an already prepared London `g7e.8xlarge`, with the built engine checkout
separate from this runner checkout:

```bash
sudo modprobe tls
tmux new-session -d -s g7e-sf10k-spill-ablation \
  'PIXI_BIN=/path/to/pixi bash bench/g7e/device-spill-ablation/run_sf10k.sh \
    --source-dir /path/to/clean-built-sirius-26b5caba \
    --input s3://YOUR_LONDON_BUCKET/datasets/tpch_sf10000_regenerated/ \
    --references /path/to/independent-sf10000-cpu-references \
    --output /path/to/new-ablation-output'
```

Reference directories contain `q01/result.txt` through `q22/result.txt`, their
independent CPU provenance, and expanded Q3/Q18 tie candidates as described in
the [guide runner](../guide-26b5caba/README.md). Add `--dry-run` to inspect all
nine cases and YAMLs without AWS, an engine, GPU allocation, or output creation.

The runner verifies the actual EC2 type, same-region S3 bucket, eight tables,
generation-manifest inventory and scale factor, clean pinned engine, reference
provenance, and local instance-store spill mount. Every worker verifies kTLS,
GPU execution, immutable effective config, Quent capture, and its answer. The
query worker is preferred over the controller for an OS OOM kill so the
controller can retain the failure. Neither the runner nor its worker launches,
stops, or terminates an EC2 instance, formats storage, or stages S3 data locally.

The output contains `plan.json`, immutable per-case `config.yaml`, session SQL,
`summary.json`, `per-query.csv`, `totals.csv`, progress and completion records,
source/config/binary/reference hashes, dataset inventories, per-query results,
native logs, effective configs, cache/storage/kTLS proofs, answers and Quent
profiles. Failed workers also retain available kernel evidence. A full-suite
sum is reported only when all 22 queries in that case succeed and validate;
partial sums are labeled separately. The run postchecks dataset, source-config,
binary, harness, and reference fingerprints.

CPU-only protocol checks:

```bash
pixi run python -m unittest discover -s bench/g7e/device-spill-ablation -p 'test_*.py' -v
```

The [December 13 feasibility attempt](results/20261213/RESULTS.md) preserves
Q1–Q8's validated partial sum and Q9's 600-second timeout. The gate did not
pass, so the other eight configurations were not run.

To explicitly continue that failed attempt with **only Q10–Q22**, add
`--continue-q10-q22-from /path/to/original-ablation-output` and choose a new
`--output` directory. This mode attempts every remaining query once, even if
another query fails. It checks that the original attempt has Q1–Q8 successful
and Q9 failed, and that the instance, engine/binary/harness hashes, baseline,
effective case YAML, S3 inventory, and independent references still match.
The previous output is read only. Q9 remains failed and the gate stays closed;
no other budget or spilling condition starts. `requested_sum_s` is the Q10–Q22
subtotal only if all 13 validate; `available_sum_s` labels partial coverage.
The full-suite `sum_s` remains null in this mode.

The [Q10–Q22 continuation](results/20261213-q10-q22/RESULTS.md) completed
12 of its 13 queries, with a **645.870021 s successful-query subtotal**.
Q18 timed out at 600 seconds. Combined with the first attempt, 20 of 22
queries validated, totaling **1,069.917350 s** across successful queries;
Q9 and Q18 remain incomplete and are reported as **>600 s** each, giving a
**22-query total lower bound of >2,269.917350 s**. An exact completed-suite
total is unavailable, and the other eight configurations remain unrun. Both
attempt snapshots remain separate.

To explicitly run the two proactive **32 GiB** cases after this failed gate,
use `--proactive-32gib-from /path/to/original-ablation-output` with a fresh
`--output`. This mode selects only proactive/raw followed by
proactive/compressed, Q1–Q22 once per case. It verifies the original engine,
instance, baseline, dataset and reference fingerprints. Only `monitor_period`
changes to `10ms` for proactive/raw; proactive/compressed additionally enables
spill compression. Each timed execution has its own fresh engine, cleared
caches and Quent directory. A timed-out query is reported as `>600`, and the
next query (and then the second case) still runs. An answer, kTLS, configuration,
setup or other non-timeout failure stops this mode for investigation. Completed
suite sums remain exact; suites with only completed queries and query timeouts
report a lower bound: the successful-query subtotal plus 600 seconds per
timeout, prefixed with `>`. Unfinished queries retain null measured runtimes.
No 64 GiB or full-baseline-budget case is selected. The regular gated matrix
and Q10–Q22 continuation retain their existing behavior.

The [December 14 comparison](results/20261214-proactive32/RESULTS.md) saves
the completed proactive/no-compression suite beside the original baseline.
Q9 completed in **414.494254 s**; Q18 remained **>600 s**. Reported totals are
**>2,269.917350 s** without proactive spilling and **>2,263.679760 s** with it.
These are lower bounds. On the same 20 completed queries, proactive spilling
took **1,249.185506 s**, versus **1,069.917350 s** without it (16.76% longer).
The compression-on suite was stopped by the user during Q3 startup; its two
completed queries and partial traces are preserved separately from the
comparison. The instance was left running.

For the three-condition **32 GiB external-cache-OFF rerun**, use
`--cache-off-32gib-from /path/to/original-ablation-output` with a new output
directory. It selects no-proactive/raw, proactive/raw, then proactive/compressed,
Q1–Q22 once per case, with an **1,800-second timed-query limit**. It continues
after query timeouts, displays them as `>1800`, and reports suite lower bounds
using 1,800 seconds per timeout. Runtime events must prove external file cache
is OFF in every completed worker. Fresh engines, cache clears, kTLS, same-region
S3, local NVMe, exact YAML and Quent/answer validation are retained. Prior
cache-ON / 600-second results and original engine binaries stay unchanged.

This longer mode requires a fresh empty spill directory on the verified NVMe
mount. Preserve any earlier spill directory before starting. The runner claims
the new directory with an owner marker, then removes only newly created
`batch_*.cucascade` scratch files after each worker has exited. It checks the
directory inode/owner marker and rejects unexpected entries. Earlier spill
files, datasets, results, logs and profiles are preserved. Cleanup is outside
query timing and prevents a timeout from consuming the next query's disk budget.

The [December 14 cache-OFF / 1,800-second results](results/20261214-cacheoff32-1800s/RESULTS.md)
preserve all 66 attempts, configs, SQL settings, runtime cache proofs and Quent
archives. At 32 GiB, reported suite totals are **>3,820.776556 s** without
proactive spilling/compression, **2,523.529596 s** with proactive spilling and
no compression, and **2,306.827818 s** with both enabled. Q9 timed out only in
the first condition; all 22 queries validated in the other two. Compression
reduced the complete-suite total by **8.59%** relative to proactive spilling
alone. Earlier cache-ON / 600-second results remain separate.

To repeat these three conditions at **64 GiB**, use
`--cache-off-64gib-from /path/to/original-ablation-output` instead, with a new
output directory and fresh owned NVMe scratch directory. This selects only
the three 64 GiB cases (68,719,476,736 bytes), Q1–Q22 once per case, with the
same cache-OFF policy, 1,800-second timeout, validation and timeout continuation.
The pinned engine, input data and other YAML fields remain identical.

The [December 14 64 GiB results](results/20261214-cacheoff64-1800s/RESULTS.md)
save all 66 attempts and a per-query comparison with the cache-OFF 32 GiB run.
The 64 GiB suite totals are **>3,852.655005 s** without proactive spilling or
compression (Q9 **>1800 s**), **2,378.417999 s** with proactive spilling alone,
and **2,376.291699 s** with proactive spilling and compression. Both proactive
suites validated 22/22 queries. Compression changes their totals by only
**-2.126300 s (-0.0894%)** in this single-iteration run: Q9 and Q13 are slower,
while Q18 is faster. All completed answers, effective configs, applied cache
policy/timers, kTLS, local NVMe and fresh-engine/cache-clearing proofs are audited.
Earlier results remain unchanged.

To repeat all three conditions with the saved **all-GPU baseline budget**, use
`--cache-off-all-from /path/to/original-ablation-output` and a fresh output and
owned NVMe scratch directory. This selects only the three `gpu-all` cases,
retains `usage_limit_fraction: 0.85` without a 32/64 GiB byte cap, and keeps
GPU reservation fraction 0.85 and every other baseline setting. "All" here
means the original baseline budget, rather than changing the usage fraction
to 1.0. Each case runs Q1–Q22 once with fresh engines and cleared caches,
external file cache OFF, a 1,800-second timed-query limit and continuation
after query timeouts. The earlier 32/64 GiB measurements stay unchanged.

If the initial all-budget run stops on the observed Q9 engine retry-exhaustion
OOM, retain that output unchanged and use `--cache-off-all-from` together with
`--continue-after-all-q9-from /path/to/failed-all-output` and a new output and
fresh owned spill directory. This verifies the prior source, inputs, configs,
Q1–Q8 validations and Q9's terminal engine error. It runs only Q10–Q22 of the
first condition and Q1–Q22 of each proactive condition: **57 new attempts**.
The initial nine attempts stay in their original archive and are combined only
when reporting, so no query is measured twice. The continuation records any
verified terminal engine retry-exhaustion OOM as `OOM` and continues; it still
stops on setup, cache/config/kTLS, answer-validation or other unknown failures.
An OOM has a null successful runtime and no full-suite sum or timeout bound;
validated-query subtotals are reported separately. It is never called `>1800`.

The [December 14 all-budget comparison](results/20261214-cacheoff-all-1800s/RESULTS.md)
saves all three baseline-fraction cases beside the matching 32/64 GiB runs.
At `usage_limit_fraction: 0.85`, Q9 exhausts 100 engine OOM retries without
proactive spilling; the other 21 validated queries sum to **1,825.328639 s**,
with no full-suite sum. The proactive/raw suite validates 22/22 queries in
**2,245.343096 s**, and proactive/compressed validates 22/22 in **2,171.520539 s**
(**3.2878%** lower). The initial nine attempts and the 57-query continuation
are preserved in separate verified archives; no query is measured twice.
Exact configs/SQL, all query timings, the three-budget comparison, CPU checks,
Quent/source archive receipts, and OOM diagnostics are saved with the results.
