---
name: benchmark
description: >
  Run TPC-H or scale_bench benchmarks on Super Sirius or DuckDB CPU baseline — regular per-query
  timing/validation run, or the TPC-H official power run + throughput run (RF1/RF2 refresh
  functions reporting Power@Size / Throughput@Size / QphH@Size). Generate data, execute queries,
  validate results, and compare timings. Trigger when the user mentions benchmarking, TPC-H,
  performance testing, query runtimes, power run, throughput run, QphH, refresh functions, or
  wants to compare Sirius vs DuckDB speed.
disable-model-invocation: true
---

# Benchmark Runner

Run SQL benchmarks for Sirius on two engines (Super Sirius with `gpu_execution=true`, and the
DuckDB CPU baseline) and compare the results. Commands run from the project root; the runners
live in `test/performance/`. The reference for both runners is
[test/performance/README.md](../../../test/performance/README.md); flags and defaults are in
`pixi run python test/performance/performance_test.py --help` and
`pixi run python test/performance/tpch_power_throughput.py --help`. Use the Python runners, not
the legacy shell scripts.

## Choose the Benchmark Type

Use the request to select the workflow. Ask only if the choice remains ambiguous:

- **Regular benchmark**: per-query timing and GPU-vs-CPU validation with
  `performance_test.py`: TPC-H is the default (Workflow H-B); select
  `--benchmark scale_bench` for the named scale workloads (Workflow S-A). TPC-DS is
  `--benchmark tpcds` with a TPC-DS `--input` and no `--scale-factor`; see the
  [TPC-DS section](../../../test/performance/README.md#tpc-ds).
- **TPC-H official (power + throughput run)**: refresh functions and Power@Size /
  Throughput@Size / QphH@Size with `tpch_power_throughput.py` (Workflow H-C).

The official power/throughput workflow is TPC-H-only. Do not apply its scale
factors, refresh functions, or QphH metrics to scale_bench.

Config: `performance_test.py` takes `--config` or `SIRIUS_CONFIG_FILE` and otherwise runs with
Sirius defaults; `tpch_power_throughput.py` refuses to start without one of them.

## GPU-Compatible Queries

A query is **GPU-compatible** when every operator runs on the GPU without falling back to
DuckDB's CPU engine, and its output matches DuckDB CPU. All 22 TPC-H queries are
GPU-compatible. For scale_bench, distinguish GPU computation from the expected CPU preparation
and graph intermediate writes described in Workflow S-A; those writes are not a CPU fallback
of the SELECT.

## Identifying GPU Fallback and Errors

A populated results file does not establish GPU execution. Inspect the per-query Sirius logs
before describing timings as GPU results: `<benchmark_dir>/sirius/q<N>/sirius.log` for TPC-H and
`<benchmark_dir>/sirius/<query-name>/sirius.log` for scale_bench (use a `sirius/*/sirius.log`
glob for named workloads).

Sirius messages (`src/sirius_context.cpp`, `src/sirius_extension.cpp`,
`src/transparent/physical_sirius_execution.cpp`):

- `"Transparent execution fallback (<reason>): <message>"` — transparent execution routed the
  query to DuckDB CPU.
- `"SiriusExecuteQuery error: <message>"` — GPU execution failed; with the
  `enable_duckdb_fallback` setting on, an "Error in Sirius GPU execution, fallback to DuckDB"
  banner is printed to stdout and the query is replayed on CPU, otherwise the error is thrown.
- `"Sirius GPU execution failed: <message>"` — thrown by transparent execution when fallback is
  off or no CPU plan was prepared.

Underneath these there is often a CUDA / RMM / cuDF / Thrust runtime error:

- `illegal memory access` / `cudaErrorIllegalAddress` — out-of-bounds device pointer, usually a
  kernel bug or stale buffer.
- `out of memory` / `rmm::bad_alloc` / `RMM failure` / `cudaErrorMemoryAllocation` — GPU pool
  exhausted (often size-driven; try a lower `usage_limit_fraction` or host-tier pinning).
- `misaligned address`, `unspecified launch failure` (often follows an illegal access),
  `invalid device pointer` (host pointer where a device pointer was expected),
  `thrust::system_error` / `cudaError` / `CUDA error:` (generic), `Assertion ... failed`
  (libcudf precondition).

```bash
# Queries that fell back to DuckDB CPU
rg -l "Transparent execution fallback|fallback to DuckDB|falling back to DuckDB" <benchmark_dir>/sirius/*/sirius.log

# Sirius-level execution errors
grep -lE "SiriusExecuteQuery error|Sirius GPU execution failed" <benchmark_dir>/sirius/*/sirius.log

# CUDA / RMM runtime errors
grep -lE "illegal memory access|out of memory|rmm::bad_alloc|RMM failure|misaligned address|unspecified launch failure|invalid device pointer|thrust::system_error|cudaError|CUDA error:|Assertion .* failed" \
    <benchmark_dir>/sirius/*/sirius.log
```

A query that falls back internally still returns rows, so `csv/runtimes.csv` and
`<engine>/q<N>/result.txt` look complete; only the Sirius log shows the fallback. A query that
errors outright (fallback disabled, or a non-recoverable CUDA error) raises in the Python client
and aborts the run unless `--keep-going` is set, leaving `csv/runtimes.csv` truncated at the
failing iteration.

After `cudaErrorIllegalAddress` the CUDA context is poisoned and every later kernel launch in
the process fails with the same error. Look at the first occurrence; the rest are noise.

## Workflow S-A: scale_bench

Use `performance_test.py --benchmark scale_bench`; the
[scale_bench guide](../../../test/performance/README.md#scale_bench) documents the queries,
input directory layout, result formats, timing scope, temporary files and unsupported modes,
and `test/performance/scale_bench.py` holds the query definitions and expected types. Do not
create a separate runner, map the queries to TPC-H numbers, pass `--scale-factor`, or route
named queries through TPC-H profiling scripts.

- Input is an existing local Parquet dataset; no generator is bundled.
- The default `fingerprint` result format is not full-value or output-order equality, and
  unused payloads may be pruned. `parquet` rejects BFS/PageRank, so select the SQL queries
  explicitly.
- PageRank validation checks rank invariants over an unordered sample, not exact CPU/GPU
  equality; do not describe it as exhaustive. A root-only BFS result passes but warns; inspect
  `expanded`, `reached_beyond_root` and `max_distance` in per-iteration metadata before using
  its runtime as traversal evidence.
- Graph timings include CPU intermediate materialization. GPU fallback is disabled for this
  workload, but still inspect positive GPU evidence in the named logs, including each graph's
  explicit `gpu_execution` steps.
- `--temp-dir` is a parent for a unique owned child. After SIGKILL or a crash, inspect the
  temporary path recorded in run metadata before cleaning up; never delete the supplied parent
  or unrelated files.
- Pinning, concurrency, S3/native-DuckDB inputs and `--precmd nsys|gdb` are rejected. Do not
  silently substitute other modes.
- Retain preparation timing, skipped columns, graph checks and cleanup status from run
  metadata. Compare runs only with matched query/result formats, preparation and cache policies.

---

# TPC-H Benchmarks

Queries are the TPC-H validation texts in `test/performance/tpch_queries/orig/q*.sql`, as DuckDB's
`tpch_queries()` gives them; `queries.py` reads them. `performance_test.py` renders Q11's
scale-dependent fraction from `--scale-factor`, and the shell runners from their scale factor
argument.

## Workflow H-A: Generate TPC-H Data

Check the supplied path and plausible shared locations, including the main checkout's
`test_datasets/`, before concluding data is missing. Generation can consume substantial time
and disk at large scale factors: use explicit authorization, or ask. For DuckDB datasets,
resolve whether a plain or clustered (`--cluster`) dataset is needed.

Delegate generation to the `/dataset-manager` skill, which documents formats, output paths and
the underlying `generate_tpch_data.sh`. Use the reference data it produces rather than DuckDB's
`tpch` extension `dbgen()`, whose comment pool changes q13/q16 results.

## Workflow H-B: Regular Per-Query Runner

```bash
export SIRIUS_CONFIG_FILE=/path/to/config.yaml
pixi run python test/performance/performance_test.py \
    --input <parquet_dir | file.duckdb> [--data-source duckdb] --scale-factor <SF> [options]
```

Always pass `--scale-factor` explicitly; omission falls back to SF1 with only a warning and renders
Q11 wrong for other scales. `--input` is a parquet directory for `--data-source parquet` and a
single `.duckdb` file for `--data-source duckdb`. Examples, profiles and pin tiers are in the
README's
[performance_test.py section](../../../test/performance/README.md#tpc-h-benchmark-with-performance_testpy-primary-runner);
the output tree is under [Output layout](../../../test/performance/README.md#output-layout).
The harness's `--data-source` and `--pin` are distinct from the legacy
`benchmark_and_validate.sh` `--data-source` / `--pinning-mode`.

To confirm a `gpu` or `host` pinned run hit the cache, check the per-query Sirius log for an
`[sirius_scan_manager] assigned pinned entry '<name>' to operator '<id>'` line for each scan
operator, matched by operator ID within the same iteration. The file can hold several iterations
and IDs restart per plan; each iteration starts at the `QueryBegin: ... SQL:` line carrying the
benchmark query's SQL, not at control statements such as `CALL pin_table` or at
`QueryBegin: transparent_execution`. A scan operator without one in that iteration got no decoded
pin and took the ordinary scan path.
A `cannot serve operator` line only means the next pinned entry is tried, and an entry missing a
requested column is skipped without a log line. `--pin parquet` serves resident column-chunk bytes
through the ordinary scan path and logs no assignment line; see the README's `--pin parquet`
section.

`--profile cold` evicts dataset files with `posix_fadvise(DONTNEED)`, a hint the filesystem may
ignore; pinned data stays resident and S3 input is not evicted. Report these limits with cold
timings.

---

# TPC-H Official — Power & Throughput Run

## Workflow H-C: `tpch_power_throughput.py`

Use it whenever the user asks for a power run, throughput run, QphH, refresh functions, or a
"TPC-H official"/"spec" benchmark. Phases, metric formulas, validation and output are in the
README's
[power & throughput section](../../../test/performance/README.md#power--throughput-run-tpc-h-refresh-functions).

Hard requirements:

- `--input` is a file-backed `.duckdb` with native TPC-H tables, never parquet: the MVCC
  insert-delta/delete-mask path that makes RF1/RF2 visible on the GPU only works on pinned
  duckdb-native tables. The runner mutates a copy, not the original.
- Always pinned (`--pin gpu|host`; `none` is debug only and stops GPU serving of refreshed
  tables). The runner pins only the union of referenced columns, since whole tables do not fit
  at SF1000; host pinning may be needed at large scale to avoid GPU OOM.
- Refresh sets from `generate_tpch_refresh.sh` need at least `streams + 1` sets (set 1 = power
  run). Varied-predicate query streams from `generate_tpch_queries.sh` need streams 0..N.
- A non-zero exit means a validation mismatch or an unexpected row count after a refresh; treat
  it as a failure.
- The clean pre-RF1 baseline pass runs by default (timed, not in the metric); it is what makes
  delta/mask overhead attributable, so keep it unless the user drops it with
  `--no-baseline-pass`.

```bash
./test/performance/generate_tpch_refresh.sh <SF> <num_sets>   # num_sets >= streams + 1
./test/performance/generate_tpch_queries.sh <SF> <streams>    # for --vary-predicates

export SIRIUS_CONFIG_FILE=/path/to/config.yaml
pixi run python test/performance/tpch_power_throughput.py \
    --sf <SF> --input <base.duckdb> --refresh-dir <refresh_dir> \
    --mode both --pin gpu|host [--streams N] --vary-predicates --query-dir <dir>
```

---

# Before Running the Regular Benchmark (`performance_test.py`)

Use parameters supplied by the user and applicable runner defaults. Select the benchmark
family first; Workflow S-A supplies scale_bench-specific constraints. For TPC-H, check that
the dataset path, format, and scale factor match; the scale factor controls Q11's threshold.
For GPU runs, use the provided config or a valid `SIRIUS_CONFIG_FILE`. Ask only for information
that cannot be determined and materially affects the run. If an input is missing, search for an
existing dataset before considering generation (Workflow H-A).

Choose the requested execution profile, pin tier, compression plan, iteration count, queries,
validation, and output location. Preserve the runner's constraints: CPU-only runs cannot pin;
compression requires a GPU or host pin; validation requires both engines or supplied
`--duckdb-results`; nsys and gdb external runners reject `--profile`. Verify that the extension
is built for GPU runs. For comparisons, match the dataset, scale factor, queries, config, cache
and pin settings, and execution shape unless the difference is the subject of the comparison.
Report the exact invocation and the effective config path (or the source config path if no
derived config was written) with the results.

Inspect per-query Sirius logs for fallback and errors before describing timings as GPU results;
check the cache-hit messages when pinning matters (see the sections above).

---

# Before Running the Official Run (`tpch_power_throughput.py`)

For an explicit official/spec run, use `--vary-predicates` with qgen-generated query streams;
the runner's fixed-predicate default is not spec-compliant. If streams are missing, resolve
generation authorization before running. For diagnostic runs, honor the requested predicate mode.

Use supplied parameters and applicable runner defaults. Verify the base input is a file-backed
DuckDB dataset at the requested scale factor, and use a valid supplied config or
`SIRIUS_CONFIG_FILE`. Check existing shared locations for the base dataset, refresh sets, and,
when varying predicates, query streams. Generation can be expensive; use explicit authorization
or ask before generating missing data.

Use the requested mode, pin tier, compression, streams, predicates, validation, and output
settings. Varied predicates cannot be validated by this runner; report that such a run is
timing-only. Fixed-predicate validation adds a base database copy and an untimed CPU pass.
Ask when an unresolved choice materially changes cost or the intended measurement.
For comparisons, match the dataset, scale factor, mode, streams, predicates, pinning, config,
and other execution settings except the variable under test. Report the exact invocation and
effective config path with the results.

Throughput validation (`--mode both` only) checks that each stream's result matches one of the
2N+1 collected committed states, not that the state was visible during the query's
transaction. Throughput-only mode skips it with a warning.

Verify that the Sirius extension is built. Refresh and query generation also need `tpch-dbgen`;
the generation scripts can build it from `test_datasets/tpch-dbgen.zip`. Inspect Sirius logs for
fallback and errors before presenting results as GPU execution.
