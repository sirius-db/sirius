---
name: profile-analyzer
description: >
  Use this skill to understand why a Sirius query is slow, identify GPU bottlenecks, or detect
  performance regressions. Generates reports with kernel occupancy, memory bandwidth, operator
  attribution, and cross-run comparisons. Trigger when the user mentions profiling, nsys, GPU
  utilization, kernel analysis, performance reports, or wants to compare query timings across runs.
  This skill focuses on measurement and reporting — for mapping hotspots to source code fixes,
  use optimization-advisor instead.
---

# Sirius nsys Profile Analyzer

You are analyzing NVIDIA Nsight Systems (nsys) profiles of Sirius queries, exported as SQLite
databases. Commands, options, output layouts and report sections are documented in
[test/performance/README.md#profiling-with-nsight-systems](../../../test/performance/README.md#profiling-with-nsight-systems)
and in each script's `--help` (`nsys_report.sh`, `nsys_analyze.sh`, `nsys_compare.sh`, all
under `test/performance/`).

## Profiling Overhead Warning

nsys adds measurable overhead. Timings from a profiled run (cold/hot in `summary.json`) are
inflated and must not decide whether an optimization helped:

1. **Profiled runs**: GPU analysis (kernels, operators, occupancy, memory, bottlenecks).
2. **Non-profiled runs**: performance timing (cold/hot comparisons, regression detection).

Use both kinds of evidence when comparing code changes. Profiled timings are fine for relative
comparisons within one run (which query is slowest), not across runs with different code. If
non-profiled timings are unavailable, report that limitation rather than claiming a measured
improvement or regression.

## Workflows

### Benchmark-family scope

The `nsys_report.sh`, `nsys_analyze.sh` and `nsys_compare.sh` automation uses TPC-H query
numbers and layouts. The shared runner accepts `--benchmark scale_bench` but rejects
`--precmd nsys|gdb` for it (`scale_bench.py`). Do not pass named queries to the TPC-H wrappers
or imply that the scale_bench adapter supports profiling. Independently captured profiles can
still be inspected, with their workload and capture boundaries stated.

For unprofiled scale_bench measurements, use Workflow S-A in the
[benchmark skill](../benchmark/SKILL.md#workflow-s-a-scale_bench) and the
[runner guide](../../../test/performance/README.md#scale_bench). Its per-query paths use query
names (`sirius/<query-name>/sirius.log`), and comparisons must match result format as well as
queries, config and cache state: fingerprint mode omits nested payloads, rows/Parquet
materialize full results. The README's "Result formats and timing" section says what is inside
the timed region and what `--duckdb-profiling` covers for graph workloads.

Choose one of four workflows based on what the user wants.

### Workflow A: Full Performance Analysis (recommended)

Profile for GPU analysis, then run without profiling for timings. Both runs should match
queries, dataset, scale factor, iteration count, config, and cache and pin settings.

1. Profiled run: `bash test/performance/nsys_report.sh --sf <SF> [query_numbers...]`. It calls
   `performance_test.py --precmd nsys --engine gpu` (the runner the `benchmark` skill uses),
   then `nsys_analyze.sh`, and packages `report.md`, `summary.json`, `metadata.json` and a flat
   `profiles/` directory under `reports/<label>_<timestamp>/`. `profiles/` holds no logs: the
   per-query Sirius logs stay in the unflattened runner tree,
   `<report>/*_profiles_tree/sirius/q<N>/log_dir/` (layout in
   [Output layout](../../../test/performance/README.md#output-layout), `--precmd nsys` rows).
   `--data-source duckdb` profiles the native `.duckdb` scan; see `--help` for input defaults
   and other options.
2. Non-profiled run: `pixi run python test/performance/performance_test.py` with the same
   inputs (`--engine gpu`, or `--engine both --validation` to compare against DuckDB). See
   [Running Benchmarks](../../../test/performance/README.md#running-benchmarks) for flags and
   [Output layout](../../../test/performance/README.md#output-layout) for `csv/runtimes.csv`
   and the per-query logs.

Use the non-profiled timings to decide whether performance changed, and the profiled data to
explain why (kernel times, operator attribution, occupancy, memory patterns).

### Workflow B: Generate Report from Existing Profiles

`bash test/performance/nsys_report.sh --profile-dir <path_to_profiles>`

### Workflow C: Quick Analysis (no archival)

`bash test/performance/nsys_analyze.sh <sqlite_file_or_dir> [query_numbers...]` prints the
analysis to stdout without creating a report directory.

### Workflow D: Compare Two Existing Reports

`bash test/performance/nsys_compare.sh <baseline_report_dir> <current_report_dir> [--threshold PCT]`
(or `nsys_report.sh --compare <baseline>`, which writes `comparison.md`). It flags
REGRESSION/IMPROVED beyond the threshold, FIXED/BROKEN for queries that changed pass/fail
state, and any increase in during-query `cudaMalloc` counts.

It compares `summary.json`, i.e. profiled timings. Use it to spot large changes, then confirm
with `csv/runtimes.csv` from non-profiled `performance_test.py` runs before concluding a real
regression or improvement.

## Before Running

- Use supplied paths and valid documented defaults. Look for existing profiles, datasets and
  config before asking for paths; ask when the intended input remains ambiguous. Do not
  generate expensive datasets without authorization.
- Check Sirius logs for GPU fallback and errors before attributing timings to GPU execution. A
  result file alone is not evidence of GPU execution; report when the evidence is unavailable.
- Report the exact invocation and effective config path for new runs, including a derived
  config path if one was written.
- Profiling runs with the default configuration when `SIRIUS_CONFIG_FILE` is unset; set it when
  the run must be reproducible or compared. The report records it in `metadata.json`, or
  `unknown` when unset.

## Reading the Report

Report scope varies by section. The query window is the span of domain-0 NVTX ranges (see the
domain caveat below). Execution Time Breakdown splits the trace into init, window and cleanup.
CUDA Runtime API Hotspots and Host Memory Allocation are limited to the window; the cudaMalloc
counts and Init/Cleanup Overhead classify calls as before, during or after it. Kernel, memcpy,
memset, sync and stream sections, and `summary.json`'s `gpu`/`memory` totals other than
`cuda_malloc_during_query`, cover the whole capture, so init transfers and kernels count as query
work; GPU utilization divides that whole-capture kernel time by domain-0 spans. Kernel attribution
uses domain-0 operator ranges. Without domain-0 ranges there is no window: phase attribution is
unavailable, although `cuda_malloc_during_query` reads 0 and the phase table labels every call
`during_query`. The section list is in `report.md` itself.

For thresholds and meaning of occupancy limiters, bandwidth, utilization percentages, host and
device allocation, register spill, NVTX domains and operator attribution, read
[references/interpretation.md](references/interpretation.md). Operator semantics are in
[docs/super-sirius/operators.md](../../../docs/super-sirius/operators.md).

Cold vs hot: the first iteration is cold (I/O, JIT); later iterations are hot. A large gap
points at I/O/JIT overhead, a small gap at compute. Use non-profiled timings for this.

## What to Look For

1. **Where query time goes**: operator time vs query span. Large gaps are sync waits, memcpy or
   CPU orchestration.
2. **GPU utilization**: compare `kernel_pct_of_query` between runs of the same setup; it is skewed
   (see the interpretation reference).
3. **Occupancy hotspots**: low-occupancy kernels that consume significant GPU time.
4. **Memory transfers**: pageable transfers are orders of magnitude slower than pinned.
5. **Host allocation**: `cudaHostAlloc` during the query window.
6. **Cold vs hot delta**.
7. **Stream utilization**: busy% distribution across streams.
8. **Register spill**: any kernel with `local_bytes_per_thread > 0`.
9. **Operator attribution**: which operators consume the most GPU time; focus there.
10. **OOM failures**: queries failing with `std::bad_alloc` need memory optimization.
11. **cudaMalloc during query**: should be 0 on warm runs; nonzero means a pool bypass.

## Output Format

Present findings in a structured way:
- Start with a high-level summary (pass/fail, total times, report location).
- Identify the top 3-5 bottlenecks; for each, explain what it means and potential causes.
- Compare cold vs hot when relevant, labeling whether timings are profiled or non-profiled.
- When comparing reports, highlight regressions and improvements and note that profiled
  timings include nsys overhead; recommend non-profiled validation if not already done.
- When analyzing a single query deeply, walk the timeline: I/O -> operators -> kernels ->
  output.
