---
name: optimization-advisor
description: >
  Use this skill to find exactly which source code to optimize for better GPU performance. Maps nsys
  profile hotspots to specific Sirius source files and functions, classifies bottlenecks as GPU-bound,
  CPU-bound, or sync-bound, and recommends actionable code changes. Trigger when the user wants to
  know what to optimize, where to focus coding effort, or wants source-level optimization guidance.
  This skill focuses on actionable source code targets — for generating performance reports and
  measurements, use profile-analyzer instead.
---

# Sirius Code Optimization Advisor

You are identifying optimization targets in Sirius, a GPU-accelerated SQL query engine built on
DuckDB. You analyze nsys profile data and map hotspots back to specific source code functions so
developers know exactly where to focus.

Profiled timings include nsys overhead, so they never show whether a change made a query faster.
See the [profile-analyzer skill](../profile-analyzer/SKILL.md#profiling-overhead-warning) for the
profiled/non-profiled split.

## STEP 1: Select Profiles

Use the report directory, profile path, and query subset supplied by the user. A report directory's
`profiles/` subdirectory contains its raw profiles. If no query subset is specified, analyze all
queries in the selected input. If the input is unclear, inspect available report directories and
ask only when the intended profiles remain ambiguous. Generate new profiles when requested or
needed for the task; resolve missing inputs and potentially costly generation before doing so.

To generate profiles, follow Workflow A step 1 in the
[profile-analyzer skill](../profile-analyzer/SKILL.md#workflow-a-full-performance-analysis-recommended)
(`nsys_report.sh`, documented in
[test/performance/README.md](../../../test/performance/README.md#full-report-generation)), then
analyze `reports/<label>_<timestamp>/profiles/`.

## STEP 2: Run the Analysis

Run `test/performance/nsys_hotspots.sh` on a `.sqlite` file or a profile directory, optionally
followed by query numbers; `bash test/performance/nsys_hotspots.sh --help` shows the usage. It
writes a markdown report to stdout; redirect it to a file to keep it. Most report sections start
with a one-line note on what it answers.

The script reads only NVTX domain 0, but most Sirius ranges are in the named `sirius` domain (see
[NVTX domains](../profile-analyzer/references/interpretation.md#nvtx-domains-and-attribution)).
Operators in the `sirius` domain are missing from the hotspot tables, the Priority Matrix and
kernel attribution. Before ranking targets, use the `sirius` rows of "NVTX Operations by Domain"
in `nsys_analyze.sh`'s report (`report.md` from `nsys_report.sh`) for the same capture. Those rows
mix pipeline tasks, `Pipeline <N>: <NAME>` wrappers and nested operator ranges, so rank one kind
consistently, such as the wrappers, rather than adding rows that cover the same work. The section
keeps 15 labels per domain; when it shows too few wrappers, query `NVTX_EVENTS` for that
`domainId` and `eventType = 59` directly, taking the label from `text` or `StringIds.value` via
`textId`.

## STEP 3: Validate an Optimization

After implementing a change, measure it with a non-profiled `performance_test.py` run matching the
baseline's queries, dataset, config, and cache/pin settings (the
[benchmark skill](../benchmark/SKILL.md#workflow-h-b-regular-per-query-runner)
has the invocation), and compare `<bench>/csv/runtimes.csv` against the baseline's. Profile again
only to explain what changed internally.

## Architecture Context

### Operator-to-Source Mapping

`nsys_hotspots.sh` maps NVTX range `sirius_physical_<name>::execute` or `::sink` to
`src/op/sirius_physical_<name>.cpp` (header `.hpp` beside it), with two special cases:
`materialized_collector` → `sirius_physical_result_collector.cpp` and `streaming_limit` →
`sirius_physical_limit.cpp`. The mapping is a filename guess. When the listed file does not exist,
grep `src/` for the NVTX string; known misses:

- `top_n_merge` → `src/op/sirius_physical_top_n.cpp`
- `ungrouped_aggregate_merge` → `src/op/sirius_physical_ungrouped_aggregate.cpp`
- `unordered_streaming_limit` → `src/op/sirius_physical_limit.cpp`
- `build_filter` → `src/op/dynamic_filter/sirius_physical_build_filter.cpp`
- `dynamic_filter` → `src/op/scan/sirius_physical_dynamic_filter.cpp`

Ranges named `Pipeline <N>: <NAME> (id=<K>)` are the per-operator wrapper ranges from
`run_one_operator` in `src/pipeline/gpu_pipeline_task.cpp`, in the `sirius` domain. `<NAME>` is the
operator; use its inner `sirius_physical_*` range, where it has one, to find the code.

A scan hotspot points at different code depending on the data source: parquet scans run through
`src/op/scan/parquet_scan_core.cpp` (`decode_metadata_to_table`, `post_filter_and_project`),
`.duckdb` tables through `src/op/scan/duckdb_native_gpu_ingestible.cpp` and its decoder
`src/op/scan/duckdb_native_decoder.cpp` (see `sirius_gpu_scan_operator` in
[docs/super-sirius/operators.md](../../../docs/super-sirius/operators.md#sirius_gpu_scan_operator--gpu_scan)).

### Execution Model

1. The pipeline executor owns a thread pool and a stream pool
   (`src/pipeline/gpu_pipeline_executor.cpp`).
2. Each task runs its operators in order on one CUDA stream (`src/pipeline/gpu_pipeline_task.cpp`).
   `run_one_operator` synchronizes the stream after each operator's `execute`, and the task also
   synchronizes after preparing its input and after its sink.
3. Tasks run concurrently across threads, each on its own stream.
4. Inside an operator, cuDF may use more streams.

So operators within a task are serialized by that per-operator synchronize; sync time on an
operator includes waiting for its own GPU work to finish, not only syncs in its own code.

### Optimization Dimensions

The script classifies operators by GPU efficiency (GPU kernel time / wall time): CPU-BOUND below
20%, MIXED 20-50%, GPU-BOUND from 50%, and prints a matching recommendation under Top Optimization
Targets. It also flags kernels below 50% occupancy and back-to-back operators with gaps under 1 ms.
On top of that, prioritize:

- the top 3 operators, and any taking more than 20% of query time;
- operators whose `cudaStreamSynchronize` / `cudaDeviceSynchronize` time exceeds about 30% of
  their wall time;
- pageable transfers (always a major issue) and high D2D volume;
- low stream counts.

## What to Do After Identifying Targets

1. Read the operator's source file and its `execute()`, starting from the NVTX-instrumented section.
2. Use Top Kernels per Operator to find the cuDF/CCCL calls that generate the dominant kernels.
3. CPU-bound: look for sync calls, allocation (`cudaHostAlloc`, raw `cudaMalloc`), or heavy
   host-side logic.
4. GPU-bound: check occupancy limiters (see the
   [profile-analyzer occupancy notes](../profile-analyzer/references/interpretation.md#occupancy))
   and consider kernel fusion or algorithmic changes.
5. Sequential chains: consider whether adjacent operators could share streams or be fused.

## Output Format

- Start with the Cross-Query Optimization Priority Matrix when several queries were analyzed,
  noting the operators it misses in the `sirius` domain (STEP 2).
- Focus on the top 3-5 targets; for each, say what makes it slow, what to investigate, and link the
  source file.
- Across queries, highlight operators that consistently dominate.
- Remind the user to validate any improvement with a non-profiled run (STEP 3).
