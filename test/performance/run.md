# TPC-H and scale_bench Performance Testing

Benchmarking tools for comparing DuckDB (CPU) vs Sirius (GPU). The Python runner
supports TPC-H and scale_bench; the legacy shell runners below remain TPC-H-specific.

## Prerequisites

1. Build the project:
   ```bash
   pixi run make -j12
   ```

2. Ensure a Sirius config file exists. The binary looks for config in this order:
   1. `SIRIUS_CONFIG_FILE` environment variable (explicit path)
   2. `./sirius.yaml` in the current working directory
   3. `~/.sirius/sirius.yaml` in the user's home directory

3. Ensure parquet data exists (auto-generated if missing via `generate_tpch_data.sh`).
   - On the GB300 machine, the SF1000 dataset is at `/home/nvidia/tpch_parquet_sf1000`.

For `generate_tpch_data.sh --format duckdb`, keys use `INTEGER` until their full
dataset range requires `BIGINT`, matching tpchgen-rs's Parquet defaults. Each key
family widens across all tables together: order keys at integer SF358, part keys
at SF10,738, customer keys at SF14,317, and supplier keys at SF214,749. Nation and
region keys stay `INTEGER`. Clustered DuckDB datasets use the same widths.
Regenerate existing datasets to apply the new types.

## Generating local Iceberg tables

Generate the reference TPC-H Parquet data first, then write an Iceberg V2 warehouse:

```bash
pixi run bash test/performance/generate_tpch_data.sh 1 --format parquet
pixi run python test/performance/generate_tpch_iceberg.py \
  test_datasets/tpch_parquet_sf1 test_datasets/tpch_iceberg_sf1
```

An existing Parquet dataset can be passed directly to the second command. All eight
tables are required. Supported layouts are `table.parquet`, `table/*.parquet`,
`table_*.parquet`, or `table.N.parquet`; mixing layouts for one table is rejected.
The output must be a new directory. An interrupted run leaves partial output for
inspection; use a fresh directory when retrying.

The writer uses the existing Python and PyArrow in the Pixi development
environment. PyIceberg's `sql-sqlite` extra supplies SQLAlchemy for the local
SQLite catalog. Writing the tables needs no GPU or Sirius build.

Each table gets its own `data/` and `metadata/` directories. PyIceberg rewrites
the input into Parquet with Iceberg field IDs, preserving the source column types
and values, including dates, decimals and adaptive key widths. The warehouse owns
the new files. Source Parquet files are unchanged and are no longer needed to read
the Iceberg tables. `--batch-rows` (default 1,000,000) controls rows per write batch;
each batch is appended as a snapshot. The final snapshot includes all batches.

`dataset.json` records the source files, row counts, writer versions, metadata
paths and final snapshot IDs. `create_views.sql` loads the DuckDB Iceberg extension
and creates the eight TPC-H views over their table directories. Each directory's
`metadata/version-hint.text` points to the committed metadata.

```sql
.read test_datasets/tpch_iceberg_sf1/create_views.sql
SELECT sum(l_extendedprice * l_discount) FROM lineitem;
```

Use this in the DuckDB shell after loading Sirius; `iceberg` must already be installed
for that DuckDB build. Generated paths are absolute: regenerate if the warehouse moves.
Use the Iceberg benchmark below to compare results and timings.

## Running Benchmarks

All commands run from the **project root** directory.

### scale_bench with the shared Python runner

Select `--benchmark scale_bench` for named queries over an existing local
Parquet dataset. TPC-H remains the default; do not supply `--scale-factor` for
scale_bench. TPC-DS uses the same runner with `--benchmark tpcds`; see the
TPC-DS section of `README.md`.

```bash
pixi run python test/performance/performance_test.py \
    --benchmark scale_bench --input /path/to/dataset \
    --queries gb2,workflow --engine gpu --iterations 3 \
    --config /path/to/sirius.yaml --temp-dir /scratch/scale_work \
    --output /path/to/results
```

Omit `--queries` or use `all` for all eight workloads. The default result format
is `fingerprint`, which excludes nested output columns. Use `--engine both
--validation` for CPU/GPU comparison with the documented fingerprint and
PageRank validation limits. Full `rows` and `parquet` output have different
materialization costs; graph workloads reject Parquet output.

Workflow writes prepared table C outside query timing. `--temp-dir` is a parent
for an owned child, automatically removed with graph intermediates after the
run; it is separate from retained Parquet result exports. See the
[scale_bench guide](README.md#scale_bench) for input layout, named queries,
cleanup/crash handling, timing boundaries and unsupported options. Pinning,
concurrency and external profiling wrappers are not supported for this family.

### Read-only concurrent queries

This section applies to TPC-H.

`performance_test.py --concurrency N` runs N client streams in **one shared database and
Sirius runtime**, without refresh operations. Each stream has its own connection and at most
one outstanding query. It consumes the result before submitting the next query.
`--concurrency-mode` selects how work is assigned:

- `identical` (default): each stream runs every selected query on every iteration.
- `cooperative`: streams share one queue in `--queries` order. Each selected query runs
  **once per iteration across all streams**. Initially, stream 1 takes the first query,
  stream 2 the second, and so on; thereafter the next available stream takes the next
  queued query. Stream assignments after the first request depend on completion timing.

The default `--concurrency 1 --concurrency-mode identical` retains the existing serial
runner and output format. Cooperative mode also supports one stream, using the concurrent
runner's timing, validation and output format.

Client concurrency and Sirius admission are independent. For example, this configuration
admits two GPU queries at a time:

```yaml
sirius:
  max_concurrent_queries: 2
```

Run four clients against it, with validation:

```bash
pixi run python test/performance/performance_test.py \
  --input test_datasets/tpch_sf10.duckdb --data-source duckdb \
  --config /path/to/sirius.yaml \
  --engine both --queries 1,6 --iterations 3 \
  --concurrency 4 --stream-order permuted --validation
```

The benchmark never changes `max_concurrent_queries`. In identical mode, each engine performs
`concurrency * selected_queries * iterations` executions: 24 per engine in this example.
CPU and GPU phases run separately, at the same client concurrency. This is a read-only
throughput experiment, not an official TPC-H Power/Throughput score.

To distribute queries 1–10 between three streams instead of repeating them in every stream:

```bash
pixi run python test/performance/performance_test.py \
  --input test_datasets/tpch_sf10.duckdb --data-source duckdb --scale-factor 10 \
  --config /path/to/sirius.yaml \
  --engine both --queries 1-10 --iterations 1 \
  --concurrency 3 --concurrency-mode cooperative --validation
```

This performs **10 executions per engine**, rather than 30. With three iterations, it
performs 30, rather than 90. The shared queue contains one full pass per iteration, placed
back-to-back; there is no iteration barrier, so a worker may start the next pass while
another worker finishes the previous one. Initial requests are assigned in stream order,
but thread scheduling can change the order in which SQL execution actually begins.
When there are more streams than total requests, unused streams finish without querying.

In identical mode, **only `--stream-order` controls query ordering**:

- `permuted` (default): deterministic TPC-H stream permutations filtered to selected queries.
  The recorded stream orders are authoritative; permutations wrap after the available table.
- `same`: every stream follows the order supplied in `--queries`.

Cooperative mode always uses `--queries` order; `--stream-order same` is accepted and
`--stream-order permuted` is rejected.

In identical mode, each stream completes a full pass before its next iteration. There are
no barriers between queries or iterations in either mode. A common start barrier follows
connection setup and pinning. Up to N requests are outstanding; the number falls as work
finishes. Increasing concurrency increases total work only in identical mode. Compare
queries/second and latency, as well as elapsed time.

| Option | Concurrent behavior |
|---|---|
| `--mode isolated/sequential/grouped` | Rejected when explicitly supplied. Use `--stream-order`. |
| `--profile cold` | Rejected: per-query cache reset conflicts with overlap. |
| `--profile hot/lukewarm` | Cache settings apply; their serial query ordering does not. Both retain a shared LRU cache, and neither guarantees residency under contention. |
| `--pin gpu/host/parquet` | One union pin of the selected queries' columns before timing; unpin after all streams finish. Per-query pin/unpin is disallowed. The union can need more memory than serial per-query pinning. |
| `--pin-after-iteration` | Nonzero values rejected. No maintenance transitions during the measured workload. |
| `--compression-plan-dir` | Supported for GPU/HOST pins during untimed preparation. |
| `--precmd nsys/gdb`, `--nsys-profile` | Rejected: their per-query subprocess model does not share a runtime. |
| `--duckdb-profiling` | Unique per-stream/query/iteration profiles. Adds instrumentation overhead. |
| `--query-timeout` | Seconds from request submission through result fetch, including admission waiting. Default 90; 0 disables. |
| `--run-timeout` | Whole child-process deadline including setup, all engine phases, validation and cleanup. Default 3600 seconds; 0 disables. The supervisor kills the complete runtime on expiry. |
| `--validation-memory-limit-mb` | Measured-result capture budget in MiB, default 1024. Exceeding it fails the run instead of silently dropping checks. |

All GPU worker connections disable CPU fallback so failed GPU work cannot silently become a
successful CPU measurement. Workers verify that policy before the start barrier. After the child
exits and logs flush, the supervisor requires an attributed successful GPU execution window for
each successful measured GPU request. A cleanup window alone does not certify SQL success.
Before launching the child, the supervisor sets its `SIRIUS_LOG_BACKEND=spdlog` and
`SIRIUS_LOG_DIR` to the run's `log_dir/`. It preserves `SIRIUS_LOG_LEVEL=trace/debug/info`
and replaces less verbose levels with `info`, so the audit has the required evidence from
startup. These overrides apply only to the GPU benchmark child; CPU-only runs and the caller's
logging environment are unchanged. Effective values are recorded in `metadata.json` under
`gpu_audit_logging`. Log attribution runs once in the supervisor, after child exit, outside the
child's `--run-timeout`. Missing evidence (including CPU execution with `SIRIUS_DISABLE=1`)
still fails the run and marks those requests as errors.

`SIRIUS_PRE_SQL` is rejected by the concurrent runner with `--engine gpu/both`, including
single-client cooperative runs: worker sessions do not inherit root session options, and
arbitrary maintenance SQL cannot safely be replayed on every worker. Serial runs retain this
setup mechanism. CPU-only concurrent runs do not apply it.

Ordinary errors are recorded and other requests continue; failures,
timeouts, incomplete streams and validation mismatches make the final command exit nonzero.
The whole-run watchdog also bounds native hangs that connection interruption cannot resolve.

#### Validation and results

Without `--validation` or `--duckdb-results`, results are consumed in bounded fetch chunks and
discarded. No result files or accumulated result rows are retained. With validation enabled,
**every measured execution** is captured in memory, then written and compared after timing;
queries are not re-executed for validation. A bad intermediate iteration cannot be overwritten
by a later good result. Capture accounting includes Python row/value sizes and conservative
container overhead; it is not a process-RSS limit and does not bound native buffers or comparison
workspace. Capturing rows adds client overhead, so compare runs with the same validation setting.

`--validation` requires `--engine both`. Alternatively, `--engine gpu --duckdb-results <run>`
validates against existing CPU results and automatically enables capture. References produced
by a validated concurrent run include canonical `duckdb/q<N>/result.txt` files for reuse.
The comparator checks row multisets, duplicate counts, exact non-float values and the existing
absolute float tolerance; it does not check ORDER BY semantics.

New references carry SQL hashes and input file size/mtime fingerprints; incompatible references
are rejected. Legacy references without provenance are accepted with an explicit notice.
Fingerprints are not content hashes. Keep inputs unchanged; remote S3 object contents cannot be
verified by this local manifest. S3 retains the existing GPU-only/no-pinning restrictions and
needs externally supplied matching references for validation.

CPU runs first under `--engine both` and can warm the OS cache. The initial best-effort cache
drop occurs once before the phases, with no resets during overlap. Use a GPU-only run with
reused references when you want to avoid running a CPU baseline immediately before measurement.

#### Concurrent output (schema version 2)

- `metadata.json`: client concurrency and mode, configured admission limit, exact stream orders
  in identical mode or the shared query order in cooperative mode,
  effective config path, input/query fingerprints and final process status.
- `concurrent_config.yml`: frozen effective Sirius configuration, when a config was found.
- `csv/concurrent_runtimes.csv`: one row per attempted request, including stream, query,
  iteration, sequence, relative start/end, latency, row count, status and error.
  This records the actual worker assignments in cooperative mode; CPU and GPU assignments
  may differ because their query completion times differ. `iteration` identifies the pass
  through the shared query set; `sequence` is the request number within that stream.
- `concurrent_summary.json`: expected/submitted/successful/failed/not-submitted counts,
  timeouts, workload elapsed time, successful queries/second, latency median/p95 and sample
  counts, per-stream completion times and validation status. Failed runs are explicitly marked.
- `validation.csv`: one verdict per captured execution, when requested.
- `<engine>/stream<S>/q<Q>/result_iter<I>.txt`: measured results, only with validation.
- `duckdb/stream<S>/q<Q>/profile_iter<I>.json`: optional CPU profiles.
- `sirius/execution_logs/readonly_s<S>_q<Q>_i<I>.log` and `log_index.json`: lines attributed by
  instance/connection/query/window identity. Original shared logs retain unattributed lines.

Latency includes admission waiting and result consumption. Workload elapsed time runs from the
common barrier release through the last result/error, so throughput includes client scheduling,
logging and between-request overhead. It is **not** the sum of individual latencies. Legacy serial
summary/log-splitting tools are not used for these artifacts. Partial request CSVs survive a
watchdog timeout; metadata and the summary mark the run failed.

Harness regression tests:

```bash
pixi run python -m unittest discover -s test/performance -p test_concurrent_benchmark.py
```

### Full benchmark with validation (recommended)

`benchmark_and_validate.sh` runs all 22 TPC-H queries, compares Sirius vs DuckDB results for correctness, and produces a timestamped run directory.

```bash
# Basic usage (uses ~/.sirius/sirius.yaml, both engines, dataset from test_datasets/)
./test/performance/benchmark_and_validate.sh 100

# With explicit options
./test/performance/benchmark_and_validate.sh \
  --config ~/.sirius/sirius.yaml \
  --parquet-dir /path/to/tpch_parquet_sf1000 \
  --engines "sirius duckdb" \
  1000

# Sirius only (skip DuckDB baseline)
./test/performance/benchmark_and_validate.sh \
  --config ~/.sirius/sirius.yaml \
  --parquet-dir /path/to/tpch_parquet_sf1000 \
  --engines sirius \
  1000

# Regenerate report from an existing run
./test/performance/benchmark_and_validate.sh --report runs/<run_dir>
```

Run the same benchmark on local Iceberg tables with:

```bash
pixi run bash test/performance/benchmark_and_validate.sh --data-source iceberg 1
```

This uses `test_datasets/tpch_iceberg_sf1` by default. Pass `--iceberg-dir` to reuse
a different generated warehouse. If the warehouse does not exist, the benchmark
prepares the source Parquet and generates Iceberg once before running either engine.
`--parquet-dir` selects the source Parquet for generation. Use a fresh output path
if a previous generation left an incomplete warehouse.

Both engines use the same saved `create_views.sql`. Keep the warehouse unchanged
between runs. Each engine uses one session by default and Sirius allows CPU fallback.
The DuckDB Iceberg extension must already be installed for that build.

Options:
- `--config <path>` — Sirius config file (default: `~/.sirius/sirius.yaml`)
- `--data-source <source>` — `parquet` (default), `iceberg`, `duckdb`, or `duckdb-native`
- `--parquet-dir <path>` — parquet dataset directory (default: `test_datasets/tpch_parquet_sf<SF>`)
- `--iceberg-dir <path>` — Iceberg warehouse directory (default: `test_datasets/tpch_iceberg_sf<SF>`)
- `--engines <list>` — space-separated engine list (default: `"sirius duckdb"`)
- `--pinning-mode none|per-query|pinned-hot` — Sirius-only parquet pinning mode. `per-query` pins each query's referenced columns around that query block; `pinned-hot` pins the union of referenced columns once before the single-session run and unpins after all queries.

Each run creates a directory under `runs/<timestamp>_sf<SF>_2iter/` containing:
- `run_info.txt` — git branch/revision, tree clean/dirty, build freshness, hostname, memory, CPUs, GPUs, filesystem read benchmark
- `run_info.patch` — full git diff when tree is dirty
- `sirius_config.yaml` — copy of the Sirius config used
- `sirius/` and `duckdb/` — per-engine logs, per-query results and timings
- `validation.csv` — per-query match/error status
- `comparison.txt` — cold/warm timing table with speedup ratios
- `timings.csv` — long-format iteration runtimes (engine,query,iteration,runtime_s)

**Note:** Both engines use `sirius-duckdb/build/release/duckdb`. The Sirius runner loads the extension explicitly; the DuckDB baseline leaves it unloaded and runs on CPU.

### Validating against stored TPC-H answers

TPC-H runs can validate against stored expected answers instead of a DuckDB run: the folder the
distributed runs use (`q01.parquet` to `q22.parquet` with a `manifest.json`, see
[distributed/README.md](distributed/README.md)). That is how scale factors too large for a CPU run
are validated.

```bash
python test/performance/performance_test.py --engine gpu --input <dataset> --scale-factor 10000 \
  --config <sirius.yaml> --expected <REF>
```

The answers are written as Parquet, and every iteration is compared with
`expected_answers.compare_parquet()`, as `distributed/bench.py` does: columns by position, floats
within a relative 1e-6. When Q3's or Q18's expected answer fills its `LIMIT`, rows tied with the
last one are compared on the sort keys only; shorter answers are compared in full.

- The manifest must name the run's `--scale-factor`, a whole number, and query set; the run stops
  before the first query otherwise.
- A query is an `error` in `validation.csv` when a run of it failed (`--keep-going`), an iteration
  wrote no answer, or an answer could not be read; `validation` when an answer differs. What is
  wrong is written to `sirius/q<N>/validation.txt`, and the run exits nonzero.
- It cannot be combined with `--duckdb-results` or the concurrent runner.

### Running individual queries

`run_tpch_parquet.sh` is the legacy TPC-H shell runner used by
`benchmark_and_validate.sh`. It runs queries in a single DuckDB session with
2 iterations each and can auto-generate missing TPC-H datasets. The Python
runner above requires existing inputs and is also the entry point for scale_bench.

```bash
# Run Sirius on queries 1-22
SIRIUS_CONFIG_FILE=~/.sirius/sirius.yaml \
  ./test/performance/run_tpch_parquet.sh sirius 100 $(seq 1 22)

# Run DuckDB baseline (no config needed)
./test/performance/run_tpch_parquet.sh duckdb 100 $(seq 1 22)

# Run specific queries with custom parquet directory
SIRIUS_CONFIG_FILE=~/.sirius/sirius.yaml \
  ./test/performance/run_tpch_parquet.sh --parquet-dir /data/tpch sirius 100 1 3 6

# Run Sirius with union-pinned hot cache across the query stream
SIRIUS_CONFIG_FILE=~/.sirius/sirius.yaml \
  ./test/performance/run_tpch_parquet.sh --pinning-mode pinned-hot --iterations 5 sirius 100 $(seq 1 22)
```

Environment variables:
- `SIRIUS_CONFIG_FILE` — path to Sirius config (required for sirius engine; unset automatically for duckdb engine)
- `TIMING_CSV` — path to write per-query timing CSV (optional)
- `OUTPUT_DIR` — directory for structured output (set by `benchmark_and_validate.sh`)

### Generating telemetry

Telemetry is controlled by the Sirius YAML config used for the run. Enable Quent
export and choose the output directory. NVTX capture is off by default; set
`enable_nvtx: true` to include NVTX ranges in the Quent output:

```yaml
sirius:
  telemetry:
    enable_quent: true
    enable_nvtx: true
    output_directory: telemetry_data
    engine_name: siriusDB
```

`run_tpch_parquet_and_generate_telemetry.sh` runs TPC-H queries in Sirius,
labels each `(query, iteration)` pair with `sirius_set_query_label`, and writes
Quent NDJSON files to `sirius.telemetry.output_directory`.

```bash
pixi run -- ./test/performance/run_tpch_parquet_and_generate_telemetry.sh \
  --iterations 1 \
  --parquet-dir /data/tpch/sf100/p16/zstd-8/ \
  100
```

The final `100` is the TPC-H scale factor. If no query numbers are provided,
all 22 queries are run; append query numbers to limit the run, for example
`100 1 6 9`.

The script uses `test/performance/tpch_telemetry_sirius.yaml` by default.
That config only enables telemetry, so pass `--config <path>` when the workload
also needs custom memory, executor, scan-cache, or operator settings:

```bash
pixi run -- ./test/performance/run_tpch_parquet_and_generate_telemetry.sh \
  --config ~/.sirius/sirius.yaml \
  --iterations 1 \
  --parquet-dir /data/tpch/sf100/p16/zstd-8/ \
  100 1 6 9
```

The custom config is used as-is, so it must include
`sirius.telemetry.enable_quent: true`.

Query labels are optional but make the Quent UI easier to navigate. They can be
set in either of two ways:

```sql
-- Applies to the next Sirius query, including transparent plain-SQL execution.
CALL sirius_set_query_label('tpch_q1_iter1');
SELECT *
FROM lineitem
WHERE l_orderkey < 100;

-- Inline label for an explicit gpu_execution call.
CALL gpu_execution(
  'SELECT * FROM lineitem WHERE l_orderkey < 100',
  query_label = 'tpch_q1_iter1'
);
```

The telemetry helper script uses `sirius_set_query_label` so plain SQL queries
keep the same execution path as the normal TPC-H runner.

Start the Quent analyzer server over the telemetry directory:

```bash
pixi run quent
```

The `quent` Pixi task defaults to `telemetry_data` and runs the telemetry server
with the UI enabled. If the config writes telemetry somewhere else, pass that
path as the task argument:

```bash
pixi run quent /path/to/telemetry_data
```

Open `http://localhost:8080` and select the captured Sirius engine/query.

## Query Files

- `tpch_queries/q*.sql` — the 22 TPC-H queries with the validation parameters (DuckDB's
  `tpch_queries()`); the runners set Q11's fraction for the scale factor

## Sirius Configuration

The Sirius config file (e.g. `~/.sirius/sirius.yaml`) controls:
- **GPU memory**: `usage_limit_fraction`, `reservation_limit_fraction`, `downgrade_trigger_fraction`, `downgrade_stop_fraction`
- **Host memory**: `capacity_bytes`, `initial_number_pools`, `pool_size`, `block_size`
  - Initial allocation = `initial_number_pools * pool_size * block_size`
- **Thread pools**: `pipeline`, `task_creator`, `downgrade` thread counts
- **Operator params**: `scan_task_batch_size`, `hash_partition_bytes`, `concat_batch_bytes`
- **Telemetry**: `telemetry.enable_quent`, `telemetry.output_directory`, `telemetry.engine_name`

### Example config (GB300, SF1000)

```yaml
sirius:
  topology:
    num_gpus: 1
  memory:
    gpu:
      usage_limit_fraction: 0.9
      reservation_limit_fraction: 1.0
      downgrade_trigger_fraction: 0.8
      downgrade_stop_fraction: 0.6
    host:
      capacity_bytes: 471200000000       # ~471 GB
      initial_number_pools: 785
      pool_size: 512
      block_size: 1048576                # 1 MB
  executor:
    pipeline:
      num_threads: 4
    downgrade:
      num_threads: 1
    task_creator:
      num_threads: 6
  operator_params:
    scan_task_batch_size: 5368709120       # 5 GB
    max_sort_partition_bytes: 0            # 0 = auto (33% GPU memory)
    hash_partition_bytes: 5368709120       # 5 GB
    concat_batch_bytes: 5368709120         # 5 GB
  telemetry:
    enable_quent: true
    output_directory: telemetry_data
    engine_name: siriusDB
```
