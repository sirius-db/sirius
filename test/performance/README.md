# TPC-H, TPC-DS and scale_bench Performance Testing

This directory contains benchmarking, profiling, and performance testing tools for comparing DuckDB (CPU) vs Sirius (GPU) on TPC-H, TPC-DS and scale_bench queries at various scale factors. `performance_test.py` runs all three (`--benchmark tpch|tpcds|scale_bench`, default `tpch`).

## scale_bench

The primary Python runner also supports `--benchmark scale_bench`. Omitting
`--benchmark` keeps the existing TPC-H behavior (see [TPC-DS](#tpc-ds) for
`--benchmark tpcds`); the legacy runner shell scripts in this directory remain
TPC-H-specific.

```bash
pixi run python test/performance/performance_test.py \
    --benchmark scale_bench --input /data/scale_dataset \
    --queries gb2,workflow --iterations 3 --engine gpu \
    --config /path/to/sirius.yaml \
    --temp-dir /scratch/scale_work --output /data/benchmark_results
```

Use `--engine both --validation` to compare CPU and GPU results, or `--engine cpu`
for a CPU-only run. No TPC-H `--scale-factor` is needed or accepted for this
benchmark. `--queries all` (also the default) selects:

- `sort1`: all table-A rows ordered by `col_a`.
- `sort2`: all table-A rows ordered by all five columns.
- `gb1`: `col_a, count(*)`, grouped by `col_a`.
- `gb2`: all five table-A columns and `count(*)`, grouped by all five columns.
- `join1`: A LEFT JOIN B on the four recorded key pairs.
- `workflow`: four chained LEFT JOINs through B, prepared C, D, and E, excluding
  the right-hand join keys from the output.
- `bfs`: directed `col_b -> col_d` edges, root 1000, expanding until no new
  vertices remain.
- `pagerank`: ten iterations over an unordered sample of at most 10,000 edges,
  restart probability 0.15 and initial mass at the first sampled source vertex.

Queries and exact expected column types are defined in `scale_bench.py`.
Only the inputs required by the selected queries are opened. They are
Parquet-backed views, discovered under these directories in `--input`:

```text
temp_forced_table_a/*.parquet -> table_a
temp_table_b/*.parquet        -> table_b
temp_forced_table_c/*.parquet -> table_c
temp_forced_table_d/*.parquet -> table_d
temp_forced_table_e/*.parquet -> table_e
```

Schema checks precede execution. Table A has four BIGINT columns (`col_a` through
`col_d`) and one VARCHAR (`col_e`). C contains INTEGER lists; E contains VARCHAR
lists. The other tables mix scalar integer and string columns. Files, sizes,
observed schemas, preparation time and effective fingerprint SQL are retained
in the existing run metadata. A single-node shuffle substitute is not included.

### Result formats and timing

`scale_bench` defaults to `--result-format fingerprint`, returning one summary
row containing count, numeric sums and VARCHAR-length sums. Nested columns are
excluded and recorded in metadata. This is not exhaustive value or output-order
validation; payloads unused by these aggregates can be pruned by the optimizer.
TPC-H still defaults to `--result-format rows`.

Use `--result-format rows` to materialize the complete result through the client
path, or `--result-format parquet` for the existing per-iteration Parquet export
path. Full outputs can be enormous. Parquet mode supports the six SQL queries;
select them explicitly instead of `all`. GPU exports must pass the existing
cuDF-writer attribution check. The export includes query and writer time, and is
kept under the benchmark output directory, separate from temporary inputs.

Table-C preparation, connection initialization, fetching Python rows, output
validation and cleanup are outside query timing. BFS/PageRank execution includes
their iterative GPU SELECTs and CPU intermediate table writes/checkpoints, plus
the final result SELECT. These algorithms use a private persistent work database
per engine. Their state is initialized again for every iteration. GPU fallback
is disabled for this workload. CPU fixtures do not establish GPU support.

CPU/GPU validation compares scalar fingerprints or full rows for deterministic
queries. PageRank's unordered sample can differ between executions: every run
checks finite/nonnegative ranks, normalized rank mass, unique vertex coverage
and sample-size bounds instead of comparing IDs/checksums from different
samples. `validation.csv` success for PageRank means those invariant checks
passed, not exact CPU/GPU equality. Per-iteration graph checks state their scope.

BFS and PageRank require non-NULL edge endpoints in `table_a.col_b` and
`table_a.col_d`. Selecting either algorithm adds an untimed CPU input check;
NULL endpoints cause preparation to fail before temporary files are created.
Edges are never silently filtered. SQL-only selections skip this check.

BFS retains the historical root `1000`. Per-iteration metadata records
`max_distance` (the greatest distance from the root), `reached_beyond_root`, and
`expanded`. A root-only result passes correctness checks but emits a warning,
also saved in metadata: it provides no evidence of traversal performance.

### Prepared table C and temporary files

Selecting `workflow` writes a CPU-prepared Parquet copy of C once per invocation,
outside query timing. It replaces `col_c_11` with `CAST(col_c_11 AS VARCHAR)` under
the same name, preserving the remaining columns, including lists. Both engines
and all iterations use that same `table_c_prep` copy.

`--temp-dir` is a **parent directory**. The runner creates a unique
`scale_bench-*` child for prepared C and graph work databases; without this flag,
the child is created beneath the benchmark run directory. The runner never
reuses existing preparation or deletes the parent directory or unrelated files.
It closes connections before removing its child on completion and exceptions.
SIGINT (Ctrl-C), SIGTERM and SIGHUP request interruption of the active DuckDB
connection, including during preparation, then exit with `128 + signal` and
attempt cleanup. Previous signal handlers are restored afterward. Prompt
cancellation through Sirius depends on the engine honoring interruption.
Cleanup failures are recorded and reported; a failed
cleanup makes an otherwise successful invocation fail. SIGKILL, process crashes
and machine failure cannot guarantee cleanup: the run metadata retains the exact
temporary path for manual recovery. Benchmark reports and exported result files
are preserved.

Existing `--profile` and `--mode` cache controls apply, including the runner's
startup file-eviction hints. The hints cover prepared C as well as original
inputs; filesystems can ignore them. CPU preparation itself reads input data,
so omitting a profile does not establish cold-cache execution. This does not
claim the same cache state as an external historical run.

The first implementation supports local Parquet inputs and the serial runner.
S3/native-DuckDB inputs, pinning, concurrent clients, external `nsys`/`gdb`
wrappers and PageRank reference-result reuse are rejected before preparation.
CPU JSON profiling is available through the existing `--duckdb-profiling` flag.
For iterative workloads that JSON profile describes the final result SELECT;
`runtime_s` also includes all preceding graph steps and materialization.

## TPC-DS

`--benchmark tpcds` runs the 99 queries from DuckDB's `tpcds` extension
(`--queries 1-10,14` selects a subset) with the DuckDB fallback disabled. The
input is a parquet directory with `<table>.parquet`, `<table>_<N>.parquet` or
`<table>/*.parquet` per table (e.g. from `generate_tpcds_data.sh` or DuckDB's
`EXPORT DATABASE`), or a `.duckdb` file with `--data-source duckdb`. Only the
tables the selected queries read need to exist. Profiles
and `--pin gpu|host|parquet` work as for TPC-H; pins cover the columns each
query references. `--keep-going` records a failing query as `NaN` with
`<engine>/q<N>/error.txt` instead of aborting the run (also useful for TPC-H);
the run still exits non-zero when anything failed, and Ctrl-C stops it.

Validation is the TPC-H check, which is looser than the retired
`test/tpcds_performance` scripts' `diff -q`: rows that differ only in order, or
in floats within `abs_tol`, pass, and only the last iteration's `result.txt`
is compared. Queries whose `ORDER BY` leaves ties (e.g. at a `LIMIT`) need the
order-insensitive comparison.

Generate data with DuckDB's `dsdgen()` (`--format duckdb` is the default;
`--row-group-size` applies to parquet):

```bash
pixi run bash test/performance/generate_tpcds_data.sh 1 --format parquet
pixi run bash test/performance/generate_tpcds_data.sh 100 --format parquet \
  --output /data/tpcds_sf100_rg1m --row-group-size 1048576
```

CI runs SF1 with both engines and validation:

```bash
pixi run python test/performance/performance_test.py --benchmark tpcds \
  --input test_datasets/tpcds_parquet_sf1 --config test/cpp/integration/integration.yaml \
  --engine both --validation --iterations 2 --keep-going
```

`run_tpcds.sh` wraps this with the `bench/sf1000-repro` settings, except for the expression
evaluator (`tpcds_sirius.yaml`, compressed pinning, `nvrtc_jit`, the dictionary carrier; the
last needs a build with the `enable_dictionary_carrier` option):

```bash
DATA=/path/to/tpcds_sf100 pixi run bash test/performance/run_tpcds.sh \
  --engine both --validation --keep-going --iterations 2 --pin gpu
```

`tpcds_sirius.yaml` preallocates 160 × 8 × 64 MiB ≈ 82 GB of pinned host
memory at startup (200 GB capacity) and fails on hosts without that much; pass
`CFG=test/cpp/integration/integration.yaml` (or your own config) on smaller
machines.

DuckDB reference results only need to be captured once per dataset. Copy the
whole `duckdb/` directory of an `--engine cpu` run to
`<dataset>_duckdb_results/` next to the dataset
(`/path/to/tpcds_sf100_duckdb_results/duckdb/q<N>/` above), so a query whose
CPU run failed keeps its `error.txt` and fails validation instead of passing
against an earlier iteration's result:

```bash
cp -r <bench>/duckdb /path/to/tpcds_sf100_duckdb_results/
```

When that directory exists and neither `--engine` nor `--duckdb-results` is
passed, `run_tpcds.sh` runs only the GPU and validates against the saved
results (`REF=<dir>` overrides it). Such a run has no DuckDB timings, so
`comparison.txt` shows `N/A` for the DuckDB columns and the speedup. References
saved by the retired scripts (`duckdb/result_q<N>.txt`) are not read; capture
them again once with `--engine cpu`.

### TPC-DS benchmark tests

`tpcds_power_throughput.py` runs the spec's power test (stream 0) and two
throughput tests of `--streams` (Sq, default 4) concurrent streams: streams 1..Sq,
then Sq+1..2Sq. It writes `timings.csv`, `summary.txt` and `metrics.json` under
`output/tpcds_power_<ts>_sf<SF>_s<streams>/` and validates every stream against
DuckDB. A failing query stops the run with no score and a nonzero exit. Every
score has `"official": false`: the runs are not audited.

With `--input`, every stream runs DuckDB's 99 query texts (fixed substitution
parameters) in its own seeded order, validated against `--duckdb-results` or a
DuckDB CPU pass after the timed tests. There is no load test or data maintenance, so
`metrics.json` reports `qphds_power_throughput = floor(SF * Q / sqrt(T_PT * T_TT))`,
the two measured terms of the official formula.

With `--flat-data`, it runs the whole TPC-DS v4.0.0 test sequence with the TPC-DS
kit, and also reports `qphds`, the spec's QphDS@SF formula:

- **Load test:** creates a native DuckDB database in the run directory from dsdgen's
  flat files (T_Load: create tables, `COPY`, checkpoint). On the GPU it then pins
  every table (`--pin host` by default, or `gpu`): Sirius's unpinned scan of a
  DuckDB table reads the checkpointed image, so it would still return the rows
  data maintenance deletes, while a pinned table's scans apply them.
- **Query streams:** dsqgen writes streams 0..2Sq, seeded with the Load End Time
  (`--rngseed` fixes it), in the `netezza` dialect. Two rewrites make them parse in
  DuckDB: `+ 30 days` becomes `+ INTERVAL (30) DAY`, and query90's alias `at` is
  quoted.
- **Data maintenance tests 1 and 2:** Sq/2 refresh runs each. A refresh run loads
  its refresh set into staging tables, runs the 4 deletes, then inserts through the
  spec's 7 views (`tpcds_data_maintenance.sql`).
- **Validation:** after the timed tests, a DuckDB CPU replay loads a second database
  from the same files and runs the same streams and refresh runs in order. It also
  checks that every refresh run changed the same row counts. Both databases are
  deleted at the end.

The load and data maintenance run on DuckDB's CPU engine, because Sirius executes
queries only. The pinned kit is dsdgen/dsqgen 2.10.0, not the 4.0.0 the spec
requires.

`generate_tpcds_flat.sh <SF> <Sq>` writes the flat files: the base data and refresh
sets 1..Sq, for SF 1 and up. Without `--kit-dir`, it clones
[gregrahn/tpcds-kit](https://github.com/gregrahn/tpcds-kit) at a pinned commit into
`test_datasets/tpcds-kit` and builds it. The kit is under the TPC EULA, so it is
fetched rather than committed. Point `--kit-dir` (and the runner's `--kit`) at an
official DSGen download to use that version instead. SF1 takes about a minute and
1.3 GB.

**Stored references.** The CPU results a run validates against depend only on its
inputs, so they can be computed once and reused, as `tpch_power_throughput.py`
does. `--save-reference DIR` stores them (`DIR/<state>/q<N>/result.txt`, then
`manifest.json` with a fingerprint of the data, query texts, SF and, in kit mode,
stream count and dsqgen seed). `--reference DIR` validates against them without
the CPU pass or replay. A fingerprint mismatch fails validation
(`validation_error` in `metrics.json`) but keeps the scores; a reference missing
states is rejected before the run. A kit-mode reference holds one set of query
streams, so runs that use it take its seed instead of the Load End Time. The
fingerprint identifies the data by file sizes and mtimes; rebuild the reference
after regenerating or copying it.

`run_tpcds_power.sh` adds `run_tpcds.sh`'s engine settings and its saved-results
lookup, and picks `--flat-data` when `DATA` has `base/` and `refresh/`:

```bash
DATA=test_datasets/tpcds_parquet_sf1 SF=1 pixi run bash test/performance/run_tpcds_power.sh

bash test/performance/generate_tpcds_flat.sh 1 4
DATA=test_datasets/tpcds_flat_sf1 SF=1 pixi run bash test/performance/run_tpcds_power.sh
```

## Prerequisites

- Sirius must be built: `pixi run make -j12` (from project root)
- Binary: `sirius-duckdb/build/release/duckdb` with Sirius extension at `sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension`
- Sirius config: `test/cpp/integration/integration.yaml` (set `SIRIUS_CONFIG_FILE` env var)
- Parquet data must exist in `test_datasets/tpch_parquet_sf<N>/` (`performance_test.py` exits if missing; legacy shell runners may generate it)

## Generating Test Data

### Using generate_tpch_data.sh (recommended)

Clones and builds `sirius-db/tpchgen-rs` from source with native CPU optimizations, then generates partitioned parquet files with optimized row groups. Run this once per scale factor before invoking `performance_test.py`.

```bash
cd test/performance

# Generate SF100 dataset (auto-detects output dir)
pixi run bash generate_tpch_data.sh 100

# Specify custom output directory and parallelism
pixi run bash generate_tpch_data.sh 100 /data/tpch_sf100 16
```

### Clustered (sorted) DuckDB datasets for zone-map pruning

`--cluster` (duckdb format only) physically sorts tables at load so each row group's
per-column min/max becomes selective. This is what makes Sirius's native-scan row-group
pruning (`mark_row_groups_pruned_by_filter_stats`) actually skip work on date-filtered
queries — on an unsorted dbgen dataset every row group spans the full date range and
nothing prunes. It writes a fresh, compact `tpch_sf<SF>_sorted.duckdb` (dbgen → staging →
sorted copy, so there is no dead-block bloat).

```bash
# Sort lineitem by l_shipdate and orders by o_orderdate (defaults)
pixi run bash generate_tpch_data.sh 10 --format duckdb --cluster
# → test_datasets/tpch_sf10_sorted.duckdb

# Override the sort keys (implies --cluster); "table:col,table:col,..."
pixi run bash generate_tpch_data.sh 10 --format duckdb \
    --cluster-keys "lineitem:l_shipdate,orders:o_orderdate"
```

Benchmark it through the unchanged native runner and validate against DuckDB CPU:

```bash
export SIRIUS_CONFIG_FILE=$(pwd)/test/cpp/integration/integration.yaml
./test/performance/benchmark_and_validate.sh \
    --data-source duckdb --duckdb-file ./test_datasets/tpch_sf10_sorted.duckdb 10
```

Confirm pruning fired (looking for `stats-pruned N row groups` / a reduced `decoded split`):

```bash
SIRIUS_NATIVE_SCAN_VERIFY=1 OUTPUT_DIR=/tmp/cluster_verify \
  ./test/performance/run_tpch_duckdb.sh \
    --duckdb-file ./test_datasets/tpch_sf10_sorted.duckdb sirius 10 1 6
grep -oE 'stats-pruned [0-9]+ row groups' /tmp/cluster_verify/sirius_*.log
```

> **Why duckdb-only.** Sorting works for parquet too in principle, but the default
> tpchgen-rs (Arrow) writes `DECIMAL` as `FIXED_LEN_BYTE_ARRAY`, which trips Sirius's
> `skip_pushdown_due_to_flba` and disables row-group pruning for the *whole* parquet file —
> so a sorted parquet wouldn't prune. The duckdb path stores decimals as `INT64` and prunes
> correctly. `--cluster` therefore errors if combined with `--format parquet`.

### From DuckDB's built-in TPC-H generator

> **Prefer `generate_tpch_data.sh`.** DuckDB's `tpch` extension emits the same keys, numbers and
> names as the classic tools, but a different synthetic comment pool, so q13 and q16 — which
> filter on `o_comment` and `s_comment` — return different results. `generate_tpch_data.sh`
> produces the TPC-H reference data for both formats, matching the refresh sets and the query
> streams.

The `--format duckdb` path generates one table at a time, loads it, and deletes the `.tbl` before
moving on, so peak disk is the largest single table plus the database instead of the whole raw
dataset alongside it. Tables go largest first, so lineitem is staged while the database is still
empty. At SF1 that holds the staging directory to 725 MB against roughly 1 GB for the raw set; at
SF1000 it is the difference between about 890 GiB and 1.3 TB, which is what makes that scale
factor reachable at all.

DuckDB key widths match tpchgen-rs's adaptive Parquet defaults. Keys use `INTEGER` while
their full dataset range fits; every primary and foreign key in a family widens to `BIGINT`
together. The first integer scale factors requiring `BIGINT` are 358 for order keys,
10,738 for part keys, 14,317 for customer keys, and 214,749 for supplier keys. Nation and
region keys remain `INTEGER`. This also applies to `--cluster` datasets. To inspect the
DDL without generating data, run `pixi run python test/performance/tpch_schema.py 1000`
from the project root. Existing databases keep their types until regenerated.

Generation prefers `tpchgen-rs`, which emits byte-identical `.tbl` output to the classic `dbgen`
but generates in parallel: SF1 takes 1.2s against dbgen's 10.3s. `dbgen` is the fallback when it
cannot be built, and it pays a second pass over the order generator since `-T O` and `-T L` each
walk it. Refresh sets and query streams still come from `dbgen -U` and `qgen` — tpchgen-rs has no
equivalent — which is sound precisely because the base data is byte-identical either way.

```bash
# From project root - generates parquet files with DuckDB's default row groups (122K rows)
./sirius-duckdb/build/release/duckdb -c "INSTALL tpch; LOAD tpch; CALL dbgen(sf=100); EXPORT DATABASE 'test_datasets/tpch_parquet_sf100' (FORMAT PARQUET);"
```

### Rewriting parquet with GPU-optimized settings

The `rewrite_parquet.py` script reads existing parquet files and rewrites them with larger row groups, snappy compression, V2 page headers, dictionary encoding, and configurable max file size (large tables are split into numbered files). Uses cudf (GPU) if available, otherwise falls back to pyarrow (CPU-only, via the root `pixi install`).

```bash
cd test/performance

# Rewrite with 10M-row row groups (recommended for GPU workloads)
pixi run python rewrite_parquet.py ../../test_datasets/tpch_parquet_sf100 ../../test_datasets/tpch_parquet_sf100_optimized 10000000

# Rewrite with 2M-row row groups, 20 GB max file size
pixi run python rewrite_parquet.py ../../test_datasets/tpch_parquet_sf100 ../../test_datasets/tpch_parquet_sf100_rg2m 2000000 20
```

### From tpchgen-rs Python wrapper (alternative, supports partitioned output)

```bash
cd test/performance
pixi run python generate_test_data_tpchgen-rs.py <SF> <partitions> <format>
```

## Running Benchmarks

All commands run from the **project root** directory.

### TPC-H benchmark with performance_test.py (primary runner)

`performance_test.py` is the canonical TPC-H runner shared by the `benchmark` and `profile-analyzer` skills. Pass `--scale-factor` explicitly so Q11's `FRACTION` parameter is rendered as `0.0001 / SF` to 4 significant digits; omitting it temporarily defaults to SF1 with a warning for compatibility. With `--data-source parquet` (default) it registers TPC-H tables as parquet views over a single in-memory DuckDB connection per engine; with `--data-source duckdb` it opens a `.duckdb` file directly (read-only) and queries its native tables (GPU-native `seq_scan`). Either way it runs each query for N iterations and produces a structured per-query benchmark directory, and pinning works for both sources.

```bash
export SIRIUS_CONFIG_FILE=$(pwd)/test/cpp/integration/integration.yaml

# Both engines, 2 iterations, supplied cache configuration
pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_parquet_sf100 \
    --scale-factor 100 \
    --engine both --iterations 2

# Parquet data on S3 (on EC2, attach an IAM role with ListBucket/GetObject access)
pixi run python test/performance/performance_test.py \
    --input s3://my-bucket/tpch_parquet_sf100/ \
    --scale-factor 100 \
    --engine gpu --iterations 2

# Sirius vs DuckDB result validation, queries 1/3/6 only
pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_parquet_sf1 \
    --scale-factor 1 \
    --engine both --iterations 1 --validation --queries 1,3,6

# Per-query GPU-tier pinning
pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_parquet_sf100 \
    --scale-factor 100 \
    --engine gpu --iterations 3 --pin gpu

# DuckDB native source from disk (both engines, validate). --input is a .duckdb FILE.
pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_sf1.duckdb --data-source duckdb \
    --scale-factor 1 \
    --engine both --iterations 1 --validation --queries 1,3,6

# DuckDB native source, pinned into the GPU cache
pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_sf100.duckdb --data-source duckdb \
    --scale-factor 100 \
    --engine gpu --iterations 3 --pin gpu

# Cold-start measurement (per-query dataset file cache eviction hint +
# reset_sirius_cache(); no sudo required)
pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_parquet_sf10 \
    --scale-factor 10 \
    --engine gpu --iterations 2 --profile cold

# Warm-but-contended: caches fill and stay filled, LRU retention, round-robin
pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_parquet_sf10 \
    --scale-factor 10 \
    --engine gpu --iterations 2 --profile lukewarm

# nsys profiling (one .nsys-rep + .sqlite per query under <bench>/sirius/q<N>/)
pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_parquet_sf1 \
    --scale-factor 1 \
    --engine gpu --iterations 2 --precmd nsys --queries 1,3,6

# Batch-mode GDB (one gdb_stdout.txt with an automatic crash backtrace per query)
pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_parquet_sf1 \
    --scale-factor 1 \
    --engine gpu --iterations 1 --precmd gdb --queries 6

# S3 prefix instead of a local directory (--engine gpu only; see below)
pixi run python test/performance/performance_test.py \
    --input s3://<bucket>/datasets/tpch_sf1 \
    --scale-factor 1 \
    --engine gpu --iterations 2 --config /path/to/sirius_s3.yaml
```

#### `csv/runtimes.csv`

Columns are `engine,query,iteration,runtime_s`, one row per (engine, query, iteration), followed
by a `TOTAL` row per (engine, iteration) summing that iteration's queries:

```csv
engine,query,iteration,runtime_s
sirius,q6,0,0.678334
sirius,q1,0,0.383860
sirius,TOTAL,0,1.062193
```

A query that failed or timed out records `nan` and is left out of the total rather than
poisoning it; the run log says how many queries a short total covers.

#### `comparison.txt`

Every serial run ends by writing `comparison.txt`: each engine's first and last iteration per
query, the DuckDB/Sirius speedup on the last iteration, and the `validation.csv` status when the
run validated. Regenerate it for an existing run with
`python test/performance/comparison_report.py <bench>`.

#### `--pin parquet`

A fourth pin tier alongside `gpu` / `host`. Instead of decoding and materialising columns, it
pins the **undecoded parquet column-chunk bytes** into Sirius's prefetching cache; the ordinary
scan path then finds them resident and serves from them. Parquet sources only — a duckdb-native
table has no column chunks to pin, and the bind rejects it.

It forces three cache settings into the effective config, overriding both `--config` and any
`--profile` profile (with a warning when they disagree):

| key | value | why |
|---|---|---|
| `cache.mode` | `cucs` | there is no cache to pin into otherwise |
| `cache.eviction` | `lru` | `idle` drops a chunk the moment nothing reads it |
| `cache.eviction_threshold_fraction` | `1.0` | the evictor should not start until the pool is full |

Residency is held by keeping each file's datasource (and so its prefetching handle) alive until
`unpin_table`. Passing `--pin parquet` is enough to trigger the config rewrite — `--profile` is
not required.

#### Profiles (`--profile`)

`--profile` names a **cache state to measure**, not just an iteration order. Each value fixes
the Sirius cache mode, the eviction policy, the ordering, and what is flushed between runs — and
**overrides `cache.mode` / `cache.eviction` in whatever `--config` you pass** (it warns when it
does). The effective config is written to `<bench>/effective_config.yml`; the untouched original
is kept beside it as `config.yml`.

| `--profile` | `cache.mode` | `cache.eviction` | ordering | between runs |
|---|---|---|---|---|
| *(omitted, default)* | *unchanged* | *unchanged* | back-to-back per query | nothing |
| `cold` | `cucs` | `lru` | round-robin | request dataset-file eviction for either engine; `CALL reset_sirius_cache()` for GPU |
| `lukewarm` | `cucs` | `lru` | round-robin | nothing |
| `hot` | `cucs` | `lru` | back-to-back per query | nothing |

**Config overrides come from `--profile` and `--pin parquet`.** With neither, the supplied
YAML is used unchanged; otherwise the runner can write `effective_config.yml`. Either way, Sirius
writes the configuration it resolved at startup (every named value, plus defaults and the values it
derived from the machine) to `<bench>/resolved_config.yaml`.

The runner requests dataset-file eviction once at startup, even when `--profile` is omitted. `cold` keeps the
*connection* (and so the GPU context and compiled plans) — it targets caches, not the process.

For local files, cache eviction uses `posix_fadvise(DONTNEED)` and requires no sudo. This is a
filesystem hint and may be ignored; pinned table data stays resident, and S3 input does not use
local-file eviction. Check the run logs when interpreting cold timings.

`--precmd nsys|gdb` uses one DuckDB CLI subprocess per query and has its own execution model;
passing an external runner together with an explicit `--profile` is an error. `--precmd none`
is the default in-process benchmark path.

#### Benchmarking over S3

`--input` accepts an `s3://bucket/prefix` containing TPC-H Parquet files,
including per-table subdirectories. Boto3 discovers the exact keys and the
runner registers views over those keys.

- Boto3 obtains credentials from the normal AWS chain, including EC2 instance
  roles. The runner creates a scoped `SIRIUS_S3` secret before GPU view creation
  and refreshes it between timed queries. No credentials go into YAML or result
  artifacts.
- A CPU comparison uses DuckDB's `httpfs` extension and its `S3` secret. This
  is a benchmark-only requirement, not a Sirius dependency.
- The GPU connection disables extension autoloading so `httpfs` cannot claim
  `s3://` ahead of Sirius's filesystem. S3 data has no local OS page cache to
  evict; the runner skips the OS cache drop for it.

Key flags:
- `--scale-factor SF` — dataset scale used to render Q11's `0.0001 / SF` threshold. Pass it explicitly; omission defaults to SF1 with a warning for rollout compatibility.
- `--data-source parquet|duckdb|iceberg` — input source/format (default `parquet`). `parquet`: `--input` is a directory of TPC-H parquet files (scanned via `read_parquet` → `GPU_PARQUET_SCAN`). `duckdb`: `--input` is a single `.duckdb` file whose native tables are scanned via the GPU-native `seq_scan` → `GPU_DUCKDB_NATIVE_SCAN`. Works in all modes (incl. `nsys-profile`), and `--pin` works for both. (This is the harness's own 2-value flag — see the disambiguation note below, distinct from the legacy shell `--data-source`.) `iceberg`: `--input` is the `catalog.schema` of an Iceberg REST catalog and `--catalog-setup FILE` names a SQL file that attaches it (`CREATE SECRET ...; ATTACH ...`); the file holds credentials, so keep it outside the repository. It runs before Sirius is loaded, which keeps its statements out of `sirius.log`, so it cannot create `SIRIUS_S3` secrets. Needs the httpfs, avro and iceberg extensions installed. Serial runs without `--pin` or `--precmd` only.
- `--engine gpu|cpu|both` — which engine to benchmark.
- `--iterations N` — per-query iteration count.
- `--profile cold|lukewarm|hot` (optional) — cache state to measure; see "Profiles" above. When given it overrides `cache.mode` / `cache.eviction` in `--config`; when omitted the config is left alone.
- `--queries 1,3,6-10` — subset selection.
- `--pin gpu|host|parquet|none` — Sirius cache pre-load tier. `host` converts the pinned table into NUMA-local pinned host memory; `parquet` pins undecoded column-chunk bytes (see [`--pin parquet`](#--pin-parquet)).
- `--compression-plan-dir <dir>` — per-table Simpatico plan files for the pins (requires `--pin gpu|host`). The runner sets no compression state of its own: pins compress under the engine's `pin_table_compression` setting (on by default; turn it off in the `--config` YAML or with `SIRIUS_PRE_SQL`), and without this flag their plans are selected automatically. Confirm engagement by grepping the run's logs for `chunk(s) compressed`.
- `--validation` — compare GPU vs CPU after timing. Row output compares `result.txt` exactly first, then allows `abs_tol=1e-10` on float columns. Parquet output requires matching schemas and exact row multisets; see [Parquet output](../../docs/super-sirius/parquet-output.md). Requires `--engine both`.
- `--precmd none|nsys|gdb` — normal in-process execution, per-query Nsight Systems capture, or per-query batch-mode GDB with an automatic all-thread crash backtrace. External runners require `--engine gpu` and are incompatible with `--profile`, `--validation`, and `--duckdb-profiling`.
- `--query-timeout N` — per-query subprocess timeout for the `nsys` and `gdb` runners (default 90s).
- `--name <NAME>` — label appended to the benchmark subdirectory name (`tpch_<ts>_<profile>_<engine>_iter<N>_<NAME>`); the run's parameters stay in the name.
- `--config <yaml>` — override `$SIRIUS_CONFIG_FILE` for this run.

#### `--data-source parquet | duckdb | duckdb-native` (shell runners — scan path)

> **Two flags, same name.** This `--data-source` belongs to the **legacy shell**
> orchestrator `benchmark_and_validate.sh` and is 3-value (`parquet`, `duckdb`,
> `duckdb-native` — the last a redundant alias of `duckdb`). The Python harness
> `performance_test.py` has its **own** 2-value `--data-source` (`parquet`,
> `duckdb`), documented above. They are independent flags on independent tools.

`benchmark_and_validate.sh --data-source` selects which engine scan path is exercised:

| Value | Runner | Input | Sirius scan path |
|-------|--------|-------|------------------|
| `parquet` (default) | `run_tpch_parquet.sh` | `test_datasets/tpch_parquet_sf<SF>/` or `--parquet-dir` | `read_parquet` → `GPU_PARQUET_SCAN` |
| `duckdb` | `run_tpch_duckdb.sh` | `performance_test.duckdb` or `--duckdb-file` | `seq_scan` → `GPU_DUCKDB_NATIVE_SCAN` (the engine default) |
| `duckdb-native` | `run_tpch_duckdb.sh` | same `.duckdb` file as `duckdb` | alias of `duckdb` — kept for compatibility |

The **GPU-native DuckDB scan is the only `seq_scan` path** in the engine, so the `duckdb` data source routes `seq_scan` to `GPU_DUCKDB_NATIVE_SCAN` via `build_duckdb_native_table_info` (`src/planner/sirius_physical_plan_generator.cpp`). `duckdb-native` and the `--gpu-native-scan` flag are redundant no-op aliases. The `duckdb` engine remains the unchanged DuckDB CPU baseline (it runs with `SIRIUS_DISABLE=1`), so `validation.csv` validates GPU-native-scan output against DuckDB CPU.

```bash
# Generate the native .duckdb tables
pixi run bash test/performance/generate_tpch_data.sh 1 --format duckdb   # → test_datasets/tpch_sf1.duckdb

# Benchmark + validate the GPU-native scan (now the default duckdb path)
./test/performance/benchmark_and_validate.sh --data-source duckdb --duckdb-file ./test_datasets/tpch_sf1.duckdb 1
```

**Verifying the native operator actually ran.** A passing result alone does not show which scan path ran. The native-scan log markers are `SIRIUS_LOG_DEBUG`, and timed runs stay at the default `info` level to keep query timings clean. To expose the markers, set `SIRIUS_NATIVE_SCAN_VERIFY=1` (it emits `SET sirius_log_level='debug'`). Run this as a separate, untimed check:

```bash
SIRIUS_NATIVE_SCAN_VERIFY=1 OUTPUT_DIR=/tmp/native_verify \
  ./test/performance/run_tpch_duckdb.sh \
    --duckdb-file ./test_datasets/tpch_sf1.duckdb sirius 1 1 6
# decoded-split count >= 1 with refused = 0 proves the native path ran:
grep -c 'duckdb_native_gpu_ingestible::materialize_table] decoded split' /tmp/native_verify/sirius_*.log
grep -c 'duckdb_native_metadata] refused'                       /tmp/native_verify/sirius_*.log   # expect 0
```

> **Note:** `--pinning-mode per-query` and `--pinning-mode pinned-hot` are parquet-only — `run_tpch_duckdb.sh` does not accept `--pinning-mode`, so do not combine either with `--data-source duckdb` or `duckdb-native`. This limitation is specific to the **shell runners**. The Python harness `performance_test.py` **does** support the duckdb native scan via its own `--data-source duckdb`, including pinning with `--pin gpu|host` (which emits `CALL pin_table(format='duckdb', name=<table>, cols=[...])`). To confirm a Python-harness duckdb run hit the pinned cache, check the per-query log `<bench>/sirius/q<N>/sirius.log` for an `[sirius_scan_manager] assigned pinned entry '<name>' to operator '<id>'` line for each scan operator, matched by operator ID within the same iteration: the file can hold several iterations and IDs restart per plan, and each iteration starts at the `QueryBegin: ... SQL:` line carrying the benchmark query's SQL (not a control statement such as `CALL pin_table`, nor `QueryBegin: transparent_execution`); a scan operator without one in that iteration got no decoded pin and took the ordinary scan path. `pinned entry '...' cannot serve operator` only means the next pinned entry is tried, and an entry missing a requested column is skipped without a log line.

#### `--pinning-mode per-query | pinned-hot` (PR #721 pin_table)

When passed `--pinning-mode per-query`, the Sirius engine wraps each query block with `CALL pin_table(<glob>, tier='gpu', name=<table>, cols=[...])` for every table the query reads, runs the query's remaining iterations, then `CALL unpin_table(<table>)` for each pinned table. This isolates per-query pinning cost from query execution: the query-iteration timings written to `timings.csv` reflect query-only time on the pinned-cache scan path.

`--pinning-mode pinned-hot` instead pins the union of every query's referenced columns once up front (before the first query) and keeps it pinned for the whole run, unpinning only at the end. It requires the default single-session mode (rejected with `--multi-session`, since fresh DuckDB processes can't preserve the cross-query cache). **Be careful at large scale factors**: pinning everything up front means the full working set must fit in the target tier's memory at once — this is what OOM'd the SF500/SF1000 nightly runs on 2026-06-30 (union-pinned to GPU memory). The `sirius-ci` nightly benchmarks no longer use `pinned-hot` for this reason; they always use `per-query` (see below).

The per-query column-set is sourced from `tpch_pin_columns.py`. For a `gpu` or `host` pin, the column set must be a superset of every column the query references, and the pin path a glob whose `FileSystem::GlobFiles` expansion must equal the file list of the corresponding `CREATE VIEW … read_parquet([…])` — otherwise `sirius_scan_manager::try_match_cached_entry` will not match it and, unless another pinned entry serves the scan, it takes the ordinary scan path without a log line.

The OS page cache drop in `performance_test.py` uses `posix_fadvise(DONTNEED)` on the dataset files, so no sudo is needed. (The `run_tpch_*.sh` scripts still use `sudo tee /proc/sys/vm/drop_caches`.)

Output layout (under `--output` root, default `test/performance/output/`):

`--pin-after-iteration N` (per-query mode only; ignored with pinned-hot) leaves each query's first `N` iterations (e.g. cold + warm) unpinned, then pins for the remaining ("hot") iterations before unpinning again. Default is `0` (pin from the first iteration — the original per-query behavior).

```bash
./test/performance/benchmark_and_validate.sh --pinning-mode per-query --pin-after-iteration 2 --iterations 5 100
./test/performance/benchmark_and_validate.sh --pinning-mode pinned-hot --iterations 5 100
```

To verify a `gpu` or `host` pinned query actually hit the cache, check `runs/.../sirius/q<N>/sirius.log` (with `--multi-session`, the `sirius*.log` files in each query directory) for an `[sirius_scan_manager] assigned pinned entry '<name>' to operator '<id>'` line for each scan operator, matched by operator ID within the same iteration: the file can hold several iterations and IDs restart per plan, and each iteration starts at the `QueryBegin: ... SQL:` line carrying the benchmark query's SQL (not a control statement such as `CALL pin_table`, nor `QueryBegin: transparent_execution`); a scan operator without one in that iteration got no decoded pin and took the ordinary scan path. A `parquet`-tier pin, including a per-table `SIRIUS_PIN_TIER_<TABLE>=parquet`, is served through the ordinary scan path and logs no assignment line; see [`--pin parquet`](#--pin-parquet). `pinned entry '...' cannot serve operator` only means the next pinned entry is tried, and an entry missing a requested column is skipped without a log line.

Tier override: the helper defaults to `tier='gpu'`. Set `SIRIUS_PIN_TIER=host` to pin into NUMA-local pinned host memory, or `SIRIUS_PIN_TIER=parquet` to pin undecoded column-chunk bytes (see [`--pin parquet`](#--pin-parquet)); `SIRIUS_PIN_TIER_<TABLE>` overrides it per table. The shell runners use the YAML as is, so `parquet` needs `cache.mode: cucs` there (`pin_table` fails without an armed cache); `cache.eviction: lru` with `cache.eviction_threshold_fraction: 1.0` make eviction of the pinned chunks least likely, though host memory pressure can still reclaim them. Any other tier throws `NotImplementedException` at bind time.

### Unified query runner

`run_tpch_parquet.sh` is the core runner used by all benchmarks. It runs all queries in a single DuckDB session with 2 iterations each (cold + warm, back-to-back) and auto-generates missing datasets.

```bash
export SIRIUS_CONFIG_FILE=$(pwd)/test/cpp/integration/integration.yaml

# Run Sirius on queries 1-22
./test/performance/run_tpch_parquet.sh sirius 100 $(seq 1 22)

# Run DuckDB baseline
./test/performance/run_tpch_parquet.sh duckdb 100 $(seq 1 22)

# Use custom parquet directory
./test/performance/run_tpch_parquet.sh --parquet-dir /data/tpch sirius 100 1 3 6
```

### Output layout

```text
<bench>/                              # tpch_<ts>_<profile-or-precmd>_<engine>_iter<N>[_<name>]
  metadata.json                       # commit, branch, scale_factor, profile, precmd, engine, queries, pin
  queries/q<N>.sql                    # effective SQL after scale-aware rendering
  csv/runtimes.csv                    # engine,query,iteration,runtime_s
  validation.csv                      # query,status (validated runs only)
  comparison.txt                      # first/last iteration per engine, speedup, validation
  log_dir/sirius_<YYYY-MM-DD>.log     # combined Sirius spdlog (non-profile mode)
  <engine>/q<N>/result.txt            # fetched rows, one repr(row) per line (last iter wins)
  sirius/q<N>/sirius.log              # per-query log split (non-profile mode)
  sirius/q<N>/{nsys.nsys-rep,         # --precmd nsys only
               nsys.sqlite,
               nsys.sql, timings.csv,
               log_dir/}
  sirius/q<N>/{gdb.sql, gdb_stdout.txt, timings.csv, log_dir/}  # --precmd gdb only
```

### Thread configuration sweep

`sweep_threads.sh` runs Sirius-only across multiple thread configurations (pipeline, scan, task_creator threads) to find optimal settings. It writes each configuration to a temporary file exported through `SIRIUS_CONFIG_FILE`; the tracked `integration.yaml` is never modified.

```bash
bash test/performance/sweep_threads.sh
```

Results are saved as one CSV per configuration under a unique timestamped directory in `benchmark_results_thread_sweep/`. Set `SWEEP_OUTPUT_DIR` to use an explicit run directory.

### Legacy shell runners

The shell runners (`benchmark_and_validate.sh`, `run_tpch_parquet.sh`, `run_tpch_parquet_duckdb.sh`, `profile_tpch_nsys.sh`) remain in the tree for backward compatibility with CI (`.github/workflows/test.yml`), but are superseded by `performance_test.py`. New work — and the `benchmark` / `profile-analyzer` / `optimization-advisor` skills — should use the Python runner.

## Power & Throughput Run (TPC-H refresh functions)

`tpch_power_throughput.py` runs the TPC-H power and throughput tests, modeled on
[duckdb-tpch-power-test](https://github.com/duckdb/duckdb-tpch-power-test). It adds the RF1
(insert) and RF2 (delete) refresh functions to the query workload:

- **Power run** (single session, update set 1): optional clean pass → RF1 (`COPY` in the
  `orders.tbl.u1` and `lineitem.tbl.u1` rows) → the 22 queries in spec stream-0 order (timed,
  feeding Power@Size) → RF2 (`DELETE` the `delete.1` order keys) → a timed post-RF2 pass with the
  delete mask active.
- **Throughput run** (update sets 2..N+1): N concurrent query streams (spec permutations 1..N,
  from `tpch_stream_permutations.py`) plus one refresh stream running N RF1/RF2 pairs. N defaults
  to the spec minimum for the SF (SF1→2, SF10→3, ...).

`--mode` runs `power`, `throughput`, or `both`. In `both`, the throughput run continues on the
same pinned database right after the power run, with no unpin/repin, so it sees the update-set-1
rows the power run left behind. This matches the spec's continuous sequence and skips a second
copy and pin. The single modes each pin a fresh copy of the input.

Substitution parameters are fixed by default: every stream runs the same literals from
`queries.py` (the TPC-H validation parameters), so passes stay comparable and validation can diff GPU vs CPU. `--vary-predicates`
instead runs the per-stream query sets that `generate_tpch_queries.sh` builds with `qgen`, the
reference parameter generator, which is what an official run requires. Stream seeding follows
spec clause 2.1.3.3: stream n is generated with `qgen -r <seed0 + n>` (the power stream 0 runs on
seed0), because qgen's `-p` only permutes query order and never varies the parameters. seed0
defaults to the generation-time timestamp (mmddhhmmss); an official run passes
`--seed <load-end timestamp mmddhhmmss>` and discloses it. The power run always uses
stream 0, so its three passes share one parameter set. Validation is not supported with varied
predicates — the runner rejects `--validation`.

Each query runs as its own `READ ONLY` transaction. q15 is a CTE in the 3.0.1 templates, so no
query creates a view and nothing is shared between concurrent streams.

The runner sets no compression state of its own, like `performance_test.py`: pins compress under
the engine's `pin_table_compression` setting (on by default; turn it off in the `--config` YAML or
with `SIRIUS_PRE_SQL`), and each table's plans are selected automatically (see
[Compressed Pinning](../../docs/super-sirius/compressed-pinning.md)). `--compression-plan-dir`
points `pin_table_input_compression_plan_dir` at a directory of per-table plan overrides, such as
the explore-generated TPC-H plans under `src/compression/simpatico_codegen/plans/tpch_sf1000`.
Plans apply at pin time, so the flag requires a pinned tier.
A table whose plan file does not cover the pinned columns degrades to uncompressed with
a `[pin_table]` WARN in the log. After pinning, the runner counts pins with compressed chunks
from the final compression coverage records, logs the result and records it as `pins_compressed`
in `metrics.json`; it does not stop the run when none compressed.
It reports that the run uses uncompressed pins; other zero-compression outcomes still abort.
Refreshed rows live in the uncompressed insert delta / delete mask on top of
the compressed base, which is exactly the recurring cost the post-RF passes measure.

Power@Size is a geometric mean, so one very fast query would otherwise pull it up without bound;
clause 5.4.1.4 caps the spread at 1000:1, and the runner raises any query time below
`slowest/1000` to that floor before computing the metric (reported in `summary.txt` and
`metrics.json` when it fires).

Metrics: `Power@Size = 3600·SF / geomean(22 stream-0 query times + T_RF1 +
T_RF2)`, `Throughput@Size = N·22·3600 / measurement_interval · SF`, `QphH@Size =
sqrt(Power · Throughput)`.

### How it maps onto Sirius

- The input must be a file-backed `.duckdb` with native TPC-H tables (e.g.
  `test_datasets/tpch_sf1.duckdb`). The runner copies it and mutates the copy, never the
  original. All 8 tables are pinned once up front with `CALL pin_table(format='duckdb', ...,
  cols=[...])` after a `CHECKPOINT`, each carrying only the union of the columns the 22 queries
  reference (`union_columns_by_table()` in `tpch_pin_columns.py`). Whole-table pinning would also
  load columns no TPC-H query reads — `ps_comment`, `l_comment`, `o_clerk`, `p_comment` — and at
  SF1000 that does not fit: `partsupp` alone needs >76 GB against a 471 GB host pool, where its
  4-column union is ~20-25 GB. Pinning `lineitem`/`orders` activates the MVCC
  insert-delta/delete-mask path that serves the refreshed rows on the GPU; the refreshed rows land
  in the delta/mask over these same columns. Parquet inputs are read-only views with no MVCC
  metadata, so they cannot be used.
- `--pin-layout <json>` replaces the uniform `--pin` tier with a mixed-tier layout: a JSON list
  of pin entries `{"name", "tier", "cols"?/"exclude"?}` (`cols` defaults to the table's query
  union minus `exclude`). Scan matching is by table identity + column superset — the pin *name*
  is just the registry key — so a schema-qualified name (`"main.orders"`) creates a second entry
  over the same table, which is how one table's columns are tiered differently. The loader
  validates that every queried column is pinned in some entry (a gap would silently fall through
  to disk). The SF1000 reference layout is `bench/sf1000-repro/pin-layout-sf1000.json`:
  lineitem + orders (minus `o_comment`) compressed GPU-tier, `main.orders` carrying
  `{o_orderkey,o_custkey,o_comment}` host-tier for q13, the other six tables host-tier — the full
  22-query union does **not** fit GPU-resident at SF1000 (pinned memory is not evictable;
  q9/q13/q18 then OOM-downgrade). A qualified-name entry matches no compression-plan stem, so it
  pins uncompressed — deliberate for `o_comment`. Split entries rely on the column-aware
  plan-time entry lookup (`find_pinned_entry_for_duckdb_table` with `requested_ids`): the MVCC
  guard prefers the entry that covers the scan's columns, so a query whose columns live in the
  second entry stays on the GPU instead of falling back to DuckDB CPU. After any layout change,
  grep the run's `log_dir` for `Transparent execution fallback` — a scored run must have zero.
- `SIRIUS_PRE_SQL` (same contract as `performance_test.py`) is executed after `LOAD` and before
  any pin — e.g. `SET expression_evaluator_strategy = 'ast_jit'`, or
  `SET pin_table_compression = false` to pin uncompressed. Sirius settings are connection-local
  and every phase runs on its own DuckDB cursor (a new connection), so the runner repeats these
  statements on each cursor it opens.
- **Quent telemetry structure**: the runner labels every query (`CALL sirius_set_query_label`,
  zero-padded `q01`..`q22`) and buckets each phase into its own telemetry query group
  (`CALL sirius_set_session_label` — sticky per connection): groups `warmup`,
  `power_clean`, `power`, `power_postrf2`, and `tput_s1`..`tput_sN` appear per engine in the
  Quent UI, 22 queries each. Both calls are made outside the timed window and cost the metrics
  nothing; the runner degrades silently on an engine without the functions. Within-group
  dropdown ordering is decided by the upstream quent UI/model (hash order today) — the
  zero-padded names make any name-sort correct.
- **Post-run analysis prep** (`prep_analysis_bundles.py <run_dir> <nsys_dir> <quent_dir>`):
  after an `NSYS=1 QUENT=1` run, builds per-query bundle JSONs under `<run_dir>/bundles/`
  (one power + one throughput bundle per query: nsys report paths, timings, quent query UUIDs)
  and pre-exports every `.nsys-rep` to `.sqlite` in parallel so downstream analysis agents skip
  the 10–30 s first-call export. Reports are joined to manifest ranges by capture-window
  timestamp, never by file index: nsys merges adjacent ranges when stop/start pairs arrive faster
  than it finalizes one, can drop the last range at exit, and renumbers the survivors compactly
  (observed 72 files for 89 ranges). The full accounting — `mapped` / `ambiguous` (merged) /
  `dropped` / `no_window` / `conflict`, plus orphan reports and partial overlaps — is written to
  `<run_dir>/nsys_range_map.json`, and every bundle pointer carries an `nsys_status`.
- `bench/sf1000-repro/run-power.sh` wraps all of the above into the repro-parity official run:
  optional patched libcudf via `LD_PRELOAD` (`CUDF_SO`), the same `SIRIUS_PRE_SQL` settings as
  `run.sh` (pin compression, `ast_jit`, dictionary carrier; `parquet_metadata_cache` is left out
  because the input is not Parquet), the default-on fused scan-filter + late-mat gates, tuned
  config, and the SF1000 mixed-tier layout. Late-mat is inert on duckdb pins (the defer policy refuses
  non-parquet sources); fused scan-filter engages on compressed GPU pins and automatically backs
  off on chunks carrying MVCC keep-masks.
- RF1/RF2 run as plain DuckDB CPU DML; the GPU does not execute INSERT/DELETE. The GPU serves the
  following queries from `pinned base + insert delta − delete mask`, with no CHECKPOINT between a
  refresh and the queries that observe it. The delta is re-decoded and the mask re-applied per
  query, so the post-refresh passes measure a stable recurring cost.
- `--staged-refresh` (default on; `--no-staged-refresh` restores the legacy path) takes the CSV
  parse off the timed refresh path. In untimed prep (right after the pins), every needed update
  set is loaded into native staging tables in the scratch DB — `staging_orders_u<n>` /
  `staging_lineitem_u<n>` via a LIMIT-0 CTAS off the base table plus the *same* COPY statement the
  legacy RF1 uses (parse semantics identical by construction), and `staging_delete_u<n>` holding
  the delete keys as BIGINT from one read_csv. The timed RF1 becomes two
  `INSERT INTO ... SELECT * FROM staging_*` and RF2 two
  `DELETE ... WHERE key IN (SELECT orderkey FROM staging_delete_u<n>)`, which DuckDB plans as a
  hash semi-join (verified with EXPLAIN on CPU) — the delete key CSV is no longer parsed twice
  per pair. Staging tables are dropped in untimed teardown. **Spec legality**: TPC-H v3.0.1
  clause 2.5.3.1 explicitly permits providing the SUT with the RF1 data / RF2 keys before the
  benchmark in any implementation language — only *pre-executing* the refresh functions is
  banned; RF timing remains submission-to-commit (clause 5.3.7.3) and the refresh stream's pairs
  stay sequential (clause 5.1.2.4). The mode also applies `enable_optimistic_write=true` and
  `preserve_insertion_order=false` on the refresh cursors (`--refresh-write-config`, best-effort
  on engines without the settings; pass it alone for the config-only A/B, or
  `--staged-refresh --no-refresh-write-config` to isolate staging). Both knobs are recorded in
  `run_info.txt` / `metrics.json`, and validation + count verification run unchanged in either
  mode (the deferred CPU child always replays the legacy CSV form — final table state is
  identical).
- The summary reports per-query `clean`, `post-RF1`, and `post-RF2` times, plus `delta overhead`
  (post-RF1 − clean) and `mask overhead` (post-RF2 − post-RF1). Power@Size itself uses only the
  post-RF1 stream.
- Validation (default on with fixed predicates): the post-RF1 and post-RF2 GPU
  rows are stashed during the timed passes, then diffed against pure DuckDB **after every pinned
  phase has finished** — in a child process that never loads the extension. It cannot share the
  benchmark process: the host pool is a growing pool allocator, so unpinning returns blocks to the
  pool rather than to the OS, and DuckDB sizes `memory_limit` from total system RAM with no
  knowledge of what Sirius holds. At SF1000 an in-process CPU q9 therefore allocates into a
  machine already 320 GB spoken for and is OOM-killed. Leaving the process costs the refreshed
  state, since RF1/RF2 are committed but never checkpointed, so the child **replays the refresh
  functions** on its own copy of the base database to reproduce the states the GPU was measured
  against. It runs after the pinned phases delete their scratch copy, so peak disk is unchanged;
  the cost is one extra copy of the base DB and an untimed CPU pass. q2/q11/q16 touch neither
  table and are skipped. Row-count movement across RF1/RF2 is also checked. Any mismatch exits
  non-zero.
- Throughput validation (`--mode both` only): each throughput stream's GPU rows are stashed
  during the run, and the same extension-free child process then builds a **knowledge base** —
  after replaying the power run's RF1/RF2 it snapshots the Q1-Q22 CPU results at the post-power
  baseline and after each of the N throughput RF1/RF2 commits (2N+1 in-memory snapshots, update
  sets 2..N+1). A stream's result for a query is validated iff it matches at least one snapshot:
  the query streams run concurrently with the refresh stream, so which committed refresh state a
  given query observed is a scheduling accident, but it must be one of them. q2/q11/q16 are
  skipped as refresh-invariant. `--mode throughput` alone skips this with a warning (no validated
  power baseline to anchor snapshot 0); mismatches list the per-snapshot diffs in `metrics.json`
  under `throughput.validation` and exit non-zero like power validation.
  A PASS checks membership in a collected committed state; it does not establish that the
  matched state was visible during the query's transaction or within its timing interval.
- Stored references: with fixed predicates the CPU results depend only on the input database,
  the refresh sets, the query text and the stream count, so they can be computed once.
  `--save-reference <dir>` makes the validation child also store every state it computes (post-RF1,
  post-RF2 and the 2N+1 throughput snapshots) as `<label>.pickle` plus a `manifest.json` written
  last. `--reference <dir>` then diffs the stashed GPU rows against those files in the benchmark
  process, skipping the base-database copy and the CPU replay (hours at SF1000). The manifest
  fingerprints the input (size and mtime, as hashing it would cost more than the replay), the
  SHA-256 of every refresh file used, the query text and the stream count. A run that differs in
  any of these fails validation rather than passing against the wrong answers; rebuild the
  reference after regenerating or rewriting the input. A power-only run can use a
  `--mode both` reference; throughput-only mode rejects both flags, since the power run's
  validation is what builds and checks a reference. `--save-reference` creates its directory up
  front and refuses one that exists, so two runs cannot write into the same reference.
  `--reference` checks before the benchmark that the manifest lists, and the directory holds,
  every state the run needs; a reference that still fails to load afterwards fails validation, and
  the timings and scores are written anyway.
- Concurrency: stream count controls client submission independently of the Sirius
  `max_concurrent_queries` admission limit (default 1). Increase the engine limit to allow
  overlapping execution. Every result is fetched fully before that stream submits its next query.

### Where this differs from duckdb-tpch-power-test

The methodology follows that harness, but it takes a few shortcuts that the spec does not allow.
This runner follows the spec instead:

| Area | duckdb-tpch-power-test | Here |
|------|------------------------|------|
| Power run stream | stream 1, reused as a throughput stream | stream 0, the power test's ordering number O(00) (clause 5.3.5.2) |
| Throughput refresh pairs | `max(SF/10, 1)`, unrelated to stream count | one RF1/RF2 pair per query stream (clause 5.3.7.7) |
| RF1/RF2 in the throughput run | merged into one transaction | separate transactions, RF1 committing before RF2 (clause 5.3.7.8) |
| Row limits (`:n`) | dropped — the `where rownum <= N` chunk fails its `'select' in q` filter, so q2/q3/q10/q18/q21 run unlimited | folded into a `LIMIT` on the query |
| Power@Size spread limit | not applied | query times below `slowest/1000` raised to that floor (clause 5.4.1.4) |
| Measurement interval start | timer starts before the threads spawn, so it covers thread and connection setup | barrier, so it starts once every stream is ready to submit (clause 5.3.6.1) |
| Streams above SF1000 | stream table lists SF3000/SF10000 but only 7 query files are generated, so those runs die on a missing file | full Table 11 to SF100000; refuses to default past it |

Inherited as-is: query text comes from `qgen`, each query runs in its own transaction, the power
run is RF1 → 22 queries → RF2, and Power@Size, Throughput@Size and QphH@Size use the same
formulas — including the geometric mean over the 22 query times plus T_RF1 and T_RF2 (clause
5.4.1). Both also run the throughput test on the same connection straight after the power test.

Beyond the spec, this runner adds GPU-vs-CPU validation, the optional clean pre-refresh pass and
post-RF2 pass, cache pinning, and pre-flight checks that the refresh sets and query streams belong
to the input database. That harness has none of these; it measures timings only.

`test_datasets/tpch-dbgen.zip` bundles TPC tools 3.0.1, the same version that repo vendors, so
query text matches between the two. The bundle carries the TPC EULA and ships no compiled
binaries; `dbgen_bootstrap.sh` builds `dbgen` and `qgen` on demand and refreshes an older
extraction in place, leaving any generated `.tbl` data beside it untouched.

Two details of that bundle matter when reading generated SQL. `generate_tpch_queries.sh` points
`DSS_QUERY` at the dbgen root, whose templates are the corrected ones — the `queries/` subdirectory
holds older variants where q15 builds a view and q1 carries the ANSI `day (3)` qualifier. And the
makefile is configured `DATABASE=ORACLE`, which is what renders the `:n` row limit as
`where rownum <= N`; no `DATABASE` setting emits a standard `LIMIT`, so that translation is the
loader's job regardless of version.

### Usage

```bash
# One-time per SF: generate refresh sets with classic dbgen -U (needs >= streams+1 sets)
./test/performance/generate_tpch_refresh.sh 1 5     # -> test_datasets/tpch_refresh_sf1/

# Only for --vary-predicates: per-stream query sets from qgen (streams 0..N),
# seeded seed0+n per spec clause 2.1.3.3. Official runs pass the load-end
# timestamp: --seed $(date +%m%d%H%M%S at load end)
./test/performance/generate_tpch_queries.sh 1 4     # -> test_datasets/tpch_queries_sf1/

export SIRIUS_CONFIG_FILE=$(pwd)/test/cpp/integration/integration.yaml

# Power + throughput (defaults: --mode both, --pin gpu, validation on, spec-minimum streams)
pixi run python test/performance/tpch_power_throughput.py --sf 1

# Explicit paths / bigger run
pixi run python test/performance/tpch_power_throughput.py \
    --sf 10 --input test_datasets/tpch_sf10.duckdb \
    --refresh-dir test_datasets/tpch_refresh_sf10 --streams 4 --pin host

# Power run only, no clean pass, timing only
pixi run python test/performance/tpch_power_throughput.py \
    --sf 1 --mode power --no-baseline-pass --no-validation

# Validate once on the CPU and keep the results; later runs reuse them
pixi run python test/performance/tpch_power_throughput.py --sf 1 --save-reference ref_sf1
pixi run python test/performance/tpch_power_throughput.py --sf 1 --reference ref_sf1
```

Key flags: `--config <yaml>` (**required** unless `SIRIUS_CONFIG_FILE` is set — the runner refuses
to start without an explicit config; there is no default path), `--mode power|throughput|both`,
`--streams N`, `--pin gpu|host|none` (`none` disables pinning and thereby GPU serving of refreshed
tables — debug only), `--pin-layout <json>` (mixed-tier pin entries; see above),
`--compression-plan-dir <dir>` (per-table plan files for compressed pins; needs a pinned tier),
`--vary-predicates/--no-vary-predicates`
(per-stream qgen parameters; rejects `--validation`), `--query-dir <dir>`,
`--validation/--no-validation` (fixed predicates only; covers the throughput streams too in
`--mode both`), `--save-reference <dir>` / `--reference <dir>` (store the CPU validation results
once, then validate against them without the replay; see above), `--staged-refresh/--no-staged-refresh`
(pre-stage update sets as native tables, untimed; see above — spec-legal per clause 2.5.3.1),
`--refresh-write-config/--no-refresh-write-config` (write-path settings on the refresh cursors;
defaults to following `--staged-refresh`), `--baseline-pass/--no-baseline-pass` (default on: a clean pre-RF1 pass, timed but not in the metric,
that isolates the delta/mask cost),
`--warmup-pass/--no-warmup-pass` (burn one discarded pass so JIT/first-touch cost lands nowhere;
recommended with `ast_jit`), `--duckdb-memory-limit <size>` (default `32GB` for the benchmark
connection — DuckDB's default is ~80% of system RAM, which the Sirius pools already own; at
SF1000 the unlimited default gets the process OOM-killed during pin materialization),
`--scratch-db <path>` (reuse an existing pristine copy of `--input` after a failed attempt —
skips the ~15 min copy at SF1000; the file is mutated and deleted unless `--keep-scratch-db`),
`--query-timeout <s>`, `--keep-scratch-db`, `--output`.

For the full repro-parity stack in one command (recommended for SF1000 scoring):

```bash
# Power + throughput + QphH with the bench/sf1000-repro performance stack
DB=~/tpch_sf1000.duckdb pixi run bash bench/sf1000-repro/run-power.sh
# Power run only
MODE=power DB=~/tpch_sf1000.duckdb pixi run bash bench/sf1000-repro/run-power.sh
# With Quent telemetry capture (derived config; view with `pixi run quent $QUENT_DIR`)
QUENT=1 DB=~/tpch_sf1000.duckdb pixi run bash bench/sf1000-repro/run-power.sh
```

Output (under `test/performance/output/tpch_power_<ts>_sf<SF>_s<N>/`): `metrics.json`
(all metrics + per-query/per-stream times + validation verdicts), `timings.csv`
(`phase,stream,element,seconds`), `summary.txt` (per-query clean/post-RF1/post-RF2 table +
metrics), `run_info.txt`, `config.yml`, `power/q<N>/result_{clean,postrf1,postrf2}.txt`, and
`log_dir/` (Sirius logs).

## Distributed Sirius on one GB200 node

[distributed/](distributed/README.md) runs the 22 TPC-H queries on distributed Sirius: a gateway
and one rank per GPU on one Slurm node, at SF10000, SF30000 or SF100000. It writes
`metadata.json` and `csv/runtimes.csv` in the layout of `performance_test.py`, with engine
`d-sirius`:

```bash
DATA=<SF10000 dataset> REF=<its expected answers> ~/dsirius-tpch/distributed/run_tpch.sh nightly-sf10k sf10k
```

## Profiling with Nsight Systems

A suite of scripts for GPU performance profiling and analysis using NVIDIA Nsight Systems (nsys).

### Profiling queries

The primary entry point is `performance_test.py --precmd nsys` (subprocess-per-query, one `.nsys-rep` + `.sqlite` per query under the standard `<bench>/sirius/q<N>/` layout):

```bash
export SIRIUS_CONFIG_FILE=$(pwd)/test/cpp/integration/integration.yaml

pixi run python test/performance/performance_test.py \
    --input ~/sirius/test_datasets/tpch_parquet_sf1 \
    --scale-factor 1 \
    --engine gpu --iterations 2 --precmd nsys --queries 1,3,6
```

For end-to-end profiling + analysis packaging, use `nsys_report.sh` (orchestrator below) — it delegates to `performance_test.py --precmd nsys` under the hood and flattens the per-query outputs into the report's `profiles/` directory for the analyze/compare tools.

### Analyzing profiles

`nsys_analyze.sh` extracts GPU kernel, memory transfer, NVTX operator, and I/O data from nsys-exported SQLite files.

```bash
# Analyze a single query
./test/performance/nsys_analyze.sh /path/to/q1.sqlite

# Analyze all queries in a directory
./test/performance/nsys_analyze.sh /path/to/nsys_profiles/sf300/

# Analyze specific queries
./test/performance/nsys_analyze.sh /path/to/nsys_profiles/sf300/ 1 3 6
```

### Identifying optimization targets

`nsys_hotspots.sh` maps GPU hotspots back to source code functions, detects efficiency bottlenecks, sync overhead, memory issues, and parallelism opportunities.

```bash
./test/performance/nsys_hotspots.sh /path/to/profiles/ 1 3 6
```

### Comparing runs

`nsys_compare.sh` compares per-query timings and aggregate metrics between a baseline and current report, flagging regressions and improvements.

```bash
./test/performance/nsys_compare.sh reports/baseline/ reports/current/ --threshold 5
```

### Full report generation

`nsys_report.sh` orchestrates profiling + analysis + report packaging into a self-contained report directory with human-readable markdown, machine-readable JSON, and all raw artifacts.

```bash
# Profile and generate report (parquet source, default)
./test/performance/nsys_report.sh --sf 300_rg2m
./test/performance/nsys_report.sh --sf 100 --iterations 4 1 3 6 10

# DuckDB-native source: --data-source duckdb (defaults to test_datasets/tpch_sf<SF>.duckdb,
# or pass --duckdb-file). Forwards --data-source to performance_test.py --precmd nsys.
./test/performance/nsys_report.sh --sf 10 --data-source duckdb 1 3 6
./test/performance/nsys_report.sh --data-source duckdb --duckdb-file ./test_datasets/tpch_sf10.duckdb --sf 10

# Report from existing profiles
./test/performance/nsys_report.sh --profile-dir /path/to/nsys_profiles/sf300/

# Report with baseline comparison
./test/performance/nsys_report.sh --profile-dir ./profiles/ --compare reports/baseline/
```

Output: `reports/<label>_<YYYYMMDD_HHMMSS>/` containing `report.md`, `summary.json`, `metadata.json`, and `profiles/`.

## Query Files

- `tpch_queries/q*.sql` — the 22 TPC-H queries with the validation parameters, as DuckDB's
  `tpch_queries()` gives them. `queries.py` reads them, and `queries.py render <SF>` writes a copy
  with Q11's fraction set to `0.0001 / SF` (4 significant digits) for the shell runners.

## Key Files

### Primary runner and supporting modules

| File | Purpose |
|------|---------|
| `benchmark_and_validate.sh` | Full DuckDB vs Sirius benchmark with validation and timestamped runs |
| `run_tpch_parquet.sh` | Unified query runner for both engines (sirius/duckdb), single-session with cold+warm |
| `run_tpch_duckdb.sh` | Query runner over a `.duckdb` file (native tables); `--duckdb-file`; `--gpu-native-scan` is a no-op alias |
| `run_tpch_parquet_duckdb.sh` | DuckDB-only baseline runner |
| `generate_tpch_data.sh` | Generate TPC-H parquet (tpchgen-rs) or duckdb (`--format duckdb`, classic dbgen + `tpch_schema.sql`) data |
| `tpch_schema.sql` | Base TPC-H DDL for loading dbgen `.tbl` output |
| `tpch_schema.py` | Select key widths from the scale factor before loading DuckDB datasets |
| `sweep_threads.sh` | Thread configuration sweep (Sirius-only) |
| `profile_tpch_nsys.sh` | Profile queries with nsys, producing .nsys-rep and .sqlite per query |
| `nsys_analyze.sh` | Analyze nsys SQLite profiles (kernels, memory, NVTX, I/O) |
| `nsys_compare.sh` | Compare two nsys reports and flag regressions |
| `nsys_hotspots.sh` | Map GPU hotspots to source functions, detect bottlenecks |
| `nsys_report.sh` | Orchestrate profiling + analysis into a self-contained report |
| `rewrite_parquet.py` | Rewrite parquet with GPU-optimized row groups (cudf or pyarrow fallback) |
| `performance_test.py` | Python-based benchmark with result verification |
| `queries.py` | TPC-H query definitions (base SQL) |
| `expected_answers.py` | Expected answers of the benchmarks: `compare_parquet()`, a row compare of a run's Parquet answer with the expected one in DuckDB (float tolerance, and a rule for rows tied at a `LIMIT`), used by `distributed/bench.py` and `performance_test.py --expected`; and the manifest of stored expected answers with the identity of the inputs they were made from, used by `tpch_power_throughput.py` |
| `tpch_pin_columns.py` | Per-query and union column → table mapping for `--pinning-mode per-query` / `pinned-hot` (union helpers also used by the round-robin orderings, i.e. `--profile cold|lukewarm`); emits `CALL pin_table(...)` / `CALL unpin_table(...)` SQL |
| `generate_test_data.py` | Generate test data via dbgen |
| `generate_test_data_tpchgen-rs.py` | Generate test data via tpchgen-rs Python wrapper + query files |
| `pixi.toml` | Python environment with cudf, pyarrow, rust for tooling |

## Sirius Configuration

The Sirius config file (`test/cpp/integration/integration.yaml`) controls:
- **GPU memory**: `usage_limit_fraction`, `reservation_limit_fraction`
- **Host memory**: `capacity_bytes`, `initial_number_pools`, `pool_size`, `block_size`
  - Initial allocation = `initial_number_pools * pool_size * block_size`
- **Thread pools**: `pipeline`, `task_creator`, `downgrade` thread counts
- **Cold-run benchmarking**: pass `--profile cold` to `performance_test.py` to request eviction of local dataset files before every run on either engine and reset Sirius's prefetching cache before each GPU run. The eviction uses `posix_fadvise(DONTNEED)`; no sudo is needed, but the filesystem may ignore the hint.

## Parquet Format Notes

- DuckDB's default export creates 122,880-row row groups (its internal vector size)
- For GPU workloads, 2M-10M row groups perform significantly better
- The `rewrite_parquet.py` script preserves the original schema (date32, decimal128) to avoid type mismatch issues with Sirius
- cudf internally promotes date32 to timestamp; the rewriter casts back before writing
- Large tables are split into multiple numbered files when exceeding the max file size limit

## Exporting benchmark results to Parquet

Add `--result-format parquet --parquet-compression snappy` to the Python runner or
TPC-H shell runners/wrapper. This measures query execution plus export using
`COPY (...) TO ... (FORMAT PARQUET, PER_THREAD_OUTPUT true)`. Each iteration writes
a fresh directory. GPU export measurements disable CPU fallback. Readback and
validation are outside timing; the default row-output mode is unchanged.

See [Parquet output](../../docs/super-sirius/parquet-output.md) for option support,
file ordering, validation, configuration, and failure-cleanup semantics.
