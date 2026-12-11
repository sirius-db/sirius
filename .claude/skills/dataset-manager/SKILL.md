---
name: dataset-manager
description: >
  Use this skill to generate benchmark datasets (TPC-H, TPC-DS, etc.). Trigger when the user
  needs test data at a specific scale factor for benchmarking or testing. Supports parquet and
  duckdb output formats.
argument-hint: "[benchmark] [scale_factor] [--format duckdb|parquet] [--cluster] [--output <path>]"
---

# Dataset Generator

Generate benchmark datasets by running the corresponding shell script under `test/<benchmark>_performance/`.

## Existing scale_bench inputs

`scale_bench` consumes an existing local Parquet dataset; this repository does
not provide a generator for it. Do not ask for a TPC-H scale factor or invoke
the TPC-H/TPC-DS generators as a substitute. Locate the requested dataset and
check the directory mapping in the
[scale_bench guide](../../../test/performance/README.md#scale_bench).
The benchmark runner owns the temporary prepared table C and its cleanup;
it is not a separately generated source dataset.

## Gather Parameters

Parse `$ARGUMENTS` for:
- **Benchmark**: name from the registry below (first positional arg)
- **Scale factor**: integer (second positional arg)
- **Format**: `--format duckdb|parquet` (optional — each benchmark has a default)
- **Cluster** (TPC-H duckdb only): `--cluster` / `--cluster-keys <spec>` (optional — physically sorts tables so row-group pruning works; errors with `--format parquet`)
- **Output path**: `--output <path>` (optional — scripts have sensible defaults)

If any required parameter (benchmark, scale factor) is missing, ask the user.

## Benchmark Registry

Each entry follows the same structure: script location, command template, supported formats, defaults, and prerequisites.

<!-- To add a new benchmark: copy an existing entry, fill in the fields, and update the description frontmatter. -->

### TPC-H

| Field | Value |
|-------|-------|
| Script | `test/performance/generate_tpch_data.sh` |
| Default format | `parquet` |
| Formats | `parquet` (tpchgen-rs), `duckdb` (tpchgen-rs `.tbl` staged via `COPY`; classic dbgen fallback) |
| Default output (parquet) | `test_datasets/tpch_parquet_sf<SF>` |
| Default output (duckdb) | `test_datasets/tpch_sf<SF>.duckdb` |
| Default output (duckdb + `--cluster`) | `test_datasets/tpch_sf<SF>_sorted.duckdb` |
| Prerequisites | Parquet: pixi env (rust, python, pyarrow). DuckDB: `sirius-duckdb/build/release/duckdb` + pixi env rust for tpchgen-rs (falls back to building the bundled classic dbgen) |

```bash
cd test/performance && pixi run bash generate_tpch_data.sh <SF> --format <FORMAT> [--cluster] [--cluster-keys <spec>] [--output <path>]
```

Notes:
- If the parquet output directory already exists, the script skips generation
- The duckdb format deliberately does **not** use DuckDB's built-in `tpch` extension `dbgen()`: its synthetic comment pool differs from the classic tools, so q13/q16 (which filter on `o_comment`/`s_comment`) would return non-reference results. Instead it stages reference `.tbl` output (tpchgen-rs, byte-identical to classic dbgen and ~14x faster; dbgen built from the bundled zip as fallback) and `COPY`s it in **one table at a time, largest first**, deleting each `.tbl` after load — peak disk is the largest table plus the database, which is what makes SF1000 reachable.
- The script runs its DuckDB loads with `SIRIUS_DISABLE=1` internally, so generation does not initialize the GPU or depend on a Sirius config.
- `--cluster` (duckdb only) physically sorts tables at load so each row group's per-column min/max becomes selective — this is what makes Sirius's native-scan row-group pruning skip work on date-filtered queries. It writes a distinct `tpch_sf<SF>_sorted.duckdb` so it can coexist with the unsorted dataset.
- Default cluster keys: `lineitem:l_shipdate,orders:o_orderdate`. Override with `--cluster-keys "table:col,table:col,..."` (implies `--cluster`).
- `--cluster` errors if combined with `--format parquet` (tpchgen-rs writes decimals as FIXED_LEN_BYTE_ARRAY, which disables Sirius row-group pruning for the whole file).

### TPC-DS

| Field | Value |
|-------|-------|
| Script | `test/performance/generate_tpcds_data.sh` |
| Default format | `duckdb` |
| Formats | `duckdb`, `parquet` |
| Default output (duckdb) | `test_datasets/tpcds_sf<SF>.duckdb` |
| Default output (parquet) | `test_datasets/tpcds_parquet_sf<SF>` |
| Prerequisites | `sirius-duckdb/build/release/duckdb` |

```bash
cd test/performance && bash generate_tpcds_data.sh <SF> --format <FORMAT> [--output <path>] [--row-group-size <rows>]
```

Notes:
- Uses DuckDB's `tpcds` extension `dsdgen()`; parquet output is one `<table>.parquet` per table
- `--row-group-size` (parquet only) sets rows per row group; DuckDB rounds it up to a multiple of 2048
- No query files are written: `performance_test.py --benchmark tpcds` reads the 99 queries from the extension

## Prerequisites

For any benchmark that requires the DuckDB binary, check before running:
```bash
test -x sirius-duckdb/build/release/duckdb
```
If missing, tell the user to build first: `pixi run make`

## Report Results

- Benchmark name
- Output path
- Format used
- Whether generation was skipped (output already existed) or completed
