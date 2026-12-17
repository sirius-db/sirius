# Testing this extension
This directory contains all the tests for this extension. The `cpp` directory holds the C++ unit and integration tests, written with [Catch2](https://github.com/catchorg/Catch2).

## C++ unit tests

CI and `make test` run the C++ unit tests with `scripts/run_unit_tests.py` and then the GPU SQL tests in
`test/sql/gpu` with `scripts/run_sql_tests.py` (see "GPU SQL tests" in [docs/DEVELOPMENT.md](../docs/DEVELOPMENT.md));
with `UNITTEST_ARGS`, `make test` runs the C++ tests only. `make test` builds the release library and wrapper first, and sets `SIRIUS_EXTENSION_PATH`
to include extension-loading checks. `make test_debug` builds the debug library and tests;
set `SIRIUS_EXTENSION_PATH` explicitly to test a compatible wrapper with that build:
```bash
pixi run make test
pixi run python scripts/run_unit_tests.py                                # without rebuilding
pixi run python scripts/run_unit_tests.py --steps shards                 # one step
pixi run python scripts/run_unit_tests.py -- --order rand --rng-seed 5   # Catch2 options for every process
pixi run make test UNITTEST_ARGS="-- --abort"                            # options through make
```

Dynamic scan checks launch `sirius_extension_host`, built alongside `sirius_unittest`.
This DuckDB-only process loads the wrapper without an embedded Sirius copy.

The script runs five steps:

| Step | What runs |
|---|---|
| `shards` | Six Catch2 shards per visible GPU, two at a time on each GPU; a free slot takes the next shard. Each shard sees one GPU, sets `SIRIUS_TEST_SINGLE_GPU=1` and uses `cpp/integration/integration-shard.yaml`. `[multi_gpu]` and hidden tests are excluded. |
| `context` | The `[public_context]` and `[whole_gpu]` tests, alone: their contexts take or measure most of each GPU's memory. |
| `cuda_fault` | The CUDA status-injection tests of `sirius_cuda_fault_test` on one GPU; the `[multi_gpu]` ones in a second process with all GPUs visible. |
| `multi_gpu` | The `[multi_gpu]` tests with all GPUs visible. Skipped with fewer than two GPUs. |
| `late_mat` | The `[late_mat]`, `[deferred_query]` and `[native_filter]` tests; late materialization is enabled by default. |

The runner shards over the GPUs listed in `CUDA_VISIBLE_DEVICES`. Each invocation prints a fresh
`build/release/test/cpp/log/unit-tests-<id>/` directory before starting tests.
Each process writes its console output (`unittest.log`) and Sirius logs to a subdirectory such as
`shard-0/` or `late_mat/`. With `--failure-summary`, the runner also requests a Catch2 report
(`unittest.trs`) per process. Give concurrent runs separate summary filenames.

`--log-dir` changes the parent directory. Completed and interrupted runs keep their files.
Remove old run directories when you no longer need them.

Multi-GPU tests of direct peer copies skip when a GPU's memory pool does not grant the other GPUs access, as on some PCIe topologies. On a machine whose GPUs must support those copies, set `SIRIUS_TEST_REQUIRE_POOL_PEER_ACCESS=1` so these tests fail instead of skipping.

Iceberg tests use the installed `iceberg` extension by default. Its `iceberg_metadata()` must support [`expected_table_uuid`](https://github.com/duckdb/duckdb-iceberg/pull/1729), as the official build for DuckDB v2.0.1 does. To run the table replacement test against another build, set `SIRIUS_TEST_ICEBERG_EXTENSION`.

```bash
SIRIUS_TEST_ICEBERG_EXTENSION=/path/to/iceberg.duckdb_extension \
  pixi run build/release/test/cpp/sirius_unittest "[iceberg_table_replacement]"
```

To run specific tests, call the test binary directly with a Catch2 tag or test name:
```bash
pixi run build/release/test/cpp/sirius_unittest "[path_utils]"
pixi run build/release/test/cpp/sirius_unittest "strip_file_scheme folds dot, dot-dot and empty segments"
```

## Performance benchmarks

The [Python performance runner](performance/performance_test.py) supports
TPC-H (the default), `--benchmark tpcds` and `--benchmark scale_bench`. See the
[TPC-DS section](performance/README.md#tpc-ds) for TPC-DS data generation and
saved DuckDB reference results, and the
[scale_bench guide](performance/README.md#scale_bench) for named queries,
existing Parquet input layout, `--temp-dir` preparation/cleanup, and fingerprint,
row or Parquet result modes. The [run guide](performance/run.md) also covers
the TPC-H-specific legacy shell and profiling workflows.

## TPC-Havoc queries

[TPC-Havoc](https://github.com/BenchBox-dev/BenchBox/blob/develop/docs/benchmarks/tpc-havoc.md)
rewrites each of the 22 TPC-H queries ten ways: scalar subqueries, CTEs, UNION ALL, window
functions and so on. Each rewrite returns the same rows as the original query, so the set covers
many plan shapes over the same data.

The query files come from [BenchBox](https://github.com/BenchBox-dev/BenchBox), which is MIT-licensed;
TPC-Havoc is derived from TPC-H. They aren't checked in. Instead, `cmake/sirius-tpch-havoc.cmake`
downloads the 22 `qNN.yaml` files and BenchBox's `LICENSE` from a pinned commit into
`build/<preset>/test/tpch_havoc/` when tests are enabled, and checks each file's SHA-256.
Tests load them with `test/cpp/utils/tpch_havoc_queries.hpp`. There are 220 variants, 184 of them
distinct.

```bash
pixi run build/release/test/cpp/sirius_unittest "[tpch_havoc]"
```

To classify them on the GPU outside the test process, one CLI process per query, run
`test/scripts/classify_queries.py --benchmark tpch-havoc`. Its docstring describes the options.

### GPU suite

`test/cpp/integration/test_gpu_execution_tpch_havoc.cpp` runs every distinct query on
`integration.duckdb` (SF 0.1). Each query runs on the CPU first, then on the GPU with
`enable_duckdb_fallback = false`, and the GPU result must match the CPU result. There is one test
case per TPC-H query and one section per rewrite:

```bash
pixi run build/release/test/cpp/sirius_unittest "[TPC-Havoc]~[.]"                         # PR CI's runs
pixi run build/release/test/cpp/sirius_unittest "gpu_execution - TPC-Havoc Q05" -c Q05_V03  # one rewrite
pixi run build/release/test/cpp/sirius_unittest "[TPC-Havoc][parquet]"                    # hidden runs
pixi run build/release/test/cpp/sirius_unittest "[TPC-Havoc][ast_jit]"
pixi run build/release/test/cpp/sirius_unittest "[TPC-Havoc][nvrtc_jit]"
```

PR CI runs the native scan with the default `ast_interpret` evaluator. The parquet scan and the
`ast_jit` and `nvrtc_jit` evaluators run only when selected by tag.

Queries that don't pass yet are listed in `test/tpch_havoc/expectations.yaml`, grouped by root cause,
each group with its outcome (`plan_rejected`, `runtime_failed`, `mismatch` or `skip`) and an open
issue. A listed query must fail the way its entry says; any other query must pass.

- **A fix makes queries pass:** the test fails and names the entry. Delete the queries from it, and
  delete the entry once it's empty.
- **A change breaks a query:** fix it, or add it to an entry with an issue that tracks the fix.
- **The error text changes:** update the entry's `reason` regex.

- **Offline builds:** configure with `-DSIRIUS_TPCH_HAVOC_DIR=<dir>` to use a copy of the same files,
  or with `-DSIRIUS_TPCH_HAVOC=OFF` to skip them. With `OFF`, the TPC-Havoc tests skip.
- **Another copy at runtime:** set the `SIRIUS_TPCH_HAVOC_DIR` environment variable.
- **Moving the pin:** update the commit in `cmake/sirius-tpch-havoc.cmake`, then replace its file list
  with the output of:

  ```bash
  commit=<new commit>
  for f in LICENSE benchbox/core/tpchavoc/variant_sets/q{01..22}.yaml; do
    url=https://raw.githubusercontent.com/BenchBox-dev/BenchBox/$commit/$f
    echo "$f=$(curl -sfL "$url" | sha256sum | cut -d' ' -f1)"
  done
  ```
