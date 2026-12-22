# Parquet output

Sirius can export a query result to a **local directory containing no files** of Parquet parts:

```sql
COPY (
    SELECT * FROM table_a ORDER BY col_a
) TO '/existing-parent/new-results' (
    FORMAT PARQUET,
    PER_THREAD_OUTPUT true,
    COMPRESSION ZSTD
);
```

The completion result is the number of rows written, as with DuckDB's `COPY`.
The destination may be absent or an existing directory tree containing no files.
Preexisting empty subdirectories are allowed and preserved. Files, symlinks, and
nonempty directory trees are rejected. If the destination is absent, its parent
must already exist. Relative local paths are resolved at planning time.
Remote destinations are not supported by the GPU writer.
The destination is validated and, if absent, created before query execution starts,
so an invalid destination fails without computing the query result.

When DuckDB's `enable_external_access` is false, the DuckDB frontend checks the
destination and requires an `allowed_directories` prefix covering its generated
parts before accepting GPU export. `allowed_paths` uses exact matches; `*` does
not authorize generated filenames. For a narrowly scoped destination, configure
both settings before disabling external access:

```sql
SET allowed_paths = ['/tmp/output_dir'];
SET allowed_directories = ['/tmp/output_dir'];
SET enable_external_access = false;
```

The exact path covers DuckDB's destination check, and the directory prefix covers
its parts. A parent-directory grant can cover both. With only exact-file grants,
Sirius declines GPU planning and uses the existing fallback policy; DuckDB checks
each actual output filename if it runs the statement on CPU. No DuckDB permission
objects enter the Sirius output operator.

## Options and fallback

The initial option allowlist is `FORMAT PARQUET`, `PER_THREAD_OUTPUT true`, and
`COMPRESSION`. The multi-file flag is required; omitting it requests DuckDB's
single-file behavior, which Sirius does not implement. Sirius writes **one part per
arriving nonempty batch**, rather than one part per thread. It neither combines nor
splits batches to target a file size. Encoded bytes will differ from GPU batch bytes.

Only Parquet COPY with `PER_THREAD_OUTPUT true` is a GPU COPY candidate. `COPY FROM`,
`IMPORT DATABASE`, CSV exports, and single-file exports execute on DuckDB regardless
of `enable_duckdb_fallback`; these are ordinary CPU operations, not GPU fallbacks.
The flag controls planning and execution failures of GPU candidates, rather than
disabling all DuckDB execution. SQL `PREPARE`/`EXECUTE` and the prepared-statement
API use the same candidate and option checks as direct statements.

Within multipart Parquet COPY, explicit unsupported options, codecs, and result
types decline GPU planning with a logged reason. The original DuckDB plan runs when
fallback is enabled; with `SET enable_duckdb_fallback = false`, the statement fails instead. DuckDB binding
errors remain binding errors. MAP and SQL types without a lossless export mapping
are currently CPU cases. JSON also declines GPU export, including nested JSON,
because writing it as VARCHAR would lose DuckDB's JSON annotation.
LIST, STRUCT, ARRAY, and supported scalar types carry
recursive names and decimal precision metadata into the writer.

Scanning `DECIMAL(p,s)` columns with precision 1–4, such as `DECIMAL(4,2)`, is
currently unsupported by the GPU scan/type mapping. Such exports follow the same
planning-time fallback policy; the output operator does not add scan support.
This existing limitation is tracked separately in
[issue #2653](https://github.com/sirius-db/sirius/issues/2653).

Available codecs depend on the installed cuDF Parquet writer and its runtime
configuration. Sirius recognizes uncompressed, Snappy, Gzip, Brotli, Zstd, and LZ4
(including `none` and `lz4_raw` aliases), and checks cuDF's Parquet-writing
capabilities before accepting a request. This is separate from spill/pin compression.

The default is configured through Sirius YAML:

```yaml
sirius:
  output:
    parquet:
      compression: snappy
```

An explicit SQL `COMPRESSION` overrides the config; the built-in default is Snappy.
The default is captured into the query's owned specification. CPU fallback retains
DuckDB's own defaults when SQL did not explicitly specify a codec.

## Parallelism and order

The terminal writer is pipelineable: it consumes arriving batches on the task's
GPU without gathering the entire output or converting it to DuckDB CPU result rows.
Independent tasks and GPUs can write different parts concurrently. Existing safe
grouped-merge fusion can feed it directly; additional sort-merge fusion is not
required or enabled by this feature.

GPU COPY currently supports single-node execution only. Distributed execution with
`sirius_exchange_peers` does not support the export sink and follows the planning
fallback policy.

The first input with rows selects positioned or unordered mode. Empty inputs do
not select a mode. Positioned filenames contain a zero-padded 20-digit position
and a batch-within-input ordinal. Unordered filenames use an operator-local atomic
index. Sparse positions are allowed; duplicate positions from separate inputs and
mixed positioned/unpositioned nonempty inputs fail the export. Retried inputs use
the same file identities and cannot duplicate successful rows.

Filename sorting reconstructs the **encoded part sequence** for positioned results.
A consumer must honor that sequence and the order inside each part. An ordinary
parallel Parquet directory scan does not itself guarantee SQL row order.

## Failure and cleanup

Like DuckDB's multi-file COPY, Sirius writes parts directly into the destination.
Files can be visible, incomplete, or missing their Parquet footer while COPY is
running. There is no atomic publication of the entire directory; consumers should
wait for COPY to succeed before reading it. A wholly empty result produces one
schema-only part with zero rows.

Every part is first reserved with exclusive creation. An existing filename causes
an error without overwriting it. The export tracks only files it successfully
reserved. Failed encoding attempts remove their owned parts before retrying; a
completed logical input is recorded only once. Retry accounting uses the original
task ID from input delivery metadata within a query-local export session, so
separate CTE/UNION deliveries of the same physical batch are
counted separately while rescheduled attempts retain their identity. Physical
batch IDs and shared storage remain unchanged. Concurrent exports into the same directory
are not a supported coordination mechanism: they can fail directory validation or
filename reservation, but failed reservations do not grant ownership of another
writer's file.

On runtime failure or cancellation, Sirius retires asynchronous work, then attempts
to remove all files owned by the failed export, including completed parts. It removes
the destination directory only if this export created it and it is still empty.
Preexisting directories and unrelated files are preserved; cleanup never recursively
removes the destination. Cleanup is best effort and is retried during destruction.
Runtime failures **are not replayed on the CPU**, even when fallback is enabled.

`OVERWRITE`, `OVERWRITE_OR_IGNORE`, and `APPEND` remain unsupported GPU options and
follow the existing planning-time CPU fallback policy. The GPU writer never deletes
or replaces preexisting output. These modes are deliberately not emulated by the
cleanup mechanism.

Once COPY succeeds, cleanup preserves the output. SQL transaction rollback does not
undo a successful export. Process crashes or cleanup failures can leave partial
output behind; there is no crash-recovery service or `fsync` durability guarantee.

## Implementation boundary

`src/planner/sirius_plan_copy.cpp` is the DuckDB adapter. It validates bound options
and builds `sirius::output::parquet_export_spec`, including a recursive Sirius-owned
schema. Runtime writer/session interfaces contain no DuckDB values, logical types,
client contexts, or registered-state lookups. The physical sink uses the engine's
existing operator/pipeline infrastructure; another frontend can supply the same
export specification. `sirius_interface.cpp` converts only the completion metadata
back into a DuckDB result.

The export session owns filename allocation, retry accounting, and owned-file cleanup.
The cuDF adapter owns Parquet metadata and encoding. The sink uses prepared batch
read handles and the task stream, with a conservative encoding-workspace estimate.

## Benchmarks

`test/performance/performance_test.py`, `run_tpch_parquet.sh`,
`run_tpch_duckdb.sh`, and `benchmark_and_validate.sh` accept:

```text
--result-format parquet --parquet-compression snappy
```

The Python runner's existing `--output` selects the benchmark root. Shell runners
use `OUTPUT_DIR`, or an engine-specific `tpch-parquet-output` directory. Every
query/iteration writes into a fresh `q<N>/parquet_iter<I>` directory. SQL setup and
cleanup around a query (notably Q15) are not put inside `COPY`. Export timing covers
query execution, file production, and completion, not subsequent readback or cleanup.

GPU export benchmarks disable CPU fallback, so unsupported GPU cases fail rather
than recording CPU work under a GPU label. Both engines receive the same explicit
codec. Input cache/pinning and session reuse are retained. Footer-only inspection between iterations avoids warming the entire output in the OS
cache; full value comparison runs after timing. GPU runs also verify cuDF writer
attribution in each Parquet footer. Sidecar JSON records rows,
parts, bytes, and requested codec; generated COPY SQL is retained. Python
`--validation` and the shell comparison validate Parquet schemas and exact row
multisets, including multiplicity, for all iterations; equal COPY counts alone do
not constitute validation. This exact comparison does not use the text validator's
floating-point tolerance. Reusing `--duckdb-results` is currently text-only; for TPC-H,
`--expected <REF>` compares the Parquet answers with stored expected answers instead
(see `test/performance/run.md`).

CPU/GPU file counts and sizes may differ because the engines batch differently.
Parquet result mode currently requires the serial benchmark runner
(`--concurrency 1 --concurrency-mode identical`). The concurrent read-only runner
rejects Parquet result mode rather than measuring client results as file export.
Export measurements must not be mixed with query-only timings or interpreted as
isolated writer cost. The default benchmark mode still returns normal client rows.

Nsight (`--precmd nsys`, including S3 input) and GDB (`--precmd gdb`, local input)
also execute COPY for Parquet result mode. They retain the generated SQL and
use separate output paths per iteration, disable GPU fallback, and verify cuDF
writer footers after the profiled process exits. Setup and cleanup statements
are excluded from the recorded iteration timing.
