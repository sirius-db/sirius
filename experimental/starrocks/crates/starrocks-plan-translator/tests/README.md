Run the translator tests from `experimental/starrocks`:

```sh
pixi run -e cn cargo test -p starrocks-plan-translator
```

The optional execution test runs the translated plan in DuckDB. It checks distinct
BIGINT sum/count values through sort materialization, a projection, and repeated
and computed final outputs. It tests Substrait execution on CPU; it does not require
a Sirius build or audit GPU operators.

Install DuckDB in a Python environment and install its Substrait extension once:

```sh
python3 -c 'import duckdb; duckdb.connect().execute("INSTALL substrait FROM community")'
PYTHON=/path/to/python3 pixi run -e cn cargo test -p starrocks-plan-translator \
  execute_same_type_aggregate_sort_and_project_outputs -- --ignored
```

`recorded_fragments.rs` translates fragments the FE actually sent. Its fixtures are thrift
binary files re-encoded from the CN's `SIRIUS_CN_DUMP_FRAGMENTS` Debug dumps. To add one,
convert the dump with the cn env's thrift compiler on the path:

```sh
pixi run -e cn python3 crates/starrocks-plan-translator/tests/fixtures/debug_to_thrift.py \
  fragment-0112.txt crates/starrocks-plan-translator/tests/fixtures/<dir>/<name>.bin
```

### Native libSirius plan conversion

Engine-enabled CN builds compile the converter automatically. From
`experimental/starrocks`, `pixi run cn-test` runs its tests alongside the CN tests.
To run just the converter tests against an existing `libsirius.so` build,
set `SIRIUS_BUILD_DIR` to the build directory and run:

```sh
pixi run cargo test -p starrocks-plan-translator --features native-plan --test native_plan
```

The tests construct and inspect plans without opening the captured paths or creating
a GPU context. The dependency on the public Rust plan bindings is tracked in #2662.

The two `1cn-files-filter` fixtures came from the pinned StarRocks FE
(`8a8e1864`) and a single local Rust CN started with `SIRIUS_CN_DUMP_FRAGMENTS`.
To reproduce them, first create the files in an existing `/tmp/sirius-2838`
directory. For example, run these statements in DuckDB as a fixture writer:

```sql
COPY (SELECT id FROM (VALUES (NULL::BIGINT), (9), (10), (11), (42)) ids(id))
TO '/tmp/sirius-2838/ids.parquet' (FORMAT PARQUET);
COPY (SELECT * FROM (VALUES (true, 5::BIGINT), (false, NULL::BIGINT)) x(active, score))
TO '/tmp/sirius-2838/scores.parquet' (FORMAT PARQUET);
```

From the StarRocks client, select a writable database and run:

```sql
SET single_node_exec_plan = true;
SET pipeline_dop = 1;
SET parallel_fragment_exec_instance_num = 1;
CREATE VIEW mvp_ids AS SELECT * FROM FILES("path"="file:///tmp/sirius-2838/ids.parquet", "format"="parquet");
CREATE VIEW mvp_scores AS SELECT * FROM FILES("path"="file:///tmp/sirius-2838/scores.parquet", "format"="parquet");

SELECT * FROM mvp_ids WHERE id > 10;
SELECT * FROM mvp_scores WHERE score <= 7;
```

Each SELECT produced one `FILE_SCAN_NODE` with a scan conjunct, identity output
expressions, and a MySQL result sink. Use the re-encoding command above on each
SELECT's dump to produce `scan.bin` and `scores.bin`, respectively. Schema discovery
and view creation can produce other dumps. Capture needs only the FE assignment,
so a CN built with `--no-default-features` suffices.

### Run the query through the native CN

With a local FE running, start one engine-enabled CN from `experimental/starrocks`:

```sh
pixi run cn-run --plan-backend=libsirius
```

The default backend is `substrait`. For the native run, leave
`SIRIUS_CN_TRANSLATE_ONLY` unset. Connect with `pixi run client` and confirm
the CN is alive with `SHOW COMPUTE NODES`. In a writable database, use the
fixture, view, and single-node session settings above. Run these checks in that session:

```sql
SELECT * FROM mvp_ids WHERE id > 10;       -- 11 and 42, in either order
SELECT * FROM mvp_ids WHERE id > 100;      -- zero rows
SELECT id + 1 FROM mvp_ids WHERE id > 10;  -- unsupported projection error from the CN
```

The CN log records the native row and batch counts after a successful execution.
