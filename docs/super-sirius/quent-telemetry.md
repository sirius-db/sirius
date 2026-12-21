# Quent Telemetry & Tracing

> **Experimental.** Quent based instrumented telemetry is under active development and the emitted schema may change.

Sirius instruments query execution with [Quent](https://github.com/rapidsai/quent),
a modular instrumentation based telemetry toolkit to better understand runtime
behaviours of complex applications. When a query runs, Sirius emits structured
traces describing the engine, the plan (operators, ports, edges), executor
/task-manager threads, task queues, and per-query activity. These traces are written
as newline-delimited JSON (ndjson) files by default that Quent's analyzer server then ingests
and renders as an interactive timeline in your browser.

## 1. Enable the exporter

Telemetry is controlled entirely by the Sirius YAML config (see the
[Configuration reference](configuration.md#telemetry) for where config files are resolved). Enable
the Quent exporter and choose an output directory:

```yaml
sirius:
  telemetry:
    enable_quent: true
    output_directory: telemetry_data
    engine_name: siriusDB
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enable_quent` | bool | `true`; `false` in released extensions | Emit Quent telemetry as NDJSON files. When `false`, nothing is written. |
| `enable_nvtx` | bool | `false` | Capture NVTX ranges from Sirius and dependency images such as libcudf into Quent. No-op when `enable_quent` is `false`. |
| `output_directory` | non-empty string | `telemetry_data` | Directory for Quent telemetry files. |
| `engine_name` | non-empty string | `siriusDB` | Engine name reported in engine-level telemetry. |
| `nvtx_injection_lib` | string | empty | Optional NVTX injection-library override. Normally unnecessary: a loadable Sirius uses its own DSO, while a Sirius-enabled DuckDB executable resolves the initializer from itself. `NVTX_INJECTION64_PATH` takes precedence. Used only when `enable_nvtx` is `true`. |

With `enable_nvtx: true`, Quent captures NVTX emitted by dependency images such as libcudf in both deployment modes. A
loadable Sirius is its own injection DSO. A DuckDB executable with Sirius linked into it exports the
same initializer and handles NVTX's private injection token inside the executable, so it does not
ship a sidecar DSO.

Load the config through the normal resolution path — usually by setting
`SIRIUS_CONFIG_FILE=/path/to/sirius.yaml` before loading the extension. Any Sirius query run with
`enable_quent: true` then writes ndjson files into `output_directory` as NDJSON.

## 2. Label your queries (optional)

Per-query labels are configured separately from the YAML config and make individual queries easy to find while analyzing multiple queries. A label can be set with the `sirius_set_query_label` SQL function or inline with
the `query_label` named parameter on `gpu_execution(...)`:

```sql
-- Applies to the next Sirius query, including transparent plain-SQL execution.
CALL sirius_set_query_label('tpch_q1_iter1');
SELECT * FROM lineitem WHERE l_orderkey < 100;

-- Inline label for an explicit gpu_execution call.
CALL gpu_execution(
  'SELECT * FROM lineitem WHERE l_orderkey < 100',
  query_label = 'tpch_q1_iter1'
);
```

`sirius_set_query_label` is consumed once by the very next Sirius query. For an explicit
`gpu_execution(...)` call, an inline `query_label` parameter takes precedence over a pending label set
with `sirius_set_query_label`. Unlabeled queries are reported as `unnamed_query`.

## 3. Generate telemetry

Run any query with the exporter enabled and telemetry files appear under `output_directory`.

### TPC-H helper

For TPC-H Parquet runs, `run_tpch_parquet_and_generate_telemetry.sh` runs the queries, labels each
`(query, iteration)` pair with `sirius_set_query_label` before executing it, and writes the Quent
files to `sirius.telemetry.output_directory`:

```bash
pixi run -- ./test/performance/run_tpch_parquet_and_generate_telemetry.sh \
  --iterations 1 \
  --parquet-dir /data/tpch/sf100/p16/zstd-8/ \
  100
```

The trailing `100` is the TPC-H scale factor. If no query numbers are provided, all 22 queries are
run; append query numbers to limit the run, e.g. `100 1 6 9`.

The script uses `test/performance/tpch_telemetry_sirius.yaml` by default, which only enables
telemetry. Pass `--config <path>` when the workload also needs custom memory, executor,
scan-cache, or operator settings:

```bash
pixi run -- ./test/performance/run_tpch_parquet_and_generate_telemetry.sh \
  --config ~/.sirius/sirius.yaml \
  --iterations 1 \
  --parquet-dir /data/tpch/sf100/p16/zstd-8/ \
  100 1 6 9
```

See [TPC-H Performance Testing](../../test/performance/run.md) for the full benchmarking
workflow.

## 4. Visualize

Wait for the recording to finish before opening it. The native server and browser viewer
validate each query, task, and data batch. If a sequence of state transitions is invalid or
incomplete, the analyzer rejects the recording for that engine and reports the entity type
and UUID.

Recordings from older Quent versions may be incompatible. A single incompatible recording
can prevent the analyzer server from discovering any engines in the same directory. Keep
recordings with different schemas in separate directories by configuring
`sirius.telemetry.output_directory` accordingly.

Start the Quent analyzer server over the telemetry directory. The `quent` Pixi task runs the
telemetry server with the UI enabled and defaults to `./telemetry_data` as the telemetry data directory:

```bash
pixi run quent                          # serves Quent UI, reading data from /telemetry_data
pixi run quent /path/to/telemetry_data  # if you used a different output_directory
```

Then open Quent UI at `http://localhost:8080` and select the captured Sirius engine/query to explore its
timeline.

## 5. Share as a browser bundle (optional)

A hosted Quent viewer can open a trace without a server by loading a `.quent-browser` file. Convert
a completed telemetry directory (or a Quent ZIP) with:

```bash
pixi run -e browser quent-browser-bundle
pixi run -e browser quent-browser-bundle /path/to/telemetry_data out.quent-browser
```

The input directory should have data from exactly one engine. If you have telemetry from
multiple runs, move each into its own directory before converting.

The converter refuses to overwrite an existing bundle. To replace it, append `-- --force`
to the Pixi command. The viewer validates the recorded state transitions when it opens the bundle.

See the [browser crate README](../../rust/crates/telemetry/browser/README.md#hosting-guidance)
for the analyzer build and hosting contract.

## Example Screenshots

**Default view** — the query plan on the left and the per-resource execution timeline
(executor threads, task-manager loops, task queues) on the right.

The schema assigns memory spaces, channels, task queues, and thread groups to a worker.
The analyzer uses their optional GPU references to group them under the corresponding
`gpu-N` device in the timeline. Resources without a GPU reference stay under the worker.
For example, the task scheduler runs in the worker's `shared-thread-group`.

To inspect the tree offline, set `CONTEXT_DIR` to the UUID-named directory under
`output_directory` that contains the engine initialization event. From the repository root, run:

```bash
pixi run cargo run --manifest-path rust/Cargo.toml -p sirius-telemetry-analyzer \
  --example print_resource_tree -- "$CONTEXT_DIR"
```

![Quent standard view](quent-screenshots/standard.png)

**Operator timeline** — selecting an operator or pipeline highlights it in both the plan and the
timeline, so you can see exactly when and where it ran across the resources.

![Quent operator timeline](quent-screenshots/operator-timeline.png)

**Operator stats** — the Operators tab tabulates per-operator/per-pipeline statistics (e.g.
duration), grouped and sortable, to, for example, quickly find the most expensive operators in the query.

![Quent operator stats view](quent-screenshots/operator-stats-view.png)
