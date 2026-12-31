# Paimon conformance corpus

These six small tables are real Paimon writer output. Hand-authored SQL answers
cover append duplicates, primary-key update/delete/reinsert histories, historical
reads, NULL/decimal/string/date values, empty tables, and multiple partitions/files.
The CPU conformance suite compares values and SQL types, then checks connection
liveness. [Sirius #2213](https://github.com/sirius-db/sirius/issues/2213) tracks
acceptance of the native GPU path.

## Qualification coverage

Use [#2181](https://github.com/sirius-db/sirius/issues/2181) for the support
contract and [#2213](https://github.com/sirius-db/sirius/issues/2213) for
acceptance. The entries below describe what each test can establish on a
specific build. They do not certify a release.

| Input and mode | Evidence | Limits |
| --- | --- | --- |
| Local append, main branch, Parquet and Avro manifests | The direct pair and history check BIGINT and DECIMAL(12,2), NULLs, duplicates, fallback disabled, GPU consumption and forced CPU rejection. | One GPU. No claim for every filter, join, prepared statement or DECIMAL(15,2) route. |
| Signed SQL and SDK controls | Typed results, snapshot and refusal checks. The SDK oracle compares physical plans with writer expectations and checks copied append rows through TableRead. | A CPU result or execution counter alone cannot prove GPU consumption. The unit host registers Sirius before loading Paimon. |
| Primary keys | The full build runs deletion-vector and merge-on-read component checks and signed SQL on the keyed fixtures. | Separate from append. First-row signed GPU qualification, DV64 and continuous per-query keyed trace coverage remain open. |
| Wide TPC-H tables | Report automatic result correctness and strict GPU coverage separately. The full SF10 and SF100 layouts include unsupported columns even in queries projecting only numeric fields. | Historical qualification observed 22/22 correct with fallback and 0/22 strict GPU at each scale. Recheck the tested revision before quoting coverage. |
| Performance and resource bounds | Record cold start separately from warm paired orders, CPU and GPU limits, correct completions, fallbacks, queue delays, read bytes, row groups and peak memory. | These correctness tests measure no speedup, page pruning, late materialization, concurrent throughput, multi-GPU or object store behavior. |

## Pinned source build

The optional native suite builds `paimon.duckdb_extension` from source before
reading the corpus. It needs no hosted Paimon binary or community installation.
`source-build.json` pins the extension, native reader and DuckDB source archives
by commit, size and SHA256, together with the build options. Native dependencies
use the upstream bundled versions and checksums. The recipe pins DuckDB
v2.0.1 commit `8d78114e90a53823803660bf821f6073ac87da8c`
on Linux x86_64. Other revisions and platforms require a reviewed recipe update.
Install GNU `patch` on the build host so paimon-cpp can apply its Arrow and ORC
patches. The extension source is maintainer mrdrivingduck's v2 adaptation,
pinned at `307fc34c04623fe18f0ac39125b6319ea0013c0f`; it is not a floating branch.
See [dependency download evidence](DEPENDENCIES.md) for the enabled direct and
nested downloads, exact checksum-enforcement rules, and Python download policy.

Build through the repository's locked Pixi environment. The local-filesystem
recipe disables OSS, S3 and REST and produces a loadable extension for the Sirius
CLI. It does not add a Paimon dependency to ordinary Sirius builds. Cold builds
compile native dependencies including Arrow and Parquet and take longer than
reading this small corpus.

A build receipt records the source recipe, builder, shared downloader and Pixi lock hashes, compiler
versions, target executable identity/hash, and output size/hash. The runner
requires that receipt by default and rejects stale inputs, a changed executable,
or changed extension bytes. This is provenance from a trusted local builder,
not a signed attestation or a promise of byte-identical rebuilds. A successful
build does not qualify reader correctness; conformance must pass separately.
Receipts without the current downloader hash require a fresh build; do not update
old receipts by hand.

`qualified-artifacts.json` retains historical community-binary identities for
explicit `--registry` investigations. Those results do not qualify a newly built
reader. Qualification covers the committed fixtures, not general Paimon support.
Sirius GPU regressions exercise the surrounding engine; Paimon reads use the CPU.
Dated validation results and delivery status belong in the pull request.

Known limit: [duckdb-paimon #95](https://github.com/polardb/duckdb-paimon/issues/95)
reports stale same-key updates with a Flink-written composite primary key, subset
bucket key, two buckets, and overlapping level-0 files. These one-bucket,
one-column-key fixtures do not establish correctness for that workload. This
corpus also excludes concurrent writers, schema evolution, deletion vectors,
other merge engines, remote storage, and statement-bound snapshot guarantees.

## Manual checks and reading

Native CPU conformance requires a manual build and run. The Check workflow selects
the standard-library harness tests in its lint job and the C++ replay in
the stable x64 GCC release build. Neither selection runs the installed pair.

The standard-library harness tests require Git and Python 3.11 or later; Python 3.12
is recommended. They need no native build, extension, GPU, external network, or corpus
regeneration. Download tests use a temporary loopback HTTP server:

```bash
pixi run --locked python3 -m unittest discover \
  -s test/cpp/integration/data/paimon_conformance -p 'test_*.py' -v
```

Run repository commands from its root using its Pixi environment. On a Mac without
the Linux CUDA environment, the same unittest command can run through an isolated
CPU-only Pixi environment containing Python 3.12. The subprocess fixtures check
harness behavior, including rejection of failed, incomplete or undiscovered tests.

### Direct Parquet decode

[Q01 and Q02](https://github.com/sirius-db/sirius/issues/2213) require direct
cuDF reads and an authenticated CPU counterexample. The C++ cases check
typed rows, session settings, executor starts and the measured Quent pipeline.
They record the byte range emitted by each SQL statement. After process exit,
`run_e2e.py` checks the matching bind, file and row-group decodes, GPU scan
consumption and completion against the committed append writes. Every trace
byte must belong to a measured window. For these unfiltered append scans,
the descriptor trace must report selected and decoded row counts on the
first file of each group. Both must match the sum of the group's file rows
and the consumed row count. Only an instrumented SDK emits a separate
ready/end pair for the child PID with zero reader attempts, batches and rows.
With the official descriptor SDK, the launcher reports those counters as `N/A`. The
signed CPU control uses its own extension. A passing Catch2 report alone
cannot qualify a route. The standalone launcher checks file coverage and
order. It has no independent snapshot of the SDK plan before packing, so
it reports `original_plan` as `NOT RUN`. Checking descriptor boundaries
requires the file positions from the same planning call.

The CPU replay compiles the same C++ window checker against DuckDB's yyjson.
It uses normalized telemetry and rejects legacy reader and import records.
The Python tests exercise the launcher and mutate trace fields. Both are
checker tests. Use the installed build below for execution evidence.

```bash
git submodule update --init --depth=1 duckdb
pixi run --locked python3 -m unittest discover \
  -s test/cpp/integration/data/paimon_conformance -p route_replay_test.py -v
```

### Signed DuckDB CPU control on Linux

Use the repository's `sirius_extension_host` target. This hidden case needs a
matching signed Community Paimon installation, including the adjacent `.info`
file. With a DuckDB CLI matching the host, run `INSTALL paimon FROM community;`
once and take the extension path from `duckdb_extensions()`. Freeze the files
before the run. The Linux amd64 DuckDB v2.0.1 control used extension SHA256
`79e70c45fd422c9ce859c6e30797dde739c0c08f2a19fe77950b46cf509e8eed`.
For another release use its independently verified digest.

Start at the repository root and follow the [source setup](../../../../../docs/README.md#quick-start),
including submodule initialization. Root configuration requires the CUDA build
toolchain and cuDF 26.12 or newer. On a Linux builder without a driver, set
`CONDA_OVERRIDE_CUDA=13` as in the Check workflow. The test itself needs no GPU.

```bash
pixi run --locked cmake --preset release
pixi run --locked cmake --build build/release --target sirius_extension_host
host=build/release/test/cpp/sirius_extension_host
corpus=test/cpp/integration/data/paimon_conformance
export SIRIUS_PAIMON_TEST_EXTENSION="$(realpath "$HOME/.duckdb/extensions/v2.0.1/linux_amd64/paimon.duckdb_extension")"
export SIRIUS_METADATA_TEST_WAREHOUSE="$(realpath "$corpus/warehouse")"
SIRIUS_DISABLE=1 pixi run --locked python3 "$corpus/run_e2e.py" \
  --group signed-cpu --binary "$host" --sha256 "$(sha256sum "$host" | cut -d' ' -f1)" \
  --provider-sha256 79e70c45fd422c9ce859c6e30797dde739c0c08f2a19fe77950b46cf509e8eed \
  --output build/paimon-signed-cpu
```

The existing Test workflow checks the reader recipe against the built DuckDB CLI
and verifies this hidden case in the host's Catch2 XML on the default Linux x64
builder. The Integration build also installs the signed provider in a fresh
home and runs the CPU control on Linux x64 with the digest above. Its build
artifact retains the discovery and execution XML and the launcher report.
A missing or changed provider fails the job.

Discovery is mandatory for every group. The fixed cases must carry exactly the selected group, hidden and
isolation tags. The launcher checks case names and the execution filter.
The signed control pins the writer manifest independently of the selected
warehouse. Update that digest only after reviewing a regenerated corpus.
The test loads by name with signature verification on,
checks the physical scan and callback module, and verifies that the result
collector uses the original plan. Swapping the observed read columns must fail
even with unchanged names and rows. Snapshot 1 must yield three typed rows, including a duplicate and a NULL.
After the binder rejects missing snapshot 999, the same connection must resolve
the latest snapshot to 2 and return all four expected rows. This CPU
control runs without the native SDK or a GPU. The launcher leaves the Sirius
forced-CPU rejection, GPU pair, historical GPU case and direct decode
`NOT RUN`. Requesting either GPU group against this host fails.

### Stock SDK controls on Linux

The [Integration workflow](../../../../../.github/workflows/integration.yml)
uses the repository Pixi lock and runs alongside Test on relevant pull requests,
weekly and on manual dispatch. It does not run for every merge queue entry.
The CPU builder targets the T4 runner (CUDA architecture `75`). For a different
build target set `SIRIUS_PAIMON_CUDA_ARCH` to its numeric architecture.
Preinstall `patchutils` for `lsdiff` to avoid the Ubuntu package download.
The SDK supports its own `PAIMON_THIRDPARTY_MIRROR_URL` prefix for bundled
dependencies. Keep its upstream checksum checks enabled. Both profiles build `sirius_unittest` with
`SIRIUS_ENABLE_PAIMON_SDK=ON` and the same upstream Apache Paimon C++ SDK
commit pinned by `PAIMON_REVISION` in the workflow.
Planner builds with older SDKs that lack split descriptors omit the SDK
oracle and cannot run this qualification suite.
The GPU job verifies the archive, revisions and fixtures before discovery.
For the bound-scan veto it runs the policy and signed SQL groups. Session
routing adds checks for provider authentication, predicate safety and
resource limits. The [driver](../../../../../test/scripts/run_paimon_sdk_tests.py)
requires the named cases for the selected profile and checks that every
discovered case in each executed group ran. Policy checks alone cannot
establish direct GPU decode.
Keep the build and test checkouts at the same commit.

For a local SDK-enabled build in `build/release`, use the CMake options in
[the build script](../../../../../test/scripts/paimon_sdk.sh). The CI build
directory is `$PAIMON_CI_ROOT/sirius-build`. From the local build checkout,
put the SDK libraries on the loader path, reserve one GPU and use a fresh
report directory.

```bash
SIRIUS_TEST_SINGLE_GPU=1 pixi run --locked python3 test/scripts/run_paimon_sdk_tests.py \
  build/release/test/cpp/sirius_unittest build/paimon-sdk-reports --stock-controls
```

For the routing cases, install the signed provider in a fresh home as above
and use that same `HOME` when running the command. Add `--sql-policy bound`
for the original veto or `--sql-policy session` when the session option is
available. Both require `--provider-sha256` with the independently verified
extension digest from the signed CPU instructions. The policy cases use
`LOAD paimon` with the default Linux amd64 DuckDB v2.0.1 installation under
that `HOME`. Point `SIRIUS_PAIMON_TEST_EXTENSION` at that file. CI chooses from the source tree before inspecting test reports.

The stock command also probes the descriptor API at build time and checks
reordered append mappings, an empty table, an unknown snapshot, deletion
masks and merge runs at runtime. It checks copied append rows and a known PK filtering discrepancy against
the committed answers, plus the shared Arrow driver suite. Neither control
qualifies a SQL GPU route. For a planner-only build with the pinned SDK,
replace `--stock-controls` with `--planner-read-plan` to require descriptor
planning tests. CI selects the profile from the source tree before discovery. For a
relocated build, set `SIRIUS_TEST_PROJECT_ROOT` and
`SIRIUS_TEST_PAIMON_SDK_LIB_DIR` to the absolute checkout and SDK library
directories on the test machine.

### Generate deletion-vector tables

Use a JDK supporting Java source-file launch and a directory containing
`paimon-bundle-1.3.1.jar`, Hadoop client API and runtime 3.3.6, commons-logging
1.2 and SLF4J API and simple 1.7.36. With `JARS` pointing to that directory,
create a fresh local warehouse outside the checkout.

```bash
corpus=test/cpp/integration/data/paimon_conformance
out="$(mktemp -d)/tables"
java -Xmx512m -XX:ActiveProcessorCount=2 -cp "$JARS/*" "$corpus/GenerateDeletionVectors.java" "$out"
mkdir "$out/links"
for name in history groups; do ln -s "../$name/tpch.db/dv" "$out/links/$name"; done
export SIRIUS_TEST_DV_ROOT="$out/links"
```

The history table has 16 buckets. All four keys land in bucket zero. Snapshot
4 masks all four original rows, updates three keys and deletes key 2. Snapshot
6 reinserts key 2. The single-bucket groups table updates six of 12,000 rows
at snapshot 4. The 16 KiB block setting gives 27 row groups in the first file,
with groups 4, 9 and 26 starting at rows 1816, 4086 and 11804. Check these
offsets and the 28-byte history index before using positional assertions.
Keep one frozen copy for both readers. File UUIDs and timestamps change on
regeneration. These fixtures cover deletion vectors only. Merge-on-read
requires separate inputs and an independent primary-key oracle.

### Partition and first-row inputs

Use the same Paimon 1.3.1 classpath as the deletion-vector generator. From the
repository root, write a fresh warehouse and check its Java batch reads against
independent answers before using any SQL cases.

```bash
corpus=test/cpp/integration/data/paimon_conformance
out="$(mktemp -d)"
java -Xmx512m -XX:ActiveProcessorCount=2 -cp "$JARS/*" "$corpus/GeneratePartitioned.java" "$out/warehouse"
(cd "$out" && find warehouse -type f -exec sha256sum {} + > warehouse.sha256)
pixi run python "$corpus/partition_cases.py" "$out/warehouse" "$out/warehouse.sha256" > "$out/cases.json"
```

Each output case supplies a snapshot-pinned SQL statement, ordered column
names and types, and an unordered multiset of rows. Run the Python command
on the machine that will resolve the table paths. Preserve the generated
warehouse with its per-table JSON and pin the complete inventory before
sharing it. The Java reader captures every snapshot after both commits.
Regeneration changes file names. The Python check compares the captured
answers and layout with the fixture contract. It uses the existing DuckDB
Python client to check both physical writes for key 7, including the hidden
conflicting values. It does not execute the emitted SQL.

Both partitions have bucket 0 and key 7. The two writes supply 101 then
102 in partition 10 and 201 then 202 in partition 20. Append retains both,
first-row keeps the original, and deduplicate keeps the replacement. The
DV example masks row zero of each older file. The merge-on-read example
retains overlapping runs. The two-key append table partitions by q,p in
that order and distinguishes a null p from zero. Paimon 1.3.1 writes the
partition columns to these files. These fixtures do not establish support
for omitted physical columns.

For [first-row](https://github.com/sirius-db/sirius/issues/3074), snapshot
3 precedes lookup compaction. New keys become visible at snapshot 4.
First-row uses no deletion vectors. Verify direct-read eligibility on the
actual native SDK plan before expecting GPU execution. A Java split flag
alone cannot establish that guarantee. For an empty partition match, require
a successful filtered plan with no files. A residual predicate can return
zero rows after reading nonempty input. Neither an empty result nor the
generated case list qualifies a GPU route.

### Direct SQL and forced-CPU pair

On pull requests, scheduled runs and manual dispatch, Integration automatically
enables native SQL routing when Git tracks every path in the workflow's
`native_stack` list (append planner, decoder, deletion vectors, deduplication
and SQL routing). This profile runs the hidden pair and history groups.
Otherwise the stock profile discovers both groups and reports their execution
as `NOT RUN`. Selecting **Integration → Run workflow → native** forces the
native profile even on an incomplete checkout, so missing prerequisites fail
the job. The two direct groups check the committed nonempty append
snapshots on a single GPU with a direct scan-to-collector plan. They do
not qualify empty plans, filters, joins, retries or keyed scans.

For a local descriptor build, use the same signed provider installation
and canonical paths as below. Put the full source commit IDs for `base`,
`head`, `sirius`, `duckdb` and `paimon_sdk` in a JSON object. The driver
uses this build record and hashes the binary, signed provider, shared
runtime, fixtures and each generated config before execution. Local
hashes alone do not establish build provenance.

```bash
SIRIUS_TEST_SINGLE_GPU=1 pixi run --locked python3 test/scripts/run_paimon_sdk_tests.py \
  build/release/test/cpp/sirius_unittest build/paimon-direct --read-plan --sql-policy session \
  --provider-sha256 79e70c45fd422c9ce859c6e30797dde739c0c08f2a19fe77950b46cf509e8eed \
  --descriptor-revisions "$REVISIONS_JSON"
```

Set `SIRIUS_PAIMON_TEST_EXTENSION` to the signed extension and
`SIRIUS_TEST_PAIMON_SDK_LIB_DIR` to a directory on the loader path containing
regular-file copies (`cp -L`) of `libpaimon.so` and the format and filesystem
plug-in shared libraries (`O_NOFOLLOW` rejects CMake `SOVERSION` symlinks).
Ensure the binary uses `DT_RUNPATH` (modern Linux default `-Wl,--enable-new-dtags`,
where `LD_LIBRARY_PATH` overrides the build-tree runpath) and verify with `ldd`
that `libpaimon.so` resolves to `SIRIUS_TEST_PAIMON_SDK_LIB_DIR/libpaimon.so`,
because `load_paimon_modules()` requires the plug-ins to reside alongside the
linked `libpaimon.so`. `test/cpp/integration/data/paimon_keyed/tpch.db`
provides the committed `history` and `mor` fixtures automatically when
`SIRIUS_PAIMON_KEYED_DB` is unset; set `SIRIUS_PAIMON_KEYED_DB` to an absolute
database directory to override it, or pass `SIRIUS_PAIMON_KEYED_DB=""` when
invoking `run_paimon_sdk_tests.py` directly to skip the separate signed
capability group (`NOT RUN`). The native CI wrapper `test/scripts/paimon_sdk.sh`
always passes the committed database it verified, ignoring inherited overrides.
Omit `--descriptor-revisions` only for an instrumented SDK that writes the
adjacent `.sdk` reader counters at normal exit.

Enable `SIRIUS_PAIMON_NATIVE_SCAN`, `SIRIUS_PAIMON_DV`, and `SIRIUS_PAIMON_MOR`
for this command. It requires physical planning, file mapping and merge
tests and runs both hidden groups. It fails on missing trace data.
For planner-only builds, use the stock command above with `--planner-read-plan`
instead of `--stock-controls`. Omit `--descriptor-revisions`. Add both
`--sql-policy session` and `--provider-sha256` only if session routing is present.
For standalone components, add `--component append`, `--component dv` or
`--component mor` for each linked suite. These run without native SQL.
The CI wrapper selects them from the checkout. The full `--read-plan` profile
requires all three and their native cases. It sets `SIRIUS_TEST_DV_ROOT` to
the committed keyed database and requires the disjoint `[dv3073sdk_host]`
and `[dv3073sdk_device]` groups. Do not also run the aggregate selector.
The generated `[paimon_native_partitions]` and `[paimon_native_multi_rg]`
inputs are outside this profile. To run the partition component separately,
set `SIRIUS_TEST_PAIMON_PARTITION_ROOT` to the generated absolute
`warehouse/tpch.db` path. Its First Row check is separate from signed SQL.

For a separate run with pinned installation receipts, follow the steps below.

Use an SDK-enabled Linux `sirius_unittest` with the ordinary Paimon GPU path available,
a matching Paimon extension and SDK modules, and one reserved GPU. Set the
following variables to absolute, canonical paths before launching the pair:

- `SIRIUS_PAIMON_TEST_EXTENSION`: the signed Community installation path above.
- `SIRIUS_METADATA_TEST_WAREHOUSE`: the committed `warehouse` directory.
- `SIRIUS_PAIMON_E2E_ARTIFACTS`: a fresh, writable evidence directory.
- `SIRIUS_TEST_INTEGRATION_CONFIG`: the one-GPU integration YAML file. Set
  `sirius.telemetry.enable_quent` to true and `enable_nvtx` to false. Set
  `output_directory` to an existing canonical subdirectory of the evidence
  directory.

```bash
SIRIUS_TEST_SINGLE_GPU=1 pixi run --locked python3 \
  test/cpp/integration/data/paimon_conformance/run_e2e.py \
  --binary "$SIRIUS_UNITTEST" --sha256 "$SIRIUS_UNITTEST_SHA256" \
  --discover --require-runtime-identity \
  --input-receipt "$SIRIUS_PAIMON_INPUT_RECEIPT" \
  --output "$SIRIUS_PAIMON_E2E_ARTIFACTS/attempts"
```

For a shared community SDK, add `--descriptor-sdk` to this `run_e2e.py`
command for both `pair` and `history`. It requires the frozen input receipt
and enforces runtime identity automatically. Pin the SDK core and all three
shared modules described below. A binary-only signed provider may omit its
source revision in this mode. Its artifact path and SHA-256 remain required.
The launcher uses GNU `nm -D -C` to match the backend imports of
`SplitReadDescriptorBuilder::Create`, `SplitReadDescriptorBuilder::Build`,
`MergeSpec::UseLookupMerge` and `FileReadDescriptor::ReadRowSelection` to the
SDK exports. It rejects the obsolete
`SplitReadDescriptor::Create`, private `ReadPlanBuilder`, `LD_PRELOAD`,
`LD_AUDIT` and unexpected `route.sdk` files.

Both modes check the complete SQL windows, file inventory, cuDF decodes,
GPU scan consumption, CPU control and result rows. Descriptor mode also
checks original file coordinates, planned counts and SDK pool reclamation.
The report records `sdk_reader_counters` as `N/A` because the community SDK
does not expose process-wide reader attempts, batches or rows. A passing
route cannot establish those three counts or prove a specific number of
descriptor calls. Missing counters always fail the default instrumented run.

**Run the pair with `--order decl`** (the launcher supplies it) and a fresh
trace path. The forced CPU case must precede process-lifetime SDK module
loading. Preserve failed attempts and use a different directory for retries.

The two `[paimon_e2e]` cases read `append_basic` snapshot 2 with fallback disabled
and compare its typed rows to the independent append oracle. The same checker
requires matched GPU execution for the positive and rejects an authenticated
CPU delegation with no GPU work for the forced-CPU case. The CPU witness checks the signed
callbacks, bound metadata and original DuckDB result collector. Both cases
probe the same connection after the measured query.

The launcher writes Catch2 XML, process status and child logs in a new attempt
directory. For qualification, supply a JSON receipt from the frozen build and
installation. Its `revisions` object contains the full `base`, `head`, `duckdb`,
`sirius`, `paimon_provider` and `paimon_sdk` Git SHAs. Its `artifacts` object
maps `duckdb_host`, `sirius`, `paimon_provider`, `paimon_sdk`, `config` and
`fixture_manifest` to objects with an absolute canonical `path` and `sha256`.
List other loaded SDK and format modules the same way. The runner rechecks the
pinned bytes and corpus inventory. It records the receipt and hashes of the
case logs and matches the retained telemetry to the exact bytes read by the
checker. Retain the as-loaded module records and same-binary discovery XML
alongside the attempt. Record the combined verdicts using
[#2213](https://github.com/sirius-db/sirius/issues/2213).

For a build with a recorded SDK revision, pass its `build-revisions.txt` with
`--ci-build-revisions`. Include `revisions.checkout` in the receipt. On
`pull_request`, `base` and `head` are the event's base and PR head, while
`checkout` and the test build's `sirius` identify the tested merge checkout.
For a push, `base` is the prior revision and `head` is the tested checkout.
Manual dispatch uses the tested checkout for all three. The launcher checks
the actual checkout and DuckDB gitlink, plus the job's built Sirius and SDK
revisions before starting the tests.

Runtime qualification also requires a `runtime_images` object in the input
receipt with `host`, `backend`, `provider` and `sdk` roles referring to hashed
artifacts. Use `duckdb_host` for the host, `paimon_provider` for the provider,
and `sirius` or `sirius_backend` for a separate backend. A host-embedded backend
uses `duckdb_host` and must reside in the launched test ELF. Use `paimon_sdk`
for a shared SDK and use its backend's artifact key for an embedded SDK. A
separate SDK module such as `sdk_avro` uses its own artifact key. Modules
embedded with the SDK use its containing backend's key.

For a shared SDK, pin `sdk_local`, `sdk_avro` and `sdk_parquet` in both
`artifacts` and `runtime_images`. They refer to `libpaimon_local_file_system.so`,
`libpaimon_avro_file_format.so` and `libpaimon_parquet_file_format.so`
beside the SDK core. The launcher checks these files against executable
mappings for the GPU and both history statements. The forced CPU statement
requires the core without these plug-ins. The launcher runs this control first
because a GPU scan can leave plug-ins loaded for the rest of the process.
Standalone signed CPU remains a separate control.

With `--require-runtime-identity`, the C++ observer writes Linux
`runtime-maps.txt` and `runtime-identity.json` beside each `result.txt`.
It records the PID, the digest of `/proc/self/exe`, the maps digest and the
path, digest, device and inode of the images containing the DuckDB, Sirius,
provider initializer and SDK entry points. The launcher checks plug-in
mappings separately and records them under `native_sdk_modules`.
The launcher independently records the direct child PID from its private
launch channel and requires both statement and observer to match it. For a local run use
`--require-runtime-identity`. Preserve the actual install and signature
receipts separately, and join the observed images to those approved inputs.

Repeat the command with `--group history` on the same frozen test binary.
Use a fresh evidence directory and a matching config and input receipt.
This selects `[paimon_e2e_history]` and retains its own discovery
XML, execution XML, exit status and both statement receipts. The case runs ordinary SQL with fallback off
and compares explicit snapshot 1 with the default latest snapshot, using the
independent three-row and four-row expectations. The successful latest query
must fail comparison against the historical expectation. Track this result
separately from the two route cases. Empty and unknown snapshot checks are
outside this historical test.

### Memory accounting

The admitted Paimon SDK pool caps requests that use the supplied allocator.
The cap covers the SDK pool's charged backing. Track allocations outside that
allocator separately, including planning objects and metadata, snapshot and
manifest decoding, allocator-independent Avro and Parquet work buffers, and
Arrow export objects or buffers whose allocator differs from the supplied pool.
Track Sirius's copied Arrow batches and GPU allocations in their owning engine
budgets. The exact outside-pool coverage, limits and maximum qualified input
sizes depend on the SDK, enabled formats and build. Record them with the
qualified versions and resource evidence. For cancellation and errors, check
that the measured work retires and resources return to the initialized baseline.

### CPU reader

Build Sirius and its wrapper first with `pixi run make`. From a Git checkout,
check that both committed Sirius DuckDB pins and the actual CLI match the recipe:

```bash
pixi run --locked python3 test/cpp/integration/data/paimon_conformance/build_extension.py \
  --duckdb sirius-duckdb/build/release/duckdb --check-only
```

This checks the two gitlinks in `HEAD`, the CLI version/platform and its source ID,
without loading extensions, downloading sources or creating a build directory.
An upgrade of either Sirius DuckDB pin requires a reviewed reader recipe migration;
a matching version string alone does not establish C++ compatibility. Missing Git
metadata or a mismatch fails explicitly. This check does not qualify native reads.

Then build the test dependency into a **new** directory (Python 3.12 is recommended):

```bash
pixi run --locked python3 test/cpp/integration/data/paimon_conformance/build_extension.py \
  --duckdb sirius-duckdb/build/release/duckdb --output build/paimon-conformance/source-build --jobs 4
```

The build command repeats the same compatibility check before downloading or
creating its output directory. The builder refuses an existing output directory,
including a failed build. Use another directory for a retry; logs from the failed
attempt remain available.
The build subprocess clears inherited `GIT_*` settings and limits Git repository
discovery to the new output directory. This lets the pinned extension apply its
archive-local patches even when the output is inside the Sirius checkout;
otherwise Git can silently skip a patch against an unrelated ancestor worktree.
Output paths containing `:` are rejected because Git treats it as a separator
between repository discovery limits.
Source downloads retry transport failures up to three times; checksum mismatches
fail immediately. The optional `--source-cache DIR` accepts previously downloaded
archives named `<sha256>.tar.gz`, verifying their length and checksum before use.
Native dependency archives can use the same naming convention; only entries
whose hashes appear in the pinned native `third_party/versions.txt` are reused.
A missing cache entry downloads normally; a corrupt entry fails. The default
needs no cache. This cache contains source archives, never prebuilt libraries.

Build Sirius and its DuckDB wrapper with `pixi run make` first (see the
[wrapper instructions](../../../../../sirius-duckdb/README.md)). The CLI and the
loadable Sirius extension are separate artifacts. Then read the committed corpus
using the same DuckDB executable:

```bash
pixi run --locked python3 test/cpp/integration/data/paimon_conformance/run_conformance.py \
  --duckdb sirius-duckdb/build/release/duckdb \
  --sirius-extension sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension \
  --paimon-extension build/paimon-conformance/source-build/paimon.duckdb_extension
```

The default receipt is `build-receipt.json` beside the extension; use
`--build-receipt` if it was relocated separately. Keep the receipt and extension
together when moving them. Historical byte qualification instead requires an
explicit `--registry` and its exact binary; there is no automatic fallback.

The runner never downloads or installs extensions. It checks exact warehouse
inventory/hashes, recorded oracle consistency, and actual executable version and
platform before loading the verified build output. A full run plans 53 cases and
starts 54 processes: one identity probe, 50 ordinary cases, and three smoke cases.
Each ordinary/smoke query uses one process for DESCRIBE, rows, and liveness.
SQL JSON is written to a separate per-case results file, so Sirius fallback
banners remain in the retained stdout log. Missing, empty, or incomplete SQL
results still fail, and process failure is checked before result parsing.
Source-built Paimon extensions and the local Sirius wrapper are unsigned. Case
processes use `-unsigned` after validating Paimon provenance and resolving the
local wrapper. Reports record the wrapper path and SHA256. Loading Sirius is
required before its settings are used in every mode and smoke case; missing or
unloadable wrappers fail rather than silently testing vanilla DuckDB. The identity
probe does not load either extension and retains signature enforcement.

Historical executables with Sirius built in require explicit `--builtin-sirius`
instead of `--sirius-extension`. In that mode, a historical Paimon `--registry`
does not enable unsigned loading. Registry metadata cannot select a local wrapper
or bypass Paimon hash validation. This compatibility mode does not qualify the
current shared build.

For build artifacts copied from another runner, expose the relocated libraries
before invoking the builder or runner, from the activated Pixi environment:

```bash
export LD_LIBRARY_PATH="$PWD/build/release/install/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

A local `pixi run make` build records its local library paths in the binaries.

Runtime-disabled and explicit-CPU modes use the same Sirius executable. Normal
initialization, transparent fallback, and rejection checks require a working GPU
environment even though Paimon reads use the CPU. An unavailable GPU is a pending
test prerequisite, not permission to claim these cases passed.

`--case append_b` selects ordinary cases in both modes; the three smoke checks
still run. `--timeout` bounds each child; `--output` places reports outside the
corpus. Reports distinguish PASS, FAIL, and NOT RUN and preserve case tracebacks
and child stdout/stderr, including partial timeout output. Shared setup failure
leaves cases NOT RUN and the command fails. Case-local failure does not suppress
later independent cases. Interrupts still terminate the run.

Each executed case has a `process` object, and the setup identity probe has
`reader_process`. The same facts are retained in `<label>.process.json` beside
stdout/stderr: `termination`, `exit_status` (the subprocess return code),
`timed_out`, and `expected_error_match`. A negative exit status denotes a POSIX
signal; a timeout or launch failure has no observed exit status (`null`). The
error-match field is a Boolean for the planning-rejection check and `null` when
not applicable or the process did not launch/was interrupted before a result
was observed. `false` means the captured stderr did not match, including empty
stderr. A matching error never excuses a
crash, timeout, unexpected exit code, or successful exit. Only exit 1 plus the
expected diagnostic passes that check. These fields record observations; they do
not attribute a failure to a particular upstream issue.

## Explicit regeneration

Regeneration changes fixture data only when recipes change. A new reader binary
requires requalification, not automatic regeneration. Never replace expected
answers with output from the reader being tested.

Use Linux, a Python 3.12 environment, `pypaimon==2.0.0`, `pyarrow==19.0.1`, and the
exact native revision below. The example creates a separate virtual environment
from the activated Python; verify its version first. PyPaimon writes five table
families. The small native helper is needed only for the DELETE history because
the selected Python writer does not emit DELETE row kinds.

```bash
pixi run python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use Python 3.12 for regeneration"'
pixi run python3 -m venv build/paimon-generator
pixi run build/paimon-generator/bin/python -m pip install pypaimon==2.0.0 pyarrow==19.0.1
git clone https://github.com/apache/paimon-cpp.git build/paimon-generator-source
git -C build/paimon-generator-source checkout 53f9c86d45aabb0a6f1a379271da07d7a9f27a3d
pixi run cmake -S build/paimon-generator-source -B build/paimon-generator-native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPAIMON_DEPENDENCY_SOURCE=BUNDLED \
  -DPAIMON_BUILD_TESTS=OFF -DPAIMON_BUILD_SHARED=OFF -DPAIMON_BUILD_STATIC=ON \
  -DPAIMON_ENABLE_AVRO=ON -DPAIMON_ENABLE_OSS=OFF -DPAIMON_ENABLE_S3=OFF \
  -DPAIMON_ENABLE_REST=OFF \
  -DCMAKE_PROJECT_paimon_INCLUDE="$PWD/test/cpp/integration/data/paimon_conformance/generator/enable.cmake"
pixi run cmake --build build/paimon-generator-native --parallel 4 --target paimon_delete_writer
pixi run build/paimon-generator/bin/python \
  test/cpp/integration/data/paimon_conformance/gen_corpus.py \
  build/paimon-corpus-candidate \
  --delete-writer build/paimon-generator-native/release/paimon_delete_writer
```

Use a new output directory; the generator refuses to overwrite one and retains
partial output on failure. It reads complete histories independently with
PyPaimon, records effective persisted options and structured partition values,
and emits canonical JSON. Raw warehouse files must never be reformatted.
`partition.legacy-name=false` is intentional for the DATE partition fixture.

Run conformance against `build/paimon-corpus-candidate` as the positional corpus
argument, then a relocated copy with the original path unavailable and networking
disabled after provisioning. Review data, metadata, independent observations, and
hashes before replacing committed files. Fresh UUIDs/timestamps may differ;
formatting the generated metadata must not cause further changes.

The format-2 metadata repair preserved the existing warehouse and original
PyPaimon observations. Added oracle identity associations were reconstructed from
the committed files/cases, not a new independent read. `metadata_revision` records
that distinction. Runtime comparisons detect drift, but coordinated edits of
both expected answers and recorded observations still require independent review.

## Updating the source recipe

Review the exact extension/native/DuckDB commits, source archive checksums,
upstream dependency pins and patches, compiler environment, and build options.
Update the recipe deliberately; never select the newest upstream branch during
a test run. A DuckDB upgrade requires a compatible recipe and fresh validation. Update both
Sirius DuckDB gitlinks together, adopt a compatible fixed reader commit, and
refresh archive hashes/sizes and the explicit development version. Keep the native
Paimon pin unchanged unless its own compatibility requires a change. Rerun the
manual harness, native conformance and relocated/offline checks, including old-CLI
and same-version/wrong-source rejection. Old receipts and old test results do not
qualify the new combination. Do not weaken identity checks or silently follow a
branch tip to make an upgrade pass.

Build in a clean directory without prebuilt dependency caches. Verify source
retrieval from an empty archive cache, run native conformance, then repeat against
a relocated corpus with networking disabled after building. Run the appropriate
Sirius GPU fallback/regressions with the newly built extension. Investigate
mismatches against authored answers and independent reader evidence. Record the
actual build receipt and test results; do not copy a historical binary's passing
status onto a new build. No permanent binary publication is required.
