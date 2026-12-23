# Bound Paimon split planning

This optional CPU component is for testing snapshot selection and resource
admission before enabling GPU reads. The normal build leaves it disabled.

The caller must authenticate a binding to a retained, immutable, managed local
table on main with no schema evolution (current and bound schema 0). Keep the
storage and SDK modules alive. The planner checks the stored schema against
the binding and rejects a visible schema-1. That check alone cannot establish
the absence of historical evolution. The caller must also ensure that
the managed paths contain no symbolic links outside the table. The SDK
sees a restricted view of the specified snapshot and schema for its version
checks. A missing snapshot fails the scan. An empty binding does no storage I/O.

## Supported planning inputs

Use the intersection of the SQL binding, planner and decoder profiles. The
stock planner accepts an unpartitioned append schema (version 3, ID 0) with no
primary key. Fields have consecutive IDs starting at zero, unique names
without a leading underscore or embedded dot, and type `BIGINT`,
`DECIMAL(12, 2)` or `DECIMAL(15, 2)`, nullable
or required. The planner checks the entire schema even for a narrow projection.

The following options are accepted when present. Other table properties and
read overrides are declined before the SDK opens metadata.

| Source | Options |
| --- | --- |
| Table or read request | `bucket=-1`, `write-only=true`, `file.format=parquet`, `manifest.format=avro` |
| Table or read request | `manifest.compression=null` or `zstd`, decimal digits for `snapshot.num-retained.min` and `snapshot.num-retained.max` |
| Read request only | `branch=main`, `file-system=local`, `scan.mode=from-snapshot-full`, `scan.snapshot-id` equal to the bound ID, `read.batch-size=2048` |
| Read request only | `source.split.target-size` and `source.split.open-file-cost` in decimal bytes from 1 to 2147483647 |

The last two options affect packing within a bucket. The Avro header
determines the actual manifest codec. Only a single Zstd data frame per block
can be admitted. Without a declared size, admission charges the conservative
output bound before decode. This can reject small outputs with many blocks. The decoder
must still validate the actual Parquet footer, codecs and field mappings.

When using physical read plans, the request may repeat stored table options
only with their original values. In particular, if the table omits
`file.format`, omit it in the request as well. Adding an explicit
`file.format=parquet` to that request is rejected, even when the default
format is Parquet. An explicit manifest codec remains in the SDK options
and does not by itself disqualify a direct read.

Append tables may also specify Zstd data compression and a pair of
`source.split.target-size` and `source.split.open-file-cost` properties,
both set to `1 mb`. A provider may repeat these settings exactly. A conflicting
override is rejected.

## Deciding which splits can be decoded

With the stock SDK below, every nonempty plan reports
`missing_split_eligibility`. Its append-only `GetFileList()` supplies metadata
for planning tests and cannot authorize a read.

### Split read descriptors

Physical planning uses the public
[split descriptor API](https://github.com/apache/paimon-cpp/blob/f26b10234824425c667794bc1876246a64e2e3d5/include/paimon/table/source/split_read_descriptor.h).
CMake verifies `paimon/table/source/split_read_descriptor.h` for the required
builder, lookup-merge and optional-bitmap declarations before enabling
`SIRIUS_PAIMON_SPLIT_DESCRIPTOR`. Use the headers and shared libraries
from the same installation. The planner runs one bound `TableScan`. For a
nonempty scan, it creates one `SplitReadDescriptorBuilder` with a read
context backed by the planning pool and calls `Build` for each split.
The scan, descriptors, modules and pool reservation outlive the last
scheduled input. A TABLE_READ decision or a request for lookup merge
on any split declines the whole native scan. ALL and NONE require an
absent bitmap. INCLUDE and EXCLUDE require a bitmap.

### Downstream reader and SQL requirements

The standalone planner returns split decisions and retains the SDK descriptors.
Enabling the SDK alone does not enable native SQL scans, deletion-vector (DV)
filtering or merge-on-read (MOR). Downstream integrations supply the DV and
MOR build flags, check Parquet footers, decode batches and handle SQL fallback.

For each file, the adapter resolves `FieldMapping()` against the SDK's
`GetFileReadSchema()` and ordered `Partition()` tuple. It retains writer IDs
and names separately from logical targets. A group ends before a different
resolved mapping or partition value. Footer validation checks types,
nullability, unique names and consistent IDs. Only unnumbered append files
can use exact writer names alone. The decoder selects in footer order and
moves each decoded column into its logical slot. It broadcasts BIGINT
partition values (including SQL NULL) before append visibility. If all slots
are constants, it verifies row groups and row counts and skips chunk reads.
Keyed scans retain the reducer's input order and restore partition keys
after visibility or deduplication.

The consumer supports explicit nullable `NULL_VALUE` slots for BIGINT and
DECIMAL(12,2) or DECIMAL(15,2). Neither a missing physical column nor a
failed lookup authorizes filling NULL. A renamed writer can only supply a
FILE slot with the same ID, type and nullability. The storage binding still
qualifies only schema 0. Historical mappings are exercised in isolated
consumer tests. Native SQL declines evolved snapshots, unrequested SDK
dependencies, file predicates and unsupported split types.
The bound projection retains all SQL residual inputs through visibility.

Append and MERGE require ALL. With `SIRIUS_PAIMON_DV`, keyed RAW files
can also use the SDK deletion vector to exclude original file positions
within the existing visibility budget. With `SIRIUS_PAIMON_MOR`, the MERGE
reader must check every competing sequence. Each section preserves its
sorted runs and file ordinals. The decoder checks
key order across batches, files and sections before publishing the split.

On a capability decline the SQL connector must release preparation grants
and keep DuckDB's original verified physical plan if fallback is enabled.
The provider owns the bound CPU reader. Sirius never rebinds SQL or creates
a second scan of latest. SDK errors, cancellation, inconsistent metadata and
execution failures cannot select this path.

### Native reader profiles

* Append requires RAW files without row exclusions. Request all fields
  needed by residual filters.
* Keyed tables accept the same manifest compression and snapshot retention
  settings as append tables, plus Zstd data compression. They require fixed
  positive buckets, Parquet, Avro manifests,
  a required BIGINT key at ID 0 and a nullable BIGINT value at ID 1.
  Additional columns must be required BIGINT partition keys included in
  the primary key. Request all fields in schema order.
* First Row requires RAW for every split of the bound snapshot. First Row
  with deletion vectors, embedded retractions or MERGE is unsupported.
  The keyed RAW layout also serves deduplication with deletion vectors.
  Apply each file's mask in original file coordinates. A snapshot
  predating the first index can have no masks.
* Deduplicate without deletion vectors requests sequence number and row
  kind explicitly. Preserve the SDK's MERGE sections and sorted runs. If
  the SDK certifies RAW, pass each sorted file as a separate run to the
  same reducer. Keep bucket identity within each partition. Multiple splits
  for the same partition and bucket decline the native scan. Every file
  must occur exactly once.

For partitioned inputs, pass BIGINT equality hints by field ID before
planning and retain the SQL predicate. The SDK supplies constants in
partition-key order, including nullable append keys. Verify any stored
partition columns against the footer and use the constants for output.
On a bound snapshot, only a successful filtered plan with zero splits
can set `partition_pruned_empty`. First Row and deletion-vector scans can
skip level-zero files. For these scans we also require evidence that no
data manifest survived partition pruning, before file-level filtering.
A missing proof declines the read.

The SDK must expose the corresponding capability at runtime. The decoder
still verifies Parquet footer mappings. These checks do not enable SQL routing
by themselves. See [#2211](https://github.com/sirius-db/sirius/issues/2211).

## Planning limits

Provide explicit byte and row limits plus a reservation for SDK pool requests.
The reservation lives through the last plan or physical split reference. Limits cover
the numbered snapshot, manifest files, Avro framing counts and conservative
per-block output bounds. They do not bound the whole process. JSON parsing,
Avro and Zstd workspaces, STL metadata and later I/O and GPU grants require
separate accounting. Cancellation is cooperative at preparation and I/O
boundaries. The SDK may finish work it already accepted. Only errors reported
by the SDK or observed at the filesystem and pool boundaries are visible.

## Error handling

- Before planning, `unsupported` rejects an unsupported binding. During planning,
  recognized capability gaps such as an unsupported manifest codec or side
  input return `missing_split_eligibility` without publishing a reader. Only
  the SQL adapter can choose the original CPU plan before execution. Never
  catch all planning exceptions as fallback. Missing files, corrupt metadata,
  permission errors and cancellations must propagate.
- `limit` means the same request cannot fit. Report the refusal without
  waiting for a wakeup. `pressure` means a transient reservation refusal.
  A new planning attempt needs a fresh budget after rollback.
- Reusing a planning slot within an attempt is a logic error, even after
  releasing its plan. Only a pending group claim waits for a credit wakeup.
- User cancellation and a stopped standalone token raise `sirius::query_interrupted`.
  Workers keep `operation_canceled` for normal early completion and shutdown
  after a peer failure. An SDK cancellation without a statement stop remains
  a read error. Preserve the first failure and drain accepted jobs without replay.

On SDK upgrades, verify that the first failed operation retains its exact
status, including the Avro reader's pool exception marker. Also recheck the
[version hint fallback](https://github.com/apache/paimon-cpp/blob/9520864cb8b222a671eda24cf6c56b48231d63e5/src/paimon/core/utils/snapshot_manager.cpp#L219-L245)
and the [manifest tasks](https://github.com/apache/paimon-cpp/blob/9520864cb8b222a671eda24cf6c56b48231d63e5/src/paimon/core/operation/file_store_scan.cpp#L329-L390).
The bound filesystem exposes only retained versions. Its admission state
depends on the SDK submitting these tasks to the supplied inline executor.
The metadata filesystem rejects calls from another thread before consulting
its mutable counters.

## Share a query budget

Create one `paimon_query_budget` per attempt with the total host and device
limits and a slot for each participating scan. The host total includes all
planning pools. Charge each layout's construction peak
while it is being built, then retain its resident bytes. Once all plans
are registered, reserve enough host space for each scan's largest indivisible
unit and check the device floors against any strict query limit. No group
can start before these checks pass.
Only the remaining capacity is shared.

Use each slot's `host_request` once in the statement's retained envelope.
Slot zero includes the shared host surplus. The planner's pool request must
fit its slot. The difference between the slot limit and the actual grant
returns to the query budget, as does an empty slot that never opened a pool.
An open pool keeps its full grant. Registration may tighten each scan's
live group limit once the widest indivisible unit is known. Running and
retiring groups keep their slots until their last owner releases them.
The preparation coordinator limits concurrent metadata jobs
with `max_inflight_metadata_jobs`. The query budget separately limits live
host and device bytes, including groups held after a worker returns.
Call `prepare` with the same ledger for all slots, then pass `reserve_pool`
to the planner. Bind the preparation coordinator's wakeup before claiming
groups. A temporary refusal leaves the cursor in place. Pass a successful
group claim through the last use of its inputs and device outputs. Its
release returns both credits and wakes a pending coordinator outside the lock.
The coordinator stops new claims on cancellation. Retire claims outside
its gate lock and drop both the bound plan and admission on rollback.

The downstream DV reader handles retries. The public descriptor hides
individual deletion-vector lengths. For an indexed snapshot, divide the
remaining SDK pool capacity by the preparation window to reserve concurrent
jobs. The pool enforces the total limit on
actual allocations. A large vector may borrow spare capacity. If the pool
refuses a read, release partial allocations and retry once without other
reads on that plan. A permanent refusal fails at read time. The trace's
`peak_dv_bytes` counts reserved shares. Use pool statistics for actual
SDK allocation peaks. Validate each index path, version, frame bounds and
CRC on the lazy read. ALL selections require no dense bitmap.

These checks cover declared charges and the lifetime of the original HOST
reservation. They do not redirect SDK allocations into that reservation,
allocate device memory or measure peak usage. The component tests exercise
the protocol with two real plans and a test reservation provider. SQL and
GPU consumers are separate integrations.

## Run the component tests

Use the [source build prerequisites](README.md) and one Linux SDK installation
with shared libraries, C++11 ABI, LocalFS, Avro and Parquet.

- [9520864c](https://github.com/apache/paimon-cpp/tree/9520864cb8b222a671eda24cf6c56b48231d63e5)
  exercises planning without split descriptors.
- [f26b1023](https://github.com/apache/paimon-cpp/tree/f26b10234824425c667794bc1876246a64e2e3d5)
  (and compatible `apache/paimon-cpp#672` revisions such as `7208be66`)
  exercises physical planning with descriptors. This build also needs Zlib and
  Arrow C headers. Set `SIRIUS_PAIMON_ARROW_INCLUDE_DIR` if necessary.

Use Zstandard 1.5.7 with its CMake config and exported
`ZSTD_decompressBound`. Set `PAIMON_PREFIX` to the SDK installation prefix
with the libraries under `lib`. From the Sirius checkout run

```sh
export LD_LIBRARY_PATH="$PAIMON_PREFIX/lib:${LD_LIBRARY_PATH:-}"
pixi run cmake --preset release -DSIRIUS_BUILD_TESTS=ON \
  -DSIRIUS_ENABLE_PAIMON_SDK=ON -DPaimon_DIR="$PAIMON_PREFIX/lib/cmake/Paimon"
pixi run cmake --build build/release --target sirius_unittest
pixi run build/release/test/cpp/sirius_unittest '[paimon_append_plan]'
```

The tests use the checked-in append table and two tables under
`test/cpp/integration/data/paimon_planning/plain.db`. Paimon Java 1.3.1
wrote each table with one batch commit of `id=11` (`BIGINT NOT NULL`),
Parquet data and Avro manifests. The `uncompressed` table uses
`manifest.compression=null`. The `zstd` table uses `manifest.compression=zstd`.
Its nonempty manifest list and manifest omit the decompressed size. Each
frame has a 131072-byte output bound. The test rejects a budget one byte
below that bound and reopens the same snapshot at the bound.

The normal Sirius executable
still has its standard CUDA build and test environment requirements.
