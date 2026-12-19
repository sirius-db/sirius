# Bound Paimon append planning

This optional CPU component is for testing snapshot selection and resource
admission before enabling GPU reads. The normal build leaves it disabled.

The caller must authenticate a binding to a retained, immutable, managed local
table on main with no schema evolution (current and bound schema 0). Keep the
storage and SDK modules alive. The planner checks the stored schema against
the binding and rejects a visible schema-1. That check alone cannot establish
the absence of historical evolution. The SDK sees a restricted view of the
specified snapshot and schema for its version checks. A missing snapshot
fails the scan. An empty binding does no storage I/O.

## Supported planning inputs

Use the intersection of the SQL binding, planner and decoder profiles. The
planner accepts an unpartitioned append schema (version 3, ID 0) with no
primary key. Fields have consecutive IDs starting at zero, unique names
without a leading underscore, and type `BIGINT` or `DECIMAL(12, 2)`, nullable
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
determines the actual manifest codec. For Zstd frames without a declared
size, admission checks a conservative bound before decode. The decoder
must still validate the actual Parquet footer, codecs and field mappings.

The CPU caller receives field IDs in request order, including filter-only
columns. Every nonempty split and its plan report
`missing_split_eligibility`. A test consumer can schedule metadata by split,
but this result cannot authorize a data read.
The SDK's append file list does not expose per-split conversion eligibility,
deletion files or whether a path came from external storage. File names and
schema IDs also cannot certify actual Parquet footer mappings. See [#2211](https://github.com/sirius-db/sirius/issues/2211).

Provide explicit byte and row limits plus a reservation for SDK pool requests.
The reservation lives until the last plan reference is released. Limits cover
the numbered snapshot, manifest files, Avro framing counts and conservative
per-block output bounds. They do not bound the whole process. JSON parsing,
Avro and Zstd workspaces, STL metadata and later I/O and GPU grants require
separate accounting. Cancellation is cooperative at preparation and I/O
boundaries. The SDK may finish work it already accepted. Only errors reported
by the SDK or observed at the filesystem and pool boundaries are visible.

## Error handling

- `unsupported` declines the input. The SQL adapter decides whether the whole
  query can fall back before execution. A missing bound snapshot or corrupt
  metadata is a hard error.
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

## Share a query budget

Create one `paimon_query_budget` per attempt with the total host and device
limits and a slot for each participating scan. The host total includes all
planning pools. Each scan keeps room for one maximum-sized group on both
tiers. The constructor rejects a query that cannot make that much progress.
Only the remaining capacity is shared.

Use each slot's `host_request` once in the statement's retained envelope.
Slot zero includes the shared host surplus. The planner's pool request must
fit its slot. The preparation coordinator limits concurrent metadata jobs
with `max_inflight_metadata_jobs`. The query budget separately limits live
host and device bytes, including groups held after a worker returns.
Call `prepare` with the same ledger for all slots, then pass `reserve_pool`
to the planner. Bind the preparation coordinator's wakeup before claiming
groups. A temporary refusal leaves the cursor in place. Pass a successful
group claim through the last use of its inputs and device outputs. Its
release returns both credits and wakes a pending coordinator outside the lock.
The coordinator stops new claims on cancellation. Retire claims outside
its gate lock and drop both the bound plan and admission on rollback.

These checks cover declared charges and the lifetime of the original HOST
reservation. They do not redirect SDK allocations into that reservation,
allocate device memory or measure peak usage. The component tests exercise
the protocol with two real plans and a test reservation provider. SQL and
GPU consumers are separate integrations.

## Run the component tests

Use the [source build prerequisites](README.md) and a Linux installation of
[Apache Paimon C++](https://github.com/apache/paimon-cpp/tree/9520864cb8b222a671eda24cf6c56b48231d63e5)
at that revision, built with shared libraries, C++11 ABI, LocalFS, Avro
and Parquet. Use Zstandard 1.5.7 with its CMake config and exported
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
