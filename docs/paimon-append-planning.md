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

The CPU caller receives field IDs in request order, including filter-only
columns. Nonempty results are **ineligible for independent decoding**.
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

## Share a query budget

Create one `paimon_query_budget` per attempt with the total host and device
limits and a slot for each participating scan. The host total includes all
planning pools. Each scan keeps room for one maximum-sized group on both
tiers. The constructor rejects a query that cannot make that much progress.
Only the remaining capacity is shared.

Use each slot's `host_request` once in the statement's retained envelope.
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

These cases use the checked-in append table. The normal Sirius executable
still has its standard CUDA build and test environment requirements.
