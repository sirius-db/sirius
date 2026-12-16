# Sirius-specific hang and runtime-error causes

Read this after the first log or backtrace pass, to match the evidence against causes seen in
Sirius. Known segfault patterns are in [common-segfaults.md](../common-segfaults.md).

## Mapping threads to components

Backtraces and log thread IDs map to the thread pools in
[architecture-overview.md#thread-model](../../../../docs/super-sirius/architecture-overview.md#thread-model):
the DuckDB query thread (blocks on the query future), the pipeline executor management thread, the
per-GPU pipeline executor manager and worker threads, the Task Creator pool, the Scan Manager
(worker pool, driver thread, cuCascade io_uring reactor threads), and the downgrade executors.

## Hangs

- **Task scheduling deadlock:** the Task Creator and the pipeline executors each wait on the
  other's condition variable.
- **GPU kernel infinite loop:** a kernel that never terminates, such as a hash table probe with a
  broken termination condition.
- **Missing pipeline completion signal:** a pipeline finishes but does not notify the Task
  Creator, so it waits forever.
- **Memory reservation deadlock:** a thread waits for a reservation while holding a lock that
  blocks the thread that would free memory. See
  [memory-management.md](../../../../docs/super-sirius/memory-management.md).
- **cuCascade eviction deadlock:** an eviction callback tries to take a lock already held by the
  requesting thread.
- **Stream dependency cycle:** stream A waits on an event from stream B, which waits on an event
  from stream A.

## Runtime errors

- **Unsupported data type:** a type such as `INTERVAL`, `BLOB` or a nested type reaches a GPU
  operator that does not handle it. It should fall back but may throw instead.
- **cuDF operation failure:** cuDF throws on invalid input (mismatched column lengths in a join,
  unsupported aggregation). The cuDF message usually states the problem exactly.
- **GPU OOM:** `cudaErrorMemoryAllocation`. Check the memory reservation logic, batch sizes and
  GPU region sizes.
- **Unexpected fallback:** the query runs on CPU when GPU execution was expected. Inspect the
  fallback path for its condition; common triggers are an unsupported operator, oversized data or
  an unsupported type.
- **Type mismatch:** DuckDB to cuDF type conversion failed. Inspect the type mapping and
  conversion code.
- **Pipeline dependency error:** a pipeline reads from a Data Repository that has not been
  populated yet (dependency ordering in `sirius_meta_pipeline`).
- **Row count overflow:** cuDF row indices are `int32_t` (about 2B rows); large inputs can
  overflow. This should fall back.
