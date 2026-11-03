/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <duckdb/common/file_system.hpp>
#include <duckdb/common/open_file_info.hpp>
#include <duckdb/common/types.hpp>
#include <duckdb/parallel/task_executor.hpp>

#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
class ClientContext;
class DataChunk;
class CachingFileHandle;
}  // namespace duckdb

namespace sirius::op::scan {

/// Recognize descriptor exhaustion in native system errors and direct DuckDB I/O errors.
/// An error parsing the exception metadata propagates and must never trigger a retry.
[[nodiscard]] bool is_descriptor_exhausted_error(std::exception_ptr const& error);

struct parquet_delete_column {
  std::string name;
  duckdb::LogicalType type;
};

struct parquet_delete_read_options {
  // One slot per file, shared only by successive attempts. The first successful
  // Stats() supplies the identity checked on every subsequent open.
  std::optional<duckdb::FileMetadata>* retry_identity = nullptr;
  std::optional<uint64_t> expected_size;
  // Only a bound footer size triggers an explicit trailer read. The opened handle's
  // identity is always rechecked after ParquetReader construction.
  std::optional<uint64_t> expected_footer_size;
  // Called on scan workers and before queued I/O. Throw to cancel the read.
  std::function<void()> check_stop;
  // Optional additional binding-identity check for remote inputs. The default
  // checks size, modification time and version tag exposed by the filesystem;
  // range-read consistency and credentials follow that filesystem's native
  // Parquet contract. Formats requiring strong identity must enforce it through
  // open options/backend policy and this callback. Called on every handle before
  // and after decoding; must not reopen/rebind the object.
  std::function<void(duckdb::CachingFileHandle&)> verify_remote;
  // Test rendezvous after decoding a nonempty batch, before reserving its rows.
  std::function<void()> after_decode_for_testing;
};

// Called before decoding: validate format-specific schema, reserve output budget,
// and return physical column indices in the desired output order.
using parquet_delete_bind =
  std::function<std::vector<uint64_t>(std::vector<parquet_delete_column> const&, uint64_t)>;

// @p row_group is the index, in the file, of the row group the batch was decoded from.
// Each batch carries its absolute first row in the delete file. Workers own disjoint ranges.
using parquet_delete_consumer =
  std::function<void(uint64_t offset, duckdb::DataChunk&, uint64_t row_group)>;
// True when one consumer will receive the entire file in physical order.
using parquet_delete_consumer_factory = std::function<parquet_delete_consumer(bool in_file_order)>;

// The factory runs on the caller's thread once per worker. Each consumer receives
// batches from its worker only. Consumers may overlap. A callback admitted
// before a peer publishes failure may finish. One worker decodes a whole row group, so
// its batches arrive in file order; row groups are unordered, across and within workers.
// Stop and identity callbacks must be safe to invoke concurrently. All workers
// use the caller's ClientContext and finish before this call returns or throws.
// The caller owns the active query/transaction needed for filesystem secret lookup.
// Batches are borrowed until consume returns. Callers must discard accumulated
// output on any exception; successful return certifies complete footer coverage.
// Snapshot selection, delete applicability and retained output budgets belong to
// the caller. DuckDB owns transient decode buffers; no whole-file materialization.
void read_parquet_delete_batches(duckdb::ClientContext& context,
                                 duckdb::OpenFileInfo file,
                                 parquet_delete_read_options const& options,
                                 parquet_delete_bind const& bind,
                                 parquet_delete_consumer_factory const& make_consumer);

/// A TaskExecutor task that runs one callable. A cancelled task drops it without running it.
class delete_scan_task : public duckdb::BaseExecutorTask {
 public:
  delete_scan_task(duckdb::TaskExecutor& executor, std::function<void()> run)
    : BaseExecutorTask(executor), run(std::move(run))
  {
  }
  void ExecuteTask() override
  {
    auto execute = std::move(run);
    execute();
  }
  void Cancel() override { run = nullptr; }

 private:
  std::function<void()> run;
};

}  // namespace sirius::op::scan
