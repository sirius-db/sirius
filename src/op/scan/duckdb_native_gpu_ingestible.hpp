/*
 * Copyright 2026, Sirius Contributors.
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

#include "duckdb_table_identity.hpp"

// sirius
#include <helper/logical_type.hpp>
#include <op/scan/duckdb_native_decoder.hpp>
#include <op/scan/duckdb_native_metadata.hpp>
#include <op/scan/gpu_ingestible.hpp>
#include <op/scan/scan_plan.hpp>
#include <scan_manager/mvcc_chunk_mask.hpp>
#include <sirius_config.hpp>

// duckdb
#include <duckdb/common/column_index.hpp>
#include <duckdb/common/types.hpp>
#include <duckdb/common/vector.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/planner/expression.hpp>
#include <duckdb/planner/table_filter.hpp>
#include <duckdb/storage/data_table.hpp>

// standard library
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace duckdb {
class SingleFileBlockManager;
}

namespace sirius::op::scan {

//===----------------------------------------------------------------------===//
// duckdb_native_ingestible_table_info
//===----------------------------------------------------------------------===//
/**
 * @brief Bind data for a duckdb-native scan; builds the @c duckdb_native_gpu_ingestible.
 */
class duckdb_native_ingestible_table_info : public op::scan::ingestible_table_info {
 public:
  duckdb::vector<sirius::logical_type> returned_types;
  duckdb::vector<duckdb::ColumnIndex> column_ids;
  duckdb::vector<duckdb::idx_t> projection_ids;
  std::size_t projected_output_count = 0;
  duckdb::vector<std::string> names;
  duckdb::unique_ptr<duckdb::TableFilterSet> table_filters;
  std::size_t approximate_batch_size = sirius::config::DEFAULT_SCAN_TASK_BATCH_SIZE;

  duckdb::DataTable* storage     = nullptr;
  duckdb::ClientContext* context = nullptr;
  std::vector<projected_column> projected_cols;
  std::vector<sirius::logical_type> projected_types;
  /// Parallel to @ref projected_types: the plan carries the column as DICTIONARY32, so a split
  /// whose segments all hold dictionaries decodes it to codes and merged keys instead of strings.
  std::vector<bool> dictionary_projected;
  duckdb::vector<sirius::logical_type> output_types;
  std::string db_path;
  /// Qualified table reference (catalog / schema / table) derived from the resolved
  /// DuckTableEntry. The pin cache (@c cache_entry_info) keys on these for
  /// duckdb-native identity instead of the @c storage pointer, so the pin-time and
  /// query-time derivation MUST use the same DuckTableEntry accessors.
  std::string catalog_name;
  std::string schema_name;
  std::string table_name;
  /// Catalog object id plus the storage collection visible to this transaction.
  /// Rewritten storage must miss even when ALTER preserves the object id and type.
  sirius::duckdb_table_identity table_identity;

  duckdb_native_ingestible_table_info() = default;

  [[nodiscard]] std::span<std::string const> column_names() const override { return names; }

  /// db_path-as-span (contract-keeping for the base interface). duckdb-native
  /// cache matching keys on the catalog/schema/table name in @c cache_entry_info,
  /// not on these paths.
  [[nodiscard]] std::span<std::string const> file_paths() const override
  {
    if (db_path.empty()) { return {}; }
    return std::span<std::string const>(&db_path, 1);
  }

  [[nodiscard]] std::string display_name() const override
  {
    if (table_name.empty()) { return db_path.empty() ? "<unknown>" : db_path; }
    return (catalog_name.empty() ? "" : catalog_name + ".") +
           (schema_name.empty() ? "" : schema_name + ".") + table_name;
  }
};

namespace detail {

/// Output mask reservation for one scan. The projection is borrowed for the binding pass.
class native_mask_capacity {
 public:
  native_mask_capacity(duckdb_native_ingestible_table_info const& info, std::size_t batch_bytes)
    : _info(info), _batch_bytes(batch_bytes)
  {
  }

  /// Supply the original range ID only if that range drains in order without interleaving.
  void add(std::size_t rows, bool has_mask, std::optional<std::size_t> range = std::nullopt);
  [[nodiscard]] std::size_t words() const;

 private:
  [[nodiscard]] std::size_t masked_words() const;

  duckdb_native_ingestible_table_info const& _info;
  std::size_t _batch_bytes;
  std::optional<std::size_t> _batch_words;
  std::size_t _all_words    = 0;
  std::size_t _closed_words = 0;

  std::optional<std::size_t> _range;
  std::size_t _first_charge = 0;
  std::size_t _first_end    = 0;
  std::size_t _per_group    = 0;
  std::size_t _edges        = 0;
};

}  // namespace detail

//===----------------------------------------------------------------------===//
// duckdb_native_scan_info
//===----------------------------------------------------------------------===//
/**
 * @brief One unit of duckdb-native scan work. A metadata-scan task emits one per row-group range;
 * the batch coalescer merges them into decode-batch-sized units the scan operator decodes.
 */
class duckdb_native_scan_info : public op::scan::scan_info {
 public:
  duckdb_native_scan_info() = default;

  duckdb_native_scan_info(std::vector<duckdb_row_group_metadata> row_groups,
                          std::shared_ptr<cucascade::io::datasource> datasource,
                          duckdb::SingleFileBlockManager const* block_manager)
    : scan_info(make_fadvise_entries(row_groups, datasource, block_manager)),
      row_groups(std::move(row_groups)),
      datasource(std::move(datasource)),
      block_manager(block_manager)
  {
  }

  /// Row-group metadata for this unit.
  std::vector<duckdb_row_group_metadata> row_groups;
  /// Read handle for the .db file; prefetched by the sequencer and decoded by materialize.
  std::shared_ptr<cucascade::io::datasource> datasource;
  /// Resolves block ids to file offsets when deriving the on-disk ranges below.
  duckdb::SingleFileBlockManager const* block_manager = nullptr;
  /// Owners of the bytes that host-backed descriptors (host_ptr) point
  /// into. Shared by the per-operator splits cut from one delta capture;
  /// must outlive this split's decode.
  std::vector<std::shared_ptr<void>> staging_keepalive;
  /// True when no descriptor reads the .db file (host-backed or blockless
  /// stats-backed only): the split stages no file reads and may carry a null
  /// datasource.
  bool host_backed_only = false;
  bool is_insert_delta  = false;

  /// Only final query disk batches have this stamp, including clean and empty batches.
  /// Retain the same immutable words as the input so a missing or swapped mask is detectable.
  struct disk_visibility {
    std::uint64_t query;
    std::size_t op;
    scan_contract_id contract;
    std::uint64_t checkpoint;
    std::size_t physical_rows;
    scan_manager::mvcc_chunk_mask mask;

    [[nodiscard]] bool matches(std::uint64_t expected_query,
                               std::size_t expected_op,
                               scan_contract_id expected_contract) const noexcept
    {
      return query == expected_query && op == expected_op && contract == expected_contract;
    }
  };
  std::optional<disk_visibility> visibility;

  [[nodiscard]] std::size_t estimated_bytes() const noexcept override
  {
    std::size_t total = 0;
    for (auto const& rg : row_groups) {
      total += rg.decoded_bytes_budget;
    }
    return total;
  }

 private:
  static std::vector<fadvise_entry> make_fadvise_entries(
    std::vector<duckdb_row_group_metadata> const& row_groups,
    std::shared_ptr<cucascade::io::datasource> const& datasource,
    duckdb::SingleFileBlockManager const* block_manager)
  {
    if (!datasource || block_manager == nullptr) { return {}; }

    std::vector<cudf::io::text::byte_range_info> ranges;
    for (auto const& rg : row_groups) {
      auto rg_ranges = row_group_file_ranges(*block_manager, rg);
      ranges.insert(ranges.end(), rg_ranges.begin(), rg_ranges.end());
    }
    if (ranges.empty()) { return {}; }
    return {{datasource, std::move(ranges)}};
  }
};

//===----------------------------------------------------------------------===//
// duckdb_native_gpu_ingestible
//===----------------------------------------------------------------------===//
class duckdb_native_gpu_ingestible : public op::scan::gpu_ingestible {
 public:
  duckdb_native_gpu_ingestible(std::unique_ptr<op::scan::duckdb_native_ingestible_table_info> info);

  ~duckdb_native_gpu_ingestible() override;

  std::unique_ptr<batch_coalescer> create_batch_coalescer() const override;

  void ensure_metadata_prepared() override;

  /// Contiguous ranges may arrive out of order, but each drains before the next starts.
  enum class range_delivery { unrestricted, contiguous };

  /// Capture on the query thread, once per disk scan, outside the reusable metadata walk.
  void bind_disk_visibility(batch_coalescer& target,
                            std::uint64_t query,
                            std::size_t op,
                            std::function<void()> const& check_running,
                            range_delivery delivery = range_delivery::unrestricted) const;

  void check_disk_binding(batch_coalescer const& target,
                          std::uint64_t query,
                          std::size_t op) const;

  [[nodiscard]] bool metadata_walk_pending() const noexcept
  {
    return !_walk_ready.load(std::memory_order_acquire);
  }

  [[nodiscard]] duckdb::AttachedDatabase& attached_database() const noexcept
  {
    return _info->storage->GetAttached();
  }

  /// Valid only after ensure_metadata_prepared() completed under the caller's checkpoint key.
  [[nodiscard]] std::uint64_t checkpoint_iteration() const;

  /// Call only when !metadata_walk_pending().
  [[nodiscard]] duckdb_native_walk_plan const& walk_plan_for_testing() const noexcept
  {
    return _plan;
  }

  [[nodiscard]] bool has_processed_all_metadata() const override;

  metadata_scan_task_t next_split_provider(sirius::io::ioctx_resolver resolve) override;

  op::scan::filtered_table materialize_metadata_to_table(
    scan_info const& info,
    ::cucascade::memory::memory_space const& mem_space,
    ::cuda::stream_ref stream,
    bool like_swar_fastpath,
    std::shared_ptr<const sirius::expression_query_caches> expression_caches,
    expression_query_policy policy   = {},
    scan_execution_context execution = {}) override;

  std::unique_ptr<cudf::table> post_filter_and_project(
    filtered_table&& input,
    ::cucascade::memory::memory_space const& mem_space,
    ::cuda::stream_ref stream,
    bool like_swar_fastpath,
    std::shared_ptr<const sirius::expression_query_caches> expression_caches,
    std::unique_ptr<cudf::column>* survivors,
    std::span<std::size_t const> elided,
    expression_query_policy policy = {}) override;

  [[nodiscard]] const ingestible_table_info& table_info() const noexcept override { return *_info; }

  [[nodiscard]] std::vector<std::size_t> materialized_column_order() const override;

  /// The native projection is literally "keep the leading output_arity columns"
  /// (see post_filter_and_project) and native scans synthesize no partition or
  /// virtual output columns — rowid decodes as a regular leading data column.
  /// If native scans ever synthesize output columns, replace this constant with
  /// a derivation like parquet's.
  [[nodiscard]] bool output_assembly_is_leading_identity() const noexcept override
  {
    return _column_layout.output_is_identity;
  }

  [[nodiscard]] bool has_row_filter() const noexcept override
  {
    return _filter_expression != nullptr;
  }

 private:
  void run_metadata_walk();

  std::unique_ptr<op::scan::duckdb_native_ingestible_table_info> _info;
  scan_column_layout _column_layout;
  duckdb_native_walk_plan _plan;
  std::shared_ptr<duckdb::Expression> _filter_expression;
  duckdb::SingleFileBlockManager const* _block_manager = nullptr;

  //===----------Deferred metadata walk----------===//
  std::atomic<bool> _walk_ready{false};
  std::once_flag _walk_once;  ///< Serializes the deferred walk; re-arms after a throw.
  std::uint64_t _checkpoint_iteration = 0;
  bool _inject_decode_failure         = false;

  //===----------RG Range Slicing----------===//
  std::size_t _chunk_row_groups =
    1;  ///< The number of row groups to chunk together for each metadata scan task.
  /// Atomic: a deferred walk may rewrite the constructor's estimate while claims are in flight.
  std::atomic<std::size_t> _num_ranges{0};
  std::atomic<std::size_t> _next_range_idx{0};
};

std::shared_ptr<duckdb_native_gpu_ingestible> make_ingestible(
  std::unique_ptr<duckdb_native_ingestible_table_info> info);

}  // namespace sirius::op::scan
