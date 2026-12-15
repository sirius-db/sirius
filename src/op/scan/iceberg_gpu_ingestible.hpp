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

#include <op/scan/iceberg_delete_filter.hpp>
#include <op/scan/iceberg_metadata_reader.hpp>
#include <op/scan/parquet_gpu_ingestible.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace sirius::op::scan {
class iceberg_dv_preparation;
class iceberg_dv_attempt;
namespace lake {
class position_visibility;
}

/**
 * @brief Parquet bind data plus the table's materialized Iceberg delete data.
 *
 * Iceberg data files ARE parquet, and @c iceberg_scan binds to the same @c MultiFileBindData
 * @c read_parquet produces, so the base already carries everything but the deletes.
 */
class iceberg_ingestible_table_info : public parquet_ingestible_table_info {
 public:
  /// As passed to @c iceberg_scan.
  std::string table_path;
  bool allows_cached_rows() const override;

  /// Legacy adapter input, used only when delete_sets and deferred are absent.
  /// Resolved at plan time on the legacy path: an unreadable manifest must fail planning rather
  /// than arrive as "no deletes", which is how a V2 table returns rows it deleted while looking
  /// fine.
  std::shared_ptr<const IcebergDeleteData> delete_data;

  /// Complete per-file results keyed by manifest path, including proved-empty files.
  /// When absent on the legacy path, L0 adapts delete_data without changing the producer.
  std::optional<iceberg_delete_sets> delete_sets;
  std::shared_ptr<iceberg_dv_preparation> deferred;
  bool exact_delete_keys = false;
};

/**
 * @brief Parquet ingestible that applies Iceberg deletes to each decoded batch.
 *
 * The adapter adds two semantic operations around the shared Parquet core:
 *
 * 1. @ref next_split_provider suppresses reader filtering when deletes are present, except on
 *    qualified virtual-column read_parquet routes. Those routes may filter before deletes using
 *    cuDF's original positions. Scans without virtual columns use unfiltered input intervals;
 *    they never request indices solely for deletion. Dynamic filters never count as static
 *    predicate coverage. Row-group pruning retains original file offsets.
 *
 * 2. @ref materialize_metadata_to_table applies each bound delete set using reader positions or
 *    intervals, preserves predicate facts, and releases hidden indices after their last use.
 *
 * 3. Equality deletes run right after the positional ones, on the same decoded batch. Their key
 *    columns are read as DELETE_KEY columns the lowering appended to the scan and are dropped by
 *    the output projection. Which groups apply to a data file comes from the scan's equality
 *    plan; files with different answers never share a batch.
 */
class iceberg_gpu_ingestible : public gpu_ingestible {
 public:
  explicit iceberg_gpu_ingestible(std::unique_ptr<iceberg_ingestible_table_info> info);

  metadata_scan_task_t next_split_provider(io::ioctx_resolver resolve) override;
  void set_execution_completion(std::shared_ptr<pipeline::completion_handler> c) override
  {
    gpu_ingestible::set_execution_completion(c);
    _core.set_execution_completion(std::move(c));
  }
  std::unique_ptr<batch_coalescer> create_batch_coalescer() const override
  {
    return _core.create_batch_coalescer();
  }
  bool has_processed_all_metadata() const override { return _core.has_processed_all_metadata(); }
  const ingestible_table_info& table_info() const noexcept override { return _core.table_info(); }
  std::vector<std::size_t> materialized_column_order() const override
  {
    return _core.materialized_column_order();
  }
  bool output_assembly_is_leading_identity() const noexcept override
  {
    return _core.output_assembly_is_leading_identity();
  }
  std::optional<std::size_t> output_prefix_width() const noexcept override
  {
    return _core.output_prefix_width();
  }
  bool has_row_filter() const noexcept override { return _core.has_row_filter(); }
  bool can_report_survivors() const noexcept override { return true; }
  scan_filter_analysis const& filter_analysis() const override { return _core.filter_analysis(); }
  std::unique_ptr<cudf::table> post_filter_and_project(
    filtered_table&& input,
    const cucascade::memory::memory_space& space,
    ::cuda::stream_ref stream,
    bool like                                                    = false,
    std::shared_ptr<const sirius::expression_query_caches> cache = nullptr,
    std::unique_ptr<cudf::column>* survivors                     = nullptr,
    std::span<std::size_t const> elided                          = {},
    expression_query_policy policy                               = {}) override
  {
    return _core.post_filter_and_project(
      std::move(input), space, stream, like, std::move(cache), survivors, elided, policy);
  }
  metadata_claim try_claim_split(io::ioctx_resolver) override;
  void bind_preparation_wakeup(scan_manager::preparation_wakeup) override;
  std::shared_ptr<scan_manager::preparation_admission> preparation_admission() const override;
  void attach_preparation_ledger(std::shared_ptr<scan_manager::preparation_ledger>) override;
  void stop_preparation() noexcept override;
  void finish_preparation() noexcept override;
  void set_admitted_gpus(std::span<int const> gpu_ids) override
  {
    if (_equality_data) _equality_data->release_equality_replicas_outside(gpu_ids);
  }

  filtered_table materialize_metadata_to_table(
    scan_info const& info,
    const cucascade::memory::memory_space& mem_space,
    ::cuda::stream_ref stream,
    bool like_swar_fastpath,
    std::shared_ptr<const sirius::expression_query_caches> expression_caches,
    expression_query_policy policy   = {},
    scan_execution_context execution = {}) override;

 private:
  parquet_scan_core _core;
  /// Resolves which scanned file each manifest-side key refers to, once. A mismatch would
  /// silently find no deletes for that file, so ambiguity is refused.
  void build_delete_key_map(std::vector<std::string> const& resolved_file_paths,
                            IcebergDeleteData const* legacy,
                            iceberg_delete_sets const& sets);

  /// The delete-map key for a path the scan reads; the path itself when they already agree.
  [[nodiscard]] std::string const& delete_key_for(std::string const& scan_path) const;

  [[nodiscard]] std::shared_ptr<iceberg_delete_sets const> delete_sets();

  std::shared_ptr<iceberg_delete_sets const> _delete_sets;
  std::shared_ptr<lake::position_visibility const> _prepared;
  std::int64_t _prepared_scan = -1;
  std::mutex _prepared_mutex;
  /// Owner of the equality-delete groups; null when the table has no equality deletes.
  std::shared_ptr<const IcebergDeleteData> _equality_data;
  /// Per equality-delete group: decoded-batch positions of its key columns, in key order.
  std::vector<std::vector<cudf::size_type>> _equality_key_positions;
  std::shared_ptr<iceberg_dv_preparation> _deferred;
  std::shared_ptr<iceberg_dv_attempt> _attempt;
  std::string _table_path;
  /// Scan path -> delete-map key, only for the paths where the two spellings differ.
  std::unordered_map<std::string, std::string> _delete_key_by_scan_path;
};

std::shared_ptr<iceberg_gpu_ingestible> make_ingestible(
  std::unique_ptr<iceberg_ingestible_table_info> info);

}  // namespace sirius::op::scan
