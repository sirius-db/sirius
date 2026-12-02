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

#include "planner/distributed_plan.hpp"

#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "exchange/all_gather.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/wire.hpp"
#include "expression/ast/utils.hpp"
#include "log/logging.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/distributed/bloom_all_gather_merge.hpp"
#include "op/distributed/sample_all_gather_boundaries.hpp"
#include "op/dynamic_filter/bloom_sizing.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/scan/parquet_schema_mapping.hpp"
#include "op/scan/scan_plan.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_cte.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_nested_loop_join.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "planner/connector_registry.hpp"
#include "planner/gpu_admission.hpp"
#include "planner/substrait_scan_ranges.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::planner {
namespace {

using op::exchange_spec;
using op::SiriusPhysicalOperatorType;
using T = SiriusPhysicalOperatorType;

/// Where a subtree's rows are.
enum class placement {
  spread,  ///< Across ranks, each rank holding some.
  ranged,  ///< Across ranks, rank i holding the i-th range of a sort order.
  rank0,   ///< On rank 0; what other ranks hold is not part of the result.
};

/// A hash join whose estimated build has fewer rows publishes no merged Bloom filters.
constexpr std::size_t min_merged_build_rows = std::size_t{1} << 14;
/// Width assumed for a variable-width column when estimating bytes.
constexpr std::uint64_t estimated_var_bytes = 32;

std::uint64_t estimated_bytes(op::sirius_physical_operator const& node)
{
  auto const width = estimate_bytes_per_row(node.types, estimated_var_bytes);
  auto const rows  = static_cast<std::uint64_t>(node.estimated_cardinality);
  return rows != 0 && width > std::numeric_limits<std::uint64_t>::max() / rows
           ? std::numeric_limits<std::uint64_t>::max()
           : rows * width;
}

/// The cuDF types of @p types; a type cuDF cannot hold is left out.
std::vector<cudf::data_type> physical_types_of(duckdb::vector<sirius::logical_type> const& types)
{
  std::vector<cudf::data_type> out;
  for (auto const& type : types) {
    if (auto const cudf_type = get_cudf_type(type)) { out.push_back(*cudf_type); }
  }
  return out;
}

/// The scan output column that column @p column of @p node is, through projections and filters.
std::optional<std::pair<op::scan::sirius_gpu_scan_operator const*, std::size_t>> scan_column(
  op::sirius_physical_operator const& node, std::size_t column)
{
  switch (node.type) {
    case T::GPU_SCAN: return std::pair{&node.Cast<op::scan::sirius_gpu_scan_operator>(), column};
    case T::PROJECTION: {
      auto const& list = node.Cast<op::sirius_physical_projection>().select_list;
      if (column >= list.size() || !list[column]->is_reference()) { return std::nullopt; }
      return scan_column(*node.children[0], list[column]->as_reference().column_index);
    }
    case T::FILTER: {
      auto const& filter = node.Cast<op::sirius_physical_filter>();
      auto const* kept   = std::get_if<std::vector<cudf::size_type>>(&filter.output_columns);
      if (kept == nullptr) { return scan_column(*node.children[0], column); }
      if (column >= kept->size()) { return std::nullopt; }
      return scan_column(*node.children[0], static_cast<std::size_t>((*kept)[column]));
    }
    default: return std::nullopt;
  }
}

/// A row group's [min, max] of one integer column; min > max when the row group has no
/// statistics for it.
using key_range = std::pair<std::int64_t, std::int64_t>;

std::optional<std::int64_t> decode_integer(std::optional<std::vector<std::uint8_t>> const& bytes,
                                           cudf::io::parquet::Type type)
{
  if (!bytes) { return std::nullopt; }
  if (type == cudf::io::parquet::Type::INT64 && bytes->size() == sizeof(std::int64_t)) {
    std::int64_t value = 0;
    std::memcpy(&value, bytes->data(), sizeof(value));
    return value;
  }
  if (type == cudf::io::parquet::Type::INT32 && bytes->size() == sizeof(std::int32_t)) {
    std::int32_t value = 0;
    std::memcpy(&value, bytes->data(), sizeof(value));
    return value;
  }
  return std::nullopt;
}

/// The key ranges of @p column over the row groups of @p file that hold a non-NULL value of it,
/// in file order; nullopt when one of them has no exact min and max.
std::optional<std::vector<key_range>> row_group_key_ranges(
  cudf::io::parquet::FileMetaData const& file, std::string const& column)
{
  if (file.row_groups.empty()) { return std::vector<key_range>{}; }
  auto const leaves = op::scan::detail::leaf_indices_for_column(file, column);
  if (leaves.size() != 1) { return std::nullopt; }
  std::vector<key_range> ranges;
  ranges.reserve(file.row_groups.size());
  for (auto const& row_group : file.row_groups) {
    if (leaves[0] >= row_group.columns.size()) { return std::nullopt; }
    auto const& meta  = row_group.columns[leaves[0]].meta_data;
    auto const& stats = meta.statistics;
    if (row_group.num_rows == 0 || (stats.null_count && *stats.null_count == row_group.num_rows)) {
      continue;
    }
    if (stats.is_min_value_exact == false || stats.is_max_value_exact == false) {
      return std::nullopt;
    }
    auto const lo = decode_integer(stats.min_value ? stats.min_value : stats.min, meta.type);
    auto const hi = decode_integer(stats.max_value ? stats.max_value : stats.max, meta.type);
    if (!lo || !hi || *lo > *hi) { return std::nullopt; }
    ranges.emplace_back(*lo, *hi);
  }
  return ranges;
}

/// Whether @p ranges, sorted, each end at or before the next one starts. A value strictly inside
/// one of them is then in no other.
bool meet_at_most_at_ends(std::vector<key_range>& ranges)
{
  std::sort(ranges.begin(), ranges.end());
  for (std::size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i - 1].second > ranges[i].first) { return false; }
  }
  return true;
}

/// Join types that never emit a build row without a probe match, so a build seen by every rank
/// yields each output row on one rank only.
bool emits_build_rows_only_with_probe(duckdb::JoinType type)
{
  return type != duckdb::JoinType::RIGHT && type != duckdb::JoinType::OUTER &&
         type != duckdb::JoinType::RIGHT_SEMI && type != duckdb::JoinType::RIGHT_ANTI;
}

struct rewriter {
  std::shared_ptr<exchange::exchange_service> service;
  cucascade::memory::memory_space* gpu;
  std::uint64_t query;
  exec::query_lifecycle_registry* lifecycle;
  /// operator_params::max_distributed_broadcast_build_bytes.
  std::uint64_t max_broadcast_build_bytes;
  std::uint32_t next_stream{1};
  /// The plan's shape, compared across ranks.
  std::string shape;
  /// Each CTE_SCAN's rows are where its CTE's materialization put them.
  std::map<op::sirius_physical_operator const*, placement> cte_scans;
  parquet_footer_reader footers;
  deferred_scan_policy deferred;

  exchange::stream_id stream() { return exchange::make_stream_id(query, next_stream++); }

  /// The rows of @p files, from their footers; nothing when one cannot be read.
  std::optional<std::uint64_t> footer_rows(std::vector<std::string> const& files) const
  {
    std::vector<std::optional<std::uint64_t>> rows(files.size());
    std::atomic<std::size_t> next{0};
    auto const read = [&] {
      for (auto i = next++; i < files.size(); i = next++) {
        try {
          if (auto const file = deferred.footers(files[i]); file && file->num_rows >= 0) {
            rows[i] = static_cast<std::uint64_t>(file->num_rows);
          }
        } catch (...) {
          rows[i].reset();
        }
      }
    };
    {
      std::vector<std::jthread> readers(std::min<std::size_t>(16, files.size()));
      for (auto& reader : readers) {
        reader = std::jthread(read);
      }
    }
    std::uint64_t total = 0;
    for (auto const& file_rows : rows) {
      if (!file_rows) { return std::nullopt; }
      total += *file_rows;
    }
    return total;
  }

  /// Tells the exchange of an INNER join whose probe side is a plain Parquet scan with no static
  /// filter how many bytes of it reach this rank's join, so that a build that outgrows the scan
  /// stops being held (partition_exchange::defer_scan). The rank's files are its share of the
  /// table, and the hash exchange below the join hands each rank an equal share of the rows.
  void defer_probe_scan(op::sirius_physical_hash_join const& join,
                        op::sirius_physical_partition& probe)
  {
    if (!deferred.footers || join.join_type != duckdb::JoinType::INNER || !probe.exchange()) {
      return;
    }
    auto const* node = probe.children[0].get();
    while (node->type == T::PROJECTION || node->type == T::DYNAMIC_FILTER) {
      node = node->children[0].get();
    }
    if (node->type != T::GPU_SCAN) { return; }
    auto const* info = dynamic_cast<op::scan::parquet_ingestible_table_info const*>(
      &node->Cast<op::scan::sirius_gpu_scan_operator>().get_ingestible().table_info());
    if (info == nullptr || !info->partition_indices.empty() || info->field_mapping_requirements ||
        info->physical_schema ||
        (info->table_filters &&
         (info->table_filters->HasFilters() || info->table_filters->HasMultiColumnFilters()))) {
      return;
    }
    auto const rows = footer_rows(info->resolved_file_paths);
    if (!rows) { return; }
    auto const width = estimate_bytes_per_row(probe.types, estimated_var_bytes);
    auto const world = static_cast<std::uint64_t>(service->world_size());
    if (width == 0 || *rows > std::numeric_limits<std::uint64_t>::max() / width / world) { return; }
    auto const bytes = *rows * width;
    if (bytes * world < deferred.min_bytes) { return; }
    probe.exchange()->defer_scan(probe, bytes);
    // Operators have no ids yet.
    SIRIUS_LOG_INFO(
      "[deferred scan] an inner join's probe scan of {} files holds {} rows of {} bytes on this "
      "rank; a build of {} bytes or more makes the scan the held side.",
      info->resolved_file_paths.size(),
      *rows,
      width,
      bytes);
  }

  /// Gives the partial aggregate under @p merge the HAVING @p having above it, when the
  /// condition of complete_group_having holds on every rank for one of its group keys.
  void push_having_to_partials(op::sirius_physical_filter const& having,
                               op::sirius_physical_operator const& merge)
  {
    if (!footers) { return; }  // turned off (operator_params.enable_complete_group_having)
    auto const skip = [](std::string_view why) {
      SIRIUS_LOG_INFO("[complete-group HAVING] not applied: {}", why);
    };
    auto* below = merge.children[0]->children[0].get();
    while (below->type == T::EXCHANGE_SOURCE || below->type == T::EXCHANGE_SINK) {
      below = below->children[0].get();
    }
    if (below->type != T::HASH_GROUP_BY) { return skip("no partial aggregate"); }
    auto& grouped = below->Cast<op::sirius_physical_grouped_aggregate>();
    // A whole group's partial must be its merged value, in the merge's types.
    using K               = cudf::aggregation::Kind;
    bool const final_kind = std::ranges::all_of(grouped.cudf_aggregates, [](K kind) {
      return kind == K::SUM || kind == K::MIN || kind == K::MAX || kind == K::COUNT_VALID ||
             kind == K::COUNT_ALL;
    });
    bool refs_in_output   = true;
    sirius::ast::visit_references(*having.expression, [&](sirius::ast::reference const& ref) {
      refs_in_output = refs_in_output && ref.column_index < grouped.types.size();
    });
    if (!final_kind || !refs_in_output || grouped.has_grouping_sets() || grouped.has_avg ||
        grouped.has_count_distinct || grouped.has_stddev_samp() ||
        std::ranges::any_of(grouped.cudf_aggregate_is_wide_integer_sum, std::identity{})) {
      return skip("an aggregate whose partial is not its final value");
    }
    if (grouped.has_physical_overrides() || merge.has_physical_overrides() ||
        grouped.types != merge.types) {
      return skip("partial and merged types differ");
    }
    for (std::size_t k = 0; k < grouped.group_idx.size(); ++k) {
      auto const type = grouped.types[k].id();
      if (type != sirius::type_id::BIGINT && type != sirius::type_id::INTEGER) { continue; }
      auto const source =
        scan_column(*grouped.children[0], static_cast<std::size_t>(grouped.group_idx[k]));
      if (!source || source->first->types[source->second] != grouped.types[k]) {
        skip("group key not read unchanged from a scan");
        continue;
      }
      auto const* info = dynamic_cast<op::scan::parquet_ingestible_table_info const*>(
        &source->first->get_ingestible().table_info());
      if (info == nullptr || !info->partition_indices.empty() || info->field_mapping_requirements ||
          info->physical_schema) {
        skip("group key not from a plain Parquet scan");
        continue;
      }
      auto const index = info->projection_ids.empty()
                           ? source->second
                           : (source->second < info->projection_ids.size()
                                ? static_cast<std::size_t>(info->projection_ids[source->second])
                                : info->column_ids.size());
      if (index >= info->column_ids.size()) {
        skip("group key not a scan column");
        continue;
      }
      auto const& column = info->column_ids[index];
      if (column.IsRowIdColumn() || column.IsVirtualColumn() || column.HasChildren() ||
          column.GetPrimaryIndex() >= info->names.size()) {
        skip("group key not a stored column");
        continue;
      }
      auto bounds =
        row_group_bounds(info->resolved_file_paths, info->names[column.GetPrimaryIndex()]);
      if (!bounds) { return; }
      auto filter              = std::make_shared<op::complete_group_having>();
      filter->predicate        = sirius::ast::clone(*having.expression);
      filter->key              = static_cast<cudf::size_type>(k);
      filter->row_group_bounds = device_column(
        *bounds, type == sirius::type_id::BIGINT ? cudf::type_id::INT64 : cudf::type_id::INT32);
      grouped.complete_groups = std::move(filter);
      shape += "H";
      return;
    }
    skip("no integer group key");
  }

  /// The sorted mins and maxes of @p column over the row groups of @p files, when on every rank
  /// the row groups of every file of the scan meet at most at the ends of their key ranges.
  std::optional<std::vector<std::int64_t>> row_group_bounds(std::vector<std::string> const& files,
                                                            std::string const& column)
  {
    auto const began = std::chrono::steady_clock::now();
    std::vector<std::optional<std::vector<key_range>>> ranges(files.size());
    std::atomic<std::size_t> next{0};
    auto const read = [&] {
      for (auto i = next++; i < files.size(); i = next++) {
        try {
          if (auto const file = footers(files[i])) {
            ranges[i] = row_group_key_ranges(*file, column);
          }
        } catch (...) {
          ranges[i].reset();
        }
      }
    };
    {
      std::vector<std::jthread> readers(std::min<std::size_t>(16, files.size()));
      for (auto& reader : readers) {
        reader = std::jthread(read);
      }
    }
    // One row per file: its name's hash and its key range. A rank that cannot prove its files
    // sends the empty range (1, 0).
    std::vector<std::array<std::int64_t, 3>> mine;
    std::vector<std::int64_t> bounds;
    for (std::size_t i = 0; i < files.size(); ++i) {
      if (!ranges[i] || !meet_at_most_at_ends(*ranges[i])) {
        mine   = {{0, 1, 0}};
        bounds = {};
        break;
      }
      if (ranges[i]->empty()) { continue; }
      mine.push_back({static_cast<std::int64_t>(std::hash<std::string>{}(files[i])),
                      ranges[i]->front().first,
                      ranges[i]->back().second});
      for (auto const& [lo, hi] : *ranges[i]) {
        bounds.push_back(lo);
        bounds.push_back(hi);
      }
    }
    auto files_ranges = gather_rows(mine);
    bool proven =
      std::ranges::none_of(files_ranges, [](auto const& row) { return row[1] > row[2]; });
    std::sort(files_ranges.begin(), files_ranges.end());
    files_ranges.erase(std::unique(files_ranges.begin(), files_ranges.end()), files_ranges.end());
    std::vector<key_range> hulls;
    for (auto const& row : files_ranges) {
      hulls.emplace_back(row[1], row[2]);
    }
    proven = proven && meet_at_most_at_ends(hulls);
    std::sort(bounds.begin(), bounds.end());
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
    SIRIUS_LOG_INFO(
      "[complete-group HAVING] {}: {} over {} files of {} ranks, {} row-group bounds here, {} ms",
      column,
      proven ? "proven" : "not proven",
      hulls.size(),
      service->world_size(),
      bounds.size(),
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                            began)
        .count());
    if (!proven) { return std::nullopt; }
    return bounds;
  }

  /// Every rank's @p rows, in rank order.
  std::vector<std::array<std::int64_t, 3>> gather_rows(
    std::vector<std::array<std::int64_t, 3>> const& rows)
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (std::size_t c = 0; c < 3; ++c) {
      std::vector<std::int64_t> values;
      values.reserve(rows.size());
      for (auto const& row : rows) {
        values.push_back(row[c]);
      }
      columns.push_back(device_column(values, cudf::type_id::INT64));
    }
    auto mine = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                        *gpu,
                                        cudf::get_default_stream(),
                                        telemetry::batch_telemetry_info{});
    auto const all =
      exchange::all_gather(*service, stream(), mine, *gpu, cudf::get_default_stream());
    std::vector<std::array<std::int64_t, 3>> out;
    for (auto const& theirs : all) {
      if (!theirs) { continue; }
      auto ro         = theirs->to_read_only();
      auto const view = get_cudf_table_view(ro);
      auto const n    = static_cast<std::size_t>(view.num_rows());
      std::vector<std::int64_t> values(3 * n);
      for (cudf::size_type c = 0; c < 3 && n != 0; ++c) {
        RMM_CUDA_TRY(cudaMemcpy(values.data() + c * n,
                                view.column(c).data<std::int64_t>(),
                                n * sizeof(std::int64_t),
                                cudaMemcpyDeviceToHost));
      }
      for (std::size_t i = 0; i < n; ++i) {
        out.push_back({values[i], values[n + i], values[2 * n + i]});
      }
    }
    return out;
  }

  static std::unique_ptr<cudf::column> device_column(std::vector<std::int64_t> const& values,
                                                     cudf::type_id type)
  {
    auto const n = static_cast<cudf::size_type>(values.size());
    auto column  = cudf::make_numeric_column(cudf::data_type{type}, n);
    if (n == 0) { return column; }
    if (type == cudf::type_id::INT64) {
      RMM_CUDA_TRY(cudaMemcpy(column->mutable_view().data<std::int64_t>(),
                              values.data(),
                              values.size() * sizeof(std::int64_t),
                              cudaMemcpyHostToDevice));
    } else {
      std::vector<std::int32_t> narrow(values.begin(), values.end());
      RMM_CUDA_TRY(cudaMemcpy(column->mutable_view().data<std::int32_t>(),
                              narrow.data(),
                              narrow.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice));
    }
    return column;
  }

  op::sirius_physical_operator& expect(op::sirius_physical_operator& node, T type)
  {
    if (node.type != type) {
      throw sirius::internal_exception("distributed plan: expected {} under {}, found {}",
                                       op::SiriusPhysicalOperatorToString(type),
                                       node.get_name(),
                                       op::SiriusPhysicalOperatorToString(node.type));
    }
    return node;
  }

  /// Puts EXCHANGE_SOURCE → EXCHANGE_SINK(@p spec) in @p slot, above what was there.
  op::sirius_physical_exchange_sink& insert(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                                            exchange_spec spec,
                                            bool ordered)
  {
    // Refused before any rank runs: the wire would refuse the first batch. Grouped STDDEV_SAMP
    // partials are STRUCT columns, an ungrouped COUNT(DISTINCT) partial a LIST. A distributed plan
    // has no dictionary carrier (see dictionary_carrier_enabled).
    for (auto const& type : slot->has_physical_overrides() ? slot->get_physical_types()
                                                           : physical_types_of(slot->types)) {
      if (!exchange::sendable(type)) {
        throw sirius::not_implemented_exception(
          "distributed execution: an exchange of a column of cuDF type id {}",
          static_cast<std::int32_t>(type.id()));
      }
    }
    auto child       = std::move(slot);
    auto const id    = stream();
    auto const types = child->types;
    auto const rows  = child->estimated_cardinality;
    std::set<exchange::rank_t> senders;
    if (spec.routing != exchange_spec::mode::gather || service->rank() == spec.target) {
      for (exchange::rank_t r = 0; r < service->world_size(); ++r) {
        senders.insert(r);
      }
    }
    // An ordered source releases each sender's batches by the numbers its sink gives them.
    spec.ordered = ordered;
    shape += "X" + std::to_string(static_cast<int>(spec.routing)) + "/";
    for (auto const key : spec.key_columns) {
      shape += std::to_string(key) + ",";
    }
    auto sink = duckdb::make_uniq<op::sirius_physical_exchange_sink>(
      types, rows, service, id, std::move(spec));
    auto source = duckdb::make_uniq<op::sirius_physical_exchange_source>(
      types, rows, service, id, std::move(senders), ordered);
    source->set_query_lifecycle(*lifecycle);
    source->set_memory_space(*gpu);
    if (child->has_physical_overrides()) {
      sink->set_physical_types(child->get_physical_types());
      source->set_physical_types(child->get_physical_types());
    }
    auto& sink_ref = *sink;
    sink->children.push_back(std::move(child));
    source->children.push_back(std::move(sink));
    slot = std::move(source);
    return sink_ref;
  }

  /// A hash exchange on @p partition's keys, between it and its input. An input on rank 0 alone
  /// (a gathered aggregate) is spread from there; the other ranks' copies of it hold no rows.
  placement hash_below(op::sirius_physical_operator& partition_node,
                       bool null_keys_to_every_rank = false)
  {
    auto& partition = expect(partition_node, T::PARTITION).Cast<op::sirius_physical_partition>();
    visit(partition.children[0]);
    exchange_spec spec;
    spec.key_columns             = partition.partition_keys();
    spec.key_cast_types          = partition.specification().key_cast_types;
    spec.null_keys_to_every_rank = null_keys_to_every_rank;
    auto& sink                   = insert(partition.children[0], std::move(spec), false);
    // An arrival that landed in host memory reaches the partition without visiting the GPU.
    partition.set_gpu_limit(gpu->get_max_memory());
    // What the producer still holds when its input ends (a table aggregation's groups) has to
    // cross the exchange like its other output: the sink drains it, not this rank's PARTITION.
    sink.set_pending_state_source(partition.take_pending_state_source());
    return placement::spread;
  }

  /// After hash exchanges a rank's build holds only its share of the keys: a filter from it
  /// alone would drop rows other ranks' builds match, so every rank's Bloom is merged.
  void merge_filters_across_ranks(op::sirius_physical_hash_join& join)
  {
    if (!join.publishes_dynamic_filters()) { return; }
    auto const build_rows = join.children[1]->estimated_cardinality;
    // A right semi or anti join publishes before its probe side drains; a merge would make that
    // wait on every rank's build.
    if (build_rows < min_merged_build_rows || join.join_type == duckdb::JoinType::RIGHT_SEMI ||
        join.join_type == duckdb::JoinType::RIGHT_ANTI) {
      join.cancel_dynamic_filter_publication();
      shape += "f";
      return;
    }
    // One stream per admitted key: key k merges on first + k. The keys are fixed while planning,
    // so every rank reserves the same streams.
    auto const first = exchange::make_stream_id(query, next_stream);
    auto const keys  = join.dynamic_filter_plan().admitted_keys().size();
    next_stream += static_cast<std::uint32_t>(keys);
    install_filter_merge(
      join,
      std::make_shared<op::bloom_all_gather_merge>(service, first, keys, *gpu),
      service->world_size(),
      merged_bloom_key_cap(
        join.dynamic_filter_plan().max_bloom_bytes_per_gpu(), service->world_size(), keys));
    shape += "F";
  }

  placement visit(duckdb::unique_ptr<op::sirius_physical_operator>& slot)
  {
    auto& node = *slot;
    shape += op::SiriusPhysicalOperatorToString(node.type) + "(";
    auto const done = [&](placement p) {
      shape += ")";
      return p;
    };
    switch (node.type) {
      case T::GPU_SCAN: return done(placement::spread);
      case T::FILTER: {
        auto const where = visit(node.children[0]);
        if (node.children[0]->type == T::MERGE_GROUP_BY) {
          push_having_to_partials(node.Cast<op::sirius_physical_filter>(), *node.children[0]);
        }
        return done(where);
      }
      case T::PROJECTION:
      // A join-edge dynamic filter: its filter holds every rank's keys (see HASH_JOIN).
      case T::DYNAMIC_FILTER:
      // A partial aggregate keeps its input's placement; its merge above decides the exchange.
      case T::HASH_GROUP_BY:
      // COPY ... (FORMAT sirius_discard): each rank drops the rows it holds and counts them; the
      // SUM above the sink gathers the counts.
      case T::DISCARD_SINK: return done(visit(node.children[0]));

      case T::HASH_JOIN: {
        // Both sides are CONCAT → PARTITION → input.
        auto& join        = node.Cast<op::sirius_physical_hash_join>();
        auto& probe       = expect(*expect(*node.children[0], T::CONCAT).children[0], T::PARTITION);
        auto& build       = expect(*expect(*node.children[1], T::CONCAT).children[0], T::PARTITION);
        auto const world  = static_cast<std::uint64_t>(service->world_size());
        auto const bbytes = estimated_bytes(*build.children[0]);
        auto const pbytes = estimated_bytes(*probe.children[0]);
        // Every rank gets the whole build and keeps its probe rows when that fits a GPU and moves
        // fewer bytes than hashing both sides would.
        bool const broadcast = emits_build_rows_only_with_probe(join.join_type) &&
                               bbytes <= max_broadcast_build_bytes &&
                               bbytes <= pbytes / std::max<std::uint64_t>(world - 1, 1);
        SIRIUS_LOG_INFO(
          "[distributed plan] query {}: {} hash join, build estimated at {} rows and {} bytes, "
          "probe at {} bytes, {} ranks, broadcast limit {} bytes: {}",
          query,
          duckdb::JoinTypeToString(join.join_type),
          build.children[0]->estimated_cardinality,
          bbytes,
          pbytes,
          world,
          max_broadcast_build_bytes,
          broadcast ? "broadcast" : "hash");
        // A BUILD_FILTER (right semi and anti joins only, which publish nothing distributed)
        // would publish this rank's keys alone, before the exchange: it goes.
        if (build.children[0]->type == T::BUILD_FILTER) {
          auto input        = std::move(build.children[0]->children[0]);
          build.children[0] = std::move(input);
        }
        if (broadcast) {
          // Its build being whole, its Bloom filters hold every key, as on one GPU: nothing to
          // merge.
          shape += "B";
          auto const probe_rows = visit(probe.children[0]);
          visit(build.children[0]);
          insert(
            build.children[0], exchange_spec{.routing = exchange_spec::mode::broadcast}, false);
          return done(probe_rows == placement::rank0 ? placement::rank0 : placement::spread);
        }
        merge_filters_across_ranks(join);
        defer_probe_scan(join, probe.Cast<op::sirius_physical_partition>());
        // Each side's rows meet their matches once both are exchanged on the join keys. A MARK
        // join's NULL build keys match nothing yet turn a missed probe row's mark NULL, so every
        // rank needs them; its sink also sends every rank one build row, so that a NULL probe
        // key's mark is NULL on any rank once the build has rows.
        hash_below(probe);
        hash_below(build, join.join_type == duckdb::JoinType::MARK);
        return done(placement::spread);
      }

      // A literal table (VALUES, or a count DuckDB took from Parquet metadata): every rank planned
      // the same rows, so rank 0 keeps them and the other ranks emit none.
      case T::GPU_VALUES: {
        if (service->rank() != 0) {
          auto none = duckdb::make_uniq<op::sirius_physical_gpu_values>(
            node.types, node.estimated_cardinality, /*produce_single_row=*/false);
          if (node.has_physical_overrides()) {
            none->set_physical_types(node.get_physical_types());
          }
          slot = std::move(none);
        }
        return done(placement::rank0);
      }

      case T::NESTED_LOOP_JOIN: {
        // NESTED_LOOP_JOIN → CONCAT → PARTITION → input, probe then build. Every rank keeps its
        // probe rows and gets the whole build side, so each pair meets once; an unmatched build
        // row would be emitted by every rank, so no join type that emits those.
        auto const join_type = node.Cast<op::sirius_physical_nested_loop_join>().join_type;
        if (!emits_build_rows_only_with_probe(join_type)) {
          throw sirius::not_implemented_exception("distributed execution: a {} nested-loop join",
                                                  duckdb::JoinTypeToString(join_type));
        }
        auto& probe = expect(*expect(*node.children[0], T::CONCAT).children[0], T::PARTITION);
        auto& build = expect(*expect(*node.children[1], T::CONCAT).children[0], T::PARTITION);
        auto const probe_rows = visit(probe.children[0]);
        visit(build.children[0]);
        insert(build.children[0], exchange_spec{.routing = exchange_spec::mode::broadcast}, false);
        return done(probe_rows == placement::rank0 ? placement::rank0 : placement::spread);
      }

      case T::DENSE_COUNT_JOIN: {
        // DENSE_COUNT_JOIN → PARTITION → input, both sides: exchanged on the join key, a rank
        // counts the preserved keys it holds, every match of which is on it too.
        for (auto& side : node.children) {
          hash_below(*side);
        }
        return done(placement::spread);
      }

      case T::CTE: {
        // CTE → (materialization, consumer): each rank materializes its share, and the CTE_SCANs
        // under the consumer read it where it is.
        auto const materialized = visit(node.children[0]);
        for (auto const& scan : node.Cast<op::sirius_physical_cte>().cte_scans) {
          cte_scans[&scan.get()] = materialized;
        }
        return done(visit(node.children[1]));
      }

      case T::CTE_SCAN: return done(cte_scans.at(&node));

      case T::MERGE_GROUP_BY: {
        // MERGE_GROUP_BY → PARTITION → HASH_GROUP_BY: partial results meet by group key.
        auto& partition = *node.children[0];
        auto& grouped   = expect(*partition.children[0], T::HASH_GROUP_BY)
                          .Cast<op::sirius_physical_grouped_aggregate>();
        if (grouped.has_count_distinct) {
          // Partial distinct sets are LIST columns, which the exchange does not carry: the input
          // rows meet by group key instead, and each rank's partials hold whole groups.
          if (grouped.has_grouping_sets()) {
            throw sirius::not_implemented_exception(
              "distributed execution: COUNT(DISTINCT) with grouping sets");
          }
          visit(grouped.children[0]);
          exchange_spec spec;
          spec.key_columns = grouped.group_idx;
          insert(grouped.children[0], std::move(spec), false);
          return done(placement::spread);
        }
        return done(hash_below(partition));
      }

      case T::MERGE_AGGREGATE: {
        // MERGE_AGGREGATE → UNGROUPED_AGGREGATE: partial results gathered to rank 0.
        auto& partial = expect(*node.children[0], T::UNGROUPED_AGGREGATE);
        if (visit(partial.children[0]) == placement::rank0) { return done(placement::rank0); }
        insert(node.children[0], exchange_spec{.routing = exchange_spec::mode::gather}, false);
        return done(placement::rank0);
      }

      case T::MERGE_TOP_N: {
        // MERGE_TOP_N → TOP_N: each rank's top rows gathered to rank 0, whose merge keeps the
        // overall top. A row outside its rank's top N is outside the overall top N too.
        auto& partial = expect(*node.children[0], T::TOP_N);
        if (visit(partial.children[0]) == placement::rank0) { return done(placement::rank0); }
        insert(node.children[0], exchange_spec{.routing = exchange_spec::mode::gather}, false);
        return done(placement::rank0);
      }

      case T::MERGE_SORT: {
        // MERGE_SORT → SORT_PARTITION → SORT_SAMPLE → ORDER_BY [→ PASSTHROUGH_SINK] → input: rows
        // range-exchanged after the sample, on boundaries every rank's sample agrees on.
        auto& partition = expect(*node.children[0], T::SORT_PARTITION);
        auto& sample =
          expect(*partition.children[0], T::SORT_SAMPLE).Cast<op::sirius_physical_sort_sample>();
        auto& order = expect(*sample.children[0], T::ORDER_BY);
        // An ORDER_BY that sorts several input batches as one run reads them from a
        // PASSTHROUGH_SINK, which only ends its input's pipeline: the rows stay where they are.
        auto* input = &order.children[0];
        if ((*input)->type == T::PASSTHROUGH_SINK) { input = &(*input)->children[0]; }
        if (visit(*input) == placement::rank0) { return done(placement::rank0); }
        exchange_spec spec;
        spec.routing = exchange_spec::mode::range;
        for (auto const& o : sample.orders) {
          if (o.expression->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
            throw sirius::not_implemented_exception(
              "distributed execution: ORDER BY on an expression");
          }
          spec.key_columns.push_back(
            static_cast<int>(o.expression->Cast<duckdb::BoundReferenceExpression>().Index()));
          spec.column_order.push_back(op::to_cudf_order(o.type));
          spec.null_precedence.push_back(op::to_cudf_null_order(o.type, o.null_order));
        }
        // Its own statement: the exchange takes its stream id before the all-gather takes one.
        auto& sink = insert(partition.children[0], std::move(spec), false);
        // The sample, now below the sink, takes its boundaries from every rank's sample.
        install_sort_boundaries(sample, sink, service, stream(), *gpu);
        // SORT_PARTITION splits what arrives on this rank's boundaries, which its SORT_SAMPLE
        // stores after the all-gather: a rank that has stored its own may send before then.
        auto& source = partition.children[0]->Cast<op::sirius_physical_exchange_source>();
        source.hold_until([&sample] { return sample.boundaries_computed(); });
        // The exchange cut every run of every rank into one piece per rank. SORT_PARTITION takes
        // the pieces a local run's worth at a time, and leaves each range one run of them.
        if (auto const& local = order.Cast<op::sirius_physical_order>();
            local.run_coalescing_enabled()) {
          source.group_batches(local.run_limits().max_run_bytes);
        }
        return done(placement::ranged);
      }

      default:
        throw sirius::not_implemented_exception("distributed execution does not support {}",
                                                op::SiriusPhysicalOperatorToString(node.type));
    }
  }
};

/// Fails the query on every rank unless every rank planned the same shape.
void require_same_shape(rewriter& r)
{
  auto const hash   = static_cast<std::int64_t>(std::hash<std::string>{}(r.shape));
  auto const stream = r.gpu->acquire_stream();
  auto column       = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                          1,
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          r.gpu->get_default_allocator());
  RMM_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().data<std::int64_t>(),
                               &hash,
                               sizeof(hash),
                               cudaMemcpyHostToDevice,
                               stream.get()));
  // The exchange sends from its own stream.
  stream.sync();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  auto mine = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                      *r.gpu,
                                      stream,
                                      telemetry::batch_telemetry_info{});
  // The query's last stream id: the rewrite numbers its exchanges up from 1.
  auto const all = exchange::all_gather(
    *r.service,
    exchange::make_stream_id(r.query, (std::uint64_t{1} << exchange::query_stream_bits) - 1),
    mine,
    *r.gpu,
    stream.get());
  std::vector<std::int64_t> theirs(all.size());
  // Held until the copies finish, so nothing spills the hashes meanwhile.
  std::vector<decltype(all.front()->to_read_only())> held;
  for (exchange::rank_t rank = 0; rank < all.size(); ++rank) {
    auto const& ro = held.emplace_back(all[rank]->to_read_only());
    RMM_CUDA_TRY(cudaMemcpyAsync(&theirs[rank],
                                 get_cudf_table_view(ro).column(0).data<std::int64_t>(),
                                 sizeof(std::int64_t),
                                 cudaMemcpyDeviceToHost,
                                 stream.get()));
  }
  stream.sync();
  for (exchange::rank_t rank = 0; rank < all.size(); ++rank) {
    if (theirs[rank] != hash) {
      throw sirius::invalid_input_exception(
        "distributed execution: rank {} planned this query differently from rank {}",
        rank,
        r.service->rank());
    }
  }
}

}  // namespace

void distribute_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                     std::shared_ptr<exchange::exchange_service> service,
                     cucascade::memory::memory_space& gpu,
                     std::uint64_t query,
                     exec::query_lifecycle_registry& lifecycle,
                     parquet_footer_reader footers,
                     deferred_scan_policy deferred,
                     std::uint64_t max_broadcast_build_bytes)
{
  rewriter r{service, &gpu, query, &lifecycle, max_broadcast_build_bytes};
  r.footers  = std::move(footers);
  r.deferred = std::move(deferred);
  try {
    auto const where = r.visit(plan);
    if (where != placement::rank0) {
      r.insert(plan,
               exchange_spec{.routing = exchange_spec::mode::gather},
               /*ordered=*/where == placement::ranged);
    }
    require_same_shape(r);
  } catch (...) {
    // The query is numbered, so a peer that planned it may already wait for this rank in the
    // shape all-gather, and nothing else tells it: no window runs a plan that failed here. This
    // rank never runs the number, so it retires it too. Best effort: the failure itself goes on.
    std::string what = "unknown error";
    try {
      throw;
    } catch (std::exception const& e) {
      what = e.what();
    } catch (...) {
    }
    try {
      service->abort(query, what);
      service->forget(query);
    } catch (...) {
    }
    throw;
  }
}

std::vector<file_byte_range> byte_ranges_for_rank(std::span<std::uint64_t const> file_bytes,
                                                  std::size_t rank,
                                                  std::size_t world)
{
  std::uint64_t total = 0;
  for (auto const bytes : file_bytes) {
    total += bytes;
  }
  // floor(total * r / world), without the product overflowing.
  auto const cut = [total, world](std::size_t r) {
    return total / world * r + total % world * r / world;
  };
  auto const begin = cut(rank);
  auto const end   = cut(rank + 1);
  std::vector<file_byte_range> mine;
  std::uint64_t offset = 0;
  for (std::size_t f = 0; f < file_bytes.size(); offset += file_bytes[f], ++f) {
    auto const from = std::max(begin, offset);
    auto const to   = std::min(end, offset + file_bytes[f]);
    if (from < to) { mine.push_back({f, from - offset, to - from}); }
  }
  return mine;
}

void assign_files_to_rank(op::scan::parquet_ingestible_table_info& info,
                          std::vector<std::string> files,
                          operator_params const& op_params,
                          std::vector<std::optional<std::uint64_t>> const& listed_bytes)
{
  if (!op_params.distributed()) {
    info.resolved_file_paths = std::move(files);
    return;
  }
  // A rank numbers the files of its own share from 0, so their index and a filter on their name
  // would mean different files on different ranks.
  using kind              = op::scan::scan_plan::parquet_virtual_column_kind;
  auto const names_a_file = [&](auto const& column) {
    return column.HasPrimaryIndex() &&
           std::any_of(
             info.virtual_columns.begin(), info.virtual_columns.end(), [&](auto const& v) {
               return v.column_id == column.GetPrimaryIndex() &&
                      (v.kind == kind::FILENAME || v.kind == kind::FILE_INDEX);
             });
  };
  if (std::any_of(info.column_ids.begin(), info.column_ids.end(), names_a_file)) {
    throw sirius::not_implemented_exception(
      "distributed execution: filename or file_index of a table split across ranks");
  }
  auto const world  = op_params.exchange_peers.size();
  auto const rank   = op_params.exchange_rank;
  auto const remote = std::any_of(
    files.begin(), files.end(), [](auto const& f) { return f.find("://") != std::string::npos; });
  if (remote) {
    // TODO(#2377): split remote files by byte range too, as local ones are.
    if (files.size() < world) {
      throw sirius::not_implemented_exception(
        "distributed execution: a remote table of {} files across {} ranks; each rank needs one. "
        "Split it into at least {} files, or read it from local files, which split by byte range",
        files.size(),
        world,
        world);
    }
    for (std::size_t i = rank; i < files.size(); i += world) {
      info.resolved_file_paths.push_back(std::move(files[i]));
    }
    return;
  }
  std::vector<std::uint64_t> bytes;
  bytes.reserve(files.size());
  std::size_t listed = 0;
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (i < listed_bytes.size() && listed_bytes[i]) {
      bytes.push_back(*listed_bytes[i]);
      ++listed;
    } else {
      bytes.push_back(std::filesystem::file_size(files[i]));
    }
  }
  SIRIUS_LOG_INFO(
    "distributed scan: {} files, the size of {} from their listing", files.size(), listed);
  for (auto const& r : byte_ranges_for_rank(bytes, rank, world)) {
    info.resolved_file_paths.push_back(std::move(files[r.file]));
    info.resolved_file_ranges.push_back({{r.start, r.length}});
  }
}

void check_distributed_scan(op::sirius_physical_table_scan const& scan,
                            connector const& source,
                            duckdb::ClientContext& context)
{
  // Nothing splits a DuckDB table by rank: every rank would scan all of it.
  if (source.kind == op::scan::source_kind::duckdb_native) {
    throw sirius::not_implemented_exception(
      "distributed execution: a DuckDB table; read the table from Parquet files instead");
  }
  // One URI, expanded only when read: nothing splits it, so every rank would read all of it.
  if (scan.function.GetName() == "sirius_read_parquet") {
    throw sirius::not_implemented_exception(
      "distributed execution: read_parquet of one remote URI; every rank would read all of it");
  }
  // The plan's own ranges would replace this rank's share (lower_parquet_scan attaches them).
  if (source.lower == &lower_parquet_scan && context.registered_state &&
      context.registered_state->Get<scan_byte_ranges_state>(scan_byte_ranges_state::kStateKey)) {
    throw sirius::not_implemented_exception(
      "distributed execution: a plan that carries its own byte ranges");
  }
}

std::size_t merged_bloom_key_cap(std::uint64_t budget_bytes, std::size_t world, std::size_t keys)
{
  constexpr std::size_t bytes_per_key = op::bloom_target_bits_per_key / 8;
  auto const within_budget =
    static_cast<std::size_t>(budget_bytes / ((world + 1) * keys) / bytes_per_key);
  return std::clamp(within_budget, op::merged_bloom_min_keys, op::merged_bloom_max_keys);
}

void install_filter_merge(op::sirius_physical_hash_join& join,
                          std::shared_ptr<op::cross_rank_filter_merge> merge,
                          std::size_t ranks,
                          std::size_t max_keys)
{
  join.dynamic_filter_session().set_cross_rank_merge(
    std::move(merge),
    op::merged_bloom_policy(
      join.dynamic_filter_plan().policy(), ranks, op::merged_bloom_min_keys, max_keys));
  // finish_input() never waits: a publication not yet started leaves each key's merge, and one
  // already running completes on its own.
  join.children[1]->add_finalize_listener(
    [&session = join.dynamic_filter_session()] { session.finish_input(); });
}

void install_sort_boundaries(op::sirius_physical_sort_sample& sample,
                             op::sirius_physical_exchange_sink& sink,
                             std::shared_ptr<exchange::exchange_service> service,
                             exchange::stream_id stream,
                             cucascade::memory::memory_space& gpu)
{
  sample.set_cross_rank_boundaries(std::make_shared<op::sample_all_gather_boundaries>(
    std::move(service),
    stream,
    gpu,
    sink.spec().column_order,
    sink.spec().null_precedence,
    [&sink](auto boundaries) { sink.set_range_boundaries(std::move(boundaries)); }));
}
}  // namespace sirius::planner
