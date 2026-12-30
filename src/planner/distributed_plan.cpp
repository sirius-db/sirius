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
#include "exchange/stream_schema.hpp"
#include "exchange/wire.hpp"
#include "expression/ast/utils.hpp"
#include "log/logging.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/distributed/bloom_all_gather_merge.hpp"
#include "op/distributed/sample_all_gather_boundaries.hpp"
#include "op/dynamic_filter/bloom_sizing.hpp"
#include "op/scan/key_range_pruning.hpp"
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
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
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
  spread,   ///< Across workers, each worker holding some.
  ranged,   ///< Across workers, worker i holding the i-th range of a sort order.
  worker0,  ///< On worker 0; what other workers hold is not part of the result.
};

/// A join's Bloom filters are sized for its estimated build rows, within these bounds and
/// merged_bloom_keys()'s budget: the same size on every worker, since every worker plans the same
/// estimate and, with like GPUs and settings, the same budget. Where the budgets differ the sizes
/// do: workers that plan for themselves then fail the description check, and a worker that
/// follows a description builds worker 0's size, or refuses one that its own budget does not
/// hold. A budget under the smallest size merges no filters.
constexpr std::size_t min_bloom_keys = std::size_t{1} << 16;
constexpr std::size_t max_bloom_keys = std::size_t{1} << 30;
/// A hash join whose estimated build has fewer rows publishes no merged Bloom filters.
constexpr std::size_t min_merged_build_rows = std::size_t{1} << 14;
/// A join's build side is broadcast, and its probe side stays where it is, when the whole build
/// fits this budget on every GPU and sending it to every worker moves fewer bytes than hashing both
/// sides would.
constexpr std::uint64_t max_broadcast_build_bytes = std::uint64_t{1} << 30;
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

/// The key ranges, over the row groups of @p file that hold a non-NULL value of it, of the column
/// a scan of @p column_count columns reads as its column @p position named @p column, in file
/// order; nullopt when one of them has no exact min and max, or when the file's column under that
/// name is not the one the scan reads there as cuDF type @p type.
std::optional<std::vector<key_range>> row_group_key_ranges(
  cudf::io::parquet::FileMetaData const& file,
  std::string const& column,
  std::size_t position,
  std::size_t column_count,
  cudf::type_id type)
{
  if (file.row_groups.empty()) { return std::vector<key_range>{}; }
  auto const chunk = op::scan::key_column_chunk(file, column, position, column_count, type);
  if (!chunk) { return std::nullopt; }
  std::vector<key_range> ranges;
  ranges.reserve(file.row_groups.size());
  for (auto const& row_group : file.row_groups) {
    if (*chunk >= row_group.columns.size()) { return std::nullopt; }
    auto const& meta  = row_group.columns[*chunk].meta_data;
    auto const& stats = meta.statistics;
    if (row_group.num_rows == 0 || (stats.null_count && *stats.null_count == row_group.num_rows)) {
      continue;
    }
    if (stats.is_min_value_exact == false || stats.is_max_value_exact == false) {
      return std::nullopt;
    }
    auto const bounds = op::scan::chunk_bounds(file, row_group, *chunk);
    if (!bounds) { return std::nullopt; }
    ranges.emplace_back(bounds->low, bounds->high);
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

/// Join types that never emit a build row without a probe match, so a build seen by every worker
/// yields each output row on one worker only.
bool emits_build_rows_only_with_probe(duckdb::JoinType type)
{
  return type != duckdb::JoinType::RIGHT && type != duckdb::JoinType::OUTER &&
         type != duckdb::JoinType::RIGHT_SEMI && type != duckdb::JoinType::RIGHT_ANTI;
}

/// Join types that publish their dynamic filters before their probe side drains: a merge would
/// make that wait on every worker's build, so no worker merges them.
bool filter_cannot_wait_for_merge(duckdb::JoinType type)
{
  return type == duckdb::JoinType::RIGHT_SEMI || type == duckdb::JoinType::RIGHT_ANTI;
}

/// FNV-1a, 64 bits.
std::uint64_t fnv(std::string_view text, std::uint64_t hash = 14695981039346656037ULL)
{
  for (auto const c : text) {
    hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
  }
  return hash;
}

/// The operators of @p node's tree, in pre-order with their arity. A hash join adds what its
/// record depends on and no operator shows: its type, whether it publishes dynamic filters, and
/// how many keys it admitted, each of which takes a stream id in the walk.
void fingerprint_of(op::sirius_physical_operator const& node, std::string& shape)
{
  shape += op::SiriusPhysicalOperatorToString(node.type);
  if (node.type == T::HASH_JOIN) {
    auto const& join = node.Cast<op::sirius_physical_hash_join>();
    shape += std::format("/{}/{}/{}",
                         duckdb::JoinTypeToString(join.join_type),
                         join.publishes_dynamic_filters(),
                         join.dynamic_filter_plan().admitted_keys().size());
  }
  shape += "(";
  for (auto const& child : node.children) {
    fingerprint_of(*child, shape);
  }
  shape += ")";
}

/// The walk over a plan that describe_plan and instantiate_plan both make: the same nodes in the
/// same order. Describing, it records each decision and changes nothing. Instantiating, it takes
/// each decision from the description, in that order, and builds it into the plan.
struct rewriter {
  /// Describing: where the decisions go, and what they are taken from.
  plan_description* described = nullptr;
  std::size_t world           = 0;
  /// What a range-exchanged sort left at all input sees before its boundaries; 0 changes nothing.
  std::uint64_t sort_sample_bytes = 0;

  /// Instantiating: the decisions, and what this process builds them with.
  plan_description const* given = nullptr;
  std::shared_ptr<exchange::exchange_service> service;
  cucascade::memory::memory_space* gpu      = nullptr;
  std::uint64_t query                       = 0;
  exec::query_lifecycle_registry* lifecycle = nullptr;
  /// Reads a Parquet file's footer into the scan manager's cache; empty reads none.
  parquet_footer_reader prefetch;
  std::uint32_t next_stream{1};
  std::size_t next_exchange = 0;
  std::size_t next_join     = 0;
  std::size_t next_sort     = 0;

  /// Each CTE_SCAN's rows are where its CTE's materialization put them.
  std::map<op::sirius_physical_operator const*, placement> cte_scans;

  [[nodiscard]] bool describing() const noexcept { return described != nullptr; }

  exchange::stream_id stream() { return exchange::make_stream_id(query, next_stream++); }

  /// The next record of @p records; a description made for another plan has too few.
  template <class Record>
  Record const& take(std::vector<Record> const& records, std::size_t& next, char const* what)
  {
    if (next >= records.size()) {
      throw sirius::invalid_input_exception(
        "distributed execution: the plan's description has {} {} records, and this worker's "
        "plan needs more: it was made for another plan",
        records.size(),
        what);
    }
    return records[next++];
  }

  /// Reads the footers of the Parquet scan below @p probe, the probe side of an INNER hash join,
  /// on up to 16 threads. The scan manager keeps each parsed footer, so the scan's split tasks
  /// find it there instead of fetching and parsing it while the query runs: TPC-H Q5 at SF30000
  /// on one GB200 node took about 40 s with this read and 45 s without. Only a plain scan is
  /// read: no static filter, Hive partitions or field mapping.
  void prefetch_probe_scan_footers(op::sirius_physical_hash_join const& join,
                                   op::sirius_physical_operator const& probe) const
  {
    if (!prefetch || join.join_type != duckdb::JoinType::INNER) { return; }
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
    auto const& files  = info->resolved_file_paths;
    auto const started = std::chrono::steady_clock::now();
    std::atomic<std::size_t> next{0};
    auto const read = [&] {
      for (auto i = next++; i < files.size(); i = next++) {
        try {
          auto const planned = info->s3_configs.find(files[i]);
          std::ignore =
            prefetch(files[i], planned == info->s3_configs.end() ? nullptr : &planned->second);
        } catch (...) {
          // The scan reads this footer again and reports what is wrong with the file.
        }
      }
    };
    {
      std::vector<std::jthread> readers(std::min<std::size_t>(16, files.size()));
      for (auto& reader : readers) {
        reader = std::jthread(read);
      }
    }
    // Operators have no ids yet.
    SIRIUS_LOG_INFO(
      "[footer prefetch] read the footers of {} files of a join's probe scan in {} ms",
      files.size(),
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                            started)
        .count());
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

  /// An exchange above what is in @p slot. Describing, records @p spec. Instantiating, puts
  /// EXCHANGE_SOURCE → EXCHANGE_SINK there, as the description has it, and returns the sink.
  op::sirius_physical_exchange_sink* insert(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                                            exchange_spec spec,
                                            bool ordered)
  {
    // Refused before any worker runs: the wire would refuse the first batch. Grouped STDDEV_SAMP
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
    // An ordered source releases each sender's batches by the numbers its sink gives them.
    spec.ordered = ordered;
    if (describing()) {
      described->exchanges.push_back({std::move(spec), ordered});
      return nullptr;
    }
    auto const& decided = take(given->exchanges, next_exchange, "exchange");
    // What this worker's own plan asks for here is only compared: the description decides.
    if (!(decided.spec == spec) || decided.ordered != ordered) {
      throw sirius::invalid_input_exception(
        "distributed execution: exchange {} of the plan's description is not the one this "
        "worker's plan has at that place: it was made for another plan",
        next_exchange - 1);
    }
    auto child       = std::move(slot);
    auto const id    = stream();
    auto const types = child->types;
    auto const rows  = child->estimated_cardinality;
    std::set<exchange::worker_t> senders;
    if (decided.spec.routing != exchange_spec::mode::gather ||
        service->worker() == decided.spec.target) {
      for (exchange::worker_t r = 0; r < service->world_size(); ++r) {
        senders.insert(r);
      }
    }
    // The source can replay an early batch or empty EOS in its constructor.
    // Bind both ends to the plan before constructing either operator.
    auto const target = decided.spec.routing == exchange_spec::mode::gather
                          ? std::optional{decided.spec.target}
                          : std::nullopt;
    auto const& physical =
      child->has_physical_overrides() ? child->get_physical_types() : physical_types_of(types);
    service->declare_stream(id,
                            exchange::describe_stream(service->world_size(),
                                                      physical,
                                                      types,
                                                      child->get_alternate_physical_types(),
                                                      target,
                                                      decided.ordered));
    auto sink =
      duckdb::make_uniq<op::sirius_physical_exchange_sink>(types, rows, service, id, decided.spec);
    auto source = duckdb::make_uniq<op::sirius_physical_exchange_source>(
      types, rows, service, id, std::move(senders), decided.ordered);
    source->set_query_lifecycle(*lifecycle);
    source->set_memory_space(*gpu);
    if (child->has_physical_overrides()) {
      sink->set_physical_types(child->get_physical_types());
      source->set_physical_types(child->get_physical_types());
    }
    if (!child->get_alternate_physical_types().empty()) {
      sink->set_alternate_physical_types(child->get_alternate_physical_types());
      source->set_alternate_physical_types(child->get_alternate_physical_types());
    }
    auto* sink_ptr = sink.get();
    sink->children.push_back(std::move(child));
    source->children.push_back(std::move(sink));
    slot = std::move(source);
    return sink_ptr;
  }

  /// A hash exchange on @p partition's keys, between it and its input. An input on worker 0 alone
  /// (a gathered aggregate) is spread from there; the other workers' copies of it hold no rows.
  placement hash_below(op::sirius_physical_operator& partition_node,
                       bool null_keys_to_every_worker = false)
  {
    auto& partition = expect(partition_node, T::PARTITION).Cast<op::sirius_physical_partition>();
    visit(partition.children[0]);
    exchange_spec spec;
    spec.key_columns               = partition.partition_keys();
    spec.key_cast_types            = partition.specification().key_cast_types;
    spec.null_keys_to_every_worker = null_keys_to_every_worker;
    insert(partition.children[0], std::move(spec), false);
    return placement::spread;
  }

  /// What a hash join does, from the estimates of its two inputs: the one decision of the walk
  /// that the plan's shape alone does not give.
  plan_description::join decide(op::sirius_physical_hash_join const& join,
                                op::sirius_physical_operator const& probe_input,
                                op::sirius_physical_operator const& build_input) const
  {
    plan_description::join decided;
    auto const bbytes = estimated_bytes(build_input);
    decided.broadcast =
      emits_build_rows_only_with_probe(join.join_type) && bbytes <= max_broadcast_build_bytes &&
      bbytes <= estimated_bytes(probe_input) / std::max<std::uint64_t>(world - 1, 1);
    if (decided.broadcast || !join.publishes_dynamic_filters()) { return decided; }
    auto const build_rows = join.children[1]->estimated_cardinality;
    if (build_rows < min_merged_build_rows || filter_cannot_wait_for_merge(join.join_type)) {
      decided.filters = plan_description::join::filter_publication::cancelled;
      return decided;
    }
    auto const keys       = join.dynamic_filter_plan().admitted_keys().size();
    auto const bloom_keys = merged_bloom_keys(
      build_rows, join.dynamic_filter_plan().max_bloom_bytes_per_gpu(), world, keys);
    // The filter is optional, so it does not take more than the budget. A worker with another
    // budget may decide otherwise: the descriptions then differ, and where the workers compare
    // them the query fails on every worker.
    if (!bloom_keys) {
      decided.filters = plan_description::join::filter_publication::cancelled;
      return decided;
    }
    decided.filters        = plan_description::join::filter_publication::merged;
    decided.bloom_keys     = *bloom_keys;
    decided.filter_streams = keys;
    return decided;
  }

  /// After hash exchanges a worker's build holds only its share of the keys: a filter from it
  /// alone would drop rows other workers' builds match, so every worker's Bloom is merged. A
  /// record that no worker decides for this join (see decide) is refused.
  void merge_filters_across_workers(op::sirius_physical_hash_join& join,
                                    plan_description::join const& decided)
  {
    using publication    = plan_description::join::filter_publication;
    auto const publishes = join.publishes_dynamic_filters();
    if (decided.filters == publication::none) {
      if (publishes) {
        throw sirius::invalid_input_exception(
          "distributed execution: the plan's description neither merges nor cancels the dynamic "
          "filters of a {} join whose build is not broadcast: it was made for another plan",
          duckdb::JoinTypeToString(join.join_type));
      }
      return;
    }
    if (decided.filters == publication::cancelled) {
      join.cancel_dynamic_filter_publication();
      return;
    }
    if (!publishes || filter_cannot_wait_for_merge(join.join_type)) {
      throw sirius::invalid_input_exception(
        "distributed execution: the plan's description merges the dynamic filters of a {} join, "
        "which {}: it was made for another plan",
        duckdb::JoinTypeToString(join.join_type),
        publishes ? "cannot wait for a merge" : "publishes none");
    }
    if (decided.bloom_keys < min_bloom_keys || decided.bloom_keys > max_bloom_keys) {
      throw sirius::invalid_input_exception(
        "distributed execution: the plan's description sizes a join's merged Bloom filters for "
        "{} keys, and no worker sizes them outside {} to {}",
        decided.bloom_keys,
        min_bloom_keys,
        max_bloom_keys);
    }
    auto const keys = join.dynamic_filter_plan().admitted_keys().size();
    if (keys != decided.filter_streams) {
      throw sirius::invalid_input_exception(
        "distributed execution: the plan's description merges {} filter keys of a join that "
        "admits {} on this worker: it was made for another plan",
        decided.filter_streams,
        keys);
    }
    // Worker 0 sized the filters from its own budget. This worker holds that size, or it
    // refuses the description: it does not build another size.
    auto const budget = join.dynamic_filter_plan().max_bloom_bytes_per_gpu();
    auto const holds  = merged_bloom_keys(max_bloom_keys, budget, service->world_size(), keys);
    if (!holds || decided.bloom_keys > *holds) {
      throw sirius::invalid_input_exception(
        "distributed execution: the plan's description sizes a join's merged Bloom filters for "
        "{} keys, and this worker's Bloom budget of {} bytes holds {}: its scan_task_batch_size "
        "is smaller than that of the worker that made the plan",
        decided.bloom_keys,
        budget,
        holds.value_or(0));
    }
    // One stream per admitted key: key k merges on first + k. The keys are fixed while planning,
    // so every worker reserves the same streams.
    auto const first = exchange::make_stream_id(query, next_stream);
    for (std::size_t k = 0; k < keys; ++k) {
      service->declare_stream(
        first + k,
        exchange::describe_stream(service->world_size(),
                                  std::array{cudf::data_type{cudf::type_id::UINT32}}));
    }
    next_stream += static_cast<std::uint32_t>(keys);
    install_filter_merge(join,
                         std::make_shared<op::bloom_all_gather_merge>(service, first, keys, *gpu),
                         decided.bloom_keys);
  }

  placement visit(duckdb::unique_ptr<op::sirius_physical_operator>& slot)
  {
    auto& node = *slot;
    switch (node.type) {
      case T::GPU_SCAN: return placement::spread;
      case T::FILTER:
      case T::PROJECTION:
      // A join-edge dynamic filter: its filter holds every worker's keys (see HASH_JOIN).
      case T::DYNAMIC_FILTER:
      // A partial aggregate keeps its input's placement; its merge above decides the exchange.
      case T::HASH_GROUP_BY:
      // COPY ... (FORMAT sirius_discard): each worker drops the rows it holds and counts them; the
      // SUM above the sink gathers the counts.
      case T::DISCARD_SINK: return visit(node.children[0]);

      case T::HASH_JOIN: {
        // Both sides are CONCAT → PARTITION → input.
        auto& join  = node.Cast<op::sirius_physical_hash_join>();
        auto& probe = expect(*expect(*node.children[0], T::CONCAT).children[0], T::PARTITION);
        auto& build = expect(*expect(*node.children[1], T::CONCAT).children[0], T::PARTITION);
        if (describing()) {
          described->joins.push_back(decide(join, *probe.children[0], *build.children[0]));
        }
        auto const decided =
          describing() ? described->joins.back() : take(given->joins, next_join, "join");
        // No worker decides this (see decide): every worker would emit the unmatched build rows.
        if (decided.broadcast && !emits_build_rows_only_with_probe(join.join_type)) {
          throw sirius::invalid_input_exception(
            "distributed execution: the plan's description broadcasts the build of a {} join, "
            "which emits unmatched build rows: it was made for another plan",
            duckdb::JoinTypeToString(join.join_type));
        }
        // A BUILD_FILTER (right semi and anti joins only, which publish nothing distributed)
        // would publish this worker's keys alone, before the exchange: it goes.
        auto* build_input = &build.children[0];
        if ((*build_input)->type == T::BUILD_FILTER) {
          if (describing()) {
            build_input = &(*build_input)->children[0];
          } else {
            auto input        = std::move(build.children[0]->children[0]);
            build.children[0] = std::move(input);
          }
        }
        if (decided.broadcast) {
          // Every worker gets the whole build and keeps its probe rows. Its build being whole, its
          // Bloom filters hold every key, as on one GPU: nothing to merge.
          auto const probe_rows = visit(probe.children[0]);
          visit(*build_input);
          insert(*build_input, exchange_spec{.routing = exchange_spec::mode::broadcast}, false);
          return probe_rows == placement::worker0 ? placement::worker0 : placement::spread;
        }
        if (!describing()) {
          merge_filters_across_workers(join, decided);
          prefetch_probe_scan_footers(join, probe);
        }
        // Each side's rows meet their matches once both are exchanged on the join keys. A MARK
        // join's NULL build keys match nothing yet turn a missed probe row's mark NULL, so every
        // worker needs them; its sink also sends every worker one build row, so that a NULL probe
        // key's mark is NULL on any worker once the build has rows.
        hash_below(probe);
        // The partition's input is the BUILD_FILTER's while describing, which does not remove it.
        visit(*build_input);
        exchange_spec spec;
        auto& partition                = build.Cast<op::sirius_physical_partition>();
        spec.key_columns               = partition.partition_keys();
        spec.key_cast_types            = partition.specification().key_cast_types;
        spec.null_keys_to_every_worker = join.join_type == duckdb::JoinType::MARK;
        insert(*build_input, std::move(spec), false);
        return placement::spread;
      }

      // A literal table (VALUES, or a count DuckDB took from Parquet metadata): every worker
      // planned the same rows, so worker 0 keeps them and the other workers emit none.
      case T::GPU_VALUES: {
        if (!describing() && service->worker() != 0) {
          auto none = duckdb::make_uniq<op::sirius_physical_gpu_values>(
            node.types, node.estimated_cardinality, /*produce_single_row=*/false);
          if (node.has_physical_overrides()) {
            none->set_physical_types(node.get_physical_types());
          }
          slot = std::move(none);
        }
        return placement::worker0;
      }

      case T::NESTED_LOOP_JOIN: {
        // NESTED_LOOP_JOIN → CONCAT → PARTITION → input, probe then build. Every worker keeps its
        // probe rows and gets the whole build side, so each pair meets once; an unmatched build
        // row would be emitted by every worker, so no join type that emits those.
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
        return probe_rows == placement::worker0 ? placement::worker0 : placement::spread;
      }

      case T::DENSE_COUNT_JOIN: {
        // DENSE_COUNT_JOIN → PARTITION → input, both sides: exchanged on the join key, a worker
        // counts the preserved keys it holds, every match of which is on it too.
        for (auto& side : node.children) {
          hash_below(*side);
        }
        return placement::spread;
      }

      case T::CTE: {
        // CTE → (materialization, consumer): each worker materializes its share, and the CTE_SCANs
        // under the consumer read it where it is.
        auto const materialized = visit(node.children[0]);
        for (auto const& scan : node.Cast<op::sirius_physical_cte>().cte_scans) {
          cte_scans[&scan.get()] = materialized;
        }
        return visit(node.children[1]);
      }

      case T::CTE_SCAN: return cte_scans.at(&node);

      case T::MERGE_GROUP_BY: {
        // MERGE_GROUP_BY → PARTITION → HASH_GROUP_BY: partial results meet by group key.
        auto& partition = *node.children[0];
        auto& grouped   = expect(*partition.children[0], T::HASH_GROUP_BY)
                          .Cast<op::sirius_physical_grouped_aggregate>();
        if (grouped.has_count_distinct) {
          // Partial distinct sets are LIST columns, which the exchange does not carry: the input
          // rows meet by group key instead, and each worker's partials hold whole groups.
          if (grouped.has_grouping_sets()) {
            throw sirius::not_implemented_exception(
              "distributed execution: COUNT(DISTINCT) with grouping sets");
          }
          visit(grouped.children[0]);
          exchange_spec spec;
          spec.key_columns = grouped.group_idx;
          insert(grouped.children[0], std::move(spec), false);
          return placement::spread;
        }
        return hash_below(partition);
      }

      case T::MERGE_AGGREGATE: {
        // MERGE_AGGREGATE → UNGROUPED_AGGREGATE: partial results gathered to worker 0.
        auto& partial = expect(*node.children[0], T::UNGROUPED_AGGREGATE);
        if (visit(partial.children[0]) == placement::worker0) { return placement::worker0; }
        insert(node.children[0], exchange_spec{.routing = exchange_spec::mode::gather}, false);
        return placement::worker0;
      }

      case T::MERGE_TOP_N: {
        // MERGE_TOP_N → TOP_N: each worker's top rows gathered to worker 0, whose merge keeps the
        // overall top. A row outside its worker's top N is outside the overall top N too.
        auto& partial = expect(*node.children[0], T::TOP_N);
        if (visit(partial.children[0]) == placement::worker0) { return placement::worker0; }
        insert(node.children[0], exchange_spec{.routing = exchange_spec::mode::gather}, false);
        return placement::worker0;
      }

      case T::MERGE_SORT: {
        // MERGE_SORT → SORT_PARTITION → SORT_SAMPLE → SORT_KEY_SAMPLE → ORDER_BY → input: rows
        // range-exchanged after the sample, on boundaries every worker's sample agrees on.
        auto& partition = expect(*node.children[0], T::SORT_PARTITION);
        auto& sample =
          expect(*partition.children[0], T::SORT_SAMPLE).Cast<op::sirius_physical_sort_sample>();
        auto& key_sample = expect(*sample.children[0], T::SORT_KEY_SAMPLE);
        auto& order      = expect(*key_sample.children[0], T::ORDER_BY);
        // The range exchange routes on every sort key, so rows tied on a shorter boundary prefix
        // could reach different workers.
        if (sample.boundary_key_count() != sample.orders.size()) {
          throw sirius::not_implemented_exception(
            "distributed execution: sort ranges cut on a key prefix");
        }
        if (visit(order.children[0]) == placement::worker0) { return placement::worker0; }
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
        auto* sink = insert(partition.children[0], std::move(spec), false);
        if (describing()) {
          described->sorts.push_back(
            {sample.sort_sample_bytes() != 0 ? sample.sort_sample_bytes() : sort_sample_bytes});
          return placement::ranged;
        }
        // The workers weight their samples by this size, so the description's replaces the one
        // this worker planned.
        sample.set_sort_sample_bytes(take(given->sorts, next_sort, "sort").sample_bytes);
        // The sample, now below the sink, takes its boundaries from every worker's sample.
        install_sort_boundaries(sample, *sink, service, stream(), *gpu);
        sample.set_query_lifecycle(*lifecycle);
        // A worker that has its boundaries sends at once, to workers that may not have theirs yet:
        // SORT_PARTITION gets those rows only once this worker's layout is ready, the flag it
        // checks a batch against.
        expect(*partition.children[0], T::EXCHANGE_SOURCE)
          .Cast<op::sirius_physical_exchange_source>()
          .hold_until([layout = sample.range_layout()] { return layout->ready(); });
        return placement::ranged;
      }

      default:
        throw sirius::not_implemented_exception("distributed execution does not support {}",
                                                op::SiriusPhysicalOperatorToString(node.type));
    }
  }

  /// The whole plan: the walk, then a gather to worker 0 unless the result already is there.
  void rewrite(duckdb::unique_ptr<op::sirius_physical_operator>& plan)
  {
    auto const where = visit(plan);
    if (where != placement::worker0) {
      insert(plan,
             exchange_spec{.routing = exchange_spec::mode::gather},
             /*ordered=*/where == placement::ranged);
    }
  }
};

}  // namespace

bool require_same_description(plan_description const& description,
                              exchange::exchange_service& service,
                              cucascade::memory::memory_space& gpu,
                              std::uint64_t query,
                              bool complete_groups)
{
  std::array<std::int64_t, 2> const mine_values{static_cast<std::int64_t>(fnv(encode(description))),
                                                complete_groups ? 1 : 0};
  auto const stream = gpu.acquire_stream();
  auto column       = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                          mine_values.size(),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          gpu.get_default_allocator());
  RMM_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().data<std::int64_t>(),
                               mine_values.data(),
                               sizeof(mine_values),
                               cudaMemcpyHostToDevice,
                               stream.get()));
  // The exchange sends from its own stream.
  stream.sync();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  auto mine = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                      gpu,
                                      stream,
                                      telemetry::batch_telemetry_info{});
  // The query's last stream id: the rewrite numbers its exchanges up from 1.
  auto const id =
    exchange::make_stream_id(query, (std::uint64_t{1} << exchange::query_stream_bits) - 1);
  service.declare_stream(
    id,
    exchange::describe_stream(service.world_size(),
                              std::array{cudf::data_type{cudf::type_id::INT64}}));
  auto const all = exchange::all_gather(service, id, mine, gpu, stream.get());
  // Validate every payload before queuing copies. Keep the read locks until the copies finish.
  std::vector<cucascade::read_only_data_batch> held;
  std::vector<std::int64_t const*> payloads;
  held.reserve(all.size());
  payloads.reserve(all.size());
  for (exchange::worker_t worker = 0; worker < all.size(); ++worker) {
    auto const view = all[worker]
                        ? get_cudf_table_view(held.emplace_back(all[worker]->to_read_only()))
                        : cudf::table_view{};
    if (view.num_columns() != 1 || view.num_rows() != 2 ||
        view.column(0).type().id() != cudf::type_id::INT64 || view.column(0).has_nulls() ||
        !view.column(0).head()) {
      throw sirius::invalid_input_exception(
        "distributed execution: incompatible plan description payload from worker {}: "
        "expected one INT64 column with two non-null rows (description hash and HAVING flag)",
        worker);
    }
    payloads.push_back(view.column(0).data<std::int64_t>());
  }
  std::vector<std::array<std::int64_t, 2>> theirs(all.size());
  auto copy_status = cudaSuccess;
  for (std::size_t worker = 0; worker < all.size() && copy_status == cudaSuccess; ++worker) {
    copy_status = cudaMemcpyAsync(theirs[worker].data(),
                                  payloads[worker],
                                  sizeof(mine_values),
                                  cudaMemcpyDeviceToHost,
                                  stream.get());
  }
  stream.sync();
  RMM_CUDA_TRY(copy_status);
  bool every = true;
  for (exchange::worker_t worker = 0; worker < all.size(); ++worker) {
    if (theirs[worker][0] != mine_values[0]) {
      throw sirius::invalid_input_exception(
        "distributed execution: worker {} planned this query differently from worker {}",
        worker,
        service.worker());
    }
    every = every && theirs[worker][1] != 0;
  }
  if (complete_groups && !every) {
    SIRIUS_LOG_WARN(
      "[complete-group HAVING] not applied: enable_complete_group_having is off on another worker");
  }
  return every;
}

namespace {

/// Gives the partial aggregates of a plan that has its exchanges the HAVING above their merge
/// (see complete_group_having). Unlike the walk, it talks to the other workers: each sends the
/// key ranges of its files, so every worker runs it, once the plan is built.
struct complete_group_pass {
  parquet_footer_reader footers;
  transparent::footer_read_limits limits;
  complete_group_guards guards;
  exchange::exchange_service* service  = nullptr;
  cucascade::memory::memory_space* gpu = nullptr;
  std::uint64_t query                  = 0;
  /// Down from the stream id below the one the descriptions are compared on: the walk numbers its
  /// streams up from 1, and every worker meets the plan's HAVINGs in one order.
  std::uint64_t next_stream = (std::uint64_t{1} << exchange::query_stream_bits) - 2;

  exchange::stream_id stream() { return exchange::make_stream_id(query, next_stream--); }

  void visit(op::sirius_physical_operator const& node)
  {
    for (auto const& child : node.children) {
      visit(*child);
    }
    if (node.type == T::FILTER && node.children[0]->type == T::MERGE_GROUP_BY) {
      push_having_to_partials(node.Cast<op::sirius_physical_filter>(), *node.children[0]);
    }
  }

  /// What one worker found alone for a HAVING: the group key it would prove whole, and where it
  /// is read from.
  struct candidate {
    op::sirius_physical_grouped_aggregate* grouped      = nullptr;
    cudf::size_type key                                 = 0;
    sirius::type_id type                                = sirius::type_id::INVALID;
    op::scan::parquet_ingestible_table_info const* scan = nullptr;
    std::string column;
    std::size_t position     = 0;  ///< The key's place among the scan's columns
    std::size_t column_count = 0;  ///< How many columns the scan has
  };

  /// Gives the partial aggregate under @p merge the HAVING @p having above it, when the
  /// condition of complete_group_having holds on every worker for one of its group keys.
  void push_having_to_partials(op::sirius_physical_filter const& having,
                               op::sirius_physical_operator const& merge)
  {
    // Every worker gathers once for each HAVING above a merge, whatever it found alone: its own
    // GPU pins and its own share of the files can make it judge a key unlike the others, and a
    // worker that skipped the gather would leave the others waiting in it.
    auto const local  = candidate_of(having, merge);
    auto const bounds = row_group_bounds(local ? &*local : nullptr, having.expression->to_string());
    if (!bounds) { return; }
    auto filter              = std::make_shared<op::complete_group_having>();
    filter->predicate        = sirius::ast::clone(*having.expression);
    filter->key              = local->key;
    filter->row_group_bounds = device_column(
      *bounds,
      local->type == sirius::type_id::BIGINT ? cudf::type_id::INT64 : cudf::type_id::INT32);
    local->grouped->complete_groups = std::move(filter);
  }

  /// The group key of the partial under @p merge that this worker could prove whole for
  /// @p having, from its own plan alone; nullopt when it has none.
  static std::optional<candidate> candidate_of(op::sirius_physical_filter const& having,
                                               op::sirius_physical_operator const& merge)
  {
    auto const skip = [](std::string_view why) -> std::optional<candidate> {
      SIRIUS_LOG_INFO("[complete-group HAVING] not applied: {}", why);
      return std::nullopt;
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
    // The partial carries the FIRST values after the other aggregates, which the merge's output
    // may have before them.
    if (!grouped.partial_layout().matches_output(grouped.aggregate_slots)) {
      return skip("partial and merged column orders differ");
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
      // Legacy virtual columns such as file_row_number use ordinary schema positions.
      // A stored column can even have the same name and position as the generated one.
      if (column.IsRowIdColumn() || column.IsVirtualColumn() || column.HasChildren() ||
          column.GetPrimaryIndex() >= info->names.size() ||
          std::ranges::any_of(info->virtual_columns, [&](auto const& v) {
            return v.column_id == column.GetPrimaryIndex();
          })) {
        skip("group key not a stored column");
        continue;
      }
      return candidate{.grouped      = &grouped,
                       .key          = static_cast<cudf::size_type>(k),
                       .type         = type,
                       .scan         = info,
                       .column       = info->names[column.GetPrimaryIndex()],
                       .position     = static_cast<std::size_t>(column.GetPrimaryIndex()),
                       .column_count = info->names.size()};
    }
    return skip("no integer group key");
  }

  // Preflight each worker's scan. An open can probe even when metadata_store::has_path is true:
  // the entry is not a validated cache hit. Charge every attempted open against its own cap.
  bool within_footer_budget(std::vector<std::string> const& files) const
  {
    auto remaining = limits;
    for (auto const& path : files) {
      auto& cap = transparent::is_remote_file(path) ? remaining.remote : remaining.local;
      if (cap == 0) { return false; }
      if (cap > 0) { --cap; }
    }
    return true;
  }

  std::optional<std::vector<std::vector<key_range>>> read_local_ranges(candidate const& local)
  {
    auto const& files = local.scan->resolved_file_paths;
    if (!within_footer_budget(files) || (guards.pinned && guards.pinned(files))) {
      return std::nullopt;
    }
    auto const type =
      local.type == sirius::type_id::BIGINT ? cudf::type_id::INT64 : cudf::type_id::INT32;
    std::vector<std::vector<key_range>> ranges(files.size());
    std::set<key_range> hulls;
    std::mutex work;
    std::size_t next = 0;
    bool failed      = false;
    auto const read  = [&] {
      try {
        for (;;) {
          std::size_t i;
          {
            std::lock_guard lock{work};
            if (failed || next == files.size()) { return; }
            if (guards.interrupted && guards.interrupted()) {
              failed = true;
              return;
            }
            i = next++;
          }
          auto const planned = local.scan->s3_configs.find(files[i]);
          auto const file =
            footers(files[i], planned == local.scan->s3_configs.end() ? nullptr : &planned->second);
          auto keys = file ? row_group_key_ranges(
                               *file, local.column, local.position, local.column_count, type)
                            : std::nullopt;
          if (!keys || !meet_at_most_at_ends(*keys)) {
            std::lock_guard lock{work};
            failed = true;
            return;
          }
          if (keys->empty()) { continue; }
          auto const hull = key_range{keys->front().first, keys->back().second};
          std::lock_guard lock{work};
          if (failed) { return; }
          // The sorted hulls already meet only at their ends, so only the two neighbors matter.
          auto const after = hulls.lower_bound(hull);
          if ((after != hulls.end() && hull.second > after->first) ||
              (after != hulls.begin() && std::prev(after)->second > hull.first)) {
            failed = true;
            return;
          }
          hulls.insert(after, hull);
          ranges[i] = std::move(*keys);
        }
      } catch (...) {
        std::lock_guard lock{work};
        failed = true;
      }
    };
    {
      std::vector<std::jthread> readers(std::min<std::size_t>(16, files.size()));
      for (auto& reader : readers) {
        reader = std::jthread(read);
      }
    }
    if (failed) { return std::nullopt; }
    return ranges;
  }

  /// The sorted mins and maxes of the key of @p local over the row groups of its scan, when every
  /// worker chose the same key and on every worker the row groups of every file of the scan meet
  /// at most at the ends of their key ranges. Every worker calls it once per HAVING, @p local null
  /// on a worker that found no key alone.
  std::optional<std::vector<std::int64_t>> row_group_bounds(candidate const* local,
                                                            std::string const& having)
  {
    auto const began = std::chrono::steady_clock::now();
    // The plan descriptions leave out expressions, so the key a worker sends carries its bound
    // HAVING too: workers whose HAVINGs differ, as a constant folded per worker can make them,
    // send different keys and prove nothing.
    std::int64_t const chosen =
      local == nullptr
        ? -1
        : static_cast<std::int64_t>(
            (std::hash<std::string>{}(having) << 16 | static_cast<std::size_t>(local->key)) &
            static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()));
    // A row: the key the worker chose (-1 for none), a file's position in the agreed file list,
    // and that file's lowest and highest key. {key, 0, 1, 0} says a file proved nothing.
    std::vector<std::array<std::int64_t, 4>> mine;
    std::vector<std::int64_t> bounds;
    if (local == nullptr) {
      mine = {{-1, 0, 1, 0}};
    } else if (auto const ranges = read_local_ranges(*local)) {
      // Every worker agreed on the file list before this pass. Deduplicate the footer of a
      // split file by its position in that list. A repeated path is another input whose range
      // must still participate in the overlap check. An unsharded scan has the full list.
      auto const& indices = local->scan->distributed_file_indices;
      for (std::size_t i = 0; i < ranges->size(); ++i) {
        auto const& keys = (*ranges)[i];
        if (keys.empty()) { continue; }
        mine.push_back({chosen,
                        static_cast<std::int64_t>(indices.empty() ? i : indices[i]),
                        keys.front().first,
                        keys.back().second});
        for (auto const& [lo, hi] : keys) {
          bounds.push_back(lo);
          bounds.push_back(hi);
        }
      }
    } else {
      mine = {{chosen, 0, 1, 0}};
    }
    auto files_ranges = gather_rows(mine);
    bool proven       = std::ranges::none_of(files_ranges, [&](auto const& row) {
      return row[0] < 0 || row[0] != files_ranges.front()[0] || row[2] > row[3];
    });
    std::sort(files_ranges.begin(), files_ranges.end());
    files_ranges.erase(std::unique(files_ranges.begin(), files_ranges.end()), files_ranges.end());
    std::vector<key_range> hulls;
    for (auto const& row : files_ranges) {
      hulls.emplace_back(row[2], row[3]);
    }
    proven = proven && meet_at_most_at_ends(hulls);
    if (local == nullptr) { return std::nullopt; }
    std::sort(bounds.begin(), bounds.end());
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
    SIRIUS_LOG_INFO(
      "[complete-group HAVING] {}: {} over {} files of {} workers, {} row-group bounds here, {} ms",
      local->column,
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

  /// Every worker's @p rows, in worker order.
  std::vector<std::array<std::int64_t, 4>> gather_rows(
    std::vector<std::array<std::int64_t, 4>> const& rows)
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (std::size_t c = 0; c < 4; ++c) {
      std::vector<std::int64_t> values;
      values.reserve(rows.size());
      for (auto const& row : rows) {
        values.push_back(row[c]);
      }
      columns.push_back(device_column(values, cudf::type_id::INT64));
    }
    auto mine     = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                        *gpu,
                                        cudf::get_default_stream(),
                                        telemetry::batch_telemetry_info{});
    auto const id = stream();
    service->declare_stream(id,
                            exchange::describe_stream(service->world_size(),
                                                      std::vector<cudf::data_type>(
                                                        4, cudf::data_type{cudf::type_id::INT64})));
    auto const all = exchange::all_gather(*service, id, mine, *gpu, cudf::get_default_stream());
    std::vector<std::array<std::int64_t, 4>> out;
    for (auto const& theirs : all) {
      if (!theirs) { continue; }
      auto ro         = theirs->to_read_only();
      auto const view = get_cudf_table_view(ro);
      auto const n    = static_cast<std::size_t>(view.num_rows());
      std::vector<std::int64_t> values(4 * n);
      for (cudf::size_type c = 0; c < 4 && n != 0; ++c) {
        RMM_CUDA_TRY(cudaMemcpy(values.data() + c * n,
                                view.column(c).data<std::int64_t>(),
                                n * sizeof(std::int64_t),
                                cudaMemcpyDeviceToHost));
      }
      for (std::size_t i = 0; i < n; ++i) {
        out.push_back({values[i], values[n + i], values[2 * n + i], values[3 * n + i]});
      }
    }
    return out;
  }

  std::unique_ptr<cudf::column> device_column(std::vector<std::int64_t> const& values,
                                              cudf::type_id type) const
  {
    auto const stream = gpu->acquire_stream();
    auto const n      = static_cast<cudf::size_type>(values.size());
    auto column       = cudf::make_numeric_column(cudf::data_type{type},
                                            n,
                                            cudf::mask_state::UNALLOCATED,
                                            stream,
                                            gpu->get_default_allocator());
    // The bounds are published as a bare column with no event for nonblocking consumers to wait
    // on. Finish the upload here, while the host buffer is also still alive.
    auto const upload = [&](auto const& buffer) {
      if (!buffer.empty()) {
        RMM_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().head(),
                                     buffer.data(),
                                     buffer.size() * sizeof(buffer[0]),
                                     cudaMemcpyHostToDevice,
                                     stream.get()));
      }
      stream.sync();
    };
    if (type == cudf::type_id::INT64) {
      upload(values);
    } else {
      upload(std::vector<std::int32_t>(values.begin(), values.end()));
    }
    return column;
  }
};

}  // namespace

namespace {

/// The first number of a description's bytes: their layout. Another layout is refused.
constexpr std::uint64_t description_layout = 2;

/// Reads what encode wrote: numbers of 8 bytes, lowest first.
struct description_reader {
  std::string_view bytes;
  std::size_t at = 0;

  std::uint64_t number()
  {
    if (bytes.size() - at < 8) {
      throw sirius::invalid_input_exception(
        "distributed execution: a plan description of {} bytes is cut short", bytes.size());
    }
    std::uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 8) {
      value |= std::uint64_t{static_cast<unsigned char>(bytes[at++])} << shift;
    }
    return value;
  }

  /// A count of records that each take at least @p least bytes: one that the bytes left cannot
  /// hold is refused before anything is reserved for it.
  std::size_t count(std::size_t least)
  {
    auto const records = number();
    if (records > (bytes.size() - at) / least) {
      throw sirius::invalid_input_exception(
        "distributed execution: a plan description of {} bytes names {} records",
        bytes.size(),
        records);
    }
    return static_cast<std::size_t>(records);
  }

  std::string text()
  {
    auto const size = count(1);
    auto value      = std::string{bytes.substr(at, size)};
    at += size;
    return value;
  }

  template <class Value, class Convert>
  std::vector<Value> list(Convert&& convert)
  {
    std::vector<Value> values(count(8));
    for (auto& value : values) {
      value = convert(number());
    }
    return values;
  }
};

/// @p value as an @p Enum whose largest value is @p last; one that encode cannot have written is
/// refused.
template <class Enum>
Enum enum_of(std::uint64_t value, Enum last)
{
  if (value > static_cast<std::uint64_t>(last)) {
    throw sirius::invalid_input_exception(
      "distributed execution: a plan description holds {} where the largest value is {}",
      value,
      static_cast<std::uint64_t>(last));
  }
  return static_cast<Enum>(value);
}

}  // namespace

std::string encode(plan_description const& description)
{
  std::string bytes;
  auto const number = [&](std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
      bytes.push_back(static_cast<char>(value >> shift));
    }
  };
  number(description_layout);
  number(description.fingerprint);
  number(description.exchanges.size());
  for (auto const& [spec, ordered] : description.exchanges) {
    number(static_cast<std::uint64_t>(spec.routing));
    number(spec.key_columns.size());
    for (auto const key : spec.key_columns) {
      number(static_cast<std::uint64_t>(static_cast<std::int64_t>(key)));
    }
    number(spec.key_cast_types.size());
    for (auto const& type : spec.key_cast_types) {
      number((static_cast<std::uint64_t>(type.id()) << 32) |
             static_cast<std::uint32_t>(type.scale()));
    }
    number(spec.hash_seed);
    number(spec.null_keys_to_every_worker);
    number(spec.column_order.size());
    for (auto const order : spec.column_order) {
      number(static_cast<std::uint64_t>(order));
    }
    number(spec.null_precedence.size());
    for (auto const order : spec.null_precedence) {
      number(static_cast<std::uint64_t>(order));
    }
    number(spec.target);
    number(ordered);
  }
  number(description.joins.size());
  for (auto const& join : description.joins) {
    number(join.broadcast);
    number(static_cast<std::uint64_t>(join.filters));
    number(join.bloom_keys);
    number(join.filter_streams);
  }
  number(description.sorts.size());
  for (auto const& sort : description.sorts) {
    number(sort.sample_bytes);
  }
  number(description.scans.size());
  for (auto const& scan : description.scans) {
    number(scan.files.size());
    for (auto const& file : scan.files) {
      number(file.size());
      bytes += file;
    }
    number(scan.bytes.size());
    for (auto const size : scan.bytes) {
      number(size);
    }
    number(scan.shards.size());
    for (auto const& shard : scan.shards) {
      number(shard.size());
      for (auto const& split : shard) {
        number(split.file);
        number(split.start);
        number(split.length);
      }
    }
  }
  return bytes;
}

plan_description decode(std::string_view bytes)
{
  description_reader in{bytes};
  if (auto const layout = in.number(); layout != description_layout) {
    throw sirius::invalid_input_exception(
      "distributed execution: a plan description of layout {}, and this worker reads layout {}",
      layout,
      description_layout);
  }
  plan_description description;
  description.fingerprint = in.number();
  description.exchanges.resize(in.count(9 * 8));
  for (auto& [spec, ordered] : description.exchanges) {
    spec.routing     = enum_of(in.number(), op::exchange_spec::mode::gather);
    spec.key_columns = in.list<int>(
      [](std::uint64_t key) { return static_cast<int>(static_cast<std::int64_t>(key)); });
    spec.key_cast_types            = in.list<cudf::data_type>([](std::uint64_t type) {
      // cuDF takes a scale with a decimal id only.
      auto const id      = static_cast<cudf::type_id>(type >> 32);
      auto const scale   = static_cast<std::int32_t>(static_cast<std::uint32_t>(type));
      auto const decimal = id == cudf::type_id::DECIMAL32 || id == cudf::type_id::DECIMAL64 ||
                           id == cudf::type_id::DECIMAL128;
      return decimal ? cudf::data_type{id, scale} : cudf::data_type{id};
    });
    spec.hash_seed                 = static_cast<std::uint32_t>(in.number());
    spec.null_keys_to_every_worker = in.number() != 0;
    spec.column_order              = in.list<cudf::order>(
      [](std::uint64_t order) { return enum_of(order, cudf::order::DESCENDING); });
    spec.null_precedence = in.list<cudf::null_order>(
      [](std::uint64_t order) { return enum_of(order, cudf::null_order::BEFORE); });
    spec.target  = static_cast<exchange::worker_t>(in.number());
    ordered      = in.number() != 0;
    spec.ordered = ordered;
  }
  description.joins.resize(in.count(4 * 8));
  for (auto& join : description.joins) {
    join.broadcast      = in.number() != 0;
    join.filters        = enum_of(in.number(), plan_description::join::filter_publication::merged);
    join.bloom_keys     = in.number();
    join.filter_streams = in.number();
  }
  description.sorts.resize(in.count(8));
  for (auto& sort : description.sorts) {
    sort.sample_bytes = in.number();
  }
  description.scans.resize(in.count(2 * 8));
  for (auto& scan : description.scans) {
    scan.files.resize(in.count(8));
    for (auto& file : scan.files) {
      file = in.text();
    }
    scan.bytes = in.list<std::uint64_t>([](std::uint64_t size) { return size; });
    if (!scan.bytes.empty() && scan.bytes.size() != scan.files.size()) {
      throw sirius::invalid_input_exception(
        "distributed execution: a plan description holds {} sizes for a scan of {} files",
        scan.bytes.size(),
        scan.files.size());
    }
    scan.shards.resize(in.count(8));
    for (auto& shard : scan.shards) {
      shard.resize(in.count(3 * 8));
      for (auto& split : shard) {
        split.file   = in.number();
        split.start  = in.number();
        split.length = in.number();
        if (split.file >= scan.files.size()) {
          throw sirius::invalid_input_exception(
            "distributed execution: a plan description holds a split of file {} of a scan of {} "
            "files",
            split.file,
            scan.files.size());
        }
      }
    }
  }
  if (in.at != bytes.size()) {
    throw sirius::invalid_input_exception(
      "distributed execution: a plan description of {} bytes ends after {}", bytes.size(), in.at);
  }
  return description;
}

std::uint64_t plan_fingerprint(op::sirius_physical_operator const& plan,
                               std::span<std::uint64_t const> swapped_joins)
{
  std::string shape;
  fingerprint_of(plan, shape);
  // A self-join can exchange the same files on the same keys with a pushed filter on just
  // one side. All workers must send the filtered shards to the same exchange.
  for (auto const position : swapped_joins) {
    shape += std::format("/swap/{}", position);
  }
  return fnv(shape);
}

plan_description describe_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                               std::size_t world,
                               std::uint64_t sort_sample_bytes,
                               std::span<std::uint64_t const> swapped_joins)
{
  plan_description description;
  description.fingerprint = plan_fingerprint(*plan, swapped_joins);
  rewriter r;
  r.described         = &description;
  r.world             = world;
  r.sort_sample_bytes = sort_sample_bytes;
  r.rewrite(plan);
  return description;
}

void instantiate_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                      plan_description const& description,
                      std::shared_ptr<exchange::exchange_service> service,
                      cucascade::memory::memory_space& gpu,
                      std::uint64_t query,
                      exec::query_lifecycle_registry& lifecycle,
                      parquet_footer_reader prefetch,
                      std::span<std::uint64_t const> swapped_joins)
{
  if (plan_fingerprint(*plan, swapped_joins) != description.fingerprint) {
    throw sirius::invalid_input_exception(
      "distributed execution: the plan's description was made for another plan than this "
      "worker's");
  }
  rewriter r;
  r.given     = &description;
  r.service   = std::move(service);
  r.gpu       = &gpu;
  r.query     = query;
  r.lifecycle = &lifecycle;
  r.prefetch  = std::move(prefetch);
  r.rewrite(plan);
  if (r.next_exchange != description.exchanges.size() || r.next_join != description.joins.size() ||
      r.next_sort != description.sorts.size()) {
    throw sirius::invalid_input_exception(
      "distributed execution: the plan's description has records that this worker's plan has "
      "no place for: it was made for another plan");
  }
}

namespace {

/// Builds a description into @p plan for this worker, and talks to no other worker: the given
/// one, or the one this worker makes itself, which it returns for start to compare.
std::optional<plan_description> prepare(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                                        std::shared_ptr<exchange::exchange_service> const& service,
                                        cucascade::memory::memory_space& gpu,
                                        std::uint64_t query,
                                        exec::query_lifecycle_registry& lifecycle,
                                        std::uint64_t sort_sample_bytes,
                                        plan_scans* scans,
                                        plan_description const* given,
                                        parquet_footer_reader prefetch,
                                        std::span<std::uint64_t const> swapped_joins)
{
  if (given) {
    // Another worker decided, for every worker: nothing to decide here. Each scan took its
    // record of the description when it was lowered, so every record must have been taken.
    if (auto const bound = scans ? scans->bound : 0; bound != given->scans.size()) {
      throw sirius::invalid_input_exception(
        "distributed execution: this worker's plan has {} scans and the plan's description {}",
        bound,
        given->scans.size());
    }
    SIRIUS_LOG_INFO("distributed plan: query {} follows a given description", query);
    instantiate_plan(
      plan, *given, service, gpu, query, lifecycle, std::move(prefetch), swapped_joins);
    return std::nullopt;
  }
  // Each worker decides for itself, and the workers then compare what they decided.
  auto description = describe_plan(plan, service->world_size(), sort_sample_bytes, swapped_joins);
  if (scans) { description.scans = std::move(scans->made); }
  instantiate_plan(
    plan, description, service, gpu, query, lifecycle, std::move(prefetch), swapped_joins);
  return description;
}

/// Where the workers of a query talk before any row moves: they compare the descriptions that
/// they built, their own or the given one. No worker runs before every worker has built one.
/// Then every worker takes part in the proofs of @p plan's complete-group HAVINGs, unless
/// @p footers is empty on any worker: turned off (operator_params.enable_complete_group_having).
void start(plan_description const& built,
           op::sirius_physical_operator const& plan,
           exchange::exchange_service& service,
           cucascade::memory::memory_space& gpu,
           std::uint64_t query,
           parquet_footer_reader footers,
           transparent::footer_read_limits limits,
           complete_group_guards guards)
{
  auto const started = std::chrono::steady_clock::now();
  bool const complete_groups =
    require_same_description(built, service, gpu, query, static_cast<bool>(footers));
  SIRIUS_LOG_INFO("distributed plan: query {} compared descriptions with {} workers in {} ms",
                  query,
                  service.world_size(),
                  std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - started)
                    .count());
  if (complete_groups) {
    complete_group_pass{std::move(footers), limits, std::move(guards), &service, &gpu, query}.visit(
      plan);
  }
}

}  // namespace

void distribute_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                     std::shared_ptr<exchange::exchange_service> service,
                     cucascade::memory::memory_space& gpu,
                     std::uint64_t query,
                     exec::query_lifecycle_registry& lifecycle,
                     std::uint64_t sort_sample_bytes,
                     plan_scans* scans,
                     plan_description const* given,
                     parquet_footer_reader footers,
                     parquet_footer_reader prefetch,
                     std::span<std::uint64_t const> swapped_joins,
                     transparent::footer_read_limits limits,
                     complete_group_guards guards)
{
  try {
    auto const own = prepare(plan,
                             service,
                             gpu,
                             query,
                             lifecycle,
                             sort_sample_bytes,
                             scans,
                             given,
                             std::move(prefetch),
                             swapped_joins);
    start(own ? *own : *given,
          *plan,
          *service,
          gpu,
          query,
          std::move(footers),
          limits,
          std::move(guards));
  } catch (...) {
    // The query is numbered, so a peer that planned it may already wait for this worker in the
    // all-gather of descriptions, and nothing else tells it: no window runs a plan that failed
    // here. This worker never runs the number, so it retires it too. Best effort: the failure
    // itself goes on.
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

std::vector<file_byte_range> byte_ranges_for_worker(std::span<std::uint64_t const> file_bytes,
                                                    std::size_t worker,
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
  auto const begin = cut(worker);
  auto const end   = cut(worker + 1);
  std::vector<file_byte_range> mine;
  std::uint64_t offset = 0;
  for (std::size_t f = 0; f < file_bytes.size(); offset += file_bytes[f], ++f) {
    auto const from = std::max(begin, offset);
    auto const to   = std::min(end, offset + file_bytes[f]);
    if (from < to) { mine.push_back({f, from - offset, to - from}); }
  }
  return mine;
}

std::vector<std::uint64_t> local_file_bytes(
  std::vector<std::string> const& files,
  std::vector<std::optional<std::uint64_t>> const& listed_bytes)
{
  if (std::any_of(files.begin(), files.end(), [](auto const& f) {
        return f.find("://") != std::string::npos;
      })) {
    return {};
  }
  std::vector<std::uint64_t> bytes;
  bytes.reserve(files.size());
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (i < listed_bytes.size() && listed_bytes[i]) {
      bytes.push_back(*listed_bytes[i]);
      continue;
    }
    std::error_code failed;
    auto const size = std::filesystem::file_size(files[i], failed);
    if (failed) {
      // As a list of other files: the kind that tells the other workers of a numbered query.
      throw sirius::invalid_input_exception(
        "distributed execution: this worker cannot size {} of a scan's files: {}. Every worker "
        "must see the same files",
        files[i],
        failed.message());
    }
    bytes.push_back(size);
  }
  return bytes;
}

plan_description::scan build_shards(std::vector<std::string> files,
                                    std::vector<std::optional<std::uint64_t>> const& listed_bytes,
                                    std::size_t world)
{
  plan_description::scan record;
  record.bytes = local_file_bytes(files, listed_bytes);
  record.shards.resize(world);
  for (std::size_t worker = 0; worker < world && !record.bytes.empty(); ++worker) {
    record.shards[worker] = byte_ranges_for_worker(record.bytes, worker, world);
  }
  // TODO(#2377): split remote files by byte range too, as local ones are.
  for (std::size_t i = 0; i < files.size() && record.bytes.empty(); ++i) {
    record.shards[i % world].push_back({i, 0, 0});
  }
  record.files = std::move(files);
  return record;
}

plan_description::scan const& plan_scans::bind(plan_description::scan own)
{
  if (!given) { return made.emplace_back(std::move(own)); }
  if (bound == given->size()) {
    throw sirius::invalid_input_exception(
      "distributed execution: this worker's plan has more scans than the {} of the plan's "
      "description",
      given->size());
  }
  // The record of this scan is the next one, not any one with these files: a pruned scan of a
  // table and a whole one differ only in their lists.
  auto const& record = (*given)[bound++];
  if (record.files != own.files) {
    throw sirius::invalid_input_exception(
      "distributed execution: this worker lists other files for a scan than the plan's "
      "description: {} files from {}, and the description has {}. Every worker must see the "
      "same files",
      own.files.size(),
      own.files.front(),
      record.files.size());
  }
  // A file of the same name and another size would be cut at offsets made for the other one.
  for (std::size_t i = 0; i < std::min(own.bytes.size(), record.bytes.size()); ++i) {
    if (own.bytes[i] == record.bytes[i]) { continue; }
    throw sirius::invalid_input_exception(
      "distributed execution: {} has {} bytes on this worker and {} bytes in the plan's "
      "description. Every worker must see the same files",
      own.files[i],
      own.bytes[i],
      record.bytes[i]);
  }
  if (record != own) {
    throw sirius::invalid_input_exception(
      "distributed execution: the plan's description gives {} workers their shards of a scan "
      "of {} files, {} of them sized, and this worker made shards for {} workers, with {} "
      "files sized",
      record.shards.size(),
      record.files.size(),
      record.bytes.size(),
      own.shards.size(),
      own.bytes.size());
  }
  return record;
}

void assign_files_to_worker(op::scan::parquet_ingestible_table_info& info,
                            std::vector<std::string> files,
                            operator_params const& op_params,
                            std::vector<std::optional<std::uint64_t>> const& listed_bytes,
                            plan_scans* scans)
{
  if (!op_params.distributed()) {
    info.resolved_file_paths = std::move(files);
    return;
  }
  // A worker numbers the files of its own shard from 0, so their index and a filter on their name
  // would mean different files on different workers.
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
      "distributed execution: filename or file_index of a table split across workers");
  }
  auto const world  = op_params.exchange_peers.size();
  auto const worker = op_params.exchange_worker;
  auto own          = build_shards(std::move(files), listed_bytes, world);
  // This worker's own record, or the one of a given description, which the own one must equal.
  auto const& record = scans ? scans->bind(std::move(own)) : own;
  if (record.bytes.empty() && record.files.size() < world) {
    throw sirius::not_implemented_exception(
      "distributed execution: a remote table of {} files across {} workers; each worker needs "
      "one. "
      "Split it into at least {} files, or read it from local files, which split by byte range",
      record.files.size(),
      world,
      world);
  }
  // A worker number that is not below the peers has no shard; the exchange refuses it later.
  static std::vector<file_byte_range> const none;
  auto const& shard = worker < record.shards.size() ? record.shards[worker] : none;
  std::vector<std::string> paths;
  std::vector<std::size_t> indices;
  std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>> ranges;
  std::vector<std::uint64_t> bytes;
  std::uint64_t mine = 0;
  for (auto const& split : shard) {
    paths.push_back(record.files[split.file]);
    indices.push_back(split.file);
    if (record.bytes.empty()) { continue; }  // a remote file, read whole
    ranges.push_back({{split.start, split.length}});
    bytes.push_back(record.bytes[split.file]);
    mine += split.length;
  }
  SIRIUS_LOG_INFO(
    "distributed scan: worker {} of {} reads {} of {} bytes, in {} splits of {} files, {}",
    worker,
    world,
    mine,
    std::accumulate(record.bytes.begin(), record.bytes.end(), std::uint64_t{0}),
    paths.size(),
    record.files.size(),
    scans && scans->given ? "equal to the plan's description" : "from its own listing");
  info.set_splits(std::move(paths), std::move(ranges), std::move(bytes), std::move(indices));
}

void check_distributed_scan(op::sirius_physical_table_scan const& scan,
                            connector const& source,
                            duckdb::ClientContext& context)
{
  // Nothing splits a DuckDB table by worker: every worker would scan all of it.
  if (source.kind == op::scan::source_kind::duckdb_native) {
    throw sirius::not_implemented_exception(
      "distributed execution: a DuckDB table; read the table from Parquet files instead");
  }
  if (source.kind == op::scan::source_kind::lake_scan) {
    throw sirius::not_implemented_exception(
      "distributed execution: a declared scan is already one worker's assignment");
  }
  // One URI, expanded only when read: nothing splits it, so every worker would read all of it.
  if (scan.function.GetName() == "sirius_read_parquet") {
    throw sirius::not_implemented_exception(
      "distributed execution: read_parquet of one remote URI; every worker would read all of it");
  }
  // The plan's own ranges would replace this worker's share (lower_parquet_scan attaches them).
  if (source.lower == &lower_parquet_scan && context.registered_state &&
      context.registered_state->Get<scan_byte_ranges_state>(scan_byte_ranges_state::kStateKey)) {
    throw sirius::not_implemented_exception(
      "distributed execution: a plan that carries its own byte ranges");
  }
}

std::optional<std::size_t> merged_bloom_keys(std::size_t build_rows,
                                             std::uint64_t budget_bytes,
                                             std::size_t world,
                                             std::size_t keys)
{
  constexpr std::size_t bytes_per_key = op::bloom_target_bits_per_key / 8;
  auto const within_budget =
    static_cast<std::size_t>(budget_bytes / ((world + 1) * keys) / bytes_per_key);
  if (within_budget < min_bloom_keys) { return std::nullopt; }
  return std::clamp(build_rows, min_bloom_keys, std::min(within_budget, max_bloom_keys));
}

void install_filter_merge(op::sirius_physical_hash_join& join,
                          std::shared_ptr<op::cross_worker_filter_merge> merge,
                          std::size_t bloom_keys)
{
  join.dynamic_filter_session().set_cross_worker_merge(
    std::move(merge), op::merged_bloom_policy(join.dynamic_filter_plan().policy(), bloom_keys));
  // finish_input() never waits: a publication not yet started leaves each key's merge, and one
  // already running completes on its own.
  join.children[1]->add_finalize_listener(
    [&session = join.dynamic_filter_session()] { session.finish_input(); });
}

void install_sort_boundaries(op::sirius_physical_sort_sample& sample,
                             op::sirius_physical_exchange_sink& sink,
                             std::shared_ptr<exchange::exchange_service> service,
                             exchange::stream_id stream,
                             cucascade::memory::memory_space& gpu,
                             std::uint64_t sort_sample_bytes)
{
  // The sample writes the exchange boundaries into its layout, where the sink reads them.
  sink.set_range_layout(sample.range_layout());
  // The local sample can be empty and expose no cuDF columns.
  auto const& carriers =
    sink.has_physical_overrides() ? sink.get_physical_types() : physical_types_of(sink.types);
  std::vector<cudf::data_type> keys;
  std::vector<logical_type> logical;
  std::vector<std::optional<cudf::data_type>> alternatives;
  for (auto key : sink.spec().key_columns) {
    if (!sink.get_alternate_physical_types().empty()) {
      alternatives.push_back(sink.get_alternate_physical_types().at(key));
    }
    keys.push_back(carriers.at(key));
    logical.push_back(sink.types.at(key));
  }
  service->declare_stream(
    stream, exchange::describe_stream(service->world_size(), keys, logical, alternatives));
  auto boundaries = std::make_shared<op::sample_all_gather_boundaries>(
    std::move(service),
    stream,
    gpu,
    sink.spec().column_order,
    sink.spec().null_precedence,
    [layout = sample.range_layout()](auto made, auto fractions) {
      layout->set_exchange_boundaries(std::move(made), std::move(fractions));
    });
  sample.set_cross_worker_boundaries(std::move(boundaries), sort_sample_bytes);
}
}  // namespace sirius::planner
