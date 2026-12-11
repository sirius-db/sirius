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
#include "expression/ast/comparison.hpp"
#include "expression/ast/conjunction.hpp"
#include "expression/ast/constant.hpp"
#include "expression/ast/node.hpp"
#include "expression/ast/reference.hpp"
#include "expression/ast/unary_op.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/distributed/bloom_all_gather_merge.hpp"
#include "op/distributed/sample_all_gather_boundaries.hpp"
#include "op/dynamic_filter/bloom_sizing.hpp"
#include "op/scan/parquet_scan_types.hpp"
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
#include "planner/key_range_split.hpp"
#include "planner/substrait_scan_ranges.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sirius::planner {
namespace {

using op::exchange_spec;
using op::SiriusPhysicalOperatorType;
using T = SiriusPhysicalOperatorType;

/// Where a subtree's rows are.
enum class placement {
  spread,      ///< Across workers, each worker holding some.
  ranged,      ///< Across workers, worker i holding the i-th range of a sort order.
  worker0,     ///< On worker 0; what other workers hold is not part of the result.
  key_ranged,  ///< Across workers, worker i holding the rows whose key is in the i-th range of a
               ///< key-range split (planner/key_range_split.hpp), and worker 0 its NULL keys.
};

/// Where a subtree's rows are; when key_ranged, which column holds the key and on which split.
struct located {
  placement where;
  int key             = -1;
  std::uint32_t split = 0;

  located(placement p) : where(p) {}  // NOLINT(google-explicit-constructor)
  located(int key, std::uint32_t split) : where(placement::key_ranged), key(key), split(split) {}

  bool operator==(placement p) const { return where == p; }
};

/// @p in after an operator whose output column j is its input column source[j] (-1: computed).
located through(located const& in, std::span<cudf::size_type const> source)
{
  if (in.where != placement::key_ranged) { return in; }
  for (std::size_t j = 0; j < source.size(); ++j) {
    if (source[j] == in.key) { return {static_cast<int>(j), in.split}; }
  }
  return placement::spread;
}

/// The equality conditions of @p join as (probe column, build column). A key range puts every NULL
/// key on worker 0, so an IS NOT DISTINCT FROM pair meets there as an equal pair does.
std::vector<std::pair<int, int>> equal_keys(op::sirius_physical_hash_join const& join)
{
  std::vector<std::pair<int, int>> out;
  for (auto const& c : join.conditions) {
    if ((c.comparison == comparison_type::equal ||
         c.comparison == comparison_type::not_distinct_from) &&
        c.left && c.right && c.left->holds<ast::reference>() && c.right->holds<ast::reference>()) {
      out.emplace_back(static_cast<int>(c.left->get<ast::reference>().column_index),
                       static_cast<int>(c.right->get<ast::reference>().column_index));
    }
  }
  return out;
}

/// Where @p join's output rows are, its probe rows at @p probe and build rows at @p build. Its
/// output is its probe's output columns, then its build's.
located join_output(op::sirius_physical_hash_join const& join,
                    located const& probe,
                    located const& build)
{
  using duckdb::JoinType;
  auto const type = join.join_type;
  auto const& lhs = join.lhs_output_columns.col_idxs;
  // A NULL-extended probe row holds no key.
  if (type == JoinType::INNER || type == JoinType::LEFT || type == JoinType::SEMI ||
      type == JoinType::ANTI || type == JoinType::MARK) {
    auto const at = through(probe, lhs);
    if (at.where == placement::key_ranged) { return at; }
  }
  if (type == JoinType::INNER && build.where == placement::key_ranged) {
    auto const at = through(build, join.rhs_output_columns.col_idxs);
    if (at.where == placement::key_ranged) {
      return {static_cast<int>(lhs.size()) + at.key, at.split};
    }
  }
  return placement::spread;
}

/// A join's Bloom filters are sized for its estimated build rows, within these bounds and
/// merged_bloom_keys()'s budget: the same size on every worker, since every worker plans the same
/// estimate and, with like GPUs and settings, the same budget. Where the budgets differ the sizes
/// do, and the key publishes nothing. A budget under the smallest size merges no filters.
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

/// Join types that never emit a build row without a probe match, so a build seen by every worker
/// yields each output row on one worker only.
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
  /// What a range-exchanged sort left at all input sees before its boundaries; 0 changes nothing.
  std::uint64_t sort_sample_bytes;
  std::uint32_t next_stream{1};
  /// The plan's shape, compared across workers.
  std::string shape;
  /// Each CTE_SCAN's rows are where its CTE's materialization put them.
  std::map<op::sirius_physical_operator const*, located> cte_scans;
  /// Whether scans split by key range (`sirius_gpu_scan_operator::key_range`) stay where they are;
  /// each split's boundaries.
  bool split_scans = false;
  std::map<std::uint32_t, std::vector<std::int64_t>> split_boundaries;
  /// Set while visiting the scan below a DYNAMIC_FILTER: receives its split, whose row filter the
  /// DYNAMIC_FILTER then puts above itself.
  key_range_split const** above_scan_endpoint = nullptr;

  exchange::stream_id stream() { return exchange::make_stream_id(query, next_stream++); }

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
    auto child       = std::move(slot);
    auto const id    = stream();
    auto const types = child->types;
    auto const rows  = child->estimated_cardinality;
    std::set<exchange::worker_t> senders;
    if (spec.routing != exchange_spec::mode::gather || service->worker() == spec.target) {
      for (exchange::worker_t r = 0; r < service->world_size(); ++r) {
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

  /// A hash exchange on @p partition's keys, between it and its input. An input on worker 0 alone
  /// (a gathered aggregate) is spread from there; the other workers' copies of it hold no rows.
  placement hash_below(op::sirius_physical_operator& partition_node,
                       bool null_keys_to_every_worker = false)
  {
    visit(expect(partition_node, T::PARTITION).children[0]);
    return hash_exchange(partition_node, null_keys_to_every_worker);
  }

  /// hash_below, on an input already visited.
  placement hash_exchange(op::sirius_physical_operator& partition_node,
                          bool null_keys_to_every_worker = false)
  {
    auto& partition = expect(partition_node, T::PARTITION).Cast<op::sirius_physical_partition>();
    exchange_spec spec;
    spec.key_columns               = partition.partition_keys();
    spec.key_cast_types            = partition.specification().key_cast_types;
    spec.null_keys_to_every_worker = null_keys_to_every_worker;
    insert(partition.children[0], std::move(spec), false);
    return placement::spread;
  }

  /// A key-range exchange on column @p key of @p partition's input, between them, on @p split's
  /// boundaries: its rows go where that split's scans hold their key. Returns where they are.
  located range_exchange(op::sirius_physical_operator& partition_node, int key, std::uint32_t split)
  {
    auto& partition = expect(partition_node, T::PARTITION);
    exchange_spec spec;
    spec.routing        = exchange_spec::mode::key_range;
    spec.key_columns    = {key};
    spec.key_boundaries = split_boundaries.at(split);
    insert(partition.children[0], std::move(spec), false);
    return {key, split};
  }

  /// Puts a FILTER above the scan in @p slot keeping the keys of this worker's range of @p split:
  /// the scan's row groups may hold other workers' keys too.
  void keep_key_range(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                      key_range_split const& split)
  {
    auto const key  = split.output_column;
    auto const type = slot->types.at(key);
    if (type.id() != type_id::INTEGER && type.id() != type_id::BIGINT) {
      throw sirius::internal_exception(
        "distributed plan: a key-range split on column {} of type {}", key, type.to_string());
    }
    auto const range = worker_key_range(split.boundaries, service->worker());
    auto const ref   = [&] {
      return std::make_unique<ast::node>(ast::reference{static_cast<std::uint32_t>(key), type});
    };
    auto const compare = [&](comparison_type op, std::int64_t bound) {
      auto const payload = type.id() == type_id::INTEGER
                             ? sirius::value{static_cast<std::int32_t>(bound)}
                             : sirius::value{bound};
      return std::make_unique<ast::node>(
        ast::comparison{op, ref(), std::make_unique<ast::node>(ast::constant{payload, type})});
    };
    // A bound outside the key's type holds every key, or none.
    std::int64_t const least    = type.id() == type_id::INTEGER
                                    ? std::numeric_limits<std::int32_t>::min()
                                    : std::numeric_limits<std::int64_t>::min();
    std::int64_t const greatest = type.id() == type_id::INTEGER
                                    ? std::numeric_limits<std::int32_t>::max()
                                    : std::numeric_limits<std::int64_t>::max();
    std::vector<std::unique_ptr<ast::node>> terms;
    if ((range.lo && *range.lo > greatest) || (range.hi && *range.hi <= least)) {
      terms.push_back(compare(comparison_type::lt, least));
    } else {
      if (range.lo && *range.lo > least) {
        terms.push_back(compare(comparison_type::ge, *range.lo));
      }
      if (range.hi && *range.hi <= greatest) {
        terms.push_back(compare(comparison_type::lt, *range.hi));
      }
    }
    // Every key and, on worker 0, NULL: the scan keeps all its rows.
    if (terms.empty() && range.nulls) { return; }
    if (terms.empty()) {
      terms.push_back(
        std::make_unique<ast::node>(ast::unary_op{ast::unary_op::kind::op_is_not_null, ref()}));
    }
    auto in_range = terms.size() == 1 ? std::move(terms.front())
                                      : std::make_unique<ast::node>(ast::conjunction{
                                          ast::conjunction::kind::op_and, std::move(terms)});
    if (range.nulls) {
      std::vector<std::unique_ptr<ast::node>> either;
      either.push_back(std::move(in_range));
      either.push_back(
        std::make_unique<ast::node>(ast::unary_op{ast::unary_op::kind::op_is_null, ref()}));
      in_range = std::make_unique<ast::node>(
        ast::conjunction{ast::conjunction::kind::op_or, std::move(either)});
    }
    auto filter = duckdb::make_uniq<op::sirius_physical_filter>(
      slot->types, std::move(in_range), slot->estimated_cardinality);
    if (slot->has_physical_overrides()) { filter->set_physical_types(slot->get_physical_types()); }
    filter->children.push_back(std::move(slot));
    slot = std::move(filter);
  }

  /// After hash exchanges a worker's build holds only its share of the keys: a filter from it
  /// alone would drop rows other workers' builds match, so every worker's Bloom is merged.
  void merge_filters_across_workers(op::sirius_physical_hash_join& join)
  {
    if (!join.publishes_dynamic_filters()) { return; }
    auto const build_rows = join.children[1]->estimated_cardinality;
    // A right semi or anti join publishes before its probe side drains; a merge would make that
    // wait on every worker's build.
    if (build_rows < min_merged_build_rows || join.join_type == duckdb::JoinType::RIGHT_SEMI ||
        join.join_type == duckdb::JoinType::RIGHT_ANTI) {
      join.cancel_dynamic_filter_publication();
      shape += "f";
      return;
    }
    auto const keys       = join.dynamic_filter_plan().admitted_keys().size();
    auto const bloom_keys = merged_bloom_keys(build_rows,
                                              join.dynamic_filter_plan().max_bloom_bytes_per_gpu(),
                                              service->world_size(),
                                              keys);
    // The filter is optional, so it does not take more than the budget. A worker with another
    // budget may decide otherwise: the shapes then differ, and the query fails on every worker.
    if (!bloom_keys) {
      join.cancel_dynamic_filter_publication();
      shape += "f";
      return;
    }
    // One stream per admitted key: key k merges on first + k. The keys are fixed while planning,
    // so every worker reserves the same streams.
    auto const first = exchange::make_stream_id(query, next_stream);
    next_stream += static_cast<std::uint32_t>(keys);
    install_filter_merge(
      join, std::make_shared<op::bloom_all_gather_merge>(service, first, keys, *gpu), *bloom_keys);
    shape += "F";
  }

  located visit(duckdb::unique_ptr<op::sirius_physical_operator>& slot)
  {
    auto& node = *slot;
    shape += op::SiriusPhysicalOperatorToString(node.type) + "(";
    auto const done = [&](located p) {
      shape += ")";
      return p;
    };
    switch (node.type) {
      case T::GPU_SCAN: {
        auto const split_ptr = node.Cast<op::scan::sirius_gpu_scan_operator>().key_range;
        if (!split_ptr || !split_scans) { return done(placement::spread); }
        auto const& split = *split_ptr;
        split_boundaries.emplace(split.id, split.boundaries);
        shape += "K" + std::to_string(split.id);
        if (above_scan_endpoint) {
          *above_scan_endpoint = &split;
        } else {
          keep_key_range(slot, split);
        }
        return done(located{static_cast<int>(split.output_column), split.id});
      }
      case T::FILTER: {
        auto const in       = visit(node.children[0]);
        auto const& mask    = node.Cast<op::sirius_physical_filter>().output_columns;
        auto const* indices = std::get_if<std::vector<cudf::size_type>>(&mask);
        return done(indices ? through(in, *indices) : in);
      }
      case T::PROJECTION: {
        auto const in = visit(node.children[0]);
        std::vector<cudf::size_type> source;
        for (auto const& e : node.Cast<op::sirius_physical_projection>().select_list) {
          source.push_back(e && e->holds<ast::reference>()
                             ? static_cast<cudf::size_type>(e->get<ast::reference>().column_index)
                             : -1);
        }
        return done(through(in, source));
      }
      // A join-edge dynamic filter: its filter holds every worker's keys (see HASH_JOIN).
      // A scan's decode and its immediate DYNAMIC_FILTER share one filter consumer: a FILTER
      // between them leaves the dynamic filter unapplied, so the key range goes above it.
      case T::DYNAMIC_FILTER: {
        key_range_split const* split = nullptr;
        if (node.children[0]->type == T::GPU_SCAN) { above_scan_endpoint = &split; }
        auto const in       = visit(node.children[0]);
        above_scan_endpoint = nullptr;
        if (split) { keep_key_range(slot, *split); }
        return done(in);
      }
      // A partial aggregate keeps its input's placement; its merge above decides the exchange. Its
      // output starts with its group columns.
      case T::HASH_GROUP_BY: {
        auto const in       = visit(node.children[0]);
        auto const& grouped = node.Cast<op::sirius_physical_grouped_aggregate>();
        if (in.where != placement::key_ranged) { return done(in); }
        if (grouped.has_grouping_sets()) { return done(placement::spread); }
        std::vector<cudf::size_type> source(grouped.group_idx.begin(), grouped.group_idx.end());
        return done(through(in, source));
      }

      case T::HASH_JOIN: {
        // Both sides are CONCAT → PARTITION → input.
        auto& join        = node.Cast<op::sirius_physical_hash_join>();
        auto& probe       = expect(*expect(*node.children[0], T::CONCAT).children[0], T::PARTITION);
        auto& build       = expect(*expect(*node.children[1], T::CONCAT).children[0], T::PARTITION);
        auto const world  = static_cast<std::uint64_t>(service->world_size());
        auto const bbytes = estimated_bytes(*build.children[0]);
        // A BUILD_FILTER (right semi and anti joins only, which publish nothing distributed)
        // would publish this worker's keys alone, before the exchange: it goes.
        if (build.children[0]->type == T::BUILD_FILTER) {
          auto input        = std::move(build.children[0]->children[0]);
          build.children[0] = std::move(input);
        }
        auto const probe_rows = visit(probe.children[0]);
        auto const build_rows = visit(build.children[0]);
        // A MARK join needs every NULL build key on every worker, which a key range does not give.
        bool const rangeable = join.join_type != duckdb::JoinType::MARK;
        auto const keys      = equal_keys(join);
        // Both sides split on like boundaries, on a key they are joined on: each worker's rows meet
        // all their matches on it, as on one GPU, Bloom filters included. Splits the pre-pass
        // could not tie (a CTE scan's) still match when their boundaries do.
        if (rangeable && probe_rows == placement::key_ranged &&
            build_rows == placement::key_ranged &&
            split_boundaries.at(probe_rows.split) == split_boundaries.at(build_rows.split) &&
            std::find(keys.begin(), keys.end(), std::pair{probe_rows.key, build_rows.key}) !=
              keys.end()) {
          shape += "K";
          return done(join_output(join, probe_rows, build_rows));
        }
        if (emits_build_rows_only_with_probe(join.join_type) &&
            bbytes <= max_broadcast_build_bytes &&
            bbytes <= estimated_bytes(*probe.children[0]) / std::max<std::uint64_t>(world - 1, 1)) {
          // Every worker gets the whole build and keeps its probe rows. Its build being whole, its
          // Bloom filters hold every key, as on one GPU: nothing to merge.
          shape += "B";
          insert(
            build.children[0], exchange_spec{.routing = exchange_spec::mode::broadcast}, false);
          return done(probe_rows == placement::worker0
                        ? located{placement::worker0}
                        : join_output(join, probe_rows, placement::spread));
        }
        merge_filters_across_workers(join);
        // One side split by key range on a join key: the other side's rows go to the worker
        // holding their key, and the split side stays.
        if (rangeable) {
          for (auto const& [p, b] : keys) {
            if (probe_rows == placement::key_ranged && probe_rows.key == p) {
              shape += "Rb";
              auto const moved = range_exchange(build, b, probe_rows.split);
              return done(join_output(join, probe_rows, moved));
            }
            if (build_rows == placement::key_ranged && build_rows.key == b) {
              shape += "Rp";
              auto const moved = range_exchange(probe, p, build_rows.split);
              return done(join_output(join, moved, build_rows));
            }
          }
        }
        // Each side's rows meet their matches once both are exchanged on the join keys. A MARK
        // join's NULL build keys match nothing yet turn a missed probe row's mark NULL, so every
        // worker needs them; its sink also sends every worker one build row, so that a NULL probe
        // key's mark is NULL on any worker once the build has rows.
        hash_exchange(probe);
        hash_exchange(build, join.join_type == duckdb::JoinType::MARK);
        return done(placement::spread);
      }

      // A literal table (VALUES, or a count DuckDB took from Parquet metadata): every worker
      // planned the same rows, so worker 0 keeps them and the other workers emit none.
      case T::GPU_VALUES: {
        if (service->worker() != 0) {
          auto none = duckdb::make_uniq<op::sirius_physical_gpu_values>(
            node.types, node.estimated_cardinality, /*produce_single_row=*/false);
          if (node.has_physical_overrides()) {
            none->set_physical_types(node.get_physical_types());
          }
          slot = std::move(none);
        }
        return done(placement::worker0);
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
        return done(probe_rows == placement::worker0 ? placement::worker0 : placement::spread);
      }

      case T::DENSE_COUNT_JOIN: {
        // DENSE_COUNT_JOIN → PARTITION → input, both sides: exchanged on the join key, a worker
        // counts the preserved keys it holds, every match of which is on it too.
        for (auto& side : node.children) {
          hash_below(*side);
        }
        return done(placement::spread);
      }

      case T::CTE: {
        // CTE → (materialization, consumer): each worker materializes its share, and the CTE_SCANs
        // under the consumer read it where it is.
        auto const materialized = visit(node.children[0]);
        for (auto const& scan : node.Cast<op::sirius_physical_cte>().cte_scans) {
          cte_scans.insert_or_assign(&scan.get(), materialized);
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
          // rows meet by group key instead, and each worker's partials hold whole groups.
          if (grouped.has_grouping_sets()) {
            throw sirius::not_implemented_exception(
              "distributed execution: COUNT(DISTINCT) with grouping sets");
          }
          auto const in = visit(grouped.children[0]);
          std::vector<cudf::size_type> source(grouped.group_idx.begin(), grouped.group_idx.end());
          // Rows split by key range on a group key: each worker holds whole groups already.
          if (auto const at = through(in, source); at == placement::key_ranged) {
            shape += "K";
            return done(at);
          }
          exchange_spec spec;
          spec.key_columns = grouped.group_idx;
          insert(grouped.children[0], std::move(spec), false);
          return done(placement::spread);
        }
        // Partials of rows split by key range on a group key: each worker's are whole groups.
        // The merge's output starts with the group columns, as the partials' does.
        if (auto const in = visit(partition.children[0]); in == placement::key_ranged) {
          shape += "K";
          return done(in);
        }
        return done(hash_exchange(partition));
      }

      case T::MERGE_AGGREGATE: {
        // MERGE_AGGREGATE → UNGROUPED_AGGREGATE: partial results gathered to worker 0.
        auto& partial = expect(*node.children[0], T::UNGROUPED_AGGREGATE);
        if (visit(partial.children[0]) == placement::worker0) { return done(placement::worker0); }
        insert(node.children[0], exchange_spec{.routing = exchange_spec::mode::gather}, false);
        return done(placement::worker0);
      }

      case T::MERGE_TOP_N: {
        // MERGE_TOP_N → TOP_N: each worker's top rows gathered to worker 0, whose merge keeps the
        // overall top. A row outside its worker's top N is outside the overall top N too.
        auto& partial = expect(*node.children[0], T::TOP_N);
        if (visit(partial.children[0]) == placement::worker0) { return done(placement::worker0); }
        insert(node.children[0], exchange_spec{.routing = exchange_spec::mode::gather}, false);
        return done(placement::worker0);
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
        if (visit(order.children[0]) == placement::worker0) { return done(placement::worker0); }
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
        // The sample, now below the sink, takes its boundaries from every worker's sample.
        install_sort_boundaries(sample, sink, service, stream(), *gpu, sort_sample_bytes);
        return done(placement::ranged);
      }

      default:
        throw sirius::not_implemented_exception("distributed execution does not support {}",
                                                op::SiriusPhysicalOperatorToString(node.type));
    }
  }
};

/// Fails the query on every worker unless every worker planned the same shape.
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
  for (exchange::worker_t worker = 0; worker < all.size(); ++worker) {
    auto const& ro = held.emplace_back(all[worker]->to_read_only());
    RMM_CUDA_TRY(cudaMemcpyAsync(&theirs[worker],
                                 get_cudf_table_view(ro).column(0).data<std::int64_t>(),
                                 sizeof(std::int64_t),
                                 cudaMemcpyDeviceToHost,
                                 stream.get()));
  }
  stream.sync();
  for (exchange::worker_t worker = 0; worker < all.size(); ++worker) {
    if (theirs[worker] != hash) {
      throw sirius::invalid_input_exception(
        "distributed execution: worker {} planned this query differently from worker {}",
        worker,
        r.service->worker());
    }
  }
}

}  // namespace

void distribute_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                     std::shared_ptr<exchange::exchange_service> service,
                     cucascade::memory::memory_space& gpu,
                     std::uint64_t query,
                     exec::query_lifecycle_registry& lifecycle,
                     std::uint64_t sort_sample_bytes,
                     bool key_range_splits)
{
  rewriter r{service, &gpu, query, &lifecycle, sort_sample_bytes};
  r.split_scans = key_range_splits;
  try {
    auto const where = r.visit(plan);
    if (!(where == placement::worker0)) {
      r.insert(plan,
               exchange_spec{.routing = exchange_spec::mode::gather},
               /*ordered=*/where == placement::ranged);
    }
    if (key_range_splits) {
      SIRIUS_LOG_INFO(
        "distributed plan: query {} on worker {}: {}", query, service->worker(), r.shape);
    }
    require_same_shape(r);
  } catch (...) {
    // The query is numbered, so a peer that planned it may already wait for this worker in the
    // shape all-gather, and nothing else tells it: no window runs a plan that failed here. This
    // worker never runs the number, so it retires it too. Best effort: the failure itself goes on.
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

void assign_files_to_worker(op::scan::parquet_ingestible_table_info& info,
                            std::vector<std::string> files,
                            operator_params const& op_params,
                            std::vector<std::optional<std::uint64_t>> const& listed_bytes)
{
  if (!op_params.distributed()) {
    info.resolved_file_paths = std::move(files);
    return;
  }
  // A worker numbers the files of its own share from 0, so their index and a filter on their name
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
  auto const remote = std::any_of(
    files.begin(), files.end(), [](auto const& f) { return f.find("://") != std::string::npos; });
  if (remote) {
    // TODO(#2377): split remote files by byte range too, as local ones are.
    if (files.size() < world) {
      throw sirius::not_implemented_exception(
        "distributed execution: a remote table of {} files across {} workers; each worker needs "
        "one. "
        "Split it into at least {} files, or read it from local files, which split by byte range",
        files.size(),
        world,
        world);
    }
    for (std::size_t i = worker; i < files.size(); i += world) {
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
  for (auto const& r : byte_ranges_for_worker(bytes, worker, world)) {
    info.resolved_file_paths.push_back(std::move(files[r.file]));
    info.resolved_file_ranges.push_back({{r.start, r.length}});
  }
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
  sample.set_cross_worker_boundaries(
    std::make_shared<op::sample_all_gather_boundaries>(
      std::move(service),
      stream,
      gpu,
      sink.spec().column_order,
      sink.spec().null_precedence,
      [&sink](auto boundaries) { sink.set_range_boundaries(std::move(boundaries)); }),
    sort_sample_bytes);
}
}  // namespace sirius::planner
