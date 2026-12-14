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
#include "op/sirius_physical_dense_count_join.hpp"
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
#include <chrono>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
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
  std::uint32_t next_stream{1};
  std::size_t next_exchange = 0;
  std::size_t next_join     = 0;
  std::size_t next_sort     = 0;

  /// Each CTE_SCAN's rows are where its CTE's materialization put them.
  std::map<op::sirius_physical_operator const*, located> cte_scans;
  /// The boundaries of each key-range split (`sirius_gpu_scan_operator::key_range`) of the plan.
  std::map<std::uint32_t, std::vector<std::int64_t>> split_boundaries;
  /// Set while visiting the scan below a DYNAMIC_FILTER: receives its split, whose row filter the
  /// DYNAMIC_FILTER then puts above itself.
  key_range_split const** above_scan_endpoint = nullptr;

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

  /// A key-range exchange above @p slot on its column @p key, on @p split's boundaries: its rows
  /// go where that split's scans hold their key. Returns where they are.
  located range_exchange(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                         int key,
                         std::uint32_t split)
  {
    exchange_spec spec;
    spec.routing        = exchange_spec::mode::key_range;
    spec.key_columns    = {key};
    spec.key_boundaries = split_boundaries.at(split);
    insert(slot, std::move(spec), false);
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

  /// Where a hash join's sides, at @p probe_rows and @p build_rows, could stay by key range: both,
  /// or one, the other side's rows exchanged to it on their key column `other_key`.
  struct key_range_options {
    bool both                                  = false;
    plan_description::join::key_range_join one = plan_description::join::key_range_join::none;
    int other_key                              = -1;
  };

  [[nodiscard]] key_range_options key_range_options_of(op::sirius_physical_hash_join const& join,
                                                       located const& probe_rows,
                                                       located const& build_rows) const
  {
    using side = plan_description::join::key_range_join;
    key_range_options options;
    // A MARK join needs every NULL build key on every worker, which a key range does not give.
    if (join.join_type == duckdb::JoinType::MARK) { return options; }
    auto const keys = equal_keys(join);
    // Both sides split on like boundaries, on a key they are joined on: each worker's rows meet
    // all their matches on it, as on one GPU, Bloom filters included. Splits the pre-pass could not
    // tie (a CTE scan's) still match when their boundaries do.
    options.both = probe_rows == placement::key_ranged && build_rows == placement::key_ranged &&
                   split_boundaries.at(probe_rows.split) == split_boundaries.at(build_rows.split) &&
                   std::ranges::find(keys, std::pair{probe_rows.key, build_rows.key}) != keys.end();
    for (auto const& [p, b] : keys) {
      if (options.both || options.one != side::none) { break; }
      if (probe_rows == placement::key_ranged && probe_rows.key == p) {
        options.one       = side::probe;
        options.other_key = b;
      } else if (build_rows == placement::key_ranged && build_rows.key == b) {
        options.one       = side::build;
        options.other_key = p;
      }
    }
    return options;
  }

  /// What a hash join does, from the estimates of its two inputs: the one decision of the walk
  /// that the plan's shape alone does not give. Sides that can stay by key range (@p ranging) come
  /// first: both before a broadcast, one after it.
  plan_description::join decide(op::sirius_physical_hash_join const& join,
                                op::sirius_physical_operator const& probe_input,
                                op::sirius_physical_operator const& build_input,
                                key_range_options const& ranging) const
  {
    plan_description::join decided;
    if (ranging.both) {
      decided.key_range = plan_description::join::key_range_join::both;
      return decided;
    }
    auto const bbytes = estimated_bytes(build_input);
    decided.broadcast =
      emits_build_rows_only_with_probe(join.join_type) && bbytes <= max_broadcast_build_bytes &&
      bbytes <= estimated_bytes(probe_input) / std::max<std::uint64_t>(world - 1, 1);
    if (!decided.broadcast) { decided.key_range = ranging.one; }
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
    next_stream += static_cast<std::uint32_t>(keys);
    install_filter_merge(join,
                         std::make_shared<op::bloom_all_gather_merge>(service, first, keys, *gpu),
                         decided.bloom_keys);
  }

  located visit(duckdb::unique_ptr<op::sirius_physical_operator>& slot)
  {
    auto& node = *slot;
    switch (node.type) {
      case T::GPU_SCAN: {
        auto const& split = node.Cast<op::scan::sirius_gpu_scan_operator>().key_range;
        if (!split) { return placement::spread; }
        split_boundaries.emplace(split->id, split->boundaries);
        if (above_scan_endpoint) {
          *above_scan_endpoint = split.get();
        } else if (!describing()) {
          keep_key_range(slot, *split);
        }
        return located{static_cast<int>(split->output_column), split->id};
      }
      case T::FILTER: {
        auto const in       = visit(node.children[0]);
        auto const& mask    = node.Cast<op::sirius_physical_filter>().output_columns;
        auto const* indices = std::get_if<std::vector<cudf::size_type>>(&mask);
        return indices ? through(in, *indices) : in;
      }
      case T::PROJECTION: {
        auto const in = visit(node.children[0]);
        std::vector<cudf::size_type> source;
        for (auto const& e : node.Cast<op::sirius_physical_projection>().select_list) {
          source.push_back(e && e->holds<ast::reference>()
                             ? static_cast<cudf::size_type>(e->get<ast::reference>().column_index)
                             : -1);
        }
        return through(in, source);
      }
      // A join-edge dynamic filter: its filter holds every worker's keys (see HASH_JOIN).
      // A scan's decode and its immediate DYNAMIC_FILTER share one filter consumer: a FILTER
      // between them leaves the dynamic filter unapplied, so the key range goes above it.
      case T::DYNAMIC_FILTER: {
        key_range_split const* split = nullptr;
        if (node.children[0]->type == T::GPU_SCAN) { above_scan_endpoint = &split; }
        auto const in       = visit(node.children[0]);
        above_scan_endpoint = nullptr;
        if (split && !describing()) { keep_key_range(slot, *split); }
        return in;
      }
      // A partial aggregate keeps its input's placement; its merge above decides the exchange. Its
      // output starts with its group columns.
      case T::HASH_GROUP_BY: {
        auto const in       = visit(node.children[0]);
        auto const& grouped = node.Cast<op::sirius_physical_grouped_aggregate>();
        if (in.where != placement::key_ranged) { return in; }
        if (grouped.has_grouping_sets()) { return placement::spread; }
        std::vector<cudf::size_type> source(grouped.group_idx.begin(), grouped.group_idx.end());
        return through(in, source);
      }
      // COPY ... (FORMAT sirius_discard): each worker drops the rows it holds and counts them; the
      // SUM above the sink gathers the counts.
      case T::DISCARD_SINK: return through(visit(node.children[0]), {});

      case T::HASH_JOIN: {
        // Both sides are CONCAT → PARTITION → input.
        auto& join  = node.Cast<op::sirius_physical_hash_join>();
        auto& probe = expect(*expect(*node.children[0], T::CONCAT).children[0], T::PARTITION);
        auto& build = expect(*expect(*node.children[1], T::CONCAT).children[0], T::PARTITION);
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
        auto const probe_rows = visit(probe.children[0]);
        // The partition's input is the BUILD_FILTER's while describing, which does not remove it.
        auto const build_rows = visit(*build_input);
        auto const ranging    = key_range_options_of(join, probe_rows, build_rows);
        if (describing()) {
          described->joins.push_back(decide(join, *probe.children[0], *build.children[0], ranging));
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
        using side = plan_description::join::key_range_join;
        if ((decided.key_range == side::both && !ranging.both) ||
            ((decided.key_range == side::probe || decided.key_range == side::build) &&
             (decided.key_range != ranging.one || decided.broadcast))) {
          throw sirius::invalid_input_exception(
            "distributed execution: the plan's description keeps a {} join's rows by key range "
            "where this worker's plan has no side split on its key: it was made for another plan",
            duckdb::JoinTypeToString(join.join_type));
        }
        if (decided.key_range == side::both) { return join_output(join, probe_rows, build_rows); }
        if (decided.broadcast) {
          // Every worker gets the whole build and keeps its probe rows. Its build being whole, its
          // Bloom filters hold every key, as on one GPU: nothing to merge.
          insert(*build_input, exchange_spec{.routing = exchange_spec::mode::broadcast}, false);
          return probe_rows == placement::worker0
                   ? located{placement::worker0}
                   : join_output(join, probe_rows, placement::spread);
        }
        if (!describing()) { merge_filters_across_workers(join, decided); }
        // One side split by key range on a join key: the other side's rows go to the worker
        // holding their key, and the split side stays.
        if (decided.key_range == side::probe) {
          auto const moved = range_exchange(*build_input, ranging.other_key, probe_rows.split);
          return join_output(join, probe_rows, moved);
        }
        if (decided.key_range == side::build) {
          auto const moved = range_exchange(probe.children[0], ranging.other_key, build_rows.split);
          return join_output(join, moved, build_rows);
        }
        // Each side's rows meet their matches once both are exchanged on the join keys. A MARK
        // join's NULL build keys match nothing yet turn a missed probe row's mark NULL, so every
        // worker needs them; its sink also sends every worker one build row, so that a NULL probe
        // key's mark is NULL on any worker once the build has rows.
        hash_exchange(probe);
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
        // DENSE_COUNT_JOIN → PARTITION → input, preserved then counted: exchanged on the join key,
        // a worker counts the preserved keys it holds, every match of which is on it too. Its
        // output is [preserved key, count].
        auto const& join    = node.Cast<op::sirius_physical_dense_count_join>();
        auto& preserved     = expect(*node.children[0], T::PARTITION);
        auto& counted       = expect(*node.children[1], T::PARTITION);
        auto const p_key    = static_cast<int>(join.preserved_key_idx());
        auto const c_key    = static_cast<int>(join.counted_key_idx());
        auto const p_rows   = visit(preserved.children[0]);
        auto const c_rows   = visit(counted.children[0]);
        bool const p_on_key = p_rows == placement::key_ranged && p_rows.key == p_key;
        bool const c_on_key = c_rows == placement::key_ranged && c_rows.key == c_key;
        // A key range keeps each worker's keys a range: its histogram spans that range alone.
        if (p_on_key && c_on_key &&
            split_boundaries.at(p_rows.split) == split_boundaries.at(c_rows.split)) {
          return located{0, p_rows.split};
        }
        if (p_on_key) {
          range_exchange(counted.children[0], c_key, p_rows.split);
          return located{0, p_rows.split};
        }
        if (c_on_key) {
          range_exchange(preserved.children[0], p_key, c_rows.split);
          return located{0, c_rows.split};
        }
        hash_exchange(preserved);
        hash_exchange(counted);
        return placement::spread;
      }

      case T::CTE: {
        // CTE → (materialization, consumer): each worker materializes its share, and the CTE_SCANs
        // under the consumer read it where it is.
        auto const materialized = visit(node.children[0]);
        for (auto const& scan : node.Cast<op::sirius_physical_cte>().cte_scans) {
          cte_scans.insert_or_assign(&scan.get(), materialized);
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
          auto const in = visit(grouped.children[0]);
          std::vector<cudf::size_type> source(grouped.group_idx.begin(), grouped.group_idx.end());
          // Rows split by key range on a group key: each worker holds whole groups already.
          if (auto const at = through(in, source); at == placement::key_ranged) { return at; }
          exchange_spec spec;
          spec.key_columns = grouped.group_idx;
          insert(grouped.children[0], std::move(spec), false);
          return placement::spread;
        }
        // Partials of rows split by key range on a group key: each worker's are whole groups.
        // The merge's output starts with the group columns, as the partials' does.
        if (auto const in = visit(partition.children[0]); in == placement::key_ranged) {
          return in;
        }
        return hash_exchange(partition);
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

void require_same_description(plan_description const& description,
                              exchange::exchange_service& service,
                              cucascade::memory::memory_space& gpu,
                              std::uint64_t query)
{
  auto const hash   = static_cast<std::int64_t>(fnv(encode(description)));
  auto const stream = gpu.acquire_stream();
  auto column       = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                          1,
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          gpu.get_default_allocator());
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
                                      gpu,
                                      stream,
                                      telemetry::batch_telemetry_info{});
  // The query's last stream id: the rewrite numbers its exchanges up from 1.
  auto const all = exchange::all_gather(
    service,
    exchange::make_stream_id(query, (std::uint64_t{1} << exchange::query_stream_bits) - 1),
    mine,
    gpu,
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
        service.worker());
    }
  }
}

namespace {

/// The first number of a description's bytes: their layout. Another layout is refused.
constexpr std::uint64_t description_layout = 3;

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
    number(spec.key_boundaries.size());
    for (auto const boundary : spec.key_boundaries) {
      number(static_cast<std::uint64_t>(boundary));
    }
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
    number(static_cast<std::uint64_t>(join.key_range));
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
    number(scan.key_column.size());
    bytes += scan.key_column;
    number(scan.key_boundaries.size());
    for (auto const boundary : scan.key_boundaries) {
      number(static_cast<std::uint64_t>(boundary));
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
  description.exchanges.resize(in.count(10 * 8));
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
    spec.key_boundaries            = in.list<std::int64_t>(
      [](std::uint64_t boundary) { return static_cast<std::int64_t>(boundary); });
    spec.column_order = in.list<cudf::order>(
      [](std::uint64_t order) { return enum_of(order, cudf::order::DESCENDING); });
    spec.null_precedence = in.list<cudf::null_order>(
      [](std::uint64_t order) { return enum_of(order, cudf::null_order::BEFORE); });
    spec.target  = static_cast<exchange::worker_t>(in.number());
    ordered      = in.number() != 0;
    spec.ordered = ordered;
  }
  description.joins.resize(in.count(5 * 8));
  for (auto& join : description.joins) {
    join.key_range      = enum_of(in.number(), plan_description::join::key_range_join::build);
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
    scan.key_column     = in.text();
    scan.key_boundaries = in.list<std::int64_t>(
      [](std::uint64_t boundary) { return static_cast<std::int64_t>(boundary); });
  }
  if (in.at != bytes.size()) {
    throw sirius::invalid_input_exception(
      "distributed execution: a plan description of {} bytes ends after {}", bytes.size(), in.at);
  }
  return description;
}

std::uint64_t plan_fingerprint(op::sirius_physical_operator const& plan)
{
  std::string shape;
  fingerprint_of(plan, shape);
  return fnv(shape);
}

plan_description describe_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                               std::size_t world,
                               std::uint64_t sort_sample_bytes)
{
  plan_description description;
  description.fingerprint = plan_fingerprint(*plan);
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
                      exec::query_lifecycle_registry& lifecycle)
{
  if (plan_fingerprint(*plan) != description.fingerprint) {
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
                                        plan_description const* given)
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
    instantiate_plan(plan, *given, service, gpu, query, lifecycle);
    return std::nullopt;
  }
  // Each worker decides for itself, and the workers then compare what they decided.
  auto description = describe_plan(plan, service->world_size(), sort_sample_bytes);
  if (scans) { description.scans = std::move(scans->made); }
  instantiate_plan(plan, description, service, gpu, query, lifecycle);
  return description;
}

/// Where the workers of a query talk before any row moves: they compare the descriptions that
/// they built, their own or the given one. No worker runs before every worker has built one.
void start(plan_description const& built,
           exchange::exchange_service& service,
           cucascade::memory::memory_space& gpu,
           std::uint64_t query)
{
  auto const started = std::chrono::steady_clock::now();
  require_same_description(built, service, gpu, query);
  SIRIUS_LOG_INFO("distributed plan: query {} compared descriptions with {} workers in {} ms",
                  query,
                  service.world_size(),
                  std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - started)
                    .count());
}

}  // namespace

void distribute_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                     std::shared_ptr<exchange::exchange_service> service,
                     cucascade::memory::memory_space& gpu,
                     std::uint64_t query,
                     exec::query_lifecycle_registry& lifecycle,
                     std::uint64_t sort_sample_bytes,
                     plan_scans* scans,
                     plan_description const* given)
{
  try {
    auto const own = prepare(plan, service, gpu, query, lifecycle, sort_sample_bytes, scans, given);
    start(own ? *own : *given, *service, gpu, query);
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
  if (record.key_column != own.key_column || record.key_boundaries != own.key_boundaries) {
    auto const split_of = [](plan_description::scan const& s) {
      if (s.key_column.empty()) { return std::string{"by byte range"}; }
      auto out = "on " + s.key_column + " at";
      for (auto const b : s.key_boundaries) {
        out += " " + std::to_string(b);
      }
      return out;
    };
    throw sirius::invalid_input_exception(
      "distributed execution: the plan's description splits a scan of {} files {}, and this "
      "worker splits it {}. Every worker must split a scan alike",
      record.files.size(),
      split_of(record),
      split_of(own));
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
                            plan_scans* scans,
                            key_range_split const* split)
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
  plan_description::scan own;
  if (split) {
    // Each worker's share of the split: a split of one byte at each row group's start offset.
    own.bytes = local_file_bytes(files, listed_bytes);
    own.shards.resize(world);
    for (std::size_t w = 0; w < world && w < split->shares.size(); ++w) {
      for (auto const& [file, starts] : split->shares[w]) {
        for (auto const& [start, length] : starts) {
          own.shards[w].push_back({file, start, length});
        }
      }
    }
    own.files          = std::move(files);
    own.key_column     = split->column;
    own.key_boundaries = split->boundaries;
  } else {
    own = build_shards(std::move(files), listed_bytes, world);
  }
  // This worker's own record, or the one of a given description, which the own one must equal.
  auto const& record = scans ? scans->bind(std::move(own)) : own;
  if (!split && record.bytes.empty() && record.files.size() < world) {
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
  std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>> ranges;
  std::vector<std::uint64_t> bytes;
  std::uint64_t mine = 0;
  for (std::size_t i = 0; i < shard.size(); ++i) {
    auto const& range = shard[i];
    // The splits of a file are consecutive, and the file takes one entry holding all of them.
    bool const next_of_file = i > 0 && shard[i - 1].file == range.file;
    if (!next_of_file) { paths.push_back(record.files[range.file]); }
    if (record.bytes.empty() && range.length == 0) { continue; }  // a remote file, read whole
    if (!next_of_file) {
      ranges.emplace_back();
      if (!record.bytes.empty()) { bytes.push_back(record.bytes[range.file]); }
    }
    ranges.back().emplace_back(range.start, range.length);
    mine += range.length;
  }
  if (split) {
    SIRIUS_LOG_INFO(
      "distributed scan: worker {} of {} reads {} row groups of {} files by key range, {}",
      worker,
      world,
      shard.size(),
      record.files.size(),
      scans && scans->given ? "equal to the plan's description" : "from its own listing");
  } else {
    SIRIUS_LOG_INFO(
      "distributed scan: worker {} of {} reads {} of {} bytes, in {} splits of {} files, {}",
      worker,
      world,
      mine,
      std::accumulate(record.bytes.begin(), record.bytes.end(), std::uint64_t{0}),
      paths.size(),
      record.files.size(),
      scans && scans->given ? "equal to the plan's description" : "from its own listing");
  }
  info.set_splits(std::move(paths), std::move(ranges), std::move(bytes));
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
  // The sample writes the exchange boundaries into its layout, where the sink reads them.
  sink.set_range_layout(sample.range_layout());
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
