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

#include "op/sirius_physical_hash_join.hpp"

#include "creator/task_creator.hpp"
#include "cudf/binaryop.hpp"
#include "cudf/column/column_factories.hpp"
#include "cudf/copying.hpp"
#include "cudf/groupby.hpp"
#include "cudf/join/distinct_hash_join.hpp"
#include "cudf/join/filtered_join.hpp"
#include "cudf/join/join.hpp"
#include "cudf/join/mark_join.hpp"
#include "cudf/join/mixed_join.hpp"
#include "cudf/null_mask.hpp"
#include "cudf/reduction/distinct_count.hpp"
#include "cudf/scalar/scalar.hpp"
#include "cudf/stream_compaction.hpp"
#include "cudf/table/table_view.hpp"
#include "cudf/transform.hpp"
#include "cudf/types.hpp"
#include "cudf/unary.hpp"
#include "cudf/utilities/memory_resource.hpp"
#include "cudf/utilities/span.hpp"
#include "cudf/utilities/traits.hpp"
#include "data/data_batch_utils.hpp"
#include "duckdb/common/exception.hpp"
#include "expression/ast/node.hpp"
#include "expression/ast/utils.hpp"
#include "expression_evaluator/ast_supported_types.hpp"
#include "expression_evaluator/gpu_expression_translator_internal.hpp"
#include "helper/type_conversions.hpp"
#include "log/logging.hpp"
#include "memory/held_gpu_memory.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/dynamic_filter/dynamic_filter_publisher.hpp"
#include "op/join/gather_map.hpp"
#include "op/join/index_buffer.hpp"
#include "op/join/output_slices.hpp"
#include "op/join/probe_ranges.hpp"
#include "op/key_preparation.hpp"
#include "op/right_join_build_matches.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_nested_loop_join.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/sirius_plan_projection_utils.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#ifdef SIRIUS_WITH_MELD_UNITS
#include "meld/meld_unit.hpp"
#endif

#include <rmm/cuda_device.hpp>
#include <rmm/detail/error.hpp>
#include <rmm/error.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace sirius {
namespace op {

std::unique_ptr<pipelineable_operator_data>
hash_join_probe_range_data::with_batches_preserving_rows(
  std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const
{
  auto replacement =
    std::make_unique<hash_join_probe_range_data>(std::move(batches), probe_begin, probe_end);
  replacement->adopt_partition_identity(*this);
  return replacement;
}

namespace {

void discard_build_partition(cucascade::shared_data_repository& repository, std::size_t partition)
{
  while (auto batch = repository.pop_next_data_batch(partition)) {
    std::optional<int> device;
    {
      auto ro = batch->to_read_only();
      if (auto const* space = ro.get_memory_space();
          space != nullptr && space->get_tier() == cucascade::memory::Tier::GPU) {
        device = space->get_device_id();
      }
    }
    std::optional<rmm::cuda_set_device_raii> device_guard;
    if (device) { device_guard.emplace(rmm::cuda_device_id{*device}); }
    batch.reset();
  }
}

}  // namespace

std::unique_ptr<pipelineable_operator_data> hash_join_match_task_data::with_batches_preserving_rows(
  std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const
{
  std::unique_ptr<hash_join_match_task_data> replacement{
    new hash_join_match_task_data(std::move(batches), kind, side)};
  replacement->adopt_partition_identity(*this);
  return replacement;
}

static void collect_reference_indices(sirius::ast::node const& expr,
                                      std::unordered_set<std::size_t>& indices)
{
  sirius::ast::visit_references(expr, [&](auto const& ref) { indices.insert(ref.column_index); });
}

// Mixed plain/null-safe keys require different null policies, so route the null-safe keys
// to the conditional predicate. A MARK join never routes: see is_correlated_mark.
static bool wants_null_safe_routing(duckdb::vector<sirius::join_condition> const& conditions,
                                    duckdb::JoinType join_type)
{
  if (join_type == duckdb::JoinType::MARK) { return false; }
  bool has_plain_equal = false;
  bool has_null_safe   = false;
  for (auto const& c : conditions) {
    if (c.comparison == sirius::comparison_type::equal) {
      has_plain_equal = true;
    } else if (c.comparison == sirius::comparison_type::not_distinct_from) {
      has_null_safe = true;
    }
  }
  return has_plain_equal && has_null_safe;
}

// Every condition is null-safe (IS NOT DISTINCT FROM). For a MARK join this is the encodable
// case: null_equality::EQUAL covers every key, and a null-safe comparison is never UNKNOWN, so
// every mark is definite.
static bool all_keys_null_safe(duckdb::vector<sirius::join_condition> const& conditions)
{
  return !conditions.empty() &&
         std::all_of(conditions.begin(), conditions.end(), [](auto const& c) {
           return c.comparison == sirius::comparison_type::not_distinct_from;
         });
}

// A MARK join mixing null-safe keys with anything else (a plain `=`, or an inequality). cuDF takes
// one null_equality for every key and MARK does not route null-safe keys into the mixed-join
// predicate, so the null-safe key would silently inherit UNEQUAL. Callers must reject this shape
// unless it is a correlated quantified comparison (is_correlated_mark).
static bool mark_join_mixes_null_safe_keys(duckdb::vector<sirius::join_condition> const& conditions)
{
  bool const has_null_safe = std::any_of(conditions.begin(), conditions.end(), [](auto const& c) {
    return c.comparison == sirius::comparison_type::not_distinct_from;
  });
  return has_null_safe && !all_keys_null_safe(conditions);
}

// Whether a join's conditions form a correlated quantified comparison (see
// sirius_physical_hash_join::is_correlated_mark).
static bool conditions_are_correlated_mark(duckdb::vector<sirius::join_condition> const& conditions,
                                           duckdb::JoinType join_type,
                                           std::size_t delim_key_count)
{
  if (join_type != duckdb::JoinType::MARK) { return false; }
  std::vector<sirius::comparison_type> comparisons;
  comparisons.reserve(conditions.size());
  for (auto const& condition : conditions) {
    comparisons.push_back(condition.comparison);
  }
  return sirius_physical_hash_join::is_correlated_mark(comparisons, delim_key_count);
}

// Whether a condition belongs in the hash key: a plain `=`, or a null-safe key when it
// is not being routed to the conditional predicate (route_null_safe_to_conditional).
static bool is_hash_equality_key(sirius::comparison_type c, bool route_null_safe_to_conditional)
{
  if (c == sirius::comparison_type::equal) { return true; }
  if (c == sirius::comparison_type::not_distinct_from) { return !route_null_safe_to_conditional; }
  return false;
}

// Routed keys must be references or casts the cuDF AST translator accepts (ast_supports_cast).
// The planner materializes other expressions into referenced columns before this check.
static bool is_ast_translatable_key_side(sirius::ast::node const& side)
{
  if (side.holds<sirius::ast::reference>()) { return true; }
  if (side.holds<sirius::ast::cast>()) {
    auto const& c = side.get<sirius::ast::cast>();
    return sirius::ast_supports_cast(c.child->return_type(), c.target_type) &&
           is_ast_translatable_key_side(*c.child);
  }
  return false;
}

// Reject routing unless every null-safe key can be represented by the cuDF AST.
static bool null_safe_keys_are_ast_routable(
  duckdb::vector<sirius::join_condition> const& conditions)
{
  for (auto const& c : conditions) {
    if (c.comparison != sirius::comparison_type::not_distinct_from) { continue; }
    if (!c.left || !c.right) { return false; }
    if (!is_ast_translatable_key_side(*c.left) || !is_ast_translatable_key_side(*c.right)) {
      return false;
    }
  }
  return true;
}

static cudf::filtered_join make_right_filtered_join(cudf::table_view const& right_keys,
                                                    cudf::null_equality compare_nulls,
                                                    ::cuda::stream_ref stream)
{
  return cudf::filtered_join(right_keys, compare_nulls, stream);
}

// Heap-allocated variant for BUILD_PROBE mode, where one filtered_join is built once on the right
// (filter) keys and reused across many streamed left probe batches via semi_join. Its table is
// allocated from @p mr.
static std::unique_ptr<cudf::filtered_join> make_right_filtered_join_ptr(
  cudf::table_view const& right_keys,
  cudf::null_equality compare_nulls,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  return std::make_unique<cudf::filtered_join>(right_keys, compare_nulls, stream, mr);
}

// GPU bytes a cuDF join table (hash_join, distinct_hash_join, filtered_join) holds for a build of
// @p rows rows. The table refers to the key columns and does not copy them, so its size follows
// the row count alone: config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW was exact at 1M to 100M rows
// with fixed-width and string keys, but for a few hundred bytes of bookkeeping.
static std::size_t kept_table_bytes(cudf::size_type rows)
{
  constexpr std::size_t bookkeeping = 1024;
  return static_cast<std::size_t>(rows) * config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW +
         bookkeeping;
}

// GPU bytes a copy of @p rows rows of @p keys takes, counting its fixed-width columns only. What a
// string or nested column takes depends on the rows copied, so it is left out.
static std::size_t fixed_width_copy_bytes(cudf::table_view const& keys, cudf::size_type rows)
{
  std::size_t bytes = 0;
  for (auto const& column : keys) {
    if (!cudf::is_fixed_width(column.type())) { continue; }
    bytes += static_cast<std::size_t>(rows) * cudf::size_of(column.type());
    if (column.nullable()) { bytes += cudf::bitmask_allocation_size_bytes(rows); }
  }
  return bytes;
}

// Whether the join can take the memory a slot keeps out of the tasks that allocate and free it:
// a GPU space that charges a thread's allocations to the thread's reservation. Under the
// non-default per-stream tracking a scope would follow one stream, which tasks can share, and a
// free is keyed by the stream the memory was allocated on, so the join leaves that memory charged
// to its tasks.
static bool holds_kept_memory_apart(cucascade::memory::memory_space const* space)
{
  using manager = memory::sirius_memory_reservation_manager;
  return space != nullptr && space->get_tier() == cucascade::memory::Tier::GPU &&
         manager::gpu_allocation_tracking_scope(*space) ==
           manager::allocation_tracking_scope::PER_THREAD;
}

// The resource that allocates what a slot keeps: the allocator of @p space, which is the one a
// lease charges (see charge_kept_memory), whatever device resource is current. cuDF's current
// resource without a GPU space, as for a task's other allocations.
static ::cuda::mr::device_resource_ref kept_memory_resource(
  cucascade::memory::memory_space const* space)
{
  if (space != nullptr && space->get_tier() == cucascade::memory::Tier::GPU) {
    return space->get_default_allocator();
  }
  return cudf::get_current_device_resource_ref();
}

// Charges what this thread allocates on @p stream to a lease of @p bytes from @p space until the
// result is destroyed, for memory a slot keeps after the task that builds it has ended. That
// memory then stays out of the task's reservation and peak (see memory/held_gpu_memory.hpp).
// Empty when there is nothing to lease or the space refuses it: the caller builds as before,
// charged to its task.
[[nodiscard]] static std::optional<memory::held_gpu_memory::scope> charge_kept_memory(
  cucascade::memory::memory_space* space, std::size_t bytes, ::cuda::stream_ref stream)
{
  if (!holds_kept_memory_apart(space) || bytes == 0) { return std::nullopt; }
  auto hold = memory::held_gpu_memory::try_charge(*space, bytes, stream);
  if (hold) {
    SIRIUS_LOG_DEBUG(
      "hash join: leased {} bytes on GPU {} for kept join state", bytes, space->get_device_id());
  } else {
    SIRIUS_LOG_INFO(
      "hash join: GPU {} has no {} bytes to lease for kept join state; its task is charged",
      space->get_device_id(),
      bytes);
  }
  return hold;
}

// Runs @p build under a lease of @p bytes (see charge_kept_memory) and returns its result. The
// lease is an estimate. What a build allocates past it comes out of the space's free capacity,
// which the task's unused reservation still counts against, so the build can run out of memory
// while its task holds enough. Such a build runs once more charged to the task, as it does when
// the lease is refused. @p build must own what it allocates until it returns, so a failed attempt
// is freed while the lease is charged. @p leased, when given, is set to whether the result was
// built under the lease.
template <typename Build>
static auto build_kept_state(cucascade::memory::memory_space* space,
                             std::size_t bytes,
                             ::cuda::stream_ref stream,
                             Build&& build,
                             bool* leased = nullptr)
{
  if (leased != nullptr) { *leased = false; }
  if (auto const hold = charge_kept_memory(space, bytes, stream)) {
    if (leased != nullptr) { *leased = true; }
    try {
      return build();
    } catch (rmm::out_of_memory const& oom) {
      if (leased != nullptr) { *leased = false; }
      SIRIUS_LOG_INFO(
        "hash join: kept join state outgrew its {}-byte lease on GPU {}; its task is charged: {}",
        bytes,
        space->get_device_id(),
        oom.what());
    }
  }
  return build();
}

// Frees made on this thread until the result is destroyed are credited to no reservation, for
// memory a slot kept after the task that allocated it ended: that task's reservation is gone, and
// the one this thread holds never held the bytes.
[[nodiscard]] static std::optional<memory::held_gpu_memory::scope> uncharge_kept_memory(
  cucascade::memory::memory_space* space, ::cuda::stream_ref stream)
{
  if (!holds_kept_memory_apart(space)) { return std::nullopt; }
  return memory::held_gpu_memory::uncharged(*space, stream);
}

// Build the semi-join hash table on the left/output side and probe with the (larger) right side.
// Wins over make_right_filtered_join only when the left side is substantially smaller than the
// right; gated by mark_join_build_switch_ratio at the call site.
static cudf::mark_join make_left_mark_join(cudf::table_view const& left_keys,
                                           cudf::null_equality compare_nulls,
                                           ::cuda::stream_ref stream)
{
  return cudf::mark_join(left_keys, compare_nulls, cudf::join_prefilter::NO, stream);
}

void sirius_physical_hash_join::materialize_expression_join_keys(
  duckdb::vector<sirius::join_condition>& conditions,
  duckdb::unique_ptr<sirius_physical_operator>& left,
  duckdb::unique_ptr<sirius_physical_operator>& right,
  duckdb::vector<std::size_t>& left_projection_map,
  duckdb::vector<std::size_t>& right_projection_map)
{
  auto prepare_side = [&](auto& child, auto& projection_map, bool is_left) {
    auto const old_width = child->types.size();
    duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions;
    duckdb::vector<sirius::logical_type> types;
    for (auto& condition : conditions) {
      auto& operand = is_left ? condition.left : condition.right;
      if (!operand) { throw duckdb::NotImplementedException("Join operand is missing"); }
      if (operand->holds<sirius::ast::reference>()) {
        auto const& ref = operand->get<sirius::ast::reference>();
        if (ref.column_index >= old_width || ref.return_type() != child->types[ref.column_index]) {
          throw duckdb::NotImplementedException("Join reference does not match its input schema");
        }
        continue;
      }
      // A cast is an evaluated operation, including its kind, try_cast, and nested children.
      // Use the ordinary projection evaluator rather than inferring a physical conversion.
      auto const type  = operand->return_type();
      auto const index = old_width + expressions.size();
      expressions.push_back(std::move(operand));
      types.push_back(type);
      operand = std::make_unique<sirius::ast::node>(
        sirius::ast::reference{static_cast<uint32_t>(index), type});
    }
    if (expressions.empty()) { return; }
    if (projection_map.empty()) {
      for (std::size_t c = 0; c < old_width; ++c) {
        projection_map.push_back(c);
      }
    }
    auto const cardinality = child->estimated_cardinality;
    child                  = sirius::planner::push_appending_projection(
      std::move(child), std::move(expressions), std::move(types), cardinality);
  };
  prepare_side(left, left_projection_map, true);
  prepare_side(right, right_projection_map, false);
}

std::string_view sirius_physical_hash_join::input_port_for(
  sirius_physical_operator const& producer) const
{
  if (producer.type == SiriusPhysicalOperatorType::CONCAT) {
    if (children.size() == 2 && children[1].get() == &producer) { return "build"; }
    if (children.size() == 2 && children[0].get() == &producer) { return "default"; }
    throw std::logic_error("Join CONCAT producer is not a wired input child");
  }
  return sirius_physical_operator::input_port_for(producer);
}

MemoryBarrierType sirius_physical_hash_join::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  return producer.type == SiriusPhysicalOperatorType::CONCAT
           ? MemoryBarrierType::PARTIAL
           : sirius_physical_operator::input_barrier_for(producer);
}

bool sirius_physical_hash_join::is_join_type_supported(duckdb::JoinType join_type)
{
  // Keep in lockstep with the join-type dispatch in execute() and its BUILD_PROBE counterpart.
  switch (join_type) {
    case duckdb::JoinType::INNER:
    case duckdb::JoinType::LEFT:
    case duckdb::JoinType::RIGHT:
    case duckdb::JoinType::SEMI:
    case duckdb::JoinType::ANTI:
    case duckdb::JoinType::RIGHT_SEMI:
    case duckdb::JoinType::RIGHT_ANTI:
    case duckdb::JoinType::MARK:
    case duckdb::JoinType::SINGLE:
    case duckdb::JoinType::OUTER: return true;
    default: return false;
  }
}

bool sirius_physical_hash_join::is_correlated_mark(
  std::span<sirius::comparison_type const> comparisons, std::size_t delim_key_count)
{
  if (delim_key_count == 0 || comparisons.size() != delim_key_count + 1) { return false; }
  auto const in_comparison = comparisons.back();
  return std::all_of(
           comparisons.begin(),
           comparisons.end() - 1,
           [](auto const c) { return c == sirius::comparison_type::not_distinct_from; }) &&
         in_comparison != sirius::comparison_type::not_distinct_from &&
         in_comparison != sirius::comparison_type::distinct_from;
}

bool sirius_physical_hash_join::are_conditions_supported(
  duckdb::vector<sirius::join_condition>& conditions,
  duckdb::JoinType join_type,
  std::size_t delim_key_count)
{
  if (!is_join_type_supported(join_type)) { return false; }

  // All-null-safe MARK is fine (EQUAL keys, definite marks); a mixture only as a correlated
  // quantified comparison.
  if (join_type == duckdb::JoinType::MARK && mark_join_mixes_null_safe_keys(conditions) &&
      !conditions_are_correlated_mark(conditions, join_type, delim_key_count)) {
    return false;
  }

  // Keep support validation and constructor key classification identical.
  bool const route_null_safe = wants_null_safe_routing(conditions, join_type);

  // Unsupported casts should normally have been materialized by the planner; reject any
  // remaining untranslatable key rather than failing during execution.
  if (route_null_safe && !null_safe_keys_are_ast_routable(conditions)) { return false; }

  // Must have at least one hash-equality condition for a hash-based join.
  bool has_equality = false;
  for (auto const& cond : conditions) {
    if (is_hash_equality_key(cond.comparison, route_null_safe)) {
      has_equality = true;
      break;
    }
  }
  if (!has_equality) { return false; }

  // Pure equality join: always supported.
  bool has_inequality = false;
  for (auto const& cond : conditions) {
    if (!is_hash_equality_key(cond.comparison, route_null_safe)) {
      has_inequality = true;
      break;
    }
  }
  if (!has_inequality) { return true; }

  // Mixed join: collect the column indices used on each side of the hash-equality conditions.
  std::unordered_set<std::size_t> equality_left_cols, equality_right_cols;
  for (auto const& cond : conditions) {
    if (!is_hash_equality_key(cond.comparison, route_null_safe)) { continue; }
    collect_reference_indices(*cond.left, equality_left_cols);
    collect_reference_indices(*cond.right, equality_right_cols);
  }

  // For each conditional condition (inequality or a routed null-safe key), verify its
  // left/right column references don't overlap with the hash-key columns on the same side.
  // cuDF's mixed_join API requires the equality and conditional table columns to be disjoint.
  for (auto const& cond : conditions) {
    if (is_hash_equality_key(cond.comparison, route_null_safe)) { continue; }
    std::unordered_set<std::size_t> ineq_left_cols, ineq_right_cols;
    collect_reference_indices(*cond.left, ineq_left_cols);
    collect_reference_indices(*cond.right, ineq_right_cols);
    for (auto const idx : ineq_left_cols) {
      if (equality_left_cols.count(idx) > 0) { return false; }
    }
    for (auto const idx : ineq_right_cols) {
      if (equality_right_cols.count(idx) > 0) { return false; }
    }
  }

  return true;
}

namespace {

void reorder_join_conditions(duckdb::vector<sirius::join_condition>& conditions,
                             bool route_null_safe_to_conditional)
{
  bool is_ordered     = true;
  bool seen_non_equal = false;
  for (auto& cond : conditions) {
    if (is_hash_equality_key(cond.comparison, route_null_safe_to_conditional)) {
      if (seen_non_equal) {
        is_ordered = false;
        break;
      }
    } else {
      seen_non_equal = true;
    }
  }
  if (is_ordered) { return; }
  duckdb::vector<sirius::join_condition> equal_conditions;
  duckdb::vector<sirius::join_condition> other_conditions;
  for (auto& cond : conditions) {
    if (is_hash_equality_key(cond.comparison, route_null_safe_to_conditional)) {
      equal_conditions.push_back(std::move(cond));
    } else {
      other_conditions.push_back(std::move(cond));
    }
  }
  conditions.clear();
  for (auto& cond : equal_conditions) {
    conditions.push_back(std::move(cond));
  }
  for (auto& cond : other_conditions) {
    conditions.push_back(std::move(cond));
  }
}

}  // namespace

void sirius_physical_hash_join::confirm_unique_build_keys(scan_pins const& serving)
{
  if (unique_build_pins.empty()) { return; }
  unique_build_keys = std::ranges::all_of(unique_build_pins, [&](auto const& pin) {
    auto const found = serving.find(pin.table_index);
    if (found == serving.end() || !found->second) { return false; }
    return std::ranges::any_of(
      pin.snapshots, [&](auto const& snapshot) { return snapshot.lock() == found->second; });
  });
}

sirius_physical_hash_join::sirius_physical_hash_join(
  duckdb::LogicalOperator& op,
  duckdb::unique_ptr<sirius_physical_operator> left,
  duckdb::unique_ptr<sirius_physical_operator> right,
  duckdb::vector<sirius::join_condition> cond,
  duckdb::JoinType join_type,
  const duckdb::vector<std::size_t>& left_projection_map_arg,
  const duckdb::vector<std::size_t>& right_projection_map_arg,
  duckdb::vector<sirius::logical_type> delim_types,
  std::size_t estimated_cardinality,
  uint64_t max_build_hash_table_bytes,
  dynamic_filter_publish_plan dynamic_filter_plan,
  uint64_t hash_partition_bytes,
  uint64_t max_broadcast_join_size,
  dynamic_filter_stats* dynamic_filter_stats_sink)
  : sirius_physical_partition_consumer_operator(SiriusPhysicalOperatorType::HASH_JOIN,
                                                sirius::from_duckdb_vec(op.types),
                                                estimated_cardinality),
    conditions(std::move(cond)),
    join_type(join_type),
    delim_types(std::move(delim_types)),
    _dynamic_filter_session(std::move(dynamic_filter_plan), dynamic_filter_stats_sink)
{
  // Backstop for the planner's screen: throwing here still lands in plan generation, which falls
  // back to CPU, rather than aborting the query from execute().
  if (!is_join_type_supported(join_type)) {
    throw duckdb::NotImplementedException("sirius_physical_hash_join: unsupported join type: " +
                                          duckdb::JoinTypeToString(join_type));
  }

  auto left_projection_map  = left_projection_map_arg;
  auto right_projection_map = right_projection_map_arg;
  materialize_expression_join_keys(
    conditions, left, right, left_projection_map, right_projection_map);

  _max_build_hash_table_bytes = max_build_hash_table_bytes;
  _hash_partition_bytes       = hash_partition_bytes;
  _max_broadcast_join_size    = max_broadcast_join_size;

  // Route mixed null-safe keys to a NULL_EQUAL predicate; plain `=` remains a hash key.
  bool const wants_routing   = wants_null_safe_routing(conditions, join_type);
  bool const route_null_safe = wants_routing && null_safe_keys_are_ast_routable(conditions);

  // Defensive backstop: never silently apply UNEQUAL semantics to a null-safe key.
  if (wants_routing && !route_null_safe) {
    throw std::runtime_error(
      "sirius_physical_hash_join: a null-safe (IS NOT DISTINCT FROM) key mixed with a plain `=` "
      "key carries an expression the cuDF AST cannot express (it only casts to INT64/UINT64/"
      "FLOAT64), so it cannot be routed into the mixed-join predicate");
  }
  reorder_join_conditions(conditions, route_null_safe);

  // `this->`: the parameter of the same name is moved-from.
  mark_is_correlated_ =
    conditions_are_correlated_mark(conditions, join_type, this->delim_types.size());

  // Backstop for the planner's screen; reaching here would silently give the null-safe key
  // NULL != NULL semantics.
  if (join_type == duckdb::JoinType::MARK && mark_join_mixes_null_safe_keys(conditions) &&
      !mark_is_correlated_) {
    throw duckdb::NotImplementedException(
      "sirius_physical_hash_join: MARK join mixing a null-safe (IS NOT DISTINCT FROM) key with a "
      "plain key is not supported");
  }

  // Pure null-safe hash keys use EQUAL; any plain hash key requires UNEQUAL. Routed
  // null-safe keys get their semantics from NULL_EQUAL instead.
  compare_nulls_ = cudf::null_equality::UNEQUAL;
  if (join_type == duckdb::JoinType::MARK) {
    // All-null-safe MARK takes EQUAL and emits definite marks; a correlated MARK takes EQUAL and
    // applies its IN key's NULL rule per group (resolve_correlated_mark_join_result). Any other
    // MARK keeps UNEQUAL and the three-valued IN/EXISTS reconstruction, which assumes a NULL key
    // never matches.
    mark_is_null_safe_ = all_keys_null_safe(conditions);
    if (mark_is_null_safe_ || mark_is_correlated_) { compare_nulls_ = cudf::null_equality::EQUAL; }
  } else {
    bool saw_null_safe   = false;
    bool saw_plain_equal = false;
    for (auto const& cond : conditions) {
      if (cond.comparison == sirius::comparison_type::equal) {
        saw_plain_equal = true;
      } else if (cond.comparison == sirius::comparison_type::not_distinct_from) {
        saw_null_safe = true;
      }
    }
    if (saw_null_safe && !saw_plain_equal) { compare_nulls_ = cudf::null_equality::EQUAL; }
  }

  _dynamic_filter_stats = dynamic_filter_stats_sink;

  children.push_back(std::move(left));
  children.push_back(std::move(right));

  auto& lhs_input_types = children[0]->get_types();

  if (left_projection_map.empty()) {
    lhs_output_columns.col_idxs.reserve(lhs_input_types.size());
    for (std::size_t i = 0; i < lhs_input_types.size(); i++) {
      lhs_output_columns.col_idxs.emplace_back(static_cast<cudf::size_type>(i));
    }
  } else {
    lhs_output_columns.col_idxs.reserve(left_projection_map.size());
    for (auto& col_idx : left_projection_map) {
      if (col_idx < lhs_input_types.size()) {
        lhs_output_columns.col_idxs.emplace_back(static_cast<cudf::size_type>(col_idx));
      } else {
        printf("WARNING:In sirius_physical_hash_join: left_projection_map index out of range");
      }
    }
  }

  for (auto& lhs_col : lhs_output_columns.col_idxs) {
    auto& lhs_col_type = lhs_input_types[lhs_col];
    lhs_output_columns.col_types.push_back(lhs_col_type);
  }

  auto& rhs_input_types = children[1]->get_types();

  if (right_projection_map.empty()) {
    rhs_output_columns.col_idxs.reserve(rhs_input_types.size());
    for (std::size_t i = 0; i < rhs_input_types.size(); i++) {
      rhs_output_columns.col_idxs.emplace_back(static_cast<cudf::size_type>(i));
    }
  } else {
    rhs_output_columns.col_idxs.reserve(right_projection_map.size());
    for (auto& col_idx : right_projection_map) {
      if (col_idx < rhs_input_types.size()) {
        rhs_output_columns.col_idxs.emplace_back(static_cast<cudf::size_type>(col_idx));
      } else {
        printf("WARNING:In sirius_physical_hash_join: right_projection_map index out of range");
      }
    }
  }

  for (auto& rhs_col : rhs_output_columns.col_idxs) {
    auto& rhs_col_type = rhs_input_types[rhs_col];
    rhs_output_columns.col_types.push_back(rhs_col_type);
  }

  for (auto const& condition : conditions) {
    if (condition.comparison != sirius::comparison_type::equal &&
        condition.comparison != sirius::comparison_type::not_distinct_from) {
      continue;
    }
    auto const& left_ref  = condition.left->get<sirius::ast::reference>();
    auto const& right_ref = condition.right->get<sirius::ast::reference>();
    auto const type       = sirius::require_cudf_type(left_ref.return_type());
    if (type != sirius::require_cudf_type(right_ref.return_type())) {
      throw duckdb::NotImplementedException("Join key operands must have matching physical types");
    }
    bool const hash_key = is_hash_equality_key(condition.comparison, route_null_safe);
    // A correlated MARK partitions on its correlation keys alone, so a group never spans
    // partitions.
    if (!mark_is_correlated_ || &condition != &conditions.back()) {
      _prepared_keys.push_back({static_cast<cudf::size_type>(left_ref.column_index),
                                static_cast<cudf::size_type>(right_ref.column_index),
                                type,
                                hash_key});
    }
    if (!hash_key) { continue; }
    is_all_inequality_join = false;
    ++num_equality_conditions;
    left_key_col_indices.push_back(left_ref.column_index);
    right_key_col_indices.push_back(right_ref.column_index);
    _hash_key_types.push_back(type);
  }

  // Mixed join: has at least one equality condition (for hashing) and at least one inequality
  // condition (for the binary predicate).
  if (!is_all_inequality_join && (num_equality_conditions < conditions.size())) {
    // The join-wide NULL rule of a MARK join has no mixed-join form. A correlated MARK's rule is
    // per group, and its inequality IN key is the predicate.
    if (join_type == duckdb::JoinType::MARK && !mark_is_correlated_) {
      throw std::runtime_error(
        "sirius_physical_hash_join: MARK join with mixed (equality + inequality) conditions is not "
        "supported");
    }
    _join_mode = HASH_JOIN_MODE::MIXED_JOIN;
  }
};

//===--------------------------------------------------------------------===//
// Pipeline Construction
//===--------------------------------------------------------------------===//
void sirius_physical_hash_join::build_join_pipelines(pipeline::sirius_pipeline& current,
                                                     pipeline::sirius_meta_pipeline& meta_pipeline,
                                                     sirius_physical_operator& op)
{
  auto& state = meta_pipeline.get_state();
  state.add_pipeline_operator(current, op);

  // Plan-time wrap_join inserted CONCAT_build → PARTITION_build → original_build as
  // op.children[1]. Use CONCAT_build as the build_meta sink (not `op`) to avoid a
  // redundant [op] build pipeline, and recurse past it so CONCAT_build's own
  // build_pipelines doesn't create a duplicate sink meta.
  auto& build_child = *op.children[1];
  D_ASSERT(build_child.is_sink());
  D_ASSERT(!build_child.children.empty());
  auto& build_meta = meta_pipeline.create_child_meta_pipeline(current, build_child);
  build_meta.build(*build_child.children[0]);

  op.children[0]->build_pipelines(current, meta_pipeline);

  switch (op.type) {
    case SiriusPhysicalOperatorType::POSITIONAL_JOIN:
      throw not_implemented_exception("POSITIONAL_JOIN is not implemented yet");
    case SiriusPhysicalOperatorType::CROSS_PRODUCT:
      throw not_implemented_exception("CROSS_PRODUCT is not implemented yet");
    default: break;
  }
}

void sirius_physical_hash_join::build_pipelines(pipeline::sirius_pipeline& current,
                                                pipeline::sirius_meta_pipeline& meta_pipeline)
{
  // is_sink() is true iff the tree parent is a sink parent (PARTITION or DENSE_COUNT_JOIN);
  // otherwise HJ contributes to the downstream chain's pipeline as its source.
  pipeline::sirius_meta_pipeline* host_meta;
  pipeline::sirius_pipeline* host_current;
  if (is_sink()) {
    auto& sink_meta = meta_pipeline.create_child_meta_pipeline(current, *this);
    host_meta       = &sink_meta;
    host_current    = sink_meta.get_base_pipeline().get();
  } else {
    meta_pipeline.get_state().add_pipeline_operator(current, *this);
    host_meta    = &meta_pipeline;
    host_current = &current;
  }

  // Both sides feed HJ through plan-gen CONCAT wraps. Create a child meta per side (each
  // a CONCAT-sink single-op pipeline) and recurse past the CONCAT so it doesn't
  // redundantly create its own meta.
  D_ASSERT(children.size() == 2);
  auto& build_child = *children[1];
  D_ASSERT(build_child.is_sink());
  D_ASSERT(!build_child.children.empty());
  auto& build_meta = host_meta->create_child_meta_pipeline(*host_current, build_child);
  build_meta.build(*build_child.children[0]);

  auto& probe_child = *children[0];
  D_ASSERT(probe_child.is_sink());
  D_ASSERT(!probe_child.children.empty());
  auto& probe_meta = host_meta->create_child_meta_pipeline(*host_current, probe_child);
  probe_meta.build(*probe_child.children[0]);
}

build_probe_decision select_build_probe_action(std::vector<build_probe_slot_view> const& slots,
                                               bool probe_finished)
{
  if (slots.empty()) { return {build_probe_action::none, std::nullopt}; }

  // 1. Prefer starting a build: the first NOT_BUILT partition that has both its (concat-folded)
  //    build batch and a probe batch. The scheduling task builds that partition's hash table and
  //    probes its first batch together.
  for (std::size_t p = 0; p < slots.size(); ++p) {
    auto const& s = slots[p];
    if (s.state == BUILD_HASH_TABLE_STATE::NOT_BUILT && s.has_build_batch && s.has_probe_batch) {
      return {build_probe_action::schedule_build, p};
    }
  }
  // 2. Otherwise probe an already-built partition that has probe data waiting.
  for (std::size_t p = 0; p < slots.size(); ++p) {
    auto const& s = slots[p];
    if (s.state == BUILD_HASH_TABLE_STATE::BUILT && s.has_probe_batch) {
      return {build_probe_action::schedule_probe, p};
    }
  }
  // 3. No schedulable work right now. A slot only keeps the operator "waiting" while the probe
  //    side could still deliver more data for it:
  //      - NOT_BUILT with no build batch yet always waits on the build producer, regardless of
  //        probe_finished (its build hasn't even arrived).
  //      - NOT_BUILT-with-build-but-no-probe (a broadcast orphan) and BUILT-and-drained slots
  //        wait on the probe producer only until probe_finished -- after that they have nothing
  //        left to do, whether or not they have been torn down yet (teardown is a resource-release
  //        side effect handled by reclaim_build_only_slots_if_probe_complete / finalize, not a
  //        precondition for reporting completion here).
  //      - SCHEDULING/SCHEDULED means a task is in flight for that slot; treated as still-active so
  //        completion can never be reported while a task could still be running against it.
  //    These wait actions name no partition (the caller waits on the port's single upstream
  //    producer, shared by all partitions).
  bool waiting_on_build = false;
  bool waiting_on_probe = false;
  for (auto const& s : slots) {
    switch (s.state) {
      case BUILD_HASH_TABLE_STATE::DESTROYED: continue;
      case BUILD_HASH_TABLE_STATE::NOT_BUILT:
        if (!s.has_build_batch) {
          waiting_on_build = true;
        } else if (!s.has_probe_batch && !probe_finished) {
          waiting_on_probe = true;
        }
        continue;
      case BUILD_HASH_TABLE_STATE::BUILT:
        if (!s.has_probe_batch && !probe_finished) { waiting_on_probe = true; }
        continue;
      case BUILD_HASH_TABLE_STATE::SCHEDULING:
      case BUILD_HASH_TABLE_STATE::SCHEDULED: waiting_on_probe = true; continue;
    }
  }
  if (waiting_on_build) { return {build_probe_action::wait_for_build, std::nullopt}; }
  if (waiting_on_probe) { return {build_probe_action::wait_for_probe, std::nullopt}; }
  return {build_probe_action::none, std::nullopt};
}

build_probe_decision select_kept_build_action(std::vector<build_probe_slot_view> const& slots)
{
  if (slots.empty()) { return {build_probe_action::none, std::nullopt}; }
  for (std::size_t p = 0; p < slots.size(); ++p) {
    auto const& s = slots[p];
    if (s.state == BUILD_HASH_TABLE_STATE::NOT_BUILT && s.has_build_batch && s.has_probe_batch) {
      return {build_probe_action::schedule_build, p};
    }
  }
  for (std::size_t p = 0; p < slots.size(); ++p) {
    auto const& s = slots[p];
    if (s.state == BUILD_HASH_TABLE_STATE::BUILT && s.has_probe_batch) {
      return {build_probe_action::schedule_probe, p};
    }
  }
  // A slot's rows go out in the task the match tracker makes ready, which destroys the slot.
  // Until then the slot is in flight, also once the probe pipeline has finished.
  bool waiting_on_build = false;
  bool waiting_on_probe = false;
  for (auto const& s : slots) {
    switch (s.state) {
      case BUILD_HASH_TABLE_STATE::DESTROYED: continue;
      case BUILD_HASH_TABLE_STATE::NOT_BUILT:
        if (!s.has_build_batch) {
          waiting_on_build = true;
        } else {
          waiting_on_probe = true;
        }
        continue;
      case BUILD_HASH_TABLE_STATE::BUILT:
      case BUILD_HASH_TABLE_STATE::SCHEDULING:
      case BUILD_HASH_TABLE_STATE::SCHEDULED: waiting_on_probe = true; continue;
    }
  }
  if (waiting_on_build) { return {build_probe_action::wait_for_build, std::nullopt}; }
  if (waiting_on_probe) { return {build_probe_action::wait_for_probe, std::nullopt}; }
  return {build_probe_action::none, std::nullopt};
}

//===----------------------------------------------------------------------===//
// Hash-join partition strategy. Batch-pair scheduling lives in join_cross_schedule.cpp.
//===----------------------------------------------------------------------===//

partition_strategy compute_hash_join_partition_strategy(uint64_t total_bytes,
                                                        std::optional<uint64_t> total_rows,
                                                        bool is_build_side,
                                                        bool build_foldable,
                                                        std::vector<int> const& active_gpu_ids,
                                                        std::size_t single_partition_rotation,
                                                        uint64_t hash_partition_bytes,
                                                        uint64_t max_build_hash_table_bytes,
                                                        uint64_t max_build_probe_resident_bytes,
                                                        uint64_t max_broadcast_join_size,
                                                        duckdb::JoinType join_type,
                                                        HASH_JOIN_MODE join_mode,
                                                        double estimated_probe_to_build_ratio,
                                                        std::optional<uint64_t> resident_bytes,
                                                        bool kept_build_streaming,
                                                        bool correlated_mark,
                                                        bool right_may_stream)
{
  // Without a GPU list (engine-free tests) plan as a single GPU and leave partitions unpinned.
  int const num_gpus = std::max(1, static_cast<int>(active_gpu_ids.size()));

  // A STANDARD join builds its hash table within each task, so a lone partition can follow input
  // locality. A join that records matches cannot: it keeps the record of a batch on one GPU
  // across the batch's tasks (see sirius_physical_hash_join::records_matches).
  auto const lone_standard_partition = [&] {
    bool const records_matches =
      sirius_physical_hash_join::records_probe_matches(join_type) ||
      sirius_physical_hash_join::records_build_matches(join_type, kept_build_streaming);
    return records_matches ? partition_placement::round_robin(
                               1, select_gpu_subset(active_gpu_ids, 1, single_partition_rotation))
                           : partition_placement::unpinned(1);
  };

  int const natural = natural_num_partitions(total_bytes, hash_partition_bytes, num_gpus);

  // Only the build side can drive broadcast / BUILD_PROBE. Right-family joins are probe-driven
  // (probe partition sizes the join), so they always take the plain STANDARD natural count.
  if (!is_build_side) {
    return partition_strategy{natural,
                              /*broadcast=*/false,
                              /*build_probe=*/false,
                              natural == 1 ? lone_standard_partition()
                                           : partition_placement::round_robin(
                                               static_cast<std::size_t>(natural), active_gpu_ids)};
  }

  // MARK partitions like SEMI: a null-propagating MARK's global build facts are observed while the
  // build is hash-partitioned (see observe_partitioned_build_batch).
  bool const is_right_family = join_type == duckdb::JoinType::RIGHT ||
                               join_type == duckdb::JoinType::RIGHT_SEMI ||
                               join_type == duckdb::JoinType::RIGHT_ANTI;
  bool const is_mixed      = join_mode == HASH_JOIN_MODE::MIXED_JOIN;
  bool const is_full_outer = join_type == duckdb::JoinType::OUTER;
  // A build-driven RIGHT join streams its probe and emits unmatched build rows once per partition,
  // so its build must not be replicated.
  bool const streams_right = right_may_stream && join_type == duckdb::JoinType::RIGHT;
  uint64_t const small     = partition_small_table_bytes(num_gpus);

  if (kept_build_streaming) {
    if (!build_foldable) {
      throw std::logic_error("kept-build hash join requires a build-side CONCAT");
    }
    auto const per_partition = [](uint64_t total, int partitions) {
      auto const p = static_cast<uint64_t>(partitions);
      return total / p + (total % p != 0);
    };
    int num_partitions = std::max(1, std::min(natural, num_gpus));
    bool const within_budgets =
      total_rows &&
      memory::saturating_mul(per_partition(*total_rows, num_partitions),
                             config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW) <
        max_build_hash_table_bytes &&
      per_partition(resident_bytes.value_or(total_bytes), num_partitions) <
        max_build_probe_resident_bytes;
    if (!within_budgets) { num_partitions = std::max(num_partitions, natural); }
    // Keep each folded partition well inside cudf::size_type, leaving room for hash skew.
    if (total_rows) {
      constexpr uint64_t fold_rows = std::numeric_limits<cudf::size_type>::max() / 2;
      num_partitions = std::max(num_partitions, static_cast<int>(*total_rows / fold_rows + 1));
    }
    auto placement = num_partitions == 1
                       ? partition_placement::round_robin(
                           1, select_gpu_subset(active_gpu_ids, 1, single_partition_rotation))
                       : partition_placement::round_robin(static_cast<std::size_t>(num_partitions),
                                                          active_gpu_ids);
    return partition_strategy{num_partitions, false, true, std::move(placement)};
  }

  // Broadcast candidacy. A build is a candidate when it is below the small-table threshold, OR
  // below max_broadcast_join_size while the probe side is large relative to the build (replicating
  // the build avoids shuffling a much larger probe across GPUs).
  bool const broadcast_candidate =
    !streams_right && (total_bytes < small ||
                       (total_bytes < max_broadcast_join_size &&
                        estimated_probe_to_build_ratio >= static_cast<double>(num_gpus) * 1.25));

  // Admission sizes one folded build per GPU. Broadcast charges the whole build; otherwise use
  // rounded-up averages. Hash skew and cuco capacity rounding can exceed these estimates.
  int const build_probe_partitions = std::max(1, std::min(natural, num_gpus));
  auto const per_gpu               = [&](uint64_t total) {
    auto const partitions = static_cast<uint64_t>(build_probe_partitions);
    return broadcast_candidate ? total : total / partitions + (total % partitions != 0);
  };
  // A correlated MARK slot holds up to three tables over its rows and a copy of up to its whole
  // build (see the declaration).
  uint64_t const tables_per_row = correlated_mark ? 3 : 1;
  uint64_t const build_copies   = correlated_mark ? 2 : 1;
  uint64_t const per_gpu_build_bytes =
    memory::saturating_mul(per_gpu(resident_bytes.value_or(total_bytes)), build_copies);
  uint64_t const per_gpu_table_bytes_est =
    total_rows
      ? memory::saturating_mul(memory::saturating_mul(per_gpu(*total_rows), tables_per_row),
                               config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW)
      : std::numeric_limits<uint64_t>::max();
  // Bounding the full row count prevents an oversized concat even when every key hashes to one
  // partition. Unknown counts cannot establish either the hash-table estimate or this limit.
  bool const fold_rows_fit =
    total_rows && *total_rows <= static_cast<uint64_t>(std::numeric_limits<cudf::size_type>::max());
  bool build_probe = fold_rows_fit && per_gpu_table_bytes_est < max_build_hash_table_bytes &&
                     per_gpu_build_bytes < max_build_probe_resident_bytes && build_foldable &&
                     (streams_right || !is_right_family) && !is_mixed && !is_full_outer;

  bool const broadcast = broadcast_candidate && build_probe;

  // BUILD_PROBE runs at the count its eligibility was measured at; broadcast takes one partition
  // per GPU; everything else the natural count.
  if (broadcast) {
    auto placement = partition_placement::one_per_device(active_gpu_ids);
    return partition_strategy{
      static_cast<int>(placement.num_partitions()), broadcast, build_probe, std::move(placement)};
  }
  int num_partitions = build_probe ? build_probe_partitions : natural;
  if (streams_right && !build_probe && total_rows) {
    // A join that counts its build matches folds each build partition whole: keep each fold well
    // inside cudf::size_type on average, as a kept build's is. Hash skew can still pass the limit;
    // CONCAT then throws. The probe is never folded: its batches pair with the build's.
    constexpr uint64_t fold_rows = std::numeric_limits<cudf::size_type>::max() / 2;
    num_partitions = std::max(num_partitions, static_cast<int>(*total_rows / fold_rows + 1));
  }
  // A lone BUILD_PROBE partition picks its GPU by rotation so several small joins in one query
  // spread across GPUs instead of all landing on the first. For STANDARD see
  // lone_standard_partition.
  auto placement = build_probe && num_partitions == 1
                     ? partition_placement::round_robin(
                         1, select_gpu_subset(active_gpu_ids, 1, single_partition_rotation))
                     : (!build_probe && num_partitions == 1
                          ? lone_standard_partition()
                          : partition_placement::round_robin(
                              static_cast<std::size_t>(num_partitions), active_gpu_ids));
  return partition_strategy{num_partitions, broadcast, build_probe, std::move(placement)};
}

std::optional<std::size_t> sirius_physical_hash_join::consumed_primary_input_bytes() const
{
  // Only the unweighted BUILD_PROBE count is published; see probe_bytes_are_unweighted().
  if (!probe_bytes_are_unweighted()) { return std::nullopt; }
  // Read live completion state so drain-phase polls cannot observe a stale latch.
  auto const* build = try_get_port("build");
  if (build == nullptr || !build->src_pipeline || !build->src_pipeline->is_pipeline_finished()) {
    return std::nullopt;
  }
  return _whole_probe_bytes.load(std::memory_order_relaxed);
}

void sirius_physical_hash_join::note_probe_bytes_counted(uint64_t batch_id, std::size_t bytes)
{
  std::lock_guard<std::mutex> lg(_probe_bytes_mutex);
  if (!_counted_probe_batch_ids.insert(batch_id).second) { return; }
  _whole_probe_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

partition_strategy sirius_physical_hash_join::get_partition_strategy(
  const partition_sizing_input& in)
{
  std::lock_guard<std::mutex> lg(op_state_mutex);
  // A kept build may have switched to a whole probe after measurement.
  // Publish the mode and the side that must arrive whole under the same state lock.
  if (!in.is_build_side) { set_kept_build_streaming(false); }
  const std::size_t probe_card_est = children.size() > 0 ? children[0]->estimated_cardinality : 0;
  std::size_t build_card_est       = children.size() > 1 ? children[1]->estimated_cardinality : 0;
  build_card_est                   = std::max(build_card_est, 1UL);
  const double estimated_probe_to_build_ratio =
    static_cast<double>(probe_card_est) / build_card_est;
  // Unnumbered operators (unit-test fixtures) have no id to rotate by.
  std::size_t const rotation = operator_id != invalid_operator_id ? operator_id : 0;
  auto const strategy        = compute_hash_join_partition_strategy(in.total_bytes,
                                                             in.measured_rows,
                                                             in.is_build_side,
                                                             in.build_foldable,
                                                             active_gpu_ids(),
                                                             rotation,
                                                             _hash_partition_bytes,
                                                             _max_build_hash_table_bytes,
                                                             max_build_probe_resident_bytes,
                                                             _max_broadcast_join_size,
                                                             join_type,
                                                             _join_mode,
                                                             estimated_probe_to_build_ratio,
                                                             in.resident_bytes,
                                                             kept_build_streaming(),
                                                             mark_is_correlated(),
                                                             _right_may_stream);

  // A hash-partitioned MARK build: marks use the join-wide build observation.
  if (join_type == duckdb::JoinType::MARK && in.is_build_side) {
    _mark_build_partitioned.store(!strategy.broadcast && strategy.num_partitions > 1,
                                  std::memory_order_release);
  }

  if (strategy.build_probe) {
    _join_mode = HASH_JOIN_MODE::BUILD_PROBE;
    // One hash-table slot per partition. Elements are non-movable (atomic build_state), so build a
    // fresh right-sized vector and move-assign it (steals the buffer, no element moves).
    _partition_build_states =
      std::vector<per_partition_build_state>(static_cast<std::size_t>(strategy.num_partitions));
  }
  if (strategy.broadcast) { _broadcast = true; }

  // Pre-size the build and probe input repositories so every partition slot exists before batches
  // arrive. Gated on > 1 (a single partition needs no growth).
  if (strategy.num_partitions > 1) {
    auto const parts = static_cast<std::size_t>(strategy.num_partitions);
    for (std::string_view const port_id :
         {std::string_view{"build"}, std::string_view{"default"}}) {
      auto* p = get_port(port_id);
      if (p != nullptr && p->repo != nullptr && parts > p->repo->num_partitions()) {
        p->repo->set_num_partitions(parts);
      }
    }
  }

  const char* join_mode_str = _join_mode == HASH_JOIN_MODE::BUILD_PROBE  ? "BUILD_PROBE"
                              : _join_mode == HASH_JOIN_MODE::MIXED_JOIN ? "MIXED_JOIN"
                                                                         : "STANDARD";

  uint64_t const est_table_bytes =
    in.measured_rows
      ? memory::saturating_mul(*in.measured_rows, config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW)
      : std::numeric_limits<uint64_t>::max();
  SIRIUS_LOG_DEBUG(
    "sirius_physical_hash_join id {} partition strategy: {} partitions ({} GPUs), build side {} "
    "bytes, {} rows{}, estimated hash table {} bytes. Join Type: {}. Join Mode: {}{} {}. "
    "build_card_est {} probe_card_est {} placement {}",
    this->get_operator_id(),
    strategy.num_partitions,
    num_gpus(),
    in.total_bytes,
    in.measured_rows.value_or(0),
    (in.measured_rows ? "" : " (rows-unmeasured)"),
    est_table_bytes,
    duckdb::JoinTypeToString(join_type),
    join_mode_str,
    (kept_build_streaming() ? " (kept build)" : ""),
    (strategy.broadcast ? " [broadcast]" : ""),
    build_card_est,
    probe_card_est,
    strategy.placement.to_string());
  return strategy;
}

bool sirius_physical_hash_join::is_build_probe_mode()
{
  std::lock_guard<std::mutex> lg(op_state_mutex);
  return _join_mode == HASH_JOIN_MODE::BUILD_PROBE;
}

bool sirius_physical_hash_join::publishes_dynamic_filters() const
{
  // Replica restriction completes before execution; the plan is immutable afterward.
  return _dynamic_filter_session.plan().enabled();
}

void sirius_physical_hash_join::set_build_arrives_whole(bool arrives_whole)
{
  std::lock_guard<std::mutex> lg(op_state_mutex);
  _build_arrives_whole = arrives_whole;
}

void sirius_physical_hash_join::enable_build_counts(
  build_count_spec spec, duckdb::vector<sirius::logical_type> output_types)
{
  if (join_type != duckdb::JoinType::RIGHT || is_mixed_join() || output_types.size() != 2 ||
      spec.build_key < 0 ||
      static_cast<std::size_t>(spec.build_key) >= children[1]->get_types().size()) {
    throw std::logic_error("only a streamable equi RIGHT hash join can count its build matches");
  }
  lhs_output_columns = {};
  rhs_output_columns = {{spec.build_key}, {children[1]->get_types()[spec.build_key]}};
  types              = std::move(output_types);
  set_physical_types({});
  _build_counts = spec;
}

std::vector<build_probe_slot_view> sirius_physical_hash_join::snapshot_build_probe_slots()
{
  auto* build_port = get_port("build");
  auto* probe_port = get_port("default");
  if (!build_port || !probe_port) {
    throw std::runtime_error(
      "In sirius_physical_hash_join:snapshot_build_probe_slots: missing expected ports in "
      "operator " +
      std::to_string(this->get_operator_id()));
  }
  std::vector<build_probe_slot_view> slots(_partition_build_states.size());
  for (std::size_t p = 0; p < _partition_build_states.size(); ++p) {
    slots[p].state = _partition_build_states[p].build_state.load(std::memory_order_acquire);
    slots[p].has_build_batch = build_port->repo->size(p) > 0;
    slots[p].has_probe_batch = probe_port->repo->size(p) > 0;
  }
  return slots;
}

std::vector<std::size_t> build_probe_slots_to_reclaim(
  std::vector<build_probe_slot_view> const& slots, bool probe_finished)
{
  std::vector<std::size_t> candidates;
  if (!probe_finished) { return candidates; }
  for (std::size_t p = 0; p < slots.size(); ++p) {
    auto const& slot = slots[p];
    if (slot.state == BUILD_HASH_TABLE_STATE::NOT_BUILT && slot.has_build_batch &&
        !slot.has_probe_batch) {
      candidates.push_back(p);
    }
  }
  return candidates;
}

void sirius_physical_hash_join::reclaim_build_only_slots_if_probe_complete(bool probe_finished)
{
  if (!probe_finished) { return; }
  auto* build_port = get_port("build");
  auto* probe_port = get_port("default");
  for (auto const partition :
       build_probe_slots_to_reclaim(snapshot_build_probe_slots(), probe_finished)) {
    discard_build_partition(*build_port->repo, partition);
    _partition_build_states[partition].build_state.store(BUILD_HASH_TABLE_STATE::DESTROYED,
                                                         std::memory_order_release);
  }
}

std::optional<std::size_t> sirius_physical_hash_join::next_unmatched_partition(bool probe_finished)
{
  if (!probe_finished) { return std::nullopt; }
  auto* build_port = get_port("build");
  auto* probe_port = get_port("default");
  for (std::size_t p = 0; p < _partition_build_states.size(); ++p) {
    auto const& slot = _partition_build_states[p];
    if (slot.unmatched_issued.load(std::memory_order_acquire) || probe_port->repo->size(p) > 0) {
      continue;
    }
    auto const state = slot.build_state.load(std::memory_order_acquire);
    if ((state == BUILD_HASH_TABLE_STATE::BUILT &&
         slot.probes_in_flight.load(std::memory_order_acquire) == 0) ||
        (state == BUILD_HASH_TABLE_STATE::NOT_BUILT && build_port->repo->size(p) > 0)) {
      return p;
    }
  }
  return std::nullopt;
}

bool sirius_physical_hash_join::unmatched_rows_pending() const
{
  return std::any_of(
    _partition_build_states.begin(), _partition_build_states.end(), [](auto const& slot) {
      auto const state = slot.build_state.load(std::memory_order_acquire);
      return state == BUILD_HASH_TABLE_STATE::BUILT || state == BUILD_HASH_TABLE_STATE::SCHEDULED ||
             state == BUILD_HASH_TABLE_STATE::SCHEDULING;
    });
}

std::optional<task_creation_hint> sirius_physical_hash_join::get_next_task_hint()
{
  std::lock_guard<std::mutex> lg(op_state_mutex);
  auto* build_port = get_port("build");
  auto* probe_port = get_port("default");
  if (!build_port || !probe_port) {
    throw std::runtime_error(
      "In sirius_physical_hash_join:get_next_task_hint: missing expected ports in operator " +
      std::to_string(this->get_operator_id()));
  }
  if (has_pending_probe_ranges()) { return task_creation_hint{TaskCreationHint::READY, this}; }
  // An empty build produces no PARTITION task, so it cannot negotiate BUILD_PROBE mode. It also
  // leaves no batch for a BUILD_PROBE hash table if the probe partition sized the join first.
  // Only take this path before any build task has been claimed: a consumed nonempty build batch
  // also leaves the repository empty while its hash table is being built.
  // A STANDARD-mode MARK frees consumed build batches, so it also requires that no
  // build batch was ever seen by the cross schedule.
  if (join_type == duckdb::JoinType::MARK && !_mark_build_empty.load(std::memory_order_acquire) &&
      build_port->src_pipeline && build_port->src_pipeline->is_pipeline_finished() &&
      build_port->repo->total_size() == 0 &&
      std::all_of(_partition_build_states.begin(),
                  _partition_build_states.end(),
                  [](auto const& slot) {
                    return slot.build_state.load(std::memory_order_acquire) ==
                           BUILD_HASH_TABLE_STATE::NOT_BUILT;
                  }) &&
      std::all_of(
        _cross.begin(), _cross.end(), [](auto const& c) { return c.build_ids.empty(); })) {
    _mark_build_empty.store(true, std::memory_order_release);
  }
  if (_mark_build_empty.load(std::memory_order_acquire)) {
    if (probe_port->repo->total_size() > 0) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
    if (probe_port->src_pipeline && !probe_port->src_pipeline->is_pipeline_finished()) {
      auto* producer = &probe_port->src_pipeline->get_operators()[0].get();
      return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
    }
    return std::nullopt;
  }
  if (_join_mode == HASH_JOIN_MODE::BUILD_PROBE) {
    // Each partition owns one hash table and runs its own build-then-probe sequence; those
    // sequences interleave (a built partition probes on its GPU while another still builds on a
    // different GPU). Pick the next action from a per-partition snapshot.

    bool const probe_finished =
      probe_port->src_pipeline && probe_port->src_pipeline->is_pipeline_finished();
    // A never-probed kept build still emits every row of a RIGHT_ANTI join.
    if (!streams_right_join() &&
        (!kept_build_streaming() || join_type == duckdb::JoinType::RIGHT_SEMI)) {
      reclaim_build_only_slots_if_probe_complete(probe_finished);
    }
    // A kept-build partition that received no build batch keeps no rows, so its probe batches are
    // dropped unprobed.
    if (kept_build_streaming() && build_port->src_pipeline &&
        build_port->src_pipeline->is_pipeline_finished()) {
      for (std::size_t p = 0; p < _partition_build_states.size(); ++p) {
        auto& state = _partition_build_states[p].build_state;
        if (state.load(std::memory_order_acquire) == BUILD_HASH_TABLE_STATE::NOT_BUILT &&
            build_port->repo->size(p) == 0) {
          state.store(BUILD_HASH_TABLE_STATE::DESTROYED, std::memory_order_release);
        }
        if (state.load(std::memory_order_acquire) == BUILD_HASH_TABLE_STATE::DESTROYED) {
          discard_build_partition(*probe_port->repo, p);
        }
      }
    }
    if (kept_build_streaming()) { close_drained_kept_builds(); }
    auto const decision =
      kept_build_streaming()
        ? select_kept_build_action(snapshot_build_probe_slots())
        : select_build_probe_action(snapshot_build_probe_slots(), probe_finished);
    // A streamed RIGHT partition whose probe tasks have all finished is waiting for its emit
    // task. A build or a probe of another partition is decided first: the build's SCHEDULING claim
    // is made below, and without it the creation pass issues the emit task alone and nothing asks
    // for the other partition again.
    if (streams_right_join() && decision.action != build_probe_action::schedule_build &&
        decision.action != build_probe_action::schedule_probe &&
        next_unmatched_partition(probe_finished)) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
    if (decision.action == build_probe_action::none && streams_right_join() &&
        unmatched_rows_pending()) {
      auto* producer = &probe_port->src_pipeline->get_operators()[0].get();
      return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
    }
    // A slot whose probe tasks have all completed is waiting for its last-step task. A build or
    // a probe of another slot is decided first: its SCHEDULING claim is made here, so that the
    // creation pass issues it together with the last step and the two run side by side.
    if (kept_build_streaming() && decision.action != build_probe_action::schedule_build &&
        decision.action != build_probe_action::schedule_probe && _matches.has_ready()) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
    switch (decision.action) {
      case build_probe_action::schedule_build:
        // Claim this partition's slot so exactly one build task is issued for it. The paired
        // get_next_task_input_data_for_build_probe scans for the SCHEDULING slot and advances it.
        _partition_build_states[decision.partition.value()].build_state.store(
          BUILD_HASH_TABLE_STATE::SCHEDULING, std::memory_order_release);
        return task_creation_hint{TaskCreationHint::READY, this};
      case build_probe_action::schedule_probe:
        return task_creation_hint{TaskCreationHint::READY, this};
      case build_probe_action::wait_for_build: {
        auto* producer = &build_port->src_pipeline->get_operators()[0].get();
        return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
      }
      case build_probe_action::wait_for_probe: {
        auto* producer = &probe_port->src_pipeline->get_operators()[0].get();
        return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
      }
      case build_probe_action::none:
      default:
        // All partitions are torn down: the operator is complete.
        return std::nullopt;
    }
  } else {
    // STANDARD / MIXED_JOIN partial barrier: schedule per-partition build x probe pairs as batches
    // arrive on either side, rather than waiting (via the base FULL-barrier hint) for both upstream
    // pipelines to finish. refresh_cross_schedule also frees fully-consumed batches, so completion
    // (all_ports_empty) converges once both producers finish and every pair has been scheduled.
    auto const finished = refresh_cross_schedule();
    // A null-propagating MARK on a hash-partitioned build computes no mark until the whole build is
    // observed (its build-side PARTITION, and so every partition's folded build, is complete).
    if (mark_waits_for_whole_build() && !finished.second) {
      auto* producer = &build_port->src_pipeline->get_operators()[0].get();
      return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
    }
    // A recorded batch whose pairs have all completed is waiting for its last-step task.
    if (_matches.has_ready()) { return task_creation_hint{TaskCreationHint::READY, this}; }
    switch (
      peek_cross_schedule_kind(_cross, finished.first, finished.second, pairs_wait_for_build())) {
      case cross_schedule_kind::emit_pair: return task_creation_hint{TaskCreationHint::READY, this};
      case cross_schedule_kind::wait_build: {
        auto* producer = &build_port->src_pipeline->get_operators()[0].get();
        return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
      }
      case cross_schedule_kind::wait_probe: {
        auto* producer = &probe_port->src_pipeline->get_operators()[0].get();
        return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
      }
      case cross_schedule_kind::done:
      default: return std::nullopt;
    }
  }
}

std::unique_ptr<operator_data> sirius_physical_hash_join::get_next_task_input_data_for_build_probe()
{
  auto* build_port = get_port("build");
  auto* probe_port = get_port("default");
  if (!build_port || !probe_port) {
    throw std::runtime_error(
      "In sirius_physical_hash_join:get_next_task_input_data_for_build_probe: missing expected "
      "ports in operator " +
      std::to_string(this->get_operator_id()));
  }

  // Every task of partition p carries index p (execute() selects p's hash-table slot from it) and
  // p's device from the placement, so it lands on the GPU holding p's hash table.
  auto const placement = this->placement();

  // Prefer a partition awaiting its build (SCHEDULING, claimed by get_next_task_hint): issue a task
  // carrying that partition's single folded build batch plus its first probe batch. Concurrent
  // input-data calls each claim a distinct SCHEDULING slot because we advance it to SCHEDULED here
  // under op_state_mutex.
  for (std::size_t p = 0; p < _partition_build_states.size(); ++p) {
    if (_partition_build_states[p].build_state.load(std::memory_order_acquire) !=
        BUILD_HASH_TABLE_STATE::SCHEDULING) {
      continue;
    }
    if (build_port->repo->size(p) != 1) {
      throw std::runtime_error(
        "In sirius_physical_hash_join:get_next_task_input_data_for_build_probe: expected exactly 1 "
        "(concat-folded) build batch for partition " +
        std::to_string(p) + " in operator " + std::to_string(this->get_operator_id()));
    }
    std::vector<std::shared_ptr<cucascade::data_batch>> input_batch;
    input_batch.push_back(probe_port->repo->pop_next_data_batch(p));
    input_batch.push_back(build_port->repo->pop_next_data_batch(p));
    if (streams_right_join()) {
      _partition_build_states[p].build_batch = input_batch.back();
      _partition_build_states[p].probes_in_flight.fetch_add(1, std::memory_order_acq_rel);
    }
    // Count in execute() with a blocking accessor because this batch is not observed after pop.
    if (kept_build_streaming()) {
      // The build batch is recorded from its first probe task on.
      _partition_build_states[p].kept_build_batch = input_batch.back();
      _matches.note_pair_issued(join::join_side::build, input_batch.back()->get_batch_id(), p);
    }
    _partition_build_states[p].build_state.store(BUILD_HASH_TABLE_STATE::SCHEDULED,
                                                 std::memory_order_release);
    // Every task of partition p (this build+first-probe and all later probe-only tasks) is stamped
    // with the same device, so they land on the same GPU as p's hash table.
    return std::make_unique<partitioned_operator_data>(std::move(input_batch), p, *placement);
  }

  // After the claimed builds: a hint that claimed a build expects this call to issue it. Were an
  // emit task issued in its place, a creator that makes one task per request would leave that
  // partition SCHEDULING and every later hint waiting.
  if (streams_right_join()) {
    bool const probe_finished =
      probe_port->src_pipeline && probe_port->src_pipeline->is_pipeline_finished();
    if (auto const p = next_unmatched_partition(probe_finished)) {
      auto& slot    = _partition_build_states[*p];
      bool unissued = false;
      if (!slot.unmatched_issued.compare_exchange_strong(unissued, true)) { return nullptr; }
      std::shared_ptr<cucascade::data_batch> build;
      if (slot.build_state.load(std::memory_order_acquire) == BUILD_HASH_TABLE_STATE::NOT_BUILT) {
        // Never probed: every build row is unmatched.
        build = build_port->repo->pop_next_data_batch(*p);
        slot.build_state.store(BUILD_HASH_TABLE_STATE::SCHEDULED, std::memory_order_release);
      } else {
        build = std::move(slot.build_batch);
      }
      if (!build) {
        throw std::runtime_error(
          "In sirius_physical_hash_join:get_next_task_input_data_for_build_probe: no build batch "
          "to emit the unmatched rows of partition " +
          std::to_string(*p) + " in operator " + std::to_string(this->get_operator_id()));
      }
      // The build batch alone, as for a kept-build emit task: it may have spilled while it waited,
      // and only task preparation brings it back to the partition's GPU.
      std::vector<std::shared_ptr<cucascade::data_batch>> input_batch;
      input_batch.push_back(std::move(build));
      return std::make_unique<partitioned_operator_data>(std::move(input_batch), *p, *placement);
    }
  }

  // Otherwise issue a probe-only task for a built partition that still has probe data.
  for (std::size_t p = 0; p < _partition_build_states.size(); ++p) {
    if (_partition_build_states[p].build_state.load(std::memory_order_acquire) !=
          BUILD_HASH_TABLE_STATE::BUILT ||
        probe_port->repo->size(p) == 0) {
      continue;
    }
    std::vector<std::shared_ptr<cucascade::data_batch>> input_batch;
    auto batch = probe_port->repo->pop_next_data_batch(p);
    if (batch) {
      input_batch.push_back(std::move(batch));
      if (kept_build_streaming()) {
        _matches.note_pair_issued(
          join::join_side::build, _partition_build_states[p].kept_build_batch->get_batch_id(), p);
      } else if (streams_right_join()) {
        _partition_build_states[p].probes_in_flight.fetch_add(1, std::memory_order_acq_rel);
      }
    } else {
      SIRIUS_LOG_WARN(
        "In sirius_physical_hash_join:get_next_task_input_data_for_build_probe: expected to pop a "
        "probe batch for partition {} but got none in operator {}",
        p,
        this->get_operator_id());
    }
    return std::make_unique<partitioned_operator_data>(std::move(input_batch), p, *placement);
  }

  if (kept_build_streaming()) {
    if (auto emit = next_kept_build_emit_task()) { return emit; }
    // A kept build has input until its last step is issued (all_ports_empty), so the task creator
    // asks again while its build or probe tasks are in flight. Nothing to issue is the expected
    // answer then.
    if (_matches.unclaimed() != 0) { return nullptr; }
  }

  // A streamed RIGHT join has input until its emit tasks have run (all_ports_empty), so the task
  // creator asks again while probe tasks or an emit task are in flight. Nothing to issue is the
  // expected answer then.
  if (streams_right_join() && unmatched_rows_pending()) { return nullptr; }

  // No SCHEDULING slot and no BUILT slot with probe data. This happens when a hint's READY raced
  // ahead of another task draining the same probe data; there is simply nothing to issue now.
  SIRIUS_LOG_WARN(
    "In sirius_physical_hash_join:get_next_task_input_data_for_build_probe: no schedulable "
    "partition (build/probe already drained) in operator {}",
    this->get_operator_id());
  return nullptr;
}

bool sirius_physical_hash_join::all_ports_empty()
{
  if (!sirius_physical_operator::all_ports_empty()) { return false; }
  if (has_pending_probe_ranges()) { return false; }
  std::lock_guard<std::mutex> lg(op_state_mutex);
  if (streams_right_join()) { return !unmatched_rows_pending(); }
  if (!kept_build_streaming() || _join_mode != HASH_JOIN_MODE::BUILD_PROBE) { return true; }
  // Every build has its last-step task issued or behind it. An issued task is counted by the
  // pipeline, which cannot finish until it completes.
  if (_matches.unclaimed() != 0) { return false; }
  return std::all_of(
    _partition_build_states.begin(), _partition_build_states.end(), [](auto const& slot) {
      auto const state = slot.build_state.load(std::memory_order_acquire);
      return state == BUILD_HASH_TABLE_STATE::DESTROYED || state == BUILD_HASH_TABLE_STATE::BUILT;
    });
}

bool sirius_physical_hash_join::has_pending_probe_ranges()
{
  std::lock_guard<std::mutex> lg(_pending_probe_ranges_mutex);
  return !_pending_probe_ranges.empty();
}

std::unique_ptr<operator_data> sirius_physical_hash_join::next_probe_range_task()
{
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  std::optional<std::size_t> partition;
  cudf::size_type begin = 0;
  cudf::size_type end   = 0;
  {
    std::lock_guard<std::mutex> lg(_pending_probe_ranges_mutex);
    if (_pending_probe_ranges.empty()) { return nullptr; }
    auto& pending = _pending_probe_ranges.back();
    batches       = pending.batches;
    partition     = pending.partition;
    begin         = pending.next_begin;
    end           = pending.ends.front();
    pending.ends.erase(pending.ends.begin());
    pending.next_begin = end;
    if (pending.ends.empty()) { _pending_probe_ranges.pop_back(); }
  }
  if (partition) {
    return std::make_unique<hash_join_probe_range_data>(
      std::move(batches), *partition, *placement(), begin, end);
  }
  return std::make_unique<hash_join_probe_range_data>(std::move(batches), begin, end);
}

void sirius_physical_hash_join::close_drained_kept_builds()
{
  auto* build_port = get_port("build");
  auto* probe_port = get_port("default");
  if (!probe_port->src_pipeline || !probe_port->src_pipeline->is_pipeline_finished()) { return; }
  for (std::size_t p = 0; p < _partition_build_states.size(); ++p) {
    auto& slot = _partition_build_states[p];
    // A probe batch is popped and counted as issued under op_state_mutex, so with the pipeline
    // finished and none left, every probe task of the partition has been issued.
    if (probe_port->repo->size(p) != 0) { continue; }
    auto const state = slot.build_state.load(std::memory_order_acquire);
    if (state == BUILD_HASH_TABLE_STATE::NOT_BUILT && build_port->repo->size(p) == 1) {
      // Never probed: no table is built, and the build's record has no probe task to wait for.
      slot.kept_build_batch = build_port->repo->pop_next_data_batch(p);
      slot.build_state.store(BUILD_HASH_TABLE_STATE::DESTROYED, std::memory_order_release);
    } else if (state != BUILD_HASH_TABLE_STATE::BUILT) {
      continue;
    }
    // Null once the slot's last-step task has taken it.
    if (!slot.kept_build_batch) { continue; }
    _matches.close_issued(join::join_side::build, slot.kept_build_batch->get_batch_id(), p);
  }
}

std::unique_ptr<operator_data> sirius_physical_hash_join::next_kept_build_emit_task()
{
  auto const ready = _matches.claim_ready();
  if (!ready) { return nullptr; }
  auto& slot = _partition_build_states[ready->partition];
  // The task creator drops tasks without batches, so the last step carries the folded build.
  std::vector<std::shared_ptr<cucascade::data_batch>> input_batch;
  input_batch.push_back(std::move(slot.kept_build_batch));
  slot.kept_build_batch.reset();
  // Release the slot's accessor so the task can claim the batch; no probe reads it again.
  slot.build_table = std::nullopt;
  return std::make_unique<hash_join_match_task_data>(std::move(input_batch),
                                                     ready->partition,
                                                     *placement(),
                                                     match_task_kind::last_step,
                                                     join::join_side::build);
}

bool sirius_physical_hash_join::records_probe_of(partition_cross_schedule const& c) const
{
  if (!records_probe_matches()) { return false; }
  // FULL OUTER records its build batches whatever their number, so it has no ordinary task.
  return join_type == duckdb::JoinType::OUTER ? !c.build_ids.empty() : c.build_ids.size() > 1;
}

std::unique_ptr<operator_data> sirius_physical_hash_join::next_last_step_task()
{
  auto const ready = _matches.claim_ready();
  if (!ready) { return nullptr; }
  bool const is_build = ready->side == join::join_side::build;
  auto* port          = get_port(is_build ? "build" : "default");
  // Retained by refresh_cross_schedule for this task: no discard sweep has taken it.
  auto batch = port->repo->pop_data_batch_by_id(ready->batch_id, ready->partition);
  if (!batch) {
    throw std::logic_error("In sirius_physical_hash_join:next_last_step_task: " +
                           std::string(is_build ? "build" : "probe") + " batch " +
                           std::to_string(ready->batch_id) + " of partition " +
                           std::to_string(ready->partition) +
                           " left the repository before its last step in operator " +
                           std::to_string(this->get_operator_id()));
  }
  auto& c = _cross[ready->partition];
  (is_build ? c.build_popped : c.probe_popped).insert(ready->batch_id);
  std::vector<std::shared_ptr<cucascade::data_batch>> input_batch;
  input_batch.push_back(std::move(batch));
  return std::make_unique<hash_join_match_task_data>(std::move(input_batch),
                                                     ready->partition,
                                                     *this->placement(),
                                                     match_task_kind::last_step,
                                                     ready->side);
}

std::pair<bool, bool> sirius_physical_hash_join::refresh_cross_schedule()
{
  auto* probe_port = get_port("default");
  auto* build_port = get_port("build");
  if (probe_port->repo->num_partitions() != build_port->repo->num_partitions()) {
    throw std::runtime_error(
      "In sirius_physical_hash_join:refresh_cross_schedule: number of partitions for probe and "
      "build ports must match in operator " +
      std::to_string(this->get_operator_id()));
  }
  std::size_t const num_partitions = probe_port->repo->num_partitions();
  if (_cross.size() < num_partitions) { _cross.resize(num_partitions); }

  bool const probe_finished =
    probe_port->src_pipeline && probe_port->src_pipeline->is_pipeline_finished();
  bool const build_finished =
    build_port->src_pipeline && build_port->src_pipeline->is_pipeline_finished();

  // Re-poll both ports and merge any newly-arrived batch IDs (first-seen order preserved; the
  // *_seen sets both dedup and keep already-popped IDs from being re-added). A side's per-partition
  // completion is read before its IDs, so a complete side's ID list is final.
  bool any_partition_complete = false;
  for (std::size_t p = 0; p < num_partitions; ++p) {
    auto& c                = _cross[p];
    c.probe_complete       = c.probe_complete || concat_partition_output_complete(*probe_port, p);
    c.build_complete       = c.build_complete || concat_partition_output_complete(*build_port, p);
    any_partition_complete = any_partition_complete || c.probe_complete || c.build_complete;
    merge_cross_schedule_batch_ids(
      c, probe_port->repo->get_batch_ids(p), build_port->repo->get_batch_ids(p));
  }

  // A join that records matches decides a recorded batch's unmatched rows in one more task after
  // the batch's last pair, so the batch stays in its repository, where it stays spillable, until
  // next_last_step_task takes it. Set before the discard sweep below. Probe batches are retained
  // before any pair of their partition is issued: those pairs wait for the build side to be
  // complete. Build batches are recorded from their first pair.
  if (records_matches()) {
    for (std::size_t p = 0; p < num_partitions; ++p) {
      auto& c = _cross[p];
      if ((build_finished || c.build_complete) && records_probe_of(c)) { c.retain_probe = true; }
      if (!records_build_matches()) { continue; }
      c.retain_build = true;
      // With the probe side complete, the number of pairs of each build batch is final. A
      // partition with no probe batch is left to the orphan tasks.
      if ((probe_finished || c.probe_complete) && !c.probe_ids.empty()) {
        for (auto const build_id : c.build_ids) {
          if (c.build_popped.count(build_id) == 0) {
            _matches.close(join::join_side::build, build_id, p, c.probe_ids.size());
          }
        }
      }
    }
  }

  // Non-INNER whole-side invariant: whichever side must be seen whole for this join type must stay
  // a single concat-folded batch once its producer is finished. A regression in
  // sirius_physical_concat that stopped folding would otherwise silently corrupt results, so fail
  // loudly instead. MARK, like SEMI, needs each partition's build whole. A join that records
  // matches takes both sides in several batches, except a join that counts its build matches:
  // several build batches would each emit a count for the same key.
  bool const check_build_whole =
    build_finished &&
    (_build_counts.has_value() ||
     (!records_matches() &&
      (is_left_like(join_type) || join_type == duckdb::JoinType::SEMI ||
       join_type == duckdb::JoinType::ANTI || join_type == duckdb::JoinType::OUTER ||
       join_type == duckdb::JoinType::MARK || kept_build_streaming())));
  // RIGHT/RIGHT_SEMI/RIGHT_ANTI and OUTER.
  bool const check_probe_whole =
    probe_finished && !records_matches() && is_right_family() && !kept_build_streaming();
  bool const check_probe_whole_outer =
    probe_finished && !records_matches() && join_type == duckdb::JoinType::OUTER;
  for (std::size_t p = 0; p < num_partitions; ++p) {
    if (check_build_whole && _cross[p].build_ids.size() > 1) {
      throw std::runtime_error(
        "In sirius_physical_hash_join:refresh_cross_schedule: join type " +
        duckdb::JoinTypeToString(join_type) +
        " requires a single concat-folded build batch, but "
        "partition " +
        std::to_string(p) + " has " + std::to_string(_cross[p].build_ids.size()) +
        " build batches in operator " + std::to_string(this->get_operator_id()));
    }
    // A right-family partition that has no build batch emits nothing, however its probe arrives.
    if ((check_probe_whole_outer || (check_probe_whole && !_cross[p].build_ids.empty())) &&
        _cross[p].probe_ids.size() > 1) {
      throw std::runtime_error(
        "In sirius_physical_hash_join:refresh_cross_schedule: join type " +
        duckdb::JoinTypeToString(join_type) +
        " requires a single concat-folded probe batch, but "
        "partition " +
        std::to_string(p) + " has " + std::to_string(_cross[p].probe_ids.size()) +
        " probe batches in operator " + std::to_string(this->get_operator_id()));
    }
  }

  // Free every fully-consumed batch from its repository. Borrowers of a batch hold their own live
  // shared_ptr across the pop, so this only drops the repo's owning reference.
  if (probe_finished || build_finished || any_partition_complete) {
    for (auto const& d : collect_cross_schedule_discards(_cross, probe_finished, build_finished)) {
      auto* port = d.is_build ? build_port : probe_port;
      port->repo->pop_data_batch_by_id(d.batch_id, d.partition);
    }
  }

  return {probe_finished, build_finished};
}

std::unique_ptr<operator_data> sirius_physical_hash_join::get_next_task_input_data()
{
  // Hold the mutex for the entire operation to prevent concurrent pop/get races. A pop on one
  // thread must not remove a batch that another thread's get expects to find.
  std::lock_guard<std::mutex> lg(op_state_mutex);

  if (auto range_task = next_probe_range_task()) { return range_task; }

  if (_mark_build_empty.load(std::memory_order_acquire)) {
    auto* probe_port = get_port("default");
    for (std::size_t p = 0; p < probe_port->repo->num_partitions(); ++p) {
      if (auto batch = probe_port->repo->pop_next_data_batch(p)) {
        std::vector<std::shared_ptr<cucascade::data_batch>> input_batch;
        input_batch.push_back(std::move(batch));
        auto const placement = this->placement();
        return std::make_unique<partitioned_operator_data>(std::move(input_batch), p, *placement);
      }
    }
    return nullptr;
  }

  if (_join_mode == HASH_JOIN_MODE::BUILD_PROBE) {
    return get_next_task_input_data_for_build_probe();
  }

  // STANDARD / MIXED_JOIN partial barrier: batches on each side arrive progressively. Re-poll both
  // ports, free fully-consumed batches, then schedule the next per-partition (probe, build) pair.
  auto* probe_port = get_port("default");
  auto* build_port = get_port("build");
  if (!probe_port || !build_port) {
    throw std::runtime_error(
      "In sirius_physical_hash_join:get_next_task_input_data: missing expected ports in operator " +
      std::to_string(this->get_operator_id()));
  }

  auto const finished = refresh_cross_schedule();
  // See get_next_task_hint: no mark before the whole null-propagating MARK build is observed.
  if (mark_waits_for_whole_build() && !finished.second) { return nullptr; }
  // Last steps first: each one frees a batch.
  if (auto last_step = next_last_step_task()) { return last_step; }
  bool const recorded = records_matches();
  auto const step     = next_cross_schedule_pair(_cross,
                                             finished.first,
                                             finished.second,
                                             /*complete_build_only=*/pairs_wait_for_build());
  if (step.kind == cross_schedule_kind::emit_pair) {
    auto& c                 = _cross[step.partition];
    uint64_t const probe_id = c.probe_ids[step.probe_idx];
    uint64_t const build_id = c.build_ids[step.build_idx];

    // Always borrow (get, not pop): freeing is handled centrally by refresh_cross_schedule's
    // discard sweep once a batch has been paired with every batch of a finished opposite side.
    auto probe_batch = probe_port->repo->get_data_batch_by_id(probe_id, step.partition);
    auto build_batch = build_port->repo->get_data_batch_by_id(build_id, step.partition);
    if (!probe_batch || !build_batch) {
      throw std::runtime_error(
        "In sirius_physical_hash_join:get_next_task_input_data: expected resident probe and build "
        "batches for a newly-scheduled pair in partition " +
        std::to_string(step.partition) + " of operator " + std::to_string(this->get_operator_id()));
    }

    std::vector<std::shared_ptr<cucascade::data_batch>> input_batch;
    input_batch.reserve(2);
    input_batch.push_back(std::move(probe_batch));  // [0] = probe / "default" / left
    input_batch.push_back(std::move(build_batch));  // [1] = build / "build" / right

    // A join that records matches: the pair records which rows of each preserved side matched,
    // and a recorded batch's unmatched rows follow in a last-step task. A probe batch's number of
    // pairs is final here, because its partition's build side is complete; a build batch's is
    // declared when the probe side completes (refresh_cross_schedule). A LEFT or ANTI join whose
    // build is one batch runs the ordinary task, which decides every probe row at once.
    if (recorded) {
      bool const probe_recorded = records_probe_of(c);
      bool const build_recorded = records_build_matches();
      if (probe_recorded || build_recorded) {
        // One task per build batch: probe batches of the partition that have not met this build
        // batch join the task, which builds the table on the build batch once and probes it with
        // each of them. They join while their bytes fit one partition's worth, so the task's
        // input stays within what a pair of full batches takes. The build batch goes last.
        std::vector<uint64_t> task_probe_ids{probe_id};
        if (shares_build_table()) {
          auto const bytes_of =
            [](cucascade::data_batch const& batch) -> std::optional<std::size_t> {
            auto const ro = batch.try_to_read_only();
            if (!ro || ro->get_data() == nullptr) { return std::nullopt; }
            return ro->get_data()->get_uncompressed_data_size_in_bytes();
          };
          auto build = std::move(input_batch.back());
          input_batch.pop_back();
          if (auto probe_bytes = bytes_of(*input_batch.front())) {
            std::ignore = claim_cross_schedule_probes(c, step.build_idx, [&](std::size_t i) {
              auto batch = probe_port->repo->get_data_batch_by_id(c.probe_ids[i], step.partition);
              if (!batch) { return false; }
              auto const bytes = bytes_of(*batch);
              if (!bytes || *probe_bytes + *bytes > _hash_partition_bytes) { return false; }
              *probe_bytes += *bytes;
              task_probe_ids.push_back(c.probe_ids[i]);
              input_batch.push_back(std::move(batch));
              return true;
            });
          }
          input_batch.push_back(std::move(build));
        }
        for (auto const id : task_probe_ids) {
          if (probe_recorded) {
            _matches.note_pair_issued(join::join_side::probe, id, step.partition);
            _matches.close(join::join_side::probe, id, step.partition, c.build_ids.size());
          }
          if (build_recorded) {
            _matches.note_pair_issued(join::join_side::build, build_id, step.partition);
          }
        }
        return std::make_unique<hash_join_match_task_data>(
          std::move(input_batch), step.partition, *this->placement(), match_task_kind::pair);
      }
    }
    return std::make_unique<partitioned_operator_data>(
      std::move(input_batch), step.partition, *this->placement());
  }

  // No normal pair. If both producers finished, a partition may have batches on one side and an
  // empty opposite side (e.g. a join against an empty table): those survivors are never paired.
  // Emit each survivor as an ordinary two-batch task by SYNTHESIZING the empty opposite batch here,
  // so execute() runs the normal join dispatch unchanged — cuDF NULL-pads the survivor for LEFT /
  // RIGHT / OUTER / ANTI and yields zero rows for INNER / SEMI. Popping the survivor also drains
  // the repo so the pipeline can complete.
  auto const orphan = next_cross_schedule_orphan(_cross, finished.first, finished.second);
  if (orphan.found) {
    auto* present_port = orphan.present_is_build ? build_port : probe_port;
    auto present_batch =
      present_port->repo->pop_data_batch_by_id(orphan.batch_id, orphan.partition);
    if (!present_batch) { return nullptr; }  // already drained by a concurrent caller

    // Synthesize the empty opposite side from the absent child's output schema (children[0] =
    // probe/left, children[1] = build/right), on the surviving batch's device. The absent child's
    // physical sidecar, when it has one, is the carrier schema its batches would have arrived with,
    // so synthesizing from it keeps every output batch of this join agreeing with the carriers the
    // join's own sidecar advertises for that side. The batch's memory space is only reachable
    // through a read-only accessor; take one transiently (shared lock) and release it before
    // handing the idle batch to the task.
    cucascade::memory::memory_space* ms = nullptr;
    {
      auto present_ro = present_batch->to_read_only();
      ms              = present_ro.get_memory_space();
      // An orphaned probe has no later retry, so count it through this blocking accessor.
      if (!orphan.present_is_build) {
        if (auto const* data = present_ro.get_data(); data != nullptr) {
          note_probe_bytes_counted(present_batch->get_batch_id(),
                                   data->get_uncompressed_data_size_in_bytes());
        }
      }
    }
    if (!ms) {
      throw std::runtime_error(
        "In sirius_physical_hash_join:get_next_task_input_data: surviving orphan batch has no "
        "memory space in operator " +
        std::to_string(this->get_operator_id()));
    }
    auto const& absent = orphan.present_is_build ? *children[0]   // absent probe
                                                 : *children[1];  // absent build
    rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{ms->get_device_id()}};
    auto empty_table = absent.has_physical_overrides()
                         ? sirius::make_empty_table(absent.get_physical_types())
                         : sirius::make_empty_table(absent.get_types());
    auto empty_batch =
      make_data_batch(std::move(empty_table), *ms, cudf::get_default_stream(), batch_telemetry());

    std::vector<std::shared_ptr<cucascade::data_batch>> input_batch;
    input_batch.reserve(2);
    if (orphan.present_is_build) {
      input_batch.push_back(std::move(empty_batch));    // [0] = empty probe / "default" / left
      input_batch.push_back(std::move(present_batch));  // [1] = build / "build" / right
    } else {
      input_batch.push_back(std::move(present_batch));  // [0] = probe / "default" / left
      input_batch.push_back(std::move(empty_batch));    // [1] = empty build / "build" / right
    }
    return std::make_unique<partitioned_operator_data>(
      std::move(input_batch), orphan.partition, *this->placement());
  }

  return nullptr;
}

/// Result of prepare_join_keys for a single join side: the key table view and any cast columns
/// that must remain alive.
struct join_side_keys_result {
  // Owned cast columns - kept alive so the table view referencing them remains valid
  std::vector<std::unique_ptr<cudf::column>> owned_cast_columns;
  cudf::table_view keys;
  // Storage for column views used to build the table_view (must outlive the table_view)
  std::vector<cudf::column_view> key_views;
};

/// Select evaluated key columns, restoring only proven compressed carriers. Partitioning uses
/// the same prepared types and restoration contract before hashing. A restored column is a copy
/// allocated from @p mr.
static join_side_keys_result prepare_join_keys(
  const ::cucascade::read_only_data_batch& input_batch,
  const std::vector<cudf::size_type>& key_col_indices,
  const std::vector<cudf::data_type>& key_types,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref())
{
  join_side_keys_result result;
  auto const table = get_cudf_table_view(input_batch);
  for (std::size_t i = 0; i < key_col_indices.size(); ++i) {
    auto const idx = key_col_indices[i];
    if (idx < 0 || idx >= table.num_columns()) {
      throw std::out_of_range("prepare_join_keys: key column is outside the input batch");
    }
    auto const column = table.column(idx);
    auto restored     = restore_prepared_key(column, key_types[i], stream, mr);
    result.key_views.push_back(restored ? restored->view() : column);
    if (restored) { result.owned_cast_columns.push_back(std::move(restored)); }
  }
  result.keys = cudf::table_view(result.key_views);
  return result;
}

// GPU bytes prepare_join_keys allocates for @p input_batch: a copy, in the join's key type, of each
// key column stored in a narrower one. Only fixed-width types are restored (can_restore_to), so
// the size follows from the types and the row count.
static std::size_t restored_key_bytes(const ::cucascade::read_only_data_batch& input_batch,
                                      const std::vector<cudf::size_type>& key_col_indices,
                                      const std::vector<cudf::data_type>& key_types)
{
  auto const table  = get_cudf_table_view(input_batch);
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < key_col_indices.size(); ++i) {
    auto const idx = key_col_indices[i];
    // prepare_join_keys rejects a key outside the batch and a type it cannot restore.
    if (idx < 0 || idx >= table.num_columns()) { continue; }
    auto const column = table.column(idx);
    if (column.type() == key_types[i] || !cudf::is_fixed_width(key_types[i])) { continue; }
    bytes += static_cast<std::size_t>(column.size()) * cudf::size_of(key_types[i]);
    if (column.nullable()) { bytes += cudf::bitmask_allocation_size_bytes(column.size()); }
  }
  return bytes;
}

// A kept build's prepared keys, from their preparation until its slot takes them by moving
// `prepared.owned_cast_columns` out. A build that fails first keeps none of those copies of
// restored key columns: they are freed here, credited as they were paid for. A copy a lease paid
// for is credited to no reservation, since that lease has ended, and a copy the building task was
// charged for is credited to that task.
struct kept_build_keys {
  join_side_keys_result prepared;
  // The space whose lease paid for the copies; null when the building task was charged for them.
  cucascade::memory::memory_space* leased_from;
  ::cuda::stream_ref stream;

  kept_build_keys(join_side_keys_result keys,
                  cucascade::memory::memory_space* lease_space,
                  ::cuda::stream_ref lease_stream)
    : prepared{std::move(keys)}, leased_from{lease_space}, stream{lease_stream}
  {
  }
  kept_build_keys(kept_build_keys const&)            = delete;
  kept_build_keys& operator=(kept_build_keys const&) = delete;
  kept_build_keys(kept_build_keys&&)                 = default;
  kept_build_keys& operator=(kept_build_keys&&)      = delete;

  ~kept_build_keys()
  {
    if (prepared.owned_cast_columns.empty()) { return; }
    // A thread with no reservation attached credits its frees to none as it is, and the scope is
    // not taken there: it would add the thread's tracker entry, a host allocation this destructor
    // could not survive failing.
    auto const* const allocator =
      leased_from == nullptr ? nullptr
                             : leased_from->get_memory_resource_of<cucascade::memory::Tier::GPU>();
    auto const release = allocator != nullptr && allocator->is_stream_tracked(stream)
                           ? std::optional{memory::held_gpu_memory::uncharged(*leased_from, stream)}
                           : std::nullopt;
    prepared.owned_cast_columns.clear();
  }
};

// Prepares the keys of a build whose slot keeps them. The copies of restored key columns live as
// long as the slot's table, so they are leased and allocated as it is (see build_kept_state): kept
// out of the build task's reservation and peak, and taken from the allocator of the build's space.
// The copies ask for their lease before the table is built, so the @p table_bytes the table will
// lease are held meanwhile: a space with room for one of the two leases keeps it for the table,
// and the building task is charged for the copies, as it was before they were leased.
static kept_build_keys prepare_kept_build_keys(const ::cucascade::read_only_data_batch& build_batch,
                                               const std::vector<cudf::size_type>& key_col_indices,
                                               const std::vector<cudf::data_type>& key_types,
                                               ::cuda::stream_ref stream,
                                               std::size_t table_bytes)
{
  auto* const space    = build_batch.get_memory_space();
  auto const key_bytes = restored_key_bytes(build_batch, key_col_indices, key_types);
  // Released on return, before the caller asks for the table's lease.
  auto const table_room = key_bytes > 0 && table_bytes > 0 && holds_kept_memory_apart(space)
                            ? space->make_reservation_or_null(table_bytes)
                            : nullptr;
  bool leased           = false;
  auto keys             = build_kept_state(
    space,
    key_bytes,
    stream,
    [&] {
      return prepare_join_keys(
        build_batch, key_col_indices, key_types, stream, kept_memory_resource(space));
    },
    &leased);
  return kept_build_keys{std::move(keys), leased ? space : nullptr, stream};
}

static cudf::column_view as_gather_map(cudf::device_span<cudf::size_type const> indices)
{
  return join::as_gather_map(indices, "HASH_JOIN");
}

static void gather_join_output_slice(duckdb::JoinType join_type,
                                     const cudf::table_view& left_cols_to_gather,
                                     const cudf::table_view& right_cols_to_gather,
                                     cudf::column_view const* left_map,
                                     cudf::column_view const* right_map,
                                     cucascade::memory::memory_space& memory_space,
                                     ::cuda::stream_ref stream,
                                     const telemetry::batch_telemetry_info& telemetry_info,
                                     std::vector<std::shared_ptr<::cucascade::data_batch>>& out);

// Core of gather_join_output over cuDF gather maps; a null map means that side is not gathered.
// An output above @p max_batch_bytes is gathered as consecutive row slices of the maps, one batch
// each, so no batch grows past what a downstream task can hold or spill. Slices are sized by the
// bytes of the rows each output row gathers (join::plan_output_slices).
static std::unique_ptr<operator_data> gather_join_output_from_maps(
  duckdb::JoinType join_type,
  const cudf::table_view& left_full,
  const cudf::table_view& right_full,
  std::vector<cudf::size_type> const& lhs_col_idxs,
  std::vector<cudf::size_type> const& rhs_col_idxs,
  cudf::column_view const* left_map,
  cudf::column_view const* right_map,
  cucascade::memory::memory_space& memory_space,
  ::cuda::stream_ref stream,
  const telemetry::batch_telemetry_info& telemetry_info,
  uint64_t max_batch_bytes)
{
  bool collect_left =
    (join_type != duckdb::JoinType::RIGHT_SEMI && join_type != duckdb::JoinType::RIGHT_ANTI);
  bool collect_right = (join_type != duckdb::JoinType::SEMI && join_type != duckdb::JoinType::ANTI);
  cudf::table_view const left_cols  = collect_left ? left_full.select(lhs_col_idxs) : left_full;
  cudf::table_view const right_cols = collect_right ? right_full.select(rhs_col_idxs) : right_full;
  auto const* const any_map         = collect_left ? left_map : right_map;
  auto const num_rows = any_map ? static_cast<std::size_t>(any_map->size()) : std::size_t{0};

  std::vector<cudf::size_type> slice_ends;
  if (max_batch_bytes > 0 && num_rows > 1) {
    slice_ends = join::plan_output_slices(left_cols,
                                          collect_left ? left_map : nullptr,
                                          right_cols,
                                          collect_right ? right_map : nullptr,
                                          max_batch_bytes,
                                          stream);
    if (slice_ends.size() > 1) {
      SIRIUS_LOG_DEBUG(
        "HASH_JOIN: gathering {} output rows as {} batches", num_rows, slice_ends.size());
    }
  }

  std::vector<std::shared_ptr<::cucascade::data_batch>> batches;
  batches.reserve(std::max<std::size_t>(slice_ends.size(), 1));
  if (slice_ends.size() <= 1) {
    gather_join_output_slice(join_type,
                             left_cols,
                             right_cols,
                             collect_left ? left_map : nullptr,
                             collect_right ? right_map : nullptr,
                             memory_space,
                             stream,
                             telemetry_info,
                             batches);
  } else {
    cudf::size_type begin = 0;
    for (auto const end : slice_ends) {
      std::optional<cudf::column_view> left_slice, right_slice;
      if (collect_left) { left_slice = cudf::slice(*left_map, {begin, end})[0]; }
      if (collect_right) { right_slice = cudf::slice(*right_map, {begin, end})[0]; }
      gather_join_output_slice(join_type,
                               left_cols,
                               right_cols,
                               left_slice ? &*left_slice : nullptr,
                               right_slice ? &*right_slice : nullptr,
                               memory_space,
                               stream,
                               telemetry_info,
                               batches);
      begin = end;
    }
  }
  return std::make_unique<pipelineable_operator_data>(std::move(batches));
}

static void gather_join_output_slice(duckdb::JoinType join_type,
                                     const cudf::table_view& left_cols_to_gather,
                                     const cudf::table_view& right_cols_to_gather,
                                     cudf::column_view const* left_map,
                                     cudf::column_view const* right_map,
                                     cucascade::memory::memory_space& memory_space,
                                     ::cuda::stream_ref stream,
                                     const telemetry::batch_telemetry_info& telemetry_info,
                                     std::vector<std::shared_ptr<::cucascade::data_batch>>& out)
{
  cudf::out_of_bounds_policy left_oob  = cudf::out_of_bounds_policy::DONT_CHECK;
  cudf::out_of_bounds_policy right_oob = cudf::out_of_bounds_policy::DONT_CHECK;
  if (sirius_physical_hash_join::is_left_like(join_type) || join_type == duckdb::JoinType::OUTER ||
      join_type == duckdb::JoinType::SEMI) {
    right_oob = cudf::out_of_bounds_policy::NULLIFY;
  }
  if (join_type == duckdb::JoinType::RIGHT || join_type == duckdb::JoinType::OUTER ||
      join_type == duckdb::JoinType::RIGHT_SEMI) {
    left_oob = cudf::out_of_bounds_policy::NULLIFY;
  }

  std::vector<std::unique_ptr<cudf::column>> out_cols;
  if (left_map) {
    auto left_result = cudf::gather(left_cols_to_gather, *left_map, left_oob, stream);
    out_cols         = left_result->release();
  }
  if (right_map) {
    auto right_result   = cudf::gather(right_cols_to_gather, *right_map, right_oob, stream);
    auto right_out_cols = right_result->release();
    for (auto& col : right_out_cols) {
      out_cols.push_back(std::move(col));
    }
  }

  auto output_cudf_table = std::make_unique<cudf::table>(std::move(out_cols));
  out.push_back(
    make_data_batch(std::move(output_cudf_table), memory_space, stream, telemetry_info));
}

/// Gather output columns from both sides of a join using row index vectors, then assemble the
/// result into an operator_data. Handles collect/oob policy selection based on join type.
/// @param left_indices   Row indices into left_full; may be null if the left side is not collected.
/// @param right_indices  Row indices into right_full; may be null if the right side is not
///                       collected.
/// @param memory_space   Memory space of the input batch used to tag the output data batch.
static std::unique_ptr<operator_data> gather_join_output(
  duckdb::JoinType join_type,
  const cudf::table_view& left_full,
  const cudf::table_view& right_full,
  std::vector<cudf::size_type> const& lhs_col_idxs,
  std::vector<cudf::size_type> const& rhs_col_idxs,
  join::index_buffer_ptr left_indices,
  join::index_buffer_ptr right_indices,
  cucascade::memory::memory_space& memory_space,
  ::cuda::stream_ref stream,
  const telemetry::batch_telemetry_info& telemetry_info,
  uint64_t max_batch_bytes)
{
  std::optional<cudf::column_view> left_map, right_map;
  if (left_indices) { left_map = as_gather_map(*left_indices); }
  if (right_indices) { right_map = as_gather_map(*right_indices); }
  return gather_join_output_from_maps(join_type,
                                      left_full,
                                      right_full,
                                      lhs_col_idxs,
                                      rhs_col_idxs,
                                      left_map ? &*left_map : nullptr,
                                      right_map ? &*right_map : nullptr,
                                      memory_space,
                                      stream,
                                      telemetry_info,
                                      max_batch_bytes);
}

// The most pairs a probe range targets, so a range's join indices stay well inside cudf::size_type.
static constexpr std::size_t k_max_pairs_per_probe_range = std::size_t{1} << 30;

static std::atomic<uint64_t> min_probe_range_bytes{
  sirius_physical_hash_join::default_min_probe_range_bytes};

void sirius_physical_hash_join::set_min_probe_range_bytes_for_testing(uint64_t bytes)
{
  min_probe_range_bytes.store(bytes, std::memory_order_relaxed);
}

struct probe_range_result {
  join::index_buffer_ptr probe_indices;
  join::index_buffer_ptr build_indices;
  //! Exclusive end rows of the probe ranges left to later tasks, relative to the probed rows;
  //! empty when there are none.
  std::vector<cudf::size_type> later_ends;
  //! The probe rows [0, end) these indices cover.
  cudf::size_type end = 0;
};

//! Given the probe and build indices of a range's pairs and its probe rows, how many of its first
//! probe rows to keep so that its output fits.
using fit_probe_range =
  std::function<cudf::size_type(cudf::column_view, cudf::column_view, cudf::size_type)>;

// Probes @p hash_table, built over @p build_rows rows, with @p probe_keys for an INNER or LEFT
// join, and joins the first range of probe rows:
// - With @p pairs_per_range set and more probe x build rows than that, the range holds at most
//   that many pairs, counted from the per-row matches, and the ends of the other ranges are
//   returned. A join with fewer probe x build rows is one range, joined without counting.
// - With @p fit set, a range whose output does not fit keeps only the probe rows @p fit returns,
//   and the rest of it becomes the first later range.
// With @p predicate set, keeps the pairs for which it holds over @p left_conditional (the probe
// side) and @p right_conditional, as a mixed join does.
static probe_range_result probe_first_range(cudf::hash_join const& hash_table,
                                            cudf::size_type build_rows,
                                            duckdb::JoinType join_type,
                                            cudf::table_view const& probe_keys,
                                            cudf::table_view const& left_conditional,
                                            cudf::table_view const& right_conditional,
                                            cudf::ast::expression const* predicate,
                                            std::optional<std::size_t> pairs_per_range,
                                            fit_probe_range const& fit,
                                            ::cuda::stream_ref stream)
{
  bool const inner = join_type == duckdb::JoinType::INNER;
  auto const rows  = probe_keys.num_rows();
  std::unique_ptr<cudf::join_match_context> context;
  auto const count_matches = [&] {
    if (context) { return; }
    context = std::make_unique<cudf::join_match_context>(
      inner ? hash_table.inner_join_match_context(probe_keys, stream)
            : hash_table.left_join_match_context(probe_keys, stream));
  };

  probe_range_result result;
  result.end = rows;
  if (pairs_per_range && static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(build_rows) >
                           *pairs_per_range) {
    // The partitioned join reuses the counts, so they cost little beyond planning.
    count_matches();
    auto ends = join::plan_probe_ranges(context->match_counts(), *pairs_per_range, stream);
    if (ends.size() > 1) {
      result.end = ends.front();
      result.later_ends.assign(ends.begin() + 1, ends.end());
    }
  }

  // Joins the probe rows [0, end); without counted matches, end is every row.
  auto const join_rows = [&](cudf::size_type end) {
    join::index_pair indices;
    if (!context) {
      indices = inner ? hash_table.inner_join(probe_keys, {}, stream)
                      : hash_table.left_join(probe_keys, {}, stream);
    } else {
      cudf::join_partition_context partition{std::move(context), 0, end};
      indices = inner ? hash_table.partitioned_inner_join(partition, stream)
                      : hash_table.partitioned_left_join(partition, stream);
      context = std::move(partition.left_table_context);
    }
    if (predicate) {
      indices =
        cudf::filter_join_indices(cudf::slice(left_conditional, {0, end})[0],
                                  right_conditional,
                                  *indices.first,
                                  *indices.second,
                                  *predicate,
                                  inner ? cudf::join_kind::INNER_JOIN : cudf::join_kind::LEFT_JOIN,
                                  std::nullopt,
                                  stream);
    }
    return indices;
  };

  auto indices = join_rows(result.end);
  if (fit) {
    auto const fits =
      fit(as_gather_map(*indices.first), as_gather_map(*indices.second), result.end);
    if (fits < result.end) {
      result.later_ends.insert(result.later_ends.begin(), result.end);
      result.end = fits;
      indices    = {};
      count_matches();
      indices = join_rows(fits);
    }
  }
  result.probe_indices = std::move(indices.first);
  result.build_indices = std::move(indices.second);
  return result;
}

// A SINGLE join emits at most one right match per probe row. A left join's pair lists hold one
// (row, JoinNoneValue) pair for an unmatched probe row and one pair per match otherwise, so
// keeping any one pair per left index leaves exactly one row per probe row. The build side is
// concat-folded per partition (join_concat_all), so every match for a probe row is in this task:
// the per-task dedupe is complete and so is the duplicate-match check built on it.
static std::unique_ptr<cudf::table> keep_one_match_per_probe_row(
  cudf::device_span<cudf::size_type const> left_indices,
  cudf::device_span<cudf::size_type const> right_indices,
  ::cuda::stream_ref stream)
{
  cudf::table_view const pairs{{as_gather_map(left_indices), as_gather_map(right_indices)}};
  return cudf::stable_distinct(pairs,
                               {0},
                               cudf::duplicate_keep_option::KEEP_ANY,
                               cudf::null_equality::EQUAL,
                               cudf::nan_equality::ALL_EQUAL,
                               stream);
}

/// Assemble output for a distinct_hash_join left_join.
/// distinct_hash_join::left_join returns only build indices (one per probe row, in probe order).
/// Left (probe) columns are copied directly; right (build) columns are gathered with NULLIFY.
static std::unique_ptr<operator_data> gather_distinct_left_join_output(
  const cudf::table_view& left_full,
  const cudf::table_view& right_full,
  std::vector<cudf::size_type> const& lhs_col_idxs,
  std::vector<cudf::size_type> const& rhs_col_idxs,
  cudf::device_span<cudf::size_type const> build_indices,
  cucascade::memory::memory_space& memory_space,
  ::cuda::stream_ref stream,
  const telemetry::batch_telemetry_info& telemetry_info = {})
{
  std::vector<std::unique_ptr<cudf::column>> out_cols;

  // Left (probe): all rows appear in order — copy selected columns directly.
  cudf::table_view left_cols = left_full.select(lhs_col_idxs);
  for (cudf::size_type i = 0; i < left_cols.num_columns(); i++) {
    out_cols.push_back(std::make_unique<cudf::column>(left_cols.column(i), stream));
  }

  // Right (build): gather using build_indices; unmatched entries are JoinNoneValue → NULLIFY.
  cudf::table_view right_cols = right_full.select(rhs_col_idxs);
  cudf::column_view right_map = as_gather_map(build_indices);
  auto right_result =
    cudf::gather(right_cols, right_map, cudf::out_of_bounds_policy::NULLIFY, stream);
  for (auto& col : right_result->release()) {
    out_cols.push_back(std::move(col));
  }

  auto output_cudf_table = std::make_unique<cudf::table>(std::move(out_cols));
  return std::make_unique<pipelineable_operator_data>(
    std::vector<std::shared_ptr<::cucascade::data_batch>>{
      make_data_batch(std::move(output_cudf_table), memory_space, stream, telemetry_info)});
}

/// @brief Whether any column of @p keys carries at least one NULL value.
static bool table_has_any_null(cudf::table_view const& keys)
{
  return std::ranges::any_of(keys, [](auto const& col) { return col.null_count() > 0; });
}

/// @brief Largest build cudf::distinct_count can answer for. Hard limitation.
static constexpr cudf::size_type k_max_distinct_count_rows =
  std::numeric_limits<cudf::size_type>::max() / 2;

/// @brief Largest build the runtime distinctness test is allowed to probe at all. Heuristic
/// limitation.
static constexpr cudf::size_type k_max_distinct_probe_rows = 128 * 1024 * 1024;
static_assert(k_max_distinct_probe_rows <= k_max_distinct_count_rows);

/// @brief Number of rows with which to sample the keys cheaply for a quick refutation of
/// non-distinctness. The static set for the sample will fit in the L2 cache for recent
/// architectures at 16MB.
static constexpr cudf::size_type k_distinct_refute_sample_rows = 1024 * 1024;

/// @brief Exact runtime test that the build keys hold no duplicate rows.
/// @note Reads a count back to the host, so it synchronizes the stream.
static bool build_keys_are_distinct(cudf::table_view const& build_keys,
                                    cudf::null_equality nulls_equal,
                                    ::cuda::stream_ref stream)
{
  auto const num_rows = build_keys.num_rows();
  if (num_rows == 1) { return true; }
  if (build_keys.num_columns() == 0 || num_rows <= 0 || num_rows > k_max_distinct_probe_rows) {
    return false;
  }
  // Guard the full uniqueness test on a sample.
  if (num_rows > 4 * k_distinct_refute_sample_rows) {
    auto const prefix = cudf::slice(build_keys, {0, k_distinct_refute_sample_rows}, stream).front();
    if (cudf::distinct_count(prefix, nulls_equal, stream) != k_distinct_refute_sample_rows) {
      return false;
    }
  }
  return cudf::distinct_count(build_keys, nulls_equal, stream) == num_rows;
}

/// @brief Thread-safe check-and-set for the join-wide _build_has_null sentinel.
///
/// Sentinel encoding: -1 = unset, 0 = false, 1 = true.
/// On first call: CAS from -1 to the new value.
/// On subsequent calls: verify the existing value matches; throw if it does not (indicates
/// inconsistent build batches, which should never happen for MARK joins that are forced to a
/// single partition or broadcast). All-null-safe MARK joins never record it: their marks are
/// definite, and they may be hash-partitioned so per-partition values legitimately differ.
static void set_build_has_null(std::atomic<int>& atomic_flag, bool has_null)
{
  int const new_val = has_null ? 1 : 0;
  int expected      = -1;
  if (!atomic_flag.compare_exchange_strong(expected, new_val, std::memory_order_acq_rel)) {
    // Already set — expected now holds the actual current value.
    if (expected != new_val) {
      throw std::runtime_error(
        "sirius_physical_hash_join: build_has_null inconsistency across build batches for MARK "
        "join — this should not happen when the join is forced to a single partition or broadcast");
    }
  }
}

sirius_physical_hash_join::mark_null_state sirius_physical_hash_join::resolve_mark_null_state(
  bool local_build_has_null, bool local_build_empty) const
{
  // Null-safe comparisons are never UNKNOWN, so every mark is definite.
  if (mark_is_null_safe()) { return {false, true}; }
  if (_mark_build_partitioned.load(std::memory_order_acquire)) {
    // This task holds one partition's build; a NULL key or a row in another partition still makes
    // an unmatched mark NULL. The build PARTITION observed every build batch before any reached us.
    if (!_build_observer_attached.load(std::memory_order_acquire)) {
      throw std::logic_error(
        "sirius_physical_hash_join: hash-partitioned MARK build has no build observer in "
        "operator " +
        std::to_string(this->get_operator_id()));
    }
    return {_partitioned_build_has_null.load(std::memory_order_acquire),
            !_partitioned_build_has_rows.load(std::memory_order_acquire)};
  }
  // One slot or broadcast: this task's build is the whole build.
  return {local_build_has_null, local_build_empty};
}

void sirius_physical_hash_join::observe_partitioned_build_batch(
  cucascade::read_only_data_batch const& batch)
{
  if (!mark_propagates_build_nulls()) { return; }
  auto const view = get_cudf_table_view(batch);
  if (view.num_rows() == 0) { return; }
  _partitioned_build_has_rows.store(true, std::memory_order_release);
  for (auto const idx : right_key_col_indices) {
    if (view.column(idx).null_count() > 0) {
      _partitioned_build_has_null.store(true, std::memory_order_release);
      return;
    }
  }
}

/// @brief A BOOL8 column of @p num_rows rows, all @p value.
static std::unique_ptr<cudf::column> make_bool_column(bool value,
                                                      cudf::size_type num_rows,
                                                      ::cuda::stream_ref stream)
{
  cudf::numeric_scalar<bool> scalar(value, true, stream);
  return cudf::make_column_from_scalar(scalar, num_rows, stream);
}

/// @brief Writes @p value into the rows of @p column that @p indices names.
static std::unique_ptr<cudf::column> scatter_bool(std::unique_ptr<cudf::column> column,
                                                  cudf::device_span<cudf::size_type const> indices,
                                                  bool value,
                                                  ::cuda::stream_ref stream)
{
  if (indices.size() == 0) { return column; }
  cudf::numeric_scalar<bool> scalar(value, true, stream);
  // A row scatter over a one-column table: the scalar is broadcast to every row of the map.
  auto scattered = cudf::scatter({std::ref(static_cast<cudf::scalar const&>(scalar))},
                                 as_gather_map(indices),
                                 cudf::table_view({column->view()}),
                                 stream);
  return std::move(scattered->release()[0]);
}

/// @brief The mark values of a MARK join: true at the left rows in @p semi_indices, false
/// elsewhere, with no null mask.
static std::unique_ptr<cudf::column> make_mark_column(
  cudf::device_span<cudf::size_type const> semi_indices,
  cudf::size_type num_left_rows,
  ::cuda::stream_ref stream)
{
  return scatter_bool(make_bool_column(false, num_left_rows, stream), semi_indices, true, stream);
}

/// @brief A MARK join's output batch: a copy of the left output columns (every row passes
/// through, no gather) followed by @p mark_column.
static std::unique_ptr<operator_data> make_mark_join_output(
  cudf::table_view const& left_full,
  std::vector<cudf::size_type> const& lhs_output_col_idxs,
  std::unique_ptr<cudf::column> mark_column,
  ::cucascade::read_only_data_batch const& left_batch,
  ::cuda::stream_ref stream,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  cudf::table_view left_cols_to_output = left_full.select(lhs_output_col_idxs);
  std::vector<std::unique_ptr<cudf::column>> mark_out_cols;
  for (cudf::size_type i = 0; i < left_cols_to_output.num_columns(); i++) {
    mark_out_cols.push_back(std::make_unique<cudf::column>(left_cols_to_output.column(i), stream));
  }
  mark_out_cols.push_back(std::move(mark_column));
  auto output_cudf_table = std::make_unique<cudf::table>(std::move(mark_out_cols));
  return std::make_unique<pipelineable_operator_data>(
    std::vector<std::shared_ptr<::cucascade::data_batch>>{make_data_batch(
      std::move(output_cudf_table), *left_batch.get_memory_space(), stream, telemetry_info)});
}

/// @brief the MARK join output from the semi_join matching row indices.
///
/// Copies all left output columns (all rows pass through, no gather), then creates a BOOL8 mark
/// column initialized to false and scatters true at every position in semi_indices. Finally applies
/// SQL three-valued logic: an unmatched left row is NULL (not false) when its probe key is NULL, or
/// when the build/right side contains a NULL join key.
///
/// The scattered values are already correct (true at matched rows, false elsewhere), so only a null
/// mask is added. When @p marks_are_definite (an all-null-safe MARK, or an empty build) no mask is
/// added at all: an unmatched row is a definite FALSE. Otherwise this is the IN/EXISTS
/// three-valued rule under UNEQUAL matching. Because a
/// NULL key never matches under UNEQUAL, a matched row always has a valid probe key, so the
/// desired validity reduces to two cases:
///   - build_has_null == true : every unmatched row is NULL, so valid == matched. The mask is the
///                              mark values themselves (cudf::bools_to_mask).
///   - build_has_null == false: valid == probe row validity (all probe key columns valid). The mask
///                              is cudf::bitmask_and over the probe keys (empty when none
///                              nullable).
///
/// @param semi_indices  Device vector of left-side row indices that matched the join condition,
///                      as returned by cuDF's semi-join. Used as the scatter map for the mark
///                      column.
/// @param left_full     Full left-side table view (all columns, all rows) before output projection.
/// @param lhs_output_col_idxs  Column indices within @p left_full to include in the output.
///                             Drives the projection of the left side.
/// @param probe_keys    Probe/left join key columns (post-cast); their per-row validity drives the
///                      NULL mark when the build side has no NULL key.
/// @param build_has_null  Whether the build/right side contains a NULL in any join key column.
///                        Ignored when @p marks_are_definite.
/// @param marks_are_definite  Every key is null-safe, or the build is empty; the output column
///                            gets no null mask.
/// @param left_batch    The original left-side data batch; used to propagate memory space metadata
///                      to the returned operator_data.
/// @param stream        CUDA stream on which all device operations are launched.
static std::unique_ptr<operator_data> resolve_mark_join_result(
  cudf::device_span<cudf::size_type const> semi_indices,
  cudf::table_view const& left_full,
  std::vector<cudf::size_type> const& lhs_output_col_idxs,
  cudf::table_view const& probe_keys,
  bool build_has_null,
  bool marks_are_definite,
  ::cucascade::read_only_data_batch const& left_batch,
  ::cuda::stream_ref stream,
  const telemetry::batch_telemetry_info& telemetry_info = {})
{
  auto mark_column = make_mark_column(semi_indices, left_full.num_rows(), stream);

  // Null-safe comparisons and an empty build both produce definite marks. In particular,
  // NULL IN (empty) is FALSE: there is no build row that can make the comparison UNKNOWN.
  if (marks_are_definite) {
    return make_mark_join_output(
      left_full, lhs_output_col_idxs, std::move(mark_column), left_batch, stream, telemetry_info);
  }

  // Apply SQL three-valued logic by attaching a null mask: unmatched rows become NULL when the
  // build side has a NULL key (valid == matched) or when the probe key is NULL (valid == probe key
  // validity). See the function doc comment for the derivation.
  auto null_mask             = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream);
  cudf::size_type null_count = 0;
  if (build_has_null) {
    auto [mask, count] = cudf::bools_to_mask(mark_column->view(), stream);
    null_mask          = std::move(*mask);
    null_count         = count;
  } else {
    auto [mask, count] = cudf::bitmask_and(probe_keys, stream);
    null_mask          = std::move(mask);
    null_count         = count;
  }
  if (null_count > 0) { mark_column->set_null_mask(std::move(null_mask), null_count); }

  return make_mark_join_output(
    left_full, lhs_output_col_idxs, std::move(mark_column), left_batch, stream, telemetry_info);
}

/// @brief The correlation key columns of a correlated MARK's hash keys when the IN key is hashed
/// too (an `=` IN key): all but the last.
static cudf::table_view correlated_mark_group_keys(cudf::table_view const& keys)
{
  return cudf::table_view(std::vector<cudf::column_view>(keys.begin(), keys.end() - 1));
}

/// @brief The IN key column of the same hash keys: the last.
static cudf::column_view correlated_mark_in_key(cudf::table_view const& keys)
{
  return keys.column(keys.num_columns() - 1);
}

/// @brief Records which groups of a correlated MARK's build hold a NULL IN key.
/// @param group_keys    The build's correlation key columns; they must outlive the result.
/// @param build_in_key  The build's IN key column.
/// @param kept_space    The build's GPU space when a slot keeps the result across tasks (see
///                      correlated_mark_build::kept_space); null for a task's own build.
static std::unique_ptr<correlated_mark_build> make_correlated_mark_build(
  cudf::table_view const& group_keys,
  cudf::column_view const& build_in_key,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space* kept_space = nullptr)
{
  auto build        = std::make_unique<correlated_mark_build>();
  build->group_keys = group_keys;
  build->kept_space = kept_space;
  if (build_in_key.null_count() > 0) {
    auto const mr             = kept_memory_resource(kept_space);
    auto const in_key_is_null = cudf::is_null(build_in_key, stream);
    build->null_in_key_group_keys =
      sirius::apply_retention_mask(build->group_keys, in_key_is_null->view(), stream, mr);
    build->null_in_key_groups = make_right_filtered_join_ptr(
      build->null_in_key_group_keys->view(), cudf::null_equality::EQUAL, stream, mr);
  }
  return build;
}

/// @brief The filter over every group of @p build, built on first use.
/// @note Synchronizes @p stream when it builds: other probe tasks read the filter on their own
/// streams.
static cudf::filtered_join& correlated_mark_groups(correlated_mark_build& build,
                                                   ::cuda::stream_ref stream)
{
  std::scoped_lock lock(build.groups_mutex);
  if (!build.groups) {
    // A slot's build keeps the filter after this probe task ends.
    build.groups = build_kept_state(
      build.kept_space, kept_table_bytes(build.group_keys.num_rows()), stream, [&] {
        auto groups = make_right_filtered_join_ptr(build.group_keys,
                                                   cudf::null_equality::EQUAL,
                                                   stream,
                                                   kept_memory_resource(build.kept_space));
        stream.sync();
        return groups;
      });
  }
  return *build.groups;
}

/// @brief Row-wise AND of two BOOL8 columns without nulls.
static std::unique_ptr<cudf::column> logical_and(cudf::column_view const& lhs,
                                                 cudf::column_view const& rhs,
                                                 ::cuda::stream_ref stream)
{
  return cudf::binary_operation(
    lhs, rhs, cudf::binary_operator::LOGICAL_AND, cudf::data_type{cudf::type_id::BOOL8}, stream);
}

/// @brief The MARK output of a correlated IN (see sirius_physical_hash_join::mark_is_correlated).
///
/// With `matched`, `key_valid` (the probe IN key is not NULL), `group_has_null` (the group holds a
/// NULL IN key) and `group_empty` per probe row, the mark is `matched AND key_valid`, valid where
///
///   group_empty OR (key_valid AND (matched OR NOT group_has_null))
///
/// `group_has_null` takes a join only when the build holds a NULL IN key, and `group_empty` only
/// when the probe batch does.
///
/// @param match_indices  Left rows with a matching build row. An `=` IN key is hashed under EQUAL,
///                       so a NULL probe IN key matches the NULL IN keys of its group.
/// @param build          Per-group NULL facts of this task's build.
/// @param probe_groups   The probe's correlation key columns (post-cast).
/// @param probe_in_key   The probe's IN key column.
static std::unique_ptr<operator_data> resolve_correlated_mark_join_result(
  cudf::device_span<cudf::size_type const> match_indices,
  correlated_mark_build& build,
  cudf::table_view const& probe_groups,
  cudf::column_view const& probe_in_key,
  cudf::table_view const& left_full,
  std::vector<cudf::size_type> const& lhs_output_col_idxs,
  ::cucascade::read_only_data_batch const& left_batch,
  ::cuda::stream_ref stream,
  const telemetry::batch_telemetry_info& telemetry_info = {})
{
  auto const num_rows       = left_full.num_rows();
  auto mark_column          = make_mark_column(match_indices, num_rows, stream);
  bool const probe_has_null = probe_in_key.null_count() > 0;

  // An empty build leaves every group empty: every mark is a definite FALSE.
  if (build.group_keys.num_rows() > 0 && (probe_has_null || build.null_in_key_groups)) {
    // matched OR NOT group_has_null
    auto valid = make_bool_column(true, num_rows, stream);
    if (build.null_in_key_groups) {
      auto const has_null_rows = build.null_in_key_groups->semi_join(probe_groups, stream);
      valid                    = scatter_bool(std::move(valid), *has_null_rows, false, stream);
      valid                    = scatter_bool(std::move(valid), match_indices, true, stream);
    }
    if (probe_has_null) {
      auto key_valid = cudf::is_valid(probe_in_key, stream);
      if (build.null_in_key_groups) {
        mark_column = logical_and(mark_column->view(), key_valid->view(), stream);
        valid       = logical_and(valid->view(), key_valid->view(), stream);
      } else {
        // No NULL build IN key: nothing matched a NULL probe one, and `valid` is still all true.
        valid = std::move(key_valid);
      }
      auto const empty_rows = correlated_mark_groups(build, stream).anti_join(probe_groups, stream);
      valid                 = scatter_bool(std::move(valid), *empty_rows, true, stream);
    }
    auto [null_mask, null_count] = cudf::bools_to_mask(valid->view(), stream);
    if (null_count > 0) { mark_column->set_null_mask(std::move(*null_mask), null_count); }
  }

  return make_mark_join_output(
    left_full, lhs_output_col_idxs, std::move(mark_column), left_batch, stream, telemetry_info);
}

/// Bounds on the equality-matched (probe, kept) pairs a residual kept-build probe task filters;
/// above either, it runs a mixed semi join instead.
static constexpr std::size_t k_max_kept_build_pairs               = std::size_t{1} << 28;
static constexpr std::size_t k_max_kept_build_pairs_per_probe_row = 8;

std::unique_ptr<operator_data> sirius_physical_hash_join::execute_kept_build(
  std::vector<cucascade::read_only_data_batch> const& input_batches,
  per_partition_build_state& slot,
  std::uint64_t probe_task_id,
  ::cuda::stream_ref stream)
{
  auto make_output = [&](std::unique_ptr<cudf::table> table,
                         cucascade::memory::memory_space& space) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<::cucascade::data_batch>>{
        make_data_batch(std::move(table), space, stream, batch_telemetry())});
  };

  if (input_batches.empty()) {
    throw std::runtime_error(
      "In sirius_physical_hash_join::execute: kept-build probe task carries no probe batch in "
      "operator " +
      std::to_string(this->get_operator_id()));
  }
  if (auto const* probe_data = input_batches[0].get_data(); probe_data != nullptr) {
    note_probe_bytes_counted(input_batches[0].get_batch_id(),
                             probe_data->get_uncompressed_data_size_in_bytes());
  }
  // Set when this task was issued; the slot's last-step task takes it after every probe task.
  auto const build_id = slot.kept_build_batch->get_batch_id();

  if (slot.build_state.load(std::memory_order_acquire) == BUILD_HASH_TABLE_STATE::SCHEDULED) {
    if (input_batches.size() != 2) {
      throw std::runtime_error(
        "In sirius_physical_hash_join::execute: kept-build SCHEDULED expects probe + build batch, "
        "got " +
        std::to_string(input_batches.size()) + " batches in operator " +
        std::to_string(this->get_operator_id()));
    }
    // Single writer: no other task touches this slot until BUILT is published below.
    auto const& build_ro    = input_batches[1];
    auto* const build_space = build_ro.get_memory_space();
    if (build_space != nullptr) { slot.device_id = build_space->get_device_id(); }
    slot.kept_space       = build_space;
    auto const build_rows = get_cudf_table_view(build_ro).num_rows();
    // A residual sizes each probe batch's equality pairs against the kept keys.
    bool const needs_table = build_rows > 0 && num_equality_conditions < conditions.size();
    // The slot keeps the match bits and the table after this task ends: lease them, a bit a row
    // for the bits.
    auto const match_words = join::match_words(static_cast<std::size_t>(build_rows));
    auto const kept_bytes =
      match_words * sizeof(join::match_word) + (needs_table ? kept_table_bytes(build_rows) : 0);
    auto build_keys =
      prepare_kept_build_keys(build_ro, right_key_col_indices, _hash_key_types, stream, kept_bytes);
    auto const& keys = build_keys.prepared.keys;
    // Built into locals, so a throw frees them while the lease is charged.
    build_kept_state(build_space, kept_bytes, stream, [&] {
      auto const mr = kept_memory_resource(build_space);
      auto matched =
        std::make_unique<rmm::device_uvector<join::match_word>>(match_words, stream, mr);
      std::unique_ptr<cudf::hash_join> table;
      if (build_rows > 0) {
        RMM_CUDA_TRY(cudaMemsetAsync(
          matched->data(), 0, matched->size() * sizeof(join::match_word), stream.get()));
        if (needs_table) {
          table = std::make_unique<cudf::hash_join>(keys, compare_nulls(), stream, mr);
        }
      }
      stream.sync();
      // The build's record keeps the bits, as it does for a batch of a batch-pair join.
      auto const bits = _matches.bits(join::join_side::build, build_id);
      std::scoped_lock lock(bits->mutex);
      bits->rows      = static_cast<std::size_t>(build_rows);
      bits->space     = build_space;
      bits->words     = std::move(matched);
      slot.hash_table = std::move(table);
    });
    // The slot takes the key copies with its bits and table: a build that fails keeps none.
    slot.kept_keys                = keys;
    slot.built_table_cast_columns = std::move(build_keys.prepared.owned_cast_columns);
    slot.build_table              = build_ro;
    slot.build_state.store(BUILD_HASH_TABLE_STATE::BUILT, std::memory_order_release);
  }
  if (slot.build_state.load(std::memory_order_acquire) != BUILD_HASH_TABLE_STATE::BUILT) {
    throw std::runtime_error(std::format(
      "In sirius_physical_hash_join::execute: invalid kept-build state {} in operator {}",
      static_cast<int>(slot.build_state.load(std::memory_order_acquire)),
      this->get_operator_id()));
  }

  auto const build_full = get_cudf_table_view(slot.build_table.value());
  auto const probe_full = get_cudf_table_view(input_batches[0]);
  if (build_full.num_rows() > 0 && probe_full.num_rows() > 0) {
    // Mark the kept rows that match this probe batch, without materializing (probe, kept) pairs.
    auto probe_keys =
      prepare_join_keys(input_batches[0], left_key_col_indices, _hash_key_types, stream);
    join::index_buffer_ptr matched;
    if (num_equality_conditions == conditions.size()) {
      auto probe_table = make_right_filtered_join(probe_keys.keys, compare_nulls(), stream);
      matched          = probe_table.semi_join(slot.kept_keys, stream);
    } else {
      // Filtering the equality pairs is faster while they stay few; duplicate keys can multiply
      // them, so past that bound the existence-only mixed semi join runs instead.
      auto const pairs        = slot.hash_table->inner_join_size(probe_keys.keys, stream);
      bool const filter_pairs = pairs <= k_max_kept_build_pairs &&
                                pairs <= k_max_kept_build_pairs_per_probe_row *
                                           static_cast<std::size_t>(probe_full.num_rows());
      sirius::gpu_expression_translator translator(stream, cudf::get_current_device_resource_ref());
      // The mixed semi join takes the kept rows as its left table, swapping the residual's sides.
      auto const predicate = translator.translate_join_conditions(
        conditions, num_equality_conditions, conditions.size(), /*swap_sides=*/!filter_pairs);
      if (!predicate) {
        throw std::runtime_error(
          "In sirius_physical_hash_join: failed to translate kept-build residual conditions to a "
          "cuDF AST predicate");
      }
      if (filter_pairs) {
        auto [probe_idx, build_idx] = slot.hash_table->inner_join(probe_keys.keys, pairs, stream);
        if (probe_idx->size() != 0) {
          build_idx = cudf::filter_join_indices(probe_full,
                                                build_full,
                                                *probe_idx,
                                                *build_idx,
                                                predicate->back(),
                                                cudf::join_kind::INNER_JOIN,
                                                std::nullopt,
                                                stream)
                        .second;
        }
        matched = std::move(build_idx);
      } else {
        matched = cudf::mixed_left_semi_join(slot.kept_keys,
                                             probe_keys.keys,
                                             build_full,
                                             probe_full,
                                             predicate->back(),
                                             compare_nulls(),
                                             stream);
      }
    }
    join::mark_row_bits(*_matches.bits(join::join_side::build, build_id)->words, *matched, stream);
  }
  // Made before the task counts as completed: nothing after that may throw, since a retry would
  // find the slot's last step issued, or already run.
  auto output = make_output(cudf::empty_like(build_full.select(rhs_output_columns.col_idxs)),
                            *input_batches[0].get_memory_space());
  // The last step runs on another stream once every probe task has completed.
  stream.sync();
  _matches.complete_pair(join::join_side::build, build_id, probe_task_id);
  // Nothing else polls this join once its probe pipeline has finished, so a probe task that ends
  // after that asks for a poll, which closes the build's record and issues its last step. If the
  // probe pipeline finishes later, its completion polls instead.
  if (auto* probe_port = get_port("default");
      probe_port->src_pipeline && probe_port->src_pipeline->is_pipeline_finished()) {
    if (auto pipeline = get_pipeline(); pipeline && pipeline->get_task_creator()) {
      pipeline->get_task_creator()->schedule(this);
    }
  }
  return output;
}

void sirius_physical_hash_join::remember_side_schema(join::join_side side,
                                                     cudf::table_view const& batch)
{
  std::scoped_lock lock(_side_schema_mutex);
  auto& kept = _side_schema[static_cast<std::size_t>(side)];
  if (kept) { return; }
  // The batch's columns as they are, but for a dictionary carrier, which becomes a column of its
  // keys' type as in sirius::make_empty_table: a carrier is a hint any batch may drop, and an
  // empty dictionary has no keys child for consumers to read.
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(static_cast<std::size_t>(batch.num_columns()));
  for (auto const& column : batch) {
    if (column.type().id() != cudf::type_id::DICTIONARY32) {
      columns.push_back(cudf::empty_like(column));
    } else if (column.num_children() == 2) {
      columns.push_back(cudf::empty_like(column.child(1)));
    } else {
      columns.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING}));
    }
  }
  kept = std::make_shared<const cudf::table>(std::move(columns));
}

std::shared_ptr<const cudf::table> sirius_physical_hash_join::side_schema(join::join_side side)
{
  std::scoped_lock lock(_side_schema_mutex);
  auto& kept = _side_schema[static_cast<std::size_t>(side)];
  if (!kept) {
    auto const& child = *children[side == join::join_side::probe ? 0 : 1];
    kept = child.has_physical_overrides() ? sirius::make_empty_table(child.get_physical_types())
                                          : sirius::make_empty_table(child.get_types());
  }
  return kept;
}

void sirius_physical_hash_join::record_matched_rows(
  join::join_side side,
  std::uint64_t batch_id,
  std::size_t rows,
  cudf::device_span<cudf::size_type const> matched,
  cucascade::memory::memory_space* space,
  ::cuda::stream_ref stream)
{
  auto const bits = _matches.bits(side, batch_id);
  {
    std::scoped_lock lock(bits->mutex);
    if (!bits->words) {
      // The bits outlive this task: lease them, so they are not charged to it. They are zeroed
      // and the stream is synchronized before another task of the batch can set a bit.
      auto const words = join::match_words(rows);
      auto made        = build_kept_state(space, words * sizeof(join::match_word), stream, [&] {
        auto zeroed = std::make_unique<rmm::device_uvector<join::match_word>>(
          words, stream, kept_memory_resource(space));
        if (!zeroed->is_empty()) {
          RMM_CUDA_TRY(cudaMemsetAsync(
            zeroed->data(), 0, zeroed->size() * sizeof(join::match_word), stream.get()));
        }
        stream.sync();
        return zeroed;
      });

      bits->rows  = rows;
      bits->space = space;
      bits->words = std::move(made);
    } else if (bits->rows != rows || bits->space != space) {
      // The tasks of a batch run on the GPU of its partition (see
      // compute_hash_join_partition_strategy), where the bits are.
      throw std::logic_error("In sirius_physical_hash_join::execute: batch " +
                             std::to_string(batch_id) +
                             " changed its row count or its GPU between pair tasks in operator " +
                             std::to_string(this->get_operator_id()));
    }
  }
  join::mark_row_bits(*bits->words, matched, stream);
}

void sirius_physical_hash_join::add_build_counts(std::uint64_t batch_id,
                                                 rmm::device_uvector<std::int64_t> const& counts,
                                                 cucascade::memory::memory_space* space,
                                                 ::cuda::stream_ref stream)
{
  auto const bits = _matches.bits(join::join_side::build, batch_id);
  {
    std::scoped_lock lock(bits->mutex);
    if (!bits->counts) {
      // As record_matched_rows does for bits: leased, zeroed and synchronized before any add.
      bits->counts = build_kept_state(space, counts.size() * sizeof(std::int64_t), stream, [&] {
        auto zeroed = std::make_unique<rmm::device_uvector<std::int64_t>>(
          counts.size(), stream, kept_memory_resource(space));
        if (!zeroed->is_empty()) {
          RMM_CUDA_TRY(cudaMemsetAsync(
            zeroed->data(), 0, zeroed->size() * sizeof(std::int64_t), stream.get()));
        }
        stream.sync();
        return zeroed;
      });
      bits->rows   = counts.size();
      bits->space  = space;
    } else if (bits->rows != counts.size() || bits->space != space) {
      throw std::logic_error("In sirius_physical_hash_join::execute: build batch " +
                             std::to_string(batch_id) +
                             " changed its row count or its GPU between pair tasks in operator " +
                             std::to_string(this->get_operator_id()));
    }
  }
  // Pair tasks of the batch add on their own streams at the same time: an atomic add.
  add_counts(*bits->counts, counts, stream);
}

std::unique_ptr<cudf::table> sirius_physical_hash_join::empty_count_table(
  cudf::table_view const& build_view) const
{
  // The two output columns without rows, made without a kernel: libcudf reports a failed temporary
  // allocation inside one as a CUDA error, which the executor does not retry.
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(cudf::empty_like(build_view.column(_build_counts->build_key)));
  columns.push_back(cudf::make_empty_column(cudf::type_id::INT64));
  return std::make_unique<cudf::table>(std::move(columns));
}

std::unique_ptr<operator_data> sirius_physical_hash_join::execute_match_pair(
  hash_join_match_task_data const& task,
  std::vector<cucascade::read_only_data_batch> const& input_batches,
  ::cuda::stream_ref stream)
{
  if (input_batches.size() < 2) {
    throw std::runtime_error(
      "Expected a build batch and at least one probe batch for a hash join pair task, got " +
      std::to_string(input_batches.size()) + " input batches");
  }
  // The probe batches come first, then the build batch each of them is joined with.
  auto const num_probes = input_batches.size() - 1;
  auto const& build_ro  = input_batches.back();
  auto const right_full = get_cudf_table_view(build_ro);
  auto right_keys_result =
    prepare_join_keys(build_ro, right_key_col_indices, _hash_key_types, stream);
  cudf::table_view const right_keys = right_keys_result.keys;
  bool const is_anti                = join_type == duckdb::JoinType::ANTI;
  bool const is_right_anti          = join_type == duckdb::JoinType::RIGHT_ANTI;
  bool const is_mixed               = _join_mode == HASH_JOIN_MODE::MIXED_JOIN;
  // A pair task is issued for a probe batch only when the batch is recorded (records_probe_of).
  bool const probe_recorded = records_probe_matches();
  bool const build_recorded = records_build_matches();
  auto const batch_ids      = task.original_batch_ids();
  auto const build_id       = batch_ids.back();
  // A join that counts its build matches returns no rows from a pair: its last step emits them.
  bool const counts = _build_counts.has_value();
  // The last steps of a join that pads take the other side's columns from these (side_schema).
  bool const pads = pads_unmatched_rows() && !counts;
  if (pads) { remember_side_schema(join::join_side::build, right_full); }
  // This task's counts, added to the build batch's after the task's last allocation, so that an
  // OOM retry of the task counts its pairs once.
  std::optional<rmm::device_uvector<std::int64_t>> pair_counts;
  if (counts) {
    pair_counts.emplace(static_cast<std::size_t>(right_full.num_rows()), stream);
    CUDF_CUDA_TRY(cudaMemsetAsync(
      pair_counts->data(), 0, pair_counts->size() * sizeof(std::int64_t), stream.get()));
  }

  // With several probe batches, the table over the build batch is built once and probed with
  // each of them. With one, cudf::inner_join builds on the smaller of the two batches.
  std::optional<cudf::hash_join> shared_table;
  std::optional<cudf::distinct_hash_join> shared_distinct_table;
  std::optional<cudf::filtered_join> shared_filter;
  if (num_probes > 1 && shares_build_table()) {
    if (is_anti) {
      shared_filter.emplace(right_keys, compare_nulls(), stream);
    } else if (unique_build_keys) {
      shared_distinct_table.emplace(right_keys, compare_nulls(), 0.5, stream);
    } else {
      shared_table.emplace(right_keys, compare_nulls(), stream);
    }
  }

  std::vector<std::shared_ptr<::cucascade::data_batch>> output_batches;
  for (std::size_t i = 0; i < num_probes; ++i) {
    auto const left_full = get_cudf_table_view(input_batches[i]);
    if (pads) { remember_side_schema(join::join_side::probe, left_full); }
    auto left_keys_result =
      prepare_join_keys(input_batches[i], left_key_col_indices, _hash_key_types, stream);
    cudf::table_view const left_keys = left_keys_result.keys;

    // The matches of a probe batch and the build batch are the pairs of an inner join. LEFT,
    // RIGHT and FULL OUTER return them. ANTI and RIGHT ANTI only need which rows of the side they
    // keep have a match, which a semi join from that side gives.
    join::index_buffer_ptr left_indices, right_indices;
    if (is_mixed) {
      sirius::gpu_expression_translator translator(stream, cudf::get_current_device_resource_ref());
      auto pred = translator.translate_join_conditions(
        conditions, num_equality_conditions, conditions.size(), /*swap_sides=*/is_right_anti);
      if (!pred) {
        throw std::runtime_error(
          "In sirius_physical_hash_join: failed to translate mixed join inequality conditions to "
          "cuDF AST predicate");
      }
      if (is_anti) {
        left_indices = cudf::mixed_left_semi_join(
          left_keys, right_keys, left_full, right_full, pred->back(), compare_nulls(), stream);
      } else if (is_right_anti) {
        right_indices = cudf::mixed_left_semi_join(
          right_keys, left_keys, right_full, left_full, pred->back(), compare_nulls(), stream);
      } else {
        std::tie(left_indices, right_indices) = cudf::mixed_inner_join(
          left_keys, right_keys, left_full, right_full, pred->back(), compare_nulls(), {}, stream);
      }
    } else if (is_anti) {
      left_indices = shared_filter ? shared_filter->semi_join(left_keys, stream)
                                   : make_right_filtered_join(right_keys, compare_nulls(), stream)
                                       .semi_join(left_keys, stream);
    } else if (is_right_anti) {
      auto filtered_join_object = make_right_filtered_join(left_keys, compare_nulls(), stream);
      right_indices             = filtered_join_object.semi_join(right_keys, stream);
    } else if (shared_distinct_table) {
      std::tie(left_indices, right_indices) = shared_distinct_table->inner_join(left_keys, stream);
    } else if (shared_table) {
      std::tie(left_indices, right_indices) = shared_table->inner_join(left_keys, {}, stream);
    } else if (unique_build_keys) {
      cudf::distinct_hash_join dht(right_keys, compare_nulls(), 0.5, stream);
      std::tie(left_indices, right_indices) = dht.inner_join(left_keys, stream);
    } else {
      std::tie(left_indices, right_indices) =
        cudf::inner_join(left_keys, right_keys, compare_nulls(), stream);
    }

    if (probe_recorded) {
      record_matched_rows(join::join_side::probe,
                          batch_ids[i],
                          static_cast<std::size_t>(left_full.num_rows()),
                          *left_indices,
                          input_batches[i].get_memory_space(),
                          stream);
    }
    if (counts) {
      count_probe_matches(*pair_counts, left_full, *left_indices, *right_indices, stream);
      continue;
    }
    if (build_recorded) {
      record_matched_rows(join::join_side::build,
                          build_id,
                          static_cast<std::size_t>(right_full.num_rows()),
                          *right_indices,
                          build_ro.get_memory_space(),
                          stream);
    }
    // The rows an ANTI or RIGHT ANTI join keeps are known only at the last step.
    if (!pads) { continue; }
    auto const matches  = gather_join_output(duckdb::JoinType::INNER,
                                            left_full,
                                            right_full,
                                            lhs_output_columns.col_idxs,
                                            rhs_output_columns.col_idxs,
                                            std::move(left_indices),
                                            std::move(right_indices),
                                            *input_batches[i].get_memory_space(),
                                            stream,
                                            batch_telemetry(),
                                            _hash_partition_bytes);
    auto const* batches = dynamic_cast<pipelineable_operator_data const*>(matches.get());
    if (batches == nullptr) {
      throw std::logic_error(
        "In sirius_physical_hash_join::execute: a pair task's matches are not data batches");
    }
    output_batches.insert(
      output_batches.end(), batches->get_data_batches().begin(), batches->get_data_batches().end());
  }
  if (counts) {
    output_batches.push_back(make_data_batch(
      empty_count_table(right_full), *build_ro.get_memory_space(), stream, batch_telemetry()));
    add_build_counts(build_id, *pair_counts, build_ro.get_memory_space(), stream);
  } else if (!pads) {
    auto const kept = is_anti
                        ? get_cudf_table_view(input_batches[0]).select(lhs_output_columns.col_idxs)
                        : right_full.select(rhs_output_columns.col_idxs);
    output_batches.push_back(make_data_batch(
      cudf::empty_like(kept), *input_batches[0].get_memory_space(), stream, batch_telemetry()));
  }
  auto output = std::make_unique<pipelineable_operator_data>(std::move(output_batches));

  // The bits this task set are in place before it reports. A task that threw above has reported
  // nothing; the bits it may have set name true matches, and its retry sets them again.
  stream.sync();
  bool ready = false;
  for (std::size_t i = 0; i < num_probes; ++i) {
    if (probe_recorded) {
      ready = _matches.complete_pair(join::join_side::probe, batch_ids[i], build_id) || ready;
    }
    if (build_recorded) {
      ready = _matches.complete_pair(join::join_side::build, build_id, batch_ids[i]) || ready;
    }
  }
  // Nothing else polls this join once its inputs have finished, so the task that completes a
  // batch asks for the batch's last-step task.
  if (ready) {
    if (auto pipeline = get_pipeline(); pipeline && pipeline->get_task_creator()) {
      pipeline->get_task_creator()->schedule(this);
    }
  }
  return output;
}

std::unique_ptr<operator_data> sirius_physical_hash_join::execute_last_step(
  hash_join_match_task_data const& task,
  std::vector<cucascade::read_only_data_batch> const& input_batches,
  ::cuda::stream_ref stream)
{
  if (input_batches.size() != 1) {
    throw std::runtime_error("Expected 1 input batch for a hash join last-step task, got " +
                             std::to_string(input_batches.size()) + " input batches");
  }
  bool const is_build = task.side == join::join_side::build;
  auto const batch_id = task.original_batch_ids().front();
  auto const bits     = _matches.bits(task.side, batch_id);
  auto const full     = get_cudf_table_view(input_batches[0]);
  if (_build_counts) {
    if (!bits->counts || bits->rows != static_cast<std::size_t>(full.num_rows()) ||
        bits->space != input_batches[0].get_memory_space()) {
      throw std::logic_error(
        "In sirius_physical_hash_join::execute: the match counts of build "
        "batch " +
        std::to_string(batch_id) + " do not cover it in operator " +
        std::to_string(this->get_operator_id()));
    }
    // A copy, so a retry of this task still finds the counts.
    rmm::device_uvector<std::int64_t> counts(*bits->counts, stream);
    auto output = std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<::cucascade::data_batch>>{
        make_data_batch(build_count_table(std::move(counts), full, stream),
                        *input_batches[0].get_memory_space(),
                        stream,
                        batch_telemetry())});
    stream.sync();
    {
      auto const release = uncharge_kept_memory(bits->space, stream);
      std::scoped_lock lock(bits->mutex);
      bits->counts.reset();
    }
    _matches.finish(task.side, batch_id);
    return output;
  }
  // A kept build is one recorded build batch, whose pairs are its probe tasks.
  bool const kept = kept_build_streaming();
  std::unique_ptr<operator_data> output;
  if (kept && !bits->words) {
    // No probe batch reached the build, so no table was built and no build row matched: RIGHT
    // ANTI returns every row, as one batch, and RIGHT SEMI none.
    auto const rows = full.select(rhs_output_columns.col_idxs);
    output          = std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<::cucascade::data_batch>>{make_data_batch(
        join_type == duckdb::JoinType::RIGHT_ANTI ? std::make_unique<cudf::table>(rows, stream)
                                                  : cudf::empty_like(rows),
                 *input_batches[0].get_memory_space(),
                 stream,
                 batch_telemetry())});
  } else {
    if (!bits->words || bits->rows != static_cast<std::size_t>(full.num_rows())) {
      throw std::logic_error("In sirius_physical_hash_join::execute: the matched bits of batch " +
                             std::to_string(batch_id) + " cover " + std::to_string(bits->rows) +
                             " rows, the batch has " + std::to_string(full.num_rows()) +
                             " in operator " + std::to_string(this->get_operator_id()));
    }
    if (bits->space != input_batches[0].get_memory_space()) {
      // See record_matched_rows: the last step reads the bits on the GPU the pair tasks set them
      // on.
      throw std::logic_error(
        "In sirius_physical_hash_join::execute: batch " + std::to_string(batch_id) +
        " reached its last step on another GPU than its pair tasks in operator " +
        std::to_string(this->get_operator_id()));
    }

    // The batch's rows that are due go out through the path the matches take, which gathers them
    // in batches of at most `_hash_partition_bytes`: the rows some batch of the other side
    // matched for RIGHT SEMI, the rows none matched for every other join. The probe side's
    // columns come first, as in the batches the pair tasks return.
    auto const mr               = cudf::get_current_device_resource_ref();
    auto const own_rows         = join_type == duckdb::JoinType::RIGHT_SEMI
                                    ? join::set_row_indices(*bits->words, full.num_rows(), stream, mr)
                                    : join::unset_row_indices(*bits->words, full.num_rows(), stream, mr);
    cudf::column_view const own = as_gather_map(own_rows);
    // LEFT, RIGHT and FULL OUTER: the other side's columns of an unmatched row are NULL. They are
    // gathered from a zero-row table with that side's columns, where every index is out of
    // bounds. The table comes from a batch of that side, so a LIST column keeps its element type,
    // also in the batch of a side with no unmatched row. The map has a row per unmatched row
    // whatever columns the join outputs, so the rows are counted even when it outputs none of
    // this side.
    std::shared_ptr<const cudf::table> other_schema;
    std::unique_ptr<cudf::column> other_map;
    std::optional<cudf::column_view> other;
    if (pads_unmatched_rows()) {
      other_schema = side_schema(is_build ? join::join_side::probe : join::join_side::build);
      other_map    = cudf::make_column_from_scalar(
        cudf::numeric_scalar<cudf::size_type>(0, true, stream), own.size(), stream);
      other = other_map->view();
    }
    // Each side as the table to gather from and the map into it; the probe side is the left one.
    using gathered = std::pair<cudf::table_view, cudf::column_view const*>;
    gathered left{full, &own};
    gathered right{other_schema ? other_schema->view() : cudf::table_view{},
                   other ? &*other : nullptr};
    if (is_build) { std::swap(left, right); }
    output = gather_join_output_from_maps(join_type,
                                          left.first,
                                          right.first,
                                          lhs_output_columns.col_idxs,
                                          rhs_output_columns.col_idxs,
                                          left.second,
                                          right.second,
                                          *input_batches[0].get_memory_space(),
                                          stream,
                                          batch_telemetry(),
                                          _hash_partition_bytes);
  }
  // Dropped last, so a retry of this task still finds the bits and, for a kept build, its table.
  // The tasks that made them have ended: free them without crediting this task.
  stream.sync();
  if (bits->words) {
    auto const release = uncharge_kept_memory(bits->space, stream);
    std::scoped_lock lock(bits->mutex);
    bits->words.reset();
  }
  if (kept) {
    auto& slot = _partition_build_states.at(task.get_partition_idx().value());
    {
      auto const release = uncharge_kept_memory(slot.kept_space, stream);
      slot.hash_table.reset();
      slot.kept_keys = cudf::table_view{};
      slot.built_table_cast_columns.clear();
    }
    slot.build_table = std::nullopt;
    slot.kept_space  = nullptr;
    slot.build_state.store(BUILD_HASH_TABLE_STATE::DESTROYED, std::memory_order_release);
  }
  _matches.finish(task.side, batch_id);
  return output;
}

std::unique_ptr<operator_data> sirius_physical_hash_join::execute(const operator_data& input_data,
                                                                  ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_hash_join::execute"};
#ifdef SIRIUS_WITH_MELD_UNITS
  if (meld && _join_mode != HASH_JOIN_MODE::BUILD_PROBE) {
    return meld->execute(input_data, stream, batch_telemetry());
  }
#endif
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();

  if (is_all_inequality_join) {
    throw std::runtime_error(
      "Error sirius_physical_hash_join being asked to do all inequality join of type: " +
      duckdb::JoinTypeToString(join_type));
  }

  // The empty-build latch can flip after a STANDARD orphan task (probe + synthesized empty build)
  // was issued but before it runs: the hint reads the build pipeline's state twice. Such a task
  // takes the normal dispatch below, whose empty build also yields definite FALSE marks.
  if (_mark_build_empty.load(std::memory_order_acquire) && input_batches.size() == 1) {
    // No build row can make a comparison TRUE or UNKNOWN, even for a NULL probe key. Avoid
    // preparing keys or applying the normal probe-key null mask: every mark is valid FALSE.
    if (auto const* probe_data = input_batches[0].get_data(); probe_data != nullptr) {
      note_probe_bytes_counted(input_batches[0].get_batch_id(),
                               probe_data->get_uncompressed_data_size_in_bytes());
    }
    rmm::device_uvector<cudf::size_type> no_matches(0, stream);
    return resolve_mark_join_result(no_matches,
                                    get_cudf_table_view(input_batches[0]),
                                    lhs_output_columns.col_idxs,
                                    cudf::table_view{},
                                    /*build_has_null=*/false,
                                    /*marks_are_definite=*/true,
                                    input_batches[0],
                                    stream,
                                    batch_telemetry());
  }

  if (auto const* match_task = dynamic_cast<const hash_join_match_task_data*>(&input_data)) {
    return match_task->kind == match_task_kind::pair
             ? execute_match_pair(*match_task, input_batches, stream)
             : execute_last_step(*match_task, input_batches, stream);
  }

  // A kept-build join leaves BUILD_PROBE only when its sizing build input was empty, and an empty
  // build keeps no rows.
  if (kept_build_streaming() && _join_mode != HASH_JOIN_MODE::BUILD_PROBE) {
    if (input_batches.size() != 2) {
      throw std::runtime_error("Expected 2 input batches for hash join, got " +
                               std::to_string(input_batches.size()) + " input batches");
    }
    auto const build_view = get_cudf_table_view(input_batches[1]);
    if (build_view.num_rows() != 0) {
      throw std::logic_error(
        "sirius_physical_hash_join: kept-build join received a nonempty build outside BUILD_PROBE "
        "in operator " +
        std::to_string(this->get_operator_id()));
    }
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<::cucascade::data_batch>>{
        make_data_batch(cudf::empty_like(build_view.select(rhs_output_columns.col_idxs)),
                        *input_batches[0].get_memory_space(),
                        stream,
                        batch_telemetry())});
  }

  cudf::table_view left_full, right_full;
  join::index_buffer_ptr left_indices, right_indices;
  per_partition_build_state* streamed_right_probe = nullptr;

  // An INNER or LEFT join with matches on both sides probes in ranges of probe rows: the first task
  // of a probe batch counts each row's matches, joins the first range, and leaves the others to
  // tasks of their own (next_probe_range_task), which join only their range. A task whose output
  // is over the target joins fewer rows and leaves the rest of its range to another task.
  auto const* const probe_range      = dynamic_cast<const hash_join_probe_range_data*>(&input_data);
  cudf::size_type const probe_offset = probe_range ? probe_range->probe_begin : 0;
  std::optional<probe_range_result> ranged;
  auto const probes_in_ranges = [&] {
    return (join_type == duckdb::JoinType::INNER || join_type == duckdb::JoinType::LEFT) &&
           left_full.num_rows() > 0 && right_full.num_rows() > 0;
  };
  // @p probe_right: an INNER join whose table is built over the left side probes with the right.
  auto const probe_in_ranges = [&](cudf::hash_join const& hash_table,
                                   cudf::table_view probe_keys,
                                   cudf::ast::expression const* predicate,
                                   bool probe_right = false) {
    auto& probe_full       = probe_right ? right_full : left_full;
    auto const& other_full = probe_right ? left_full : right_full;
    auto const& probe_cols =
      probe_right ? rhs_output_columns.col_idxs : lhs_output_columns.col_idxs;
    auto const& other_cols =
      probe_right ? lhs_output_columns.col_idxs : rhs_output_columns.col_idxs;
    if (probe_range) {
      probe_full = cudf::slice(probe_full, {probe_range->probe_begin, probe_range->probe_end})[0];
      probe_keys = cudf::slice(probe_keys, {probe_range->probe_begin, probe_range->probe_end})[0];
    }
    std::optional<std::size_t> pairs_per_range;
    fit_probe_range fit;
    if (_hash_partition_bytes > 0) {
      auto const range_bytes =
        std::max(_hash_partition_bytes, min_probe_range_bytes.load(std::memory_order_relaxed));
      auto const probe_out = probe_full.select(probe_cols);
      auto const other_out = other_full.select(other_cols);
      // A LEFT join pads unmatched rows with NULLs, so its gather gives every build column a
      // validity mask, adding a bit per row to each column that had none.
      bool const other_gains_validity  = join_type == duckdb::JoinType::LEFT;
      std::size_t added_validity_bytes = 0;
      if (other_gains_validity) {
        auto const added_bits =
          std::count_if(other_out.begin(), other_out.end(), [](auto const& column) {
            return !column.nullable();
          });
        added_validity_bytes = static_cast<std::size_t>(added_bits + 7) / 8;
      }
      // A range task's rows were planned by the first task of its batch.
      if (!probe_range) {
        auto const pair_bytes =
          memory::saturating_add(memory::saturating_add(join::average_row_bytes(probe_out, stream),
                                                        join::average_row_bytes(other_out, stream)),
                                 added_validity_bytes) +
          2 * sizeof(cudf::size_type);
        pairs_per_range =
          std::clamp<std::size_t>(range_bytes / pair_bytes, 1, k_max_pairs_per_probe_range);
      }
      // With rows of equal size, a range of that many pairs fits. Otherwise a few wide rows that
      // match often can outweigh the average, so the range's output is measured.
      if (!join::rows_have_equal_size(probe_out) || !join::rows_have_equal_size(other_out)) {
        // An output whose pairs fit at the largest row sizes needs no measuring.
        auto const probe_max = join::max_row_bytes(probe_out, stream);
        auto const other_max = join::max_row_bytes(other_out, stream);
        std::optional<std::size_t> pair_bound;
        if (probe_max && other_max) {
          pair_bound = memory::saturating_add(memory::saturating_add(*probe_max, *other_max),
                                              added_validity_bytes);
        }
        fit = [probe_out,
               other_out,
               range_bytes,
               pair_bound,
               slice_bytes = _hash_partition_bytes,
               other_gains_validity,
               stream](
                cudf::column_view probe_map, cudf::column_view other_map, cudf::size_type rows) {
          if (pair_bound && memory::saturating_mul(static_cast<std::size_t>(probe_map.size()),
                                                   *pair_bound) <= range_bytes) {
            return rows;
          }
          return join::fit_probe_rows(probe_out,
                                      probe_map,
                                      other_out,
                                      other_map,
                                      rows,
                                      range_bytes,
                                      slice_bytes,
                                      other_gains_validity,
                                      stream);
        };
      }
    }
    ranged                                       = probe_first_range(hash_table,
                               other_full.num_rows(),
                               join_type,
                               probe_keys,
                               left_full,
                               right_full,
                               predicate,
                               pairs_per_range,
                               fit,
                               stream);
    (probe_right ? right_indices : left_indices) = std::move(ranged->probe_indices);
    (probe_right ? left_indices : right_indices) = std::move(ranged->build_indices);
  };

  if (_join_mode == HASH_JOIN_MODE::BUILD_PROBE) {
    // Each partition owns one hash table. The incoming batch carries its partition index
    // (get_next_task_input_data_for_build_probe), which selects the per-partition slot; the
    // scheduler has already pinned this task to that partition's GPU.
    auto const* partitioned = dynamic_cast<const partitioned_operator_data*>(&input_data);
    if (!partitioned) {
      throw std::runtime_error(
        "In sirius_physical_hash_join::execute: BUILD_PROBE expects partitioned_operator_data in "
        "operator " +
        std::to_string(this->get_operator_id()));
    }
    auto const partition_idx = partitioned->get_partition_idx();
    if (!partition_idx.has_value()) {
      throw std::runtime_error(
        "In sirius_physical_hash_join::execute: BUILD_PROBE input carries no partition index in "
        "operator " +
        std::to_string(this->get_operator_id()));
    }
    std::size_t const partition = *partition_idx;
    if (partition >= _partition_build_states.size()) {
      throw std::runtime_error(
        "In sirius_physical_hash_join::execute: BUILD_PROBE partition index " +
        std::to_string(partition) + " out of range (" +
        std::to_string(_partition_build_states.size()) + ") in operator " +
        std::to_string(this->get_operator_id()));
    }
    auto& slot = _partition_build_states[partition];
    if (kept_build_streaming()) {
      // The probe task's identity, which a retry of the task keeps. Not the probe batch's id: one
      // batch can reach the join in two tasks (both arms of a UNION ALL over one CTE), and each
      // of them is a pair of the build. Without an executor the batch's id as issued stands in.
      auto const* delivery  = input_data.delivery();
      auto const issued_ids = partitioned->original_batch_ids();
      return execute_kept_build(input_batches,
                                slot,
                                delivery != nullptr ? delivery->original_task_id
                                                    : (issued_ids.empty() ? 0 : issued_ids.front()),
                                stream);
    }

    if (streams_right_join() && slot.unmatched_issued.load(std::memory_order_acquire)) {
      return emit_unmatched_build_rows(slot, input_batches, stream);
    }

    // BUILD_PROBE sees each popped probe once, so count it through this blocking accessor. Dedup
    // handles OOM rescheduling. Take only _probe_bytes_mutex to avoid inverting the batch-lock /
    // op_state_mutex order used by broadcast cleanup.
    if (!input_batches.empty()) {
      if (auto const* probe_data = input_batches[0].get_data(); probe_data != nullptr) {
        note_probe_bytes_counted(input_batches[0].get_batch_id(),
                                 probe_data->get_uncompressed_data_size_in_bytes());
      }
    }

    if (slot.build_state.load(std::memory_order_acquire) == BUILD_HASH_TABLE_STATE::SCHEDULED) {
      if (input_batches.size() != 2) {
        throw std::runtime_error(
          "In sirius_physical_hash_join::execute: BUILD_PROBE SCHEDULED expects probe + build "
          "batch, got " +
          std::to_string(input_batches.size()) + " batches in operator " +
          std::to_string(this->get_operator_id()));
      }
      auto const publish_build = [&] {
        slot.build_state.store(BUILD_HASH_TABLE_STATE::BUILT, std::memory_order_release);
        // A probe's request can be consumed while this slot is SCHEDULED. Check after
        // publishing BUILT. The queue check and a later push take the same repository
        // mutex, so the later batch's own request will see the built table.
        auto const pipeline = get_pipeline();
        auto* const creator = pipeline ? pipeline->get_task_creator() : nullptr;
        if (creator && !get_port("default")->repo->empty(partition)) { creator->schedule(this); }
      };
      auto const& build_batch_ro = input_batches[1];
#ifdef SIRIUS_WITH_MELD_UNITS
      if (meld) {
        // The slot's single writer, as below. Meld's table is charged to this task, not leased.
        auto* const build_space = build_batch_ro.get_memory_space();
        if (build_space != nullptr) { slot.device_id = build_space->get_device_id(); }
        slot.kept_space  = build_space;
        slot.build_table = build_batch_ro;
        slot.meld_table  = meld->build(build_batch_ro, stream);
        publish_build();
        return meld->probe(
          input_batches[0], build_batch_ro, *slot.meld_table, stream, batch_telemetry());
      }
#endif
      // Held for the table while the key copies ask for their lease: what the table itself
      // leases, by the batch's rows.
      auto build_keys_result =
        prepare_kept_build_keys(build_batch_ro,
                                right_key_col_indices,
                                _hash_key_types,
                                stream,
                                kept_table_bytes(get_cudf_table_view(build_batch_ro).num_rows()));
      cudf::table_view build_keys = build_keys_result.prepared.keys;
      {
        // This partition's slot has a single writer — the one SCHEDULED build task — and no probe
        // task for it runs until build_state becomes BUILT below, so the slot needs no lock. The
        // release-store of build_state publishes these writes to acquiring probe tasks. Distinct
        // partitions build concurrently on their own GPUs.
        auto* const build_space = build_batch_ro.get_memory_space();
        if (build_space != nullptr) { slot.device_id = build_space->get_device_id(); }
        slot.kept_space  = build_space;
        slot.build_table = build_batch_ro;

        bool const filter_join = join_type == duckdb::JoinType::MARK ||
                                 join_type == duckdb::JoinType::SEMI ||
                                 join_type == duckdb::JoinType::ANTI;
        // Decided before the lease below, so the distinctness check stays charged to this task.
        bool const distinct_join =
          !filter_join && (join_type == duckdb::JoinType::INNER || is_left_like(join_type)) &&
          (unique_build_keys ||
           (runtime_distinct_build_probe && compare_nulls() == cudf::null_equality::UNEQUAL &&
            build_keys_are_distinct(build_keys, compare_nulls(), stream)));
        if (filter_join && !mark_is_correlated() && mark_propagates_build_nulls() &&
            !_mark_build_partitioned.load(std::memory_order_acquire)) {
          // Record whether the build keys contain a NULL; MARK three-valued logic needs it at
          // probe time, but the build keys are not retained beyond this scope.
          // A hash-partitioned build uses the join-wide observation instead (slots differ).
          set_build_has_null(_build_has_null, table_has_any_null(build_keys));
        }
        // The slot keeps the table after this task ends: lease its memory, so it is not charged to
        // this task. A correlated MARK also keeps a filter over the rows with a NULL IN key, when
        // there are any, and a copy of their group keys. The copy's fixed-width columns are sized
        // here, so a space without room for them refuses the lease before anything is built.
        auto kept_bytes = kept_table_bytes(build_keys.num_rows());
        if (mark_is_correlated()) {
          auto const null_in_keys = correlated_mark_in_key(build_keys).null_count();
          if (null_in_keys > 0) {
            kept_bytes +=
              kept_table_bytes(null_in_keys) +
              fixed_width_copy_bytes(correlated_mark_group_keys(build_keys), null_in_keys);
          }
        }
        // A streamed RIGHT join keeps a count or a flag for each build row as long as the table.
        auto const build_rows = static_cast<std::size_t>(build_keys.num_rows());
        if (streams_right_join()) {
          kept_bytes += build_rows * (_build_counts ? sizeof(std::int64_t) : sizeof(std::uint8_t));
        }
        build_kept_state(build_space, kept_bytes, stream, [&] {
          // Build into locals and publish them after the sync, so a throw (an OOM retry) leaves no
          // half-built table in the slot and frees them while the lease is charged.
          auto const mr = kept_memory_resource(build_space);
          std::unique_ptr<cudf::filtered_join> filtered_table;
          std::unique_ptr<correlated_mark_build> correlated_mark;
          std::unique_ptr<cudf::distinct_hash_join> distinct_table;
          std::unique_ptr<cudf::hash_join> hash_table;
          std::unique_ptr<rmm::device_uvector<std::int64_t>> match_counts;
          std::unique_ptr<rmm::device_uvector<std::uint8_t>> matched;
          if (streams_right_join() && _build_counts) {
            match_counts =
              std::make_unique<rmm::device_uvector<std::int64_t>>(build_rows, stream, mr);
            CUDF_CUDA_TRY(cudaMemsetAsync(
              match_counts->data(), 0, build_rows * sizeof(std::int64_t), stream.get()));
          } else if (streams_right_join()) {
            matched = std::make_unique<rmm::device_uvector<std::uint8_t>>(build_rows, stream, mr);
            CUDF_CUDA_TRY(cudaMemsetAsync(matched->data(), 0, build_rows, stream.get()));
          }
          if (filter_join) {
            // MARK/SEMI/ANTI: build a reusable filtered_join on the right (filter) keys; each
            // probe batch's semi_join/anti_join returns left-row match indices (scattered into a
            // BOOL8 mark for MARK, gathered as the output rows for SEMI/ANTI).
            filtered_table = make_right_filtered_join_ptr(build_keys, compare_nulls(), stream, mr);
            if (mark_is_correlated()) {
              // The slot keeps the key columns these per-group facts view alive.
              correlated_mark = make_correlated_mark_build(correlated_mark_group_keys(build_keys),
                                                           correlated_mark_in_key(build_keys),
                                                           stream,
                                                           build_space);
            }
            SIRIUS_LOG_DEBUG(
              "sirius_physical_hash_join id {}: using filtered_join (BUILD_PROBE {})",
              this->get_operator_id(),
              duckdb::JoinTypeToString(join_type));
          } else if (distinct_join) {
            distinct_table = std::make_unique<cudf::distinct_hash_join>(
              build_keys, compare_nulls(), 0.5, stream, mr);
            SIRIUS_LOG_DEBUG(
              "sirius_physical_hash_join id {}: using distinct_hash_join (BUILD_PROBE, {})",
              this->get_operator_id(),
              unique_build_keys ? "proven unique" : "runtime-distinct");
          } else {
            hash_table = std::make_unique<cudf::hash_join>(build_keys, compare_nulls(), stream, mr);
          }
          stream.sync();  // Ensure the hash table is fully built before we allow any probe
                          // batches to proceed.
          slot.filtered_table      = std::move(filtered_table);
          slot.correlated_mark     = std::move(correlated_mark);
          slot.distinct_hash_table = std::move(distinct_table);
          slot.hash_table          = std::move(hash_table);
          slot.build_match_counts  = std::move(match_counts);
          slot.build_matched       = std::move(matched);
        });
        // The slot takes the key copies with its table: a build that fails keeps none.
        slot.built_table_cast_columns = std::move(build_keys_result.prepared.owned_cast_columns);
        publish_build();
      }
    }
    if (slot.build_state.load(std::memory_order_acquire) == BUILD_HASH_TABLE_STATE::BUILT) {
#ifdef SIRIUS_WITH_MELD_UNITS
      if (meld) {
        return meld->probe(
          input_batches[0], slot.build_table.value(), *slot.meld_table, stream, batch_telemetry());
      }
#endif
      // Hash table is built, we can process probe batches. The probe-side keys will be processed in
      // the same way as the mixed join path, but with an equality-only predicate.
      auto probe_keys_result =
        prepare_join_keys(input_batches[0], left_key_col_indices, _hash_key_types, stream);
      cudf::table_view probe_keys = probe_keys_result.keys;

      left_full = get_cudf_table_view(input_batches[0]);

      if (join_type == duckdb::JoinType::MARK) {
        // Reuse the persistent filtered_join (built on the right/filter side): probe with this left
        // batch to get its matched left-row indices, then materialize all left rows + BOOL8 mark.
        // A zero-row build batch reaches this path rather than the no-batches fast path above.
        auto semi_indices = slot.filtered_table->semi_join(probe_keys, stream);
        if (mark_is_correlated()) {
          return resolve_correlated_mark_join_result(*semi_indices,
                                                     *slot.correlated_mark,
                                                     correlated_mark_group_keys(probe_keys),
                                                     correlated_mark_in_key(probe_keys),
                                                     left_full,
                                                     lhs_output_columns.col_idxs,
                                                     input_batches[0],
                                                     stream,
                                                     batch_telemetry());
        }
        auto const build_empty = get_cudf_table_view(slot.build_table.value()).num_rows() == 0;
        auto const nulls =
          resolve_mark_null_state(_build_has_null.load(std::memory_order_acquire) > 0, build_empty);
        return resolve_mark_join_result(*semi_indices,
                                        left_full,
                                        lhs_output_columns.col_idxs,
                                        probe_keys,
                                        nulls.build_has_null,
                                        nulls.marks_are_definite,
                                        input_batches[0],
                                        stream,
                                        batch_telemetry());
      }

      if (join_type == duckdb::JoinType::SEMI || join_type == duckdb::JoinType::ANTI) {
        // Reuse the persistent filtered_join (built on the right/filter side): probe with this left
        // batch to get the matched (SEMI) / unmatched (ANTI) left-row indices, then fall through to
        // gather_join_output, which collects the left side only (collect_right is false).
        // right_full stays default-constructed since it is never dereferenced for these join types.
        left_indices = (join_type == duckdb::JoinType::SEMI)
                         ? slot.filtered_table->semi_join(probe_keys, stream)
                         : slot.filtered_table->anti_join(probe_keys, stream);
      } else {
        right_full = slot.build_table.value()
                       .get_data()
                       ->cast<cucascade::gpu_table_representation>()
                       .get_table_view();

        if (slot.distinct_hash_table) {
          // Distinct hash join path (unique build keys, INNER or LEFT only).
          if (join_type == duckdb::JoinType::INNER) {
            auto result   = slot.distinct_hash_table->inner_join(probe_keys, stream);
            left_indices  = std::move(result.first);
            right_indices = std::move(result.second);
          } else {
            // LEFT: returns only build indices; probe indices are implicit [0..N-1].
            auto build_indices = slot.distinct_hash_table->left_join(probe_keys, stream);
            return gather_distinct_left_join_output(left_full,
                                                    right_full,
                                                    lhs_output_columns.col_idxs,
                                                    rhs_output_columns.col_idxs,
                                                    {build_indices->data(), build_indices->size()},
                                                    *input_batches[0].get_memory_space(),
                                                    stream,
                                                    batch_telemetry());
          }
        } else if (probes_in_ranges()) {
          probe_in_ranges(*slot.hash_table, probe_keys, nullptr);
        } else {
          if (join_type == duckdb::JoinType::INNER) {
            auto result   = slot.hash_table->inner_join(probe_keys, {}, stream);
            left_indices  = std::move(result.first);
            right_indices = std::move(result.second);
          } else if (is_left_like(join_type)) {
            auto result   = slot.hash_table->left_join(probe_keys, {}, stream);
            left_indices  = std::move(result.first);
            right_indices = std::move(result.second);
          } else if (join_type == duckdb::JoinType::OUTER) {
            auto result   = slot.hash_table->full_join(probe_keys, {}, stream);
            left_indices  = std::move(result.first);
            right_indices = std::move(result.second);
          } else if (streams_right_join() && (slot.build_matched || slot.build_match_counts)) {
            // Matched pairs now; the partition's final task emits the build rows none matched.
            auto result   = slot.hash_table->inner_join(probe_keys, {}, stream);
            left_indices  = std::move(result.first);
            right_indices = std::move(result.second);
            // Marks can be set twice; counts are added at the end of the task (see below).
            if (slot.build_matched) {
              mark_build_matches(*slot.build_matched, *right_indices, stream);
              // The emit task gathers its NULL probe columns from this schema.
              (void)probe_schema(&left_full);
            }
            streamed_right_probe = &slot;
          } else {
            throw std::runtime_error("Unsupported join type in BUILD_PROBE mode: " +
                                     duckdb::JoinTypeToString(join_type));
          }
        }
      }

    } else {
      throw std::runtime_error(std::format(
        "In sirius_physical_hash_join::execute: invalid hash table build state {} for partition {} "
        "in BUILD_PROBE mode for operator id {}",
        static_cast<int>(slot.build_state.load(std::memory_order_acquire)),
        partition,
        this->get_operator_id()));
    }

  } else if (_join_mode == HASH_JOIN_MODE::MIXED_JOIN) {
    if (input_batches.size() != 2) {
      throw std::runtime_error("Expected 2 input batches for hash join, got " +
                               std::to_string(input_batches.size()) + " input batches");
    }
    left_full  = get_cudf_table_view(input_batches[0]);
    right_full = get_cudf_table_view(input_batches[1]);
    // Mixed join: equality conditions drive the hash table; inequality conditions are evaluated
    // via a cuDF AST binary predicate on the full input tables.
    auto left_keys_result =
      prepare_join_keys(input_batches[0], left_key_col_indices, _hash_key_types, stream);
    auto right_keys_result =
      prepare_join_keys(input_batches[1], right_key_col_indices, _hash_key_types, stream);
    cudf::table_view left_eq  = left_keys_result.keys;
    cudf::table_view right_eq = right_keys_result.keys;

    sirius::gpu_expression_translator translator(stream, cudf::get_current_device_resource_ref());
    auto pred =
      translator.translate_join_conditions(conditions, num_equality_conditions, conditions.size());
    if (!pred) {
      throw std::runtime_error(
        "In sirius_physical_hash_join: failed to translate mixed join inequality conditions to "
        "cuDF AST predicate");
    }

    if (join_type == duckdb::JoinType::MARK) {
      if (mark_is_correlated()) {
        // The hash keys are the correlation keys; the IN key is the predicate's two operands.
        // Only those two columns are the conditional tables: cuDF's build-side dedup in
        // mixed_left_semi_join compares every conditional column, so an unrelated payload column
        // of a type it cannot compare (a LIST) would make the join fail.
        auto const& in_key    = conditions.back();
        auto const& left_ref  = in_key.left->get<sirius::ast::reference>();
        auto const& right_ref = in_key.right->get<sirius::ast::reference>();
        auto const left_in_key =
          left_full.column(static_cast<cudf::size_type>(left_ref.column_index));
        auto const right_in_key =
          right_full.column(static_cast<cudf::size_type>(right_ref.column_index));
        // The same comparison over column 0 of each one-column conditional table.
        duckdb::vector<sirius::join_condition> in_key_condition;
        in_key_condition.push_back(
          {std::make_unique<sirius::ast::node>(sirius::ast::reference{0U, left_ref.return_type()}),
           std::make_unique<sirius::ast::node>(sirius::ast::reference{0U, right_ref.return_type()}),
           in_key.comparison});
        auto in_key_pred = translator.translate_join_conditions(in_key_condition, 0, 1);
        if (!in_key_pred) {
          throw std::runtime_error(
            "In sirius_physical_hash_join: failed to translate the correlated MARK join's IN key "
            "comparison to a cuDF AST predicate");
        }
        auto semi_indices = cudf::mixed_left_semi_join(left_eq,
                                                       right_eq,
                                                       cudf::table_view({left_in_key}),
                                                       cudf::table_view({right_in_key}),
                                                       in_key_pred->back(),
                                                       compare_nulls(),
                                                       stream);
        auto const build  = make_correlated_mark_build(right_eq, right_in_key, stream);
        return resolve_correlated_mark_join_result(*semi_indices,
                                                   *build,
                                                   left_eq,
                                                   left_in_key,
                                                   left_full,
                                                   lhs_output_columns.col_idxs,
                                                   input_batches[0],
                                                   stream,
                                                   batch_telemetry());
      }
      // The constructor rejects any other MARK join with an inequality condition.
      throw std::logic_error(
        "sirius_physical_hash_join: only a correlated MARK join runs as a mixed join, in "
        "operator " +
        std::to_string(this->get_operator_id()));
    } else if (probes_in_ranges()) {
      // cudf's mixed join is this equality join followed by the predicate filter.
      cudf::hash_join const hash_table(right_eq, compare_nulls(), stream);
      probe_in_ranges(hash_table, left_eq, &pred->back());
    } else if (join_type == duckdb::JoinType::INNER) {
      auto result = cudf::mixed_inner_join(
        left_eq, right_eq, left_full, right_full, pred->back(), compare_nulls(), {}, stream);
      left_indices  = std::move(result.first);
      right_indices = std::move(result.second);
    } else if (is_left_like(join_type)) {
      auto result = cudf::mixed_left_join(
        left_eq, right_eq, left_full, right_full, pred->back(), compare_nulls(), {}, stream);
      left_indices  = std::move(result.first);
      right_indices = std::move(result.second);
    } else if (join_type == duckdb::JoinType::RIGHT) {
      // Implement as a swapped left join: right becomes the probe side, left becomes the build
      // side. The predicate is rebuilt with LEFT/RIGHT table references flipped to match.
      auto swapped_pred = translator.translate_join_conditions(
        conditions, num_equality_conditions, conditions.size(), /*swap_sides=*/true);
      if (!swapped_pred) {
        throw std::runtime_error(
          "In sirius_physical_hash_join: failed to translate swapped predicate for RIGHT mixed "
          "join");
      }
      auto result   = cudf::mixed_left_join(right_eq,
                                          left_eq,
                                          right_full,
                                          left_full,
                                          swapped_pred->back(),
                                          compare_nulls(),
                                            {},
                                          stream);
      right_indices = std::move(result.first);
      left_indices  = std::move(result.second);
    } else if (join_type == duckdb::JoinType::OUTER) {
      auto result = cudf::mixed_full_join(
        left_eq, right_eq, left_full, right_full, pred->back(), compare_nulls(), {}, stream);
      left_indices  = std::move(result.first);
      right_indices = std::move(result.second);
    } else if (join_type == duckdb::JoinType::SEMI || join_type == duckdb::JoinType::ANTI) {
      left_indices =
        join_type == duckdb::JoinType::SEMI
          ? cudf::mixed_left_semi_join(
              left_eq, right_eq, left_full, right_full, pred->back(), compare_nulls(), stream)
          : cudf::mixed_left_anti_join(
              left_eq, right_eq, left_full, right_full, pred->back(), compare_nulls(), stream);
    } else if (join_type == duckdb::JoinType::RIGHT_SEMI ||
               join_type == duckdb::JoinType::RIGHT_ANTI) {
      auto swapped_pred = translator.translate_join_conditions(
        conditions, num_equality_conditions, conditions.size(), /*swap_sides=*/true);
      if (!swapped_pred) {
        throw std::runtime_error(
          "In sirius_physical_hash_join: failed to translate swapped predicate for RIGHT_SEMI/ANTI "
          "mixed join");
      }
      right_indices = join_type == duckdb::JoinType::RIGHT_SEMI
                        ? cudf::mixed_left_semi_join(right_eq,
                                                     left_eq,
                                                     right_full,
                                                     left_full,
                                                     swapped_pred->back(),
                                                     compare_nulls(),
                                                     stream)
                        : cudf::mixed_left_anti_join(right_eq,
                                                     left_eq,
                                                     right_full,
                                                     left_full,
                                                     swapped_pred->back(),
                                                     compare_nulls(),
                                                     stream);
    } else {
      throw std::runtime_error("Unsupported join type for mixed join: " +
                               duckdb::JoinTypeToString(join_type));
    }
  } else {  // STANDARD HASH JOIN
    if (input_batches.size() != 2) {
      throw std::runtime_error("Expected 2 input batches for hash join, got " +
                               std::to_string(input_batches.size()) + " input batches");
    }
    left_full  = get_cudf_table_view(input_batches[0]);
    right_full = get_cudf_table_view(input_batches[1]);
    auto left_keys_result =
      prepare_join_keys(input_batches[0], left_key_col_indices, _hash_key_types, stream);
    auto right_keys_result =
      prepare_join_keys(input_batches[1], right_key_col_indices, _hash_key_types, stream);
    cudf::table_view left_keys  = left_keys_result.keys;
    cudf::table_view right_keys = right_keys_result.keys;

    if (unique_build_keys && (join_type == duckdb::JoinType::INNER || is_left_like(join_type))) {
      // Distinct hash join: build on right (build) keys, probe with left (probe) keys.
      // Only reached for pure-equal joins (build-uniqueness gate), so compare_nulls()
      // is UNEQUAL here.
      cudf::distinct_hash_join dht(right_keys, compare_nulls(), 0.5, stream);
      SIRIUS_LOG_DEBUG("sirius_physical_hash_join id {}: using distinct_hash_join (STANDARD)",
                       this->get_operator_id());
      if (join_type == duckdb::JoinType::INNER) {
        auto result   = dht.inner_join(left_keys, stream);
        left_indices  = std::move(result.first);
        right_indices = std::move(result.second);
      } else {
        // LEFT: returns only build indices; probe indices are implicit.
        auto build_indices = dht.left_join(left_keys, stream);
        return gather_distinct_left_join_output(left_full,
                                                right_full,
                                                lhs_output_columns.col_idxs,
                                                rhs_output_columns.col_idxs,
                                                {build_indices->data(), build_indices->size()},
                                                *input_batches[0].get_memory_space(),
                                                stream,
                                                batch_telemetry());
      }
    } else if (probes_in_ranges()) {
      // As cudf::inner_join does, an INNER join builds its table over the smaller side. The full
      // batches decide it, so every range task of a batch probes the same side.
      bool const probe_right =
        join_type == duckdb::JoinType::INNER && left_full.num_rows() < right_full.num_rows();
      cudf::hash_join const hash_table(
        probe_right ? left_keys : right_keys, compare_nulls(), stream);
      probe_in_ranges(hash_table, probe_right ? right_keys : left_keys, nullptr, probe_right);
    } else if (join_type == duckdb::JoinType::INNER) {
      auto join_result = cudf::inner_join(left_keys, right_keys, compare_nulls(), stream);
      left_indices     = std::move(join_result.first);
      right_indices    = std::move(join_result.second);
    } else if (is_left_like(join_type)) {
      auto join_result = cudf::left_join(left_keys, right_keys, compare_nulls(), stream);
      left_indices     = std::move(join_result.first);
      right_indices    = std::move(join_result.second);
    } else if (join_type == duckdb::JoinType::RIGHT) {
      auto join_result = cudf::left_join(right_keys, left_keys, compare_nulls(), stream);
      right_indices    = std::move(join_result.first);
      left_indices     = std::move(join_result.second);
      if (_build_counts) {
        // This task holds the whole probe of its build rows, so their counts are final.
        rmm::device_uvector<std::int64_t> counts(static_cast<std::size_t>(right_full.num_rows()),
                                                 stream);
        CUDF_CUDA_TRY(
          cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(std::int64_t), stream.get()));
        count_probe_matches(counts, left_full, *left_indices, *right_indices, stream);
        auto out = build_count_table(std::move(counts), right_full, stream);
        return std::make_unique<pipelineable_operator_data>(
          std::vector<std::shared_ptr<::cucascade::data_batch>>{make_data_batch(
            std::move(out), *input_batches[0].get_memory_space(), stream, batch_telemetry())});
      }
    } else if (join_type == duckdb::JoinType::SEMI) {
      auto filtered_join_object = make_right_filtered_join(right_keys, compare_nulls(), stream);
      left_indices              = filtered_join_object.semi_join(left_keys, stream);
    } else if (join_type == duckdb::JoinType::RIGHT_SEMI) {
      auto filtered_join_object = make_right_filtered_join(left_keys, compare_nulls(), stream);
      right_indices             = filtered_join_object.semi_join(right_keys, stream);
    } else if (join_type == duckdb::JoinType::ANTI) {
      auto filtered_join_object = make_right_filtered_join(right_keys, compare_nulls(), stream);
      left_indices              = filtered_join_object.anti_join(left_keys, stream);
    } else if (join_type == duckdb::JoinType::RIGHT_ANTI) {
      auto filtered_join_object = make_right_filtered_join(left_keys, compare_nulls(), stream);
      right_indices             = filtered_join_object.anti_join(right_keys, stream);
    } else if (join_type == duckdb::JoinType::MARK) {
      // MARK join: output ALL left rows + a BOOL8 column indicating match presence.
      // Use a semi join to find which left rows have matches in the right table; both APIs
      // return left-side match indices that resolve_mark_join_result scatters into the BOOL8 mark.
      //
      // Adaptive build side: filtered_join builds on the right; when the right (probe) side is
      // much larger than the left (output) side, building on the smaller left via cudf::mark_join
      // is faster (see issue #510 microbenchmark). Crossover is hardware-dependent and configured
      // via operator_params::mark_join_build_switch_ratio (0 disables).
      auto const resolve_marks = [&](cudf::device_span<cudf::size_type const> semi_indices) {
        if (mark_is_correlated()) {
          auto const build = make_correlated_mark_build(
            correlated_mark_group_keys(right_keys), correlated_mark_in_key(right_keys), stream);
          return resolve_correlated_mark_join_result(semi_indices,
                                                     *build,
                                                     correlated_mark_group_keys(left_keys),
                                                     correlated_mark_in_key(left_keys),
                                                     left_full,
                                                     lhs_output_columns.col_idxs,
                                                     input_batches[0],
                                                     stream,
                                                     batch_telemetry());
        }
        auto const nulls =
          resolve_mark_null_state(table_has_any_null(right_keys), right_keys.num_rows() == 0);
        return resolve_mark_join_result(semi_indices,
                                        left_full,
                                        lhs_output_columns.col_idxs,
                                        left_keys,
                                        nulls.build_has_null,
                                        nulls.marks_are_definite,
                                        input_batches[0],
                                        stream,
                                        batch_telemetry());
      };
      if (mark_join_build_switch_ratio > 0.0 && left_full.num_rows() > 0 &&
          static_cast<double>(right_full.num_rows()) >=
            mark_join_build_switch_ratio * static_cast<double>(left_full.num_rows())) {
        SIRIUS_LOG_DEBUG(
          "sirius_physical_hash_join id {}: MARK using cudf::mark_join (build on left, "
          "left_rows={}, right_rows={})",
          this->get_operator_id(),
          left_full.num_rows(),
          right_full.num_rows());
        auto mark_join_object = make_left_mark_join(left_keys, compare_nulls(), stream);
        return resolve_marks(*mark_join_object.semi_join(right_keys, stream));
      }
      auto filtered_join_object = make_right_filtered_join(right_keys, compare_nulls(), stream);
      return resolve_marks(*filtered_join_object.semi_join(left_keys, stream));
    } else if (join_type == duckdb::JoinType::OUTER) {
      auto join_result = cudf::full_join(left_keys, right_keys, compare_nulls(), stream);
      left_indices     = std::move(join_result.first);
      right_indices    = std::move(join_result.second);
    } else {
      throw std::runtime_error("Unsupported join type: " + duckdb::JoinTypeToString(join_type));
    }
  }

  if (join_type == duckdb::JoinType::SINGLE && left_indices && right_indices) {
    auto pairs = keep_one_match_per_probe_row(*left_indices, *right_indices, stream);
    // Every probe row has at least one pair, so fewer distinct left indices than pairs means
    // some probe row matched more than one build row.
    if (single_join_error_on_multiple_rows_ &&
        pairs->num_rows() != static_cast<cudf::size_type>(left_indices->size())) {
      throw duckdb::InvalidInputException(
        "More than one row returned by a subquery used as an expression - scalar subqueries can "
        "only return a single row.\n\nUse \"SET scalar_subquery_error_on_multiple_rows=false\" to "
        "revert to previous behavior of returning a random row.");
    }
    auto const left_map  = pairs->get_column(0).view();
    auto const right_map = pairs->get_column(1).view();
    return gather_join_output_from_maps(join_type,
                                        left_full,
                                        right_full,
                                        lhs_output_columns.col_idxs,
                                        rhs_output_columns.col_idxs,
                                        &left_map,
                                        &right_map,
                                        *input_batches[0].get_memory_space(),
                                        stream,
                                        batch_telemetry(),
                                        _hash_partition_bytes);
  }

  if (probe_range && !ranged) {
    throw std::logic_error(
      "sirius_physical_hash_join: a probe range task did not probe in ranges, in operator " +
      std::to_string(this->get_operator_id()));
  }

  if (streamed_right_probe != nullptr) {
    auto& slot = *streamed_right_probe;
    // An OOM retry runs this task again on the same probe batch. So everything that allocates
    // comes before the counts change, and the unmatched rows go out in a task of their own.
    std::unique_ptr<operator_data> output;
    if (_build_counts) {
      output = std::make_unique<pipelineable_operator_data>(
        std::vector<std::shared_ptr<::cucascade::data_batch>>{
          make_data_batch(empty_count_table(right_full),
                          *input_batches[0].get_memory_space(),
                          stream,
                          batch_telemetry())});
    } else {
      output = gather_join_output(join_type,
                                  left_full,
                                  right_full,
                                  lhs_output_columns.col_idxs,
                                  rhs_output_columns.col_idxs,
                                  std::move(left_indices),
                                  std::move(right_indices),
                                  *input_batches[0].get_memory_space(),
                                  stream,
                                  batch_telemetry(),
                                  _hash_partition_bytes);
    }
    if (_build_counts) {
      count_probe_matches(
        *slot.build_match_counts, left_full, *left_indices, *right_indices, stream);
    }
    // The emit task reads the marks or counts on another stream.
    stream.sync();
    bool const drained = slot.probes_in_flight.fetch_sub(1, std::memory_order_acq_rel) == 1;
    // Nothing else polls this join once its probe pipeline has finished, so the last probe task
    // requests the emit task. If the probe pipeline finishes later, its completion polls instead.
    if (auto* probe_port = get_port("default");
        drained && probe_port->src_pipeline && probe_port->src_pipeline->is_pipeline_finished()) {
      if (auto pipeline = get_pipeline(); pipeline && pipeline->get_task_creator()) {
        pipeline->get_task_creator()->schedule(this);
      }
    }
    return output;
  }

  auto output = gather_join_output(join_type,
                                   left_full,
                                   right_full,
                                   lhs_output_columns.col_idxs,
                                   rhs_output_columns.col_idxs,
                                   std::move(left_indices),
                                   std::move(right_indices),
                                   *input_batches[0].get_memory_space(),
                                   stream,
                                   batch_telemetry(),
                                   _hash_partition_bytes);

  // Queued only once this task's range is joined, so a retried task cannot queue its ranges twice.
  if (ranged && !ranged->later_ends.empty()) {
    pending_probe_ranges pending;
    auto const& batches = input.get_data_batches();
    pending.batches.push_back(batches[0]);
    // A BUILD_PROBE range probes the partition's built hash table, so it carries no build batch.
    if (_join_mode != HASH_JOIN_MODE::BUILD_PROBE) { pending.batches.push_back(batches[1]); }
    if (auto const* partitioned = dynamic_cast<const partitioned_operator_data*>(&input_data)) {
      pending.partition = partitioned->get_partition_idx();
    }
    pending.next_begin = probe_offset + ranged->end;
    pending.ends       = std::move(ranged->later_ends);
    for (auto& end : pending.ends) {
      end += probe_offset;
    }
    SIRIUS_LOG_DEBUG(
      "sirius_physical_hash_join id {}: joining probe rows [{}, {}) in {} probe range tasks",
      this->get_operator_id(),
      probe_offset,
      pending.ends.back(),
      pending.ends.size() + 1);
    {
      std::lock_guard<std::mutex> lg(_pending_probe_ranges_mutex);
      _pending_probe_ranges.push_back(std::move(pending));
    }
    if (auto pipeline = get_pipeline(); pipeline && pipeline->get_task_creator()) {
      pipeline->get_task_creator()->schedule(this);
    }
  }
  return output;
}

void sirius_physical_hash_join::count_probe_matches(
  rmm::device_uvector<std::int64_t>& counts,
  cudf::table_view const& probe_view,
  cudf::device_span<cudf::size_type const> probe_rows,
  cudf::device_span<cudf::size_type const> build_rows,
  ::cuda::stream_ref stream) const
{
  cudf::bitmask_type const* mask = nullptr;
  cudf::size_type offset         = 0;
  if (auto const value = _build_counts->probe_value) {
    auto const column = probe_view.column(*value);
    if (column.nullable()) {
      mask   = column.null_mask();
      offset = column.offset();
    }
  }
  count_build_matches(counts, probe_rows, build_rows, mask, offset, stream);
}

std::unique_ptr<cudf::table> sirius_physical_hash_join::build_count_table(
  rmm::device_uvector<std::int64_t> counts,
  cudf::table_view const& build_view,
  ::cuda::stream_ref stream) const
{
  fill_unmatched_counts(counts, _build_counts->unmatched_fill, stream);
  auto const rows = static_cast<cudf::size_type>(counts.size());
  // Equal build keys, NULLs among them, make one group: P build rows each carry the key's count.
  cudf::groupby::groupby grouped(cudf::table_view({build_view.column(_build_counts->build_key)}),
                                 cudf::null_policy::INCLUDE);
  std::vector<cudf::groupby::aggregation_request> requests(1);
  requests[0].values =
    cudf::column_view{cudf::data_type{cudf::type_id::INT64}, rows, counts.data(), nullptr, 0};
  requests[0].aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  auto [keys, results] = grouped.aggregate(requests, stream);
  auto columns         = keys->release();
  columns.push_back(std::move(results[0].results[0]));
  return std::make_unique<cudf::table>(std::move(columns));
}

cudf::table_view sirius_physical_hash_join::probe_schema(cudf::table_view const* seen)
{
  std::call_once(_probe_schema_once, [&] {
    if (seen == nullptr) {
      auto const& probe_child = *children[0];
      _probe_schema           = probe_child.has_physical_overrides()
                                  ? sirius::make_empty_table(probe_child.get_physical_types())
                                  : sirius::make_empty_table(probe_child.get_types());
      return;
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (auto const& column : *seen) {
      // A dictionary carrier becomes STRING, as in make_empty_table.
      columns.push_back(column.type().id() == cudf::type_id::DICTIONARY32
                          ? cudf::make_empty_column(cudf::type_id::STRING)
                          : cudf::empty_like(column));
    }
    _probe_schema = std::make_unique<cudf::table>(std::move(columns));
  });
  return _probe_schema->view();
}

void sirius_physical_hash_join::release_streamed_slot(per_partition_build_state& slot,
                                                      ::cuda::stream_ref stream)
{
  {
    // The build task that allocated these has ended: free them without crediting this task. A
    // slot that was never built has no kept space, and the counts its emit task made are its own.
    auto const release = uncharge_kept_memory(slot.kept_space, stream);
    slot.hash_table.reset();
    slot.built_table_cast_columns.clear();
    slot.build_matched.reset();
    slot.build_match_counts.reset();
  }
  slot.build_table = std::nullopt;
  slot.kept_space  = nullptr;
  slot.build_batch.reset();
  slot.build_state.store(BUILD_HASH_TABLE_STATE::DESTROYED, std::memory_order_release);
}

std::unique_ptr<operator_data> sirius_physical_hash_join::emit_unmatched_build_rows(
  per_partition_build_state& slot,
  std::vector<::cucascade::read_only_data_batch> const& input_batches,
  ::cuda::stream_ref stream)
{
  if (input_batches.size() != 1) {
    throw std::runtime_error(
      "In sirius_physical_hash_join::emit_unmatched_build_rows: expected the build batch alone, "
      "got " +
      std::to_string(input_batches.size()) + " batches in operator " +
      std::to_string(this->get_operator_id()));
  }
  auto const build_view = get_cudf_table_view(input_batches[0]);
  auto& space           = *input_batches[0].get_memory_space();
  std::unique_ptr<operator_data> output;
  if (_build_counts) {
    auto const rows = static_cast<std::size_t>(build_view.num_rows());
    if (!slot.build_match_counts) {
      slot.build_match_counts = std::make_unique<rmm::device_uvector<std::int64_t>>(rows, stream);
      CUDF_CUDA_TRY(cudaMemsetAsync(
        slot.build_match_counts->data(), 0, rows * sizeof(std::int64_t), stream.get()));
    }
    // A copy: the slot keeps its counts until the output exists, for an OOM retry of this task.
    rmm::device_uvector<std::int64_t> counts(*slot.build_match_counts, stream);
    output = std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<::cucascade::data_batch>>{
        make_data_batch(build_count_table(std::move(counts), build_view, stream),
                        space,
                        stream,
                        batch_telemetry())});
  } else {
    auto const build_rows =
      unmatched_build_rows(slot.build_matched.get(), build_view.num_rows(), stream);
    auto const probe_rows = no_match_rows(build_rows->size(), stream);
    auto const probe_map  = as_gather_map(*probe_rows);
    auto const build_map  = as_gather_map(*build_rows);
    output                = gather_join_output_from_maps(duckdb::JoinType::RIGHT,
                                          probe_schema(nullptr),
                                          build_view,
                                          lhs_output_columns.col_idxs,
                                          rhs_output_columns.col_idxs,
                                          &probe_map,
                                          &build_map,
                                          space,
                                          stream,
                                          batch_telemetry(),
                                          _hash_partition_bytes);
  }
  stream.sync();
  release_streamed_slot(slot, stream);
  return output;
}

void sirius_physical_hash_join::push_data_batch_partitioned(
  std::string_view port_id,
  std::shared_ptr<::cucascade::data_batch> batch,
  std::size_t partition_idx)
{
  auto const deposit = [&] {
    sirius_physical_partition_consumer_operator::push_data_batch_partitioned(
      port_id, batch, partition_idx);
  };
  if (port_id == "build" && batch) {
    bool const accumulated = _dynamic_filter_session.accumulation_claimed();
    bool whole             = false;
    bool report_incomplete = false;
    {
      std::scoped_lock lock(op_state_mutex);
      whole             = _build_arrives_whole;
      report_incomplete = !whole && !accumulated && _dynamic_filter_session.plan().enabled() &&
                          !_build_not_whole_reported;
      if (report_incomplete) { _build_not_whole_reported = true; }
    }
    if (report_incomplete) {
      SIRIUS_LOG_DEBUG(
        "[sirius_physical_hash_join] dynamic filter skipped (id={}): build is not one whole "
        "delivery.",
        get_operator_id());
      if (_dynamic_filter_stats) {
        _dynamic_filter_stats->publications_skipped_build_not_whole.fetch_add(
          1, std::memory_order_relaxed);
      }
    }
    if (whole) {
      _dynamic_filter_session.observe_whole_build(complete_build_delivery{batch}, deposit);
      return;
    }
  }

  deposit();
}

void sirius_physical_hash_join::on_finalize_operator()
{
  _dynamic_filter_session.finalize_input();
  std::scoped_lock lg(op_state_mutex);

  // A join that stops early (a LIMIT above it was met) leaves recorded batches without a last
  // step. No task of this join is running: free their bits, or a counting join's counts, on the
  // GPU that holds them, without crediting whatever reservation this thread holds.
  std::size_t freed = 0;
  for (auto const& bits : _matches.release_all()) {
    std::scoped_lock lock(bits->mutex);
    if (!bits->words && !bits->counts) { continue; }
    std::optional<rmm::cuda_set_device_raii> device_guard;
    if (bits->space != nullptr) {
      device_guard.emplace(rmm::cuda_device_id{bits->space->get_device_id()});
    }
    auto const release = uncharge_kept_memory(bits->space, cudf::get_default_stream());
    bits->words.reset();
    bits->counts.reset();
    ++freed;
  }
  if (freed != 0) {
    SIRIUS_LOG_DEBUG(
      "hash join: operator {} stopped early and freed the match bits or counts of {} batches",
      this->get_operator_id(),
      freed);
  }

  if (_join_mode == HASH_JOIN_MODE::BUILD_PROBE) {
    // Each partition's hash table lives on the GPU its placement names. Free every slot on the
    // device it was built on so cuco/rmm releases memory in the right device context.
    for (auto& slot : _partition_build_states) {
      std::optional<rmm::cuda_set_device_raii> device_guard;
      if (slot.device_id >= 0) { device_guard.emplace(rmm::cuda_device_id{slot.device_id}); }
      {
        // The tasks that allocated these have ended: free them without crediting whatever
        // reservation this thread holds.
        auto const release = uncharge_kept_memory(slot.kept_space, cudf::get_default_stream());
        slot.hash_table.reset();
        slot.distinct_hash_table.reset();
        slot.filtered_table.reset();
        slot.correlated_mark.reset();
        slot.built_table_cast_columns.clear();
        slot.build_matched.reset();
        slot.build_match_counts.reset();
        slot.meld_table.reset();
      }
      slot.kept_build_batch.reset();
      slot.build_table = std::nullopt;
      slot.kept_space  = nullptr;
      slot.build_batch.reset();
      slot.build_state.store(BUILD_HASH_TABLE_STATE::DESTROYED, std::memory_order_release);
    }
  }
}

}  // namespace op
}  // namespace sirius
