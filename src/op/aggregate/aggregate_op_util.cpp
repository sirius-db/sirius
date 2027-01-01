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

#include "op/aggregate/aggregate_op_util.hpp"

#include "cudf/cudf_utils.hpp"
#include "duckdb/common/assert.hpp"
#include "expression/aggregate_id.hpp"
#include "expression/ast/node.hpp"
#include "op/cudf_sort_order.hpp"
#include "sirius/exception.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/memory_resource>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>

namespace sirius {
namespace op {

namespace {

// Single place that builds the "Unsupported aggregate function: <name>" diagnostic so the
// message (and the aggregate_id -> name lookup) is not repeated at every rejection site.
[[noreturn]] void throw_unsupported_aggregate(sirius::aggregate_id fid,
                                              std::string_view detail = {})
{
  auto const name = sirius::to_duckdb_aggregate_name(fid);
  throw std::runtime_error(detail.empty()
                             ? std::format("Unsupported aggregate function: {}", name)
                             : std::format("Unsupported aggregate function: {} {}", name, detail));
}

}  // namespace

std::optional<cudf::aggregation::Kind> to_cudf_aggregation_kind(sirius::aggregate_id id)
{
  switch (id) {
    case sirius::aggregate_id::sum:
    case sirius::aggregate_id::sum_no_overflow: return cudf::aggregation::Kind::SUM;
    case sirius::aggregate_id::count: return cudf::aggregation::Kind::COUNT_VALID;
    case sirius::aggregate_id::count_star: return cudf::aggregation::Kind::COUNT_ALL;
    case sirius::aggregate_id::min: return cudf::aggregation::Kind::MIN;
    case sirius::aggregate_id::max: return cudf::aggregation::Kind::MAX;
    case sirius::aggregate_id::stddev_samp: return cudf::aggregation::Kind::M2;
    case sirius::aggregate_id::list: return cudf::aggregation::Kind::COLLECT_LIST;
    case sirius::aggregate_id::avg:
    case sirius::aggregate_id::first: return std::nullopt;
  }
  return std::nullopt;
}

bool is_wide_integer_sum(sirius::aggregate_id id, sirius::logical_type const& input_type)
{
  if (id != sirius::aggregate_id::sum && id != sirius::aggregate_id::avg) { return false; }
  switch (input_type.id()) {
    case sirius::type_id::INTEGER:
    case sirius::type_id::BIGINT: return true;
    default: return false;
  }
}

bool sums_decimal128_input(sirius::ast::aggregate const& aggregate)
{
  auto const id = aggregate.function();
  if (id != sirius::aggregate_id::sum && id != sirius::aggregate_id::avg) { return false; }
  if (aggregate.arguments().empty()) { return false; }
  auto const input = sirius::get_cudf_type(aggregate.arguments()[0]->return_type());
  return input && input->id() == cudf::type_id::DECIMAL128;
}

bool grouped_aggregate_layout::matches_output(std::span<aggregate_slot const> slots) const noexcept
{
  std::size_t plain_count = 0;
  std::size_t first_count = 0;
  for (auto const& slot : slots) {
    if (auto const* plain = std::get_if<plain_slot>(&slot)) {
      if (first_count > 0 || plain->partial_idx != plain_count++) { return false; }
    } else if (auto const* first = std::get_if<first_slot>(&slot)) {
      if (first->carried_idx != first_count++) { return false; }
    } else {
      return false;
    }
  }
  return plain_count == num_partials() && first_count == num_carried();
}

CudfAggregateDefinitions convert_duckdb_aggregates_to_cudf(
  const duckdb::vector<std::unique_ptr<sirius::ast::node>>& groups_p,
  const duckdb::vector<std::unique_ptr<sirius::ast::node>>& expressions)
{
  CudfAggregateDefinitions result;
  std::size_t first_count = 0;
  // The type of every child column a FIRST reads, for the carried block's types.
  std::unordered_map<int, sirius::logical_type> carried_types;

  // 1. Extract group_idx from groups_p
  for (const auto& group : groups_p) {
    auto const& ref =
      sirius::ast::require_reference(group.get(), "convert_duckdb_aggregates_to_cudf group");
    result.group_idx.push_back(static_cast<int>(ref.column_index));
    result.local_types.push_back(group->return_type());
  }

  // 2. Extract aggregates (cudf::aggregation::Kind) from expressions
  for (const auto& aggregate : expressions) {
    auto const& aggr = sirius::ast::require_aggregate(
      aggregate.get(), "convert_duckdb_aggregates_to_cudf aggregate");
    auto const fid       = aggr.function();
    auto const& children = aggr.arguments();
    bool const wide = !children.empty() && is_wide_integer_sum(fid, children[0]->return_type());

    if (fid == sirius::aggregate_id::stddev_samp && aggr.distinct()) {
      throw_unsupported_aggregate(fid, "with DISTINCT");
    }
    if (fid == sirius::aggregate_id::list && aggr.distinct()) {
      throw_unsupported_aggregate(fid, "with DISTINCT");
    }
    if (fid != sirius::aggregate_id::first && !aggr.order().empty()) {
      throw_unsupported_aggregate(fid, "with an ORDER BY");
    }
    if (fid != sirius::aggregate_id::first && aggr.filtered()) {
      throw_unsupported_aggregate(fid, "with a FILTER");
    }

    // Handle AVG specially: it expands into SUM + COUNT_VALID
    if (fid == sirius::aggregate_id::avg) {
      D_ASSERT(children.size() == 1);
      D_ASSERT(children[0]->is_reference());
      auto col_idx = static_cast<int>(children[0]->as_reference().column_index);

      size_t sum_position = result.cudf_aggregates.size();
      result.cudf_aggregates.push_back(cudf::aggregation::Kind::SUM);
      result.cudf_aggregate_idx.push_back(col_idx);
      result.cudf_aggregate_struct_col_indices.push_back({});
      result.cudf_aggregates.push_back(cudf::aggregation::Kind::COUNT_VALID);
      result.cudf_aggregate_idx.push_back(col_idx);
      result.cudf_aggregate_struct_col_indices.push_back({});
      result.aggregate_slots.push_back(
        avg_slot{.sum_idx               = sum_position,
                 .output_type           = sirius::require_cudf_type(aggr.return_type()),
                 .is_wide_integer_sum   = wide,
                 .sums_decimal128_input = sums_decimal128_input(aggr)});
      auto sum_type = children[0]->return_type();
      switch (sum_type.id()) {
        case sirius::type_id::TINYINT:
        case sirius::type_id::SMALLINT:
        case sirius::type_id::INTEGER:
          sum_type = sirius::logical_type::make(sirius::type_id::BIGINT);
          break;
        case sirius::type_id::UTINYINT:
        case sirius::type_id::USMALLINT:
        case sirius::type_id::UINTEGER:
          sum_type = sirius::logical_type::make(sirius::type_id::UBIGINT);
          break;
        default: break;
      }
      // Groupby widens decimal SUM by one carrier width.
      if (sum_type.id() == sirius::type_id::DECIMAL) {
        auto const ct = sirius::require_cudf_type(sum_type);
        if (ct.id() == cudf::type_id::DECIMAL32)
          sum_type = sirius::logical_type::make_decimal(18, sum_type.decimal_scale());
        if (ct.id() == cudf::type_id::DECIMAL64)
          sum_type = sirius::logical_type::make_decimal(38, sum_type.decimal_scale());
      }
      result.local_types.push_back(sum_type);
      result.local_types.push_back(sirius::logical_type::make(sirius::type_id::BIGINT));
      result.has_avg = true;
      continue;
    }

    // Handle COUNT(DISTINCT col) and COUNT(DISTINCT (col1, col2, ...)):
    // Use COLLECT_SET locally; merge via MERGE_SETS; then count list elements.
    // For multi-column, a struct column is synthesized from the component columns.
    if (aggr.distinct() && fid == sirius::aggregate_id::count) {
      D_ASSERT(children.size() == 1);
      auto const& child = *children[0];
      size_t position   = result.cudf_aggregates.size();
      result.cudf_aggregates.push_back(cudf::aggregation::Kind::COLLECT_SET);

      if (child.is_reference()) {
        // Single-column case: COUNT(DISTINCT col)
        result.cudf_aggregate_idx.push_back(static_cast<int>(child.as_reference().column_index));
        result.cudf_aggregate_struct_col_indices.push_back({});
      } else {
        // Multi-column case: COUNT(DISTINCT (col1, col2, ...)) — child is a struct_pack expression
        D_ASSERT(child.is_function_call());
        auto const& func_expr = child.as_function_call();
        std::vector<int> struct_indices;
        for (auto const& arg : func_expr.arguments()) {
          D_ASSERT(arg->is_reference());
          struct_indices.push_back(static_cast<int>(arg->as_reference().column_index));
        }
        D_ASSERT(!struct_indices.empty());
        result.cudf_aggregate_idx.push_back(-1);  // sentinel: struct column, see gpu_aggregate_impl
        result.cudf_aggregate_struct_col_indices.push_back(std::move(struct_indices));
      }

      result.aggregate_slots.push_back(count_distinct_slot{.partial_idx = position});
      result.local_types.push_back(sirius::logical_type::make(sirius::type_id::LIST));
      result.has_count_distinct = true;
      continue;
    }

    // FIRST adds no cuDF aggregation; it reads input_idx into the carried block.
    if (fid == sirius::aggregate_id::first) {
      auto const& modifiers = aggr.order();
      if (children.size() != 1 + modifiers.size() + (aggr.filtered() ? 1 : 0) ||
          !std::ranges::all_of(children, [](auto const& child) { return child->is_reference(); })) {
        throw_unsupported_aggregate(fid, "over anything but column references");
      }
      auto const column = [&](std::size_t i) {
        return static_cast<cudf::size_type>(children[i]->as_reference().column_index);
      };
      for (std::size_t i = 0; i < children.size(); ++i) {
        carried_types.try_emplace(column(i), children[i]->return_type());
      }
      first_slot slot{.input_idx = column(0), .carried_idx = first_count++};
      for (std::size_t i = 0; i < modifiers.size(); ++i) {
        auto const [column_order, null_precedence] = to_cudf_sort_order(modifiers[i]);
        slot.order.push_back(order_key{.input_idx       = column(i + 1),
                                       .column_order    = column_order,
                                       .null_precedence = null_precedence});
      }
      if (aggr.filtered()) { slot.eligibility = column(children.size() - 1); }
      result.aggregate_slots.push_back(std::move(slot));
      continue;
    }

    auto const agg_kind = to_cudf_aggregation_kind(fid);
    if (!agg_kind) { throw_unsupported_aggregate(fid); }
    size_t current_position = result.cudf_aggregates.size();
    result.cudf_aggregates.push_back(*agg_kind);

    // 3. Extract aggregate_idx from the children of the aggregate expression
    if (children.empty()) {
      // COUNT(*) has no children - use 0 as a placeholder (will be handled by COUNT_ALL)
      if (fid == sirius::aggregate_id::count_star) {
        result.cudf_aggregate_idx.push_back(0);
      } else {
        throw_unsupported_aggregate(fid, "with no children");
      }
    } else {
      if (children.size() == 1) {
        // Extract the column index from the first child (most aggregates have one child)
        D_ASSERT(children[0]->is_reference());
        result.cudf_aggregate_idx.push_back(
          static_cast<int>(children[0]->as_reference().column_index));
      } else {
        throw_unsupported_aggregate(fid, "with " + std::to_string(children.size()) + " children");
      }
    }
    result.cudf_aggregate_struct_col_indices.push_back({});
    if (fid == sirius::aggregate_id::stddev_samp) {
      result.aggregate_slots.push_back(stddev_samp_slot{.partial_idx = current_position});
      result.local_types.push_back(sirius::logical_type::make(sirius::type_id::STRUCT));
    } else {
      result.aggregate_slots.push_back(
        plain_slot{.partial_idx           = current_position,
                   .is_wide_integer_sum   = wide,
                   .returns_hugeint       = aggr.return_type().id() == sirius::type_id::HUGEINT,
                   .sums_decimal128_input = sums_decimal128_input(aggr)});
      result.local_types.push_back(aggr.return_type());
    }
  }
  auto const block  = make_carried_block_layout(result.aggregate_slots);
  auto const layout = grouped_aggregate_layout{
    result.group_idx.size(), result.cudf_aggregates.size(), block.source_columns.size()};
  D_ASSERT(result.local_types.size() == layout.carried_column(0));
  for (auto const column : block.source_columns) {
    result.local_types.push_back(carried_types.at(column));
  }
  D_ASSERT(result.local_types.size() == layout.num_columns());

  return result;
}

carried_block_layout make_carried_block_layout(std::span<aggregate_slot const> aggregate_slots)
{
  carried_block_layout block;
  std::vector<first_slot const*> firsts;
  for (auto const& slot : aggregate_slots) {
    if (auto const* first = std::get_if<first_slot>(&slot)) {
      D_ASSERT(first->carried_idx == block.source_columns.size());
      block.source_columns.push_back(first->input_idx);
      firsts.push_back(first);
    }
  }

  // The slot whose order and eligibility each selector takes, parallel to block.selectors.
  std::vector<first_slot const*> rules;
  auto const join = [&](std::size_t position, auto const& accepts) {
    auto const index =
      static_cast<std::size_t>(std::ranges::find_if(rules, accepts) - rules.begin());
    if (index == rules.size()) {
      rules.push_back(firsts[position]);
      block.selectors.emplace_back();
    }
    block.selectors[index].positions.push_back(static_cast<cudf::size_type>(position));
  };
  auto const constrained = [](first_slot const& first) {
    return !first.order.empty() || first.eligibility.has_value();
  };
  // Constrained slots open their selectors before an unconstrained slot can open an any-row one.
  for (std::size_t position = 0; position < firsts.size(); ++position) {
    auto const& first = *firsts[position];
    if (!constrained(first)) { continue; }
    join(position, [&](first_slot const* rule) {
      return rule->order == first.order && rule->eligibility == first.eligibility;
    });
  }
  // An unconstrained FIRST may take any row, but not NULL where a group has no eligible row.
  for (std::size_t position = 0; position < firsts.size(); ++position) {
    if (constrained(*firsts[position])) { continue; }
    join(position, [](first_slot const* rule) { return !rule->eligibility.has_value(); });
  }

  for (std::size_t index = 0; index < block.selectors.size(); ++index) {
    auto& selector = block.selectors[index];
    std::ranges::sort(selector.positions);
    // Only this selector's gather moves its row's values, so only its own positions are reused.
    auto const position_of = [&](cudf::size_type column) {
      auto const reused = std::ranges::find_if(selector.positions, [&](cudf::size_type position) {
        return block.source_columns[static_cast<std::size_t>(position)] == column;
      });
      if (reused != selector.positions.end()) { return *reused; }
      auto const appended = static_cast<cudf::size_type>(block.source_columns.size());
      block.source_columns.push_back(column);
      selector.positions.push_back(appended);
      return appended;
    };
    auto const& rule = *rules[index];
    for (auto const& key : rule.order) {
      selector.order.key_positions.push_back(position_of(key.input_idx));
      selector.order.column_order.push_back(key.column_order);
      selector.order.null_precedence.push_back(key.null_precedence);
    }
    if (rule.eligibility) { selector.eligibility_position = position_of(*rule.eligibility); }
  }
  return block;
}

bool all_slots_plain(std::vector<aggregate_slot> const& aggregate_slots)
{
  return std::ranges::all_of(aggregate_slots, [](aggregate_slot const& slot) {
    return std::holds_alternative<plain_slot>(slot);
  });
}

std::vector<bool> wide_integer_sum_mask(std::vector<aggregate_slot> const& slots,
                                        std::size_t num_cudf_aggregates)
{
  std::vector<bool> mask(num_cudf_aggregates, false);
  for (auto const& slot : slots) {
    if (auto const* plain = std::get_if<plain_slot>(&slot); plain && plain->is_wide_integer_sum) {
      mask[plain->partial_idx] = true;
    } else if (auto const* avg = std::get_if<avg_slot>(&slot); avg && avg->is_wide_integer_sum) {
      mask[avg->sum_idx] = true;
    }
  }
  return mask;
}

namespace {

/// A DECIMAL32, DECIMAL64 or INT64 scalar's (unscaled) value: its device address and size in
/// bytes, both derived from the scalar's own type so they cannot disagree. Anything else is a
/// caller bug.
struct scalar_rep {
  void const* data;
  size_t bytes;
  cudf::type_id id;
};

scalar_rep scalar_rep_of(cudf::scalar& s)
{
  switch (s.type().id()) {
    case cudf::type_id::DECIMAL32:
      return {static_cast<cudf::fixed_point_scalar<numeric::decimal32>&>(s).data(),
              sizeof(int32_t),
              cudf::type_id::DECIMAL32};
    case cudf::type_id::DECIMAL64:
      return {static_cast<cudf::fixed_point_scalar<numeric::decimal64>&>(s).data(),
              sizeof(int64_t),
              cudf::type_id::DECIMAL64};
    case cudf::type_id::INT64:
      return {static_cast<cudf::numeric_scalar<int64_t>&>(s).data(),
              sizeof(int64_t),
              cudf::type_id::INT64};
    default:
      throw sirius::internal_exception(
        "scalar_rep_of: expected a DECIMAL32, DECIMAL64 or INT64 scalar");
  }
}

/// A small pinned host buffer for a device-to-host readback. It comes from cuDF's pinned resource,
/// which Sirius backs with a slab pool for allocations this small (cuDF's default pool is used when
/// no Sirius context is installed). Allocation and release are ordered on @p stream.
class pinned_host_buffer {
 public:
  pinned_host_buffer(size_t bytes, ::cuda::stream_ref stream)
    : mr_(cudf::get_pinned_memory_resource()),
      stream_(stream),
      bytes_(bytes),
      data_(mr_.allocate(stream, bytes, alignof(int64_t)))
  {
  }
  ~pinned_host_buffer() { mr_.deallocate(stream_, data_, bytes_, alignof(int64_t)); }
  pinned_host_buffer(pinned_host_buffer const&)            = delete;
  pinned_host_buffer& operator=(pinned_host_buffer const&) = delete;

  int64_t* data() const { return static_cast<int64_t*>(data_); }

 private:
  ::cuda::mr::host_device_resource_ref mr_;
  ::cuda::stream_ref stream_;
  size_t bytes_;
  void* data_;
};

}  // namespace

std::optional<cudf::data_type> widened_decimal_sum_type(cudf::data_type type)
{
  switch (type.id()) {
    case cudf::type_id::DECIMAL32: return cudf::data_type(cudf::type_id::DECIMAL64, type.scale());
    case cudf::type_id::DECIMAL64: return cudf::data_type(cudf::type_id::DECIMAL128, type.scale());
    default: return std::nullopt;
  }
}

std::optional<cudf::data_type> widened_sum_type(cudf::data_type type)
{
  if (type.id() == cudf::type_id::INT64) { return wide_integer_sum_type(); }
  return widened_decimal_sum_type(type);
}

std::unordered_set<int> sums_needing_widening(cudf::table_view const& table,
                                              std::vector<int> const& candidates,
                                              ::cuda::stream_ref stream,
                                              ::cuda::mr::device_resource_ref mr)
{
  for (int col_id : candidates) {
    if (!widened_sum_type(table.column(col_id).type())) {
      throw sirius::internal_exception(
        "sums_needing_widening: column {} is not DECIMAL32, DECIMAL64 or INT64", col_id);
    }
  }
  std::unordered_set<int> widen;
  if (table.num_rows() == 0 || candidates.empty()) { return widen; }

  // Per candidate, one 3 x int64 slot {min, max, is_valid}. The minmax scalars are copied into
  // the slots on the stream, so the host waits for the device and copies back exactly once.
  constexpr size_t slot_words = 3;
  size_t const slot_bytes     = slot_words * sizeof(int64_t);
  rmm::device_buffer slots(candidates.size() * slot_bytes, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(slots.data(), 0, slots.size(), stream.get()));

  auto copy_to_slot = [&](size_t slot, size_t word, void const* src, size_t bytes) {
    auto* dst = static_cast<char*>(slots.data()) + slot * slot_bytes + word * sizeof(int64_t);
    CUDF_CUDA_TRY(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream.get()));
  };
  // The scalars own the device memory read by the copies, so they live until the host copy ends.
  std::vector<std::pair<std::unique_ptr<cudf::scalar>, std::unique_ptr<cudf::scalar>>> extremes;
  std::vector<cudf::type_id> rep_ids;
  extremes.reserve(candidates.size());
  rep_ids.reserve(candidates.size());
  for (size_t i = 0; i < candidates.size(); ++i) {
    auto [lo, hi]     = cudf::minmax(table.column(candidates[i]), stream, mr);
    auto const lo_rep = scalar_rep_of(*lo);
    auto const hi_rep = scalar_rep_of(*hi);
    copy_to_slot(i, 0, lo_rep.data, lo_rep.bytes);
    copy_to_slot(i, 1, hi_rep.data, hi_rep.bytes);
    copy_to_slot(i, 2, lo->validity_data(), sizeof(bool));
    rep_ids.push_back(lo_rep.id);
    extremes.emplace_back(std::move(lo), std::move(hi));
  }

  pinned_host_buffer host(slots.size(), stream);
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(host.data(), slots.data(), slots.size(), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();

  for (size_t i = 0; i < candidates.size(); ++i) {
    auto const type_id = rep_ids[i];
    auto const* slot   = host.data() + i * slot_words;
    bool is_valid      = false;
    std::memcpy(&is_valid, slot + 2, sizeof(bool));
    if (!is_valid) { continue; }  // no valid value: nothing to overflow
    auto const read = [&](int64_t const* word) -> int64_t {
      if (type_id == cudf::type_id::DECIMAL32) {
        int32_t v;
        std::memcpy(&v, word, sizeof(v));
        return v;
      }
      int64_t v;
      std::memcpy(&v, word, sizeof(v));
      return v;
    };
    auto const max_abs = std::max(decimal_magnitude(read(slot)), decimal_magnitude(read(slot + 1)));
    if (sum_may_overflow(cudf::data_type{type_id}, table.num_rows(), max_abs)) {
      widen.insert(candidates[i]);
    }
  }
  return widen;
}

bool sum_may_overflow(cudf::data_type type, cudf::size_type num_rows, std::uint64_t max_abs)
{
  unsigned __int128 limit = 0;
  switch (type.id()) {
    case cudf::type_id::DECIMAL32: limit = std::numeric_limits<int32_t>::max(); break;
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::INT64: limit = std::numeric_limits<int64_t>::max(); break;
    default:
      throw sirius::internal_exception(
        "sum_may_overflow: expected a DECIMAL32, DECIMAL64 or INT64 type");
  }
  if (num_rows <= 0) { return false; }
  return static_cast<unsigned __int128>(num_rows) * static_cast<unsigned __int128>(max_abs) > limit;
}

namespace {

/// One SUM input column and its plan-time bound: the largest bound over the column's candidates, or
/// nullopt once any candidate is unproven.
struct column_bound {
  int column;
  std::optional<std::uint64_t> max_abs;
};

/// The candidates' columns in first-seen order, each with its combined bound.
std::vector<column_bound> combine_candidate_bounds(std::vector<sum_candidate> const& candidates)
{
  std::vector<column_bound> columns;
  for (auto const& candidate : candidates) {
    auto const known = std::ranges::find(columns, candidate.column, &column_bound::column);
    if (known == columns.end()) {
      columns.push_back({candidate.column, candidate.max_abs});
    } else if (!known->max_abs || !candidate.max_abs) {
      known->max_abs = std::nullopt;
    } else {
      known->max_abs = std::max(*known->max_abs, *candidate.max_abs);
    }
  }
  return columns;
}

/// |v| of a 128-bit unscaled decimal value; the most negative value's 2^127 fits.
constexpr unsigned __int128 decimal128_magnitude(__int128 v)
{
  auto const bits = static_cast<unsigned __int128>(v);
  return v < 0 ? static_cast<unsigned __int128>(0) - bits : bits;
}

/// Whether a SUM of @p num_rows values of magnitude at most @p max_abs could pass 128 bits.
bool decimal128_sum_may_overflow(unsigned __int128 num_rows, unsigned __int128 max_abs)
{
  constexpr auto limit = static_cast<unsigned __int128>(std::numeric_limits<__int128_t>::max());
  return max_abs != 0 && num_rows > limit / max_abs;
}

[[noreturn]] void throw_decimal128_sum_overflow()
{
  throw sirius::not_implemented_exception(
    "SUM over 128-bit values may overflow on GPU; falling back to DuckDB");
}

/// Whether a SUM of @p num_rows values of magnitude at most @p max_abs fits DECIMAL64 throughout.
bool decimal_sum_fits_int64(cudf::size_type num_rows, unsigned __int128 max_abs)
{
  if (max_abs > static_cast<unsigned __int128>(std::numeric_limits<std::uint64_t>::max())) {
    return false;
  }
  return !sum_may_overflow(
    cudf::data_type{cudf::type_id::DECIMAL64}, num_rows, static_cast<std::uint64_t>(max_abs));
}

/// Maximum absolute unscaled value of each DECIMAL128 column. Local SUM inputs share a row
/// count, but partial sums from different batches can have different lengths.
std::vector<unsigned __int128> decimal128_max_abs(std::span<cudf::column_view const> columns,
                                                  ::cuda::stream_ref stream,
                                                  ::cuda::mr::device_resource_ref mr)
{
  auto const has_values = [](cudf::column_view const& column) {
    return column.type().id() == cudf::type_id::DECIMAL128 && column.null_count() < column.size();
  };
  std::vector<unsigned __int128> maxima(columns.size());
  if (std::ranges::none_of(columns, has_values)) { return maxima; }

  // One zeroed {min, max} slot per column. Empty and all-null columns contribute zero.
  constexpr size_t value_bytes = sizeof(__int128);
  constexpr size_t slot_bytes  = 2 * value_bytes;
  rmm::device_buffer slots(columns.size() * slot_bytes, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(slots.data(), 0, slots.size(), stream.get()));
  auto copy_to_slot = [&](size_t slot, size_t offset, void const* src) {
    auto* dst = static_cast<char*>(slots.data()) + slot * slot_bytes + offset;
    CUDF_CUDA_TRY(cudaMemcpyAsync(dst, src, value_bytes, cudaMemcpyDeviceToDevice, stream.get()));
  };
  // The scalars own the device memory read by the copies, so they live until the host copy ends.
  std::vector<std::pair<std::unique_ptr<cudf::scalar>, std::unique_ptr<cudf::scalar>>> extremes;
  extremes.reserve(columns.size());
  for (size_t i = 0; i < columns.size(); ++i) {
    auto const& column = columns[i];
    if (!has_values(column)) { continue; }
    // An ungrouped partial is a single value. Its magnitude alone determines the bound.
    if (column.size() == 1) {
      copy_to_slot(i, 0, column.data<__int128_t>());
      continue;
    }
    auto [lo, hi] = cudf::minmax(column, stream, mr);
    using scalar  = cudf::fixed_point_scalar<numeric::decimal128>;
    copy_to_slot(i, 0, static_cast<scalar&>(*lo).data());
    copy_to_slot(i, value_bytes, static_cast<scalar&>(*hi).data());
    extremes.emplace_back(std::move(lo), std::move(hi));
  }
  pinned_host_buffer host(slots.size(), stream);
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(host.data(), slots.data(), slots.size(), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();

  auto const* bytes = reinterpret_cast<char const*>(host.data());
  for (size_t i = 0; i < columns.size(); ++i) {
    auto const* slot = bytes + i * slot_bytes;
    __int128 lo_value;
    __int128 hi_value;
    std::memcpy(&lo_value, slot, value_bytes);
    std::memcpy(&hi_value, slot + value_bytes, value_bytes);
    maxima[i] = std::max(decimal128_magnitude(lo_value), decimal128_magnitude(hi_value));
  }
  return maxima;
}

}  // namespace

std::unordered_set<int> sums_to_widen(cudf::table_view const& table,
                                      std::vector<sum_candidate> const& candidates,
                                      ::cuda::stream_ref stream,
                                      ::cuda::mr::device_resource_ref mr)
{
  std::unordered_set<int> widen;
  if (candidates.empty() || table.num_rows() == 0) { return widen; }
  std::vector<int> measured;
  for (auto const& [column, max_abs] : combine_candidate_bounds(candidates)) {
    if (!max_abs) {
      measured.push_back(column);
    } else if (sum_may_overflow(table.column(column).type(), table.num_rows(), *max_abs)) {
      widen.insert(column);
    }
  }
  if (!measured.empty()) { widen.merge(sums_needing_widening(table, measured, stream, mr)); }
  return widen;
}

std::optional<cudf::data_type> narrowed_decimal_sum_type(cudf::data_type type)
{
  if (type.id() != cudf::type_id::DECIMAL128) { return std::nullopt; }
  return cudf::data_type(cudf::type_id::DECIMAL64, type.scale());
}

std::unordered_set<int> decimal_sums_to_narrow(cudf::table_view const& table,
                                               std::vector<sum_candidate> const& candidates,
                                               ::cuda::stream_ref stream,
                                               ::cuda::mr::device_resource_ref mr)
{
  for (auto const& candidate : candidates) {
    if (!narrowed_decimal_sum_type(table.column(candidate.column).type())) {
      throw sirius::internal_exception("decimal_sums_to_narrow: column {} is not DECIMAL128",
                                       candidate.column);
    }
  }
  std::unordered_set<int> narrow;
  if (candidates.empty() || table.num_rows() == 0) { return narrow; }
  std::vector<int> measured;
  for (auto const& [column, max_abs] : combine_candidate_bounds(candidates)) {
    if (!max_abs) {
      measured.push_back(column);
    } else if (decimal_sum_fits_int64(table.num_rows(), *max_abs)) {
      narrow.insert(column);
    }
  }
  if (measured.empty()) { return narrow; }
  auto const maxima = decimal128_max_abs(table.select(measured), stream, mr);
  for (size_t i = 0; i < measured.size(); ++i) {
    // cuDF's SUM wraps past 128 bits, where DuckDB raises an overflow error.
    if (decimal128_sum_may_overflow(table.num_rows(), maxima[i])) {
      throw_decimal128_sum_overflow();
    }
    if (decimal_sum_fits_int64(table.num_rows(), maxima[i])) { narrow.insert(measured[i]); }
  }
  return narrow;
}

namespace {

/// What decimal128_magnitude_sum() counts its whole part in: 10^10, more than the rows one column
/// holds.
constexpr unsigned __int128 decimal128_magnitude_unit = 10'000'000'000ULL;

/// sum(|v|) over the valid rows of a DECIMAL128 column: `units` x 10^10 + `rest`.
struct decimal128_magnitude_total {
  unsigned __int128 units = 0;
  unsigned __int128 rest  = 0;
};

/// The exact sum(|v|) over the valid rows of @p column (DECIMAL128). Each value is divided by
/// 10^10 before it is added and what the division left is added apart, so neither total of one
/// column (fewer than 2^31 rows) leaves 128 bits.
decimal128_magnitude_total decimal128_magnitude_sum(cudf::column_view const& column,
                                                    ::cuda::stream_ref stream,
                                                    ::cuda::mr::device_resource_ref mr)
{
  auto const coarse_type = cudf::data_type{cudf::type_id::DECIMAL128, column.type().scale() + 10};
  // v = whole + rest, whole a multiple of 10^10 and rest of v's sign: |v| = |whole| + |rest|.
  auto const coarse = cudf::cast(column, coarse_type, stream, mr);
  auto const whole  = cudf::cast(coarse->view(), column.type(), stream, mr);
  auto const rest   = cudf::binary_operation(
    column, whole->view(), cudf::binary_operator::SUB, column.type(), stream, mr);
  auto const total = [&](cudf::column_view const& values) {
    auto const magnitudes = cudf::unary_operation(values, cudf::unary_operator::ABS, stream, mr);
    auto const sum        = cudf::reduce(magnitudes->view(),
                                  *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                                  values.type(),
                                  stream,
                                  mr);
    using scalar          = cudf::fixed_point_scalar<numeric::decimal128>;
    return static_cast<unsigned __int128>(static_cast<scalar const&>(*sum).value(stream));
  };
  return {total(coarse->view()), total(rest->view())};
}

}  // namespace

void require_decimal128_partial_sums_in_range(std::vector<cudf::column_view> const& partials,
                                              ::cuda::stream_ref stream,
                                              ::cuda::mr::device_resource_ref mr,
                                              std::size_t max_rows_per_key)
{
  constexpr auto limit     = static_cast<unsigned __int128>(std::numeric_limits<__int128_t>::max());
  auto const maxima        = decimal128_max_abs(partials, stream, mr);
  auto const fits_by_range = [&] {
    // Bound every intermediate sum for any one key, regardless of merge order.
    unsigned __int128 bound = 0;
    for (size_t i = 0; i < partials.size(); ++i) {
      auto const& column = partials[i];
      auto const max_abs = maxima[i];
      if (max_abs == 0) { continue; }
      auto const rows = static_cast<unsigned __int128>(column.size());
      // Only rows belonging to the same full grouping key can add to each other.
      auto const rows_per_key =
        max_rows_per_key == 0 ? rows : std::min<unsigned __int128>(rows, max_rows_per_key);
      if (decimal128_sum_may_overflow(rows_per_key, max_abs) ||
          rows_per_key * max_abs > limit - bound) {
        return false;
      }
      bound += rows_per_key * max_abs;
    }
    return true;
  };
  if (fits_by_range()) { return; }
  // rows x max |v| overstates a column whose values differ widely: the partials of several
  // aggregate batches meet in one column behind a PARTITION that hashed them in one task. The sum
  // of the magnitudes bounds the same sums, and a total of exactly 2^127 - 1 still passes.
  decimal128_magnitude_total total;
  for (size_t i = 0; i < partials.size(); ++i) {
    if (maxima[i] == 0) { continue; }
    auto const sum = decimal128_magnitude_sum(partials[i], stream, mr);
    total.rest += sum.rest;
    total.units += sum.units + total.rest / decimal128_magnitude_unit;
    total.rest %= decimal128_magnitude_unit;
    if (total.units > limit / decimal128_magnitude_unit ||
        (total.units == limit / decimal128_magnitude_unit &&
         total.rest > limit % decimal128_magnitude_unit)) {
      throw_decimal128_sum_overflow();
    }
  }
}

bool partial_sums_may_overflow(cudf::column_view const& column,
                               ::cuda::stream_ref stream,
                               ::cuda::mr::device_resource_ref mr)
{
  if (column.type().id() != cudf::type_id::INT64) {
    throw sirius::internal_exception("partial_sums_may_overflow: expected an INT64 column");
  }
  if (column.size() == 0 || column.null_count() == column.size()) { return false; }
  // Half of the INT64 range, a margin that dwarfs the rounding error of the double total.
  constexpr double limit = 0x1p62;
  return !(sum_of_magnitudes(column, stream, mr) < limit);
}

std::unique_ptr<cudf::column> to_hugeint_carrier(std::unique_ptr<cudf::column> column,
                                                 ::cuda::stream_ref stream,
                                                 ::cuda::mr::device_resource_ref mr)
{
  auto const type = column->type();
  if (type == wide_integer_sum_type()) { return column; }
  if (type.id() != cudf::type_id::INT64) {
    throw sirius::internal_exception("to_hugeint_carrier: unexpected column type {}",
                                     cudf::type_to_name(type));
  }
  return cudf::cast(column->view(), wide_integer_sum_type(), stream, mr);
}

}  // namespace op
}  // namespace sirius
