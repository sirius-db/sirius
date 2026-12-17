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

#include "op/window/workspace.hpp"

#include "cudf/cudf_utils.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/window/key_value.hpp"

#include <cudf/utilities/traits.hpp>

#include <rmm/error.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/disk_data_representation.hpp>

#include <algorithm>

namespace sirius::op {
namespace {

using memory::saturating_add;
using memory::saturating_mul;
using aggregation = window_aggregate_plan::aggregation;
using preparation = window_aggregate_plan::preparation;

constexpr auto index_type = cudf::data_type{cudf::type_id::INT32};
constexpr auto bool_type  = cudf::data_type{cudf::type_id::BOOL8};

bool is_count(window_aggregate_plan::request const& request)
{ return request.kind == aggregation::count_all || request.kind == aggregation::count_valid; }

window_workspace_column scan_column(window_aggregate_plan::request const& request,
                                    window_workspace_column input)
{
  // Sorted groupby COUNT scans return size_type, including for a SQL BIGINT count.
  if (is_count(request)) { return {index_type, false}; }
  input.type = request.type;
  return input;
}

}  // namespace

std::size_t window_allocation_bytes(std::size_t bytes)
{
  constexpr std::size_t alignment = 256;
  return saturating_mul(bytes / alignment + (bytes % alignment != 0), alignment);
}

std::size_t window_workspace_column::bytes(std::size_t rows) const
{
  if (rows == 0) { return 0; }
  // The 256-byte arena alignment subsumes cuDF's 64-byte padding for validity masks.
  auto const mask = nullable ? window_allocation_bytes(rows / 8 + (rows % 8 != 0)) : 0;
  auto const data = cudf::is_fixed_width(type)
                      ? window_allocation_bytes(saturating_mul(rows, cudf::size_of(type)))
                      : saturating_add(window_allocation_bytes(variable_bytes),
                                       window_allocation_bytes(saturating_mul(
                                         saturating_add(rows, 1), sizeof(cudf::size_type))));
  return saturating_add(data, mask);
}

std::size_t window_workspace_layout::compacted_bytes(std::size_t rows) const
{
  std::size_t bytes = 0;
  for (auto const& col : columns) {
    bytes = saturating_add(bytes, col.bytes(rows));
  }
  return bytes;
}

window_workspace_layout describe_window_workspace(framed_window_plan const& plan,
                                                  std::span<logical_type const> schema,
                                                  cucascade::data_batch const& primary,
                                                  std::size_t rows)
{
  auto const read      = primary.to_read_only();
  auto const* data     = read.get_data();
  auto const* gpu      = dynamic_cast<cucascade::gpu_table_representation const*>(data);
  auto const* host     = dynamic_cast<cucascade::host_data_representation const*>(data);
  auto const* disk     = dynamic_cast<cucascade::disk_data_representation const*>(data);
  auto const* metadata = disk                             ? &disk->get_disk_table().columns
                         : host && host->get_host_table() ? &host->get_host_table()->columns
                                                          : nullptr;
  auto const table     = gpu ? gpu->get_table_view() : cudf::table_view{};
  auto const logical   = active_logical_type_columns(plan);
  window_workspace_layout layout;
  layout.columns.reserve(plan.input_columns.size());
  for (auto const slot : plan.input_columns) {
    auto const type = require_cudf_type(schema[slot]);
    auto physical   = type;
    bool nullable   = true;
    // Unknown representations (e.g. a compressed primary) can still need restoration.
    bool const known = gpu || metadata;
    if (gpu) {
      auto const col = table.column(slot);
      physical       = col.type();
      nullable       = col.nullable();
    } else if (metadata) {
      auto const& col = metadata->at(slot);
      auto const id   = static_cast<cudf::type_id>(col.type_id);
      physical        = cudf::is_fixed_point(cudf::data_type{id}) ? cudf::data_type{id, col.scale}
                                                                  : cudf::data_type{id};
      nullable        = col.has_null_mask;
    }
    bool const restore     = std::ranges::find(logical, layout.columns.size()) != logical.end() &&
                             (!known || physical != type);
    auto const active_type = restore ? type : physical;
    auto const variable_bytes =
      !cudf::is_fixed_width(active_type) && data ? data->get_uncompressed_data_size_in_bytes() : 0;
    auto const col = window_workspace_column{active_type, nullable, variable_bytes};
    layout.columns.push_back(col);
    if (restore) {
      layout.restoration_bytes = saturating_add(layout.restoration_bytes, col.bytes(rows));
    }
  }
  return layout;
}

window_scan_workspace estimate_window_scan(framed_window_plan const& plan,
                                           std::span<std::size_t const> requests,
                                           window_workspace_layout const& input,
                                           std::size_t rows,
                                           window_endpoint_side side)
{
  if (rows == 0) { return {}; }
  auto const reverse = side == window_endpoint_side::suffix;
  auto const indices = window_workspace_column{index_type, false}.bytes(rows);
  std::size_t keys   = 0;
  for (auto const slot : plan.group_columns) {
    keys = saturating_add(keys, input.columns[slot].bytes(rows));
  }
  if (plan.group_columns.empty()) { keys = window_workspace_column{bool_type, false}.bytes(rows); }
  auto const value_layout = [&](window_aggregate_plan::value_column const& value) {
    auto col = input.columns[value.input_column];
    col.type = value.type;
    if (value.how == preparation::nans_to_nulls) { col.nullable = true; }
    if (value.how == preparation::nan_flags) { col.nullable = false; }
    return col;
  };
  std::size_t prepared = 0;
  for (auto const& value : plan.values) {
    if (value.how != preparation::none) {
      prepared = saturating_add(prepared, value_layout(value).bytes(rows));
    }
  }
  std::size_t reversed_values = 0;
  std::size_t states          = 0;
  std::size_t filled          = 0;
  std::size_t largest_state   = 0;
  for (auto const r : requests) {
    auto const& request = plan.requests[r];
    auto const value    = value_layout(plan.values[request.values]);
    if (reverse) { reversed_values = saturating_add(reversed_values, value.bytes(rows)); }
    auto const state = scan_column(request, value);
    auto const bytes = state.bytes(rows);
    states           = saturating_add(states, bytes);
    if (state.nullable) { filled = saturating_add(filled, bytes); }
    largest_state = std::max(largest_state, bytes);
  }

  auto const owned_keys = reverse || plan.group_columns.empty() ? keys : 0;
  auto const retained   = saturating_add(prepared, saturating_add(owned_keys, reversed_values));
  // Sorted groupby has row indices and group labels/offsets. Its scan and null fill both
  // produce a copy of the keys. Fill also holds the old and new nullable states together.
  auto const group_scratch = saturating_mul(indices, 3);
  auto const library_scratch =
    saturating_add(4096, window_allocation_bytes(saturating_mul(rows / 128 + 1, 32)));
  auto const scan = saturating_add(keys, saturating_add(group_scratch, library_scratch));
  auto const fill = filled == 0 ? 0 : saturating_add(scan, saturating_add(filled, indices));
  auto const reverse_output =
    reverse ? saturating_add(group_scratch, saturating_add(indices, largest_state)) : 0;
  return {saturating_add(saturating_add(retained, states), std::max({scan, fill, reverse_output})),
          states};
}

window_reply_workspace estimate_range_reply(framed_window_plan const& plan,
                                            std::span<std::size_t const> requests,
                                            std::span<window_key_value const> carry,
                                            bool carry_predicate,
                                            std::size_t rows)
{
  auto const map   = window_workspace_column{index_type, false}.bytes(rows);
  auto const flags = window_workspace_column{bool_type, true}.bytes(rows);
  auto const predicate =
    carry_predicate ? window_workspace_column{bool_type, false}.bytes(rows) : 0;
  window_reply_workspace result{};
  for (auto const r : requests) {
    auto const& request = plan.requests[r];
    // Even count can acquire a mask before finalization. Use the requested type for publication.
    auto const state    = window_workspace_column{request.type, true}.bytes(rows);
    auto const gathered = scan_column(request, {request.type, true}).bytes(rows);
    auto peak           = is_count(request) ? saturating_add(gathered, state) : state;
    if (!carry.empty() && !carry[r].is_null()) {
      auto const combine =
        request.kind == aggregation::min || request.kind == aggregation::max
          ? saturating_add(state, std::max(saturating_mul(flags, 2), saturating_add(flags, state)))
          : saturating_mul(state, 3);
      peak =
        std::max(peak, carry_predicate ? std::max(combine, saturating_mul(state, 3)) : combine);
    }
    result.peak   = std::max(result.peak, saturating_add(result.output, peak));
    result.output = saturating_add(result.output, state);
  }
  // Device views and scalars used by gather, casts, and carry operations.
  auto const metadata = rows == 0 ? 0 : 4096;
  result.peak =
    saturating_add(result.peak, saturating_add(map, saturating_add(predicate, metadata)));
  return result;
}

cudf::size_type fit_window_lookup_chunk(std::size_t budget,
                                        cudf::size_type rows,
                                        std::function<std::size_t(std::size_t)> const& bytes)
{
  if (rows == 0 || bytes(rows) <= budget) { return rows; }
  if (bytes(1) > budget) { throw rmm::out_of_memory("Insufficient window lookup workspace"); }
  cudf::size_type lo = 1;
  auto hi            = rows;
  while (hi - lo > 1) {
    auto const mid = lo + (hi - lo) / 2;
    if (bytes(mid) <= budget) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

}  // namespace sirius::op
