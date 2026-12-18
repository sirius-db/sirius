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

#include "op/sirius_physical_window_endpoint.hpp"

#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "log/logging.hpp"
#include "op/key_preparation.hpp"
#include "op/sirius_physical_window_ghost_slice.hpp"
#include "op/window/range_cut.hpp"
#include "op/window/workspace.hpp"
#include "pipeline/gpu_task_workspace.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/error.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <map>

namespace sirius::op {
namespace {

using range_route_owners = std::span<window_range_fragment const>;

std::size_t chunk_slot(std::size_t ranges, std::size_t source, std::size_t chunk)
{
  auto const limit = std::numeric_limits<std::size_t>::max() - ranges;
  if (source >= ranges || chunk >= window_endpoint_chunk_stride || chunk >= limit ||
      source > (limit - chunk - 1) / window_endpoint_chunk_stride) {
    throw internal_exception("Window endpoint position exceeds the chunk slot limits");
  }
  // Slot zero holds the primary. Slots [1, ranges] hold bounded sibling ghosts.
  return ranges + 1 + source * window_endpoint_chunk_stride + chunk;
}

class endpoint_input final : public pipelineable_operator_data,
                             public pipeline::gpu_task_workspace {
 public:
  endpoint_input(std::vector<std::shared_ptr<cucascade::data_batch>> batches,
                 std::size_t range,
                 std::vector<std::size_t> positions,
                 std::optional<std::size_t> workspace,
                 std::vector<range_route_owners> route_candidates)
    : pipelineable_operator_data(std::move(batches)),
      gpu_task_workspace(workspace),
      range(range),
      positions(std::move(positions)),
      route_candidates(std::move(route_candidates))
  {
  }

  std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches) const override
  {
    auto result = std::make_unique<endpoint_input>(
      std::move(batches), range, positions, estimated_workspace_bytes(), route_candidates);
    result->batch_rows = batch_rows;
    result->adopt_row_identity(*this);
    return result;
  }

  std::size_t range;
  std::vector<std::size_t> positions;
  // The fragment index is immutable after the FULL barrier. Admission and replay use the
  // same candidate intervals without repeating the host extrema searches.
  std::vector<range_route_owners> route_candidates;
  // Once a task publishes a slice, retries use the same slice boundaries.
  // RANGE ROUTE uses one entry per fragment. REPLY uses one per request position.
  std::shared_ptr<std::vector<cudf::size_type>> batch_rows =
    std::make_shared<std::vector<cudf::size_type>>(
      std::max(positions.size(), route_candidates.size()), 0);
};

std::vector<window_owner_requests> make_ordinal_requests(
  std::span<window_ordinal_request const> intervals,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::map<std::size_t, std::array<std::vector<cudf::size_type>, 4>> grouped;
  for (auto const& interval : intervals) {
    auto& [owner_rows, primary_rows, lengths, steps] = grouped[interval.owner];
    owner_rows.push_back(interval.first_owner_row);
    primary_rows.push_back(interval.first_primary_row);
    lengths.push_back(interval.length);
    steps.push_back(interval.step);
  }

  std::vector<window_owner_requests> result;
  for (auto const& [owner, values] : grouped) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (auto const& host : values) {
      auto column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                              static_cast<cudf::size_type>(host.size()),
                                              cudf::mask_state::UNALLOCATED,
                                              stream,
                                              mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().data<cudf::size_type>(),
                                    host.data(),
                                    host.size() * sizeof(cudf::size_type),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      columns.push_back(std::move(column));
    }
    result.push_back({owner, std::make_unique<cudf::table>(std::move(columns))});
  }
  stream.sync();
  return result;
}

std::vector<window_ordinal_request> read_ordinal_requests(cudf::table_view const& payload,
                                                          ::cuda::stream_ref stream)
{
  std::array<std::vector<cudf::size_type>, 4> columns;
  for (cudf::size_type c = 0; c < payload.num_columns(); ++c) {
    auto& host = columns[c];
    host.resize(payload.num_rows());
    CUDF_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                  payload.column(c).data<cudf::size_type>(),
                                  host.size() * sizeof(cudf::size_type),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
  }
  stream.sync();
  auto const& [owners, requesters, lengths, steps] = columns;
  std::vector<window_ordinal_request> intervals;
  intervals.reserve(lengths.size());
  for (std::size_t i = 0; i < lengths.size(); ++i) {
    if (!intervals.empty()) {
      auto& previous = intervals.back();
      if (previous.step == steps[i] &&
          previous.first_primary_row + previous.length == requesters[i] &&
          previous.first_owner_row + previous.length * previous.step == owners[i]) {
        previous.length += lengths[i];
        continue;
      }
    }
    intervals.push_back({0, owners[i], requesters[i], lengths[i], steps[i]});
  }
  return intervals;
}

std::size_t state_row_bytes(framed_window_plan const& plan, std::span<std::size_t const> requests)
{
  std::size_t bytes = 0;
  for (auto const r : requests) {
    bytes = memory::saturating_add(bytes, cudf::size_of(plan.requests[r].type) + 1);
  }
  return bytes;
}

std::size_t ordinal_reply_workspace_bytes(std::size_t rows, std::size_t state_bytes)
{ return memory::saturating_mul(rows, memory::saturating_mul(state_bytes, 3)); }

// Describe the two boundary groups in the scan's coordinates after removing the contained span.
void trim_reply_owner(window_range_descriptor& owner, window_batch_fragments const& spans)
{
  if (spans.contained_begin == spans.contained_end) { return; }
  auto const original_rows = owner.rows;
  owner.rows -= spans.contained_end - spans.contained_begin;
  owner.boundary_states.first_group_end =
    spans.contained_begin == 0 ? owner.rows : spans.contained_begin;
  owner.boundary_states.last_group_begin =
    spans.contained_end == original_rows ? 0 : spans.contained_begin;
}

std::span<window_key_value const> reply_carry(window_group_carries const& carries,
                                              window_endpoint_side side)
{ return side == window_endpoint_side::prefix ? carries.preceding : carries.following; }

bool has_reply_carry_predicate(window_range_descriptor const& owner,
                               window_endpoint_side side,
                               std::span<window_key_value const> carry)
{
  if (carry.empty()) { return false; }
  return side == window_endpoint_side::prefix ? owner.boundary_states.first_group_end != owner.rows
                                              : owner.boundary_states.last_group_begin != 0;
}

void size_crossing_string_keys(window_workspace_layout& layout,
                               framed_window_plan const& plan,
                               window_range_descriptor const& range,
                               window_fragment_index const& index,
                               window_batch_fragments const& spans)
{
  for (std::size_t g = 0; g < plan.group_columns.size(); ++g) {
    auto& column = layout.columns[plan.group_columns[g]];
    if (column.type.id() != cudf::type_id::STRING) { continue; }
    // The boundary key is shared by every row in its fragment, including after spill.
    std::size_t chars = 0;
    for (auto i = spans.fragment_begin; i < spans.fragment_end; ++i) {
      auto const& fragment = index.fragments[i];
      auto const& key      = fragment.begin == 0 ? range.first_key[g] : range.last_key[g];
      if (auto const* str = std::get_if<std::string>(&key.value)) {
        chars = memory::saturating_add(
          chars, memory::saturating_mul(str->size(), fragment.end - fragment.begin));
      }
    }
    column.variable_bytes = chars;
  }
}

std::size_t ordinal_route_workspace_bytes(window_range_descriptor const& range)
{
  // Grouped ROWS needs group discovery and positioned interval descriptors.
  return memory::saturating_add(memory::saturating_mul(range.bytes, 3),
                                memory::saturating_mul(range.rows, 32));
}

struct range_route_workspace {
  window_workspace_column key;
  std::size_t bounds;
  std::size_t cuts;
  std::size_t remote_owners;
  bool self;

  [[nodiscard]] std::size_t payloads(std::size_t rows) const
  {
    using memory::saturating_add;
    using memory::saturating_mul;
    auto const slices  = std::min(rows, remote_owners);
    std::size_t remote = 0;
    if (slices != 0) {
      // Until the device cuts are known, every row could be remote. Splitting that
      // span across owners adds at most one alignment unit per extra data or mask buffer.
      auto const alignment = window_allocation_bytes(1) * (key.nullable ? 2 : 1);
      remote               = saturating_add(key.bytes(rows), saturating_mul(slices - 1, alignment));
    }
    auto const descriptor =
      self && rows != 0 ? window_allocation_bytes(sizeof(cudf::size_type)) : 0;
    return saturating_add(remote, descriptor);
  }

  [[nodiscard]] std::size_t chunk(std::size_t rows) const
  {
    // The self descriptor is built from a device scalar with separate data and validity.
    auto const scalar = self && rows != 0 ? 2 * window_allocation_bytes(1) : 0;
    return memory::saturating_add(cuts, memory::saturating_add(payloads(rows), scalar));
  }
};

range_route_workspace describe_range_route(window_workspace_column key,
                                           window_range_fragment const& source,
                                           std::span<window_range_fragment const> owners,
                                           window_endpoint_side side)
{
  auto const self =
    std::ranges::find(owners, source.batch, &window_range_fragment::batch) != owners.end();
  auto const has_null_edge = std::ranges::any_of(owners, [&](auto const& owner) {
    return (side == window_endpoint_side::prefix ? owner.first_order : owner.last_order).is_null();
  });
  return {key,
          window_workspace_column{key.type, has_null_edge}.bytes(owners.size()),
          window_allocation_bytes(memory::saturating_mul(owners.size(), sizeof(cudf::size_type))),
          owners.size() - self,
          self};
}

std::size_t estimate_range_route(window_workspace_column key,
                                 std::span<window_range_fragment const> fragments,
                                 std::span<range_route_owners const> candidates,
                                 window_endpoint_side side)
{
  using memory::saturating_add;
  std::size_t peak        = 0;
  std::size_t published   = 0;
  std::size_t last_bounds = 0;
  for (std::size_t i = 0; i < fragments.size(); ++i) {
    if (candidates[i].empty()) { continue; }
    auto const& source = fragments[i];
    auto const work    = describe_range_route(key, source, candidates[i], side);
    auto const rows    = source.end - source.begin;
    // The old bounds live until the new upload succeeds. The cuts also remain live
    // while the request columns for this fragment are built.
    auto const overlap = std::max(last_bounds, work.chunk(rows));
    peak        = std::max(peak, saturating_add(published, saturating_add(work.bounds, overlap)));
    last_bounds = work.bounds;
    published   = saturating_add(published, work.payloads(rows));
  }
  return peak;
}

}  // namespace

window_endpoint_position decode_window_endpoint_slot(std::size_t ranges, std::size_t slot)
{
  if (slot <= ranges) { throw internal_exception("Expected a positioned window endpoint payload"); }
  auto const offset = slot - ranges - 1;
  auto const batch  = offset / window_endpoint_chunk_stride;
  if (batch >= ranges) { throw internal_exception("Window endpoint slot batch out of range"); }
  return {batch, static_cast<cudf::size_type>(offset % window_endpoint_chunk_stride)};
}

cudf::size_type window_range_batch_rows(std::size_t budget,
                                        std::size_t workspace,
                                        cudf::size_type rows)
{
  auto const n             = static_cast<std::size_t>(rows);
  auto const bytes_per_row = workspace / n + (workspace % n != 0);
  if (budget < bytes_per_row) { throw rmm::out_of_memory("Insufficient window lookup workspace"); }
  return static_cast<cudf::size_type>(std::min(budget / bytes_per_row, n));
}

std::optional<displaced_window_frame> select_displaced_window_frame(framed_window_plan const& plan)
{
  using kind = framed_window_plan::range_endpoint::kind;
  std::optional<displaced_window_frame> displaced;
  for (std::size_t i = 0; i < plan.frames.size(); ++i) {
    auto const& definition = plan.frames[i].definition;
    bool const prefix      = std::holds_alternative<frame_unbounded>(definition.start);
    bool const suffix      = std::holds_alternative<frame_unbounded>(definition.end);
    if (!prefix && !suffix) { continue; }
    if (displaced || prefix == suffix) { return {}; }
    auto const side = prefix ? window_endpoint_side::prefix : window_endpoint_side::suffix;
    if (auto const* row_offset =
          std::get_if<frame_row_offset>(prefix ? &definition.end : &definition.start)) {
      displaced = displaced_window_frame{*row_offset, side, i};
    } else if (auto const* range =
                 std::get_if<framed_window_plan::offset_range_frame>(&plan.frames[i].strategy)) {
      auto const finite = prefix ? range->end : range->start;
      if (finite.type != kind::offset) { return {}; }
      displaced = displaced_window_frame{finite, side, i};
    } else {
      return {};
    }
  }
  return displaced;
}

sirius_physical_window_endpoint::sirius_physical_window_endpoint(
  duckdb::vector<logical_type> prepared_types,
  std::size_t estimated_cardinality,
  framed_window_plan plan,
  std::shared_ptr<window_range_index> ranges,
  displaced_window_frame frame,
  phase mode)
  : sirius_physical_operator(mode == phase::route
                               ? SiriusPhysicalOperatorType::WINDOW_ENDPOINT_ROUTE
                               : SiriusPhysicalOperatorType::WINDOW_ENDPOINT_REPLY,
                             std::move(prepared_types),
                             estimated_cardinality),
    _plan(std::move(plan)),
    _ranges(std::move(ranges)),
    _frame(frame),
    _mode(mode)
{
  if (std::holds_alternative<framed_window_plan::range_endpoint>(_frame.finite)) {
    _fragment_spec.emplace(window_key_spec{_plan.input_group_columns(), _plan.input_order()});
  }
}

std::unique_ptr<operator_data> sirius_physical_window_endpoint::get_next_task_input_data()
{
  std::lock_guard guard(lock);
  auto const* port = get_port("default");
  if (port->src_pipeline && !port->src_pipeline->is_pipeline_finished()) { return nullptr; }
  _ranges->finalize(_fragment_spec ? &*_fragment_spec : nullptr);
  auto const ranges = _ranges->descriptors();
  if (_next_range >= ranges.size()) { return nullptr; }
  bool const local_range =
    ranges.size() == 1 && std::holds_alternative<framed_window_plan::range_endpoint>(_frame.finite);
  if (_mode == phase::reply && !local_range && !_carries) {
    _carries.emplace(
      scan_window_group_carries({_plan.input_group_columns(), _plan.input_order()}, _plan, ranges));
  }
  if (_mode == phase::route && _next_range == 0) {
    if (std::holds_alternative<frame_row_offset>(_frame.finite)) {
      _ordinals = index_window_ordinals(ranges, {_plan.input_group_columns(), _plan.input_order()});
    }
    if (!local_range && _plan.frames.size() > 1) {
      auto bounded = _plan;
      bounded.frames.erase(bounded.frames.begin() + _frame.index);
      _ghost_plans = build_source_ghost_plans(ranges, bounded);
    }
  }

  auto const b = _next_range++;
  auto positions =
    _mode == phase::route ? std::vector{ranges[b].position} : port->repo->get_positions(b);
  if (positions.empty() || (_mode == phase::reply && positions.front() != 0)) {
    throw internal_exception("Missing primary batch for displaced window range {}", b);
  }
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  std::size_t max_request_workspace = 0;
  std::size_t published_bytes       = 0;
  auto const& frame_requests        = _plan.frames[_frame.index].requests;
  bool const ordinal                = std::holds_alternative<frame_row_offset>(_frame.finite);
  auto const* finite    = std::get_if<framed_window_plan::range_endpoint>(&_frame.finite);
  auto const* fragments = finite ? &_ranges->fragments() : nullptr;
  bool const has_requests = _mode == phase::reply && positions.back() > ranges.size();
  std::optional<window_range_descriptor> owner;
  if (has_requests && finite && !local_range) {
    owner = ranges[b];
    trim_reply_owner(*owner, fragments->batches[b]);
  }
  auto const carry =
    owner ? reply_carry(_carries->at(b), _frame.side) : std::span<window_key_value const>{};
  auto const carry_predicate = owner && has_reply_carry_predicate(*owner, _frame.side, carry);
  for (std::size_t i = 0; i < positions.size(); ++i) {
    auto const position  = positions[i];
    auto const partition = _mode == phase::route ? 0 : b;
    if (_mode == phase::reply && position > ranges.size()) {
      // Leave requests visible to the spill manager until the owner needs each chunk.
      auto const request = port->repo->get_data_batch_by_position(position, partition);
      if (!request) { throw internal_exception("Missing window request at slot {}", position); }
      auto const stats           = get_batch_rows_and_bytes(*request);
      auto const [source, begin] = decode_window_endpoint_slot(ranges.size(), position);
      auto rows = ordinal ? ranges[source].rows : stats.rows.value_or(ranges[source].rows);
      if (finite && source == b) {
        auto const* fragment = window_fragment_at(*fragments, source, begin);
        if (!fragment) { throw internal_exception("Same-batch RANGE request outside its span"); }
        auto end = fragment->end;
        if (i + 1 < positions.size()) {
          auto const next = decode_window_endpoint_slot(ranges.size(), positions[i + 1]);
          // ROUTE sends disjoint, ordered source slices to an owner. The next slice from
          // this source bounds the self descriptor without reading its device length.
          if (next.batch == source) { end = std::min(end, next.row); }
        }
        rows = end - begin;
      }
      if (finite) {
        auto const staged =
          source == b
            ? window_allocation_bytes(sizeof(cudf::size_type))
            : window_workspace_column{ranges[source].first_key.back().type, true}.bytes(rows);
        auto const chunk =
          estimate_range_reply(_plan, frame_requests, carry, carry_predicate, rows);
        auto const live = memory::saturating_add(
          published_bytes, std::max(staged, window_allocation_bytes(stats.bytes)));
        max_request_workspace =
          std::max(max_request_workspace, memory::saturating_add(live, chunk.peak));
        published_bytes = memory::saturating_add(published_bytes, chunk.output);
      } else {
        auto const workspace = memory::saturating_add(
          stats.bytes, ordinal_reply_workspace_bytes(rows, state_row_bytes(_plan, frame_requests)));
        max_request_workspace = std::max(max_request_workspace, workspace);
      }
      continue;
    }
    auto batch = port->repo->pop_data_batch_by_position(position, partition);
    if (!batch) { throw internal_exception("Missing window endpoint batch at slot {}", position); }
    batches.push_back(std::move(batch));
  }
  std::vector<range_route_owners> route_candidates;
  std::span<window_range_fragment const> source_fragments;
  if (_mode == phase::route && finite && !local_range) {
    auto const& spans = fragments->batches[b];
    source_fragments  = std::span{fragments->fragments}.subspan(
      spans.fragment_begin, spans.fragment_end - spans.fragment_begin);
    route_candidates.reserve(source_fragments.size());
    for (auto const& fragment : source_fragments) {
      auto const candidates =
        prune_window_range_owners(*fragments, fragment, *_fragment_spec, *finite, _frame.side);
      _owner_bound_comparisons.fetch_add(candidates.host_comparisons, std::memory_order_relaxed);
      route_candidates.push_back(candidates.owners);
    }
  }
  std::optional<std::size_t> workspace;
  if (local_range) {
    workspace = 0;
  } else if (_mode == phase::reply) {
    if (!has_requests) {
      workspace = 0;
    } else if (finite) {
      auto const& span  = fragments->batches[b];
      auto layout       = describe_window_workspace(_plan, types, *batches.front(), ranges[b].rows);
      size_crossing_string_keys(layout, _plan, ranges[b], *fragments, span);
      auto const compact = span.contained_begin > 0 && span.contained_end < ranges[b].rows &&
                               span.contained_begin != span.contained_end
                             ? layout.compacted_bytes(owner->rows)
                             : 0;
      auto const backing = memory::saturating_add(layout.restoration_bytes, compact);
      auto const scan =
        estimate_window_scan(_plan, frame_requests, layout, owner->rows, _frame.side);
      auto const replying =
        memory::saturating_add(window_allocation_bytes(sizeof(cudf::size_type)),
                               memory::saturating_add(scan.retained, max_request_workspace));
      workspace = memory::saturating_add(backing, std::max(scan.peak, replying));
      SIRIUS_LOG_TRACE(
        "Window RANGE reply admission owner {} rows {} crossing {} restored {} compacted {} "
        "scan peak {} retained {} published {} request peak {} workspace {}",
        b,
        ranges[b].rows,
        owner->rows,
        layout.restoration_bytes,
        compact,
        scan.peak,
        scan.retained,
        published_bytes,
        max_request_workspace,
        *workspace);
    } else {
      // Allow for restored or reversed keys and arguments and two scan state columns.
      auto const state_bytes = state_row_bytes(_plan, frame_requests);
      auto const scan = memory::saturating_add(
        memory::saturating_mul(ranges[b].bytes, 2),
        memory::saturating_mul(ranges[b].rows,
                               memory::saturating_add(16, memory::saturating_mul(state_bytes, 2))));
      workspace = memory::saturating_add(scan, max_request_workspace);
    }
  } else if (_ghost_plans.empty() && finite) {
    workspace = 0;
    if (!source_fragments.empty()) {
      auto const layout = describe_window_workspace(_plan, types, *batches.front(), ranges[b].rows);
      auto const key    = layout.columns[_plan.order.columns.front()];
      auto const routing =
        estimate_range_route(key, source_fragments, route_candidates, _frame.side);
      // The raw temporal carrier check runs before routing. SQL's normalized temporal
      // keys already encode the mathematical order and skip this validation.
      auto const validation =
        cudf::is_timestamp(key.type) && !finite->normalized_temporal
          ? memory::saturating_add(
              4096, window_allocation_bytes(memory::saturating_mul(ranges[b].rows / 128 + 1, 32)))
          : 0;
      workspace = memory::saturating_add(layout.restoration_bytes, std::max(validation, routing));
      auto const& spans = fragments->batches[b];
      SIRIUS_LOG_TRACE(
        "Window RANGE route admission source {} rows {} crossing {} restored {} routing {} "
        "workspace {}",
        b,
        ranges[b].rows,
        ranges[b].rows - (spans.contained_end - spans.contained_begin),
        layout.restoration_bytes,
        routing,
        *workspace);
    }
  } else if (_ghost_plans.empty()) {
    // The ordinal router keeps its existing workspace allowance.
    auto const bounds_bytes = memory::saturating_mul(
      ranges.size(), 32 * (_plan.group_columns.size() + _plan.order.columns.size()));
    workspace = memory::saturating_add(ordinal_route_workspace_bytes(ranges[b]),
                                       memory::saturating_add(ranges[b].bytes, bounds_bytes));
  }
  auto input = std::make_unique<endpoint_input>(
    std::move(batches), b, std::move(positions), workspace, std::move(route_candidates));
  auto const primary = input->get_data_batches().front()->to_read_only();
  auto const* space  = primary.get_memory_space();
  if (space && space->get_tier() == cucascade::memory::Tier::GPU) {
    input->set_preferred_device_id(space->get_device_id());
  }
  return input;
}

std::unique_ptr<operator_data> sirius_physical_window_endpoint::execute(
  operator_data const& input_data, ::cuda::stream_ref stream)
{
  auto const& input   = dynamic_cast<endpoint_input const&>(input_data);
  auto const b        = input.range;
  auto const ranges   = _ranges->descriptors();
  auto const& batches = input.get_data_batches();
  std::vector<std::shared_ptr<cucascade::data_batch>> output{batches.front()};
  using output_type = window_ghost_slice_output;
  std::vector<output_type::destination> destinations{{b, 0}};
  if (ranges.size() == 1 &&
      std::holds_alternative<framed_window_plan::range_endpoint>(_frame.finite)) {
    return std::make_unique<output_type>(std::move(output), std::move(destinations));
  }
  if (_mode == phase::route && _fragment_spec && input.route_candidates.empty() &&
      _ghost_plans.empty()) {
    return std::make_unique<output_type>(std::move(output), std::move(destinations));
  }
  std::size_t first_request = 1;
  if (_mode == phase::reply) {
    for (; first_request < batches.size(); ++first_request) {
      output.push_back(batches[first_request]);
      destinations.push_back({b, input.positions[first_request]});
    }
    if (first_request == input.positions.size()) {
      return std::make_unique<output_type>(std::move(output), std::move(destinations));
    }
  }

  window_key_spec const spec{_plan.group_columns, _plan.order};
  auto const* finite         = std::get_if<framed_window_plan::range_endpoint>(&_frame.finite);
  auto const* fragment_index = finite ? &_ranges->fragments() : nullptr;
  auto const [local_begin, local_end] = finite
                                          ? std::pair{fragment_index->batches[b].contained_begin,
                                                      fragment_index->batches[b].contained_end}
                                          : std::pair<cudf::size_type, cudf::size_type>{0, 0};
  if (_mode == phase::reply && local_end - local_begin == ranges[b].rows) {
    throw internal_exception("Window RANGE request addressed to a contained-only batch");
  }

  // INVARIANT: gpu_pipeline_task prepares input on the reservation device. Request
  // chunks use the same pipelineable_operator_data preparation path one at a time.
  auto const prepared = input.get_read_only_batches();
  auto& space         = *prepared.front().get_memory_space();
  auto mr             = space.get_default_allocator();
  for (auto const& batch : prepared) {
    batch.get_data()->cast<cucascade::gpu_table_representation>().wait_for_writer(stream);
  }
  auto const selected = get_cudf_table_view(prepared.front()).select(_plan.input_columns);
  std::vector<cudf::column_view> columns(selected.begin(), selected.end());
  std::vector<std::unique_ptr<cudf::column>> restored;
  for (auto const slot : active_logical_type_columns(_plan)) {
    auto const original = _plan.input_columns[slot];
    auto const type     = require_cudf_type(types[original]);
    if (auto logical = restore_prepared_key(columns[slot], type, stream, mr)) {
      columns[slot] = logical->view();
      restored.push_back(std::move(logical));
    }
  }
  cudf::table_view const active(columns);
  auto const& requests         = _plan.frames[_frame.index].requests;
  if (_mode == phase::route) {
    auto const order = finite ? active.column(_plan.order.columns.front()) : cudf::column_view{};
    if (finite && !finite->normalized_temporal) { validate_window_range_order(order, stream, mr); }
    if (!_ghost_plans.empty()) {
      for (auto const& target : _ghost_plans[b]) {
        auto const intervals =
          resolve_batch_slices_on_device(ranges[b], target.requests, _plan, active, stream, mr);
        if (intervals.empty()) { continue; }
        std::vector<cudf::size_type> bounds;
        for (auto const& [begin, end] : intervals) {
          bounds.push_back(begin);
          bounds.push_back(end);
        }
        auto ghosts = cudf::concatenate(cudf::slice(active, bounds, stream), stream, mr);
        destinations.push_back({target.target_primary, 1 + b});
        output.push_back(make_data_batch(std::move(ghosts), space, stream, batch_telemetry()));
      }
    }
    auto const* offset = std::get_if<frame_row_offset>(&_frame.finite);
    std::vector<cudf::size_type> groups;
    if (offset) {
      if (_plan.group_columns.empty()) {
        groups = {0, active.num_rows()};
      } else {
        cudf::groupby::groupby grouping(
          active.select(_plan.group_columns), cudf::null_policy::INCLUDE, cudf::sorted::YES);
        groups = grouping.get_groups({}, stream, mr).offsets;
      }
    }
    std::optional<window_ordered_range_route> ordered;
    window_range_fragment const* source_fragment = nullptr;
    bool const legacy_budget                     = offset || !_ghost_plans.empty();
    auto& legacy_rows                            = input.batch_rows->front();
    if (legacy_budget && legacy_rows == 0) {
      auto const workspace =
        offset ? ordinal_route_workspace_bytes(ranges[b])
               : memory::saturating_mul(ranges[b].rows, 3 * cudf::size_of(order.type()) + 32);
      legacy_rows = window_range_batch_rows(
        input.available_workspace(space, stream), workspace, active.num_rows());
    }
    auto const first_fragment = finite ? fragment_index->batches[b].fragment_begin : 0;
    for (cudf::size_type start = 0; start < active.num_rows();) {
      if (start == local_begin && local_begin != local_end) {
        start = local_end;
        continue;
      }
      nvtx_scoped_range route_batch{"window_endpoint_route_batch"};
      auto limit = active.num_rows();
      auto batch_rows = legacy_rows;
      if (finite) {
        auto const* fragment = window_fragment_at(*fragment_index, b, start);
        if (!fragment) { throw internal_exception("Window route row outside crossing spans"); }
        limit = fragment->end;
        auto const ordinal =
          static_cast<std::size_t>(fragment - (fragment_index->fragments.data() + first_fragment));
        auto const& candidates = input.route_candidates[ordinal];
        if (candidates.empty()) {
          start = limit;
          continue;
        }
        if (source_fragment != fragment) {
          source_fragment = fragment;
          ordered = make_window_ordered_range_route(candidates, *finite, _frame.side, stream, mr);
          _owner_bounds_uploaded.fetch_add(ordered->owners.size(), std::memory_order_relaxed);
          if (!legacy_budget) {
            auto& fragment_rows = input.batch_rows->at(ordinal);
            if (fragment_rows == 0) {
              auto const work = describe_range_route(
                {order.type(), order.nullable()}, *fragment, candidates, _frame.side);
              auto const available = input.available_workspace(space, stream);
              fragment_rows        = fit_window_lookup_chunk(
                available, limit - start, [&](std::size_t rows) { return work.chunk(rows); });
              SIRIUS_LOG_TRACE(
                "Window RANGE route source {} fragment {} rows {} candidate edges {} chunk rows {} "
                "arena available {}",
                b,
                ordinal,
                limit - start,
                candidates.size(),
                fragment_rows,
                available);
            }
          }
        }
        if (!legacy_budget) { batch_rows = input.batch_rows->at(ordinal); }
      }
      auto const end = start + std::min(batch_rows, limit - start);
      std::vector<window_owner_requests> outgoing;
      if (offset) {
        auto const intervals =
          route_window_rows(_ordinals, b, groups, start, end, *offset, _frame.side);
        outgoing = make_ordinal_requests(intervals, stream, mr);
      } else {
        auto const chunk = start == 0 && end == active.num_rows()
                             ? order
                             : cudf::slice(order, {start, end}, stream).front();
        nvtx_scoped_range cuts{"window_range_ordered_route"};
        _owner_bound_searches.fetch_add(ordered->owners.size(), std::memory_order_relaxed);
        outgoing = slice_window_range_requests(chunk,
                                               *ordered,
                                               b,
                                               spec.order.directions.front(),
                                               spec.order.nulls.front(),
                                               _frame.side,
                                               start,
                                               stream,
                                               mr);
      }
      std::size_t chunk_bytes = 0;
      for (auto& request : outgoing) {
        auto const bytes = request.rows->alloc_size();
        chunk_bytes      = memory::saturating_add(chunk_bytes, bytes);
        auto batch = make_data_batch(std::move(request.rows), space, stream, batch_telemetry());
        auto const position =
          chunk_slot(ranges.size(), b, request.first_primary_row.value_or(start));
        if (publish(batch, position, request.owner)) {
          _routed_bytes.fetch_add(bytes, std::memory_order_relaxed);
          _payloads.fetch_add(1, std::memory_order_relaxed);
          if (request.owner != b) { _remote_payloads.fetch_add(1, std::memory_order_relaxed); }
        }
      }
      observe_chunk(chunk_bytes);
      start = end;
    }
  } else {
    bool const ordinal = std::holds_alternative<frame_row_offset>(_frame.finite);
    auto& repo         = *get_port("default")->repo;
    auto owner         = ranges[b];
    auto reply_input   = active;
    std::unique_ptr<cudf::table> fragments;
    if (local_begin != local_end) {
      // Scan only the group fragments that can answer requests. Removing whole groups
      // leaves the endpoint order and the carries for the surviving groups intact.
      if (local_begin == 0) {
        reply_input = cudf::slice(active, {local_end, active.num_rows()}, stream).front();
      } else if (local_end == active.num_rows()) {
        reply_input = cudf::slice(active, {0, local_begin}, stream).front();
      } else {
        fragments = cudf::concatenate(
          cudf::slice(active, {0, local_begin, local_end, active.num_rows()}, stream), stream, mr);
        reply_input = fragments->view();
      }
      trim_reply_owner(owner, fragment_index->batches[b]);
    }
    auto const scan_position = [&](cudf::size_type row) {
      return row < local_begin ? row : row - (local_end - local_begin);
    };
    auto const scan = [&] {
      auto const values = detail::prepare_window_values(_plan, reply_input, stream, mr);
      return scan_window_request_states(
        _plan, reply_input, values, requests, _frame.side, stream, mr);
    }();
    auto const carry           = reply_carry(_carries->at(b), _frame.side);
    auto const carry_predicate = has_reply_carry_predicate(owner, _frame.side, carry);
    auto const trace                        = log::get_sink()->should_log(log::level::trace);
    [[maybe_unused]] auto const arena_bytes = [&space, stream] {
      return space.get_memory_resource_of<cucascade::memory::Tier::GPU>()->get_allocated_bytes(
        stream);
    };
    if (trace) {
      SIRIUS_LOG_TRACE("Window reply owner {} scan retained arena {}", b, arena_bytes());
    }
    std::optional<rmm::device_scalar<cudf::size_type>> routed_miss;
    if (!ordinal) {
      routed_miss.emplace(stream, mr);
      routed_miss->set_value_to_zero_async(stream);
    }
    for (std::size_t i = first_request; i < input.positions.size(); ++i) {
      auto const position = input.positions[i];
      auto batch          = repo.get_data_batch_by_position(position, b);
      if (!batch) { continue; }  // A prior attempt already completed this request.
      if (trace) {
        SIRIUS_LOG_TRACE(
          "Window reply owner {} request {} before staging arena {}", b, position, arena_bytes());
      }
      pipelineable_operator_data chunk({std::move(batch)});
      chunk.prepare_for_processing(&space, stream);
      auto const request        = chunk.get_read_only_batches();
      auto const& request_batch = request.front();
      request_batch.get_data()->cast<cucascade::gpu_table_representation>().wait_for_writer(stream);
      auto const [requester, requester_start] =
        decode_window_endpoint_slot(ranges.size(), position);
      auto const payload = get_cudf_table_view(request_batch);
      auto const intervals =
        ordinal ? read_ordinal_requests(payload, stream) : std::vector<window_ordinal_request>{};
      auto rows = ordinal ? cudf::size_type{1} : payload.num_rows();
      std::optional<window_range_request_domain> domain;
      if (finite) {
        domain.emplace(
          decode_window_range_domain(ranges, *fragment_index, requester, b, requester_start));
        rows = dense_window_range_request_rows(*domain, requester_start, payload, stream, mr);
      }
      for (auto const& interval : intervals) {
        if (interval.step != 0) { rows = std::max(rows, interval.length); }
      }
      auto& batch_rows         = input.batch_rows->at(i);
      auto const request_bytes = request_batch.get_data()->get_size_in_bytes();
      auto const budget        = input.available_workspace(space, stream);
      if (batch_rows == 0) {
        if (ordinal) {
          auto const workspace =
            ordinal_reply_workspace_bytes(rows, state_row_bytes(_plan, requests));
          batch_rows = window_range_batch_rows(budget, workspace, rows);
        } else {
          batch_rows = fit_window_lookup_chunk(budget, rows, [&](std::size_t count) {
            return estimate_range_reply(_plan, requests, carry, carry_predicate, count).peak;
          });
        }
      }
      if (trace) {
        SIRIUS_LOG_TRACE(
          "Window reply owner {} request {} rows {} chunk rows {} staged bytes {} "
          "arena {} available {}",
          b,
          position,
          rows,
          batch_rows,
          request_bytes,
          arena_bytes(),
          budget);
      }
      auto const publish_reply = [&](std::unique_ptr<cudf::table> reply, cudf::size_type offset) {
        request_batch.record_reader_event(stream);
        auto const bytes = reply->alloc_size();
        observe_chunk(memory::saturating_add(request_bytes, bytes));
        if (reply->num_rows() == 0) { return; }
        auto outgoing = make_data_batch(std::move(reply), space, stream, batch_telemetry());
        // Each source slice covers disjoint requester ordinals. Stable batch boundaries
        // give each partial reply its own slot across retries.
        auto const reply_slot = chunk_slot(ranges.size(), b, offset);
        if (publish(outgoing, reply_slot, requester)) {
          if (trace) {
            SIRIUS_LOG_TRACE("Window reply owner {} published slot {} bytes {} arena {}",
                             b,
                             reply_slot,
                             bytes,
                             arena_bytes());
          }
          _routed_bytes.fetch_add(bytes, std::memory_order_relaxed);
          _payloads.fetch_add(1, std::memory_order_relaxed);
          if (requester != b) { _remote_payloads.fetch_add(1, std::memory_order_relaxed); }
        }
      };
      if (ordinal) {
        bool const prefix   = _frame.side == window_endpoint_side::prefix;
        auto const& carries = _carries->at(b);
        auto const& carry   = prefix ? carries.preceding : carries.following;
        auto const& edges   = ranges[b].boundary_states;
        auto const boundary = prefix ? edges.first_group_end : edges.last_group_begin;
        for (auto const& interval : intervals) {
          for (cudf::size_type done = 0; done < interval.length;) {
            nvtx_scoped_range reply_batch{"window_endpoint_reply_batch"};
            auto const first = interval.first_owner_row + done * interval.step;
            auto count       = interval.length - done;
            if (interval.step != 0) {
              count = std::min(count, batch_rows);
              if (!carry.empty() && first < boundary) { count = std::min(count, boundary - first); }
            }
            auto const receives_carry = prefix ? first < boundary : first >= boundary;
            publish_reply(copy_window_endpoint_interval(_plan,
                                                        requests,
                                                        scan,
                                                        receives_carry
                                                          ? std::span<window_key_value const>{carry}
                                                          : std::span<window_key_value const>{},
                                                        first,
                                                        count,
                                                        interval.step == 0,
                                                        stream,
                                                        mr),
                          interval.first_primary_row + done);
            done += count;
          }
        }
      } else {
        auto const scan_begin  = scan_position(domain->owner.begin);
        auto const span_rows   = domain->owner.end - domain->owner.begin;
        auto const owner_order = cudf::slice(reply_input.column(_plan.order.columns.front()),
                                             {scan_begin, scan_begin + span_rows},
                                             stream)
                                   .front();
        for (cudf::size_type start = 0; start < rows;) {
          nvtx_scoped_range reply_batch{"window_endpoint_dense_reply_batch"};
          nvtx_scoped_range source{domain->self ? "window_range_self_reply"
                                                : "window_range_remote_reply"};
          auto const end = start + std::min(batch_rows, rows - start);
          cudf::column_view endpoints;
          if (domain->self) {
            auto const first = requester_start - domain->source.begin;
            endpoints = cudf::slice(owner_order, {first + start, first + end}, stream).front();
          } else {
            endpoints = cudf::slice(payload.column(0), {start, end}, stream).front();
          }
          publish_reply(answer_window_range_fragment(_plan,
                                                     requests,
                                                     scan,
                                                     owner,
                                                     _carries->at(b),
                                                     _frame.side,
                                                     owner_order,
                                                     endpoints,
                                                     scan_begin,
                                                     *finite,
                                                     routed_miss->data(),
                                                     stream,
                                                     mr),
                        requester_start + start);
          start = end;
        }
      }
      // Retire only after publishing successfully. No rows means an empty reply.
      (void)repo.pop_data_batch_by_position(position, b);
    }
    // Check once for the whole owner. The FULL barrier keeps any staged replies
    // from reaching WINDOW if a routed key did not match the selected fragment.
    if (routed_miss && routed_miss->value(stream) != 0) {
      throw internal_exception("Window RANGE request missed its owner fragment in batch {}", b);
    }
  }
  for (auto const& batch : prepared) {
    batch.record_reader_event(stream);
  }
  return std::make_unique<output_type>(std::move(output), std::move(destinations));
}

void sirius_physical_window_endpoint::sink(operator_data const& data, ::cuda::stream_ref)
{
  auto const& output       = dynamic_cast<window_ghost_slice_output const&>(data);
  auto const& batches      = output.get_data_batches();
  auto const& destinations = output.destinations();
  for (std::size_t i = 0; i < batches.size(); ++i) {
    publish(batches[i], destinations[i].position, destinations[i].partition_idx);
  }
}

bool sirius_physical_window_endpoint::publish(std::shared_ptr<cucascade::data_batch> const& batch,
                                              std::size_t position,
                                              std::size_t partition)
{
  bool inserted = false;
  for (auto const& next : next_port_after_sink) {
    try {
      next.next_operator->push_data_batch_at_position(
        next.next_operator_port_name, batch, position, partition);
      inserted = true;
    } catch (cucascade::repository_duplicate_error const&) {
      // Every slot has one producer and consumers wait for the FULL barrier. A
      // retried publication can leave the already stored batch in place.
    }
  }
  return inserted;
}

void sirius_physical_window_endpoint::observe_chunk(std::size_t bytes) noexcept
{
  auto peak = _peak_chunk_bytes.load(std::memory_order_relaxed);
  while (peak < bytes &&
         !_peak_chunk_bytes.compare_exchange_weak(peak, bytes, std::memory_order_relaxed)) {}
}

sirius_physical_window_endpoint::transfer_stats sirius_physical_window_endpoint::transfers()
  const noexcept
{
  return {_routed_bytes.load(std::memory_order_relaxed),
          _peak_chunk_bytes.load(std::memory_order_relaxed),
          _payloads.load(std::memory_order_relaxed),
          _remote_payloads.load(std::memory_order_relaxed),
          _owner_bounds_uploaded.load(std::memory_order_relaxed),
          _owner_bound_comparisons.load(std::memory_order_relaxed),
          _owner_bound_searches.load(std::memory_order_relaxed)};
}

}  // namespace sirius::op
