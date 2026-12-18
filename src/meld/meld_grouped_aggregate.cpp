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

#include "meld/meld_grouped_aggregate.hpp"

#include "data/data_batch_utils.hpp"
#include "meld/meld_unit.hpp"
#include "telemetry/nvtx.hpp"

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>

#include <utility>
#include <vector>

namespace sirius::meld {

// The aggregate's layout is derived from its expressions in its constructor, which are not kept,
// so the base is built of none and given the layout the aggregate derived.
//
// The base cannot be move-constructed instead: sirius_physical_operator declares a destructor and
// holds a mutex and an atomic, and sirius_physical_grouped_aggregate an atomic of its own. So each
// field is moved here, and a field added to sirius_physical_grouped_aggregate has to be added here
// too, or it is dropped; cudf_aggregate_input_max_abs and cudf_aggregate_is_wide_integer_sum, which
// the planner sets after construction, are such fields, and so is carried_layout, which the
// constructor derives from the slots. Gathering the fields from grouping_sets to has_count_distinct
// into a struct the aggregate inherits from would let them be moved at once.
meld_grouped_aggregate::meld_grouped_aggregate(op::sirius_physical_grouped_aggregate&& aggregate,
                                               std::shared_ptr<meld_unit const> unit)
  : op::sirius_physical_grouped_aggregate(
      std::move(aggregate.types), {}, {}, aggregate.estimated_cardinality),
    _unit(std::move(unit))
{
  grouping_sets                      = std::move(aggregate.grouping_sets);
  grouping_set_keys                  = std::move(aggregate.grouping_set_keys);
  grouping_functions                 = std::move(aggregate.grouping_functions);
  group_idx                          = std::move(aggregate.group_idx);
  cudf_aggregates                    = std::move(aggregate.cudf_aggregates);
  cudf_aggregate_idx                 = std::move(aggregate.cudf_aggregate_idx);
  cudf_aggregate_struct_col_indices  = std::move(aggregate.cudf_aggregate_struct_col_indices);
  cudf_aggregate_input_max_abs       = std::move(aggregate.cudf_aggregate_input_max_abs);
  cudf_aggregate_is_wide_integer_sum = std::move(aggregate.cudf_aggregate_is_wide_integer_sum);
  aggregate_slots                    = std::move(aggregate.aggregate_slots);
  carried_layout                     = std::move(aggregate.carried_layout);
  local_types                        = std::move(aggregate.local_types);
  has_avg                            = aggregate.has_avg;
  has_count_distinct                 = aggregate.has_count_distinct;
  children                           = std::move(aggregate.children);
}

std::string meld_grouped_aggregate::get_name() const { return "MELD_GROUPED_AGGREGATE"; }

std::optional<quent::DynamicAttributes> meld_grouped_aggregate::telemetry_attributes() const
{
  return _unit->telemetry_attributes();
}

std::unique_ptr<op::operator_data> meld_grouped_aggregate::execute(
  const op::operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"meld_grouped_aggregate::execute"};
  auto& input               = dynamic_cast<const op::pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();
  std::vector<std::shared_ptr<cucascade::data_batch>> outputs;
  outputs.reserve(input_batches.size());
  for (auto const& batch : input_batches) {
    auto* space = batch.get_memory_space();
    if (!space) { continue; }
    outputs.push_back(
      make_data_batch(_unit->run(*batch.get_data(), stream, space->get_default_allocator()),
                      *space,
                      stream,
                      batch_telemetry()));
  }
  return std::make_unique<op::pipelineable_operator_data>(outputs);
}

}  // namespace sirius::meld
