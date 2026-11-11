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

#include "meld/meld_ungrouped_aggregate.hpp"

#include "meld/meld_unit.hpp"
#include "telemetry/data_batch_probe.hpp"
#include "telemetry/nvtx.hpp"

#include <utility>

namespace sirius::meld {

meld_ungrouped_aggregate::meld_ungrouped_aggregate(
  op::sirius_physical_ungrouped_aggregate&& aggregate, std::shared_ptr<meld_unit const> unit)
  : op::sirius_physical_ungrouped_aggregate(std::move(aggregate.types),
                                            std::move(aggregate.aggregates),
                                            aggregate.estimated_cardinality,
                                            duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES,
                                            std::move(aggregate.aggregate_input_max_abs)),
    _unit(std::move(unit))
{
  children = std::move(aggregate.children);
}

std::string meld_ungrouped_aggregate::get_name() const { return "MELD_UNGROUPED_AGGREGATE"; }

std::optional<quent::DynamicAttributes> meld_ungrouped_aggregate::telemetry_attributes() const
{
  return _unit->telemetry_attributes();
}

std::unique_ptr<op::operator_data> meld_ungrouped_aggregate::execute(
  const op::operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"meld_ungrouped_aggregate::execute"};
  return _unit->execute(input_data, stream, batch_telemetry());
}

}  // namespace sirius::meld
