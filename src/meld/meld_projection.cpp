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

#include "meld/meld_projection.hpp"

#include "meld/meld_unit.hpp"
#include "telemetry/data_batch_probe.hpp"
#include "telemetry/nvtx.hpp"

#include <utility>

namespace sirius::meld {

meld_projection::meld_projection(op::sirius_physical_projection&& projection,
                                 std::shared_ptr<meld_unit const> unit)
  : op::sirius_physical_projection(std::move(projection.types),
                                   std::move(projection.select_list),
                                   projection.estimated_cardinality),
    _unit(std::move(unit))
{
  children = std::move(projection.children);
}

std::string meld_projection::get_name() const { return "MELD_PROJECTION"; }

std::unique_ptr<op::operator_data> meld_projection::execute(const op::operator_data& input_data,
                                                            ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"meld_projection::execute"};
  return _unit->execute(input_data, stream, batch_telemetry());
}

}  // namespace sirius::meld
