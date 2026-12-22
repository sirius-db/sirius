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

#include "meld/meld_filter.hpp"

#include "meld/meld_unit.hpp"
#include "telemetry/data_batch_probe.hpp"
#include "telemetry/nvtx.hpp"

#include <utility>

namespace sirius::meld {

meld_filter::meld_filter(op::sirius_physical_filter&& filter, std::shared_ptr<meld_unit const> unit)
  : op::sirius_physical_filter(
      std::move(filter.types), std::move(filter.expression), filter.estimated_cardinality),
    _unit(std::move(unit))
{
  output_columns = std::move(filter.output_columns);
  children       = std::move(filter.children);
}

std::string meld_filter::get_name() const { return "MELD_FILTER"; }

std::unique_ptr<op::operator_data> meld_filter::execute(const op::operator_data& input_data,
                                                        ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"meld_filter::execute"};
  return _unit->execute(input_data, stream, batch_telemetry());
}

}  // namespace sirius::meld
