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

#pragma once

#include "op/sirius_physical_operator.hpp"

#include <utility>
#include <variant>

namespace sirius::op {

using view_reader = std::variant<cucascade::read_only_data_batch,
                                 std::shared_ptr<cucascade::read_only_data_batch const>>;

/// Extend just this batch's lock on the producer thread. The prepared
/// input must stay protected even if output construction subsequently fails.
inline view_reader take_view_reader(pipelineable_operator_data const& input,
                                    pipelineable_operator_data::readers& transient,
                                    std::size_t index)
{
  if (auto pin = input.share_prepared_reader(index)) return pin;
  return std::move(transient.at(index));
}

}  // namespace sirius::op
