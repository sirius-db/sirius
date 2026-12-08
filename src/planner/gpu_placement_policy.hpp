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

#include <string_view>

namespace sirius::planner {

/// Which GPUs a query is admitted to, once admission has decided how many
/// (`topology.gpu_placement`). See select_gpus in gpu_selection.hpp.
enum class gpu_placement_policy {
  /// The first GPUs of the sorted list, the same ones for every query.
  prefix,
  /// The GPUs that the fewest running queries hold.
  least_loaded,
};

[[nodiscard]] constexpr std::string_view to_string(gpu_placement_policy policy) noexcept
{
  switch (policy) {
    case gpu_placement_policy::prefix: return "prefix";
    case gpu_placement_policy::least_loaded: return "least_loaded";
  }
  return "unknown";
}

}  // namespace sirius::planner
