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

#include "memory/admitted_gpu_set.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace sirius::creator {

/// The last step of the task creator's device choice: keeps a task on its query's admitted GPUs.
/// The scheduler treats a preference as binding, and gives a task without one to whichever
/// executor asks first, so both a preference for an excluded GPU and no preference at all can put
/// a task on a GPU its query was not admitted to.
class admission_clamp {
 public:
  /// `preferred`, unless it names an excluded GPU, or is empty while the query runs on fewer
  /// than `full_gpu_count` GPUs. Those tasks take the next admitted GPU of one counter that they
  /// all share. A query on every GPU keeps its unpreferred tasks unpreferred: a pin costs the
  /// scheduler's freedom to place them wherever frees up first.
  [[nodiscard]] std::optional<int> confine(std::optional<int> preferred,
                                           sirius::memory::admitted_gpu_set admitted,
                                           std::size_t full_gpu_count)
  {
    if (admitted.admits_all()) { return preferred; }
    bool const names_excluded_device = preferred.has_value() && !admitted.contains(*preferred);
    bool const unpinned_on_a_subset  = !preferred.has_value() && admitted.size() < full_gpu_count;
    if (!names_excluded_device && !unpinned_on_a_subset) { return preferred; }
    return admitted.gpus()[_cursor.fetch_add(1) % admitted.size()];
  }

 private:
  std::atomic<std::uint64_t> _cursor{0};
};

}  // namespace sirius::creator
