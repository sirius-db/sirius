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

#pragma once

#include "query_id.hpp"

#include <compare>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sirius::exec {

/// Scheduling inputs fixed for one execution window. Equal inputs retain window FIFO.
/// Neither field identifies an execution or grants admission.
struct window_order {
  std::uint32_t admission_order{};
  std::uint32_t execution_rank{};

  auto operator<=>(const window_order&) const = default;
};

/// Lower keys run first. The suffix preserves the original window and pipeline
/// ordering, including a distinct queue level for each window's local rank.
struct queue_priority {
  window_order order{};
  std::int64_t window_pipeline{};

  // Generic thread-pool callers can still supply signed scalar priorities.
  constexpr queue_priority(std::int64_t value = 0) noexcept : window_pipeline(value) {}

  auto operator<=>(const queue_priority&) const = default;

  [[nodiscard]] static constexpr queue_priority last() noexcept
  {
    constexpr auto max = std::numeric_limits<std::uint32_t>::max();
    queue_priority key{std::numeric_limits<std::int64_t>::max()};
    key.order = {max, max};
    return key;
  }

  [[nodiscard]] static constexpr queue_priority for_window(query_id_t id,
                                                           window_order order          = {},
                                                           std::uint64_t pipeline_rank = 0)
  {
    if (pipeline_rank > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("Sirius pipeline rank exhausted");
    }
    queue_priority key{query_priority_bits(id) | static_cast<std::int64_t>(pipeline_rank)};
    key.order = order;
    if (key == last()) { throw std::overflow_error("Reserved queue priority"); }
    return key;
  }
};

}  // namespace sirius::exec
