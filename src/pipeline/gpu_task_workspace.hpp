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

#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <cstddef>
#include <optional>

namespace sirius::pipeline {

/// Optional input-specific workspace estimate. Input materialization is reserved separately.
class gpu_task_workspace {
 public:
  explicit gpu_task_workspace(std::optional<std::size_t> estimate = std::nullopt)
    : _estimate(estimate)
  {
  }

  [[nodiscard]] std::optional<std::size_t> estimated_workspace_bytes() const { return _estimate; }

  void set_workspace_reservation(std::size_t bytes) { _reservation = bytes; }

  [[nodiscard]] std::size_t available_workspace(cucascade::memory::memory_space const& space,
                                                ::cuda::stream_ref stream) const
  {
    if (!_reservation) { return space.get_available_memory(stream); }
    auto const* allocator = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
    auto const allocated  = allocator->get_allocated_bytes(stream);
    return allocated < *_reservation ? *_reservation - allocated : 0;
  }

 private:
  std::optional<std::size_t> _estimate;
  std::optional<std::size_t> _reservation;
};

}  // namespace sirius::pipeline
