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

#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>

#include <cstdint>
#include <optional>
#include <utility>

namespace sirius::test {

/**
 * @brief A device resource outside every memory space that counts what it has handed out
 *
 * cuDF calls that are given no resource allocate from the current one. Installed as the current
 * resource after a test's setup, this shows which allocations did not come from a memory space's
 * allocator. Declare it before whatever may still hold its memory at scope exit; its destructor
 * puts the previous resource back.
 */
class ambient_device_resource {
 public:
  ambient_device_resource()                                          = default;
  ambient_device_resource(ambient_device_resource const&)            = delete;
  ambient_device_resource& operator=(ambient_device_resource const&) = delete;
  ~ambient_device_resource()
  {
    if (_previous) { (void)cudf::set_current_device_resource(std::move(*_previous)); }
  }

  /** @brief Makes this the current device resource until it is destroyed. */
  void install() { _previous.emplace(cudf::set_current_device_resource(_stats)); }

  /** @brief Bytes allocated from this resource and not yet freed. */
  [[nodiscard]] std::int64_t allocated_bytes() const { return _stats.get_bytes_counter().value; }

  /** @brief The most bytes this resource has had allocated at one time. */
  [[nodiscard]] std::int64_t peak_bytes() const { return _stats.get_bytes_counter().peak; }

 private:
  rmm::mr::statistics_resource_adaptor _stats{
    ::cuda::mr::any_device_resource{rmm::mr::cuda_memory_resource{}}};
  std::optional<::cuda::mr::any_device_resource> _previous;
};

}  // namespace sirius::test
