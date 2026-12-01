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

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <span>

namespace sirius::memory {

/// The GPUs a query was admitted to, as a view of the caller's list: the list has to outlive the
/// view. An empty list means no admitted set was recorded, and every GPU counts as admitted.
class admitted_gpu_set {
 public:
  admitted_gpu_set() = default;

  /// From any list of GPU ids that a span can view, such as a vector or an array.
  template <typename Gpus>
    requires std::convertible_to<Gpus const&, std::span<int const>>
  admitted_gpu_set(Gpus const& gpus) : _gpus(gpus)  // NOLINT(google-explicit-constructor)
  {
  }

  /// No admitted set was recorded.
  [[nodiscard]] bool admits_all() const noexcept { return _gpus.empty(); }

  [[nodiscard]] bool contains(int gpu) const noexcept
  {
    return admits_all() || std::find(_gpus.begin(), _gpus.end(), gpu) != _gpus.end();
  }

  /// The recorded list, empty when every GPU is admitted.
  [[nodiscard]] std::span<int const> gpus() const noexcept { return _gpus; }
  [[nodiscard]] std::size_t size() const noexcept { return _gpus.size(); }

 private:
  std::span<int const> _gpus;
};

}  // namespace sirius::memory
