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

#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace sirius::memory {

/// Round-robin walks over GPU lists, one cursor per distinct (list, scope...) pair. The list is
/// part of the key because a cursor shared by lists of different lengths does not rotate: with
/// {0,1} and {0,1,2} alternating on one cursor, the first list would only ever see even values
/// and return GPU 0. `Scope` adds what else has to walk independently, such as a NUMA node.
///
/// The cursors are never dropped, so a user has to bound the distinct lists it passes.
template <typename... Scope>
class gpu_rotation {
 public:
  /// The next GPU of the walk over `gpus` in `scope`, or no GPU when `gpus` is empty.
  [[nodiscard]] std::optional<int> next(std::span<int const> gpus, Scope const&... scope)
  {
    if (gpus.empty()) { return std::nullopt; }
    walk_key key{std::vector<int>(gpus.begin(), gpus.end()), scope...};
    std::lock_guard lock(_mutex);
    auto& cursor = _cursors.try_emplace(std::move(key), 0).first->second;
    return gpus[cursor++ % gpus.size()];
  }

 private:
  using walk_key = std::tuple<std::vector<int>, Scope...>;

  std::mutex _mutex;
  std::map<walk_key, std::uint64_t> _cursors;
};

}  // namespace sirius::memory
