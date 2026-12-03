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
#include "memory/gpu_rotation.hpp"

#include <cstddef>
#include <optional>

namespace sirius::memory {

/// Picks the GPU for a task whose input is already in GPU memory, when the query may be admitted
/// to only some of the GPUs. Data on an admitted GPU stays there. Data on an excluded GPU has to
/// move, and each such task takes the next GPU of one round-robin walk over the admitted set.
///
/// The walk balances the moved tasks as a whole. It does not balance each excluded GPU's tasks,
/// and it does not balance each query: queries admitted to the same set share the cursor. The
/// walk is not narrowed to the excluded GPU's NUMA node either. The cost of the copy is not
/// modelled, and an even spread is preferred to a shorter copy.
class resident_gpu_placement {
 public:
  /// For data on one GPU, such as a GPU-tier pinned chunk.
  [[nodiscard]] int gpu_for_home(int home, admitted_gpu_set admitted)
  {
    return admitted.contains(home) ? home : next_admitted(admitted);
  }

  /// For data spread over GPUs, given as (GPU, bytes) pairs: the admitted GPU with the most
  /// bytes, the first one in range order on a tie. An admitted GPU that holds no bytes does not
  /// keep the task when an excluded GPU holds some: the task then moves like any other whose data
  /// is on excluded GPUs. `bytes_per_gpu` is not empty.
  template <typename BytesPerGpu>
  [[nodiscard]] int gpu_for_bytes(BytesPerGpu const& bytes_per_gpu, admitted_gpu_set admitted)
  {
    std::optional<int> best;
    std::size_t best_bytes = 0;
    bool excluded_bytes    = false;
    for (auto const& [gpu, bytes] : bytes_per_gpu) {
      if (!admitted.contains(gpu)) {
        excluded_bytes = excluded_bytes || bytes > 0;
        continue;
      }
      if (!best.has_value() || bytes > best_bytes) {
        best       = gpu;
        best_bytes = bytes;
      }
    }
    if (best.has_value() && (best_bytes > 0 || !excluded_bytes)) { return *best; }
    return next_admitted(admitted);
  }

 private:
  /// `admitted` names at least one GPU.
  [[nodiscard]] int next_admitted(admitted_gpu_set admitted)
  {
    return _moved.next(admitted.gpus()).value();
  }

  /// One cursor per admitted set, so queries on different sets do not disturb each other.
  /// A set is a subset of the GPUs, so their number is bounded: at most one per GPU under
  /// `prefix` placement, and one per subset under `least_loaded`.
  gpu_rotation<> _moved;
};

}  // namespace sirius::memory
