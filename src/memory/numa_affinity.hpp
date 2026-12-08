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

#include <algorithm>
#include <iterator>
#include <optional>
#include <span>
#include <vector>

namespace sirius::memory {

/// Independent round-robin walks for host NUMA domains, one per (domain, GPU list) pair. A
/// counter shared across domains aliases alternating domains onto the same GPU within each
/// domain instead of rotating. A counter shared across lists of different lengths does the same
/// to queries admitted to different GPU subsets (see `gpu_rotation`).
class numa_affinity {
 public:
  std::optional<int> next_gpu(int numa_node, std::span<int const> gpus)
  {
    return _walks.next(gpus, numa_node);
  }

 private:
  /// One cursor per distinct list seen for a domain. A list is a subset of the domain's GPUs, so
  /// their number is bounded: at most one per GPU under `prefix` placement, and one per subset
  /// under `least_loaded`.
  gpu_rotation<int> _walks;
};

/// The GPUs a host-data task may be routed to when its query runs on `admitted`: the members of
/// `local` (the GPUs on the data's NUMA node) that were admitted, in `local` order. Walking every
/// local GPU instead sends some tasks to a GPU the query does not run on; each of those then has
/// to be moved, and lands on a GPU that already took its own share. The result is empty when no
/// local GPU was admitted: locality then has no GPU to name, and the task is placed like any
/// other task without a preference. When no admitted set was recorded for the query, `local` is
/// returned whole.
[[nodiscard]] inline std::vector<int> admitted_local_gpus(std::span<int const> local,
                                                          admitted_gpu_set admitted)
{
  std::vector<int> gpus;
  gpus.reserve(local.size());
  std::copy_if(local.begin(), local.end(), std::back_inserter(gpus), [&admitted](int gpu) {
    return admitted.contains(gpu);
  });
  return gpus;
}

}  // namespace sirius::memory
