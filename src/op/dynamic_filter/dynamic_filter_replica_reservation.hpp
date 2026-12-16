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

#include <rmm/aligned.hpp>

#include <cstddef>

namespace sirius::op::detail {

/**
 * @brief Returns CuCascade's aligned charge for one allocation
 *
 * A lease that spans multiple allocations (`memory::held_gpu_memory::try_charge_exact`) must sum
 * the per-allocation aligned charges: `sum(align_up(b_i)) != align_up(sum(b_i))`.
 */
[[nodiscard]] inline std::size_t tracked_replica_allocation_bytes(
  std::size_t allocation_bytes) noexcept
{
  return allocation_bytes == 0 ? 0
                               : rmm::align_up(allocation_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
}

}  // namespace sirius::op::detail
