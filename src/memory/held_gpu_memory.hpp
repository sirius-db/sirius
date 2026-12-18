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

#include "memory/defragmenter_oom_policy.hpp"

#include <cuda/stream>

#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace sirius::memory {

/**
 * @brief Scopes for GPU memory an operator keeps after the task that allocated it has ended
 *
 * A task's reservation is released when the task ends, so memory the task leaves behind (a kept
 * hash table, a join's match flags) would otherwise be charged to that task while it runs and
 * credited to whichever later task happens to free it. These scopes take the memory out of both
 * tasks:
 *
 * @code
 * if (auto hold = held_gpu_memory::try_charge(space, estimate, stream)) {
 *   kept = build_kept_state(stream);   // charged to the lease, not to the running task
 * } else {
 *   kept = build_kept_state(stream);   // refused: charged to the running task, as before
 * }
 * ...
 * {
 *   auto release = held_gpu_memory::uncharged(space, stream);
 *   kept.reset();                      // credited to the total, not to the running task
 * }
 * @endcode
 *
 * Freeing under `uncharged` is right for memory allocated either way, as long as the task that
 * allocated it has ended. `try_charge_exact` is the lease for memory of a known size. Every scope
 * must be destroyed on the thread that created it.
 */
class held_gpu_memory {
 public:
  using adaptor_type = cucascade::memory::reservation_aware_resource_adaptor;
  using scope        = adaptor_type::reservation_override;

  /**
   * @brief Charges allocations on @p stream to a lease of @p bytes until the scope ends
   *
   * Only what @p space's allocator hands out is charged: pass that allocator to calls that would
   * otherwise take the current device resource.
   *
   * The lease is an estimate: allocations beyond it are still made and counted in the total. They
   * come out of the space's free capacity, which the running task's unused reservation counts
   * against, so they can fail where the same allocation charged to the task would not. When the
   * scope ends, the unused part of the lease is released and the memory still allocated stays
   * counted, owned by no reservation. An allocation that fails inside the scope is retried after
   * defragmenting, as one in a task is.
   *
   * @throw std::logic_error if @p space has no GPU reservation-aware allocator
   * @return The scope, or `std::nullopt` when @p bytes is zero or @p space cannot reserve them
   */
  [[nodiscard]] static std::optional<scope> try_charge(cucascade::memory::memory_space& space,
                                                       std::size_t bytes,
                                                       ::cuda::stream_ref stream)
  {
    if (bytes == 0) { return std::nullopt; }
    auto lease = space.make_reservation_or_null(bytes);
    if (!lease) { return std::nullopt; }
    return adaptor_of(space).override_reservation(
      stream,
      std::move(lease),
      std::make_unique<cucascade::memory::ignore_reservation_limit_policy>(),
      std::make_unique<defragmenter_oom_policy>());
  }

  /**
   * @brief Charges allocations on @p stream to a lease of exactly @p bytes until the scope ends
   *
   * For memory whose size is known before it is allocated and that the caller can do without,
   * such as a dynamic filter's Bloom arrays. It differs from `try_charge` in two ways: an
   * allocation that would take the scope past @p bytes throws `rmm::out_of_memory`, and a failed
   * allocation is not retried after defragmenting. Size the lease as the sum of the allocator's
   * aligned charge for each allocation.
   *
   * @throw std::logic_error if @p space has no GPU reservation-aware allocator
   * @return The scope, or `std::nullopt` when @p bytes is zero or @p space cannot reserve them
   */
  [[nodiscard]] static std::optional<scope> try_charge_exact(cucascade::memory::memory_space& space,
                                                             std::size_t bytes,
                                                             ::cuda::stream_ref stream)
  {
    if (bytes == 0) { return std::nullopt; }
    auto lease = space.make_reservation_or_null(bytes);
    if (!lease) { return std::nullopt; }
    return adaptor_of(space).override_reservation(
      stream,
      std::move(lease),
      std::make_unique<cucascade::memory::fail_reservation_limit_policy>());
  }

  /**
   * @brief Charges allocations and frees on @p stream to no reservation until the scope ends
   *
   * @throw std::logic_error if @p space has no GPU reservation-aware allocator
   */
  [[nodiscard]] static scope uncharged(cucascade::memory::memory_space& space,
                                       ::cuda::stream_ref stream)
  {
    return adaptor_of(space).override_reservation(stream, nullptr);
  }

 private:
  [[nodiscard]] static adaptor_type& adaptor_of(cucascade::memory::memory_space& space)
  {
    auto* adaptor = space.get_memory_resource_as<adaptor_type>();
    if (adaptor == nullptr) {
      throw std::logic_error("[held_gpu_memory] space has no GPU reservation-aware allocator");
    }
    return *adaptor;
  }
};

}  // namespace sirius::memory
