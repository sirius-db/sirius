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

#include "exchange/fabric.hpp"
#include "op/dynamic_filter/cross_worker_filter_merge.hpp"
#include "op/dynamic_filter/dynamic_filter_publish_plan.hpp"

#include <chrono>
#include <cstddef>
#include <memory>

namespace cucascade::memory {
class memory_space;
}

namespace sirius::exchange {
class exchange_service;
}

namespace sirius::op {

/**
 * @brief Merges a join's Blooms across the workers of an exchange, one all-gather per admitted key.
 *
 * After an exchange a worker's build holds only its share of the keys. Each worker builds a Bloom
 * of one size per key (see merged_bloom_policy()), all-gathers it with a header (key rep, family,
 * scale, size), and ORs the others into its own. A key whose filters cannot all be merged
 * publishes nothing: a worker sent none, a header differs, or a worker missed the timeout.
 */
class bloom_all_gather_merge final : public cross_worker_filter_merge {
 public:
  /// Shorter than all_gather's default: a late worker should cost the filter, not stall the build.
  static constexpr std::chrono::milliseconds default_timeout{std::chrono::minutes{2}};

  /**
   * @param first_stream Admitted key k merges on stream first_stream + k, the same on every worker.
   * @param key_count The join's admitted keys.
   * @param gpu Where this worker's contribution and the gathered filters are allocated.
   * @param timeout A worker that has not sent its filter by then is given up on.
   */
  bloom_all_gather_merge(std::shared_ptr<exchange::exchange_service> service,
                         exchange::stream_id first_stream,
                         std::size_t key_count,
                         cucascade::memory::memory_space& gpu,
                         std::chrono::milliseconds timeout = default_timeout);

  void merge(std::span<std::shared_ptr<sirius_dynamic_filter>> membership,
             ::cuda::stream_ref stream) override;
  void leave() noexcept override;

 private:
  /// Takes this worker's part, with nothing, in the merges of admitted keys [first, count).
  void leave_merges(std::size_t first, std::size_t count) noexcept;

  std::shared_ptr<exchange::exchange_service> _service;
  exchange::stream_id _first_stream;
  std::size_t _key_count;
  cucascade::memory::memory_space* _gpu;
  std::chrono::milliseconds _timeout;
};

/**
 * @brief @p policy, changed so that every worker's filters merge: Blooms only, each sized for
 * @p bloom_keys keys whatever this worker's build, no zone maps, and no skipping an empty build or
 * drained targets, since the other workers wait on this worker's part.
 *
 * max_bloom_bytes_per_gpu does not cut the size: the merged Bloom holds every worker's keys, and
 * Q05 at SF3000 on 2 GPUs, cut to 256 MiB, got ~1.5 bits per key, filtered almost nothing and ran
 * 3.5x slower. The planner bounds it (planner::merged_bloom_keys()) until the streaming OR (#2375).
 */
[[nodiscard]] dynamic_filter_publication_policy merged_bloom_policy(
  dynamic_filter_publication_policy policy, std::size_t bloom_keys) noexcept;

}  // namespace sirius::op
