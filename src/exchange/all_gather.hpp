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

#include "exchange/transport.hpp"

#include <cuda/stream_ref>

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace cucascade {
class data_batch;
namespace memory {
class memory_space;
}
}  // namespace cucascade

namespace sirius::exchange {

class exchange_service;

/**
 * @brief An all-gather that does not wait: this rank's table goes out when this is made, and the
 * other ranks' are kept as they arrive.
 *
 * Every rank makes one with the same stream id. Meant for small tables, such as sort samples.
 * Destroying it stops the stream on this rank: what arrives afterwards is dropped.
 */
class pending_all_gather {
 public:
  /// No limit on how long the other ranks may take.
  static constexpr std::chrono::milliseconds no_timeout = std::chrono::milliseconds::max();

  /**
   * @param mine This rank's table, on the GPU; null or empty to contribute nothing.
   * @param on_complete Called each time complete() may have turned true, from any thread and
   * possibly before this constructor returns. It must not call into exchange_service.
   * @param timeout How long the other ranks have to send theirs. Once it has passed with a rank
   * missing, the gather is complete() with all_gather()'s timeout error. No thread waits for
   * that: the transport's engine thread watches the clock.
   * @throws the exchange's error; the stream is then left detached.
   */
  pending_all_gather(exchange_service& service,
                     stream_id stream,
                     std::shared_ptr<cucascade::data_batch> mine,
                     std::function<void()> on_complete = {},
                     std::chrono::milliseconds timeout = no_timeout);
  ~pending_all_gather();
  pending_all_gather(pending_all_gather const&)            = delete;
  pending_all_gather& operator=(pending_all_gather const&) = delete;

  /// Every rank's table has arrived, or the gather has failed: tables() will not wait.
  [[nodiscard]] bool complete() const;

  /// Waits for complete(). Never on the transport's engine thread, which delivers the tables.
  /// @return false after @p timeout.
  [[nodiscard]] bool wait(std::chrono::milliseconds timeout) const;

  /// Ranks that have sent all they will.
  [[nodiscard]] std::size_t arrived() const;

  /**
   * @brief One entry per rank, in rank order, on the GPU; null for a rank that contributed nothing.
   *
   * The tables stay held, so a caller that fails afterwards can ask again. Tables copied back
   * from host are ordered on @p cuda_stream.
   *
   * @param gpu Where tables that landed elsewhere are brought before they are returned.
   * @throws the exchange's error, or sirius::internal_exception before complete().
   */
  [[nodiscard]] std::vector<std::shared_ptr<cucascade::data_batch>> tables(
    cucascade::memory::memory_space& gpu, ::cuda::stream_ref cuda_stream) const;

 private:
  struct collector;

  exchange_service* _service;
  stream_id _stream;
  std::shared_ptr<collector> _collector;
};

/**
 * @brief Every rank contributes one small table on @p stream; each gets all of them.
 *
 * Blocks until every rank's table has arrived, so every rank must call it with the same stream
 * id. Meant for small tables, such as filters. Never call it on the transport's engine thread
 * (e.g. from an inbound callback or a finalize it triggers): that thread delivers the tables this
 * waits for. A pipeline task uses pending_all_gather instead, so that no worker thread waits.
 * Tables copied back from host are ordered on @p cuda_stream.
 *
 * @param mine This rank's table, on the GPU; null or empty to contribute nothing.
 * @param gpu Where tables that landed elsewhere are brought before they are returned.
 * @return One entry per rank, in rank order, on the GPU; null for a rank that contributed nothing.
 * @throws the exchange's error, or sirius::internal_exception after @p timeout.
 */
[[nodiscard]] std::vector<std::shared_ptr<cucascade::data_batch>> all_gather(
  exchange_service& service,
  stream_id stream,
  std::shared_ptr<cucascade::data_batch> mine,
  cucascade::memory::memory_space& gpu,
  ::cuda::stream_ref cuda_stream,
  std::chrono::milliseconds timeout = std::chrono::minutes{10});

/**
 * @brief Takes part in @p stream's all-gather with nothing, without waiting for the other ranks.
 *
 * Every rank gets this rank's end; what they send here is dropped. For a rank that would ignore the
 * gathered tables, so that it never waits on a peer that may be waiting on it.
 */
void leave_all_gather(exchange_service& service, stream_id stream);

}  // namespace sirius::exchange
