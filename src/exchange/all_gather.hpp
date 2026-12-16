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
#include <exception>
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
 * @brief An all-gather that does not wait: this worker's table goes out when this is made, and the
 * other workers' are kept as they arrive.
 *
 * Every worker makes one with the same stream id. Meant for small tables, such as sort samples;
 * this worker's is queued without waiting for room under transport::options::max_queued_bytes.
 * Destroying it stops the stream on this worker: what arrives afterwards is dropped.
 */
class pending_all_gather {
 public:
  /// No limit on how long the other workers may take.
  static constexpr std::chrono::milliseconds no_timeout = std::chrono::milliseconds::max();

  /**
   * @param mine This worker's table, on the GPU; null or empty to contribute nothing.
   * @param on_complete Called each time complete() may have turned true, from any thread and
   * possibly before this constructor returns. It must not call into exchange_service.
   * @param timeout How long every worker's table and end have to arrive here, counted from this
   * constructor. Once it has passed with a worker missing, the gather is complete() with
   * all_gather()'s timeout error, and a worker that ends later does not make it good. No thread
   * waits for that: the transport's engine thread watches the clock.
   * @param input Sizes represented by this contribution, delivered even with an empty table.
   * @throws the exchange's error; the stream is then left detached.
   */
  pending_all_gather(exchange_service& service,
                     stream_id stream,
                     std::shared_ptr<cucascade::data_batch> mine,
                     std::function<void()> on_complete = {},
                     std::chrono::milliseconds timeout = no_timeout,
                     input_estimate input              = {});
  ~pending_all_gather();
  pending_all_gather(pending_all_gather const&)            = delete;
  pending_all_gather& operator=(pending_all_gather const&) = delete;

  /// Every worker's table has arrived, or the gather has failed: tables() will not wait.
  [[nodiscard]] bool complete() const;

  /// Waits for complete(). Never on the transport's engine thread, which delivers the tables.
  /// @return false after @p timeout.
  [[nodiscard]] bool wait(std::chrono::milliseconds timeout) const;

  /// Workers that have sent all they will.
  [[nodiscard]] std::size_t arrived() const;

  /// What made the gather fail; null while it has not.
  [[nodiscard]] std::exception_ptr error() const;

  /// Input estimates contributed with each sender's end marker, in worker order.
  [[nodiscard]] std::vector<input_estimate> input_estimates() const;

  /// The tables kept so far.
  struct held_tables {
    /// Workers whose table is here.
    std::size_t tables = 0;
    std::size_t bytes  = 0;
    /// Bytes of the tables that landed off the GPU, which tables() copies to it.
    std::size_t off_gpu_bytes = 0;
    /// Rows, of the tables whose representation records them.
    std::size_t rows = 0;
  };
  [[nodiscard]] held_tables held() const;

  /**
   * @brief One entry per worker, in worker order, on the GPU; null for a worker that contributed
   * nothing.
   *
   * The tables stay held, so a caller that fails afterwards can ask again. A table that landed
   * on host is returned as a copy on the GPU that only the caller owns. The copy is written, and
   * later freed, on a stream of the converter's, not on @p cuda_stream. It is whole when this
   * returns. A caller that reads it on another stream lets that stream drain before it lets the
   * copy go, on a failure too.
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
 * @brief Every worker contributes one small table on @p stream; each gets all of them.
 *
 * Blocks until every worker's table has arrived, so every worker must call it with the same stream
 * id. Meant for small tables, such as filters; they are queued without waiting for room under
 * transport::options::max_queued_bytes. Never call it on the transport's engine thread (e.g. from
 * an inbound callback or a finalize it triggers): that thread delivers the tables this waits for.
 * A new collective in a pipeline task uses pending_all_gather instead, so that no GPU worker
 * thread waits. One pipeline task still waits here: a distributed hash join's Bloom merge
 * (bloom_all_gather_merge), entered when the join's build side publishes its filter (#2375).
 * Tables copied back from host are the caller's, as pending_all_gather::tables() describes.
 *
 * @param mine This worker's table, on the GPU; null or empty to contribute nothing.
 * @param gpu Where tables that landed elsewhere are brought before they are returned.
 * @return One entry per worker, in worker order, on the GPU; null for a worker that contributed
 * nothing.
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
 * @brief Takes part in @p stream's all-gather with nothing, without waiting for the other workers.
 *
 * Every worker gets this worker's end; what they send here is dropped. For a worker that would
 * ignore the gathered tables, so that it never waits on a peer that may be waiting on it.
 */
void leave_all_gather(exchange_service& service, stream_id stream);

}  // namespace sirius::exchange
