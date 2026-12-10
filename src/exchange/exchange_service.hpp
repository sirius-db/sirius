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

#include "exchange/stream_registry.hpp"
#include "exchange/transport.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace sirius::exchange {

/**
 * @brief One process's end of every exchange: a transport, and the streams' receivers.
 *
 * EXCHANGE_SINKs send through it; each EXCHANGE_SOURCE attaches to its stream id. A peer may send
 * before this process has planned the query, so what arrives for a stream not yet attached is held
 * and replayed on attach. A transport error reaches every attached receiver, and any attached
 * later. An aborted query's error reaches its streams' receivers, attached now or later, on
 * every worker, and its later arrivals are dropped.
 */
class exchange_service {
 public:
  /// @param opts Its on_tick, if set, still runs, before the receivers are told the time.
  exchange_service(fabric& fabric,
                   frame_ring& send,
                   frame_ring& recv,
                   cucascade::memory::memory_space& gpu,
                   cucascade::memory::memory_space* host,
                   transport::options opts);
  exchange_service(fabric& fabric,
                   frame_ring& send,
                   frame_ring& recv,
                   cucascade::memory::memory_space& gpu,
                   cucascade::memory::memory_space* host)
    : exchange_service(fabric, send, recv, gpu, host, transport::options{})
  {
  }

  [[nodiscard]] worker_t worker() const noexcept { return _worker; }
  [[nodiscard]] worker_t world_size() const noexcept { return _world_size; }

  /// See transport::send for @p number.
  /// @throws the exchange's error once it has failed, or the query's once it was aborted.
  void send(stream_id stream,
            worker_t to,
            std::shared_ptr<cucascade::data_batch> batch,
            bool wait_for_room                  = true,
            std::optional<std::uint64_t> number = std::nullopt);
  /// @throws the exchange's error once it has failed.
  void close(stream_id stream, worker_t to, input_estimate input = {});

  /// See transport::wait_sent. True once shut down: the transport freed what it held.
  [[nodiscard]] bool wait_sent(distributed_query_id query, std::chrono::milliseconds timeout);

  /// Routes @p stream to @p receiver, replaying what arrived for it before. If a replayed callback
  /// throws, the stream is left detached and the exception goes on.
  /// @throws sirius::invalid_input_exception when @p receiver is null or the stream already has a
  ///         receiver.
  void attach(stream_id stream, std::shared_ptr<inbound> receiver);
  /// Routes @p key to @p receiver in this service's stream registry, using logical stream
  /// addressing (stream_key.hpp). Same replay and conflict rules as attach(stream_id, ...).
  /// @throws sirius::invalid_input_exception when @p receiver is null, @p key has no stream id,
  ///         @p key.receiver is not this worker, or the inbox already has a receiver.
  void attach(inbox_key const& key, std::shared_ptr<inbound> receiver);
  /// Stops routing @p stream; later arrivals for it are dropped.
  void detach(stream_id stream);
  /// Stops routing @p key; later arrivals for it are dropped.
  /// @throws sirius::invalid_input_exception when @p key has no stream id or @p key.receiver is
  ///         not this worker.
  void detach(inbox_key const& key);

  /// This worker's run of @p query failed with @p what: fails its streams here and on every peer,
  /// so no worker waits for the others. Once per query; a query a peer aborted is not re-sent.
  void abort(distributed_query_id query, std::string const& what);
  /// This worker's run of @p query was stopped without a failure (its host ended the query):
  /// fails its streams here only. The peers hear nothing; their own hosts end the query there.
  void stop(distributed_query_id query, std::string const& what);

  /// Stops the transport, joining its engine thread and freeing the batches it and this service
  /// hold, while the memory spaces they live in still exist. Plans may keep the service alive
  /// past that point; their later send() and close() throw.
  void shutdown();

  /// Distributed Sirius legacy retirement for @p query (delegates to stream_registry::retire_range
  /// and transport::forget): drops held/detached/failure state and unattached late arrivals, while
  /// leaving already-attached receivers routed (unlike stream_registry::forget()'s terminal drop).
  /// Callers must finish sending and call close() and wait_sent() for @p query's streams before
  /// calling forget(), because transport::forget() clears sender numbering needed to emit EOS.
  /// Queries are numbered when planned, so one run later (a prepared statement) can retire after
  /// higher-numbered ones.
  void forget(distributed_query_id query);
  /// Retires every query from @p first to @p last, as forget() does each: numbers this worker
  /// skipped (a gateway numbers each statement, and not every one runs here), so they never hold
  /// the retired watermark back. Cost does not grow with the range's length.
  void forget_range(distributed_query_id first, distributed_query_id last);
  /// Whether this worker has retired @p query.
  [[nodiscard]] bool has_retired(distributed_query_id query);

 private:
  /// Tells every attached receiver the time. Finding them allocates nothing.
  void tick_receivers(std::chrono::steady_clock::time_point now);
  void throw_if_failed();
  /// The transport, held for the length of a call into it; null once shut down.
  [[nodiscard]] std::shared_ptr<transport> running_transport();
  /// Fails @p query's receivers with @p error. @return false if it had already ended.
  bool end_query(distributed_query_id query, std::exception_ptr error);
  [[nodiscard]] bool retired(distributed_query_id query) const;

  worker_t _worker;
  worker_t _world_size;
  std::mutex _mutex;
  /// What each live query sent to and received from peers; logged when it retires.
  struct traffic {
    std::uint64_t sent_bytes{0};
    std::uint64_t sent_batches{0};
    std::uint64_t received_bytes{0};
    std::uint64_t received_batches{0};
  };
  std::map<distributed_query_id, traffic> _traffic;
  stream_registry _registry;
  // Last: its engine thread calls back into the members above until it is stopped. Null once
  // shut down. Shared, so that a sender still inside it when shutdown() runs keeps it alive.
  std::shared_ptr<transport> _transport;
};

}  // namespace sirius::exchange
