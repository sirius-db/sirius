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

#include <chrono>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace sirius::exchange {

/// Where an exchange stream's batches arrive: its EXCHANGE_SOURCE. Called from any thread, possibly
/// under the service's lock (on attach() replay), so a callback must not call into
/// exchange_service.
class inbound {
 public:
  virtual ~inbound() = default;
  /// Batch @p batch of the stream from worker @p from: numbered per sender, from 0 in send order
  /// unless the sender numbered its batches itself.
  virtual void on_batch(worker_t from,
                        std::uint64_t batch,
                        std::shared_ptr<cucascade::data_batch> data) = 0;
  /// Worker @p from will send no more.
  virtual void on_end(worker_t from) = 0;
  /// The exchange failed. A batch callback already selected for delivery may still run
  /// concurrently or afterward. A throw is logged and goes no further, so the other receivers and
  /// the peers are still told; on attach() replay it goes to the caller instead.
  virtual void on_error(std::exception_ptr error) = 0;
  /// The time, from the transport's engine thread, about every transport::options::tick_interval
  /// while attached: for a receiver that gives up at a deadline. A throw fails the stream's query
  /// on every worker, as one from on_batch() or on_end() does.
  virtual void on_tick(std::chrono::steady_clock::time_point /*now*/) {}
};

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
  void close(stream_id stream, worker_t to);

  /// See transport::wait_sent. True once shut down: the transport freed what it held.
  [[nodiscard]] bool wait_sent(distributed_query_id query, std::chrono::milliseconds timeout);

  /// Routes @p stream to @p receiver, replaying what arrived for it before. If a replayed callback
  /// throws, the stream is left detached and the exception goes on.
  /// @throws sirius::invalid_input_exception when the stream already has a receiver.
  void attach(stream_id stream, std::shared_ptr<inbound> receiver);
  /// Stops routing @p stream; later arrivals for it are dropped.
  void detach(stream_id stream);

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

  /// This worker has retired @p query: drops what is kept for it, and what arrives for it from now
  /// on. Queries are numbered when planned, so one run later (a prepared statement) can retire
  /// after higher-numbered ones.
  void forget(distributed_query_id query);
  /// Retires every query from @p first to @p last, as forget() does each: numbers this worker
  /// skipped (a gateway numbers each statement, and not every one runs here), so they never hold
  /// the retired watermark back. Cost does not grow with the range's length.
  void forget_range(distributed_query_id first, distributed_query_id last);
  /// Whether this worker has retired @p query.
  [[nodiscard]] bool has_retired(distributed_query_id query);

 private:
  struct held {
    worker_t from;
    std::uint64_t batch;
    std::shared_ptr<cucascade::data_batch> data;  // null: the end of `from`
  };

  [[nodiscard]] std::shared_ptr<inbound> receiver_of(stream_id stream, held event);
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
  std::map<stream_id, std::shared_ptr<inbound>> _receivers;
  /// TODO(#2376): held batches sit outside any repository, so they cannot spill.
  std::map<stream_id, std::vector<held>> _held;
  std::set<stream_id> _detached;
  std::map<distributed_query_id, std::exception_ptr> _aborted;
  /// What each live query sent to and received from peers; logged when it retires.
  struct traffic {
    std::uint64_t sent_bytes{0};
    std::uint64_t sent_batches{0};
    std::uint64_t received_bytes{0};
    std::uint64_t received_batches{0};
  };
  std::map<distributed_query_id, traffic> _traffic;
  /// Every query from 1 to this one has retired here, and so has each range in _retired_above.
  distributed_query_id _retired{0};
  /// Disjoint, non-adjacent ranges above _retired + 1: first query to last query, both retired.
  std::map<distributed_query_id, distributed_query_id> _retired_above;
  /// The transport's failure, worded for the queries after it.
  std::exception_ptr _error;
  /// shutdown() has begun: nothing that arrives from here on is kept.
  bool _shut_down{false};
  // Last: its engine thread calls back into the members above until it is stopped. Null once
  // shut down. Shared, so that a sender still inside it when shutdown() runs keeps it alive.
  std::shared_ptr<transport> _transport;
};

}  // namespace sirius::exchange
