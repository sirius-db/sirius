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

#include "exchange/exchange_service.hpp"

#include "log/logging.hpp"
#include "sirius/exception.hpp"

#include <cucascade/data/data_batch.hpp>

#include <algorithm>
#include <chrono>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sirius::exchange {
namespace {

std::string what_of(std::exception_ptr const& error)
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& e) {
    return e.what();
  } catch (...) {
    return "unknown error";
  }
}

std::uint64_t bytes_of(cucascade::data_batch& batch)
{
  return batch.to_read_only().get_data()->get_size_in_bytes();
}

/// Tells @p receiver of @p error. One that throws does not keep the error from the receivers
/// after it, or from the peers.
void notify_error(inbound& receiver, stream_id stream, std::exception_ptr const& error) noexcept
{
  try {
    receiver.on_error(error);
  } catch (...) {
    // Nor does a warning that cannot be written: wording it allocates.
    auto const thrown = std::current_exception();
    log::log_noexcept([&] {
      SIRIUS_LOG_WARN("exchange: the receiver of stream {} threw when told of an error: {}",
                      stream,
                      what_of(thrown));
    });
  }
}

}  // namespace

exchange_service::exchange_service(fabric& fabric,
                                   frame_ring& send,
                                   frame_ring& recv,
                                   cucascade::memory::memory_space& gpu,
                                   cucascade::memory::memory_space* host,
                                   transport::options opts)
  : _worker{fabric.worker()}, _world_size{fabric.world_size()}
{
  transport::callbacks cb{[this](stream_id stream,
                                 worker_t from,
                                 std::uint64_t batch,
                                 std::shared_ptr<cucascade::data_batch> data) {
                            if (from != _worker && data) {
                              auto const bytes = bytes_of(*data);
                              std::lock_guard lock{_mutex};
                              // A batch that arrives after its query retired would start a
                              // traffic entry that nothing drops.
                              if (!retired(query_of(stream))) {
                                auto& t = _traffic[query_of(stream)];
                                t.received_bytes += bytes;
                                ++t.received_batches;
                              }
                            }
                            if (auto r = receiver_of(stream, {from, batch, data})) {
                              r->on_batch(from, batch, std::move(data));
                            }
                          },
                          [this](stream_id stream, worker_t from) {
                            if (auto r = receiver_of(stream, {from, 0, nullptr})) {
                              r->on_end(from);
                            }
                          },
                          [this](std::exception_ptr error) {
                            std::map<stream_id, std::shared_ptr<inbound>> receivers;
                            {
                              std::lock_guard lock{_mutex};
                              // Fail-stop: nothing reconnects, so later queries say how to recover.
                              _error    = std::make_exception_ptr(sirius::internal_exception(
                                "exchange: the transport to the other workers failed ({}); restart "
                                   "every worker to run distributed queries again",
                                what_of(error)));
                              receivers = _receivers;
                            }
                            for (auto& [stream, r] : receivers) {
                              notify_error(*r, stream, error);
                            }
                          },
                          [this](distributed_query_id query, worker_t from, std::string what) {
                            end_query(
                              query,
                              std::make_exception_ptr(sirius::internal_exception(
                                "exchange: query {} failed on worker {}: {}", query, from, what)));
                          }};
  auto given   = std::move(opts.on_tick);
  opts.on_tick = [this, given = std::move(given)](std::chrono::steady_clock::time_point now) {
    if (given) { given(now); }
    tick_receivers(now);
  };
  auto started = std::make_unique<transport>(fabric, send, recv, gpu, host, std::move(cb), opts);
  // Under the lock: the engine thread may already be in a callback that reads _transport.
  std::lock_guard lock{_mutex};
  _transport = std::move(started);
}

void exchange_service::tick_receivers(std::chrono::steady_clock::time_point now)
{
  // One receiver at a time, found again by its stream id. A copy of them all would allocate on
  // every tick, and an allocation that failed here would fail the transport, and every query
  // with it.
  std::optional<stream_id> told;
  while (true) {
    stream_id stream{};
    std::shared_ptr<inbound> receiver;
    {
      std::lock_guard lock{_mutex};
      auto const next = told ? _receivers.upper_bound(*told) : _receivers.begin();
      if (next == _receivers.end()) { return; }
      stream   = next->first;
      receiver = next->second;
    }
    told = stream;
    // Outside the lock: a receiver that gives up calls its owner.
    try {
      receiver->on_tick(now);
    } catch (...) {
      // As a throw from on_batch() or on_end(): it fails the stream's query, not the transport.
      this->abort(query_of(stream), what_of(std::current_exception()));
    }
  }
}

std::shared_ptr<inbound> exchange_service::receiver_of(stream_id stream, held event)
{
  std::lock_guard lock{_mutex};
  // The engine thread delivers until shutdown() has joined it, after _held was cleared: a batch
  // kept now would outlive the memory space it lives in.
  if (_shut_down) { return nullptr; }
  if (_aborted.contains(query_of(stream))) { return nullptr; }
  if (auto it = _receivers.find(stream); it != _receivers.end()) { return it->second; }
  if (!retired(query_of(stream)) && !_detached.contains(stream)) {
    _held[stream].push_back(std::move(event));
  }
  return nullptr;
}

bool exchange_service::end_query(distributed_query_id query, std::exception_ptr error)
{
  std::vector<std::pair<stream_id, std::shared_ptr<inbound>>> receivers;
  {
    std::lock_guard lock{_mutex};
    if (retired(query) || !_aborted.emplace(query, error).second) { return false; }
    // Senders of this query waiting for room in the transport stop waiting: cleanup waits for them.
    if (_transport) { _transport->cancel(query); }
    for (auto const& [stream, r] : _receivers) {
      if (query_of(stream) == query) { receivers.emplace_back(stream, r); }
    }
    std::erase_if(_held, [query](auto const& h) { return query_of(h.first) == query; });
  }
  for (auto const& [stream, r] : receivers) {
    notify_error(*r, stream, error);
  }
  return true;
}

void exchange_service::abort(distributed_query_id query, std::string const& what)
{
  auto error = std::make_exception_ptr(sirius::internal_exception(
    "exchange: query {} failed on worker {}: {}", query, worker(), what));
  if (!end_query(query, std::move(error))) { return; }
  std::lock_guard lock{_mutex};
  if (_transport) { _transport->abort(query, what); }
}

void exchange_service::stop(distributed_query_id query, std::string const& what)
{
  end_query(query,
            std::make_exception_ptr(sirius::internal_exception(
              "exchange: query {} stopped on worker {}: {}", query, worker(), what)));
}

bool exchange_service::wait_sent(distributed_query_id query, std::chrono::milliseconds timeout)
{
  auto const running = running_transport();
  return !running || running->wait_sent(query, timeout);
}

void exchange_service::shutdown()
{
  std::shared_ptr<transport> stopped;
  {
    std::lock_guard lock{_mutex};
    if (!_error) {
      _error = std::make_exception_ptr(
        sirius::internal_exception("exchange: shut down with the Sirius context"));
    }
    stopped    = std::move(_transport);
    _shut_down = true;
    _held.clear();
    _receivers.clear();
  }
  // Outside the lock: the engine thread calls back into this service until it is joined. A
  // sender still inside the transport wakes, and holds it until it returns.
  if (stopped) { stopped->stop(); }
}

void exchange_service::attach(stream_id stream, std::shared_ptr<inbound> receiver)
{
  // Replayed under the lock, so nothing arriving meanwhile overtakes what was held.
  std::lock_guard lock{_mutex};
  auto const [slot, inserted] = _receivers.emplace(stream, receiver);
  if (!inserted) {
    throw sirius::invalid_input_exception("exchange: stream {} already has a receiver", stream);
  }
  try {
    if (auto it = _held.find(stream); it != _held.end()) {
      for (auto& e : it->second) {
        if (e.data) {
          receiver->on_batch(e.from, e.batch, std::move(e.data));
        } else {
          receiver->on_end(e.from);
        }
      }
      _held.erase(it);
    }
    if (_error) { receiver->on_error(_error); }
    if (auto it = _aborted.find(query_of(stream)); it != _aborted.end()) {
      receiver->on_error(it->second);
    }
  } catch (...) {
    // The caller never got a receiver it could detach: leave the stream as detach() would.
    _receivers.erase(slot);
    _held.erase(stream);
    if (!retired(query_of(stream))) { _detached.insert(stream); }
    throw;
  }
}

void exchange_service::send(stream_id stream,
                            worker_t to,
                            std::shared_ptr<cucascade::data_batch> batch,
                            bool wait_for_room,
                            std::optional<std::uint64_t> number)
{
  auto const bytes = to != _worker && batch ? bytes_of(*batch) : 0;
  std::shared_ptr<transport> running;
  {
    std::lock_guard lock{_mutex};
    if (_error) { std::rethrow_exception(_error); }
    // A peer failed this query: stop producing for it. close() still goes through, since sinks
    // and all-gathers close their streams on the way out.
    if (auto it = _aborted.find(query_of(stream)); it != _aborted.end()) {
      std::rethrow_exception(it->second);
    }
    running = _transport;
  }
  running->send(stream, to, std::move(batch), wait_for_room, number);
  // An abort that arrived meanwhile may have woken this sender without queueing its batch: it
  // fails like one that started after the abort.
  std::lock_guard lock{_mutex};
  if (_error) { std::rethrow_exception(_error); }
  if (auto it = _aborted.find(query_of(stream)); it != _aborted.end()) {
    std::rethrow_exception(it->second);
  }
  // Counted once the send was not refused; not for a query that retired while it waited.
  if (bytes > 0 && !retired(query_of(stream))) {
    auto& t = _traffic[query_of(stream)];
    t.sent_bytes += bytes;
    ++t.sent_batches;
  }
}

void exchange_service::close(stream_id stream, worker_t to)
{
  throw_if_failed();
  if (auto const running = running_transport()) { running->close(stream, to); }
}

std::shared_ptr<transport> exchange_service::running_transport()
{
  std::lock_guard lock{_mutex};
  return _transport;
}

void exchange_service::throw_if_failed()
{
  std::lock_guard lock{_mutex};
  if (_error) { std::rethrow_exception(_error); }
}

void exchange_service::detach(stream_id stream)
{
  std::lock_guard lock{_mutex};
  _receivers.erase(stream);
  _held.erase(stream);
  // Sources go with their plan, which can outlive the query's retirement.
  if (!retired(query_of(stream))) { _detached.insert(stream); }
}

bool exchange_service::has_retired(distributed_query_id query)
{
  std::lock_guard lock{_mutex};
  return retired(query);
}

bool exchange_service::retired(distributed_query_id query) const
{
  // Queries are numbered from 1; streams of query 0 belong to no query and never retire.
  if (query == 0) { return false; }
  if (query <= _retired) { return true; }
  auto const after = _retired_above.upper_bound(query);
  return after != _retired_above.begin() && query <= std::prev(after)->second;
}

void exchange_service::forget(distributed_query_id query) { forget_range(query, query); }

void exchange_service::forget_range(distributed_query_id first, distributed_query_id last)
{
  first = std::max<distributed_query_id>(first, 1);
  if (first > last) { return; }
  std::lock_guard lock{_mutex};
  // Merge [first, last] with the ranges it overlaps or touches, then advance the watermark.
  // Numbers stay below distributed_query_limit, so hi + 1 cannot wrap.
  auto lo = first;
  auto hi = last;
  auto it = _retired_above.upper_bound(lo);
  if (it != _retired_above.begin()) {
    if (auto const before = std::prev(it); before->second + 1 >= lo) {
      lo = before->first;
      hi = std::max(hi, before->second);
      it = _retired_above.erase(before);
    }
  }
  while (it != _retired_above.end() && it->first <= hi + 1) {
    hi = std::max(hi, it->second);
    it = _retired_above.erase(it);
  }
  if (lo <= _retired + 1) {
    _retired = std::max(_retired, hi);
  } else {
    _retired_above.emplace(lo, hi);
  }
  auto const in_range = [first, last](distributed_query_id query) {
    return query >= first && query <= last;
  };
  std::erase_if(_detached, [&](stream_id stream) { return in_range(query_of(stream)); });
  std::erase_if(_held, [&](auto const& h) { return in_range(query_of(h.first)); });
  _aborted.erase(_aborted.lower_bound(first), _aborted.upper_bound(last));
  for (auto t = _traffic.lower_bound(first); t != _traffic.end() && t->first <= last;) {
    SIRIUS_LOG_INFO(
      "exchange: query {} on worker {}: sent {:.3f} GB in {} batches, received {:.3f} GB in {} "
      "batches",
      t->first,
      _worker,
      static_cast<double>(t->second.sent_bytes) / 1e9,
      t->second.sent_batches,
      static_cast<double>(t->second.received_bytes) / 1e9,
      t->second.received_batches);
    t = _traffic.erase(t);
  }
  if (_transport) { _transport->forget(first, last); }
}

}  // namespace sirius::exchange
