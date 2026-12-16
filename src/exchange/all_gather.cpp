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

#include "exchange/all_gather.hpp"

#include "compression/simpatico_compressed_representation.hpp"
#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "data/spill_io_stats.hpp"
#include "exchange/exchange_service.hpp"
#include "sirius/exception.hpp"

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <set>
#include <utility>

namespace sirius::exchange {

/// Collects one table and an end from every worker.
struct pending_all_gather::collector : inbound {
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<std::shared_ptr<cucascade::data_batch>> tables;
  std::set<worker_t> ended;
  std::vector<input_estimate> estimates;
  std::exception_ptr error;
  /// Not under mutex: it may come back into the pending_all_gather.
  std::function<void()> const on_complete;
  stream_id const stream;
  std::chrono::milliseconds const timeout;
  /// When the other workers are given up on; none with no_timeout.
  std::optional<std::chrono::steady_clock::time_point> const deadline;

  collector(worker_t world,
            stream_id id,
            std::chrono::milliseconds limit,
            std::function<void()> notify)
    : tables(world),
      estimates(world),
      on_complete(std::move(notify)),
      stream(id),
      timeout(limit),
      deadline(deadline_after(limit))
  {
  }

  [[nodiscard]] static std::optional<std::chrono::steady_clock::time_point> deadline_after(
    std::chrono::milliseconds limit)
  {
    if (limit == no_timeout) { return std::nullopt; }
    return std::chrono::steady_clock::now() + limit;
  }

  /// Under mutex.
  [[nodiscard]] bool complete() const { return error || ended.size() == tables.size(); }

  /// Under mutex. Fails the gather if @p now is past its deadline with a worker missing.
  /// @return whether it failed here.
  bool expire(std::chrono::steady_clock::time_point now)
  {
    if (!deadline || now < *deadline || complete()) { return false; }
    error = std::make_exception_ptr(
      sirius::internal_exception("exchange all-gather on stream {}: {} of {} workers in {} ms",
                                 stream,
                                 ended.size(),
                                 tables.size(),
                                 timeout.count()));
    return true;
  }

  void on_batch(worker_t from,
                std::uint64_t /*batch*/,
                std::shared_ptr<cucascade::data_batch> data) override
  {
    std::lock_guard lock{mutex};
    tables.at(from) = std::move(data);
  }
  void on_end(worker_t from) override { on_end_with_estimate(from, {}); }
  void on_end_with_estimate(worker_t from, input_estimate input) override
  {
    bool done = false;
    {
      std::lock_guard lock{mutex};
      // An end past the deadline is too late, whether or not a tick has seen the deadline pass.
      if (!expire(std::chrono::steady_clock::now()) && ended.insert(from).second) {
        estimates[from] = input;
      }
      done = complete();
      changed.notify_all();
    }
    if (done && on_complete) { on_complete(); }
  }
  void on_error(std::exception_ptr e) override
  {
    {
      std::lock_guard lock{mutex};
      error = std::move(e);
      changed.notify_all();
    }
    if (on_complete) { on_complete(); }
  }
  void on_tick(std::chrono::steady_clock::time_point now) override
  {
    {
      std::lock_guard lock{mutex};
      if (!expire(now)) { return; }
      changed.notify_all();
    }
    if (on_complete) { on_complete(); }
  }
};

pending_all_gather::pending_all_gather(exchange_service& service,
                                       stream_id stream,
                                       std::shared_ptr<cucascade::data_batch> mine,
                                       std::function<void()> on_complete,
                                       std::chrono::milliseconds timeout,
                                       input_estimate input)
  : _service(&service),
    _stream(stream),
    _collector(
      std::make_shared<collector>(service.world_size(), stream, timeout, std::move(on_complete)))
{
  service.attach(stream, _collector);
  try {
    bool const contributes = mine && get_cudf_table_view(*mine).num_rows() > 0;
    // Not waiting for room in the send queue: the exchange sinks' smaller batches take the room as
    // it appears, and a join's filter can wait there until the scan it is for has sent everything.
    for (worker_t r = 0; r < service.world_size(); ++r) {
      if (contributes) { service.send(stream, r, mine, /*wait_for_room=*/false); }
      service.close(stream, r, input);
    }
  } catch (...) {
    service.detach(stream);
    throw;
  }
}

pending_all_gather::~pending_all_gather() { _service->detach(_stream); }

bool pending_all_gather::complete() const
{
  std::lock_guard lock{_collector->mutex};
  return _collector->complete();
}

bool pending_all_gather::wait(std::chrono::milliseconds timeout) const
{
  std::unique_lock lock{_collector->mutex};
  return _collector->changed.wait_for(lock, timeout, [&] { return _collector->complete(); });
}

std::size_t pending_all_gather::arrived() const
{
  std::lock_guard lock{_collector->mutex};
  return _collector->ended.size();
}

std::exception_ptr pending_all_gather::error() const
{
  std::lock_guard lock{_collector->mutex};
  return _collector->error;
}

std::vector<input_estimate> pending_all_gather::input_estimates() const
{
  std::lock_guard lock{_collector->mutex};
  return _collector->estimates;
}

pending_all_gather::held_tables pending_all_gather::held() const
{
  std::vector<std::shared_ptr<cucascade::data_batch>> tables;
  {
    std::lock_guard lock{_collector->mutex};
    tables = _collector->tables;
  }
  held_tables held;
  for (auto const& table : tables) {
    if (!table) { continue; }
    auto const ro   = table->to_read_only();
    auto const size = ro.get_data()->get_size_in_bytes();
    ++held.tables;
    held.bytes += size;
    if (ro.get_current_tier() != cucascade::memory::Tier::GPU) { held.off_gpu_bytes += size; }
    held.rows += representation_num_rows(ro.get_data()).value_or(0);
  }
  return held;
}

std::vector<std::shared_ptr<cucascade::data_batch>> pending_all_gather::tables(
  cucascade::memory::memory_space& gpu, ::cuda::stream_ref cuda_stream) const
{
  std::vector<std::shared_ptr<cucascade::data_batch>> tables;
  {
    std::lock_guard lock{_collector->mutex};
    if (_collector->error) { std::rethrow_exception(_collector->error); }
    if (!_collector->complete()) {
      throw sirius::internal_exception("exchange all-gather on stream {}: {} of {} workers so far",
                                       _stream,
                                       _collector->ended.size(),
                                       _collector->tables.size());
    }
    tables = _collector->tables;
  }

  // A table that landed on host is copied back to the GPU, on a stream of the converter's: see
  // the header for what that asks of the caller.
  for (auto& table : tables) {
    if (!table) { continue; }
    auto ro = table->to_read_only();
    if (ro.get_current_tier() == cucascade::memory::Tier::GPU) { continue; }
    auto const source_tier  = ro.get_current_tier();
    auto const stored_bytes = ro.get_data()->get_size_in_bytes();
    auto const compressed   = is_simpatico_compressed_representation(ro.get_data());
    auto const started      = std::chrono::steady_clock::now();
    auto const id           = sirius::get_next_batch_id();
    auto copy               = ro.clone_to<cucascade::gpu_table_representation>(
      sirius::converter_registry::get(), id, &gpu, cuda_stream);
    // A read from host or disk like the one in lock_and_prepare_batch, counted per copy made.
    spill::io_stats::get().record_reload(source_tier,
                                         stored_bytes,
                                         copy->to_read_only().get_data()->get_size_in_bytes(),
                                         spill::micros_since(started),
                                         compressed);
    table = std::move(copy);
  }
  return tables;
}

std::vector<std::shared_ptr<cucascade::data_batch>> all_gather(
  exchange_service& service,
  stream_id stream,
  std::shared_ptr<cucascade::data_batch> mine,
  cucascade::memory::memory_space& gpu,
  ::cuda::stream_ref cuda_stream,
  std::chrono::milliseconds timeout)
{
  pending_all_gather const pending(service, stream, std::move(mine));
  if (!pending.wait(timeout)) {
    throw sirius::internal_exception("exchange all-gather on stream {}: {} of {} workers in {} ms",
                                     stream,
                                     pending.arrived(),
                                     service.world_size(),
                                     timeout.count());
  }
  return pending.tables(gpu, cuda_stream);
}

void leave_all_gather(exchange_service& service, stream_id stream)
{
  service.detach(stream);
  for (worker_t r = 0; r < service.world_size(); ++r) {
    service.close(stream, r);
  }
}

}  // namespace sirius::exchange
