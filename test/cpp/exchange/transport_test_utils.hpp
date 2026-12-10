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

#include "exchange/exchange_test_utils.hpp"
#include "exchange/transport.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

/// What exchange tests send through a transport, and the checks on what arrived. Batches are
/// derived from (sender, receiver, stream, index), so a worker can check what it received from a
/// peer in another process.
namespace sirius::test::exchange_utils {

using sirius::exchange::stream_id;
using sirius::exchange::transport;
using sirius::exchange::worker_t;

/// What one worker received.
struct received {
  std::mutex mutex;
  std::condition_variable changed;
  std::map<std::pair<worker_t, stream_id>, std::vector<table_digest>> batches;
  std::set<std::pair<worker_t, stream_id>> ended;
  std::exception_ptr error;

  template <typename Predicate>
  bool wait_for(Predicate done, std::chrono::seconds limit = std::chrono::seconds{60})
  {
    std::unique_lock lock{mutex};
    return changed.wait_for(lock, limit, [&] { return done(); });
  }
};

/// Callbacks that record into @p got.
inline transport::callbacks recording(received& got)
{
  auto* g = &got;
  return {[g](stream_id stream,
              worker_t from,
              std::uint64_t /*batch*/,
              std::shared_ptr<cucascade::data_batch> batch) {
            auto d = digest(batch);
            std::lock_guard lock{g->mutex};
            g->batches[{from, stream}].push_back(std::move(d));
            g->changed.notify_all();
          },
          [g](stream_id stream, worker_t from, sirius::exchange::input_estimate) {
            std::lock_guard lock{g->mutex};
            REQUIRE(g->ended.insert({from, stream}).second);
            g->changed.notify_all();
          },
          [g](std::exception_ptr error) {
            std::lock_guard lock{g->mutex};
            g->error = error;
            g->changed.notify_all();
          },
          [g](std::uint64_t, worker_t, std::string what) {
            std::lock_guard lock{g->mutex};
            g->error = std::make_exception_ptr(std::runtime_error(what));
            g->changed.notify_all();
          }};
}

/// Batch @p i from @p from to @p to on @p stream. Its first key encodes all four, so a batch on
/// the wrong stream, or from or to the wrong worker, matches nothing expected there.
inline std::shared_ptr<cucascade::data_batch> exchange_batch(
  worker_t from, worker_t to, stream_id stream, int i, std::size_t rows)
{
  REQUIRE(stream < (stream_id{1} << 32));
  REQUIRE((from < 1024 && to < 1024 && i >= 0 && i < 1024));
  auto const tag = ((stream * 1024 + from) * 1024 + to) * 1024 + static_cast<stream_id>(i);
  return gpu_batch(sample_table(rows + 97 * (from + to + static_cast<worker_t>(i)),
                                static_cast<std::int64_t>(tag)));
}

/// Sends @p per_stream batches of about @p rows rows on each stream from @p t to every worker,
/// itself included, then closes every stream.
inline void send_all(transport& t,
                     std::vector<stream_id> const& streams,
                     int per_stream,
                     std::size_t rows)
{
  for (worker_t to = 0; to < t.world_size(); ++to) {
    for (auto const stream : streams) {
      for (int i = 0; i < per_stream; ++i) {
        t.send(stream, to, exchange_batch(t.worker(), to, stream, i, rows));
      }
    }
  }
  for (worker_t to = 0; to < t.world_size(); ++to) {
    for (auto const stream : streams) {
      t.close(stream, to);
    }
  }
}

/// Waits until worker @p to has every end, then checks it received exactly what send_all() sent it,
/// on the stream and from the sender it was sent on and from.
inline void check_all(received& got,
                      worker_t to,
                      worker_t world,
                      std::vector<stream_id> const& streams,
                      int per_stream,
                      std::size_t rows)
{
  REQUIRE(got.wait_for([&] {
    if (got.error) { return true; }
    for (worker_t from = 0; from < world; ++from) {
      for (auto const stream : streams) {
        if (!got.ended.contains({from, stream})) { return false; }
      }
    }
    return true;
  }));
  std::lock_guard lock{got.mutex};
  REQUIRE_FALSE(got.error);
  auto const by_hashes = [](table_digest const& a, table_digest const& b) {
    return a.row_hashes < b.row_hashes;
  };
  for (worker_t from = 0; from < world; ++from) {
    for (auto const stream : streams) {
      std::vector<table_digest> want;
      for (int i = 0; i < per_stream; ++i) {
        want.push_back(digest(exchange_batch(from, to, stream, i, rows)));
      }
      std::sort(want.begin(), want.end(), by_hashes);
      auto have = got.batches[{from, stream}];
      std::sort(have.begin(), have.end(), by_hashes);
      CHECK(have == want);
    }
  }
  // A batch under any other (sender, stream) arrived misrouted. Ends are not checked this way: a
  // peer's next stream (a barrier) may already have ended here.
  for (auto const& entry : got.batches) {
    auto const [from, stream] = entry.first;
    CHECK(from < world);
    CHECK(std::find(streams.begin(), streams.end(), stream) != streams.end());
  }
}

}  // namespace sirius::test::exchange_utils
