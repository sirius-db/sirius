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

// The exchange transport's protocol, with every worker in one process over a loopback fabric:
// credits, landing, end of stream, notifications in any order, and failure.

#include "catch.hpp"
#include "exchange/batch_io.hpp"
#include "exchange/exchange_runtime.hpp"
#include "exchange/loopback_fabric.hpp"
#include "exchange/messages.hpp"
#include "exchange/protocol.hpp"
#include "exchange/stream_progress.hpp"
#include "exchange/stream_schema.hpp"
#include "exchange/transport_test_utils.hpp"
#include "sirius/exception.hpp"
#include "utils/stream_gate.hpp"

#include <cudf/copying.hpp>

#include <rmm/cuda_stream.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace sirius::test::exchange_utils;

/// World-size workers, each with its rings, fabric and transport.
struct cluster {
  struct worker_state {
    std::unique_ptr<frame_ring> send;
    std::unique_ptr<frame_ring> recv;
    std::unique_ptr<fabric> fab;
    std::unique_ptr<received> got = std::make_unique<received>();
    std::unique_ptr<transport> t;
  };
  loopback_hub hub;
  std::vector<worker_state> workers;

  cluster(worker_t world, std::uint32_t send_frames, std::uint32_t recv_frames)
    : cluster(world, send_frames, recv_frames, loopback_hub::options{}, env().host)
  {
  }

  cluster(worker_t world,
          std::uint32_t send_frames,
          std::uint32_t recv_frames,
          loopback_hub::options opts,
          cucascade::memory::memory_space* host,
          transport::options transport_opts = {})
    : hub(world, opts), workers(world)
  {
    for (worker_t r = 0; r < world; ++r) {
      auto& s = workers[r];
      s.send  = std::make_unique<frame_ring>(send_frames, 64 * KiB);
      s.recv  = std::make_unique<frame_ring>(recv_frames, 64 * KiB);
      s.fab   = hub.attach(r, *s.send, *s.recv);
      s.t     = std::make_unique<transport>(
        *s.fab, *s.send, *s.recv, *env().gpu, host, recording(*s.got), transport_opts);
    }
  }

  ~cluster()
  {
    // Transports stop before the fabrics and rings they use.
    for (auto& s : workers) {
      s.t.reset();
    }
  }
};

/// Worker 0's transport in a world of @p world workers, and worker @p forger as a bare fabric
/// endpoint that notifies worker 0 what it likes.
struct forged_peer {
  loopback_hub hub;
  frame_ring send{4, 64 * KiB};
  frame_ring recv{4, 64 * KiB};
  frame_ring peer_send{4, 64 * KiB};
  frame_ring peer_recv{4, 64 * KiB};
  std::unique_ptr<fabric> fab;
  std::unique_ptr<fabric> peer;
  received got;
  std::unique_ptr<transport> t;

  explicit forged_peer(transport::options opts = {}, worker_t world = 2, worker_t forger = 1)
    : hub(world),
      fab(hub.attach(0, send, recv)),
      peer(hub.attach(forger, peer_send, peer_recv)),
      t(std::make_unique<transport>(*fab, send, recv, *env().gpu, env().host, recording(got), opts))
  {
  }
  ~forged_peer() { t.reset(); }

  void forge(sirius::exchange::frame_message const& m)
  {
    using namespace sirius::exchange;
    auto const bytes =
      m.header.empty() ? m.k * 64 * KiB + m.bytes : decode_header(m.header).stream_bytes;
    auto header = m.header.empty() ? std::vector<std::uint8_t>{}
                                   : encode_compact_header(decode_header(m.header));
    peer->notify(0,
                 protocol::encode(protocol::frame{stream_key_of(m.stream, peer->worker(), 0),
                                                  m.batch,
                                                  m.k,
                                                  m.recv_frame,
                                                  m.bytes,
                                                  m.frames,
                                                  bytes,
                                                  {peer->world_size(), {}},
                                                  {},
                                                  std::move(header)}));
  }
  void forge(sirius::exchange::end_message const& m)
  {
    using namespace sirius::exchange;
    peer->notify(
      0,
      protocol::encode(protocol::end{
        stream_key_of(m.stream, peer->worker(), 0), m.batches, {peer->world_size(), {}}, m.input}));
  }
  void forge(sirius::exchange::protocol::notification const& m)
  {
    peer->notify(0, sirius::exchange::protocol::encode(m));
  }

  /// Waits for worker 0 to fail, and checks its error says @p why.
  void fails_with(std::string const& why)
  {
    REQUIRE(got.wait_for([&] { return got.error != nullptr; }, std::chrono::seconds{30}));
    CHECK_THROWS_WITH(std::rethrow_exception(got.error), Catch::Matchers::ContainsSubstring(why));
  }
};

/// The encoded header of a batch of about 1.2 MB: its frame 0 alone does not complete it, so a
/// receiver keeps it landing.
std::vector<std::uint8_t> many_frame_header()
{
  rmm::cuda_stream stream;
  auto const out = sirius::exchange::outgoing_batch::make(gpu_batch(sample_table(30'000)),
                                                          ::cuda::stream_ref{stream.value()});
  REQUIRE(out.has_value());
  REQUIRE(out->stream_bytes() > 64 * KiB);
  return sirius::exchange::encode_header(out->header());
}

/// Every worker sends to every worker, itself included; checks what each received.
void all_to_all(cluster& c, std::vector<stream_id> const& streams, int per_stream, std::size_t rows)
{
  for (auto& r : c.workers) {
    send_all(*r.t, streams, per_stream, rows);
  }
  auto const world = static_cast<worker_t>(c.workers.size());
  for (worker_t to = 0; to < world; ++to) {
    check_all(*c.workers[to].got, to, world, streams, per_stream, rows);
  }
}

}  // namespace

TEST_CASE("every worker sends to every worker, then the same streams again once they ended",
          "[exchange][transport]")
{
  // The same ids carry a second round only if both ends forgot the first: its end and its counts.
  cluster c(3, /*send_frames=*/4, /*recv_frames=*/8);
  all_to_all(c, {7, 9}, 2, 5'000);
  for (auto& r : c.workers) {
    std::lock_guard lock{r.got->mutex};
    r.got->batches.clear();
    r.got->ended.clear();
  }
  all_to_all(c, {7, 9}, 2, 5'000);
}

TEST_CASE("a sender's own batch numbers reach the receiver, and its end still counts batches",
          "[exchange][transport]")
{
  // What an ordered gather sends: numbers that are neither dense nor in send order.
  struct numbered {
    std::mutex mutex;
    std::condition_variable changed;
    std::map<std::pair<worker_t, std::uint64_t>, table_digest> batches;
    std::set<worker_t> ended;
    std::exception_ptr error;
  };
  loopback_hub hub{2, {.shuffle = true, .deliver_every = 3}};
  std::vector<std::unique_ptr<frame_ring>> rings;
  std::vector<std::unique_ptr<fabric>> fabrics;
  std::vector<std::unique_ptr<numbered>> got;
  std::vector<std::unique_ptr<transport>> transports;
  for (worker_t r = 0; r < 2; ++r) {
    auto& send = *rings.emplace_back(std::make_unique<frame_ring>(4, 64 * KiB));
    auto& recv = *rings.emplace_back(std::make_unique<frame_ring>(4, 64 * KiB));
    fabrics.push_back(hub.attach(r, send, recv));
    auto* g = got.emplace_back(std::make_unique<numbered>()).get();
    transports.push_back(std::make_unique<transport>(
      *fabrics.back(),
      send,
      recv,
      *env().gpu,
      env().host,
      transport::callbacks{
        [g](
          stream_id, worker_t from, std::uint64_t batch, std::shared_ptr<cucascade::data_batch> b) {
          auto d = digest(b);
          std::lock_guard lock{g->mutex};
          if (!g->batches.emplace(std::make_pair(from, batch), std::move(d)).second) {
            g->error = std::make_exception_ptr(std::runtime_error("a batch number came twice"));
          }
          g->changed.notify_all();
        },
        [g](stream_id, worker_t from, sirius::exchange::input_estimate) {
          std::lock_guard lock{g->mutex};
          g->ended.insert(from);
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
        }}));
  }
  stream_id const stream = 3;
  std::vector<std::uint64_t> const numbers{
    (std::uint64_t{3} << 32) | 1, 7, 0, std::uint64_t{1} << 32};
  // Worker 1 sends to worker 0 and to itself; about 400 KB a batch, several frames each.
  for (worker_t to = 0; to < 2; ++to) {
    for (std::size_t i = 0; i < numbers.size(); ++i) {
      transports[1]->send(stream,
                          to,
                          exchange_batch(1, to, stream, static_cast<int>(i), 10'000),
                          /*wait_for_room=*/true,
                          numbers[i]);
    }
    auto extra = exchange_batch(1, to, stream, 4, 10'000);
    CHECK_THROWS_WITH(transports[1]->send(stream, to, extra, true, numbers[1]),
                      Catch::Matchers::ContainsSubstring("Duplicate batch position 7"));
    CHECK_THROWS_WITH(transports[1]->send(stream, to, extra),
                      Catch::Matchers::ContainsSubstring("with and without a position"));
  }
  // Empty peer batches are dropped before numbering, even on an already numbered stream.
  auto empty = gpu_batch(sample_table(0));
  CHECK_NOTHROW(transports[1]->send(stream, 0, empty, true, numbers[1]));
  CHECK_NOTHROW(transports[1]->send(stream, 0, empty));
  for (worker_t to = 0; to < 2; ++to) {
    transports[1]->close(stream, to);
    auto& g = *got[to];
    std::unique_lock lock{g.mutex};
    // The end waits for as many batches as were sent, whatever their numbers.
    REQUIRE(g.changed.wait_for(
      lock, std::chrono::seconds{60}, [&] { return g.error || g.ended.contains(1); }));
    REQUIRE_FALSE(g.error);
    REQUIRE(g.batches.size() == numbers.size());
    for (std::size_t i = 0; i < numbers.size(); ++i) {
      INFO("to worker " << to << ", number " << numbers[i]);
      REQUIRE(g.batches.contains({1, numbers[i]}));
      CHECK(g.batches.at({1, numbers[i]}) ==
            digest(exchange_batch(1, to, stream, static_cast<int>(i), 10'000)));
    }
  }
  for (auto& t : transports) {
    t.reset();
  }
}

TEST_CASE("a remote send checks the slice's position before preparation and again before enqueue",
          "[exchange][transport]")
{
  bool const already_sent = GENERATE(true, false);
  CAPTURE(already_sent);
  cluster c(2, 4, 4);
  auto& sender           = *c.workers[0].t;
  stream_id const stream = 3;
  // An unsliced fixed-width batch can claim the position while the slice's writer is gated.
  std::vector<std::unique_ptr<cudf::column>> winning_columns;
  winning_columns.push_back(
    numeric_column<std::int32_t>(cudf::data_type{cudf::type_id::INT32}, {9}));
  auto winner         = gpu_batch(std::make_unique<cudf::table>(std::move(winning_columns)));
  auto const expected = digest(winner);
  if (already_sent) { sender.send(stream, 1, winner, true, 5); }

  // Fixed-width, nonnullable data lets preparation enqueue the copy without a host readback.
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column<std::int32_t>(cudf::data_type{cudf::type_id::INT32}, {1, 2, 3}));
  // Capture the table when its last owner drops. On regression the assertion can report an
  // early release without letting CUDA read freed storage.
  std::unique_ptr<cudf::table> released;
  std::shared_ptr<cudf::table> parent{new cudf::table(std::move(columns)),
                                      [&](cudf::table* table) { released.reset(table); }};
  std::weak_ptr<cudf::table> const owner = parent;
  auto const slice                       = cudf::slice(parent->view(), {1, 3}).front();
  utils::default_stream().sync();
  rmm::cuda_stream writer{rmm::cuda_stream::flags::non_blocking};
  sirius::test::stream_gate gate{writer};
  auto batch = sirius::make_data_batch_from_view(
    slice, std::move(parent), 0, *env().gpu, writer, sirius::telemetry::batch_telemetry_info{});

  std::promise<void> started;
  auto attempt = std::async(std::launch::async, [&, batch = std::move(batch)]() mutable {
    started.set_value();
    sender.send(stream, 1, std::move(batch), true, 5);
  });
  started.get_future().wait();
  auto const status = already_sent ? attempt.wait_for(std::chrono::seconds{5})
                                   : attempt.wait_for(std::chrono::milliseconds{500});
  bool const held   = !owner.expired();
  if (!already_sent) { sender.send(stream, 1, winner, true, 5); }
  gate.open();
  CHECK_THROWS_WITH(attempt.get(),
                    Catch::Matchers::ContainsSubstring("Duplicate batch position 5"));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  CHECK_FALSE(gate.timed_out());
  CHECK(status == (already_sent ? std::future_status::ready : std::future_status::timeout));
  CHECK(held == !already_sent);
  CHECK(owner.expired());
  sender.close(stream, 1);
  auto& got = *c.workers[1].got;
  REQUIRE(got.wait_for([&] { return got.error || got.ended.contains({0, stream}); }));
  std::lock_guard lock{got.mutex};
  REQUIRE_FALSE(got.error);
  CHECK(got.batches[{0, stream}] == std::vector<table_digest>{expected});
}

TEST_CASE("one credit per peer and one send frame still deliver many-frame batches",
          "[exchange][transport]")
{
  // About 1.2 MB a batch: 19 frames of 64 KiB through one frame at a time.
  cluster c(3, /*send_frames=*/1, /*recv_frames=*/2);
  all_to_all(c, {1}, 2, 30'000);
}

TEST_CASE("one write covers consecutive frames, up to half a peer's credits",
          "[exchange][transport]")
{
  // 8 credits per peer: writes of up to 4 frames, so two can be in flight to a peer. About
  // 1.2 MB a batch: 19 frames of 64 KiB.
  cluster c(2, /*send_frames=*/16, /*recv_frames=*/8);
  all_to_all(c, {1, 2}, 3, 30'000);
  CHECK(c.hub.largest_write() == 4 * 64 * KiB);
}

TEST_CASE("one write per frame when a peer has one credit", "[exchange][transport]")
{
  cluster c(2, /*send_frames=*/16, /*recv_frames=*/1);
  all_to_all(c, {1}, 2, 30'000);
  CHECK(c.hub.largest_write() == 64 * KiB);
}

TEST_CASE("one write per frame to a peer whose fabric takes a frame at a time",
          "[exchange][transport]")
{
  // As over TCP lanes: 8 credits per peer would allow writes of 4 frames.
  cluster c(2, 16, 8, {.max_write_bytes = 64 * KiB}, env().host);
  all_to_all(c, {1, 2}, 3, 30'000);
  CHECK(c.hub.largest_write() == 64 * KiB);
}

TEST_CASE("a write past the frames a peer holds fails the receiver", "[exchange][transport]")
{
  // Worker 1 holds worker 0's receive frames 0 to 3; frames 2 to 4 are not all its own.
  forged_peer f;
  sirius::exchange::frame_message m{1, 0, 0, 2, 3 * 64 * KiB, many_frame_header()};
  m.frames = 3;
  f.forge(m);
  f.fails_with("which it does not hold");
}

TEST_CASE("a write into another peer's receive frames fails the receiver", "[exchange][transport]")
{
  // Three workers, so 2 of worker 0's 4 receive frames each: worker 1 holds 0 and 1, worker 2 holds
  // 2 and 3. Both runs are inside the ring.
  SECTION("a run that ends in the next peer's frames")
  {
    forged_peer f({}, 3, 1);
    sirius::exchange::frame_message m{1, 0, 0, 1, 2 * 64 * KiB, many_frame_header()};
    m.frames = 2;
    f.forge(m);
    f.fails_with("which it does not hold");
  }
  SECTION("a run that starts in the previous peer's frames")
  {
    forged_peer f({}, 3, 2);
    f.forge(sirius::exchange::frame_message{1, 0, 0, 1, 64 * KiB, many_frame_header()});
    f.fails_with("which it does not hold");
  }
}

TEST_CASE("notifications may arrive in any order", "[exchange][transport]")
{
  // Several notifications arrive together and shuffled: frames before their header, ends
  // before the batches they count, credits late.
  cluster c(4, 3, 6, {.shuffle = true, .deliver_every = 5}, env().host);
  all_to_all(c, {1, 2}, 2, 8'000);
}

TEST_CASE("writes of several frames survive shuffled notifications", "[exchange][transport]")
{
  // 8 credits per peer: writes of up to 4 frames, with credits returned out of order, so a
  // staged run is split over the runs of consecutive credits a peer has left.
  cluster c(3, 16, 16, {.shuffle = true, .deliver_every = 5}, env().host);
  all_to_all(c, {1, 2}, 3, 30'000);
}

TEST_CASE("a peer that returns no credits leaves send frames for the other peers",
          "[exchange][transport]")
{
  // Worker 0's transport, and workers 1 and 2 as bare endpoints, which never return a credit. A
  // batch is several frames. 8 credits per peer and 8 send frames, then 1 and 1: one send
  // frame is never staged ahead of a credit.
  auto const frames = GENERATE(std::uint32_t{8}, std::uint32_t{1});
  loopback_hub hub{3};
  frame_ring send{frames, 64 * KiB};
  frame_ring recv{2 * frames, 64 * KiB};
  frame_ring unused{1, 64 * KiB};
  frame_ring recv1{2 * frames, 64 * KiB};
  frame_ring recv2{2 * frames, 64 * KiB};
  auto fab        = hub.attach(0, send, recv);
  auto const one  = hub.attach(1, unused, recv1);
  auto const two  = hub.attach(2, unused, recv2);
  auto const took = [](fabric& peer, std::uint32_t frames) {
    std::uint32_t seen  = 0;
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
    while (seen < frames && std::chrono::steady_clock::now() < deadline) {
      std::vector<fabric_notification> in;
      peer.poll(in);
      for (auto const& n : in) {
        seen +=
          std::get<sirius::exchange::protocol::frame>(sirius::exchange::protocol::decode(n.body))
            .frames;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    return seen;
  };
  received got;
  transport t(*fab, send, recv, *env().gpu, env().host, recording(got));
  t.send(1, 1, exchange_batch(0, 1, 1, 0, 30'000));
  // Worker 1's credits are spent; what worker 0 stages for it from here on is never written.
  REQUIRE(took(*one, frames) == frames);
  std::this_thread::sleep_for(std::chrono::milliseconds{200});
  t.send(1, 2, exchange_batch(0, 2, 1, 0, 30'000));
  CHECK(took(*two, frames) == frames);
}

TEST_CASE("a receiver with no room holds the frames until room appears", "[exchange][transport]")
{
  cluster c(2, 4, 4, loopback_hub::options{}, /*host=*/nullptr);
  auto& got = *c.workers[1].got;
  {
    auto const hold = hold_gpu();
    c.workers[0].t->send(5, 1, gpu_batch(sample_table(5'000)));
    c.workers[0].t->close(5, 1);
    CHECK_FALSE(got.wait_for([&] { return !got.batches.empty(); }, std::chrono::seconds{1}));
  }
  REQUIRE(got.wait_for([&] { return got.ended.size() == 1; }));
  std::lock_guard lock{got.mutex};
  CHECK(got.batches[{0, 5}].size() == 1);
  CHECK_FALSE(got.error);
}

TEST_CASE("a sender holds a batch of a query until its last frame is staged",
          "[exchange][transport]")
{
  // About 1.2 MB: 19 frames of 64 KiB, against 4 receive frames a receiver with no room keeps.
  cluster c(2, 4, 4, loopback_hub::options{}, /*host=*/nullptr);
  auto& sender           = *c.workers[0].t;
  auto& got              = *c.workers[1].got;
  stream_id const stream = sirius::exchange::make_stream_id(5, 1);
  auto const query       = sirius::exchange::query_of(stream);
  {
    auto const hold = hold_gpu();
    sender.send(stream, 1, gpu_batch(sample_table(30'000)));
    sender.close(stream, 1);
    CHECK_FALSE(sender.wait_sent(query, std::chrono::milliseconds{500}));
    CHECK(sender.wait_sent(query + 1, std::chrono::milliseconds{0}));
  }
  CHECK(sender.wait_sent(query, std::chrono::seconds{30}));
  REQUIRE(got.wait_for([&] { return got.ended.size() == 1; }));
}

TEST_CASE("valid sends wait for queue space while mixed numbering is rejected immediately",
          "[exchange][transport]")
{
  // About 1.2 MB a batch against a 64 KiB cap: the first goes alone, the second waits for it.
  cluster c(2, 4, 4, {}, /*host=*/nullptr, {.max_queued_bytes = 64 * KiB});
  auto& sender = *c.workers[0].t;
  auto& got    = *c.workers[1].got;
  auto first   = gpu_batch(sample_table(30'000));
  auto second  = gpu_batch(sample_table(30'001));
  std::future<void> blocked;
  std::future<void> invalid;
  {
    auto const hold = hold_gpu();
    sender.send(5, 1, first);
    blocked = std::async(std::launch::async, [&] { sender.send(5, 1, std::move(second)); });
    CHECK(blocked.wait_for(std::chrono::milliseconds{500}) == std::future_status::timeout);
    invalid = std::async(std::launch::async, [&] { sender.send(5, 1, first, true, 7); });
    CHECK(invalid.wait_for(std::chrono::seconds{5}) == std::future_status::ready);
  }
  CHECK_THROWS_WITH(invalid.get(),
                    Catch::Matchers::ContainsSubstring("with and without a position"));
  REQUIRE(blocked.wait_for(std::chrono::seconds{30}) == std::future_status::ready);
  blocked.get();
  sender.close(5, 1);
  REQUIRE(got.wait_for([&] { return got.ended.size() == 1; }));
  std::lock_guard lock{got.mutex};
  CHECK(got.batches[{0, 5}].size() == 2);
}

TEST_CASE("a send that does not wait for room is queued over the cap, ahead of a sender that waits",
          "[exchange][transport]")
{
  cluster c(2, 4, 4, {}, /*host=*/nullptr, {.max_queued_bytes = 64 * KiB});
  auto& sender = *c.workers[0].t;
  auto& got    = *c.workers[1].got;
  auto first   = gpu_batch(sample_table(30'000));
  auto second  = gpu_batch(sample_table(30'001));
  auto third   = gpu_batch(sample_table(30'002));
  // Declared before the hold: a send that waits after all is joined once the hold is released.
  std::future<void> blocked;
  std::future<void> unblocked;
  {
    auto const hold = hold_gpu();
    sender.send(5, 1, std::move(first));
    blocked = std::async(std::launch::async, [&] { sender.send(5, 1, std::move(second)); });
    CHECK(blocked.wait_for(std::chrono::milliseconds{500}) == std::future_status::timeout);
    unblocked = std::async(std::launch::async, [&] {
      sender.send(6, 1, std::move(third), /*wait_for_room=*/false);
      sender.close(6, 1);
    });
    REQUIRE(unblocked.wait_for(std::chrono::seconds{30}) == std::future_status::ready);
    unblocked.get();
    CHECK(blocked.wait_for(std::chrono::milliseconds{0}) == std::future_status::timeout);
  }
  REQUIRE(blocked.wait_for(std::chrono::seconds{30}) == std::future_status::ready);
  blocked.get();
  sender.close(5, 1);
  REQUIRE(got.wait_for([&] { return got.ended.size() == 2; }));
  std::lock_guard lock{got.mutex};
  CHECK(got.batches[{0, 5}].size() == 2);
  CHECK(got.batches[{0, 6}].size() == 1);
}

TEST_CASE("a cancelled query's sender stops waiting for room, and the transport carries on",
          "[exchange][transport]")
{
  // About 1.2 MB a batch against a 64 KiB cap and a receiver with no room: the second send waits
  // for room that the first never frees.
  cluster c(2, 4, 4, {}, /*host=*/nullptr, {.max_queued_bytes = 64 * KiB});
  auto& sender           = *c.workers[0].t;
  auto& got              = *c.workers[1].got;
  stream_id const stream = sirius::exchange::make_stream_id(5, 1);
  auto const query       = sirius::exchange::query_of(stream);
  auto first             = gpu_batch(sample_table(30'000));
  auto second            = gpu_batch(sample_table(30'001));
  {
    auto const hold = hold_gpu();
    sender.send(stream, 1, std::move(first));
    auto blocked =
      std::async(std::launch::async, [&] { sender.send(stream, 1, std::move(second)); });
    CHECK(blocked.wait_for(std::chrono::milliseconds{500}) == std::future_status::timeout);
    // The receiver still has no room: only the cancellation can wake the sender.
    sender.cancel(query);
    REQUIRE(blocked.wait_for(std::chrono::seconds{30}) == std::future_status::ready);
    CHECK_NOTHROW(blocked.get());
    // Nothing more is queued for the query, with or without room in the queue.
    CHECK_NOTHROW(sender.send(stream, 1, gpu_batch(sample_table(1'000))));
  }
  // What was queued before the cancellation still goes, and its end counts only that.
  sender.close(stream, 1);
  REQUIRE(got.wait_for([&] { return got.error != nullptr || got.ended.size() == 1; }));
  {
    std::lock_guard lock{got.mutex};
    REQUIRE_FALSE(got.error);
    CHECK(got.batches[{0, stream}].size() == 1);
  }
  CHECK(sender.wait_sent(query, std::chrono::seconds{30}));

  stream_id const next = sirius::exchange::make_stream_id(6, 1);
  sender.send(next, 1, gpu_batch(sample_table(5'000)));
  sender.close(next, 1);
  REQUIRE(got.wait_for([&] { return got.error != nullptr || got.ended.size() == 2; }));
  {
    std::lock_guard lock{got.mutex};
    REQUIRE_FALSE(got.error);
    CHECK(got.batches[{0, next}].size() == 1);
  }

  // Once forgotten, the number carries batches again.
  sender.forget(query, query);
  stream_id const again = sirius::exchange::make_stream_id(5, 2);
  sender.send(again, 1, gpu_batch(sample_table(5'000)));
  sender.close(again, 1);
  REQUIRE(got.wait_for([&] { return got.error != nullptr || got.ended.size() == 3; }));
  std::lock_guard lock{got.mutex};
  REQUIRE_FALSE(got.error);
  CHECK(got.batches[{0, again}].size() == 1);
}

TEST_CASE("a stopped transport wakes a sender waiting for room, which drops its batch",
          "[exchange][transport]")
{
  // As above: the second send waits for room that the first never frees.
  cluster c(2, 4, 4, {}, /*host=*/nullptr, {.max_queued_bytes = 64 * KiB});
  auto& sender           = *c.workers[0].t;
  stream_id const stream = sirius::exchange::make_stream_id(5, 1);
  auto const query       = sirius::exchange::query_of(stream);
  auto first             = gpu_batch(sample_table(30'000));
  auto second            = gpu_batch(sample_table(30'001));
  auto const hold        = hold_gpu();
  sender.send(stream, 1, std::move(first));
  auto blocked = std::async(std::launch::async, [&] { sender.send(stream, 1, std::move(second)); });
  CHECK(blocked.wait_for(std::chrono::milliseconds{500}) == std::future_status::timeout);
  // The owner shuts down while the sender is still inside the transport.
  sender.stop();
  REQUIRE(blocked.wait_for(std::chrono::seconds{30}) == std::future_status::ready);
  CHECK_NOTHROW(blocked.get());
  CHECK_NOTHROW(sender.send(stream, 1, gpu_batch(sample_table(1'000))));
  // The first batch is still queued, and nothing will send it: the wait returns at once.
  auto const before = std::chrono::steady_clock::now();
  CHECK_FALSE(sender.wait_sent(query, std::chrono::seconds{30}));
  CHECK(std::chrono::steady_clock::now() - before < std::chrono::seconds{5});
}

TEST_CASE("a batch with no room asks for it once, and lands once it has it",
          "[exchange][transport]")
{
  // About 1.2 MB against a GPU held full and no host tier: it lands only after the hook frees room.
  std::optional<std::vector<std::unique_ptr<cucascade::memory::reservation>>> hold;
  std::atomic<int> asked{0};
  transport::options opts;
  opts.request_room = [&](std::size_t) {
    ++asked;
    hold.reset();
  };
  cluster c(2, 4, 4, {}, /*host=*/nullptr, opts);
  auto& got = *c.workers[1].got;
  hold.emplace(hold_gpu());
  c.workers[0].t->send(5, 1, gpu_batch(sample_table(30'000)));
  c.workers[0].t->close(5, 1);
  REQUIRE(got.wait_for([&] { return got.error != nullptr || got.ended.size() == 1; }));
  std::lock_guard lock{got.mutex};
  CHECK_FALSE(got.error);
  CHECK(got.batches[{0, 5}].size() == 1);
  CHECK(asked == 1);
}

TEST_CASE("a transport that makes no progress for the stall timeout fails both workers",
          "[exchange][transport]")
{
  // About 1.2 MB: more frames than credits, so the sender still holds the batch, and its memory,
  // while the receiver waits for room.
  cluster c(2, 4, 4, {}, /*host=*/nullptr, {.stall_timeout = std::chrono::milliseconds{300}});
  auto const hold = hold_gpu();
  c.workers[0].t->send(5, 1, gpu_batch(sample_table(30'000)));
  for (auto& r : c.workers) {
    auto& got = *r.got;
    REQUIRE(got.wait_for([&] { return got.error != nullptr; }, std::chrono::seconds{30}));
  }
  CHECK_THROWS_WITH(std::rethrow_exception(c.workers[1].got->error),
                    Catch::Matchers::ContainsSubstring("no progress"));
}

TEST_CASE("an end whose promised batches never arrive fails the receiver at the stall timeout",
          "[exchange][transport]")
{
  using namespace sirius::exchange;
  transport::options const quick{.stall_timeout = std::chrono::milliseconds{300}};
  constexpr stream_id stream = 5;
  SECTION("one batch promised, none sent")
  {
    forged_peer c(quick);
    c.forge(end_message{stream, 1});
    c.fails_with("no progress");
  }
  SECTION("no batch promised: the stream ends, and an idle transport does not stall")
  {
    forged_peer c(quick);
    c.forge(end_message{stream, 0});
    REQUIRE(c.got.wait_for([&] { return c.got.ended.size() == 1; }, std::chrono::seconds{30}));
    CHECK_FALSE(c.got.wait_for([&] { return c.got.error != nullptr; }, std::chrono::seconds{1}));
  }
  SECTION("ends that overtake their batches are not a stall")
  {
    cluster c(3,
              3,
              6,
              {.shuffle = true, .deliver_every = 5},
              env().host,
              {.stall_timeout = std::chrono::seconds{2}});
    all_to_all(c, {1, 2}, 2, 8'000);
  }
}

TEST_CASE("a failed write fails both workers, and frees the batches the sender held",
          "[exchange][transport]")
{
  // About 1.2 MB: 19 frames of 64 KiB, more than the 4 send frames, so the batch is still held
  // when the first write fails.
  cluster c(2, 4, 4, {.fail_after_writes = 0}, env().host);
  auto& sender           = *c.workers[0].t;
  stream_id const stream = sirius::exchange::make_stream_id(5, 1);
  sender.send(stream, 1, gpu_batch(sample_table(30'000)));
  for (auto& r : c.workers) {
    auto& got = *r.got;
    REQUIRE(got.wait_for([&] { return got.error != nullptr; }));
  }
  CHECK(sender.wait_sent(sirius::exchange::query_of(stream), std::chrono::seconds{5}));
  CHECK_THROWS(sender.send(stream, 1, gpu_batch(sample_table(1'000))));
  CHECK_THROWS(c.workers[1].t->close(stream, 0));
}

TEST_CASE("a failed transport frees the batches it was still receiving", "[exchange][transport]")
{
  using namespace sirius::exchange;
  forged_peer c;
  auto const header = many_frame_header();
  auto const before = env().gpu->get_available_memory();
  // Frame 0 of about 19: the batch lands, taking its whole size, and stays incomplete.
  c.forge(frame_message{5, 0, 0, 0, 64 * KiB, header});
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  while (env().gpu->get_available_memory() >= before) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  c.forge(error_message{"forged failure"});
  c.fails_with("forged failure");
  // The transport is still alive: its failure freed the landing, not its destructor.
  CHECK(env().gpu->get_available_memory() == before);
}

TEST_CASE("a transport destroyed right after close and abort still sends them",
          "[exchange][transport]")
{
  // A worker that already holds its peers' ends may tear down the moment it closes its own, as a
  // barrier's slowest worker does. Many ends make it likely some are still queued at the teardown.
  cluster c(2, 4, 4);
  int const streams = 100;
  for (int s = 0; s < streams; ++s) {
    c.workers[0].t->close(static_cast<stream_id>(s), 1);
  }
  c.workers[0].t->abort(7, "stopped");
  c.workers[0].t.reset();
  auto& got = *c.workers[1].got;
  REQUIRE(got.wait_for(
    [&] { return got.error != nullptr && got.ended.size() == static_cast<std::size_t>(streams); },
    std::chrono::seconds{10}));
  CHECK_THROWS_WITH(std::rethrow_exception(got.error),
                    Catch::Matchers::ContainsSubstring("stopped"));
}

TEST_CASE("a transport destroyed once its batches are sent still ends their writes",
          "[exchange][transport]")
{
  // wait_sent() returns once a batch's last frame is posted, and the loopback fabric, like a
  // host-staged write, tells the peer of a write only from status(). A worker whose query is over
  // may tear down the moment wait_sent() returns.
  stream_id const stream = sirius::exchange::make_stream_id(5, 1);
  auto const query       = sirius::exchange::query_of(stream);
  using completion       = loopback_hub::write_completion;
  SECTION("the peer receives the batch")
  {
    cluster c(2, 4, 4, {.complete_writes = completion::on_sender_shutdown}, env().host);
    auto& sender = *c.workers[0].t;
    sender.send(stream, 1, gpu_batch(sample_table(1'000)));
    sender.close(stream, 1);
    REQUIRE(sender.wait_sent(query, std::chrono::seconds{30}));
    c.workers[0].t.reset();
    auto& got = *c.workers[1].got;
    REQUIRE(got.wait_for([&] { return got.error != nullptr || got.ended.size() == 1; },
                         std::chrono::seconds{10}));
    std::lock_guard lock{got.mutex};
    CHECK_FALSE(got.error);
    CHECK(got.batches[{0, stream}].size() == 1);
  }
  // In the sections below the peer holds the end of a stream whose batch never comes. It must
  // hear of the failure from the stopping sender, not find out at its own stall timeout.
  SECTION("a write that does not end holds the stop for the stop timeout, then the peer is told")
  {
    cluster c(2,
              4,
              4,
              {.complete_writes = completion::on_both_shutdown},
              env().host,
              {.stop_timeout = std::chrono::milliseconds{200}});
    auto& sender = *c.workers[0].t;
    sender.send(stream, 1, gpu_batch(sample_table(1'000)));
    sender.close(stream, 1);
    REQUIRE(sender.wait_sent(query, std::chrono::seconds{30}));
    auto const start = std::chrono::steady_clock::now();
    c.workers[0].t.reset();
    auto const took = std::chrono::steady_clock::now() - start;
    CHECK(took >= std::chrono::milliseconds{200});
    CHECK(took < std::chrono::seconds{10});
    auto& got = *c.workers[1].got;
    REQUIRE(got.wait_for([&] { return got.error != nullptr; }, std::chrono::seconds{10}));
    std::lock_guard lock{got.mutex};
    CHECK(got.batches.empty());
    CHECK_THROWS_WITH(std::rethrow_exception(got.error),
                      Catch::Matchers::ContainsSubstring("had not ended 200 ms after the stop"));
  }
  SECTION("a write that fails while the stop waits for it is told to the peer")
  {
    cluster c(2,
              4,
              4,
              {.fail_after_writes = 0, .complete_writes = completion::on_sender_shutdown},
              env().host);
    auto& sender = *c.workers[0].t;
    sender.send(stream, 1, gpu_batch(sample_table(1'000)));
    sender.close(stream, 1);
    REQUIRE(sender.wait_sent(query, std::chrono::seconds{30}));
    c.workers[0].t.reset();
    auto& got = *c.workers[1].got;
    REQUIRE(got.wait_for([&] { return got.error != nullptr; }, std::chrono::seconds{10}));
    std::lock_guard lock{got.mutex};
    CHECK(got.batches.empty());
    CHECK_THROWS_WITH(std::rethrow_exception(got.error),
                      Catch::Matchers::ContainsSubstring("a write to a peer failed"));
  }
}

TEST_CASE("two stopping transports progress each other's direct writes", "[exchange][transport]")
{
  cluster c(
    2, 4, 4, {.complete_writes = loopback_hub::write_completion::on_both_shutdown}, env().host);
  auto const stream = sirius::exchange::make_stream_id(5, 1);
  auto const query  = sirius::exchange::query_of(stream);
  for (worker_t from = 0; from < 2; ++from) {
    // One frame each. Keep both writes pending until both workers enter the shutdown loop.
    c.workers[from].t->send(stream, 1 - from, gpu_batch(sample_table(10)));
    REQUIRE(c.workers[from].t->wait_sent(query, std::chrono::seconds{30}));
  }
  REQUIRE(c.hub.completed_writes() == 0);

  std::thread other([&] { c.workers[0].t->stop(); });
  c.workers[1].t->stop();
  other.join();

  CHECK(c.hub.completed_writes() == 2);
  for (auto const& w : c.workers) {
    CHECK(w.got->batches.empty());
    CHECK_FALSE(w.got->error);
  }
}

TEST_CASE("exchange messages round-trip and refuse malformed bytes", "[exchange][transport]")
{
  using namespace sirius::exchange;
  frame_message several{7, 3, 4, 2, 3 * 1024, {}};
  several.frames = 3;
  std::vector<message> const all{frame_message{7, 3, 0, 5, 1024, {1, 2, 3}},
                                 frame_message{7, 3, 4, 6, 99, {}},
                                 several,
                                 credit_message{{1, 2, 3}},
                                 credit_message{},
                                 end_message{7, 12},
                                 end_message{7, 12, {{9, 1ULL << 34}, {13, 17}}},
                                 end_message{7, 12, {{9, 1ULL << 34}, {}, 0}},
                                 end_message{7, 12, {{9, 1ULL << 34}, {}, (1ULL << 33) + 1}},
                                 error_message{"out of memory"},
                                 abort_message{3, "worker 1: out of memory"}};
  for (auto const& m : all) {
    CHECK(decode(encode(m)) == m);
  }
  // An estimate says which of the three it is: all of the input, a projection of which the
  // sender had read some rows, or the rows read with the planner's estimate for every worker.
  CHECK(input_estimate{{9, 1}}.source() == input_source::measured);
  CHECK(input_estimate{{9, 1}, {}, 0}.source() == input_source::projected);
  CHECK(input_estimate{{9, 1}, {13, 17}}.source() == input_source::planner);
  CHECK_FALSE(input_estimate{{9, 1}}.still_reading());
  CHECK(input_estimate{{9, 1}, {}, 0}.still_reading());
  CHECK(input_estimate{{9, 1}, {13, 17}}.still_reading());
  CHECK_THROWS_AS(decode(""), sirius::invalid_input_exception);
  CHECK_THROWS_AS(decode(std::string(1, '\x09')), sirius::invalid_input_exception);
  auto truncated = encode(end_message{1, 2});
  truncated.pop_back();
  CHECK_THROWS_AS(decode(truncated), sirius::invalid_input_exception);
  // Only frame 0 carries a header.
  CHECK_THROWS_AS(decode(encode(frame_message{1, 1, 2, 0, 8, {9}})),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(decode(encode(frame_message{1, 1, 0, 0, 8, {}})),
                  sirius::invalid_input_exception);
  // A write of no frames.
  frame_message none{1, 1, 2, 0, 8, {}};
  none.frames = 0;
  CHECK_THROWS_AS(decode(encode(none)), sirius::invalid_input_exception);
  // A frame and an end with a byte too many, a credit with one too few.
  auto frame = encode(frame_message{7, 3, 0, 5, 1024, {1, 2, 3}});
  frame.push_back('\0');
  CHECK_THROWS_AS(decode(frame), sirius::invalid_input_exception);
  auto credit = encode(credit_message{{1, 2, 3}});
  credit.pop_back();
  CHECK_THROWS_AS(decode(credit), sirius::invalid_input_exception);
  auto sized_end = encode(end_message{7, 12, {{15, 3}, {}}});
  sized_end.resize(encode(end_message{7, 12}).size());
  CHECK_THROWS_AS(decode(sized_end), sirius::invalid_input_exception);
  auto ended = encode(end_message{7, 12});
  ended.push_back('\0');
  CHECK_THROWS_AS(decode(ended), sirius::invalid_input_exception);
  // An end with an estimate closes with a byte that says whether observed rows follow: 1
  // without the rows, and a value that is neither 0 nor 1.
  auto promised   = encode(end_message{7, 12, {{15, 3}, {}}});
  promised.back() = '\x01';
  CHECK_THROWS_AS(decode(promised), sirius::invalid_input_exception);
  promised.back() = '\x02';
  CHECK_THROWS_AS(decode(promised), sirius::invalid_input_exception);
  // The kind and 7 of the query's 8 bytes.
  auto const aborted = encode(abort_message{3, ""}).substr(0, 8);
  CHECK_THROWS_AS(decode(aborted), sirius::invalid_input_exception);
}

TEST_CASE(
  "a frame ring refuses no frames, frames of no or unaligned size, and a size that "
  "overflows",
  "[exchange][transport]")
{
  CHECK_THROWS_AS(frame_ring(0, 256), sirius::invalid_input_exception);
  CHECK_THROWS_AS(frame_ring(1, 100), sirius::invalid_input_exception);
  CHECK_THROWS_AS(frame_ring(1, 0), sirius::invalid_input_exception);
  auto const huge_frame = std::numeric_limits<std::size_t>::max() & ~std::size_t{255};
  CHECK_THROWS_AS(frame_ring(std::numeric_limits<std::uint32_t>::max(), huge_frame),
                  sirius::invalid_input_exception);
  CHECK_THROWS_WITH(frame_ring(std::numeric_limits<std::uint32_t>::max(), huge_frame),
                    Catch::Matchers::ContainsSubstring("overflow"));
}

TEST_CASE(
  "a transport refuses fewer receive frames than peers, frames of two sizes, and an unset "
  "callback",
  "[exchange][transport]")
{
  loopback_hub hub(3);
  frame_ring send(4, 64 * KiB);
  received got;
  SECTION("one receive frame for two peers")
  {
    frame_ring recv(1, 64 * KiB);
    auto fab = hub.attach(0, send, recv);
    CHECK_THROWS_AS(transport(*fab, send, recv, *env().gpu, env().host, recording(got)),
                    sirius::invalid_input_exception);
  }
  SECTION("receive frames larger than send frames")
  {
    frame_ring recv(8, 128 * KiB);
    auto fab = hub.attach(0, send, recv);
    CHECK_THROWS_AS(transport(*fab, send, recv, *env().gpu, env().host, recording(got)),
                    sirius::invalid_input_exception);
  }
  SECTION("a callback left unset")
  {
    frame_ring recv(8, 64 * KiB);
    auto fab = hub.attach(0, send, recv);
    std::vector<std::function<void(transport::callbacks&)>> const unset{
      [](transport::callbacks& cb) { cb.on_batch = nullptr; },
      [](transport::callbacks& cb) { cb.on_end = nullptr; },
      [](transport::callbacks& cb) { cb.on_error = nullptr; },
      [](transport::callbacks& cb) { cb.on_abort = nullptr; }};
    for (auto const& clear : unset) {
      auto cb = recording(got);
      clear(cb);
      CHECK_THROWS_WITH(transport(*fab, send, recv, *env().gpu, env().host, std::move(cb)),
                        Catch::Matchers::ContainsSubstring("every transport callback must be set"));
    }
  }
}

TEST_CASE("a malformed notification from a peer fails the receiver", "[exchange][transport]")
{
  using namespace sirius::exchange;
  forged_peer c;
  constexpr stream_id stream = 5;
  // Worker 1 holds worker 0's receive frames 0 to 3 as credits, and worker 0 holds worker 1's 0
  // to 3.
  SECTION("the fabric reports the local worker or a worker outside the cluster")
  {
    auto const from = GENERATE(worker_t{0}, worker_t{2});
    c.hub.deliver(0, {from, protocol::encode(error_message{"forged failure"})});
    c.fails_with("invalid notification sender");
  }
  SECTION("the frame count would wrap before landing")
  {
    // A slightly wider frame would fit. The negotiated 64 KiB width does not.
    auto const bytes = std::uint64_t{UINT32_MAX} * (64 * KiB) + 1;
    c.forge(protocol::frame{stream_key_of(stream, 1, 0),
                            0,
                            0,
                            0,
                            64 * KiB + 1,
                            1,
                            bytes,
                            {2, {}},
                            {},
                            encode_compact_header(decode_header(many_frame_header()))});
    c.fails_with("batch frame count out of range");
  }
  SECTION("bytes that are not a message")
  {
    c.peer->notify(0, std::string(1, '\x09'));
    c.fails_with("unknown kind");
  }
  SECTION("a write into a receive frame the sender does not hold")
  {
    c.forge(frame_message{stream, 0, 1, 4, 8, {}});
    c.fails_with("which it does not hold");
  }
  SECTION("a credit for a frame that is not the receiver's")
  {
    c.forge(credit_message{{4}});
    c.fails_with("not one of ours");
  }
  SECTION("a stream ended twice")
  {
    // One batch expected, none sent: the first end stays open.
    c.forge(end_message{stream, 1});
    c.forge(end_message{stream, 1});
    c.fails_with("ended stream 5 twice");
  }
  SECTION("the peer's own failure")
  {
    c.forge(error_message{"forged failure"});
    c.fails_with("worker 1 failed: forged failure");
  }
  SECTION("a batch's frame 0 twice")
  {
    auto const header = many_frame_header();
    c.forge(frame_message{stream, 0, 0, 0, 64 * KiB, header});
    c.forge(frame_message{stream, 0, 0, 1, 64 * KiB, header});
    c.fails_with("sent batch 0 of stream 5 twice");
  }
  SECTION("a frame of more bytes than its place in the batch")
  {
    c.forge(frame_message{stream, 0, 0, 0, 64 * KiB + 1, many_frame_header()});
    c.fails_with("does not fit");
  }
}

TEST_CASE("sirius_exchange_host_staging takes auto, always, never or remote",
          "[exchange][transport]")
{
  using sirius::exchange::host_staging;
  using sirius::exchange::parse_host_staging;
  CHECK(parse_host_staging("auto") == host_staging::automatic);
  CHECK(parse_host_staging("always") == host_staging::always);
  CHECK(parse_host_staging("never") == host_staging::never);
  CHECK(parse_host_staging("remote") == host_staging::remote);
  CHECK_THROWS_AS(parse_host_staging(""), sirius::invalid_input_exception);
  CHECK_THROWS_AS(parse_host_staging("Always"), sirius::invalid_input_exception);
}

TEST_CASE("delivery requires exactly the ordinals promised by the end", "[exchange][transport]")
{
  using namespace sirius::exchange;
  using sirius::invalid_input_exception;
  stream_progress p{8};
  stream_binding const binding{3, {1, 7}};
  SECTION("only retained ordinals and explicit positions consume tracking capacity")
  {
    stream_progress bounded{1};
    bounded.start(1, {}, binding);
    CHECK_THROWS_AS(bounded.start(2, {}, binding), invalid_input_exception);
    bounded.start(0, {}, binding);
    bounded.start(2, {}, binding);
    bounded.end(3, binding);
    for (int i = 0; i < 3; ++i) {
      bounded.delivered();
    }
    CHECK(bounded.complete());
  }
  SECTION("a rejected first ordinal cannot bind the stream")
  {
    CHECK_THROWS_AS(p.start(UINT64_MAX, {}, {2, {3}}), invalid_input_exception);
    p.end(0, binding);
    CHECK(p.complete());
  }
  SECTION("a position can replace the out-of-order record released by closing a gap")
  {
    stream_progress bounded{2};
    bounded.end(2, binding);
    bounded.start(1, 2, binding);
    bounded.delivered();
    CHECK_THROWS_AS(bounded.start(0, 2, binding), invalid_input_exception);
    bounded.start(0, 9, binding);
    CHECK_FALSE(bounded.complete());
    bounded.delivered();
    CHECK(bounded.complete());
  }
  SECTION("advancing the prefix without closing a gap still needs space for the position")
  {
    stream_progress bounded{2};
    bounded.start(2, 9, binding);
    CHECK_THROWS_WITH(bounded.start(0, 2, binding),
                      Catch::Matchers::ContainsSubstring("stream tracking budget exceeded"));
  }
  SECTION("each delivery consumes a pending batch")
  {
    CHECK_THROWS_AS(p.delivered(), invalid_input_exception);
    p.end(1, binding);
    p.start(0, {}, binding);
    CHECK_FALSE(p.complete());
    p.delivered();
    CHECK(p.complete());
    CHECK_THROWS_AS(p.delivered(), invalid_input_exception);
    CHECK(p.complete());
  }
  SECTION("an empty end needs no frame")
  {
    p.end(0, binding);
    CHECK(p.complete());
    CHECK_THROWS_AS(p.start(0, {}, binding), invalid_input_exception);
  }
  SECTION("end first, sparse explicit positions, out of order")
  {
    p.end(2, binding);
    p.start(1, 2, binding);
    CHECK_FALSE(p.complete());
    p.delivered();
    CHECK_FALSE(p.complete());
    CHECK_THROWS_AS(p.start(1, 3, binding), invalid_input_exception);
    CHECK_THROWS_AS(p.start(2, 3, binding), invalid_input_exception);
    p.start(0, 9, binding);
    CHECK_FALSE(p.complete());
    p.delivered();
    CHECK(p.complete());
    CHECK_THROWS_AS(p.end(2, binding), invalid_input_exception);
  }
  SECTION("a hole, a duplicate or a mixed mode cannot close a stream")
  {
    p.start(1, {}, binding);
    p.delivered();
    CHECK_THROWS_AS(p.end(1, binding), invalid_input_exception);
    CHECK_THROWS_AS(p.start(0, 9, binding), invalid_input_exception);
    CHECK_THROWS_AS(p.start(UINT64_MAX, {}, binding), invalid_input_exception);
    p.end(2, binding);
    CHECK_FALSE(p.complete());
  }
  SECTION("schema, partition count and positions must agree")
  {
    p.start(0, UINT64_MAX, binding);
    CHECK_THROWS_AS(p.start(1, UINT64_MAX, binding), invalid_input_exception);
    CHECK_THROWS_AS(p.start(1, 9, {3, {1, 8}}), invalid_input_exception);
    CHECK_THROWS_AS(p.end(1, {4, {1, 7}}), invalid_input_exception);
    CHECK_THROWS_AS(p.start(1, 9, {0, {1, 7}}), invalid_input_exception);
  }
  SECTION("the peer cannot force an allocation proportional to the last ordinal")
  {
    p.start(UINT64_MAX - 1, {}, binding);
    p.end(UINT64_MAX, binding);
    p.delivered();
    CHECK_FALSE(p.complete());
  }
}

TEST_CASE("a posted frame cannot be returned twice before reuse", "[exchange][transport]")
{
  using namespace sirius::exchange;
  forged_peer c;
  auto const together = GENERATE(false, true);
  c.t->send(5, 1, gpu_batch(sample_table(10)));
  std::vector<fabric_notification> in;
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  while (in.empty() && std::chrono::steady_clock::now() < deadline) {
    c.peer->poll(in);
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  REQUIRE(in.size() == 1);
  auto const write = std::get<protocol::frame>(protocol::decode(in.front().body));
  REQUIRE(write.frames == 1);
  if (together) {
    c.forge(credit_message{{write.recv_frame, write.recv_frame}});
  } else {
    c.forge(credit_message{{write.recv_frame}});
    c.forge(credit_message{{write.recv_frame}});
  }
  c.fails_with("credit was not outstanding");
}

TEST_CASE("an unsolicited credit fails on the first return", "[exchange][transport]")
{
  forged_peer c;
  c.forge(sirius::exchange::credit_message{{1, 1}});
  c.fails_with("credit was not outstanding");
}

TEST_CASE("versioned first writes include complete identities and fit the path budget",
          "[exchange][transport][protocol]")
{
  using namespace sirius::exchange;
  using sirius::invalid_input_exception;
  stream_key const key{{0x0807060504030201ULL, 0x100f0e0d0c0b0a09ULL}, 7, 2, 8};
  stream_binding const binding{1, {2, 3}};
  protocol::frame f{key, 5, 0, 4, 257, 2, 257, binding, 9, {0, 2, 3}};
  auto const bytes = protocol::encode(f);
  CHECK(bytes.size() == 103);
  // Fixed little-endian fixtures independently packed from the field order.
  constexpr char wire[] =
    "\x21\x02\x01\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c"
    "\x0d\x0e\x0f\x10\x07\x00\x00\x00\x02\x00\x00\x00\x08\x00\x00\x00"
    "\x05\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00"
    "\x01\x01\x00\x00\x00\x00\x00\x00\x02\x00\x00\x00\x03\x00\x00\x00"
    "\x01\x01\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x02\x03\x00\x00"
    "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x09\x00\x00\x00"
    "\x00\x00\x00\x00\x00\x02\x03";
  CHECK(bytes == std::string_view(wire, sizeof(wire) - 1));
  CHECK(protocol::decode(bytes) == protocol::notification{f});
  for (std::size_t cut = 0; cut < bytes.size(); ++cut) {
    CHECK_THROWS_AS(protocol::decode(std::string_view{bytes}.substr(0, cut)),
                    invalid_input_exception);
  }
  for (auto i : {0, 1, 3, 60}) {
    auto bad = bytes;
    bad[i] ^= 0x40;
    CHECK_THROWS_AS(protocol::decode(bad), invalid_input_exception);
  }
  CHECK_THROWS_AS(protocol::decode(bytes, bytes.size() - 1), invalid_input_exception);
  CHECK_THROWS_AS(protocol::decode(encode(end_message{5, 1})), invalid_input_exception);
  CHECK_THROWS_AS(decode(bytes), invalid_input_exception);
  auto const cap = protocol::notification_budget(120, 140, true);
  CHECK(cap == 103);
  CHECK(protocol::header_budget(cap, true) == 3);
  CHECK(protocol::encode(f, cap) == bytes);
  CHECK_THROWS_AS(protocol::encode(f, cap - 1), invalid_input_exception);
  CHECK_THROWS_AS(protocol::notification_budget(16, 17, true), invalid_input_exception);
  f.position.reset();
  f.header.clear();
  f.k      = 1;
  f.frames = 1;
  f.bytes  = 1;
  CHECK(protocol::encode(f).size() == 92);
  CHECK(protocol::decode(protocol::encode(f)) == protocol::notification{f});
}

TEST_CASE("versioned ends, credits and failures are self-contained",
          "[exchange][transport][protocol]")
{
  using namespace sirius::exchange;
  using sirius::invalid_input_exception;
  stream_key const key{{3, 4}, 5, 6, 7};
  protocol::end e{key, 2, {3, {9, 8}}};
  CHECK(protocol::encode(e).size() == 60);
  e.input = {{4, 8}, {0, 0}, 0};
  constexpr char estimated_end[] =
    "\x23\x02\x02\x00\x03\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00"
    "\x00\x00\x00\x00\x05\x00\x00\x00\x06\x00\x00\x00\x07\x00\x00\x00"
    "\x02\x00\x00\x00\x00\x00\x00\x00\x03\x00\x00\x00\x09\x08\x00\x00"
    "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00"
    "\x00\x00\x00\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00"
    "\x00\x00\x00\x00\x00";
  constexpr char aborted[] =
    "\x25\x02\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00"
    "\x00\x00\x00\x00\x01\x00\x02\x00\x03\x00\x07\x00\x66\x61\x69\x6c"
    "\x75\x72\x65";
  CHECK(protocol::encode(e) == std::string_view(estimated_end, sizeof(estimated_end) - 1));
  auto const diagnostic = protocol::abort{key.execution, 1, 2, 3, "failure"};
  CHECK(protocol::encode(diagnostic) == std::string_view(aborted, sizeof(aborted) - 1));
  for (auto const& m :
       std::vector<protocol::notification>{e,
                                           protocol::end{key, 0, {2, {}}},
                                           credit_message{{3, 4, 6}},
                                           protocol::abort{key.execution, 1, 2, 3, "failure"},
                                           error_message{"disconnected"}}) {
    auto const bytes = protocol::encode(m);
    CHECK(protocol::decode(bytes) == m);
    CHECK_THROWS_AS(protocol::decode(bytes + "x"), invalid_input_exception);
    CHECK_THROWS_AS(protocol::decode(bytes.substr(0, bytes.size() - 1)), invalid_input_exception);
  }
  e.input.observed_rows.reset();
  CHECK(protocol::encode(e).size() == 93);
  CHECK(protocol::decode(protocol::encode(e)) == protocol::notification{e});
  CHECK_THROWS_AS(protocol::encode(credit_message{{3, 4}}, 15), invalid_input_exception);
  auto const failure =
    protocol::encode(protocol::abort{key.execution, 0, 0, 0, std::string(640, 'x')});
  CHECK(failure.size() == 28 + 512);
  CHECK(std::get<protocol::abort>(protocol::decode(failure)).execution == key.execution);
}

TEST_CASE("versioned writes must fit even before the peer frame size is known",
          "[exchange][transport][protocol]")
{
  using namespace sirius::exchange;
  using sirius::invalid_input_exception;
  protocol::frame f{{{1, 2}, 3, 4, 5}, 7, 1, 3, 256, 1, 512, {1, {}}, UINT64_MAX, {}};
  auto bytes = protocol::encode(f);
  REQUIRE(protocol::decode(bytes) == protocol::notification{f});
  SECTION("the write cannot contain an empty frame")
  {
    f.frames  = 257;
    bytes[57] = 1;
  }
  SECTION("a continuation must leave space for every preceding full frame")
  {
    f.k       = 2;
    bytes[40] = 2;
  }
  SECTION("the ordinal cannot overflow its one-past-the-end count")
  {
    f.sequence = UINT64_MAX;
    bytes.replace(32, 8, 8, '\xff');
  }
  CHECK_THROWS_AS(protocol::encode(f), invalid_input_exception);
  CHECK_THROWS_AS(protocol::decode(bytes), invalid_input_exception);
}

TEST_CASE("the entire batch must fit in the frame ordinal space", "[exchange][protocol]")
{
  using namespace sirius::exchange;
  using sirius::invalid_input_exception;
  auto const key = stream_key_of(1, 0, 1);
  protocol::frame f{key, 0, 0, 0, 1, 1, UINT32_MAX, {2, {}}, {}, {1}};
  auto bytes = protocol::encode(f);
  REQUIRE(protocol::decode(bytes) == protocol::notification{f});
  // A non-final one-byte write fixes the width at one byte.
  ++f.stream_bytes;
  std::memcpy(bytes.data() + 64, &f.stream_bytes, sizeof(f.stream_bytes));
  CHECK_THROWS_AS(protocol::encode(f), invalid_input_exception);
  CHECK_THROWS_AS(protocol::decode(bytes), invalid_input_exception);

  // With one preceding full frame the same byte could be the short tail
  // of a much wider run. Two preceding frames cannot split this odd prefix.
  f.header.clear();
  f.k   = 1;
  bytes = protocol::encode(f);
  REQUIRE(protocol::decode(bytes) == protocol::notification{f});
  f.k       = 2;
  bytes[40] = 2;
  CHECK_THROWS_AS(protocol::encode(f), invalid_input_exception);
  CHECK_THROWS_AS(protocol::decode(bytes), invalid_input_exception);
}

TEST_CASE("a partial write must end on a possible frame boundary", "[exchange][protocol]")
{
  using namespace sirius::exchange;
  // Three frames of width two, with only one byte in the last frame.
  protocol::frame f{stream_key_of(1, 0, 1), 0, 0, 0, 5, 3, 5, {2, {}}, {}, {1}};
  auto bytes = protocol::encode(f);
  CHECK(std::get<protocol::frame>(protocol::decode(bytes)) == f);
  SECTION("a non-final run cannot contain a short frame")
  {
    f.stream_bytes = 6;
    bytes[64]      = 6;
  }
  SECTION("no width splits five bytes into four nonempty frames")
  {
    f.frames  = 4;
    bytes[56] = 4;
  }
  SECTION("the prefix of a partial tail must have an integral frame width")
  {
    f     = {stream_key_of(1, 0, 1), 0, 2, 0, 3, 2, 7, {2, {}}, {}, {}};
    bytes = protocol::encode(f);
    CHECK(std::get<protocol::frame>(protocol::decode(bytes)) == f);
    f.stream_bytes = 8;
    bytes[64]      = 8;
  }
  SECTION("the prefix width must account for every frame of the tail")
  {
    f              = {stream_key_of(1, 0, 1), 0, 1, 0, 3, 2, 5, {2, {}}, {}, {}};
    bytes          = protocol::encode(f);
    f.stream_bytes = 6;
    bytes[64]      = 6;
  }
  CHECK_THROWS_AS(protocol::encode(f), sirius::invalid_input_exception);
  CHECK_THROWS_AS(protocol::decode(bytes), sirius::invalid_input_exception);
}

TEST_CASE("versioned control messages respect their exact byte budgets",
          "[exchange][transport][protocol]")
{
  using namespace sirius::exchange;
  using sirius::invalid_input_exception;
  protocol::end e{{{3, 7}, 8, 2, 1}, 0, {1, {}}};
  for (auto const& input :
       {input_estimate{}, input_estimate{{1, 2}, {3, 4}, {}}, input_estimate{{1, 2}, {}, 0}}) {
    e.input      = input;
    auto const n = input.observed_rows ? 101u : (input == input_estimate{} ? 60u : 93u);
    auto bytes   = protocol::encode(e, n);
    CHECK(protocol::decode(bytes, n) == protocol::notification{e});
    CHECK_THROWS_AS(protocol::encode(e, n - 1), invalid_input_exception);
    CHECK_THROWS_AS(protocol::decode(bytes, n - 1), invalid_input_exception);
    if (input.observed_rows) {
      bytes[92] = 2;
      CHECK_THROWS_AS(protocol::decode(bytes), invalid_input_exception);
    }
  }
  auto credits = protocol::encode(credit_message{{3, 7}}, 16);
  credits.replace(4, 4, 4, '\xff');
  CHECK_THROWS_AS(protocol::decode(credits), invalid_input_exception);

  // One byte short of the complete three-byte UTF-8 character.
  protocol::abort a{{1, 2}, 0xffff, 0xfffe, 0xfffd, "a\xe4\xb8\xad"};
  auto const clipped = std::get<protocol::abort>(protocol::decode(protocol::encode(a, 31)));
  CHECK(clipped.what == "a");
  CHECK(protocol::decode(protocol::encode(a, 32)) == protocol::notification{a});
  CHECK_THROWS_AS(protocol::encode(a, 27), invalid_input_exception);
  CHECK(protocol::encode(a, 28).size() == 28);
  CHECK_THROWS_AS(protocol::encode(error_message{"reason"}, 5), invalid_input_exception);
  CHECK(protocol::encode(error_message{"reason"}, 6).size() == 6);
}

TEST_CASE("static routes check both workers before unpacking a logical key", "[exchange][protocol]")
{
  using namespace sirius::exchange;
  auto const key = stream_key_of(UINT64_MAX, 3, 4);
  CHECK(protocol::static_stream(key, 3, 4) == UINT64_MAX);
  CHECK_THROWS_AS(protocol::static_stream(key, 2, 4), sirius::invalid_input_exception);
  CHECK_THROWS_AS(protocol::static_stream(key, 3, 5), sirius::invalid_input_exception);
  CHECK_THROWS_AS(protocol::static_stream({{7, 9}, 2, 3, 4}, 3, 4),
                  sirius::invalid_input_exception);
}

TEST_CASE("a staged envelope must name the exact frame in the sender's slice",
          "[exchange][protocol]")
{
  using namespace sirius::exchange;
  auto f           = protocol::frame{stream_key_of(5, 2, 1), 0, 1, 4, 9, 1, 265, {3, {}}, {}, {}};
  auto const bytes = protocol::encode(f);
  auto check       = [&](std::uint64_t offset, std::uint64_t length, worker_t from) {
    protocol::check_staged(bytes, bytes.size(), from, 1, 4, 4, 256, offset, length);
  };
  CHECK_NOTHROW(check(1024, 9, 2));
  CHECK_THROWS(check(1025, 9, 2));
  CHECK_THROWS(check(1024, 10, 2));
  CHECK_THROWS(check(1024, 9, 0));
  CHECK_THROWS(protocol::check_staged(bytes, bytes.size(), 2, 1, 0, 4, 256, 1024, 9));
  CHECK_THROWS(protocol::check_staged(bytes, bytes.size() - 1, 2, 1, 4, 4, 256, 1024, 9));
  CHECK_THROWS(
    protocol::check_staged(protocol::encode(credit_message{{1}}), 100, 2, 1, 4, 4, 256, 1024, 9));
}

TEST_CASE("staging checks the total frame count at the negotiated width", "[exchange][protocol]")
{
  using namespace sirius::exchange;
  constexpr auto limit = std::uint64_t{UINT32_MAX} * 256;
  protocol::frame f{stream_key_of(5, 2, 1), 0, 1, 0, 256, 1, limit, {3, {}}, {}, {}};
  auto check = [](std::string const& body) {
    protocol::check_staged(body, body.size(), 2, 1, 0, 1, 256, 0, 256);
  };
  CHECK_NOTHROW(check(protocol::encode(f)));
  // A larger width could make this the last short frame, but our peer uses 256.
  ++f.stream_bytes;
  auto const bytes = protocol::encode(f);
  CHECK_THROWS_AS(check(bytes), sirius::invalid_input_exception);
}

TEST_CASE("staged ring offsets cannot wrap", "[exchange][protocol]")
{
  using namespace sirius::exchange;
  auto const body =
    protocol::encode(protocol::frame{stream_key_of(5, 2, 1), 0, 0, 2, 9, 1, 9, {3, {}}, {}, {1}});
  CHECK_THROWS(protocol::check_staged(body, body.size(), 2, 1, 2, 1, 1ULL << 63, 0, 9));
  CHECK_THROWS(protocol::check_staged(body, body.size(), 2, 1, 2, 1, 0, 0, 9));
}

TEST_CASE("planned layouts must fit the actual static world", "[exchange][protocol]")
{
  using namespace sirius::exchange;
  cluster c(2, 4, 4);
  auto& sender     = *c.workers[0].t;
  auto const id    = make_stream_id(12, 1);
  auto const types = std::array{cudf::data_type{cudf::type_id::INT64}};
  SECTION("all workers") { CHECK_THROWS(sender.declare_stream(id, describe_stream(3, types))); }
  SECTION("gather")
  {
    CHECK_THROWS(sender.declare_stream(id, describe_stream(3, types, {}, {}, 2)));
  }
  CHECK_NOTHROW(sender.declare_stream(id, describe_stream(2, types)));
}

TEST_CASE("a peer budget rejects a declaration and a raw batch before the first write",
          "[exchange][protocol]")
{
  using namespace sirius::exchange;
  cluster c(2, 4, 4, {.notification_bytes = 124}, env().host);
  auto& sender  = *c.workers[0].t;
  auto const id = make_stream_id(12, 1);
  auto schema   = describe_stream(2, std::array{cudf::data_type{cudf::type_id::STRING}});
  CHECK_THROWS(sender.declare_stream(id, schema));
  CHECK_THROWS(sender.send(id, 1, gpu_batch(sample_table(10))));
  CHECK(c.hub.largest_write() == 0);
  sender.close(id, 1);
  auto& got = *c.workers[1].got;
  REQUIRE(got.wait_for([&] { return !got.ended.empty() || got.error; }, std::chrono::seconds{5}));
  CHECK_FALSE(got.error);
}

TEST_CASE("cancelling a missing first frame releases its only occupied credit without EOS",
          "[exchange][transport][protocol]")
{
  using namespace sirius::exchange;
  auto const query = 23;
  auto const id    = make_stream_id(query, 1);
  std::atomic<bool> cancelled{false};
  forged_peer c({.discard = [&](stream_id stream) { return stream == id && cancelled.load(); }});
  c.forge(frame_message{id, 0, 1, 3, 8, {}});
  c.forge(end_message{6, 0});
  REQUIRE(
    c.got.wait_for([&] { return c.got.error || !c.got.ended.empty(); }, std::chrono::seconds{5}));
  REQUIRE_FALSE(c.got.error);
  std::vector<fabric_notification> notes;
  c.peer->poll(notes);
  REQUIRE(notes.empty());
  cancelled = true;
  c.t->cancel(query);
  auto const until = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (notes.empty() && std::chrono::steady_clock::now() < until) {
    c.peer->poll(notes);
    std::this_thread::yield();
  }
  REQUIRE(notes.size() == 1);
  CHECK(std::get<credit_message>(protocol::decode(notes.front().body)).frames ==
        std::vector<std::uint32_t>{3});
}

TEST_CASE("a refused descriptor consumes no position, queue entry or write",
          "[exchange][transport][protocol]")
{
  using namespace sirius::exchange;
  cluster c(2, 2, 1, {}, env().host, {.peer_metadata_bytes = 1});
  auto& sender  = *c.workers[0].t;
  auto const id = make_stream_id(87, 1);
  for (int i = 0; i < 2; ++i) {
    CHECK_THROWS_WITH(sender.send(id, 1, gpu_batch(sample_table(32)), false, 1),
                      Catch::Matchers::ContainsSubstring("metadata budget exceeded"));
    CHECK(sender.wait_sent(87, std::chrono::seconds{1}));
  }
  CHECK(c.hub.largest_write() == 0);
}
