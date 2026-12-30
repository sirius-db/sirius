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

// What exchange_service hands its receivers, seen through inbound alone: numbering, the thread a
// delivery runs on, replay on attach, which streams an abort or a tick reaches, and which queries
// retire. Pins today's behavior ahead of moving the receivers' bookkeeping into a stream registry.

#include "catch.hpp"
#include "exchange/messages.hpp"
#include "exchange/protocol.hpp"
#include "exchange/service_test_utils.hpp"
#include "exchange/stream_schema.hpp"
#include "exchange/wire.hpp"
#include "helper/logical_type.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace sirius::test::exchange_utils;
using sirius::exchange::make_stream_id;
using sirius::exchange::stream_id;

}  // namespace

TEST_CASE("an exchange service hands its own worker's batch to the receiver as is, on the caller",
          "[exchange][operators]")
{
  services c(2);
  stream_id const stream = make_stream_id(1, 1);
  auto receiver          = std::make_shared<recorder>();
  c[0].attach(stream, receiver);
  auto const first  = key_batch(0);
  auto const second = key_batch(100);
  auto const empty  = key_batch(0, 0);
  c[0].send(stream, 0, first);
  c[0].send(stream, 0, second);
  // Not dropped, unlike one with no rows for a peer.
  c[0].send(stream, 0, empty);
  c[0].close(stream, 0);

  // Every callback ran before its send() or close() returned.
  auto const events = receiver->snapshot();
  REQUIRE(events.size() == 4);
  for (std::size_t i = 0; i < 3; ++i) {
    CHECK(events[i].what == kind::batch);
    CHECK(events[i].from == 0);
    CHECK(events[i].number == i);
  }
  CHECK(events[0].data == first);
  CHECK(events[1].data == second);
  CHECK(events[2].data == empty);
  CHECK(events[3].what == kind::end);
  CHECK(events[3].from == 0);
  for (auto const& e : events) {
    CHECK(e.thread == std::this_thread::get_id());
  }
  c[0].detach(stream);
}

TEST_CASE("an exchange service preserves input estimates on live and replayed ends",
          "[exchange][operators]")
{
  using sirius::exchange::input_estimate;
  struct collector : recorder {
    std::vector<input_estimate> estimates;
    void on_end_with_estimate(worker_t, input_estimate input) override
    {
      estimates.push_back(input);
    }
  };
  services c(2);
  auto receiver    = std::make_shared<collector>();
  auto const early = make_stream_id(1, 1);
  auto const live  = make_stream_id(1, 2);
  input_estimate const projected{{640, 80}, {}, 20};
  input_estimate const planned{{32, 4}, {800, 100}};

  // Self-delivery is synchronous, so the first end is already buffered when we attach.
  c[0].close(early, 0, projected);
  c[0].attach(early, receiver);
  c[0].attach(live, receiver);
  c[0].close(live, 0, planned);
  CHECK(receiver->estimates == std::vector<input_estimate>{projected, planned});
}

TEST_CASE("an exchange service numbers each sender's batches of a stream, or keeps given numbers",
          "[exchange][operators]")
{
  services c(2);
  stream_id const counted = make_stream_id(1, 1);
  stream_id const given   = make_stream_id(1, 2);
  auto on_counted         = std::make_shared<recorder>();
  auto on_given           = std::make_shared<recorder>();
  c[1].attach(counted, on_counted);
  c[1].attach(given, on_given);

  // From the peer: a batch with no rows is dropped, and takes no number.
  c[0].send(counted, 1, key_batch(0));
  c[0].send(counted, 1, key_batch(0, 0));
  c[0].send(counted, 1, key_batch(100));
  c[0].send(counted, 1, key_batch(200));
  c[0].close(counted, 1);
  // From this worker, numbered apart from the peer.
  c[1].send(counted, 1, key_batch(300));
  c[1].close(counted, 1);
  c[0].send(given, 1, key_batch(0), /*wait_for_room=*/true, 7);
  c[0].send(given, 1, key_batch(100), /*wait_for_room=*/true, 3);
  c[0].close(given, 1);

  auto const counted_events =
    on_counted->wait_until([](auto const& e) { return count_of(e, kind::end) == 2; });
  CHECK(numbers_from(counted_events, 0) == std::multiset<std::uint64_t>{0, 1, 2});
  CHECK(numbers_from(counted_events, 1) == std::multiset<std::uint64_t>{0});
  CHECK(count_of(counted_events, kind::error) == 0);
  // A sender's end comes after every batch it sent.
  for (worker_t from : {worker_t{0}, worker_t{1}}) {
    bool ended = false;
    for (auto const& e : counted_events) {
      if (e.from != from) { continue; }
      CHECK_FALSE(ended);
      ended = e.what == kind::end;
    }
    CHECK(ended);
  }

  auto const given_events = on_given->wait_for(3);
  CHECK(numbers_from(given_events, 0) == std::multiset<std::uint64_t>{3, 7});
  CHECK(given_events.back().what == kind::end);
  c[1].detach(counted);
  c[1].detach(given);
}

TEST_CASE("what arrives before a receiver attaches is replayed in order on attach, then live",
          "[exchange][operators]")
{
  // Observe the receiver's credit notification back to worker 1: transport::engine sends that
  // credit only after cb.on_batch() has returned for a single-frame batch, giving a direct
  // causal barrier for the early stream without assuming any cross-stream delivery ordering.
  struct credit_spy_fabric final : fabric {
    std::unique_ptr<fabric> inner;
    std::function<void(worker_t)> on_notify;

    credit_spy_fabric(std::unique_ptr<fabric> inner_fabric, std::function<void(worker_t)> cb)
      : inner(std::move(inner_fabric)), on_notify(std::move(cb))
    {
    }

    worker_t worker() const noexcept override { return inner->worker(); }
    worker_t world_size() const noexcept override { return inner->world_size(); }
    std::uint64_t write(worker_t peer,
                        std::size_t src,
                        std::size_t dst,
                        std::size_t bytes,
                        std::string notification) override
    {
      return inner->write(peer, src, dst, bytes, std::move(notification));
    }
    std::size_t max_write_bytes(worker_t peer) const override
    {
      return inner->max_write_bytes(peer);
    }
    write_status status(std::uint64_t id) override { return inner->status(id); }
    void notify(worker_t peer, std::string notification) override
    {
      on_notify(peer);
      inner->notify(peer, std::move(notification));
    }
    void poll(std::vector<fabric_notification>& out) override { inner->poll(out); }
    void progress_shutdown() override { inner->progress_shutdown(); }
  };

  std::mutex notify_mu;
  std::condition_variable notify_cv;
  std::size_t credits_returned = 0;

  loopback_hub hub(2);
  frame_ring send0(4, 64 * KiB);
  frame_ring recv0(8, 64 * KiB);
  frame_ring send1(4, 64 * KiB);
  frame_ring recv1(8, 64 * KiB);
  credit_spy_fabric fab0(hub.attach(0, send0, recv0), [&](worker_t peer) {
    if (peer != 1) { return; }
    {
      std::lock_guard lock{notify_mu};
      ++credits_returned;
    }
    notify_cv.notify_all();
  });
  auto fab1 = hub.attach(1, send1, recv1);
  auto s0   = std::make_shared<exchange_service>(fab0, send0, recv0, *env().gpu, env().host);
  auto s1   = std::make_shared<exchange_service>(*fab1, send1, recv1, *env().gpu, env().host);

  stream_id const early = make_stream_id(1, 1);
  auto const own        = key_batch(0);

  // This worker's batch and end, and a peer's single-frame batch, all before anything attaches.
  s0->send(early, 0, own);
  s0->close(early, 0);
  s1->send(early, 0, key_batch(100));
  {
    std::unique_lock lock{notify_mu};
    REQUIRE(
      notify_cv.wait_for(lock, std::chrono::seconds{30}, [&] { return credits_returned >= 1; }));
  }

  auto receiver = std::make_shared<recorder>();
  s0->attach(early, receiver);
  // Replayed on the attaching thread, before attach() returns, in arrival order.
  auto const replayed = receiver->snapshot();
  REQUIRE(replayed.size() == 3);
  CHECK(replayed[0].what == kind::batch);
  CHECK(replayed[0].from == 0);
  CHECK(replayed[0].number == 0);
  CHECK(replayed[0].data == own);
  CHECK(replayed[1].what == kind::end);
  CHECK(replayed[1].from == 0);
  CHECK(replayed[2].what == kind::batch);
  CHECK(replayed[2].from == 1);
  CHECK(replayed[2].number == 0);
  for (auto const& e : replayed) {
    CHECK(e.thread == std::this_thread::get_id());
  }

  // Later arrivals go straight to it, numbered on from the replayed ones.
  s1->send(early, 0, key_batch(300));
  s1->close(early, 0);
  auto const events = receiver->wait_for(5);
  CHECK(numbers_from(events, 1) == std::multiset<std::uint64_t>{0, 1});
  CHECK(events.back().what == kind::end);
  CHECK(events.back().from == 1);
  s0->detach(early);
}

TEST_CASE("an exchange service tells streams apart by their whole id", "[exchange][operators]")
{
  services c(1);
  // The same stream number in two queries, two streams of one query, and query 0's.
  std::vector<stream_id> const streams{
    make_stream_id(1, 5), make_stream_id(2, 5), make_stream_id(1, 6), stream_id{5}};
  std::vector<std::shared_ptr<recorder>> receivers;
  for (auto stream : streams) {
    receivers.push_back(std::make_shared<recorder>());
    c[0].attach(stream, receivers.back());
  }
  std::vector<std::shared_ptr<cucascade::data_batch>> sent;
  for (std::size_t i = 0; i < streams.size(); ++i) {
    sent.push_back(key_batch(static_cast<std::int64_t>(i) * 100));
    c[0].send(streams[i], 0, sent.back());
  }
  for (std::size_t i = 0; i < streams.size(); ++i) {
    auto const events = receivers[i]->snapshot();
    REQUIRE(events.size() == 1);
    CHECK(events[0].data == sent[i]);
    CHECK(events[0].number == 0);
    c[0].detach(streams[i]);
  }
}

TEST_CASE("query 0's streams never retire", "[exchange][operators]")
{
  services c(1);
  stream_id const of_query_0 = 5;
  stream_id const of_query_3 = make_stream_id(3, 5);
  c[0].forget(0);
  c[0].forget_range(0, 10);
  c[0].send(of_query_0, 0, key_batch(0));
  c[0].send(of_query_3, 0, key_batch(100));

  auto kept = std::make_shared<recorder>();
  c[0].attach(of_query_0, kept);
  CHECK(kept->snapshot().size() == 1);
  auto dropped = std::make_shared<recorder>();
  c[0].attach(of_query_3, dropped);
  CHECK(dropped->snapshot().empty());
  // Retirement drops only what nobody receives: a receiver attached since still gets arrivals.
  c[0].send(of_query_3, 0, key_batch(200));
  CHECK(dropped->snapshot().size() == 1);
  c[0].detach(of_query_0);
  c[0].detach(of_query_3);
}

TEST_CASE("an abort fails each receiver of its query once, on every worker, and no other",
          "[exchange][operators]")
{
  services c(2);
  stream_id const aborted = make_stream_id(5, 1);
  stream_id const other   = make_stream_id(6, 1);
  auto here               = std::make_shared<recorder>();
  auto there              = std::make_shared<recorder>();
  auto unrelated          = std::make_shared<recorder>();
  c[0].attach(aborted, here);
  c[1].attach(aborted, there);
  c[1].attach(other, unrelated);

  c[0].abort(5, "first failure");
  // Here at once, on the aborting thread.
  auto const here_events = here->snapshot();
  REQUIRE(here_events.size() == 1);
  CHECK(here_events[0].what == kind::error);
  CHECK(here_events[0].thread == std::this_thread::get_id());
  CHECK_THAT(here_events[0].message,
             Catch::Matchers::ContainsSubstring("query 5 failed on worker 0: first failure"));
  auto const there_events = there->wait_for(1);
  CHECK(there_events[0].what == kind::error);
  CHECK_THAT(there_events[0].message,
             Catch::Matchers::ContainsSubstring("query 5 failed on worker 0: first failure"));

  // The peer heard of it, so its own abort changes nothing on either worker.
  c[1].abort(5, "second failure");
  c[0].abort(5, "third failure");
  std::this_thread::sleep_for(quiet);
  CHECK(here->snapshot().size() == 1);
  CHECK(there->snapshot().size() == 1);
  CHECK(unrelated->snapshot().empty());

  // A receiver of the query attached later is failed on attach with the first error.
  auto late = std::make_shared<recorder>();
  c[1].attach(aborted + 1, late);
  auto const late_events = late->snapshot();
  REQUIRE(late_events.size() == 1);
  CHECK_THAT(late_events[0].message, Catch::Matchers::ContainsSubstring("first failure"));
  c[0].detach(aborted);
  c[1].detach(aborted);
  c[1].detach(other);
  c[1].detach(aborted + 1);
}

TEST_CASE("an abort of a query this worker retired fails nothing, here or on a peer",
          "[exchange][operators]")
{
  services c(2);
  stream_id const stream = make_stream_id(7, 1);
  auto here              = std::make_shared<recorder>();
  auto there             = std::make_shared<recorder>();
  c[1].forget(7);
  c[1].attach(stream, here);
  c[0].attach(stream, there);
  c[1].abort(7, "after retirement");
  std::this_thread::sleep_for(quiet);
  CHECK(here->snapshot().empty());
  CHECK(there->snapshot().empty());
  // Nor does it stop this worker sending for the query.
  CHECK_NOTHROW(c[1].send(stream, 0, key_batch(0)));
  CHECK(there->wait_for(1)[0].what == kind::batch);
  c[1].detach(stream);
  c[0].detach(stream);
}

TEST_CASE("attached receivers are told the time; one that throws aborts its query everywhere",
          "[exchange][operators]")
{
  struct throws_once : recorder {
    std::atomic<bool> thrown{false};
    void on_tick(std::chrono::steady_clock::time_point now) override
    {
      recorder::on_tick(now);
      if (!thrown.exchange(true)) { throw std::runtime_error("gave up at its deadline"); }
    }
  };
  sirius::exchange::transport::options opts;
  opts.tick_interval = std::chrono::milliseconds{10};
  services c(2, opts);
  // detached < ticking in inbox order, so two ticks on ticking after detach prove any tick that
  // already selected on_detached has finished and later ticks skip it.
  stream_id const detached = make_stream_id(1, 0);
  stream_id const ticking  = make_stream_id(1, 1);
  stream_id const throwing = make_stream_id(2, 1);
  stream_id const peer     = make_stream_id(2, 2);
  auto on_detached         = std::make_shared<recorder>();
  auto on_ticking          = std::make_shared<recorder>();
  auto on_throwing         = std::make_shared<throws_once>();
  auto on_peer             = std::make_shared<recorder>();
  c[1].attach(detached, on_detached);
  c[1].attach(ticking, on_ticking);
  c[1].attach(throwing, on_throwing);
  c[0].attach(peer, on_peer);

  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  while (on_detached->ticks.load() < 1) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{5});
  }
  c[1].detach(detached);
  auto const after_detach = on_ticking->ticks.load();
  while (on_ticking->ticks.load() < after_detach + 2) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{5});
  }
  auto const settled = on_detached->ticks.load();

  // The throw fails query 2 here and on the peer, and query 1 keeps its ticks.
  auto const thrown = on_throwing->wait_for(1);
  CHECK(thrown[0].what == kind::error);
  CHECK_THAT(thrown[0].message,
             Catch::Matchers::ContainsSubstring("query 2 failed on worker 1: gave up at its"));
  auto const peer_events = on_peer->wait_for(1);
  CHECK_THAT(peer_events[0].message,
             Catch::Matchers::ContainsSubstring("query 2 failed on worker 1: gave up at its"));
  while (on_ticking->ticks.load() < after_detach + 5) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{5});
  }
  CHECK(on_ticking->snapshot().empty());
  CHECK(on_detached->ticks.load() == settled);
  c[1].detach(ticking);
  c[1].detach(throwing);
  c[0].detach(peer);
}

TEST_CASE("a transport failure still replays what was held before it, then tells the error",
          "[exchange][operators]")
{
  services c(2, {.fail_after_writes = 0});
  stream_id const unattached = make_stream_id(1, 1);
  stream_id const trigger    = make_stream_id(1, 2);
  auto const own             = key_batch(0);
  // Held on worker 0 before the transport fails.
  c[0].send(unattached, 0, own);
  c[0].close(unattached, 0);

  // Trigger a transport failure on worker 0 and wait until an attached probe sees it.
  auto probe = std::make_shared<recorder>();
  c[0].attach(trigger, probe);
  try {
    c[0].send(trigger, 1, key_batch(100));
  } catch (sirius::internal_exception const&) {
    // The engine thread may fail the transport before send() rechecks failure.
  }
  auto const probe_events = probe->wait_for(1);
  REQUIRE(probe_events[0].what == kind::error);

  auto late = std::make_shared<recorder>();
  c[0].attach(unattached, late);
  auto const events = late->snapshot();
  REQUIRE(events.size() == 3);
  CHECK(events[0].what == kind::batch);
  CHECK(events[0].from == 0);
  CHECK(events[0].number == 0);
  CHECK(events[0].data == own);
  CHECK(events[1].what == kind::end);
  CHECK(events[1].from == 0);
  CHECK(events[2].what == kind::error);
  CHECK_THAT(events[2].message, Catch::Matchers::ContainsSubstring("restart every worker"));
  c[0].detach(unattached);
  c[0].detach(trigger);
}

TEST_CASE("a planned local send checks carriers before consuming the position",
          "[exchange][protocol][operators]")
{
  using namespace sirius::exchange;
  services c(2);
  auto const id    = make_stream_id(48, 3);
  auto const types = std::array{cudf::data_type{cudf::type_id::INT64}};
  c[0].declare_stream(id, describe_stream(2, types, {}, {}, 0, true));
  auto receiver = std::make_shared<recorder>();
  c[0].attach(id, receiver);
  CHECK_THROWS_AS(c[0].send(id, 0, gpu_batch(sample_table(5)), true, 42),
                  sirius::invalid_input_exception);
  auto const wrong    = make_stream_id(48, 6);
  auto const floating = std::array{cudf::data_type{cudf::type_id::FLOAT64}};
  c[0].declare_stream(wrong, describe_stream(2, floating));
  CHECK_THROWS_AS(c[0].send(wrong, 0, key_batch(10)), sirius::invalid_input_exception);
  auto good = key_batch(10);
  CHECK_NOTHROW(c[0].send(id, 0, good, true, 42));
  auto const events = receiver->snapshot();
  REQUIRE(events.size() == 1);
  CHECK(events.front().data == good);
  CHECK(events.front().number == 42);
}

TEST_CASE("a planned sender cannot reopen a closed route", "[exchange][protocol][operators]")
{
  using namespace sirius::exchange;
  services c(2);
  auto const id    = make_stream_id(48, 4);
  auto const types = std::array{cudf::data_type{cudf::type_id::INT64}};
  c[0].declare_stream(id, describe_stream(2, types));
  auto const to = GENERATE(worker_t{0}, worker_t{1});
  CHECK_THROWS_AS(c[0].send(id, to, nullptr), sirius::invalid_input_exception);
  c[0].close(id, to);
  CHECK_THROWS_AS(c[0].close(id, to), sirius::invalid_input_exception);
  CHECK_THROWS_AS(c[0].send(id, to, key_batch(10)), sirius::invalid_input_exception);
  CHECK_THROWS_AS(c[0].send(id, to, key_batch(10, 0)), sirius::invalid_input_exception);
  CHECK_NOTHROW(c[0].send(id, 1 - to, key_batch(20)));
  CHECK_NOTHROW(c[0].close(id, 1 - to));
}

TEST_CASE("a planned end can arrive before the last promised batch",
          "[exchange][protocol][operators]")
{
  using namespace sirius::exchange;
  services c(2);
  auto const id     = make_stream_id(48, 7);
  auto const types  = std::array{cudf::data_type{cudf::type_id::INT64}};
  auto const schema = describe_stream(2, types);
  c[0].declare_stream(id, schema);
  c[1].declare_stream(id, schema);
  auto receiver = std::make_shared<recorder>();
  c[0].attach(id, receiver);
  c.hub.deliver(0,
                {1, protocol::encode(protocol::end{stream_key_of(id, 1, 0), 1, schema.binding})});
  c[1].send(id, 0, key_batch(42));
  auto const events = receiver->wait_for(2);
  CHECK(events.front().what == kind::batch);
  CHECK(events.back().what == kind::end);
}

TEST_CASE("a completed planned sender stays closed until retirement",
          "[exchange][protocol][operators]")
{
  using namespace sirius::exchange;
  services c(3);
  auto const id     = make_stream_id(48, 5);
  auto const other  = make_stream_id(49, 5);
  auto const types  = std::array{cudf::data_type{cudf::type_id::INT64}};
  auto const schema = describe_stream(3, types);
  auto receiver     = std::make_shared<recorder>();
  auto const closed = protocol::end{stream_key_of(id, 1, 0), 0, schema.binding};
  auto const early  = GENERATE(false, true);
  if (!early) { c[0].declare_stream(id, schema); }
  c.hub.deliver(0, {1, protocol::encode(closed)});
  // An unrelated end confirms that the engine has processed the first one.
  auto barrier = std::make_shared<recorder>();
  c[0].attach(other, barrier);
  c.hub.deliver(0, {1, protocol::encode(protocol::end{stream_key_of(other, 1, 0), 0, {3, {}}})});
  REQUIRE(barrier->wait_for(1).front().what == kind::end);
  if (early) { c[0].declare_stream(id, schema); }
  c[0].attach(id, receiver);
  REQUIRE(receiver->wait_for(1).front().what == kind::end);
  c[2].declare_stream(id, schema);
  c[2].send(id, 0, key_batch(42));
  c[2].close(id, 0);
  auto events = receiver->wait_for(3);
  REQUIRE(events[1].what == kind::batch);
  REQUIRE(events[2].what == kind::end);
  SECTION("the same empty end arrives again") { c.hub.deliver(0, {1, protocol::encode(closed)}); }
  SECTION("data follows the empty end")
  {
    c[1].declare_stream(id, schema);
    c[1].send(id, 0, key_batch(7));
  }
  events = receiver->wait_for(4);
  CHECK(events.back().what == kind::error);
  CHECK_THAT(events.back().message, Catch::Matchers::ContainsSubstring("after end"));
  c[2].close(other, 0);
  CHECK(barrier->wait_for(2).back().what == kind::end);
}

TEST_CASE("declared streams check logical types and empty ends without failing other queries",
          "[exchange][protocol][operators]")
{
  using namespace sirius::exchange;
  services c(2);
  auto const id     = make_stream_id(45, 9);
  auto const next   = make_stream_id(46, 9);
  auto const words  = std::array{cudf::data_type{cudf::type_id::INT64}};
  auto const schema = describe_stream(
    2, words, std::array{sirius::logical_type::make(sirius::type_id::BIGINT)}, {}, 1);
  auto wrong =
    describe_stream(2, words, std::array{sirius::logical_type::make_decimal(17, 2)}, {}, 1);
  CHECK(schema.binding.partitions == 1);
  // XXH3-128 of 53584332000100000006424947494e540204010000000000.
  std::array<std::uint8_t, 16> const golden{
    0x04, 0x9f, 0x48, 0x2c, 0xa9, 0xde, 0x5a, 0xa4, 0xea, 0xc3, 0x13, 0x94, 0x56, 0x67, 0x57, 0x50};
  CHECK(schema.binding.schema == golden);
  CHECK(schema.binding.schema != wrong.binding.schema);
  c[0].declare_stream(id, schema);
  auto fail = std::make_shared<recorder>();
  c[0].attach(id, fail);
  SECTION("an empty end reaches an already bound receiver")
  {
    c[1].declare_stream(id, wrong);
    auto receiver = std::make_shared<recorder>();
    c[1].attach(id, receiver);
    c[0].close(id, 1);
    auto events = receiver->wait_for(1);
    REQUIRE(events.front().what == kind::error);
    CHECK_THAT(events.front().message, Catch::Matchers::ContainsSubstring("binding mismatch"));
  }
  SECTION("nonempty, no EOS")
  {
    c[1].declare_stream(id, wrong);
    auto receiver = std::make_shared<recorder>();
    c[1].attach(id, receiver);
    c[0].send(id, 1, key_batch(1, 100000));
    CHECK(receiver->wait_for(1).front().what == kind::error);
  }
  SECTION("a declaration checks the end already waiting for attachment")
  {
    auto const barrier = make_stream_id(47, 2);
    auto seen          = std::make_shared<recorder>();
    c[1].attach(barrier, seen);
    c[0].close(id, 1);
    c[0].close(barrier, 1);
    REQUIRE(seen->wait_for(1).front().what == kind::end);
    CHECK_THROWS_WITH(c[1].declare_stream(id, wrong),
                      Catch::Matchers::ContainsSubstring("binding mismatch"));
  }
  CHECK(fail->wait_for(1).front().what == kind::error);
  c[0].declare_stream(next, schema);
  c[1].declare_stream(next, schema);
  auto good = std::make_shared<recorder>();
  c[1].attach(next, good);
  CHECK_THROWS(c[0].close(next, 0));
  c[0].send(next, 1, key_batch(10, 100000));
  c[0].close(next, 1);
  auto events = good->wait_for(2);
  CHECK(events[0].what == kind::batch);
  CHECK(events[1].what == kind::end);
}

TEST_CASE("unordered plans reject explicit positions before publication", "[exchange][protocol]")
{
  using namespace sirius::exchange;
  services c(2);
  auto const id    = make_stream_id(48, 1);
  auto const words = std::array{cudf::data_type{cudf::type_id::INT64}};
  c[0].declare_stream(id, describe_stream(2, words));
  for (worker_t to : {0u, 1u}) {
    CHECK_THROWS(c[0].send(id, to, key_batch(1, 10), true, 17));
    CHECK_NOTHROW(c[0].send(id, to, key_batch(1, 10)));
    c[0].close(id, to);
  }
}

TEST_CASE("physical overrides, fixed point scale and SQL precision are part of a binding",
          "[exchange][protocol]")
{
  using namespace sirius::exchange;
  auto const dec  = std::array{cudf::data_type{cudf::type_id::DECIMAL64, -2}};
  auto const type = std::array{sirius::logical_type::make_decimal(14, 2)};
  auto const a    = describe_stream(3, dec, type);
  CHECK(a.binding.partitions == 3);
  CHECK(a.binding == describe_stream(3, dec, type).binding);
  CHECK(a.binding !=
        describe_stream(3, dec, std::array{sirius::logical_type::make_decimal(15, 2)}).binding);
  CHECK(a.binding !=
        describe_stream(3, dec, std::array{sirius::logical_type::make_decimal(14, 1)}).binding);
  CHECK(
    a.binding !=
    describe_stream(3, std::array{cudf::data_type{cudf::type_id::DECIMAL64, -1}}, type).binding);
  CHECK(a.binding != describe_stream(3, dec, type, {}, 2).binding);
  CHECK_THROWS(describe_stream(3, dec, type, {}, 3));
  auto const changed = std::array{std::optional{cudf::data_type{cudf::type_id::INT64}}};
  auto const b       = describe_stream(3, dec, type, changed);
  CHECK(a.binding != b.binding);
  CHECK(b.accepts(0, *changed[0]));
  CHECK_FALSE(a.accepts(0, *changed[0]));
  CHECK_FALSE(b.accepts(0, cudf::data_type{cudf::type_id::STRING}));
}

TEST_CASE("retiring a query keeps bindings for its attached receivers until detach",
          "[exchange][protocol]")
{
  using namespace sirius::exchange;
  stream_schemas bindings;
  auto const id     = make_stream_id(9, 1);
  auto const other  = make_stream_id(10, 2);
  auto const words  = std::array{cudf::data_type{cudf::type_id::INT64}};
  auto const schema = describe_stream(2, words, {}, {}, 1);
  bindings.declare(id, 1, schema);
  bindings.declare(other, 1, schema);
  bindings.retire(1, 10);
  bindings.reap([&](stream_id s) { return s != id; });
  CHECK(bindings.outgoing(id, 1, 2) == schema.binding);
  CHECK(bindings.outgoing(other, 1, 2) != schema.binding);
  CHECK_THROWS(bindings.observe(id, 0, 1, stream_binding{2, {}}, nullptr));
  bindings.retire(9, 9);
  bindings.reap([](stream_id) { return true; });
  CHECK(bindings.outgoing(id, 1, 2) != schema.binding);
}

TEST_CASE("the correct fingerprint cannot authorize the wrong physical payload",
          "[exchange][protocol]")
{
  using namespace sirius::exchange;
  stream_schemas bindings;
  auto const id     = make_stream_id(2, 1);
  auto const types  = std::array{cudf::data_type{cudf::type_id::INT64}};
  auto const schema = describe_stream(2, types, {}, {}, 1);
  batch_header header;
  header.columns.emplace_back().type_id = static_cast<std::int32_t>(cudf::type_id::FLOAT64);
  SECTION("the zero binding belongs to the unplanned API")
  {
    auto unplanned           = schema;
    unplanned.binding.schema = {};
    CHECK_THROWS_AS(bindings.declare(id, 1, unplanned), sirius::invalid_input_exception);
    CHECK_NOTHROW(bindings.declare(id, 1, schema));
  }
  SECTION("data before planning")
  {
    bindings.observe(id, 0, 1, schema.binding, &header);
    CHECK_THROWS(bindings.declare(id, 1, schema));
  }
  SECTION("data after planning")
  {
    bindings.declare(id, 1, schema);
    CHECK_THROWS(bindings.observe(id, 0, 1, schema.binding, &header));
    CHECK_THROWS(bindings.outgoing(id, 1, 2, &header));
  }
  SECTION("a continuation with a position arrives before an unordered plan")
  {
    bindings.observe(id, 0, 1, schema.binding, nullptr, true);
    CHECK_THROWS(bindings.declare(id, 1, schema));
  }
  SECTION("positions require an ordered declaration")
  {
    bindings.declare(id, 1, schema);
    CHECK_THROWS(bindings.observe(id, 0, 1, schema.binding, nullptr, true));
    auto const ordered = describe_stream(2, types, {}, {}, 1, true);
    bindings.declare(id + 1, 1, ordered);
    CHECK_NOTHROW(bindings.observe(id + 1, 0, 1, ordered.binding, nullptr, true));
  }
  SECTION("a non-target worker cannot receive an early end")
  {
    bindings.observe(id, 1, 0, schema.binding, nullptr);
    CHECK_THROWS(bindings.declare(id, 0, schema));
  }
}
