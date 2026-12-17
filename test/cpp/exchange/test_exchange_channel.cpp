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

// The stream key and its mapping to distributed Sirius's stream ids, the stream registry on its
// own, and the channel over an exchange service.

#include "catch.hpp"
#include "exchange/channel.hpp"
#include "exchange/exchange_service_channel.hpp"
#include "exchange/service_test_utils.hpp"
#include "exchange/stream_key.hpp"
#include "exchange/stream_registry.hpp"
#include "sirius/exception.hpp"
#include "utils/host_allocation_fault.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using namespace sirius::test::exchange_utils;
using sirius::exchange::edge_id;
using sirius::exchange::exchange_service_channel;
using sirius::exchange::execution_id;
using sirius::exchange::inbox_key;
using sirius::exchange::make_stream_id;
using sirius::exchange::stream_id;
using sirius::exchange::stream_key;
using sirius::exchange::stream_registry;

constexpr auto max64 = std::numeric_limits<std::uint64_t>::max();

std::exception_ptr error_of(char const* what)
{
  return std::make_exception_ptr(std::runtime_error(what));
}

}  // namespace

TEST_CASE("a stream key maps to and from distributed Sirius's stream ids", "[exchange][channel]")
{
  using namespace sirius::exchange;
  auto const query = distributed_query_limit - 1;
  CHECK(execution_of(query) == execution_id{0, query});
  CHECK(distributed_query_of(execution_id{0, query}) == query);
  CHECK(stream_id_of(execution_id{0, query}, 7) == make_stream_id(query, 7));
  CHECK(stream_key_of(make_stream_id(query, 7), 2, 3) == stream_key{{0, query}, 7, 2, 3});
  CHECK(inbox_of(make_stream_id(query, 7), 3) == inbox_key{{0, query}, 7, 3});
  CHECK(stream_key{{0, query}, 7, 2, 3}.inbox() == inbox_key{{0, query}, 7, 3});
  // Query 0's streams are edges of execution {0, 0}.
  CHECK(inbox_of(stream_id{5}, 0) == inbox_key{{0, 0}, 5, 0});

  // Not every execution or edge has a stream id.
  CHECK_THROWS_AS(distributed_query_of(execution_id{1, 1}), sirius::invalid_input_exception);
  CHECK_THROWS_AS(distributed_query_of(execution_id{0, distributed_query_limit}),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(stream_id_of(execution_id{1, 0}, 0), sirius::invalid_input_exception);
  CHECK_THROWS_AS(stream_id_of(execution_id{0, 1}, edge_id{1} << query_stream_bits),
                  sirius::invalid_input_exception);

  // Executions order by hi, then lo.
  CHECK(execution_id{0, max64} < execution_id{1, 0});
  CHECK(execution_id{1, 0} < execution_id{1, 1});
}

TEST_CASE("a stream registry holds what arrives before its receiver and replays it on attach",
          "[exchange][channel]")
{
  stream_registry registry;
  inbox_key const inbox{{7, 9}, 3, 1};
  auto const first  = key_batch(0);
  auto const second = key_batch(100);
  registry.deliver({inbox.execution, inbox.edge, 0, inbox.receiver}, 4, first);
  registry.end({inbox.execution, inbox.edge, 0, inbox.receiver});
  registry.deliver({inbox.execution, inbox.edge, 2, inbox.receiver}, 0, second);

  auto receiver = std::make_shared<recorder>();
  REQUIRE(registry.attach(inbox, receiver));
  // In arrival order, on the attaching thread, before attach() returns.
  auto const replayed = receiver->snapshot();
  REQUIRE(replayed.size() == 3);
  CHECK(replayed[0].what == kind::batch);
  CHECK(replayed[0].from == 0);
  CHECK(replayed[0].number == 4);
  CHECK(replayed[0].data == first);
  CHECK(replayed[1].what == kind::end);
  CHECK(replayed[1].from == 0);
  CHECK(replayed[2].what == kind::batch);
  CHECK(replayed[2].from == 2);
  CHECK(replayed[2].data == second);
  for (auto const& e : replayed) {
    CHECK(e.thread == std::this_thread::get_id());
  }

  // Then straight to the receiver, on the delivering thread.
  auto const third = key_batch(200);
  std::thread([&] {
    registry.deliver({inbox.execution, inbox.edge, 2, inbox.receiver}, 1, third);
  }).join();
  auto const events = receiver->snapshot();
  REQUIRE(events.size() == 4);
  CHECK(events[3].data == third);
  CHECK(events[3].number == 1);
  CHECK(events[3].thread != std::this_thread::get_id());
  // A null batch is refused so local delivery matches remote send's non-null contract.
  CHECK_THROWS_AS(registry.deliver({inbox.execution, inbox.edge, 0, 0}, 5, nullptr),
                  sirius::invalid_input_exception);
  registry.detach(inbox);
}

TEST_CASE("a stream registry keeps each inbox apart and takes one receiver at a time",
          "[exchange][channel]")
{
  stream_registry registry;
  // The same lo in two executions, two edges and two receivers.
  std::vector<inbox_key> const inboxes{
    {{0, 1}, 1, 0}, {{1, 1}, 1, 0}, {{0, 1}, 2, 0}, {{0, 1}, 1, 1}};
  std::vector<std::shared_ptr<recorder>> receivers;
  for (auto const& inbox : inboxes) {
    receivers.push_back(std::make_shared<recorder>());
    REQUIRE(registry.attach(inbox, receivers.back()));
  }
  CHECK_FALSE(registry.attach(inboxes[0], std::make_shared<recorder>()));
  CHECK_THROWS_AS(static_cast<void>(registry.attach(inboxes[0], nullptr)),
                  sirius::invalid_input_exception);
  for (std::size_t i = 0; i < inboxes.size(); ++i) {
    registry.deliver(
      {inboxes[i].execution, inboxes[i].edge, 0, inboxes[i].receiver}, i, key_batch(0));
  }
  for (std::size_t i = 0; i < inboxes.size(); ++i) {
    auto const events = receivers[i]->snapshot();
    REQUIRE(events.size() == 1);
    CHECK(events[0].number == i);
  }

  // Every receiver once, in key order.
  std::vector<inbox_key> visited;
  std::optional<inbox_key> after;
  while (auto next = registry.next_receiver(after)) {
    visited.push_back(next->first);
    after = next->first;
  }
  CHECK(visited == std::vector<inbox_key>{inboxes[0], inboxes[3], inboxes[2], inboxes[1]});

  // Detached: what arrives next is dropped, and the inbox takes a receiver again.
  registry.detach(inboxes[0]);
  registry.deliver({inboxes[0].execution, inboxes[0].edge, 0, 0}, 9, key_batch(0));
  auto again = std::make_shared<recorder>();
  CHECK(registry.attach(inboxes[0], again));
  CHECK(again->snapshot().empty());
  CHECK(receivers[0]->snapshot().size() == 1);
}

TEST_CASE("a failed execution's inboxes hold nothing and tell late receivers; others go on",
          "[exchange][channel]")
{
  stream_registry registry;
  execution_id const failing{3, 4};
  execution_id const other{0, 4};
  auto attached  = std::make_shared<recorder>();
  auto bystander = std::make_shared<recorder>();
  REQUIRE(registry.attach({failing, 1, 0}, attached));
  REQUIRE(registry.attach({other, 1, 0}, bystander));
  registry.deliver({failing, 2, 0, 0}, 0, key_batch(0));

  // A null error is refused without poisoning the execution: a real failure still succeeds.
  CHECK_THROWS_AS(static_cast<void>(registry.fail(failing, nullptr)),
                  sirius::invalid_input_exception);
  CHECK(registry.failure(failing) == nullptr);

  auto const error     = error_of("injected failure");
  auto const receivers = registry.fail(failing, error);
  REQUIRE(receivers.has_value());
  REQUIRE(receivers->size() == 1);
  CHECK(receivers->front().first == inbox_key{failing, 1, 0});
  // Failing tells nobody: the caller does.
  CHECK(attached->snapshot().empty());
  stream_registry::tell(*receivers, error);
  REQUIRE(attached->snapshot().size() == 1);
  CHECK(attached->snapshot()[0].message == "injected failure");

  CHECK_FALSE(registry.fail(failing, error_of("again")).has_value());
  CHECK(registry.failure(failing) == error);
  CHECK(registry.failure(other) == nullptr);
  CHECK(registry.failure() == nullptr);

  // What was held is gone; a late receiver is told the first error; arrivals are dropped.
  registry.deliver({failing, 1, 0, 0}, 0, key_batch(0));
  CHECK(attached->snapshot().size() == 1);
  auto late = std::make_shared<recorder>();
  REQUIRE(registry.attach({failing, 2, 0}, late));
  auto const late_events = late->snapshot();
  REQUIRE(late_events.size() == 1);
  CHECK(late_events[0].what == kind::error);
  CHECK(late_events[0].message == "injected failure");

  registry.deliver({other, 1, 0, 0}, 0, key_batch(0));
  CHECK(bystander->snapshot().size() == 1);
}

TEST_CASE("a failed registry tells every receiver, now and later", "[exchange][channel]")
{
  stream_registry registry;
  auto a = std::make_shared<recorder>();
  auto b = std::make_shared<recorder>();
  REQUIRE(registry.attach({{0, 1}, 1, 0}, a));
  REQUIRE(registry.attach({{5, 1}, 1, 0}, b));
  // Held before fail_all: replayed to a late receiver before the error, matching exchange_service.
  auto const early = key_batch(0);
  registry.deliver({{7, 7}, 1, 0, 0}, 0, early);
  registry.end({{7, 7}, 1, 0, 0});
  CHECK_THROWS_AS(static_cast<void>(registry.fail_all(nullptr)), sirius::invalid_input_exception);
  CHECK(registry.failure() == nullptr);
  auto const later     = error_of("restart");
  auto const receivers = registry.fail_all(later);
  CHECK(receivers.size() == 2);
  // First failure wins, and arrivals after failure are dropped.
  (void)registry.fail_all(error_of("second"));
  CHECK(registry.failure() == later);
  CHECK(registry.failure(execution_id{9, 9}) == later);
  registry.deliver({{0, 1}, 1, 0, 0}, 0, key_batch(0));
  CHECK(a->snapshot().empty());
  auto late = std::make_shared<recorder>();
  REQUIRE(registry.attach({{7, 7}, 1, 0}, late));
  auto const late_events = late->snapshot();
  REQUIRE(late_events.size() == 3);
  CHECK(late_events[0].what == kind::batch);
  CHECK(late_events[0].data == early);
  CHECK(late_events[1].what == kind::end);
  CHECK(late_events[2].what == kind::error);
  CHECK(late_events[2].message == "restart");
}

TEST_CASE("a receiver that throws when told of an error does not keep it from the others",
          "[exchange][channel]")
{
  struct throwing : recorder {
    void on_error(std::exception_ptr error) override
    {
      recorder::on_error(error);
      throw std::runtime_error("receiver failed");
    }
  };
  stream_registry registry;
  auto first  = std::make_shared<throwing>();
  auto second = std::make_shared<recorder>();
  REQUIRE(registry.attach({{0, 1}, 1, 0}, first));
  REQUIRE(registry.attach({{0, 1}, 2, 0}, second));
  auto const receivers = registry.fail(execution_id{0, 1}, error_of("injected failure"));
  REQUIRE(receivers.has_value());
  CHECK_NOTHROW(stream_registry::tell(*receivers, error_of("injected failure")));
  CHECK(first->snapshot().size() == 1);
  CHECK(second->snapshot().size() == 1);
}

TEST_CASE("a stream registry forgets executions, alone or by range, over all 128 bits",
          "[exchange][channel]")
{
  stream_registry registry;
  auto const forgotten_now = [&](execution_id e) { return registry.forgotten(e); };

  // Execution {0, 0} belongs to no query and is never forgotten.
  registry.forget(execution_id{0, 0});
  registry.forget_range(execution_id{0, 0}, execution_id{0, 3});
  CHECK_FALSE(forgotten_now({0, 0}));
  CHECK(forgotten_now({0, 1}));
  CHECK(forgotten_now({0, 3}));
  CHECK_FALSE(forgotten_now({0, 4}));

  // Ranges above the watermark, across the carry from lo into hi, and up to the last execution.
  registry.forget_range(execution_id{0, max64 - 1}, execution_id{1, 1});
  registry.forget_range(execution_id{max64, max64 - 1}, execution_id{max64, max64});
  registry.forget_range(execution_id{2, 5}, execution_id{2, 1});  // empty
  CHECK(forgotten_now({0, max64}));
  CHECK(forgotten_now({1, 0}));
  CHECK(forgotten_now({1, 1}));
  CHECK_FALSE(forgotten_now({1, 2}));
  CHECK(forgotten_now({max64, max64}));
  CHECK_FALSE(forgotten_now({max64, max64 - 2}));
  CHECK_FALSE(forgotten_now({2, 3}));

  // Filling the gap joins the watermark with the range above it.
  registry.forget_range(execution_id{0, 4}, execution_id{0, max64 - 2});
  CHECK(forgotten_now({0, 100}));
  CHECK(forgotten_now({1, 1}));
  CHECK_FALSE(forgotten_now({1, 2}));

  // A forgotten execution's unattached arrivals are dropped, it cannot fail, and late attaches are
  // refused without retaining the receiver; a later execution's arrivals are kept.
  inbox_key const gone{{1, 1}, 1, 0};
  inbox_key const kept{{1, 2}, 1, 0};
  registry.deliver({gone.execution, gone.edge, 0, 0}, 0, key_batch(0));
  registry.deliver({kept.execution, kept.edge, 0, 0}, 0, key_batch(0));
  CHECK_FALSE(registry.fail(gone.execution, error_of("late")).has_value());
  std::weak_ptr<recorder> weak_gone;
  {
    auto on_gone = std::make_shared<recorder>();
    weak_gone    = on_gone;
    CHECK_THROWS_AS(registry.attach(gone, on_gone), sirius::invalid_input_exception);
    CHECK(on_gone->snapshot().empty());
  }
  CHECK(weak_gone.expired());
  auto on_kept = std::make_shared<recorder>();
  REQUIRE(registry.attach(kept, on_kept));
  CHECK(on_kept->snapshot().size() == 1);

  // Forgetting drops what an execution held, its failure, and its attached inboxes; later attaches
  // are refused and arrivals are dropped.
  inbox_key const held{{4, 4}, 1, 0};
  registry.deliver({held.execution, held.edge, 0, 0}, 0, key_batch(0));
  REQUIRE(registry.fail(execution_id{4, 5}, error_of("failed")).has_value());
  registry.forget_range(execution_id{4, 4}, execution_id{4, 5});
  CHECK(registry.failure(execution_id{4, 5}) == nullptr);
  std::weak_ptr<recorder> weak_held;
  {
    auto on_held = std::make_shared<recorder>();
    weak_held    = on_held;
    CHECK_THROWS_AS(registry.attach(held, on_held), sirius::invalid_input_exception);
    CHECK(on_held->snapshot().empty());
  }
  CHECK(weak_held.expired());
  registry.deliver({held.execution, held.edge, 0, 0}, 0, key_batch(0));
  registry.end({held.execution, held.edge, 0, 0});

  inbox_key const live{{7, 9}, 1, 0};
  auto on_live = std::make_shared<recorder>();
  REQUIRE(registry.attach(live, on_live));
  registry.forget(live.execution);
  CHECK(registry.forgotten(live.execution));
  registry.deliver({live.execution, live.edge, 0, 0}, 0, key_batch(0));
  registry.end({live.execution, live.edge, 0, 0});
  CHECK(on_live->snapshot().empty());
  std::weak_ptr<recorder> weak_late;
  {
    auto late = std::make_shared<recorder>();
    weak_late = late;
    CHECK_THROWS_AS(registry.attach(live, late), sirius::invalid_input_exception);
    CHECK(late->snapshot().empty());
  }
  CHECK(weak_late.expired());
  // Its inbox was dropped from the attached receiver table.
  bool found_live = false;
  std::optional<inbox_key> after;
  while (auto next = registry.next_receiver(after)) {
    if (next->first == live) { found_live = true; }
    after = next->first;
  }
  CHECK_FALSE(found_live);

  // Legacy retire_range drops unattached arrivals while keeping an attached receiver routed.
  inbox_key const retired_inbox{{9, 1}, 1, 0};
  registry.deliver({retired_inbox.execution, retired_inbox.edge, 0, 0}, 0, key_batch(0));
  registry.retire_range(retired_inbox.execution, retired_inbox.execution);
  CHECK(registry.retired(retired_inbox.execution));
  CHECK_FALSE(registry.forgotten(retired_inbox.execution));
  auto on_retired = std::make_shared<recorder>();
  REQUIRE(registry.attach(retired_inbox, on_retired));
  CHECK(on_retired->snapshot().empty());
  registry.deliver({retired_inbox.execution, retired_inbox.edge, 0, 0}, 0, key_batch(0));
  CHECK(on_retired->snapshot().size() == 1);
}

TEST_CASE("a shut-down registry drops everything and tells later receivers why",
          "[exchange][channel]")
{
  stream_registry registry;
  auto attached = std::make_shared<recorder>();
  REQUIRE(registry.attach({{0, 1}, 1, 0}, attached));
  registry.deliver({{0, 1}, 2, 0, 0}, 0, key_batch(0));
  CHECK_THROWS_AS(registry.shut_down(nullptr), sirius::invalid_input_exception);
  registry.shut_down(error_of("shut down"));
  registry.deliver({{0, 1}, 1, 0, 0}, 0, key_batch(0));
  CHECK(attached->snapshot().empty());
  CHECK(registry.next_receiver(std::nullopt) == std::nullopt);
  auto late = std::make_shared<recorder>();
  REQUIRE(registry.attach({{0, 1}, 2, 0}, late));
  REQUIRE(late->snapshot().size() == 1);
  CHECK(late->snapshot()[0].message == "shut down");

  // A failure from before is the one told.
  stream_registry failed;
  (void)failed.fail_all(error_of("transport failed"));
  failed.shut_down(error_of("shut down"));
  CHECK(failed.failure() != nullptr);
  auto told = std::make_shared<recorder>();
  REQUIRE(failed.attach({{0, 1}, 1, 0}, told));
  CHECK(told->snapshot()[0].message == "transport failed");
}

TEST_CASE("a receiver that throws on replay is not left attached, and its inbox drops arrivals",
          "[exchange][channel]")
{
  struct throwing : recorder {
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override
    {
      throw std::runtime_error("replay failed");
    }
  };
  stream_registry registry;
  inbox_key const inbox{{0, 1}, 1, 0};
  registry.deliver({inbox.execution, inbox.edge, 0, 0}, 0, key_batch(0));
  CHECK_THROWS_WITH(registry.attach(inbox, std::make_shared<throwing>()),
                    Catch::Matchers::ContainsSubstring("replay failed"));
  registry.deliver({inbox.execution, inbox.edge, 0, 0}, 1, key_batch(0));
  auto second = std::make_shared<recorder>();
  REQUIRE(registry.attach(inbox, second));
  CHECK(second->snapshot().empty());
}

TEST_CASE("an exchange service delivers into its registry, attached in either addressing",
          "[exchange][channel]")
{
  services c(2);
  stream_id const stream = make_stream_id(1, 1);
  auto const inbox       = sirius::exchange::inbox_of(stream, 1);
  auto receiver          = std::make_shared<recorder>();
  c[1].attach(inbox, receiver);
  // One inbox: the service's stream_id attach() finds it taken.
  CHECK_THROWS_AS(c[1].attach(stream, std::make_shared<recorder>()),
                  sirius::invalid_input_exception);
  // Rejects null receivers, wrong receiver workers, and keys without a distributed stream id.
  CHECK_THROWS_AS(c[1].attach(inbox, nullptr), sirius::invalid_input_exception);
  CHECK_THROWS_AS(c[1].attach(sirius::exchange::inbox_of(stream, 0), std::make_shared<recorder>()),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(c[1].attach({{1, 1}, 1, 1}, std::make_shared<recorder>()),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(c[1].attach({{0, 1}, edge_id{1} << sirius::exchange::query_stream_bits, 1},
                              std::make_shared<recorder>()),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(c[1].detach(sirius::exchange::inbox_of(stream, 0)),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(c[1].detach({{1, 1}, 1, 1}), sirius::invalid_input_exception);

  c[0].send(stream, 1, key_batch(0));
  c[0].close(stream, 1);
  auto const events = receiver->wait_for(2);
  CHECK(events[0].from == 0);
  CHECK(events[1].what == kind::end);
  c[1].detach(stream);
  CHECK_NOTHROW(c[1].attach(inbox, receiver));
  c[1].detach(inbox);
}

TEST_CASE("a channel over an exchange service sends, finishes and numbers as the service does",
          "[exchange][channel]")
{
  services c(2);
  execution_id const execution{0, 1};
  auto remote = std::make_shared<recorder>();
  auto local  = std::make_shared<recorder>();
  c[1].attach({execution, 1, 1}, remote);
  c[0].attach({execution, 1, 0}, local);
  exchange_service_channel to_peer(c.all[0].service, {execution, 1, 0, 1});
  exchange_service_channel to_self(c.all[0].service, {execution, 1, 0, 0});
  sirius::exchange::channel& as_channel = to_peer;

  // A null batch is refused on both local and remote channels.
  CHECK_THROWS_AS(as_channel.send(nullptr, std::nullopt), sirius::invalid_input_exception);
  CHECK_THROWS_AS(to_self.send(nullptr, std::nullopt), sirius::invalid_input_exception);

  as_channel.send(key_batch(0), std::nullopt);
  as_channel.send(key_batch(100), std::nullopt);
  as_channel.finish();
  auto const own = key_batch(200);
  to_self.send(own, std::nullopt);
  to_self.finish();

  auto const remote_events = remote->wait_for(3);
  CHECK(numbers_from(remote_events, 0) == std::multiset<std::uint64_t>{0, 1});
  CHECK(remote_events.back().what == kind::end);
  auto const local_events = local->snapshot();
  REQUIRE(local_events.size() == 2);
  CHECK(local_events[0].data == own);
  CHECK(local_events[0].thread == std::this_thread::get_id());
  CHECK(local_events[1].what == kind::end);

  // A given sequence is the number the receiver is told.
  auto numbered = std::make_shared<recorder>();
  c[1].attach({execution, 2, 1}, numbered);
  exchange_service_channel ordered(c.all[0].service, {execution, 2, 0, 1});
  ordered.send(key_batch(0), 7);
  ordered.send(key_batch(100), 3);
  ordered.finish();
  CHECK(numbers_from(numbered->wait_for(3), 0) == std::multiset<std::uint64_t>{3, 7});
}

TEST_CASE("a failed channel fails its execution on every worker, and isolates sibling queries",
          "[exchange][channel]")
{
  services c(2);
  execution_id const failing{0, 5};
  execution_id const other{0, 6};
  auto const batch = key_batch(1, 8);
  auto here        = std::make_shared<recorder>();
  auto there       = std::make_shared<recorder>();
  auto unrelated   = std::make_shared<recorder>();
  c[0].attach({failing, 1, 0}, here);
  c[1].attach({failing, 1, 1}, there);
  c[1].attach({other, 1, 1}, unrelated);
  exchange_service_channel channel(c.all[0].service, {failing, 1, 0, 1});
  exchange_service_channel sibling(c.all[0].service, {other, 1, 0, 1});

  CHECK_THROWS_AS(channel.fail(nullptr), sirius::invalid_input_exception);
  channel.send(batch, std::nullopt);
  REQUIRE(there->wait_for(1)[0].what == kind::batch);

  channel.fail(error_of("sink failed"));
  // A second fail() is a no-op: peers are aborted once.
  channel.fail(error_of("duplicate failure"));
  REQUIRE(here->snapshot().size() == 1);
  CHECK_THAT(here->snapshot()[0].message,
             Catch::Matchers::ContainsSubstring("query 5 failed on worker 0: sink failed"));
  auto const there_events =
    there->wait_until([](auto const& events) { return count_of(events, kind::error) >= 1; });
  auto const there_err = std::find_if(
    there_events.begin(), there_events.end(), [](auto const& e) { return e.what == kind::error; });
  REQUIRE(there_err != there_events.end());
  CHECK_THAT(there_err->message,
             Catch::Matchers::ContainsSubstring("query 5 failed on worker 0: sink failed"));
  CHECK_THROWS_WITH(channel.send(key_batch(0), std::nullopt),
                    Catch::Matchers::ContainsSubstring("sink failed"));
  // The end still goes, as a sink's does on its way out, and retiring the failed query leaves a
  // sibling query on the same edge unaffected.
  CHECK_NOTHROW(channel.finish());
  REQUIRE(c[0].wait_sent(failing.lo, std::chrono::seconds{30}));
  c[0].forget(failing.lo);
  c[1].forget(failing.lo);
  std::this_thread::sleep_for(quiet);
  CHECK(count_of(there->snapshot(), kind::error) == 1);
  CHECK(unrelated->snapshot().empty());

  sibling.send(batch, std::nullopt);
  sibling.finish();
  auto const sibling_events = unrelated->wait_for(2);
  REQUIRE(sibling_events.size() == 2);
  CHECK(sibling_events[0].what == kind::batch);
  CHECK(sibling_events[1].what == kind::end);
  CHECK(count_of(sibling_events, kind::error) == 0);
}

TEST_CASE("a failed channel wakes a sender blocked waiting for transport room",
          "[exchange][channel]")
{
  // Small send queue cap and no host fallback: worker 0's second send waits for room until aborted.
  services c(2, loopback_hub::options{}, /*host=*/nullptr, {.max_queued_bytes = 64 * KiB});
  execution_id const failing{0, 8};
  auto here  = std::make_shared<recorder>();
  auto there = std::make_shared<recorder>();
  c[0].attach({failing, 1, 0}, here);
  c[1].attach({failing, 1, 1}, there);
  exchange_service_channel channel(c.all[0].service, {failing, 1, 0, 1});

  auto first  = gpu_batch(sample_table(30'000));
  auto second = gpu_batch(sample_table(30'001));
  std::future<void> blocked;
  {
    auto const hold = hold_gpu();
    channel.send(std::move(first), std::nullopt);
    blocked =
      std::async(std::launch::async, [&] { channel.send(std::move(second), std::nullopt); });
    CHECK(blocked.wait_for(std::chrono::milliseconds{300}) == std::future_status::timeout);

    channel.fail(error_of("channel failure"));
    REQUIRE(blocked.wait_for(std::chrono::seconds{30}) == std::future_status::ready);
  }
  CHECK_THROWS_WITH(
    blocked.get(),
    Catch::Matchers::ContainsSubstring("query 8 failed on worker 0: channel failure"));
  auto const there_events =
    there->wait_until([](auto const& events) { return count_of(events, kind::error) >= 1; });
  auto const there_err = std::find_if(
    there_events.begin(), there_events.end(), [](auto const& e) { return e.what == kind::error; });
  REQUIRE(there_err != there_events.end());
  CHECK_THAT(there_err->message,
             Catch::Matchers::ContainsSubstring("query 8 failed on worker 0: channel failure"));
  CHECK(here->snapshot().size() == 1);
}

TEST_CASE("abort wakes a blocked sender even if collecting receivers runs out of memory",
          "[.][host_allocation_fault][exchange_allocation_fault]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  using namespace std::chrono_literals;
  REQUIRE(fault::available());
  services c(2, loopback_hub::options{}, /*host=*/nullptr, {.max_queued_bytes = 64 * KiB});

  // Count through cancellation and a one-receiver snapshot, stopping before peer notification.
  // With two receivers the same ordinal hits vector growth in either order: the first allocation
  // if cancellation comes first, the second if cancellation was deferred until after the snapshot.
  struct probe : recorder {
    std::optional<fault> counter;
    std::size_t ordinal = 0;
    void on_error(std::exception_ptr) override
    {
      if (counter) { ordinal = counter->stop(); }
    }
  };
  auto count = std::make_shared<probe>();
  c[0].attach(make_stream_id(6, 1), count);
  count->counter.emplace(fault::every_allocation_scope, 0);
  c[0].abort(6, "failed");
  c[0].detach(make_stream_id(6, 1));
  count->counter.reset();
  REQUIRE(count->ordinal > 0);

  auto const stream = make_stream_id(8, 1);
  c[0].attach(stream, std::make_shared<recorder>());
  c[0].attach(make_stream_id(8, 2), std::make_shared<recorder>());
  auto first  = gpu_batch(sample_table(30'000));
  auto second = gpu_batch(sample_table(30'001));
  std::future<void> blocked;
  {
    auto const hold = hold_gpu();
    c[0].send(make_stream_id(7, 1), 1, std::move(first));
    blocked = std::async(std::launch::async, [&] { c[0].send(stream, 1, std::move(second)); });
    // Only the second sender can hold query 8. It has passed the early cancellation check
    // and cannot queue its batch until query 7 gets its credits back.
    auto const deadline = std::chrono::steady_clock::now() + 30s;
    while (c[0].wait_sent(8, 0ms) && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    REQUIRE_FALSE(c[0].wait_sent(8, 0ms));
    REQUIRE(blocked.wait_for(0ms) == std::future_status::timeout);
    auto abort = [&] {
      fault injection(fault::every_allocation_scope, count->ordinal);
      c[0].abort(8, "failed");
    };
    REQUIRE_THROWS_AS(abort(), std::bad_alloc);
    REQUIRE(blocked.wait_for(5s) == std::future_status::ready);
    CHECK_THROWS_WITH(blocked.get(),
                      Catch::Matchers::ContainsSubstring("query 8 failed on worker 0: failed"));
    CHECK_FALSE(c[0].wait_sent(7, 0ms));
  }
  CHECK(c[0].wait_sent(7, 30s));
}

TEST_CASE("shutdown after transport failure needs no new shutdown exception",
          "[.][host_allocation_fault][exchange_allocation_fault]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  services c(2, {.fail_after_writes = 0});
  auto const stream = make_stream_id(1, 1);
  auto probe        = std::make_shared<recorder>();
  c[0].attach(stream, probe);
  try {
    c[0].send(stream, 1, key_batch(0));
  } catch (sirius::internal_exception const&) {
    // The engine can report the failed write before send() returns.
  }
  REQUIRE(probe->wait_for(1).front().what == recorder::kind::error);
  {
    fault injection(fault::every_allocation_scope, 1);
    c[0].shutdown();
    c[0].shutdown();
    auto const allocations = injection.stop();
    CHECK(allocations == 0);
  }
  auto late = std::make_shared<recorder>();
  c[0].attach(stream, late);
  CHECK_THAT(late->wait_for(1).front().message,
             Catch::Matchers::ContainsSubstring("restart every worker"));
}

TEST_CASE("a channel over an exchange service refuses a stream it cannot carry",
          "[exchange][channel]")
{
  services c(2);
  auto const service = c.all[0].service;
  // No stream id: an execution that is no distributed query, an edge too wide.
  CHECK_THROWS_AS(exchange_service_channel(service, {{1, 1}, 1, 0, 1}),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(exchange_service_channel(
                    service, {{0, 1}, edge_id{1} << sirius::exchange::query_stream_bits, 0, 1}),
                  sirius::invalid_input_exception);
  // The sender must be this worker, and the receiver one of the world.
  CHECK_THROWS_AS(exchange_service_channel(service, {{0, 1}, 1, 1, 0}),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(exchange_service_channel(service, {{0, 1}, 1, 0, 2}),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(exchange_service_channel(nullptr, {{0, 1}, 1, 0, 1}),
                  sirius::invalid_input_exception);
}
