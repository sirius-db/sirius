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

#include "local_channel_test_utils.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <array>
#include <future>
#include <utility>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

TEST_CASE("A retaining consumer refunds the one-batch budget before the next send",
          "[exchange][local_channel]")
{
  isolated_gpu_space gpu;
  auto opts                                    = manual_expiry_options();
  opts.limits.per_inbox.max_resident_gpu_bytes = 256;
  opts.limits.per_inbox.max_pending_events     = 1;
  std::array<std::shared_ptr<cucascade::data_batch>, 2> downstream;
  local_exchange_runtime rt(std::move(opts));
  stream_key const key{{101, 102}, 1, 1, 2};
  auto adapter     = std::make_shared<offer_receiver>();
  std::size_t next = 0;
  adapter->receive = [&](batch_offer& offer) {
    if (!offer.commit_to(downstream.at(next))) throw std::logic_error("slot unavailable");
    ++next;
  };
  auto reg     = rt.register_attempt(key.execution);
  auto binding = rt.attach(reg.handle, key.inbox(), {1}, std::move(adapter));
  auto ch      = rt.open_local(reg.handle, key);
  for (std::size_t i = 0; i < downstream.size(); ++i) {
    auto source                                   = gpu.batch(i + 1);
    std::weak_ptr<cucascade::data_batch> original = source;
    ch->send(std::move(source));
    REQUIRE(next == i + 1);
    check_same_owner(downstream[i], original);
    CHECK(rt.stats().retained_batches == 0);
    CHECK(rt.stats().resident_gpu_bytes == 0);
    CHECK_FALSE(rt.failure(key.execution));
  }
  forget_and_require_empty(rt, key.execution);
  CHECK(gpu.bytes() == 512);
  downstream = {};
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("A consumed validation token cannot be sent as EOS", "[exchange][local_channel]")
{
  isolated_gpu_space gpu;
  local_exchange_runtime rt(manual_expiry_options());
  stream_key const key{{101, 103}, 1, 1, 2};
  auto reg   = rt.register_attempt(key.execution);
  auto ch    = rt.open_local(reg.handle, key);
  auto batch = prepare_local_handoff(gpu.batch());
  ch->send_prepared(std::move(batch));
  CHECK_THROWS_AS(ch->send_prepared(std::move(batch)), sirius::invalid_input_exception);
  CHECK_THROWS_AS(rt.accept_batch(reg.handle, key, 7, std::move(batch)),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(std::move(batch).take(), sirius::invalid_input_exception);
  CHECK(rt.stats().pending_events == 1);
  CHECK_FALSE(rt.failure(key.execution));
  forget_and_require_empty(rt, key.execution);
}

TEST_CASE("Open-only channels consume registration quota until their generation drains",
          "[exchange][local_channel]")
{
  auto opts                                   = manual_expiry_options();
  opts.limits.per_attempt.max_sender_metadata = 1;
  opts.limits.per_runtime.max_sender_metadata = 2;
  local_exchange_runtime rt(std::move(opts));
  execution_id const a{10, 1}, b{10, 2}, c{10, 3};
  auto left = rt.register_attempt(a);
  auto old  = rt.open_local(left.handle, {a, 1, 1, 1});
  CHECK_THROWS_AS(rt.open_local(left.handle, {a, 1, 2, 1}), sirius::internal_exception);
  auto other = rt.open_local(rt.register_attempt(b).handle, {b, 1, 1, 1});
  other.reset();
  auto third = rt.register_attempt(c);
  CHECK_THROWS_AS(rt.open_local(third.handle, {c, 1, 1, 1}), sirius::internal_exception);
  CHECK(rt.stats().opened_local_channels == 2);
  CHECK(rt.stats().active_attempts == 3);
  CHECK(rt.stats().inboxes == 0);
  rt.forget(a);
  REQUIRE(rt.wait_drained(5s));
  CHECK(rt.stats().opened_local_channels == 1);
  auto retry = rt.open_local(third.handle, {c, 1, 1, 1});
  REQUIRE(retry);
  rt.forget(b);
  forget_and_require_empty(rt, c);
}

TEST_CASE("Local and direct positions share sender state across ingress paths",
          "[exchange][local_channel]")
{
  isolated_gpu_space gpu;
  local_exchange_runtime rt(manual_expiry_options());
  stream_key const key{{3, 4}, 1, 2, 3};
  auto reg = rt.register_attempt(key.execution);
  auto ch  = rt.open_local(reg.handle, key);
  SECTION("local auto numbering excludes explicit landed frames")
  {
    ch->send(gpu.batch());
    CHECK(rt.stats().explicit_positions == 0);
    CHECK(rt.accept_batch(reg.handle, key, 7, {gpu.batch()}) == ingress_result::failed);
  }
  SECTION("landed positions are visible to local validation")
  {
    REQUIRE(rt.accept_batch(reg.handle, key, 5, {gpu.batch()}) == ingress_result::accepted);
    CHECK_THROWS_AS(ch->send(gpu.batch(), 5), sirius::invalid_input_exception);
    CHECK_THROWS_AS(ch->send(gpu.batch()), sirius::invalid_input_exception);
    REQUIRE_NOTHROW(ch->send(gpu.batch(), 6));
    CHECK(rt.stats().explicit_positions == 2);
    CHECK(rt.stats().pending_events == 2);
    CHECK_FALSE(rt.failure(key.execution));
  }
  forget_and_require_empty(rt, key.execution);
}

TEST_CASE("L01: live and replay delivery preserve order, values, sender and EOS",
          "[exchange][local_channel]")
{
  isolated_gpu_space gpu;
  rmm::cuda_stream consumer{rmm::cuda_stream::flags::non_blocking};
  bool early = false;
  SECTION("L05: attach before dispatch with a zero-row sender") {}
  SECTION("deliver before attach") { early = true; }
  stream_key const key{{0x1111'2222'3333'4444ULL, 0xAAAA'BBBB'CCCC'DDDDULL}, 1, 3, 7};
  local_exchange_runtime rt(manual_expiry_options());
  auto rec = std::make_shared<event_recorder>();
  consumer_binding binding;
  auto reg  = rt.register_attempt(key.execution);
  auto bind = [&] { binding = rt.attach(reg.handle, key.inbox(), {3, 4}, rec); };
  if (!early) { bind(); }
  auto local    = rt.open_local(reg.handle, key);
  channel& base = *local;
  std::vector<std::int64_t> const rows[]{{10, 20, 30}, {40, 50}};
  for (auto const& batch : rows) {
    base.send(gpu.make_int64_batch(batch, gpu.stream), std::nullopt);
  }
  base.finish();
  if (!early) { REQUIRE(rec->count(event_kind::end) == 1); }
  REQUIRE(rt.accept_end(reg.handle, {key.execution, 1, 4, 7}) == ingress_result::accepted);
  if (early) {
    CHECK(rt.stats().pending_events == 4);
    CHECK(rt.stats().resident_gpu_bytes >= 512);
    bind();
  }
  auto events = rec->snapshot();
  REQUIRE(events.size() == 4);
  for (std::size_t i = 0; i < 2; ++i) {
    REQUIRE(events[i].kind == event_kind::batch);
    CHECK(events[i].from == 3);
    CHECK(events[i].sequence == i);
    CHECK(read_int64_column(events[i].data, &gpu.space, consumer) == rows[i]);
    CHECK(events[i + 2].kind == event_kind::end);
    CHECK(events[i + 2].from == i + 3);
  }
  CHECK(rt.stats().pending_events == 0);
  require_retired(rt);
  events.clear();
  rec->clear();
  binding.detach();
  forget_and_require_empty(rt, key.execution);
  CHECK(gpu.bytes() == 0);
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "L02: sequence numbering, mixed/duplicate rejection, and invalid input guards",
                 "[exchange][local_channel]")
{
  local_exchange_runtime rt(manual_expiry_options());

  execution_id const attempt{0x20, 0x01};
  auto rec = std::make_shared<event_recorder>();
  auto reg = rt.register_attempt(attempt);
  // Reserved execution_id {0, 0} is rejected.
  CHECK_THROWS_AS(rt.open_local(reg.handle, {execution_id{0, 0}, 1, 0, 1}),
                  sirius::invalid_input_exception);
  auto dummy_rec = std::make_shared<event_recorder>();
  CHECK_THROWS_AS(rt.attach(reg.handle, {execution_id{0, 0}, 1, 1}, {0}, dummy_rec),
                  sirius::invalid_input_exception);

  auto binding = rt.attach(reg.handle, {attempt, 1, 1}, {0}, rec);
  auto ch      = rt.open_local(reg.handle, {attempt, 1, 0, 1});

  // Null batch and null error are refused without poisoning the attempt.
  CHECK_THROWS_AS(ch->send(nullptr), sirius::invalid_input_exception);
  CHECK_THROWS_AS(ch->fail(nullptr), sirius::invalid_input_exception);
  CHECK(rt.failure(attempt) == nullptr);
  CHECK_THROWS_AS(rt.attach(reg.handle, {attempt, 99, 1}, {0}, nullptr),
                  sirius::invalid_input_exception);

  // Explicit positions are preserved; duplicate or mixed auto/explicit throws.
  ch->send(rows({7}), 7);
  ch->send(rows({3}), 3);
  CHECK_THROWS_AS(ch->send(rows({9}), 7), sirius::invalid_input_exception);
  CHECK_THROWS_AS(ch->send(rows({9}), std::nullopt), sirius::invalid_input_exception);
  ch->finish();

  auto events = rec->snapshot();
  REQUIRE(events.size() == 3);
  CHECK(events[0].sequence == 7);
  CHECK(events[1].sequence == 3);
  CHECK(events[2].kind == event_kind::end);

  rt.forget(attempt);
  REQUIRE(rt.wait_drained(5s));
  stream.synchronize();
}

TEST_CASE("L04/L06: Q6 mixed local and remote senders converge into one logical inbox",
          "[exchange][local_channel]")
{
  isolated_gpu_space gpu;
  auto const baseline = gpu.bytes();
  rmm::cuda_stream s_local{rmm::cuda_stream::flags::non_blocking};
  rmm::cuda_stream s_remote{rmm::cuda_stream::flags::non_blocking};
  rmm::cuda_stream s_consumer{rmm::cuda_stream::flags::non_blocking};

  local_exchange_runtime rt(manual_expiry_options());

  execution_id const attempt{0x99, 0x06};
  auto reg                = rt.register_attempt(attempt);
  edge_id const edge      = 3;
  worker_t const remote_s = 100;  // CN1 remote sender (simulated via common ingress)
  worker_t const local_s  = 200;  // CN2 local sender (via local_channel)
  worker_t const recv_w   = 201;  // CN2 receiver

  auto local  = reg.handle.stream(edge, local_s, recv_w);
  auto remote = reg.handle.stream(edge, remote_s, recv_w);
  auto rec    = std::make_shared<event_recorder>();
  consumer_binding binding;
  auto attach = [&] {
    binding = rt.attach(reg.handle, local.inbox(), {remote_s, local_s}, rec);
    REQUIRE(binding.bound());
  };
  auto land = [&](std::uint64_t sequence, std::vector<std::int64_t> values) {
    auto ready = prepare_local_handoff(gpu.make_int64_batch(values, s_remote));
    REQUIRE(rt.accept_batch(reg.handle, remote, sequence, std::move(ready)) ==
            ingress_result::accepted);
  };
  auto expect_rows = [&](worker_t sender, unsigned sequence, std::vector<std::int64_t> values) {
    auto event = rec->pop_expected(event_kind::batch);
    CHECK(event.from == sender);
    CHECK(event.sequence == sequence);
    REQUIRE(event.data);
    CHECK(read_int64_column(event.data, &gpu.space, s_consumer) == values);
  };
  auto expect_end = [&](worker_t sender) {
    CHECK(rec->pop_expected(event_kind::end).from == sender);
  };
  SECTION("L04: both senders produce rows with independent sequence spaces (arrive-first & live)")
  {
    auto ch = rt.open_local(reg.handle, local);
    ch->send(gpu.make_int64_batch({11, 12}, s_local));
    land(0, {21, 22});
    attach();
    land(1, {23});
    ch->send(gpu.make_int64_batch({13}, s_local));
    ch->finish();
    REQUIRE(rt.accept_end(reg.handle, remote) == ingress_result::accepted);
    REQUIRE(rec->snapshot().size() == 6);
    expect_rows(local_s, 0, {11, 12});
    expect_rows(remote_s, 0, {21, 22});
    expect_rows(remote_s, 1, {23});
    expect_rows(local_s, 1, {13});
    expect_end(local_s);
    expect_end(remote_s);
  }

  SECTION("L06: duplicate EOS from one sender is idempotent and never finishes another sender")
  {
    attach();
    auto ch = rt.open_local(reg.handle, local);
    for (int i = 0; i < 3; ++i)
      ch->finish();
    auto first = rec->snapshot();
    REQUIRE(first.size() == 1);
    CHECK(first.front().kind == event_kind::end);
    CHECK(first.front().from == local_s);
    land(0, {55});
    for (int i = 0; i < 2; ++i)
      REQUIRE(rt.accept_end(reg.handle, remote) == ingress_result::accepted);
    REQUIRE(rec->snapshot().size() == 3);
    expect_end(local_s);
    expect_rows(remote_s, 0, {55});
    expect_end(remote_s);
  }
  CHECK(rec->snapshot().empty());
  binding.detach();

  rt.forget(attempt);
  REQUIRE(rt.wait_drained(5s));
  s_local.synchronize();
  s_remote.synchronize();
  s_consumer.synchronize();
  check_all_counters_zero(rt.stats());
  CHECK(gpu.bytes() == baseline);
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L08: illegal events fail explicitly (undeclared sender, post-EOS batch, duplicate open)",
  "[exchange][local_channel]")
{
  test_attempt_host host;
  local_exchange_runtime rt(manual_expiry_options(host));

  execution_id const attempt{0x88, 1};
  auto reg = rt.register_attempt(attempt);
  SECTION("duplicate open_local is rejected")
  {
    auto ch = rt.open_local(reg.handle, {attempt, 1, 1, 10});
    CHECK_THROWS_AS(rt.open_local(reg.handle, ch->key()), sirius::invalid_input_exception);
    rt.forget(attempt);
  }
  SECTION("protocol violations fail the receiver and report once")
  {
    auto rec   = std::make_shared<event_recorder>();
    bool rogue = false;
    SECTION("undeclared sender after attach") { rogue = true; }
    SECTION("batch after EOS from same sender") {}
    std::set<worker_t> senders{1};
    if (rogue) senders.insert(2);
    auto binding = rt.attach(reg.handle, {attempt, 1, 10}, std::move(senders), rec);
    auto ch      = rt.open_local(reg.handle, reg.handle.stream(1, rogue ? 99 : 1, 10));
    if (!rogue) ch->finish();
    CHECK_THROWS_WITH(ch->send(rows({1})),
                      Catch::Matchers::ContainsSubstring(rogue ? "sender" : "EOS"));
    REQUIRE(rec->signal().failure());
    auto report = host.require_single_report();
    CHECK(report.execution == attempt);
    CHECK(report.error == rec->signal().failure());
    rt.forget(attempt);
  }
  REQUIRE(rt.wait_drained(5s));
  stream.synchronize();
}

TEST_CASE("L16/L17: finish and send surface the exhausted budget and report it once",
          "[exchange][local_channel]")
{
  isolated_gpu_space gpu;
  test_attempt_host host;
  auto opts = manual_expiry_options(host);
  execution_id const id{0x17, 1};
  stream_key next{id, 1, 2, 10};
  std::string resource;
  SECTION("pending EOS")
  {
    opts.limits.per_inbox.max_pending_events = 1;
    resource                                 = "pending_events";
  }
  SECTION("inboxes")
  {
    opts.limits.per_attempt.max_inboxes = 1;
    ++next.edge;
    resource = "inboxes";
  }
  SECTION("sender records")
  {
    opts.limits.per_inbox.max_sender_metadata = 1;
    resource                                  = "sender_metadata";
  }
  SECTION("positions survive consumption")
  {
    opts.limits.per_inbox.max_explicit_positions = 2;
    resource                                     = "explicit_positions";
  }
  local_exchange_runtime rt(std::move(opts));
  auto reg   = rt.register_attempt(id);
  auto first = rt.open_local(reg.handle, {id, 1, 1, 10});
  if (resource == "explicit_positions") {
    auto binding = rt.attach(reg.handle, next.inbox(), {1}, std::make_shared<event_recorder>());
    first->send(gpu.batch(), 10);
    first->send(gpu.batch(), 20);
    CHECK(rt.stats().explicit_positions == 2);
    CHECK_THROWS_WITH(first->send(gpu.batch(), 30), Catch::Matchers::ContainsSubstring(resource));
  } else {
    auto other = rt.open_local(reg.handle, next);
    first->finish();
    CHECK(rt.stats().inboxes == 1);
    CHECK(rt.stats().sender_metadata == 1);
    CHECK(rt.stats().pending_events == 1);
    CHECK_THROWS_WITH(other->finish(), Catch::Matchers::ContainsSubstring(resource));
  }
  CHECK(host.require_single_report().error == rt.failure(id));
  CHECK(rt.stats().pending_events == 0);
  forget_and_require_empty(rt, id);
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "L24: enqueue exception rolls back budget accounting and preserves original error",
                 "[exchange][local_channel]")
{
  test_attempt_host host;

  auto opts                    = manual_expiry_options(host);
  opts.hooks.on_before_enqueue = [](inbox_key const&, worker_t, bool) {
    throw std::runtime_error("injected queue allocation fault");
  };
  local_exchange_runtime rt(std::move(opts));

  execution_id const attempt{0x24, 1};
  auto ch = rt.open_local(rt.register_attempt(attempt).handle, {attempt, 1, 1, 10});
  auto b  = rows({1, 2, 3});
  std::weak_ptr<cucascade::data_batch> w = b;

  CHECK_THROWS_WITH(ch->send(std::move(b)),
                    Catch::Matchers::ContainsSubstring("injected queue allocation fault"));
  CHECK(w.expired());
  check_no_queued_data(rt.stats());
  REQUIRE(rt.failure(attempt) != nullptr);
  CHECK_THAT(error_text(rt.failure(attempt)),
             Catch::Matchers::ContainsSubstring("injected queue allocation fault"));
  host.require_single_report();

  forget_and_require_empty(rt, attempt);
  check_released();
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L26: in-flight callback paused across request_cancel() and forget() never publishes and drains "
  "safely",
  "[exchange][local_channel][lifetime]")
{
  bool replay = false;
  SECTION("Place A: selected inbox pauses before the terminal gate") {}
  SECTION("Place B: consumer pauses in on_batch(0) and skips queued batch 1") { replay = true; }
  test_gate gate;
  test_attempt_host host;
  auto opts = manual_expiry_options(host);
  auto rec  = std::make_shared<event_recorder>();
  if (replay) {
    rec->on_batch_hook = [&](auto, auto, auto const&) { gate.arrive_and_wait(); };
  } else {
    opts.hooks.on_before_inbox_publish = [&](auto const&, auto, bool) { gate.arrive_and_wait(); };
  }
  local_exchange_runtime rt(std::move(opts));
  stream_key const key{{0x26, 1}, 1, 1, 10};
  auto reg = rt.register_attempt(key.execution);
  auto ch  = rt.open_local(reg.handle, key);
  consumer_binding binding;
  auto batch                                 = rows({123, 456});
  std::weak_ptr<cucascade::data_batch> first = batch, second;
  if (replay) {
    ch->send(std::move(batch));
    auto next = rows({2});
    second    = next;
    ch->send(std::move(next));
    ch->finish();
  } else
    binding = rt.attach(reg.handle, key.inbox(), {1}, rec);
  auto task             = std::async(std::launch::async, [&] {
    if (replay)
      binding = rt.attach(reg.handle, key.inbox(), {1}, rec);
    else
      ch->send(std::move(batch));
  });
  absl::Cleanup unblock = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  host.mark_ended(key.execution);
  REQUIRE(reg.cancel.request_cancel());
  rt.forget(key.execution);
  CHECK(rec->signal().failure());
  CHECK(rt.stats().active_attempts == 0);
  CHECK(rt.stats().draining_attempts == 1);
  CHECK_FALSE(rt.wait_drained(30ms));
  CHECK_FALSE(first.expired());
  if (replay) {
    CHECK(wait_until_ready([&] { return second.expired(); }));
    CHECK(rt.stats().in_flight_callbacks == 1);
  } else
    CHECK(rt.stats().in_flight_deliveries == 1);
  std::move(unblock).Invoke();
  if (replay) {
    REQUIRE_NOTHROW(task.get());
  } else {
    CHECK_THROWS_WITH(task.get(), Catch::Matchers::ContainsSubstring("host cancelled attempt"));
  }
  REQUIRE(rt.wait_drained(5s));
  CHECK(rec->selected_batches.load() == static_cast<unsigned>(replay));
  CHECK(rec->snapshot().empty());
  CHECK(rec->signal().failure());
  CHECK(first.expired());
  check_all_counters_zero(rt.stats());
  check_released();
}

TEST_CASE(
  "L27: concurrent request_cancel() vs final EOS race always terminates cleanly with zero leaks",
  "[exchange][local_channel]")
{
  isolated_gpu_space gpu;
  auto const baseline = gpu.bytes();
  local_exchange_runtime rt(manual_expiry_options());

  for (std::uint64_t iter = 1; iter <= 8; ++iter) {
    execution_id const attempt{0x27, iter};
    auto reg = rt.register_attempt(attempt);
    recording_endpoint endpoint;
    endpoint.attach(rt, reg.handle, reg.handle.stream(1, 1, 10));
    auto ch = rt.open_local(reg.handle, {attempt, 1, 1, 10});
    ch->send(gpu.batch());

    auto cancel = reg.cancel;
    auto cause  = cancel.cancellation_error();
    run_together([&] { ch->finish(); }, [&] { cancel.request_cancel(); });

    REQUIRE(endpoint.sink->signal().failure() == cause);
    CHECK(rt.failure(attempt) == cause);
    CHECK(endpoint.sink->count(event_kind::end) <= 1);
    endpoint.sink->clear();
    endpoint.binding.detach();
    forget_and_require_empty(rt, attempt);
  }

  gpu.stream.synchronize();
  CHECK(gpu.bytes() == baseline);
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Failure of an existing attempt does not need a fallible host lookup",
                 "[exchange][local_channel][failure_gate]")
{
  test_attempt_host host;
  bool unavailable           = false;
  auto opts                  = manual_expiry_options(host);
  opts.host.is_attempt_ended = [&](execution_id) {
    if (unavailable) { throw std::bad_alloc{}; }
    return false;
  };
  local_exchange_runtime rt(std::move(opts));
  execution_id const id{49, 1};
  auto reg = rt.register_attempt(id);
  live_stream live(rt, reg.handle, {id, 1, 1, 1});
  live.sender->send(rows({1}));
  auto cause  = make_error("upstream failed");
  unavailable = true;
  CHECK_THROWS_AS(rt.open_local(reg.handle, {id, 2, 1, 1}), std::bad_alloc);
  CHECK(rt.stats().opened_local_channels == 1);
  CHECK_THROWS_AS(live.sender->finish(), std::bad_alloc);
  SECTION("sender failure")
  {
    CHECK_NOTHROW(live.sender->fail(cause));
    CHECK(host.require_single_report().error == cause);
  }
  SECTION("host stop")
  {
    auto cancel = reg.cancel;
    cause       = cancel.cancellation_error();
    CHECK(cancel.request_cancel());
    CHECK(host.reports().empty());
  }
  unavailable = false;
  live.sender->finish();
  CHECK(rt.failure(id) == cause);
  CHECK(live.sink->count(event_kind::batch) == 1);
  CHECK(live.sink->count(event_kind::end) == 0);
  CHECK(live.sink->signal().failure());
  CHECK(live.sink->signal().failure() == cause);
}

TEST_CASE("L28: repeated fail/stop/forget are idempotent and preserve the first error",
          "[exchange][local_channel]")
{
  test_attempt_host host;
  local_exchange_runtime rt(manual_expiry_options(host));

  execution_id const attempt{0x28, 1};
  auto reg = rt.register_attempt(attempt);
  live_stream live(rt, reg.handle, {attempt, 1, 1, 10});

  auto const first = make_error("first root cause");
  live.sender->fail(first);
  live.sender->fail(make_error("second error"));
  reg.cancel.request_cancel();
  reg.cancel.request_cancel();
  CHECK(rt.failure(attempt) == first);
  REQUIRE(live.sink->snapshot().empty());
  CHECK(live.sink->signal().failure() == first);
  CHECK(host.require_single_report().error == first);

  host.mark_ended(attempt);
  rt.forget(attempt);
  forget_and_require_empty(rt, attempt);
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L29: early consumer detach drops future arrivals for that inbox without hurting siblings",
  "[exchange][local_channel]")
{
  local_exchange_runtime rt(manual_expiry_options());

  execution_id const attempt{0x29, 1};
  auto rec_a  = std::make_shared<event_recorder>();
  auto rec_b  = std::make_shared<event_recorder>();
  auto reg    = rt.register_attempt(attempt);
  auto bind_a = rt.attach(reg.handle, {attempt, 1, 10}, {1}, rec_a);
  auto bind_b = rt.attach(reg.handle, {attempt, 2, 11}, {1}, rec_b);
  auto ch_a   = rt.open_local(reg.handle, {attempt, 1, 1, 10});
  auto ch_b   = rt.open_local(reg.handle, {attempt, 2, 1, 11});

  ch_a->send(rows({1}));
  REQUIRE(rec_a->count(event_kind::batch) == 1);

  // Consumer A detaches early (e.g. Limit satisfied).
  bind_a.detach();
  CHECK_FALSE(bind_a.bound());

  // Subsequent deliveries to A are dropped immediately and never accumulate.
  auto late_a                                    = rows({2, 3, 4});
  std::weak_ptr<cucascade::data_batch> late_weak = late_a;
  CHECK_NOTHROW(ch_a->send(std::move(late_a)));
  CHECK_NOTHROW(ch_a->finish());
  CHECK(late_weak.expired());
  CHECK(rt.stats().pending_events == 0);
  require_retired(rt);
  CHECK(rec_a->count(event_kind::batch) == 1);

  // Sibling inbox B continues completely unaffected!
  ch_b->send(rows({99}));
  ch_b->finish();
  REQUIRE(rec_b->snapshot().size() == 2);
  CHECK(read_int64_column(rec_b->snapshot()[0].data, &gpu.space, stream) ==
        std::vector<std::int64_t>{99});
  CHECK(rec_b->snapshot()[1].kind == event_kind::end);

  rec_a->clear();
  rec_b->clear();
  bind_b.detach();
  rt.forget(attempt);
  REQUIRE(rt.wait_drained(5s));
  check_released();
  check_all_counters_zero(rt.stats());
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L30: late open/attach/batch/EOS after host terminal decision never recreate state",
  "[exchange][local_channel]")
{
  test_attempt_host host;
  local_exchange_runtime rt(manual_expiry_options(host));

  execution_id const attempt{0x30, 1};
  auto reg = rt.register_attempt(attempt);
  std::unique_ptr<local_channel> ch;
  bool stop = false;
  SECTION("cancelled before first dispatch") {}
  SECTION("forgotten without stop") { ch = rt.open_local(reg.handle, {attempt, 1, 1, 10}); }
  SECTION("stopped and forgotten")
  {
    ch   = rt.open_local(reg.handle, {attempt, 1, 1, 10});
    stop = true;
  }
  if (ch) { ch->send(gpu.batch()); }
  host.mark_ended(attempt);
  if (ch) {
    if (stop) { reg.cancel.request_cancel(); }
    forget_and_require_empty(rt, attempt);
    check_stale_channel(*ch, gpu.batch());
  }
  auto rec = std::make_shared<event_recorder>();
  CHECK_THROWS_AS(rt.open_local(reg.handle, {attempt, 2, 1, 11}), sirius::invalid_input_exception);
  CHECK_THROWS_AS(rt.attach(reg.handle, {attempt, 1, 10}, {1}, rec),
                  sirius::invalid_input_exception);
  auto batch                                  = rows({3});
  std::weak_ptr<cucascade::data_batch> queued = batch;
  CHECK(rt.accept_batch(reg.handle, {attempt, 1, 9, 10}, 0, {std::move(batch)}) ==
        ingress_result::dropped_ended);
  CHECK(queued.expired());
  CHECK(rt.accept_end(reg.handle, {attempt, 1, 9, 10}) == ingress_result::dropped_ended);
  if (!ch) {
    check_empty_registration(rt);
    REQUIRE(rt.forget_if_current(reg.handle));
  }
  check_all_counters_zero(rt.stats());
  check_released();
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L31: failed attempt retry with new 128-bit attempt ID and sibling attempt stay isolated",
  "[exchange][local_channel]")
{
  test_attempt_host host;
  local_exchange_runtime rt(manual_expiry_options(host));

  execution_id const attempt_1{0x31, 1};
  execution_id const attempt_2{0x31, 2};  // retry of same query with fresh attempt ID
  execution_id const sibling{0x31, 3};

  auto sibling_reg = rt.register_attempt(sibling);
  live_stream peer(rt, sibling_reg.handle, {sibling, 1, 1, 10});

  auto ch1 = rt.open_local(rt.register_attempt(attempt_1).handle, {attempt_1, 1, 1, 10});
  ch1->send(rows({111}));
  ch1->fail(make_error("attempt 1 failed"));
  host.mark_ended(attempt_1);
  rt.forget(attempt_1);
  REQUIRE(rt.wait_drained(5s));

  // Retry uses the exact same edge/sender/receiver with a new execution_id and succeeds cleanly.
  auto reg = rt.register_attempt(attempt_2);
  live_stream retry(rt, reg.handle, {attempt_2, 1, 1, 10});
  auto verify = [&](live_stream& live, std::int64_t row) {
    live.sender->send(rows({row}));
    live.sender->finish();
    auto const events = live.sink->snapshot();
    REQUIRE(events.size() == 2);
    REQUIRE(events.front().kind == event_kind::batch);
    CHECK(read_int64_column(events.front().data, &gpu.space, stream) ==
          std::vector<std::int64_t>{row});
    CHECK(events.back().kind == event_kind::end);
  };
  verify(retry, 222);
  verify(peer, 333);
  for (auto* live : {&retry, &peer}) {
    live->sink->clear();
    live->binding.detach();
  }
  rt.forget(attempt_2);
  rt.forget(sibling);
  REQUIRE(rt.wait_drained(5s));
  stream.synchronize();
  check_all_counters_zero(rt.stats());
}

}  // namespace
