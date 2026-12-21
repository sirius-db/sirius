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

TEST_CASE_METHOD(exchange_gpu_test,
                 "Failure notification never waits for another owner's mutable acquisition",
                 "[exchange][local_channel][failure_gate]")
{
  test_attempt_host host;
  auto opts = manual_expiry_options(host);
  local_exchange_runtime rt(std::move(opts));
  execution_id const id{49, 2};
  auto reg     = rt.register_attempt(id);
  auto ch      = rt.open_local(reg.handle, {id, 1, 1, 1});
  auto rec     = std::make_shared<event_recorder>();
  auto binding = rt.attach(reg.handle, {id, 2, 1}, {1}, rec);
  auto src     = rows({42});
  stream.synchronize();
  parked_reader gate{stream, src};
  std::future<void> mut, failed;
  absl::Cleanup unblock = [&] { gate.open(); };
  ch->send(src);
  mut = std::async(std::launch::async, [&] { (void)src->to_mutable(); });
  // to_mutable takes a third reference before synchronizing under the reader-events mutex.
  REQUIRE(wait_until_ready([&] { return src.use_count() >= 3; }, 2s));
  REQUIRE(mut.wait_for(50ms) == std::future_status::timeout);
  auto cause = make_error("cancel");
  failed     = std::async(std::launch::async, [&] { ch->fail(cause); });
  CHECK(failed.wait_for(2s) == std::future_status::ready);
  CHECK(rt.failure(id) == cause);
  CHECK(rec->signal().failure());
  host.require_single_report();
  std::move(unblock).Invoke();
  mut.get();
  failed.get();
  REQUIRE_FALSE(gate.timed_out.load());
  forget_and_require_empty(rt, id);
}

TEST_CASE("Failure payload disposal stays off forget and is included in drain",
          "[exchange][local_channel][failure_gate]")
{
  test_gate release;
  auto opts = manual_expiry_options();
  stream_key const key{{49, 22}, 1, 1, 1}, peer{{49, 23}, 1, 1, 1};
  std::atomic<bool> first_report{false}, peer_report{false};
  bool reporting = false;
  SECTION("no host callback") {}
  SECTION("a pending exception destructor does not delay other reports")
  {
    reporting                  = true;
    opts.host.on_attempt_error = [&](exchange_error_report const& r) {
      if (r.execution == key.execution) first_report = true;
      if (r.execution == peer.execution) peer_report = true;
    };
  }
  local_exchange_runtime rt(std::move(opts));
  auto reg      = rt.register_attempt(key.execution);
  auto channel  = rt.open_local(reg.handle, key);
  auto cancel   = reg.cancel;
  auto resource = std::shared_ptr<void>(nullptr, [&](void*) { release.block_release(); });
  channel->fail(std::make_exception_ptr(std::move(resource)));
  CHECK_FALSE(cancel.request_cancel());
  if (reporting) REQUIRE(wait_atomic(first_report));
  auto forget           = std::async(std::launch::async, [&] { rt.forget(key.execution); });
  absl::Cleanup unblock = [&] { release.release(); };
  REQUIRE(release.wait_until_entered());
  REQUIRE(forget.wait_for(2s) == std::future_status::ready);
  CHECK_FALSE(rt.wait_drained(0ms));
  CHECK_FALSE(cancel.request_cancel());
  if (reporting) {
    rt.open_local(rt.register_attempt(peer.execution).handle, peer)
      ->fail(make_error("independent error"));
    REQUIRE(wait_atomic(peer_report, 2s));
    rt.forget(peer.execution);
  }
  std::move(unblock).Invoke();
  forget.get();
  REQUIRE(rt.wait_drained(5s));
  CHECK_FALSE(release.timed_out.load());
  check_all_counters_zero(rt.stats());
}

TEST_CASE("Blocked reports and diagnostics cannot keep an unrelated inbox quota",
          "[exchange][local_channel][failure_gate]")
{
  bool diagnostic = GENERATE(false, true);
  CAPTURE(diagnostic);
  auto opts                           = manual_expiry_options();
  opts.background                     = make_exchange_background();
  opts.limits.per_runtime.max_inboxes = 1;
  test_gate gate;
  std::atomic<int> reports{};
  stream_key slow{{880, 1}, 1, 1, 2}, peer{{880, 2}, 1, 1, 2}, fresh{{880, 3}, 1, 1, 2};
  if (!diagnostic)
    opts.host.on_attempt_error = [&](exchange_error_report const& report) {
      if (report.execution == slow.execution)
        gate.block_release();
      else
        ++reports;
    };
  local_exchange_runtime a(opts), b(opts);
  absl::Cleanup resume = [&] { gate.release(); };
  auto first_reg       = a.register_attempt(slow.execution);
  REQUIRE(a.accept_end(first_reg.handle, slow) == ingress_result::accepted);
  auto channel = a.open_local(first_reg.handle, slow);
  if (diagnostic) {
    auto resource = std::shared_ptr<void>(nullptr, [&](void*) { gate.block_release(); });
    channel->fail(std::make_exception_ptr(std::move(resource)));
    a.forget(slow.execution);
  } else
    channel->fail(make_error("report"));
  REQUIRE(gate.wait_until_entered());
  if (!diagnostic) a.forget(slow.execution);
  CHECK_FALSE(a.wait_drained(0ms));
  CHECK(a.stats().inboxes == (diagnostic ? 0 : 1));
  auto peer_reg = b.register_attempt(peer.execution);
  REQUIRE(b.accept_end(peer_reg.handle, peer) == ingress_result::accepted);
  b.open_local(peer_reg.handle, peer)->fail(make_error("peer"));
  forget_and_require_empty(b, peer.execution);
  REQUIRE(b.accept_end(b.register_attempt(fresh.execution).handle, fresh) ==
          ingress_result::accepted);
  forget_and_require_empty(b, fresh.execution);
  std::move(resume).Invoke();
  REQUIRE(a.wait_drained(2s));
  CHECK_FALSE(gate.timed_out.load());
  CHECK(reports.load() <= 1);
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L32: runtime shutdown wakes waiters, drains in-flight callbacks, and returns GPU pool",
  "[exchange][local_channel][lifetime]")
{
  test_gate callback;

  local_exchange_runtime::options opts;
  opts.expiry_poll_interval = 10ms;
  opts.background           = make_exchange_background(2);
  local_exchange_runtime rt(std::move(opts));

  execution_id const a{0x32, 1};
  execution_id const b{0x32, 2};
  auto third_reg = rt.register_attempt(execution_id{0x32, 3});

  // Attempt A has buffered unattached GPU batch.
  auto ch_a = rt.open_local(rt.register_attempt(a).handle, {a, 1, 1, 10});
  auto ba   = rows({1, 2, 3, 4});
  std::weak_ptr<cucascade::data_batch> wa = ba;
  ch_a->send(std::move(ba));

  // Attempt B has an active paused consumer callback.
  auto reg                                = rt.register_attempt(b);
  auto ch_b                               = rt.open_local(reg.handle, {b, 1, 1, 10});
  auto bb                                 = rows({5, 6});
  std::weak_ptr<cucascade::data_batch> wb = bb;
  ch_b->send(std::move(bb));

  auto rec_b           = std::make_shared<event_recorder>();
  rec_b->on_batch_hook = [&](worker_t, std::uint64_t, cucascade::data_batch const&) {
    callback.arrive_and_wait();
  };
  auto attach_fut =
    std::async(std::launch::async, [&] { return rt.attach(reg.handle, {b, 1, 10}, {1}, rec_b); });
  std::future<void> shutdown_fut;
  absl::Cleanup unblock = [&] { callback.release(); };
  REQUIRE(callback.wait_until_entered());

  // Both permits are occupied. A capacity notification (including a grant
  // from releasing A) is not enough: the waiter must observe a terminal bit.
  auto third  = third_reg.handle.stream(1, 1, 10);
  auto sender = rt.open_local(third_reg.handle, third);
  capacity_waiter waiting{third_reg.handle};
  auto input = gpu.batch();
  REQUIRE(sender->try_send(input, std::nullopt, &waiting) == ingress_result::would_block);
  REQUIRE(input);
  input.reset();
  auto observe = [](auto signal) {
    // The task owns only its signal and promises. A missed shutdown broadcast
    // fails the bounded check without making future destruction wait forever.
    std::promise<void> started;
    auto sampled = started.get_future();
    std::packaged_task<bool()> task([s = std::move(signal), ready = std::move(started)]() mutable {
      auto version = s.snapshot();
      ready.set_value();
      if (version & detail::cancellation_word::terminal) return false;
      do {
        s.wait(version);
        version = s.snapshot();
      } while (!(version & detail::cancellation_word::terminal));
      return true;
    });
    auto result = task.get_future();
    std::thread(std::move(task)).detach();
    sampled.get();
    return result;
  };
  auto downstream = observe(rec_b->signal());
  auto capacity   = observe(std::move(waiting));
  shutdown_fut    = std::async(std::launch::async, [&] { rt.shutdown(); });
  for (auto* result : {&downstream, &capacity}) {
    REQUIRE(result->wait_for(2s) == std::future_status::ready);
    REQUIRE(result->get());
  }
  REQUIRE(wait_until_ready([&] { return wa.expired(); }));
  CHECK_THAT(error_text(rec_b->signal().failure()),
             Catch::Matchers::ContainsSubstring("shut down"));
  CHECK(rec_b->selected_batches == 1);
  CHECK_FALSE(wb.expired());
  CHECK(shutdown_fut.wait_for(0ms) == std::future_status::timeout);

  std::move(unblock).Invoke();
  auto bind_b = attach_fut.get();
  REQUIRE(shutdown_fut.wait_for(5s) == std::future_status::ready);
  shutdown_fut.get();

  // Surviving handles refuse all operations after shutdown with consistent shutdown errors.
  auto shutdown = [](auto operation) {
    CHECK_THROWS_MATCHES(
      operation(),
      sirius::internal_exception,
      Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring("shut down")));
  };
  shutdown([&] { (void)rt.open_local(third_reg.handle, third); });
  shutdown([&] { (void)rt.attach(third_reg.handle, third.inbox(), {1}, rec_b); });
  shutdown([&] { ch_a->send(rows({9})); });
  shutdown([&] { ch_a->finish(); });

  rec_b->clear();
  bind_b.detach();
  CHECK(wb.expired());
  check_released();
  check_all_counters_zero(rt.stats());
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Attempt generation, stale handles and terminal lookups",
                 "[exchange][local_channel][audit][lifetime]")
{
  SECTION("stale local_channel cannot resurrect forgotten attempt or touch a reused execution_id")
  {
    // Observe reports without supplying any host terminal history.
    {
      test_attempt_host host;
      auto opts                  = manual_expiry_options();
      opts.host.on_attempt_error = host.callbacks().on_attempt_error;
      local_exchange_runtime rt(std::move(opts));

      execution_id const ex{0x9e, 4};
      auto ch_gen1 = rt.open_local(rt.register_attempt(ex).handle, {ex, 1, 1, 10});
      forget_and_require_empty(rt, ex);

      check_stale_channel(*ch_gen1, rows({1}));
      CHECK(host.reports().empty());
      check_all_counters_zero(rt.stats());

      // Even if the same execution_id is later opened again (gen2), stale ch_gen1 cannot inject
      // batches, EOS, or errors into gen2!
      auto rec_gen2 = std::make_shared<event_recorder>();
      auto reg      = rt.register_attempt(ex);
      auto bind2    = rt.attach(reg.handle, {ex, 1, 10}, {1}, rec_gen2);
      auto ch_gen2  = rt.open_local(reg.handle, {ex, 1, 1, 10});

      check_stale_channel(*ch_gen1, rows({777}));
      CHECK(rec_gen2->count(event_kind::batch) == 0);
      CHECK(rec_gen2->count(event_kind::end) == 0);
      CHECK(!rec_gen2->signal().failure());
      CHECK(rt.failure(ex) == nullptr);
      CHECK(host.reports().empty());

      // Gen2 channel still delivers normally.
      ch_gen2->send(rows({888}));
      ch_gen2->finish();
      CHECK(rec_gen2->count(event_kind::batch) == 1);
      CHECK(rec_gen2->count(event_kind::end) == 1);

      rec_gen2->clear();
      bind2.detach();
      forget_and_require_empty(rt, ex);
    }

    // Subcase 2: repeated concurrent race between ch->finish() and rt.forget() without host
    // terminal history never leaves a resurrected attempt or queued EOS after wait_drained().
    {
      local_exchange_runtime rt(manual_expiry_options());

      for (std::uint64_t round = 0; round < 64; ++round) {
        execution_id const ex{0x9e, 100 + round};
        auto ch = rt.open_local(rt.register_attempt(ex).handle, {ex, 1, 1, 10});
        run_together([&] { ch->finish(); }, [&] { rt.forget(ex); });
        REQUIRE(rt.wait_drained(5s));
        check_all_counters_zero(rt.stats());
      }
    }
  }

  SECTION("surviving channel invokes zero host callbacks after runtime destruction & waits")
  {
    // Subcase A: surviving channel after runtime destruction (and adapter destruction!).
    {
      auto adapter = std::make_shared<int>(42);
      std::atomic<unsigned> calls{};
      auto opts                  = manual_expiry_options();
      opts.host.is_attempt_ended = [&, owner = std::weak_ptr{adapter}](execution_id) {
        ++calls;
        return owner.expired();
      };
      opts.host.attempt_deadline = [&](execution_id) -> std::optional<steady_tp> {
        ++calls;
        return std::nullopt;
      };
      opts.host.on_attempt_error = [&](auto const&) { ++calls; };
      opts.now                   = [&] {
        ++calls;
        return std::chrono::steady_clock::now();
      };

      std::unique_ptr<sirius::exchange::local_channel> ch;
      {
        local_exchange_runtime rt(std::move(opts));
        ch = rt.open_local(rt.register_attempt(execution_id{0x9e, 30}).handle,
                           {execution_id{0x9e, 30}, 1, 1, 10});
      }
      // Destroy the simulated host adapter right after runtime destruction.
      adapter.reset();
      calls = 0;

      CHECK_THROWS_WITH(ch->finish(), Catch::Matchers::ContainsSubstring("shut down"));
      CHECK_THROWS_WITH(ch->send(rows({1})), Catch::Matchers::ContainsSubstring("shut down"));
      CHECK_NOTHROW(ch->fail(make_error("late fail after destroy")));

      CHECK(calls == 0);
    }

    // Subcase B: shutdown() waits for an already in-flight host callback before returning.
    {
      test_gate host_lookup;
      std::atomic<bool> block_next{false};
      std::atomic<int> calls_after_shutdown{0};
      std::atomic<bool> shutdown_returned{false};

      auto opts                  = manual_expiry_options();
      opts.host.is_attempt_ended = [&](execution_id) {
        if (shutdown_returned.load(std::memory_order_acquire)) {
          calls_after_shutdown.fetch_add(1, std::memory_order_relaxed);
        }
        if (block_next.exchange(false, std::memory_order_acq_rel)) {
          host_lookup.arrive_and_wait();
        }
        return false;
      };
      local_exchange_runtime rt(std::move(opts));
      auto ch = rt.open_local(rt.register_attempt(execution_id{0x9e, 31}).handle,
                              {execution_id{0x9e, 31}, 1, 1, 10});

      block_next.store(true, std::memory_order_release);
      std::future<void> sd_fut;
      auto finish_fut       = std::async(std::launch::async, [&] {
        try {
          ch->finish();
        } catch (std::exception const&) {
        }
      });
      absl::Cleanup unblock = [&] { host_lookup.release(); };
      REQUIRE(host_lookup.wait_until_entered());

      sd_fut = std::async(std::launch::async, [&] {
        rt.shutdown();
        shutdown_returned.store(true, std::memory_order_release);
      });
      REQUIRE(wait_until_ready([&] { return rt.stats().active_attempts == 0; }, 2s));
      CHECK(sd_fut.wait_for(0ms) == std::future_status::timeout);

      std::move(unblock).Invoke();
      sd_fut.get();
      finish_fut.get();
      CHECK_THROWS_WITH(ch->finish(), Catch::Matchers::ContainsSubstring("shut down"));
      CHECK(calls_after_shutdown.load() == 0);
    }
  }

  check_released();
}

TEST_CASE(
  "A pending view copy pins its forgotten generation but cannot publish into its replacement",
  "[exchange][local_channel][lifetime]")
{
  isolated_gpu_space gpu;
  auto const baseline = gpu.bytes();
  rmm::cuda_stream copy_stream{rmm::cuda_stream::flags::non_blocking};
  test_attempt_host host;
  local_exchange_runtime rt(manual_expiry_options(host));
  auto host_only = GENERATE(false, true);
  stream_key const key{{49, 5}, 1, 1, 10};
  auto reg    = rt.register_attempt(key.execution);
  auto old    = rt.open_local(reg.handle, key);
  auto source = gpu.batch(42);
  test_signal producing;
  gpu.stream.synchronize();
  std::atomic<bool> illegal_destroy{false};
  cuda_delay_gate gate{copy_stream};
  auto sending          = std::async(std::launch::async, [&] {
    auto view = make_thread_bound_view_batch(source, gpu.space, gpu.stream, illegal_destroy);
    return old->try_send_from([&] {
      producing.signal();
      return sirius::test::producer_copy(std::move(view), gpu.space, copy_stream);
    });
  });
  absl::Cleanup unblock = [&] { gate.open(); };
  REQUIRE(wait_atomic(gate.entered));
  REQUIRE(producing.wait(2s));
  std::unique_ptr<local_channel> fresh;
  auto rec = std::make_shared<event_recorder>();
  consumer_binding binding;
  if (host_only) {
    host.mark_ended(key.execution);
  } else {
    reg.cancel.request_cancel();
    rt.forget(key.execution);
    CHECK_FALSE(rt.wait_drained(20ms));
    auto replacement = rt.register_attempt(key.execution);
    fresh            = rt.open_local(replacement.handle, key);
    binding          = rt.attach(replacement.handle, key.inbox(), {key.sender}, rec);
  }
  CHECK(rt.stats().resident_gpu_bytes == 0);
  std::move(unblock).Invoke();
  auto stopped = sending.get();
  if (host_only)
    CHECK(stopped == ingress_result::dropped_ended);
  else
    CHECK((stopped == ingress_result::dropped_ended || stopped == ingress_result::failed));
  CHECK_FALSE(gate.timed_out.load());
  CHECK_FALSE(illegal_destroy.load());
  REQUIRE(rt.wait_drained(5s));
  CHECK(rt.stats().resident_gpu_bytes == 0);
  CHECK(rec->snapshot().empty());
  if (fresh) {
    fresh->finish();
    CHECK(rec->count(event_kind::end) == 1);
  } else {
    CHECK(rt.stats().inboxes == 0);
    CHECK(rt.stats().pending_events == 0);
  }
  source.reset();
  forget_and_require_empty(rt, key.execution);
  gpu.stream.synchronize();
  CHECK(gpu.bytes() == baseline);
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Sender failure keeps the in-flight delivery alive through GPU release",
                 "[exchange][local_channel][audit][lifetime]")
{
  SECTION("exception unwind keeps in-flight delivery guard across GPU batch destruction")
  {
    execution_id const attempt{0x9e, 3};
    test_gate deadline;
    auto opts                  = manual_expiry_options();
    opts.host.attempt_deadline = [&](execution_id) -> std::optional<steady_tp> {
      deadline.arrive_and_wait();
      throw std::bad_alloc{};
    };
    local_exchange_runtime rt(std::move(opts));
    auto ch = rt.open_local(rt.register_attempt(attempt).handle, {attempt, 1, 1, 10});
    check_delivery_unwind(
      rt, attempt, deadline, gpu, [&](auto batch) { ch->send(std::move(batch)); });
  }
  SECTION(
    "unrecoverable ingress failure (oversized batch, undeclared sender, post-EOS batch) "
    "propagates failure and blocks sibling EOS before waiting on parked GPU reader event")
  {
    enum class rejection { oversized, undeclared, post_eos };
    auto mode = GENERATE(rejection::oversized, rejection::undeclared, rejection::post_eos);
    CAPTURE(mode);
    test_attempt_host host;
    auto opts                                    = manual_expiry_options(host);
    opts.limits.per_inbox.max_resident_gpu_bytes = mode == rejection::oversized ? 128 : 4096;
    local_exchange_runtime rt(std::move(opts));
    auto reg  = rt.register_attempt({0x9f, 10 + static_cast<unsigned>(mode)});
    auto main = reg.handle.stream(1, 1, 1), peer = reg.handle.stream(2, 1, 1);
    recording_endpoint sibling, receiver;
    sibling.attach(rt, reg.handle, peer);
    auto ch_sib = rt.open_local(reg.handle, peer);
    if (mode == rejection::undeclared) {
      receiver.attach(rt, reg.handle, main);
      main.sender = 99;
    }
    auto ch = rt.open_local(reg.handle, main);
    if (mode == rejection::post_eos) ch->finish();

    auto src = rows({42});
    stream.synchronize();
    parked_reader gate{stream, src};
    std::weak_ptr<cucascade::data_batch> last = src;
    auto sending          = std::async(std::launch::async, [&] { ch->send(std::move(src)); });
    absl::Cleanup unblock = [&] { gate.open(); };
    REQUIRE(wait_until_ready([&] { return last.expired(); }, 2s));
    auto cause = rt.failure(main.execution);
    REQUIRE(cause);
    CHECK(host.require_single_report().error == cause);
    CHECK(sibling.sink->signal().failure() == cause);
    ch_sib->finish();
    CHECK(sibling.sink->count(event_kind::end) == 0);
    CHECK(sending.wait_for(0ms) == std::future_status::timeout);
    std::move(unblock).Invoke();
    CHECK_THROWS_AS(sending.get(), std::exception);
    CHECK_FALSE(gate.timed_out.load());
    receiver.binding.detach();
    sibling.binding.detach();
    forget_and_require_empty(rt, main.execution);
  }

  check_released();
}

}  // namespace
