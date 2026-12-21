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

#include "exchange/local_channel.hpp"
#include "exchange_gpu_test_utils.hpp"
#include "local_exchange_fault_utils.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <array>
#include <future>
#include <optional>
#include <utility>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

TEST_CASE("Explicit live and replay delivery allocate no host storage for the handoff",
          "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  isolated_gpu_space gpu;
  std::array<std::shared_ptr<cucascade::data_batch>, 2> slots;
  std::optional<fault> measure;
  std::size_t count = 0;
  bool live         = false;
  SECTION("live delivery includes one existing inbox node") { live = true; }
  SECTION("replay of a preallocated node") {}
  auto opts = manual_expiry_options();
  if (live) {
    opts.hooks.on_before_enqueue = [&](auto const&, worker_t, bool) {
      if (count == 1) measure.emplace(fault::every_allocation_scope, 0);
    };
  }
  local_exchange_runtime rt(std::move(opts));
  stream_key const key{{101, 104}, 1, 1, 2};
  auto reg         = rt.register_attempt(key.execution);
  auto channel     = rt.open_local(reg.handle, key);
  auto adapter     = std::make_shared<offer_receiver>();
  adapter->receive = [&](batch_offer& offer) {
    if (!offer.commit_to(slots.at(count))) throw std::logic_error("slot unavailable");
    if (++count == 1 && !live) {
      // Start after registration, before the drain selects the next buffered node.
      measure.emplace(fault::every_allocation_scope, 1);
    }
  };
  consumer_binding binding;
  if (live) binding = rt.attach(reg.handle, key.inbox(), {1}, adapter);
  channel->send(gpu.batch(1));
  channel->send(gpu.batch(2));
  if (!live) binding = rt.attach(reg.handle, key.inbox(), {1}, adapter);
  auto const allocations = measure ? measure->stop() : SIZE_MAX;
  CHECK(allocations == (live ? 1 : 0));
  REQUIRE(count == 2);
  CHECK_FALSE(rt.failure(key.execution));
  CHECK(rt.stats().retained_batches == 0);
  forget_and_require_empty(rt, key.execution);
}

struct sender_faults : exchange_gpu_test {
  using fault = sirius::test::scoped_host_allocation_fault;
  sender_faults() { REQUIRE(fault::available()); }
};

TEST_CASE_METHOD(
  sender_faults,
  "consumer_binding::detach() allocates zero bytes and drops concurrent GPU sends",
  "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  {
    test_gate gate;
    auto opts                          = manual_expiry_options();
    opts.hooks.on_before_inbox_publish = [&](auto const&, worker_t, bool) {
      gate.arrive_and_wait();
    };
    local_exchange_runtime rt(std::move(opts));

    execution_id const attempt{0x9d, 6};
    auto rec                                = std::make_shared<event_recorder>();
    auto reg                                = rt.register_attempt(attempt);
    auto binding                            = rt.attach(reg.handle, {attempt, 1, 10}, {1}, rec);
    auto ch                                 = rt.open_local(reg.handle, {attempt, 1, 1, 10});
    auto b                                  = gpu.make_int64_batch({10, 20}, stream);
    std::weak_ptr<cucascade::data_batch> wb = b;

    auto send_fut         = std::async(std::launch::async, [&] { ch->send(std::move(b)); });
    absl::Cleanup unblock = [&] { gate.release(); };
    REQUIRE(gate.wait_until_entered());

    check_no_allocations([&] { binding.detach(); });

    std::move(unblock).Invoke();
    REQUIRE_NOTHROW(send_fut.get());

    // The GPU batch must already be destroyed before forget().
    CHECK(wb.expired());
    CHECK(rt.stats().pending_events == 0);
    CHECK(rt.stats().resident_gpu_bytes == 0);

    forget_and_require_empty(rt, attempt);
  }
  check_released();
}

TEST_CASE("first open_local can retry every failed allocation before forget",
          "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  sweep_allocations([&](auto inject, std::size_t ordinal) {
    local_exchange_runtime rt(manual_expiry_options());
    stream_key const key{{0x9d, 300}, 1, 1, 10};
    auto reg   = rt.register_attempt(key.execution);
    auto error = inject([&] { auto channel = rt.open_local(reg.handle, key); });
    REQUIRE(static_cast<bool>(error) == (ordinal != 0));
    if (error) {
      CHECK_THROWS_AS(std::rethrow_exception(error), std::bad_alloc);
      check_empty_registration(rt);
      CHECK(rt.stats().opened_local_channels == 0);
      REQUIRE_NOTHROW(rt.expire());
      CHECK_FALSE(rt.failure(key.execution));
      auto retry = rt.open_local(reg.handle, key);
      REQUIRE(retry);
    }
    forget_and_require_empty(rt, key.execution);
  });
}

TEST_CASE_METHOD(
  sender_faults,
  "a duplicate position is correctable locally but terminal on direct ingress under OOM",
  "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  {
    bool local = false;
    SECTION("local input") { local = true; }
    SECTION("landed frame") {}
    std::optional<fault> injection;
    bool arm                           = false;
    auto opts                          = manual_expiry_options();
    opts.hooks.on_before_inbox_publish = [&](auto const&, auto, bool) {
      if (std::exchange(arm, false)) { injection.emplace(fault::every_allocation_scope, 1); }
    };
    local_exchange_runtime rt(std::move(opts));
    stream_key const key{{0x9d, 600}, 1, 1, 10};
    auto reg = rt.register_attempt(key.execution);
    auto ch  = rt.open_local(reg.handle, key);
    ch->send(gpu.batch(), 7);
    arm         = true;
    auto result = ingress_result::accepted;
    std::exception_ptr error;
    try {
      if (local) {
        ch->send(gpu.batch(), 7);
      } else {
        result = rt.accept_batch(reg.handle, key, 7, {gpu.batch()});
      }
    } catch (...) {
      error = std::current_exception();
    }
    auto const fired = injection && injection->fired();
    injection.reset();
    REQUIRE(fired);
    CHECK(rt.stats().explicit_positions == 1);
    if (local) {
      REQUIRE(error);
      CHECK_THROWS_AS(std::rethrow_exception(error), std::bad_alloc);
      CHECK_FALSE(rt.failure(key.execution));
      REQUIRE_NOTHROW(ch->send(gpu.batch(), 8));
    } else {
      CHECK_FALSE(error);
      CHECK(result == ingress_result::failed);
      REQUIRE(rt.failure(key.execution));
      CHECK(rt.accept_end(reg.handle, key) == ingress_result::failed);
    }
    forget_and_require_empty(rt, key.execution);
  }
  check_released();
}

TEST_CASE("first EOS failure is retryable before publication and terminal after",
          "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  check_first_eos_faults([](auto& rt, auto const& handle, auto key) {
    return [channel = rt.open_local(handle, key)] { channel->finish(); };
  });
}

TEST_CASE_METHOD(
  sender_faults,
  "failed publication releases the batch and rolls back charges before forget",
  "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  sweep_allocations([&](auto inject, std::size_t ordinal) {
    local_exchange_runtime rt(manual_expiry_options());

    execution_id const attempt{0x9d, 200};
    auto ch  = rt.open_local(rt.register_attempt(attempt).handle, {attempt, 1, 1, 10});
    auto b   = gpu.make_int64_batch({10, 20}, stream);
    auto pre = prepare_local_handoff(std::move(b));
    std::weak_ptr<cucascade::data_batch> wb = pre.view().batch;

    auto error = inject([&] { ch->send_prepared(std::move(pre), 7); });
    if (error) {
      REQUIRE(ordinal != 0);
      CHECK(wb.expired());
      check_no_queued_data(rt.stats());
      CHECK(rt.stats().sender_metadata == 0);
      CHECK(rt.stats().explicit_positions == 0);
      if (!rt.failure(attempt)) { REQUIRE_NOTHROW(ch->send(gpu.batch(), 7)); }
    } else {
      REQUIRE_FALSE(rt.failure(attempt));
      CHECK_FALSE(wb.expired());
      CHECK(rt.stats().pending_events == 1);
      CHECK(rt.stats().explicit_positions == 1);
    }
    forget_and_require_empty(rt, attempt);
    CHECK(wb.expired());
  });
  check_released();
}

TEST_CASE_METHOD(
  sender_faults,
  "fail() with queued reader-pending GPU batch notifies consumer & host without blocking "
  "or allocating even under every-allocation host OOM",
  "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  {
    std::atomic<int> host_reports{0};
    std::exception_ptr host_last_error;
    auto opts                                    = manual_expiry_options();
    opts.limits.per_inbox.max_resident_gpu_bytes = 256;
    opts.host.on_attempt_error                   = [&](exchange_error_report const& r) {
      host_last_error = r.error;
      ++host_reports;
    };
    local_exchange_runtime rt(std::move(opts));

    execution_id const id{0x9d, 600};
    auto reg    = rt.register_attempt(id);
    auto ch     = rt.open_local(reg.handle, {id, 1, 1, 1});
    auto r_sib  = std::make_shared<noalloc_consumer>();
    auto b_sib  = rt.attach(reg.handle, {id, 2, 1}, {1}, r_sib);
    auto ch_sib = rt.open_local(reg.handle, {id, 2, 1, 1});

    auto src = gpu.make_int64_batch({42}, stream);
    stream.synchronize();
    parked_reader gate{stream, src};
    std::weak_ptr<cucascade::data_batch> w_src = src;
    ch->send(std::move(src));

    auto const err   = make_error("real sender error");
    std::size_t ooms = 0;
    auto fail_fut    = std::async(std::launch::async, [&] {
      fault inject(fault::every_allocation_scope, 1);
      ch->fail(err);
      ooms = inject.stop();
    });

    absl::Cleanup unblock = [&] { gate.open(); };
    // fail() MUST return promptly without blocking on the parked GPU reader event and without
    // allocating host memory or spawning a thread on demand!
    REQUIRE(fail_fut.wait_for(1s) == std::future_status::ready);
    fail_fut.get();
    CHECK(ooms == 0);
    REQUIRE(rt.failure(id) != nullptr);
    CHECK_THAT(error_text(rt.failure(id)), Catch::Matchers::ContainsSubstring("real sender error"));
    REQUIRE(wait_until_ready([&] { return host_reports.load() == 1; }));
    CHECK_THAT(error_text(host_last_error),
               Catch::Matchers::ContainsSubstring("real sender error"));
    CHECK(r_sib->signal().failure());
    CHECK_THAT(error_text(r_sib->signal().failure()),
               Catch::Matchers::ContainsSubstring("real sender error"));
    ch_sib->finish();
    CHECK(r_sib->ends.load() == 0);
    // Resident GPU charge stays held while the reader event is still parked!
    CHECK(rt.stats().pending_events == 0);
    CHECK(rt.stats().resident_gpu_bytes == 256);

    std::move(unblock).Invoke();
    require_retired(rt);
    CHECK(w_src.expired());
    CHECK_FALSE(gate.timed_out.load(std::memory_order_acquire));

    b_sib.detach();
    forget_and_require_empty(rt, id);
  }
  check_released();
}

TEST_CASE_METHOD(
  sender_faults,
  "A failed producer copy cannot strand inbox quota",
  "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  {
    bool retried = false;
    sweep_allocations([&](auto inject, std::size_t ordinal) {
      auto opts                           = manual_expiry_options();
      opts.limits.per_attempt.max_inboxes = 1;
      local_exchange_runtime rt(std::move(opts));

      execution_id const attempt{0x9d, 500};
      auto ch = rt.open_local(rt.register_attempt(attempt).handle, {attempt, 1, 1, 10});

      std::atomic<bool> illegal_destroy{false};
      auto backing    = gpu.make_int64_batch({7}, stream);
      auto view_batch = make_thread_bound_view_batch(backing, gpu.space, stream, illegal_destroy);
      auto send       = [&] {
        if (ch->try_send_from([&] {
              return sirius::test::producer_copy(view_batch, gpu.space, stream);
            }) == ingress_result::failed)
          std::rethrow_exception(rt.failure(attempt));
      };
      if (auto error = inject(send)) {
        REQUIRE(ordinal != 0);
        CHECK(rt.stats().resident_gpu_bytes == 0);
        if (!rt.failure(attempt)) {
          retried = true;
          REQUIRE(rt.stats().inboxes == 0);
          REQUIRE_NOTHROW(send());
          CHECK(rt.stats().inboxes == 1);
        }
      } else {
        CHECK(rt.stats().pending_events == 1);
        CHECK_FALSE(rt.failure(attempt));
      }
      view_batch.reset();
      backing.reset();
      CHECK_FALSE(illegal_destroy.load());
      forget_and_require_empty(rt, attempt);
    });
    CHECK(retried);
  }
  check_released();
}

TEST_CASE("Host allocation faults during pending-writer view send keep backing ordered",
          "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  using sirius::test::writer_layout;
  isolated_gpu_space source, target;
  for (auto layout : {writer_layout::single, writer_layout::multiple, writer_layout::nested}) {
    CAPTURE(layout);
    sweep_allocations([&](auto inject, std::size_t ordinal) {
      local_exchange_runtime rt(manual_expiry_options());
      stream_key const key{{0x9d, 600 + ordinal}, 1, 1, 10};
      auto ch = rt.open_local(rt.register_attempt(key.execution).handle, key);
      std::exception_ptr error;
      sirius::test::check_pending_writer_release(
        source,
        [&](auto view, std::size_t) {
          error = inject([&] {
            sirius::gpu_handoff::source_handoff_guard protect{view};
            auto status = ch->try_send_from([&] {
              return sirius::test::producer_copy(std::move(view), target.space, target.stream);
            });
            if (status != ingress_result::accepted) {
              if (auto cause = rt.failure(key.execution)) std::rethrow_exception(cause);
              throw std::logic_error("producer unexpectedly lost its generation");
            }
          });
        },
        layout);
      if (ordinal == 0) {
        REQUIRE_FALSE(error);
        CHECK(rt.stats().pending_events == 1);
        CHECK(target.bytes() > 0);
      } else {
        REQUIRE(error);
        CHECK_THROWS_AS(std::rethrow_exception(error), std::bad_alloc);
        check_no_queued_data(rt.stats());
      }
      forget_and_require_empty(rt, key.execution);
      CHECK(target.bytes() == 0);
    });
  }
}

TEST_CASE("Refused Owned send fences the last writer even if registration runs out of memory",
          "[.][host_allocation_fault][exchange_allocation_fault][local_channel_allocation_fault]")
{
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(1);
  sweep_allocations([&](auto inject, std::size_t ordinal) {
    local_exchange_runtime rt(opts);
    occupied_capacity occupied(opts);
    stream_key key{{91, 2}, 1, 1, 2};
    auto sender = rt.open_local(rt.register_attempt(key.execution).handle, key);

    std::exception_ptr error;
    sirius::test::check_pending_writer_release(
      gpu, [&](auto batch) { error = inject([&] { sender->send(std::move(batch)); }); });
    REQUIRE(error);
    if (ordinal) {
      CHECK_THROWS_AS(std::rethrow_exception(error), std::bad_alloc);
    } else {
      CHECK_THROWS_AS(std::rethrow_exception(error), exchange_would_block);
    }
    CHECK_FALSE(rt.failure(key.execution));
    CHECK(rt.stats().inboxes == 0);
    CHECK(rt.stats().retained_batches == 0);
    CHECK(rt.stats().pending_events == 0);
    stream_key next{{92, 3}, 1, 1, 2};
    auto reg = rt.register_attempt(next.execution);
    capacity_waiter peer{reg.handle};
    prepared_local_batch data{gpu.batch()};
    REQUIRE(rt.try_accept_batch(reg.handle, next, 0, data, &peer) == ingress_result::would_block);
    sender.reset();
    occupied.release();
    REQUIRE(rt.try_accept_batch(reg.handle, next, 0, data, &peer) == ingress_result::accepted);
    rt.shutdown();
    check_all_counters_zero(rt.stats());
  });
}

}  // namespace
