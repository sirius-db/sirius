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

#include "exchange/exchange_background.hpp"
#include "exchange/local_channel.hpp"
#include "exchange_gpu_test_utils.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <array>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

constexpr stream_key key{{901, 1}, 1, 1, 2};

// A single reserved downstream slot. The adapter only borrows this queue.
// No payload is released under its lock, on cancellation or in the adapter destructor.
struct downstream_queue {
  std::mutex mutex;
  bool closed{false};
  std::shared_ptr<cucascade::data_batch> data;

  bool push(batch_offer& offer)
  {
    std::lock_guard lock{mutex};
    return !closed && offer.commit_to(data);
  }

  std::shared_ptr<offer_receiver> receiver()
  {
    auto adapter     = std::make_shared<offer_receiver>();
    adapter->receive = [this](batch_offer& offer) {
      if (!push(offer)) throw std::logic_error("slot unavailable");
    };
    return adapter;
  }

  void close()
  {
    std::lock_guard lock{mutex};
    closed = true;
  }
};

TEST_CASE("Cancellation on either side of commit leaves exactly one owner with a pending writer",
          "[exchange][local_channel][ownership][writer_ordering]")
{
  bool commit_first = false;
  bool detach_only  = false;
  SECTION("stop and forget before commit") {}
  SECTION("detach before commit") { detach_only = true; }
  SECTION("stop and forget after commit") { commit_first = true; }
  isolated_gpu_space gpu;
  downstream_queue queue;
  test_gate paused;
  local_exchange_runtime rt(manual_expiry_options());
  auto adapter     = std::make_shared<offer_receiver>();
  auto reg         = rt.register_attempt(key.execution);
  auto binding     = rt.attach(reg.handle, key.inbox(), {1}, adapter);
  auto sibling     = std::make_shared<event_recorder>();
  auto other       = rt.attach(reg.handle, {key.execution, 2, 2}, {1}, sibling);
  auto channel     = rt.open_local(reg.handle, key);
  bool committed   = false;
  adapter->receive = [&](batch_offer& offer) {
    if (!commit_first) paused.arrive_and_wait();
    committed = queue.push(offer);
    if (commit_first) paused.arrive_and_wait();
  };
  auto status  = adapter->signal();
  auto control = reg.cancel;
  adapter.reset();
  sirius::test::with_pending_writer(gpu, [&](auto batch, auto&, auto& gate, auto check_release) {
    auto sending = std::async(std::launch::async,
                              [&, b = std::move(batch)]() mutable { channel->send(std::move(b)); });
    std::future<void> cancel;
    absl::Cleanup unblock = [&] {
      paused.release();
      gate.open();
    };
    REQUIRE(paused.wait_until_entered());
    REQUIRE(rt.stats().retained_batches == 1);
    std::unique_lock held{queue.mutex};
    cancel = std::async(std::launch::async, [&] {
      if (detach_only) {
        binding.detach();
      } else {
        control.request_cancel();
        rt.forget(key.execution);
      }
    });
    REQUIRE(cancel.wait_for(2s) == std::future_status::ready);
    cancel.get();
    CHECK_FALSE(queue.closed);
    CHECK(bool(sibling->signal().failure()) == !detach_only);
    CHECK(status.failure() == sibling->signal().failure());
    held.unlock();
    if (!detach_only) CHECK_FALSE(rt.wait_drained(1ms));
    paused.release();
    REQUIRE(sending.wait_for(2s) == std::future_status::ready);
    sending.get();
    if (detach_only) rt.forget(key.execution);
    // Downstream has not closed admission. The Exchange gate alone must
    // reject the late offer, even after forgetting this generation.
    CHECK_FALSE(queue.closed);
    if (!detach_only) {
      REQUIRE(status.stopped());
      queue.close();
    }
    CHECK(queue.closed == !detach_only);
    REQUIRE(committed == commit_first);
    REQUIRE(bool(queue.data) == commit_first);
    CHECK(rt.stats().retained_batches == (commit_first ? 0 : 1));
    if (commit_first) {
      REQUIRE(rt.wait_drained(2s));
    } else {
      CHECK_FALSE(rt.wait_drained(1ms));
    }
    check_release();
    queue.data.reset();
    REQUIRE(rt.wait_drained(2s));
    check_all_counters_zero(rt.stats());
  });
}

}  // namespace
