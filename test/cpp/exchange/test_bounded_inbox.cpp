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

#include "exchange/bounded_inbox.hpp"

#include <catch.hpp>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::detail;

TEST_CASE("Sender registration charges only new senders and preserves prior positions on failure",
          "[exchange][local_runtime][budget]")
{
  bounded_inbox inbox({{31, 1}, 1, 2});
  std::mutex mutex;
  budget_usage attempt, runtime;
  budget_accounts accounts{mutex, inbox.usage, attempt, runtime};
  local_exchange_limits limits;
  limits.per_runtime.max_sender_metadata = 2;
  std::set<worker_t> senders{1};
  REQUIRE_FALSE(inbox.register_senders(accounts, limits, senders));
  inbox.senders.at(1).positions.insert(42);
  for (std::set<worker_t> invalid : {std::set<worker_t>{2}, std::set<worker_t>{1, 2, 3}}) {
    REQUIRE(inbox.register_senders(accounts, limits, invalid));
    CHECK(inbox.senders.size() == 1);
    CHECK(runtime.sender_metadata == 1);
  }
  senders = {1, 2};
  REQUIRE_FALSE(inbox.register_senders(accounts, limits, senders));
  CHECK(inbox.senders.at(1).positions.contains(42));
  CHECK(inbox.senders.size() == 2);
  CHECK(runtime.sender_metadata == 2);
  CHECK(attempt.sender_metadata == 2);
}

TEST_CASE("Inbox checks sparse positions before publication", "[exchange][local_runtime][budget]")
{
  using enum bounded_inbox::numbering;
  bounded_inbox inbox({{31, 2}, 1, 2});
  auto check = [&](auto mode, std::uint64_t seq = 0) { return inbox.check_sender(1, mode, seq); };
  REQUIRE(check(landed).entry == inbox.senders.end());
  inbox.state = bounded_inbox::phase::attached;
  REQUIRE(check(end).error);
  auto& sender = inbox.senders[1];
  for (std::uint64_t seq : {9, 0, 22, 5}) {
    auto result = check(explicit_local, seq);
    REQUIRE_FALSE(result.error);
    CHECK(result.hint == sender.positions.lower_bound(seq));
    sender.positions.insert(result.hint, seq);
    CHECK_THROWS(check(explicit_local, seq));
    CHECK(check(landed, seq).error);
  }
  CHECK_THROWS(check(implicit_local));
  sender.eos_seen = true;
  CHECK_FALSE(check(end).error);
  CHECK(check(explicit_local, 9).error);
  CHECK(check(landed, 6).error);
}

TEST_CASE("A single reservation follows its owner and refunds all tiers exactly once",
          "[exchange][local_runtime][budget]")
{
  budget_usage inbox, attempt, runtime;
  std::mutex mutex;
  budget_accounts accounts{mutex, inbox, attempt, runtime};
  budget_lease kept{accounts};
  REQUIRE_FALSE(kept.reserve({}, {.resident_gpu_bytes = 11}));
  {
    auto transferred = [&] {
      budget_lease charge{accounts};
      REQUIRE_FALSE(charge.reserve({}, {.resident_gpu_bytes = 23}));
      return budget_lease{std::move(charge)};
    }();
    CHECK_THROWS_AS(transferred.reserve({}, {.resident_gpu_bytes = 3}), std::logic_error);
    for (auto* tier : {&inbox, &attempt, &runtime})
      CHECK(tier->resident_gpu_bytes == 34);
  }
  for (auto* tier : {&inbox, &attempt, &runtime})
    CHECK(tier->resident_gpu_bytes == 11);
}
}  // namespace
