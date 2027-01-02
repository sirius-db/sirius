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

#include "local_exchange_test_utils.hpp"
#include "utils/allocation_sweep.hpp"

#include <catch.hpp>

#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

namespace sirius::exchange::testing {

using sirius::test::sweep_allocations;

template <typename Action>
void check_no_allocations(Action action)
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  fault injection(fault::every_allocation_scope, 1);
  action();
  auto const count = injection.stop();
  CHECK(count == 0);
}

// The direct API returns a terminal result. A local sender throws the
// canonical error. Both paths can retry an unpublished first EOS.
template <class Open>
void check_first_eos_faults(Open open)
{
  bool retried = false, terminated = false;
  sweep_allocations([&](auto inject, std::size_t ordinal) {
    auto opts                           = manual_expiry_options();
    bool publishing                     = false;
    opts.hooks.on_before_inbox_publish  = [&](auto const&, auto, bool) { publishing = true; };
    opts.limits.per_attempt.max_inboxes = 1;
    local_exchange_runtime rt(std::move(opts));
    stream_key const key{{0x9d, 400}, 1, 1, 10};
    auto reg             = rt.register_attempt(key.execution);
    auto finish          = open(rt, reg.handle, key);
    constexpr bool local = std::is_void_v<std::invoke_result_t<decltype(finish)&>>;
    std::optional<ingress_result> result;
    auto send = [&] {
      if constexpr (local)
        finish();
      else
        result = finish();
    };
    auto error = inject(send);
    if (error) CHECK_THROWS_AS(std::rethrow_exception(error), std::bad_alloc);
    if constexpr (local) REQUIRE(bool(error) == (ordinal != 0));
    if (error && !publishing) {
      retried = true;
      CHECK_FALSE(rt.failure(key.execution));
      if constexpr (!local) check_empty_registration(rt);
      REQUIRE(rt.stats().inboxes == 0);
      REQUIRE_NOTHROW(send());
    }
    if (auto failure = rt.failure(key.execution)) {
      terminated = true;
      CHECK(ordinal != 0);
      CHECK(publishing);
      if constexpr (local)
        CHECK(failure == error);
      else
        CHECK(result == ingress_result::failed);
      CHECK(rt.stats().active_attempts == 1);
      CHECK(rt.stats().sender_metadata == 0);
      CHECK(rt.stats().pending_events == 0);
    } else {
      if constexpr (!local) CHECK(result == ingress_result::accepted);
      REQUIRE(rt.stats().pending_events == 1);
      // A successful finish must deliver the EOS, including after a retry.
      auto receiver = std::make_shared<noalloc_consumer>();
      auto binding  = rt.attach(reg.handle, key.inbox(), {key.sender}, receiver);
      REQUIRE(binding.bound());
      CHECK(receiver->ends.load() == 1);
      CHECK(rt.stats().pending_events == 0);
    }
    CHECK(rt.stats().inboxes == 1);
    forget_and_require_empty(rt, key.execution);
  });
  CHECK(retried);
  CHECK(terminated);
}
}  // namespace sirius::exchange::testing
