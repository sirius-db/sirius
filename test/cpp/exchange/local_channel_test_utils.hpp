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

#include "exchange/local_channel.hpp"
#include "exchange_gpu_test_utils.hpp"

#include <catch.hpp>

#include <memory>
#include <utility>

namespace sirius::exchange::testing {
// Only for single-sender, already attached streams. Registration stays
// explicit so a stale generation can never be replaced by the fixture.
struct live_stream : recording_endpoint {
  std::unique_ptr<local_channel> sender;
  live_stream(local_exchange_runtime& rt, attempt_handle const& handle, stream_key key)
  {
    attach(rt, handle, key);
    sender = rt.open_local(handle, key);
  }
};

// Occupy the only slot before installing hooks for the runtime under test.
struct saturated_background {
  local_exchange_runtime::options opts = [] {
    auto config       = manual_expiry_options();
    config.background = make_exchange_background(1);
    return config;
  }();
  occupied_capacity occupied{opts};
};

inline void check_stale_channel(local_channel& stale, std::shared_ptr<cucascade::data_batch> late)
{
  std::weak_ptr<cucascade::data_batch> pending = late;
  CHECK_THROWS_MATCHES(
    stale.send(std::move(late)),
    sirius::invalid_input_exception,
    Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring("already ended")));
  CHECK(pending.expired());
  REQUIRE_NOTHROW(stale.finish());
  REQUIRE_NOTHROW(stale.fail(make_error("stale channel failure")));
}

}  // namespace sirius::exchange::testing
