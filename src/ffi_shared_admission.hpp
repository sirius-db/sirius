/*
 * Copyright 2025, Sirius Contributors.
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

#include "exec/query_admission.hpp"
#include "sirius/ffi.hpp"

#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <stop_token>

namespace duckdb {
class SiriusContext;
}

namespace sirius::ffi::detail {

using admission = exec::query_admission;
using clock     = std::chrono::steady_clock;

// Read only the original exception. No lookup by message, worker or clock.
WaitOrigin shared_wait_origin(const std::exception_ptr& error) noexcept;
bool is_shared_deadline(const std::exception_ptr& error) noexcept;

// One short critical section orders publication, admission and local stop. No roster.
// Never invoke a route probe, wait for admission or join a worker under this mutex.
struct attempt_state {
  const AttemptKey key;
  const std::shared_ptr<admission::shared_deadline> deadline;
  attempt_state(AttemptKey id, std::shared_ptr<admission::shared_deadline> until)
    : key(id), deadline(std::move(until))
  {
  }
  std::mutex mutex;
  std::condition_variable_any changed;
  std::stop_source stop;
  std::optional<admission::shared_owner> owner;
  std::optional<admission::shared_handle> credential;
  std::exception_ptr failure;
  bool started{};
  admission::shared_stop closed = admission::shared_stop::none;
  std::size_t
    outstanding{};  // Preparations through join or destruction, independent of FE membership.
  std::uint64_t version{};

  void admit(duckdb::SiriusContext& runtime);
  void close(bool cancel);
  // The following methods require mutex.
  void notify() noexcept;
  admission::shared_stop stop_reason() const noexcept;
  bool stopped() const noexcept;
  void check() const;
};

struct execution_state {
  const std::shared_ptr<attempt_state> attempt;
  const std::uint32_t worker;
  execution_state(std::shared_ptr<attempt_state> state, std::uint32_t id)
    : attempt(std::move(state)), worker(id)
  {
  }
  // Only the fragment owner installs or removes this callback. The attempt
  // outlives it. Registration can invoke it inline and removal may wait for it.
  struct planning_wake {
    attempt_state& target;
    void operator()() const noexcept;
  };
  std::optional<std::stop_callback<planning_wake>> planning_watch;
  bool reserved{}, submitted{}, activated{}, completed{};
  std::exception_ptr route_error;
  using probe = std::function<bool()>;
  std::shared_ptr<const probe> route;

  void reserve();
  void release(bool drop) noexcept;
  std::optional<admission::shared_handle> planning_handle() const;
  admission::shared_handle await_activation(std::stop_token stop);
  void complete() noexcept;
  // Require attempt->mutex.
  bool stopped() const noexcept;
  void check() const;
  void withdraw() noexcept;

 private:
  // Private to the member. Only a poll-only credential sees the token.
  // Never register callbacks on it: withdrawal runs under the attempt mutex.
  std::stop_source withdrawal;
};

}  // namespace sirius::ffi::detail
