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
#include "exchange/attempt_directory.hpp"
#include "exchange/local_exchange_budget.hpp"
#include "exchange/local_inbound.hpp"

#include <list>

namespace sirius::exchange::detail {
// A drain borrows the preallocated registration by transferring its list node.
// Its final owner always submits it to the disposal lane outside the inbox lock.
struct receiver_entry {
  attempt_directory::attempt_guard pin;
  std::shared_ptr<local_inbound> consumer;
};
using receiver_list = std::list<receiver_entry>;

using deadline_key = std::pair<host_callbacks::time_point, std::uintptr_t>;
struct deadline_target {
  std::weak_ptr<attempt_state> generation;
  std::weak_ptr<bounded_inbox> inbox;
};
using deadline_index = std::map<deadline_key, deadline_target>;

struct bounded_inbox {
  struct queued_event {
    // Empty in the inbox, pinned only after removal for background reclamation.
    attempt_directory::attempt_guard retirement;
    worker_t sender;
    std::uint64_t sequence;
    // The next generation may send as soon as its permit is handed over.
    retirement_capacity::permit capacity;
    budget_lease charge;
    // Destroy the payload before returning its bytes, including on exception paths.
    std::shared_ptr<cucascade::data_batch> data;
  };

  struct sender_state {
    bool eos_seen{false};
    bool auto_numbered{false};
    std::set<std::uint64_t> positions;
  };

  explicit bounded_inbox(inbox_key k) : key(k)
  {
    deadline_index spare;
    timer = spare.extract(spare.emplace(deadline_key{}, deadline_target{}).first);
  }

  deadline_index::node_type timer;
  bounded_inbox* next_retry{};  // Exclusive to maintenance after cancellation.

  inbox_key key;
  std::mutex mutex;
  std::list<queued_event> queue;
  receiver_list receiver;  // Zero or one node, spliced out on terminal delivery or detach.
  using sender_map = std::map<worker_t, sender_state>;
  sender_map senders;

  enum class phase { waiting, attached, detached };
  // Attach and detach transitions are serialized by the inbox lock.
  std::atomic<phase> state{phase::waiting};
  bool draining{false};
  budget_usage usage;
  using time_point = host_callbacks::time_point;
  std::optional<time_point> expires_at;
  bool expired(time_point now, time_point deadline) const noexcept;
  deadline_key timer_key() const noexcept
  {
    return {*expires_at, reinterpret_cast<std::uintptr_t>(this)};
  }
  void start_timer(time_point now, std::chrono::nanoseconds timeout) noexcept;
  bool claim_drain() noexcept;
  enum class numbering { landed, explicit_local, implicit_local, end };
  // Valid only while holding this inbox lock. Copy admission discards its
  // check and publication repeats it after materializing the View.
  struct sender_check {
    sender_map::iterator entry;
    std::set<std::uint64_t>::const_iterator hint{};
    std::exception_ptr error{};
  };
  [[nodiscard]] sender_check check_sender(worker_t sender, numbering mode, std::uint64_t sequence);
  void enqueue(sender_check const& checked,
               worker_t sender,
               std::uint64_t sequence,
               bool explicit_sequence,
               budget_lease& charge,
               retirement_capacity::permit& capacity,
               std::shared_ptr<cucascade::data_batch>& data);
  struct sender_registration_error {
    std::exception_ptr error;
    std::optional<worker_t> offending_sender;
  };

  std::optional<sender_registration_error> register_senders(budget_accounts accounts,
                                                            local_exchange_limits const& limits,
                                                            std::set<worker_t>& expected_senders);
};

using queued_event = bounded_inbox::queued_event;
}  // namespace sirius::exchange::detail
