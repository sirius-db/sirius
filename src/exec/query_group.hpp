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

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_set>
#include <vector>

namespace sirius::exec {

/// What every member of a query group states when it joins. A member with other options is
/// refused.
struct query_group_options {
  /// The group seals when this many members have joined. Not zero.
  std::size_t expected_members{};
  /// The group stops this long after its first member joined. Zero: no deadline.
  std::chrono::milliseconds timeout{};

  bool operator==(const query_group_options&) const = default;
};

/// Why a group stopped: a member's error, the host's cancel, or the deadline.
struct query_group_stop {
  std::exception_ptr cause;
  /// The host ended a query that had what it needed. A member this stops was cancelled, not
  /// failed.
  bool normal_end{false};
};

class query_group_registry;

/// One member of a query group: a unit of work that runs in a window of its own under the group's
/// one admission permit. Made by query_group_registry::join().
class query_group_member {
 public:
  ~query_group_member();
  query_group_member(const query_group_member&)            = delete;
  query_group_member& operator=(const query_group_member&) = delete;

  /// Waits until the group holds its permit, taking it when no member has yet.
  /// @return the ticket of this member's window, see query_admission::member_ticket().
  /// @throws the group's cause when the group stopped first, or what taking the permit raised.
  std::uint64_t await_admission();

  /// @p request asks this member's work to stop. It is called from any thread when the group
  /// stops, at once when it already has, and possibly twice; never after retire() returned.
  void on_stop(std::function<void(const query_group_stop&)> request);

  /// This member is over. An @p error stops the group, unless it stopped before. The group ends
  /// with its last member once it is sealed or stopped. Only the first call counts.
  void retire(std::exception_ptr error) noexcept;

  /// Why the group stopped, when it has.
  [[nodiscard]] std::optional<query_group_stop> stopped() const;

 private:
  friend class query_group_registry;
  struct group;
  query_group_member(query_group_registry& registry, std::shared_ptr<group> group);
  void request_stop(const query_group_stop& stop);

  query_group_registry& _registry;
  std::shared_ptr<group> _group;
  std::mutex _mutex;
  std::function<void(const query_group_stop&)> _request;
  bool _retired{false};
};

/// The query groups of one engine. A group is the members of one host query that run in this
/// process: the engine admits the group once, and a cancel, a failure or the deadline stops all
/// of its members with one cause. A group ends when it is sealed (every expected member joined)
/// or stopped, and its last member has retired; its id is then refused.
class query_group_registry {
 public:
  /// Takes one of the engine's query permits. @p check throws to give the wait up.
  using acquire_permit = std::function<query_admission::permit(const std::function<void()>& check)>;
  using member_ticket  = std::function<std::uint64_t(const query_admission::permit&)>;
  /// Called once per group, when it ends and before its permit is released.
  using group_ended = std::function<void(std::uint64_t group)>;

  query_group_registry(acquire_permit acquire, member_ticket ticket, group_ended ended);
  ~query_group_registry();
  query_group_registry(const query_group_registry&)            = delete;
  query_group_registry& operator=(const query_group_registry&) = delete;

  /// Joins group @p id, making it when this is its first member.
  /// @throws sirius::invalid_input_exception on zero expected members, on options other than the
  ///         group's, on a member beyond the expected number, or when the id has ended.
  /// @throws the group's cause when it stopped on a failure.
  [[nodiscard]] std::shared_ptr<query_group_member> join(std::uint64_t id,
                                                         const query_group_options& options);

  /// Stops group @p id with @p cause. An id that has no group yet is recorded as ended, so a
  /// member that joins later is refused.
  void cancel(std::uint64_t id, std::exception_ptr cause, bool normal_end);

  /// The groups that have not ended.
  [[nodiscard]] std::size_t live_groups() const;

 private:
  friend class query_group_member;
  using group = query_group_member::group;

  void stop(const std::shared_ptr<group>& group, const query_group_stop& stop);
  void end(const std::shared_ptr<group>& group, query_admission::permit permit) noexcept;
  void remember_ended(std::uint64_t id);
  void watch_deadlines();

  acquire_permit _acquire;
  member_ticket _ticket;
  group_ended _ended;

  mutable std::mutex _mutex;
  std::map<std::uint64_t, std::shared_ptr<group>> _groups;
  // Ended ids, bounded: the oldest is forgotten first.
  std::unordered_set<std::uint64_t> _ended_ids;
  std::deque<std::uint64_t> _ended_order;
  // Fires the deadlines. Started with the first group that has one.
  std::condition_variable _watch;
  std::thread _watcher;
  bool _closing{false};
};

}  // namespace sirius::exec
