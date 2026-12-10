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
#include <unordered_map>
#include <vector>

namespace sirius::exchange {
class exchange_service;
}  // namespace sirius::exchange

namespace sirius::exec {

/// What every member of a query group states when it joins. A member with other options is
/// refused.
struct query_group_options {
  /// The group seals when this many members have joined. Zero: the number is not stated, and the
  /// group seals with query_group_registry::seal().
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
  /// @return the permit of this member's window, see query_admission::member_permit(). The window
  ///         must close before retire().
  /// @throws the group's cause when the group stopped first, or what taking the permit raised.
  [[nodiscard]] query_admission::permit await_admission();

  /// This member's work reads or sends on @p query of @p service. The group ends that query
  /// there (exchange::end_query()) when it ends, once however many members name it, and before
  /// it releases its permit. Called before retire().
  void uses_exchange(std::shared_ptr<exchange::exchange_service> service, std::uint64_t query);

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
/// of its members with one cause. A group ends when it is sealed (every expected member joined,
/// or seal()) or stopped, and its last member has retired; its id is then refused. Only a group
/// ends a query's exchange in this engine: it ends the exchange queries its members named.
class query_group_registry {
 public:
  /// Takes one of the engine's query permits. @p check throws to give the wait up.
  using acquire_permit = std::function<query_admission::permit(const std::function<void()>& check)>;
  /// A permit for a member's window under the group's, see query_admission::member_permit().
  using member_permit = std::function<query_admission::permit(const query_admission::permit& held)>;

  query_group_registry(acquire_permit acquire, member_permit member);
  ~query_group_registry();
  query_group_registry(const query_group_registry&)            = delete;
  query_group_registry& operator=(const query_group_registry&) = delete;

  /// Joins group @p id, making it when this is its first member.
  /// @throws sirius::invalid_input_exception on options other than the group's, on a member of
  ///         a sealed group, or when the id has ended.
  /// @throws the group's cause when it stopped on a failure.
  [[nodiscard]] std::shared_ptr<query_group_member> join(std::uint64_t id,
                                                         const query_group_options& options);

  /// Group @p id takes no more members: it ends when its last member has retired, and at once
  /// when none is live. For a group that states no number of members, by the one who knows that
  /// every member has joined. Nothing to do for an id that has no group.
  void seal(std::uint64_t id);

  /// Stops group @p id with @p cause. An id that has no group yet is recorded as ended, so a
  /// member that joins later is refused.
  void cancel(std::uint64_t id, std::exception_ptr cause, bool normal_end);

  /// Whether a cancel() at a normal end of its query stopped group @p id, with members or before
  /// its first. A run that join() refuses for it was cancelled, not failed.
  [[nodiscard]] bool ended_normally(std::uint64_t id) const;

  /// The groups that have not ended.
  [[nodiscard]] std::size_t live_groups() const;

 private:
  friend class query_group_member;
  using group = query_group_member::group;

  void stop(const std::shared_ptr<group>& group, const query_group_stop& stop);
  void end(const std::shared_ptr<group>& group, query_admission::permit permit) noexcept;
  void remember_ended(std::uint64_t id, bool normal_end);
  void watch_deadlines();

  acquire_permit _acquire;
  member_permit _member;

  mutable std::mutex _mutex;
  std::map<std::uint64_t, std::shared_ptr<group>> _groups;
  // Ended ids, and whether a normal end stopped each. Bounded: the oldest is forgotten first.
  std::unordered_map<std::uint64_t, bool> _ended_ids;
  std::deque<std::uint64_t> _ended_order;
  // Fires the deadlines. Started with the first group that has one.
  std::condition_variable _watch;
  std::thread _watcher;
  bool _closing{false};
};

}  // namespace sirius::exec
