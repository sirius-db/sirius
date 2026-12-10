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

#include "exec/query_group.hpp"

#include "exchange/fragment_edges.hpp"
#include "log/logging.hpp"
#include "sirius/exception.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace sirius::exec {

namespace {

// How many ended ids a registry remembers.
constexpr std::size_t kEndedIdsKept = 4096;

[[noreturn]] void throw_stop(std::uint64_t id, const query_group_stop& stop)
{
  if (stop.cause && !stop.normal_end) { std::rethrow_exception(stop.cause); }
  throw sirius::invalid_input_exception("query group " + std::to_string(id) + " has ended");
}

}  // namespace

struct query_group_member::group {
  enum class permit_phase : std::uint8_t { none, acquiring, held };

  group(std::uint64_t id, const query_group_options& options)
    : id(id),
      options(options),
      deadline(options.timeout.count() > 0
                 ? std::optional(std::chrono::steady_clock::now() + options.timeout)
                 : std::nullopt)
  {
  }

  const std::uint64_t id;
  const query_group_options options;
  const std::optional<std::chrono::steady_clock::time_point> deadline;
  // The registry's mutex guards this one field.
  bool deadline_fired{false};

  std::mutex mutex;
  std::condition_variable changed;
  std::size_t joined{0};
  // Members that have not retired.
  std::vector<query_group_member*> live;
  permit_phase permit_state{permit_phase::none};
  query_admission::permit permit;
  // What the group ends when it ends.
  std::vector<std::pair<std::shared_ptr<exchange::exchange_service>, std::uint64_t>> exchanges;
  std::optional<query_group_stop> stop;
  // No more members join: every expected one has, or seal().
  bool sealed{false};
  bool ended{false};

  // With the mutex held: the group has nothing left to wait for.
  [[nodiscard]] bool over() const { return live.empty() && (stop.has_value() || sealed); }
};

query_group_member::query_group_member(query_group_registry& registry, std::shared_ptr<group> group)
  : _registry(registry), _group(std::move(group))
{
}

query_group_member::~query_group_member() { retire(nullptr); }

query_admission::permit query_group_member::await_admission()
{
  auto& g = *_group;
  std::unique_lock lock(g.mutex);
  for (;;) {
    if (g.stop) { throw_stop(g.id, *g.stop); }
    if (g.permit_state == group::permit_phase::held) { break; }
    if (g.permit_state == group::permit_phase::acquiring) {
      g.changed.wait(lock);
      continue;
    }
    g.permit_state = group::permit_phase::acquiring;
    lock.unlock();
    query_admission::permit permit;
    try {
      permit = _registry._acquire([&g] {
        std::lock_guard check(g.mutex);
        if (g.stop) { throw_stop(g.id, *g.stop); }
      });
    } catch (...) {
      lock.lock();
      g.permit_state = group::permit_phase::none;
      g.changed.notify_all();
      throw;
    }
    lock.lock();
    g.permit       = std::move(permit);
    g.permit_state = group::permit_phase::held;
    g.changed.notify_all();
  }
  return _registry._member(g.permit);
}

void query_group_member::uses_exchange(std::shared_ptr<exchange::exchange_service> service,
                                       std::uint64_t query)
{
  auto& g = *_group;
  std::lock_guard lock(g.mutex);
  if (g.ended) { return; }
  auto named = std::pair{std::move(service), query};
  if (std::ranges::find(g.exchanges, named) == g.exchanges.end()) {
    g.exchanges.push_back(std::move(named));
  }
}

void query_group_member::on_stop(std::function<void(const query_group_stop&)> request)
{
  {
    std::lock_guard lock(_mutex);
    if (_retired) { return; }
    _request = std::move(request);
  }
  if (auto const stop = stopped()) { request_stop(*stop); }
}

void query_group_member::request_stop(const query_group_stop& stop)
{
  std::lock_guard lock(_mutex);
  if (_request) { _request(stop); }
}

void query_group_member::retire(std::exception_ptr error) noexcept
{
  {
    std::lock_guard lock(_mutex);
    if (_retired) { return; }
    _retired = true;
    _request = nullptr;
  }
  try {
    if (error) { _registry.stop(_group, query_group_stop{std::move(error), false}); }
    auto& g = *_group;
    query_admission::permit permit;
    {
      std::lock_guard lock(g.mutex);
      std::erase(g.live, this);
      if (g.ended || !g.over()) { return; }
      g.ended = true;
      permit  = std::move(g.permit);
    }
    _registry.end(_group, std::move(permit));
  } catch (...) {  // NOLINT(bugprone-empty-catch) a lock failure leaves nothing to undo here
  }
}

std::optional<query_group_stop> query_group_member::stopped() const
{
  std::lock_guard lock(_group->mutex);
  return _group->stop;
}

query_group_registry::query_group_registry(acquire_permit acquire, member_permit member)
  : _acquire(std::move(acquire)), _member(std::move(member))
{
}

query_group_registry::~query_group_registry()
{
  {
    std::lock_guard lock(_mutex);
    _closing = true;
  }
  _watch.notify_all();
  if (_watcher.joinable()) { _watcher.join(); }
}

std::shared_ptr<query_group_member> query_group_registry::join(std::uint64_t id,
                                                               const query_group_options& options)
{
  auto const name = "query group " + std::to_string(id);
  std::lock_guard lock(_mutex);
  if (_ended_ids.contains(id)) { throw sirius::invalid_input_exception(name + " has ended"); }
  auto it = _groups.find(id);
  if (it == _groups.end()) {
    it = _groups.emplace(id, std::make_shared<group>(id, options)).first;
    if (it->second->deadline) {
      if (!_watcher.joinable()) {
        _watcher = std::thread([this] { watch_deadlines(); });
      }
      _watch.notify_all();
    }
  }
  auto const& g = it->second;
  std::lock_guard group_lock(g->mutex);
  if (g->ended) { throw sirius::invalid_input_exception(name + " has ended"); }
  if (g->stop) { throw_stop(id, *g->stop); }
  if (g->options != options) {
    throw sirius::invalid_input_exception(name + " was made with other options");
  }
  if (g->sealed) {
    throw sirius::invalid_input_exception(name + " already has its " + std::to_string(g->joined) +
                                          " members");
  }
  std::shared_ptr<query_group_member> member(new query_group_member(*this, g));
  ++g->joined;
  if (g->joined == g->options.expected_members) { g->sealed = true; }
  g->live.push_back(member.get());
  return member;
}

void query_group_registry::seal(std::uint64_t id)
{
  std::shared_ptr<group> g;
  {
    std::lock_guard lock(_mutex);
    auto const it = _groups.find(id);
    if (it == _groups.end()) { return; }
    g = it->second;
  }
  query_admission::permit permit;
  {
    std::lock_guard lock(g->mutex);
    if (g->ended) { return; }
    g->sealed = true;
    if (!g->over()) { return; }
    g->ended = true;
    permit   = std::move(g->permit);
  }
  end(g, std::move(permit));
}

void query_group_registry::cancel(std::uint64_t id, std::exception_ptr cause, bool normal_end)
{
  std::shared_ptr<group> g;
  {
    std::lock_guard lock(_mutex);
    auto const it = _groups.find(id);
    if (it == _groups.end()) {
      remember_ended(id, normal_end);
      return;
    }
    g = it->second;
  }
  stop(g, query_group_stop{std::move(cause), normal_end});
}

bool query_group_registry::ended_normally(std::uint64_t id) const
{
  std::shared_ptr<group> g;
  {
    std::lock_guard lock(_mutex);
    if (auto const ended = _ended_ids.find(id); ended != _ended_ids.end()) { return ended->second; }
    auto const it = _groups.find(id);
    if (it == _groups.end()) { return false; }
    g = it->second;
  }
  std::lock_guard lock(g->mutex);
  return g->stop && g->stop->normal_end;
}

std::size_t query_group_registry::live_groups() const
{
  std::lock_guard lock(_mutex);
  return _groups.size();
}

void query_group_registry::stop(const std::shared_ptr<group>& g, const query_group_stop& stop)
{
  query_admission::permit permit;
  bool over = false;
  {
    std::unique_lock lock(g->mutex);
    if (g->stop || g->ended) { return; }
    g->stop = stop;
    g->changed.notify_all();
    // A member's stop request runs with the group's mutex held, so it cannot retire meanwhile
    // and take what the request reads with it. A request therefore never takes this mutex.
    for (auto* member : g->live) {
      member->request_stop(stop);
    }
    if (g->over()) {
      g->ended = true;
      over     = true;
      permit   = std::move(g->permit);
    }
  }
  if (over) { end(g, std::move(permit)); }
}

void query_group_registry::end(const std::shared_ptr<group>& g,
                               query_admission::permit permit) noexcept
{
  // The group has ended, so no member adds to these.
  for (auto const& [service, query] : g->exchanges) {
    try {
      exchange::end_query(*service, query);
    } catch (std::exception const& e) {
      SIRIUS_LOG_WARN(
        "Query group {}: ending exchange query {} failed: {}", g->id, query, e.what());
    } catch (...) {  // NOLINT(bugprone-empty-catch) the group ends whatever this raised
    }
  }
  g->exchanges.clear();
  permit.reset();
  try {
    // The stop of an ended group does not change.
    auto const normal_end = g->stop && g->stop->normal_end;
    std::lock_guard lock(_mutex);
    _groups.erase(g->id);
    remember_ended(g->id, normal_end);
  } catch (...) {  // NOLINT(bugprone-empty-catch)
  }
  _watch.notify_all();
}

void query_group_registry::remember_ended(std::uint64_t id, bool normal_end)
{
  if (!_ended_ids.emplace(id, normal_end).second) { return; }
  _ended_order.push_back(id);
  if (_ended_order.size() > kEndedIdsKept) {
    _ended_ids.erase(_ended_order.front());
    _ended_order.pop_front();
  }
}

void query_group_registry::watch_deadlines()
{
  std::unique_lock lock(_mutex);
  while (!_closing) {
    std::optional<std::chrono::steady_clock::time_point> next;
    std::vector<std::shared_ptr<group>> due;
    auto const now = std::chrono::steady_clock::now();
    for (auto const& [id, g] : _groups) {
      if (!g->deadline || g->deadline_fired) { continue; }
      if (*g->deadline <= now) {
        g->deadline_fired = true;
        due.push_back(g);
      } else if (!next || *g->deadline < *next) {
        next = g->deadline;
      }
    }
    if (!due.empty()) {
      lock.unlock();
      for (auto const& g : due) {
        stop(
          g,
          query_group_stop{std::make_exception_ptr(sirius::invalid_input_exception(
                             "query group " + std::to_string(g->id) + " reached its deadline of " +
                             std::to_string(g->options.timeout.count()) + " ms")),
                           false});
      }
      lock.lock();
      continue;
    }
    if (next) {
      _watch.wait_until(lock, *next);
    } else {
      _watch.wait(lock);
    }
  }
}

}  // namespace sirius::exec
