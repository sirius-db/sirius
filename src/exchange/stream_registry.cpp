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

#include "exchange/stream_registry.hpp"

#include "log/logging.hpp"
#include "sirius/exception.hpp"

#include <algorithm>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sirius::exchange {
namespace {

constexpr execution_id no_query{};
constexpr execution_id first_query{0, 1};
constexpr execution_id last_execution{std::numeric_limits<std::uint64_t>::max(),
                                      std::numeric_limits<std::uint64_t>::max()};

/// The execution after @p e, or @p e itself when it is the last.
constexpr execution_id next_or_last(execution_id e) noexcept
{
  if (e == last_execution) { return e; }
  return e.lo == std::numeric_limits<std::uint64_t>::max() ? execution_id{e.hi + 1, 0}
                                                           : execution_id{e.hi, e.lo + 1};
}

std::string what_of(std::exception_ptr const& error)
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& e) {
    return e.what();
  } catch (...) {
    return "unknown error";
  }
}

}  // namespace

void stream_registry::execution_ranges::add(execution_id first, execution_id last)
{
  // Merge [first, last] with the ranges it overlaps or touches, then advance the watermark.
  auto lo = first;
  auto hi = last;
  auto it = _above.upper_bound(lo);
  if (it != _above.begin()) {
    if (auto const before = std::prev(it); next_or_last(before->second) >= lo) {
      lo = before->first;
      hi = std::max(hi, before->second);
      it = _above.erase(before);
    }
  }
  while (it != _above.end() && it->first <= next_or_last(hi)) {
    hi = std::max(hi, it->second);
    it = _above.erase(it);
  }
  if (lo <= next_or_last(_watermark)) {
    _watermark = std::max(_watermark, hi);
  } else {
    _above.emplace(lo, hi);
  }
}

bool stream_registry::execution_ranges::contains(execution_id execution) const
{
  if (execution == no_query) { return false; }
  if (execution <= _watermark) { return true; }
  auto const after = _above.upper_bound(execution);
  return after != _above.begin() && execution <= std::prev(after)->second;
}

bool stream_registry::attach(inbox_key const& key, std::shared_ptr<inbound> receiver)
{
  if (!receiver) { throw sirius::invalid_input_exception("exchange: null receiver"); }
  // Replayed under the lock, so nothing arriving meanwhile overtakes what was held.
  std::lock_guard lock{_mutex};
  if (_forgotten.contains(key.execution)) {
    throw sirius::invalid_input_exception(
      "exchange: execution {:016x}{:016x} was already forgotten",
      key.execution.hi,
      key.execution.lo);
  }
  auto const [slot, inserted] = _receivers.emplace(key, receiver);
  if (!inserted) { return false; }
  try {
    if (auto it = _held.find(key); it != _held.end()) {
      for (auto& e : it->second) {
        if (e.data) {
          receiver->on_batch(e.from, e.sequence, std::move(e.data));
        } else {
          receiver->on_end_with_estimate(e.from, e.input);
        }
      }
      _held.erase(it);
    }
    if (_error) { receiver->on_error(_error); }
    if (auto it = _failed.find(key.execution); it != _failed.end()) {
      receiver->on_error(it->second);
    }
  } catch (...) {
    // The caller never got a receiver it could detach: leave the inbox as detach() would.
    _receivers.erase(slot);
    _held.erase(key);
    if (!ended_locked(key.execution)) { _detached.insert(key); }
    throw;
  }
  return true;
}

void stream_registry::detach(inbox_key const& key)
{
  std::lock_guard lock{_mutex};
  _receivers.erase(key);
  _held.erase(key);
  // Sources go with their plan, which can outlive the execution ending.
  if (!ended_locked(key.execution)) { _detached.insert(key); }
}

std::shared_ptr<inbound> stream_registry::receiver_of(inbox_key const& key, held event)
{
  std::lock_guard lock{_mutex};
  // Delivery goes on until the owner has stopped what delivers, after _held was cleared: a batch
  // kept now would outlive the memory space it lives in.
  if (_shut_down || _error) { return nullptr; }
  if (_forgotten.contains(key.execution)) { return nullptr; }
  if (_failed.contains(key.execution)) { return nullptr; }
  if (auto it = _receivers.find(key); it != _receivers.end()) { return it->second; }
  if (!_retired.contains(key.execution) && !_detached.contains(key)) {
    _held[key].push_back(std::move(event));
  }
  return nullptr;
}

void stream_registry::deliver(stream_key const& key,
                              std::uint64_t sequence,
                              std::shared_ptr<cucascade::data_batch> batch)
{
  if (!batch) { throw sirius::invalid_input_exception("exchange: null batch"); }
  if (auto r = receiver_of(key.inbox(), {key.sender, sequence, batch})) {
    r->on_batch(key.sender, sequence, std::move(batch));
  }
}

void stream_registry::end(stream_key const& key, input_estimate input)
{
  if (auto r = receiver_of(key.inbox(), {key.sender, 0, nullptr, input})) {
    r->on_end_with_estimate(key.sender, input);
  }
}

std::optional<std::vector<stream_registry::receiver>> stream_registry::fail(
  execution_id execution, std::exception_ptr error, absl::FunctionRef<void()> cancel_senders)
{
  if (!error) { throw sirius::invalid_input_exception("exchange: null error"); }
  std::lock_guard lock{_mutex};
  if (ended_locked(execution) || !_failed.emplace(execution, std::move(error)).second) {
    return std::nullopt;
  }
  // A retry will see the recorded failure even if growing the snapshot throws.
  cancel_senders();
  std::vector<receiver> receivers;
  for (auto const& [key, r] : _receivers) {
    if (key.execution == execution) { receivers.emplace_back(key, r); }
  }
  std::erase_if(_held, [execution](auto const& h) { return h.first.execution == execution; });
  return receivers;
}

std::vector<stream_registry::receiver> stream_registry::fail_all(std::exception_ptr error)
{
  if (!error) { throw sirius::invalid_input_exception("exchange: null error"); }
  std::lock_guard lock{_mutex};
  if (!_error) { _error = std::move(error); }
  return {_receivers.begin(), _receivers.end()};
}

void stream_registry::tell(std::vector<receiver> const& receivers,
                           std::exception_ptr const& error) noexcept
{
  for (auto const& [key, r] : receivers) {
    try {
      r->on_error(error);
    } catch (...) {
      // Nor does a warning that cannot be written: wording it allocates.
      auto const thrown = std::current_exception();
      log::log_noexcept([&] {
        SIRIUS_LOG_WARN(
          "exchange: the receiver of edge {} of execution {:016x}{:016x} on worker {} threw when "
          "told of an error: {}",
          key.edge,
          key.execution.hi,
          key.execution.lo,
          key.receiver,
          what_of(thrown));
      });
    }
  }
}

std::exception_ptr stream_registry::failure() const
{
  std::lock_guard lock{_mutex};
  return _error;
}

std::exception_ptr stream_registry::failure(execution_id execution) const
{
  std::lock_guard lock{_mutex};
  if (_error) { return _error; }
  auto const it = _failed.find(execution);
  return it == _failed.end() ? nullptr : it->second;
}

void stream_registry::shut_down(std::exception_ptr error)
{
  if (!error) { throw sirius::invalid_input_exception("exchange: null error"); }
  std::lock_guard lock{_mutex};
  if (!_error) { _error = std::move(error); }
  _shut_down = true;
  _held.clear();
  _receivers.clear();
}

bool stream_registry::ended_locked(execution_id execution) const
{
  return _forgotten.contains(execution) || _retired.contains(execution);
}

bool stream_registry::forgotten(execution_id execution) const
{
  std::lock_guard lock{_mutex};
  return _forgotten.contains(execution);
}

bool stream_registry::retired(execution_id execution) const
{
  std::lock_guard lock{_mutex};
  return _retired.contains(execution);
}

void stream_registry::forget(execution_id execution) { forget_range(execution, execution); }

void stream_registry::forget_range(execution_id first, execution_id last)
{
  first = std::max(first, first_query);
  if (first > last) { return; }
  std::lock_guard lock{_mutex};
  _forgotten.add(first, last);
  auto const in_range = [first, last](execution_id e) { return e >= first && e <= last; };
  std::erase_if(_receivers, [&](auto const& r) { return in_range(r.first.execution); });
  std::erase_if(_detached, [&](inbox_key const& key) { return in_range(key.execution); });
  std::erase_if(_held, [&](auto const& h) { return in_range(h.first.execution); });
  _failed.erase(_failed.lower_bound(first), _failed.upper_bound(last));
}

void stream_registry::retire_range(execution_id first, execution_id last)
{
  first = std::max(first, first_query);
  if (first > last) { return; }
  std::lock_guard lock{_mutex};
  _retired.add(first, last);
  auto const in_range = [first, last](execution_id e) { return e >= first && e <= last; };
  std::erase_if(_detached, [&](inbox_key const& key) { return in_range(key.execution); });
  std::erase_if(_held, [&](auto const& h) { return in_range(h.first.execution); });
  _failed.erase(_failed.lower_bound(first), _failed.upper_bound(last));
}

std::optional<stream_registry::receiver> stream_registry::next_receiver(
  std::optional<inbox_key> after) const
{
  std::lock_guard lock{_mutex};
  auto const next = after ? _receivers.upper_bound(*after) : _receivers.begin();
  if (next == _receivers.end()) { return std::nullopt; }
  return *next;
}

}  // namespace sirius::exchange
