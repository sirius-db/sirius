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

#include "log/logging.hpp"

namespace sirius::exchange {
using namespace std::chrono_literals;
std::shared_ptr<exchange_background> make_exchange_background(
  unsigned slots, std::chrono::milliseconds claim_timeout)
{
  return std::make_shared<exchange_background>(slots, claim_timeout);
}

exchange_background::exchange_background(unsigned slots, std::chrono::milliseconds claim_timeout)
  : capacity(std::make_shared<detail::retirement_capacity>(slots, claim_timeout)),
    executor(slots, *cancellations, *capacity)
{
  maintenance = std::thread([this] { maintain(); });
}

exchange_background::~exchange_background()
{
  stopping.store(true, std::memory_order_release);
  cancellations->wake();
  maintenance.join();
  cancellations->close();
}

void exchange_background::subscribe(std::shared_ptr<detail::runtime_maintenance> const& owner)
{
  owner->directory->maintenance = owner;
  auto interval                 = owner->opts.expiry_poll_interval;
  if (interval <= 0ms) return;
  {
    std::lock_guard lock{mutex};
    subscriptions.emplace(clock::now() + interval, owner);
    owner->subscribed = true;
  }
  cancellations->wake();
}

void exchange_background::unsubscribe(detail::runtime_maintenance* owner)
{
  std::lock_guard lock{mutex};
  owner->subscribed = false;
  std::erase_if(subscriptions,
                [&](auto const& entry) { return entry.second.lock().get() == owner; });
}

exchange_background::clock::time_point exchange_background::poll_one()
{
  decltype(subscriptions)::node_type node;
  {
    std::lock_guard lock{mutex};
    auto it = subscriptions.begin();
    if (it == subscriptions.end()) return clock::time_point::max();
    if (it->first > clock::now()) return it->first;
    node = subscriptions.extract(it);
  }
  // Run one bounded slice between cancellation turns. A large waiting set
  // continues on the next turn without waiting another full poll interval.
  if (auto runtime = node.mapped().lock()) {
    bool more = false;
    try {
      more = runtime->poll_expiry();
    } catch (...) {
      log::log_noexcept([] { SIRIUS_LOG_WARN("local exchange: expiry poll threw"); });
    }
    std::lock_guard lock{mutex};
    if (runtime->subscribed) {
      node.key() = clock::now() + (more ? 0ms : runtime->opts.expiry_poll_interval);
      subscriptions.insert(std::move(node));
    }
  }
  return clock::now();
}

void exchange_background::maintain() noexcept
{
  using result                       = detail::runtime_maintenance::progress;
  detail::cancellation_ticket *ready = nullptr, *blocked = nullptr;
  auto retry_at = clock::time_point::max();
  auto service  = [&] {
    return std::min({poll_one(), executor.scale(), capacity->poll(clock::now())});
  };
  while (!stopping.load(std::memory_order_acquire)) {
    auto* due = clock::now() >= retry_at ? std::exchange(blocked, nullptr) : nullptr;
    if (due) retry_at = clock::time_point::max();
    unsigned turns = 0;
    for (auto* list : {cancellations->take(), std::exchange(ready, nullptr), due}) {
      while (list) {
        if (++turns % 32 == 0) service();
        std::unique_ptr<detail::cancellation_ticket> job(list);
        list = job->next;
        if (auto owner = job->owner.lock()) {
          auto runtime = owner->maintenance.lock();
          if (!runtime) continue;
          auto state = runtime->cleanup(*job);
          if (state == result::done) continue;
          auto& queue = state == result::busy ? blocked : ready;
          job->next   = queue;
          queue       = job.release();
        }
      }
    }
    if (blocked && retry_at == clock::time_point::max()) retry_at = clock::now() + 200us;
    auto deadline = std::min(service(), retry_at);
    if (!ready) cancellations->wait_until(deadline);
  }
  for (auto* list : {ready, blocked})
    while (list) {
      auto* job = list;
      list      = job->next;
      delete job;
    }
}
}  // namespace sirius::exchange
