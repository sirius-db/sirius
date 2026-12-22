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

#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <utility>

namespace sirius::pipeline {

/// One manager admits tasks for a GPU. Workers return their charges when their callbacks are
/// destroyed, including on discard. The account can outlive the manager during executor shutdown.
/// This bounds estimated concurrent demand only. cuCascade still owns actual reservations.
class gpu_task_admission {
  struct account {
    std::mutex mutex;
    std::condition_variable released;
    std::size_t bytes{0};
    std::size_t active{0};
  };

 public:
  class permit {
   public:
    permit()                  = default;
    permit(permit&&) noexcept = default;
    ~permit()
    {
      if (!account_) { return; }
      {
        std::lock_guard lock(account_->mutex);
        account_->bytes -= bytes_;
        --account_->active;
      }
      account_->released.notify_one();
    }

   private:
    friend class gpu_task_admission;
    permit(std::shared_ptr<account> owner, std::size_t bytes) noexcept
      : account_(std::move(owner)), bytes_(bytes)
    {
    }
    std::shared_ptr<account> account_;
    std::size_t bytes_{0};
  };

  /// Missing, zero or invalid percentages disable admission. Avoid overflow for unlimited spaces.
  static std::size_t budget_bytes(std::size_t limit, std::string_view setting) noexcept
  {
    if (setting.empty()) { return 0; }
    unsigned percent     = 0;
    auto const end       = setting.data() + setting.size();
    auto const [ptr, ec] = std::from_chars(setting.data(), end, percent);
    if (ec != std::errc{} || ptr != end || percent > 100) { return 0; }
    return (limit / 100) * percent + (limit % 100) * percent / 100;
  }

  explicit gpu_task_admission(std::size_t budget) noexcept : budget_(budget) {}

  /// Re-estimate after a wait. Placement, operator history and the cost of reloading inputs
  /// may have changed. Call external code only outside the account lock.
  template <typename Estimate, typename Cancelled>
  [[nodiscard]] std::optional<permit> acquire(Estimate estimate, Cancelled cancelled)
  {
    std::size_t bytes = estimate();
    if (!budget_) { return permit{}; }
    if (!account_) { account_ = std::make_shared<account>(); }
    bool waited = false;
    for (;;) {
      std::unique_lock lock(account_->mutex);
      if (fits(bytes)) {
        account_->bytes += bytes;
        ++account_->active;
        ++admitted_;
        if (waited) { ++deferred_; }
        if (account_->active > peak_) { peak_ = account_->active; }
        return permit{account_, bytes};
      }
      waited = true;
      // Cancellation and shutdown do not necessarily release a running task's permit.
      do {
        account_->released.wait_for(lock, std::chrono::milliseconds(10));
        lock.unlock();
        if (cancelled()) { return std::nullopt; }
        lock.lock();
      } while (!fits(bytes));
      lock.unlock();
      bytes = estimate();
    }
  }

  // Only the admitting manager accesses these counters.
  std::size_t budget() const noexcept { return budget_; }
  std::size_t admitted() const noexcept { return admitted_; }
  std::size_t deferred() const noexcept { return deferred_; }
  std::size_t peak() const noexcept { return peak_; }

 private:
  bool fits(std::size_t bytes) const noexcept
  {
    // Even an oversized retry must make progress alone. Never wrap the sum of two estimates.
    return account_->active == 0 || (bytes <= budget_ && account_->bytes <= budget_ - bytes);
  }

  std::size_t const budget_;
  std::shared_ptr<account> account_;
  std::size_t admitted_{0};
  std::size_t deferred_{0};
  std::size_t peak_{0};
};

}  // namespace sirius::pipeline
