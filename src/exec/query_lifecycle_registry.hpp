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

#include "cuda/device_health.hpp"
#include "cuda/gpu_completion.hpp"
#include "query_id.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius::exec {

enum class query_lifecycle_state : std::uint8_t { open, quiescing };

/// Captured at submission acquisition; callers must not re-read the registry to diagnose refusal.
enum class query_submission_status : std::uint8_t { accepted, quiescing, unknown };

/**
 * @brief Per-query submission gates and explicit work accounting.
 *
 * A submission guard registers a publisher atomically with checking that its query is open.
 * quiesce_and_wait_for_submissions() closes that gate and waits for admitted publishers BEFORE
 * callers drain queues. No lifecycle mutex is held while constructing, pushing or destroying work.
 * Every publication (including retries and transfers) must acquire a guard and retain it through
 * insertion. A refused publication must dispose of its work under the caller's existing ownership.
 *
 * A move-only work_lease can be taken from a submission and carried through queued/in-hand/running
 * work. Its count does not change on transfer. The control block can retain the execution's
 * physical plan independently of its front-end engine. Repository and scan-state ownership
 * stays in the runtime until publication, work and borrow retirement complete.
 *
 * Production tasks and creator requests retain leases through destruction and completion
 * callbacks. Spill candidates borrow their victim's query. Scan producers use their existing
 * scoped dispatcher join before providers are released. accepts_work() remains advisory.
 */
class query_lifecycle_registry {
 public:
  // Distinguish a health refusal before registration from an initialization failure.
  // Front ends translate this into their own runtime-unavailable/fallback exception.
  class runtime_unavailable_error : public std::runtime_error {
   public:
    runtime_unavailable_error()
      : std::runtime_error("Sirius GPU runtime is unavailable after a fatal device error")
    {
    }
  };

  struct diagnostic {
    query_id_t query_id{};
    std::chrono::steady_clock::time_point admitted{}, retiring{}, completed{}, first_memory_wait{};
    // Outstanding counts, not lifetime totals. Retired submissions/work are necessarily zero.
    std::size_t submissions{}, work{}, memory_waiters{};
    std::string error;
  };

 private:
  struct query_control {
    std::mutex mutex;
    std::condition_variable idle;
    query_lifecycle_state state{query_lifecycle_state::open};
    std::size_t submissions{0};
    std::size_t work{0};
    // Opaque ownership only: never cast or dereference this pointer. Converting from
    // shared_ptr<T> preserves the original control block and deleter for correct destruction.
    std::shared_ptr<void> resources;
    // First unconfirmed GPU completion reported for this query: its cleanup retains resources.
    std::optional<unjoined_gpu_work> unconfirmed;
    diagnostic status;
  };

 public:
  class submission_guard;

  /// A claim on query-owned resources. Release only after the last callback/destructor/device use.
  /// The control block survives registry destruction; the execution owner must outlive its users.
  class work_lease {
   public:
    work_lease()                             = default;
    work_lease(const work_lease&)            = delete;
    work_lease& operator=(const work_lease&) = delete;
    work_lease(work_lease&& other) noexcept : control_(std::move(other.control_)) {}
    work_lease& operator=(work_lease&& other) noexcept
    {
      if (this != &other) {
        reset();
        control_ = std::move(other.control_);
      }
      return *this;
    }
    ~work_lease() { reset(); }

    explicit operator bool() const noexcept { return control_ != nullptr; }

    void reset() noexcept
    {
      if (auto control = std::exchange(control_, nullptr)) {
        bool notify = false;
        {
          std::lock_guard lock(control->mutex);
          --control->work;
          notify = control->state == query_lifecycle_state::quiescing && control->work == 0 &&
                   control->submissions == 0;
        }
        if (notify) { control->idle.notify_all(); }
      }
    }

   private:
    friend class query_lifecycle_registry;
    friend class submission_guard;
    // The acquiring operation increments the count while checking the gate under the same lock.
    explicit work_lease(std::shared_ptr<query_control> control) noexcept
      : control_(std::move(control))
    {
    }
    std::shared_ptr<query_control> control_;
  };

  /// Short-lived publisher registration. Keep through insertion (or abandoned-work destruction),
  /// never through task execution or a wait for worker/memory capacity. Destruction settles it.
  class submission_guard {
   public:
    submission_guard()                                   = default;
    submission_guard(const submission_guard&)            = delete;
    submission_guard& operator=(const submission_guard&) = delete;
    submission_guard(submission_guard&& other) noexcept
      : control_(std::move(other.control_)),
        owns_work_(std::exchange(other.owns_work_, false)),
        status_(std::exchange(other.status_, query_submission_status::unknown))
    {
    }
    submission_guard& operator=(submission_guard&& other) noexcept
    {
      if (this != &other) {
        finish();
        control_   = std::move(other.control_);
        owns_work_ = std::exchange(other.owns_work_, false);
        status_    = std::exchange(other.status_, query_submission_status::unknown);
      }
      return *this;
    }
    ~submission_guard() { finish(); }

    explicit operator bool() const noexcept { return control_ != nullptr; }
    [[nodiscard]] query_submission_status status() const noexcept { return status_; }

    /// Transfer the counted claim into a work item before publishing it. May be called once.
    [[nodiscard]] work_lease take_work_lease()
    {
      if (!control_ || !owns_work_) {
        throw std::logic_error("submission has no work lease to transfer");
      }
      owns_work_ = false;
      return work_lease{control_};
    }

    /// Publication is over. If no lease was transferred, release its work count as well.
    void finish() noexcept
    {
      if (auto control = std::exchange(control_, nullptr)) {
        bool notify = false;
        {
          std::lock_guard lock(control->mutex);
          // Both counts belong to this control block. Release them together, so a publisher
          // waiter cannot observe leftover untransferred work and we acquire the mutex once.
          if (std::exchange(owns_work_, false)) { --control->work; }
          --control->submissions;
          // This is the only transition here that can satisfy either wait predicate.
          notify = control->state == query_lifecycle_state::quiescing && control->submissions == 0;
        }
        if (notify) { control->idle.notify_all(); }
      }
    }

   private:
    friend class query_lifecycle_registry;
    explicit submission_guard(query_submission_status status) : status_(status) {}
    explicit submission_guard(std::shared_ptr<query_control> control) noexcept
      : control_(std::move(control)), owns_work_(true), status_(query_submission_status::accepted)
    {
    }
    std::shared_ptr<query_control> control_;
    // Avoid retaining two shared_ptr references until the work claim actually leaves the guard.
    bool owns_work_{false};
    query_submission_status status_{query_submission_status::unknown};
  };

  /// Diagnostic accounting follows a parked task, without granting resource access.
  class memory_wait_guard {
   public:
    memory_wait_guard() = default;
    memory_wait_guard(memory_wait_guard&& other) noexcept : control_(std::move(other.control_)) {}
    memory_wait_guard& operator=(memory_wait_guard&& other) noexcept
    {
      if (this != &other) {
        reset();
        control_ = std::move(other.control_);
      }
      return *this;
    }
    ~memory_wait_guard() { reset(); }
    explicit operator bool() const noexcept { return bool(control_); }
    void reset() noexcept
    {
      if (auto c = std::exchange(control_, nullptr)) {
        std::lock_guard lock(c->mutex);
        --c->status.memory_waiters;
      }
    }

   private:
    friend class query_lifecycle_registry;
    explicit memory_wait_guard(std::shared_ptr<query_control> c) : control_(std::move(c)) {}
    std::shared_ptr<query_control> control_;
  };

  memory_wait_guard begin_memory_wait(query_id_t id)
  {
    auto c = find(id);
    if (!c) return {};
    std::lock_guard lock(c->mutex);
    ++c->status.memory_waiters;
    if (c->status.first_memory_wait == std::chrono::steady_clock::time_point{})
      c->status.first_memory_wait = std::chrono::steady_clock::now();
    return memory_wait_guard(std::move(c));
  }

  void record_error(query_id_t id, std::exception_ptr error) noexcept
  {
    try {
      auto c = find(id);
      if (!c) return;
      std::lock_guard lock(c->mutex);
      if (!c->status.error.empty()) return;
      c->status.error = exception_message(error);
    } catch (...) {
    }  // Diagnostics must never interfere with completion/retirement.
  }
  /// Classify while the original exception type is available, before error-result conversion.
  /// Fatal device errors close publication for every query; ordinary errors stay query-local.
  /// Unconfirmed GPU completion also closes publication, but only the reporting query retains
  /// its resources: other queries confirmed their own work and still release and replay. A
  /// report without a registered query cannot be attributed and blocks every query's cleanup.
  /// Does not wait for work (safe inside workers) or replace the caller's original exception.
  bool report_failure(std::exception_ptr error, std::optional<query_id_t> id = {}) noexcept
  {
    std::optional<cudaError_t> status;
    std::optional<unjoined_gpu_work> unjoined;
    try {
      if (error) std::rethrow_exception(error);
    } catch (unjoined_gpu_work const& failure) {
      unjoined = with_nested_cause(failure);
      if (failure.error_code() != cudaSuccess) status = failure.error_code();
    } catch (...) {
      status = fatal_device_status(error);
    }
    if (id) record_error(*id, error);
    if (!status && !unjoined) return false;
    // Format outside the registry lock. Retain text/status, not an exception_ptr
    // whose custom exception could keep query resources alive after retirement.
    auto message    = exception_message(error);
    bool attributed = false;
    try {
      if (unjoined && id) {
        if (auto control = find(*id)) {
          std::lock_guard lock(control->mutex);
          if (!control->unconfirmed) control->unconfirmed = unjoined;
          attributed = true;
        }
      }
      std::lock_guard lock(mutex_);
      // Record the retain-all decision before failed health becomes visible: a query that sees
      // the failure and starts its cleanup must already find it.
      if (unjoined && !attributed && !unattributed_unconfirmed_) {
        unattributed_unconfirmed_ = unjoined;
      }
      if (!runtime_failed()) {
        runtime_failure_status_  = status.value_or(cudaSuccess);
        runtime_failure_message_ = std::move(message);
        // Publish only after the originating diagnostic is available to health polls.
        runtime_failed_.store(true, std::memory_order_release);
      }
    } catch (...) {
      // Recording the cause failed; retain every query rather than none.
      if (unjoined && !attributed) unattributed_.store(true, std::memory_order_release);
      runtime_failed_.store(true, std::memory_order_release);
    }
    // Diagnostic only: cleanup decisions read the per-query and unattributed causes above.
    if (unjoined) unsafe_completion_.store(true, std::memory_order_release);
    try {
      quiesce_all();
    } catch (...) {
      // Health remains latched even if closing a gate fails.
    }
    return true;
  }
  bool runtime_failed() const noexcept { return runtime_failed_.load(std::memory_order_acquire); }
  /// Whether any GPU completion in this runtime could not be confirmed.
  bool unsafe_completion() const noexcept
  {
    return unsafe_completion_.load(std::memory_order_acquire);
  }
  /// The unconfirmed completion that forbids releasing @p query_id, with its status and stage:
  /// the query's own, or one that could not be attributed to any registered query.
  [[nodiscard]] std::optional<unjoined_gpu_work> unconfirmed_completion(query_id_t query_id) const
  {
    if (auto control = find(query_id)) {
      std::lock_guard lock(control->mutex);
      if (control->unconfirmed) return control->unconfirmed;
    }
    // Read under the lock that published failed health, so a cleanup that observed the failure
    // also observes an unattributed cause recorded with it.
    std::lock_guard lock(mutex_);
    if (unattributed_unconfirmed_) return unattributed_unconfirmed_;
    // Set without a cause only if recording it failed.
    if (unattributed_.load(std::memory_order_acquire)) return unjoined_gpu_work{};
    return std::nullopt;
  }
  void require_gpu_completion(query_id_t query_id) const
  {
    if (auto failure = unconfirmed_completion(query_id)) throw *failure;
  }
  /// A copy of @p failure that also keeps a bounded copy of a throw_with_nested cause, which
  /// copying by value drops. A diagnostic the failure already carries takes precedence.
  [[nodiscard]] static unjoined_gpu_work with_nested_cause(
    unjoined_gpu_work const& failure) noexcept
  {
    unjoined_gpu_work copy = failure;
    if (!*copy.prior_error()) {
      if (auto const* nested = dynamic_cast<std::nested_exception const*>(&failure);
          nested && nested->nested_ptr()) {
        copy.remember_prior_error(nested->nested_ptr());
      }
    }
    return copy;
  }
  /// Stage, CUDA status and bounded earlier diagnostic; `what()` alone carries none of them.
  [[nodiscard]] static std::string describe(unjoined_gpu_work const& failure)
  {
    std::string message = failure.what();
    message += " at ";
    message += completion_point_name(failure.point());
    if (failure.error_code() != cudaSuccess) {
      message += ": ";
      message += cudaGetErrorName(failure.error_code());
    }
    if (*failure.prior_error()) {
      message += "; earlier error: ";
      message += failure.prior_error();
    }
    return message;
  }

  /// First fatal cause, including its status even when the exception text omits it.
  /// Survives query retirement; empty when no fatal device error or unconfirmed GPU completion
  /// has been reported. An unconfirmed completion whose wait returned no CUDA error has no
  /// status prefix.
  std::string runtime_failure_message() const
  {
    std::lock_guard lock(mutex_);
    if (runtime_failure_status_ == cudaSuccess) return runtime_failure_message_;
    return std::string(cudaGetErrorName(runtime_failure_status_)) + ": " + runtime_failure_message_;
  }

  /// Live owners plus the last 128 retired owners. No plans/buffers are retained by history.
  std::vector<diagnostic> diagnostics() const
  {
    std::lock_guard registry_lock(mutex_);
    std::vector<diagnostic> result;
    for (auto const& d : history_)
      if (d) result.push_back(*d);
    for (auto const& [id, c] : queries_) {
      std::lock_guard lock(c->mutex);
      result.push_back(c->status);
      result.back().submissions = c->submissions;
      result.back().work        = c->work;
    }
    return result;
  }
  std::uint64_t completed_count() const
  {
    std::lock_guard lock(mutex_);
    return completed_;
  }

  struct query_activity {
    std::size_t submissions{0};
    std::size_t work{0};
  };

  query_lifecycle_registry()                                           = default;
  query_lifecycle_registry(const query_lifecycle_registry&)            = delete;
  query_lifecycle_registry& operator=(const query_lifecycle_registry&) = delete;

  /// Register once before any producer runs. Duplicate registration is an error, including an
  /// attempt to reopen a quiescing query: reopening would invalidate cleanup's closed-gate proof.
  void open_query(sirius::query_id_t query_id)
  {
    (void)open_query_if(query_id, []() noexcept { return true; });
  }

  // The final check runs under the publication lock after allocation. Only
  // read atomic state here. No callbacks into the host or admission monitor.
  template <class Check>
  [[nodiscard]] bool open_query_if(sirius::query_id_t query_id, Check check)
  {
    static_assert(noexcept(check()));
    std::lock_guard lock(mutex_);
    if (runtime_failed()) throw runtime_unavailable_error();
    if (queries_.contains(query_id)) {
      throw std::logic_error("query lifecycle already registered");
    }
    auto control             = std::make_shared<query_control>();
    control->status.query_id = query_id;
    control->status.admitted = std::chrono::steady_clock::now();
    auto it                  = queries_.emplace(query_id, std::move(control)).first;
    if (check()) return true;
    queries_.erase(it);
    return false;
  }

  [[nodiscard]] submission_guard try_begin_submission(sirius::query_id_t query_id)
  {
    auto control = find(query_id);
    if (!control) { return submission_guard{query_submission_status::unknown}; }
    std::lock_guard lock(control->mutex);
    if (control->state != query_lifecycle_state::open) {
      return submission_guard{query_submission_status::quiescing};
    }
    ++control->submissions;
    ++control->work;
    return submission_guard{std::move(control)};
  }

  /// Register an independent resource borrower. For queue publication use try_begin_submission.
  [[nodiscard]] work_lease try_acquire_work(sirius::query_id_t query_id)
  {
    auto control = find(query_id);
    if (!control) { return {}; }
    std::lock_guard lock(control->mutex);
    if (control->state != query_lifecycle_state::open) { return {}; }
    ++control->work;
    return work_lease{std::move(control)};
  }

  /// Stop new submissions/borrows without waiting. Safe for a worker to call on its own query.
  /// Previously admitted publishers may still push until wait_for_submissions() has returned.
  void quiesce(sirius::query_id_t query_id)
  {
    if (auto control = find(query_id)) {
      std::lock_guard lock(control->mutex);
      mark_quiescing(*control);
    }
  }

  /// Query-owner barrier before queue drains. Never call while holding this query's submission
  /// guard, a queue lock, or another lock an admitted publisher needs. Unknown IDs are a no-op.
  void quiesce_and_wait_for_submissions(sirius::query_id_t query_id)
  {
    if (auto control = find(query_id)) {
      std::unique_lock lock(control->mutex);
      mark_quiescing(*control);
      control->idle.wait(lock, [&] { return control->submissions == 0; });
    }
  }

  /// Wait after quiesce, before draining queues. Exposed separately for cancellation coordinators.
  void wait_for_submissions(sirius::query_id_t query_id)
  {
    if (auto control = find(query_id)) {
      std::unique_lock lock(control->mutex);
      require_quiescing(*control);
      control->idle.wait(lock, [&] { return control->submissions == 0; });
    }
  }

  /// Wait after closing publication and disposing of queued work. This counts ONLY explicit
  /// leases, not unconverted users. Must not be called by a holder of one of this query's leases.
  void wait_for_work(sirius::query_id_t query_id)
  {
    if (auto control = find(query_id)) {
      std::unique_lock lock(control->mutex);
      require_quiescing(*control);
      control->idle.wait(lock, [&] { return control->submissions == 0 && control->work == 0; });
    }
  }

  /// Keep the execution's plan alive independently of its front-end engine. Registration
  /// precedes publication; an unknown ID is a missing registration, not a standalone mode.
  /// Requires a non-null owner; queries without resources should omit this call.
  void retain_resources(query_id_t query_id, std::shared_ptr<void> resources)
  {
    if (!resources) { throw std::invalid_argument("query resources require a non-null owner"); }
    auto control = find(query_id);
    if (!control) { throw std::logic_error("query resources require lifecycle registration"); }
    std::lock_guard lock(control->mutex);
    if (control->state != query_lifecycle_state::open || control->resources) {
      throw std::logic_error("query resources already registered or retiring");
    }
    control->resources = std::move(resources);
  }

  /// Retire resources only after all asynchronous users and cleanup that borrows them.
  /// Run destructors outside both locks: they can invoke callbacks into the runtime.
  void release_resources(query_id_t query_id)
  {
    require_gpu_completion(query_id);
    std::shared_ptr<void> resources;
    if (auto control = find(query_id)) {
      std::lock_guard lock(control->mutex);
      require_quiescing(*control);
      require_idle(*control);
      resources = std::move(control->resources);
    }
  }

  /// Forget a retired query. Refuse to erase live accounting. Unknown IDs are a no-op, so failed
  /// initialization and repeated cleanup are supported. Existing drains are still mandatory.
  void close(sirius::query_id_t query_id)
  {
    require_gpu_completion(query_id);
    std::shared_ptr<query_control> retired;
    {
      std::lock_guard registry_lock(mutex_);
      auto it = queries_.find(query_id);
      if (it == queries_.end()) { return; }
      retired = it->second;
      std::lock_guard lock(retired->mutex);
      require_idle(*retired);
      mark_quiescing(*retired);
      retired->status.completed                = std::chrono::steady_clock::now();
      history_[completed_++ % history_.size()] = std::move(retired->status);
      queries_.erase(it);
    }
  }

  /// Advisory snapshot only. Use a submission guard to authorize a subsequent queue push.
  [[nodiscard]] bool accepts_work(sirius::query_id_t query_id) const
  {
    return state(query_id) == query_lifecycle_state::open;
  }

  /// Wait between nonblocking reservation attempts; query retirement wakes all waiters.
  /// The timeout also bounds executor-stop detection and retries after memory is returned.
  bool wait_for_quiescing(query_id_t query_id, std::chrono::milliseconds timeout) const
  {
    auto control = find(query_id);
    if (!control) return true;
    std::unique_lock lock(control->mutex);
    return control->idle.wait_for(
      lock, timeout, [&] { return control->state != query_lifecycle_state::open; });
  }

  [[nodiscard]] std::optional<query_lifecycle_state> state(sirius::query_id_t query_id) const
  {
    auto control = find(query_id);
    if (!control) { return std::nullopt; }
    std::lock_guard lock(control->mutex);
    return control->state;
  }

  /// Diagnostics/test snapshot; an unknown query has zero activity.
  [[nodiscard]] query_activity activity(sirius::query_id_t query_id) const
  {
    auto control = find(query_id);
    if (!control) { return {}; }
    std::lock_guard lock(control->mutex);
    return {control->submissions, control->work};
  }

  [[nodiscard]] std::size_t size() const
  {
    std::lock_guard lock(mutex_);
    return queries_.size();
  }

  /// Shutdown: close every acquisition gate before stopping shared workers.
  void quiesce_all()
  {
    std::lock_guard registry_lock(mutex_);
    for (auto const& [id, control] : queries_) {
      std::lock_guard lock(control->mutex);
      mark_quiescing(*control);
    }
  }

  /// Runtime teardown only, after producers and workers have stopped. Close every gate before
  /// checking counts, including controls already obtained by callers racing a registry lookup.
  /// If any query is not idle, throw with every gate quiescing and all entries/resources retained.
  /// This is an incomplete teardown: settle outstanding users before retrying, never reopen gates.
  void clear()
  {
    // Final runtime teardown also clears failed queries after all host users stop.
    decltype(queries_) retired;
    {
      std::lock_guard registry_lock(mutex_);
      for (auto const& [id, control] : queries_) {
        std::lock_guard lock(control->mutex);
        mark_quiescing(*control);
      }
      for (auto const& [id, control] : queries_) {
        std::lock_guard lock(control->mutex);
        require_idle(*control);
      }
      retired.swap(queries_);
    }
  }

 private:
  static std::string exception_message(std::exception_ptr error) noexcept
  {
    try {
      try {
        if (error) std::rethrow_exception(error);
      } catch (unjoined_gpu_work const& e) {
        return describe(with_nested_cause(e));
      } catch (std::exception const& e) {
        return e.what();
      } catch (...) {
        return "non-standard query exception";
      }
    } catch (...) {
    }  // Diagnostic allocation must not interfere with completion/retirement.
    return {};
  }

  [[nodiscard]] std::shared_ptr<query_control> find(sirius::query_id_t query_id) const
  {
    // This mutex protects map membership, not the control's state/counters. Keep its scope
    // separate from the query lock so activity on one query does not hold up other lookups.
    std::lock_guard lock(mutex_);
    auto it = queries_.find(query_id);
    return it == queries_.end() ? nullptr : it->second;
  }

  static void mark_quiescing(query_control& c)
  {
    c.state = query_lifecycle_state::quiescing;
    c.idle.notify_all();
    if (c.status.retiring == std::chrono::steady_clock::time_point{})
      c.status.retiring = std::chrono::steady_clock::now();
  }

  static void require_quiescing(const query_control& control)
  {
    if (control.state != query_lifecycle_state::quiescing) {
      throw std::logic_error("query must be quiescing before waiting for activity");
    }
  }

  static void require_idle(const query_control& control)
  {
    if (control.submissions != 0 || control.work != 0) {
      throw std::logic_error("query lifecycle still has outstanding submissions or work");
    }
  }

  // Lock order: registry -> query control. Handles only lock their control; no queue or callback
  // runs under either mutex. Waiters release the registry lock before waiting on a query's CV.
  std::atomic<bool> runtime_failed_{false};
  std::atomic<bool> unsafe_completion_{false};
  std::atomic<bool> unattributed_{false};  // fallback when the unattributed cause is not recorded
  cudaError_t runtime_failure_status_{cudaSuccess};            // protected by mutex_
  std::string runtime_failure_message_;                        // protected by mutex_
  std::optional<unjoined_gpu_work> unattributed_unconfirmed_;  // protected by mutex_
  std::array<std::optional<diagnostic>, 128> history_;
  std::uint64_t completed_{0};
  mutable std::mutex mutex_;
  std::map<sirius::query_id_t, std::shared_ptr<query_control>> queries_;
};

}  // namespace sirius::exec
