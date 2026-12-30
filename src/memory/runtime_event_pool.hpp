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

/**
 * @file runtime_event_pool.hpp
 * @brief Thread-safe per-device pool of timing-disabled CUDA events keyed by GPU memory space.
 *
 * Module interactions:
 * - Installed per GPU @c cucascade::memory::memory_space by @c sirius_memory_reservation_manager
 *   alongside @c runtime_stream_pool and drained in @c restore_device_resources() after
 *   @c cudaDeviceSynchronize().
 * - Callers such as @c sirius::op::detail::unite lease timing-disabled @c cudaEvent_t handles via
 *   @c runtime_event_pool::acquire in O(1) without per-call @c cudaEventCreateWithFlags or
 *   @c cudaEventDestroy overhead.
 * - When a @c cucascade::memory::memory_space has no registered pool (for example, in standalone
 *   tests), @c runtime_event_pool::acquire falls back to creating an unpooled timing-disabled
 *   event owned by the returned @c lease.
 */

#pragma once

#include "log/logging.hpp"
#include "memory/scoped_cuda_device.hpp"

#include <cuda_runtime_api.h>

#include <cucascade/error.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace sirius::memory {

/**
 * @brief Process-wide registry of per-device timing-disabled CUDA event pools.
 *
 * Mirrors @c runtime_stream_pool: a live @c registration publishes a pool for a GPU
 * @c cucascade::memory::memory_space, while active @c lease objects hold a @c std::shared_ptr to
 * the pool so returning an event remains safe even if the registration resets concurrently.
 * All operations are thread-safe.
 */
class runtime_event_pool {
 public:
  /// Maximum idle CUDA events retained per GPU pool; excess returns are destroyed immediately.
  static constexpr std::size_t max_cached_events = 1024;

 private:
  /// Maximum attempts to select the event's owning device before giving up on immediate cleanup.
  static constexpr int max_device_select_attempts = 2;

  [[nodiscard]] static cudaEvent_t create_event_on(int device_id)
  {
    scoped_device_noexcept guard{device_id};
    CUCASCADE_CUDA_TRY(guard.status());
    cudaEvent_t event{nullptr};
    CUCASCADE_CUDA_TRY(::cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
  }

  static void report_unrecoverable_event_leak(int device_id,
                                              std::size_t count,
                                              cudaError_t status) noexcept
  {
    sirius::log::log_noexcept([&] {
      SIRIUS_LOG_ERROR(
        "[runtime_event_pool] GPU {} failed to destroy {} CUDA event(s) during cleanup ({}); "
        "handles could not be released",
        device_id,
        count,
        ::cudaGetErrorString(status));
    });
  }

  [[nodiscard]] static cudaError_t try_destroy_event_on(int device_id, cudaEvent_t event) noexcept
  {
    if (event == nullptr) { return cudaSuccess; }
    cudaError_t status = cudaSuccess;
    for (int attempt = 0; attempt < max_device_select_attempts; ++attempt) {
      scoped_device_noexcept guard{device_id};
      if (guard.status() != cudaSuccess) {
        status = guard.status();
        (void)::cudaGetLastError();
        continue;
      }
      status = ::cudaEventDestroy(event);
      if (status != cudaSuccess) { (void)::cudaGetLastError(); }
      return status;
    }
    return status;
  }

  [[nodiscard]] static cudaError_t try_destroy_events_on(
    int device_id, std::vector<cudaEvent_t>& primary, std::vector<cudaEvent_t>& secondary) noexcept
  {
    if (primary.empty() && secondary.empty()) { return cudaSuccess; }
    cudaError_t status = cudaSuccess;
    for (int attempt = 0; attempt < max_device_select_attempts; ++attempt) {
      scoped_device_noexcept guard{device_id};
      if (guard.status() != cudaSuccess) {
        status = guard.status();
        (void)::cudaGetLastError();
        continue;
      }
      cudaError_t first_error = cudaSuccess;
      auto destroy_vec        = [&](std::vector<cudaEvent_t>& events) noexcept {
        std::size_t retained = 0;
        for (cudaEvent_t event : events) {
          if (event == nullptr) { continue; }
          auto const err = ::cudaEventDestroy(event);
          if (err != cudaSuccess) {
            if (first_error == cudaSuccess) { first_error = err; }
            (void)::cudaGetLastError();
            if (err != cudaErrorInvalidResourceHandle) { events[retained++] = event; }
          }
        }
        events.resize(retained);
      };
      destroy_vec(primary);
      destroy_vec(secondary);
      return first_error;
    }
    return status;
  }

  class pool {
   public:
    explicit pool(int device_id) noexcept : device_id_{device_id} {}

    ~pool() noexcept { (void)drain(/*final_teardown=*/true); }

    pool(pool const&)            = delete;
    pool& operator=(pool const&) = delete;
    pool(pool&&)                 = delete;
    pool& operator=(pool&&)      = delete;

    [[nodiscard]] int device_id() const noexcept { return device_id_; }

    [[nodiscard]] cudaEvent_t acquire()
    {
      cudaEvent_t event{nullptr};
      {
        std::lock_guard lock{mutex_};
        if (!free_events_.empty()) {
          event = free_events_.back();
          free_events_.pop_back();
        }
      }
      if (event != nullptr) { return event; }
      return create_event_on(device_id_);
    }

    void release(cudaEvent_t event) noexcept
    {
      if (event == nullptr) { return; }
      bool destroy_now = false;
      {
        std::lock_guard lock{mutex_};
        if (closed_ || free_events_.size() >= max_cached_events) {
          destroy_now = true;
        } else {
          try {
            free_events_.push_back(event);
          } catch (...) {
            destroy_now = true;
          }
        }
      }
      if (!destroy_now) { return; }
      auto const status = try_destroy_event_on(device_id_, event);
      if (status == cudaSuccess || status == cudaErrorInvalidResourceHandle) { return; }
      bool retained = false;
      {
        std::lock_guard lock{mutex_};
        try {
          pending_destroy_.push_back(event);
          retained = true;
        } catch (...) {
        }
      }
      if (retained) {
        sirius::log::log_noexcept([&] {
          SIRIUS_LOG_WARN(
            "[runtime_event_pool] GPU {} failed to destroy CUDA event during release ({}); "
            "retaining handle for cleanup retry",
            device_id_,
            ::cudaGetErrorString(status));
        });
        return;
      }
      report_unrecoverable_event_leak(device_id_, 1, status);
    }

    [[nodiscard]] bool drain(bool final_teardown = false) noexcept
    {
      std::vector<cudaEvent_t> free_batch;
      std::vector<cudaEvent_t> pending_batch;
      {
        std::lock_guard lock{mutex_};
        closed_ = true;
        free_batch.swap(free_events_);
        pending_batch.swap(pending_destroy_);
      }
      auto const status = try_destroy_events_on(device_id_, free_batch, pending_batch);
      if (free_batch.empty() && pending_batch.empty()) {
        std::lock_guard lock{mutex_};
        return free_events_.empty() && pending_destroy_.empty();
      }

      std::size_t const remaining = free_batch.size() + pending_batch.size();

      if (!final_teardown) {
        std::size_t unretained = 0;
        {
          std::lock_guard lock{mutex_};
          auto retain_into = [&](std::vector<cudaEvent_t>& dst, std::vector<cudaEvent_t>& src) {
            if (src.empty()) { return; }
            if (dst.empty()) {
              dst.swap(src);
              return;
            }
            try {
              dst.insert(dst.end(), src.begin(), src.end());
              src.clear();
            } catch (...) {
              unretained += src.size();
            }
          };
          retain_into(free_events_, free_batch);
          retain_into(pending_destroy_, pending_batch);
        }
        if (unretained == 0) {
          sirius::log::log_noexcept([&] {
            SIRIUS_LOG_WARN(
              "[runtime_event_pool] GPU {} failed to destroy {} cached CUDA event(s) during drain "
              "({}); retaining handles for cleanup retry",
              device_id_,
              remaining,
              ::cudaGetErrorString(status));
          });
          return false;
        }
        report_unrecoverable_event_leak(device_id_, unretained, status);
        return false;
      }

      report_unrecoverable_event_leak(device_id_, remaining, status);
      return false;
    }

   private:
    int device_id_;
    std::mutex mutex_;
    std::vector<cudaEvent_t> free_events_;
    std::vector<cudaEvent_t> pending_destroy_;
    bool closed_{false};
  };

  inline static std::mutex registry_mutex_;
  inline static std::map<cucascade::memory::memory_space const*, std::weak_ptr<pool>> pools_;

 public:
  /**
   * @brief Move-only RAII lease of a timing-disabled @c cudaEvent_t handle.
   *
   * Returns its event to the owning pool on destruction (or destroys it directly with
   * @c scoped_device_noexcept when acquired via the unpooled fallback or after the pool has been
   * drained). If a @c lease is intentionally abandoned (for example, by leaking an unjoined
   * execution state on @c unjoined_gpu_work), its event is quarantined and never returned to the
   * pool.
   */
  class lease {
    friend class runtime_event_pool;

    std::shared_ptr<pool> pool_;
    cudaEvent_t event_{nullptr};
    int device_id_{-1};

    lease(std::shared_ptr<pool> owner_pool, cudaEvent_t event, int device_id) noexcept
      : pool_{std::move(owner_pool)}, event_{event}, device_id_{device_id}
    {
    }

   public:
    /**
     * @brief Constructs an empty @c lease owning no CUDA event.
     */
    lease() noexcept = default;

    lease(lease const&)            = delete;
    lease& operator=(lease const&) = delete;

    /**
     * @brief Transfers event ownership from @p other and leaves @p other empty.
     *
     * @param[in,out] other Source @c lease whose handle is moved out
     */
    lease(lease&& other) noexcept
      : pool_{std::move(other.pool_)},
        event_{std::exchange(other.event_, nullptr)},
        device_id_{std::exchange(other.device_id_, -1)}
    {
    }

    /**
     * @brief Releases any currently owned event and transfers ownership from @p other.
     *
     * @param[in,out] other Source @c lease whose handle is moved out
     * @return Reference to @c *this
     */
    lease& operator=(lease&& other) noexcept
    {
      if (this != &other) {
        reset();
        pool_      = std::move(other.pool_);
        event_     = std::exchange(other.event_, nullptr);
        device_id_ = std::exchange(other.device_id_, -1);
      }
      return *this;
    }

    /**
     * @brief Returns the leased event to its pool or destroys it if unpooled or drained.
     */
    ~lease() noexcept { reset(); }

    /**
     * @brief Returns the leased event to its pool (or destroys it if unpooled or drained) and
     *        resets this @c lease to empty.
     */
    void reset() noexcept
    {
      auto const event  = std::exchange(event_, nullptr);
      auto const device = std::exchange(device_id_, -1);
      auto owner_pool   = std::move(pool_);
      if (event == nullptr) { return; }
      if (owner_pool != nullptr) {
        owner_pool->release(event);
      } else {
        auto const status = try_destroy_event_on(device, event);
        if (status != cudaSuccess && status != cudaErrorInvalidResourceHandle) {
          report_unrecoverable_event_leak(device, 1, status);
        }
      }
    }

    /**
     * @brief Returns the underlying @c cudaEvent_t handle, or @c nullptr if empty.
     *
     * @return Leased @c cudaEvent_t handle or @c nullptr
     */
    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

    /**
     * @brief Returns the CUDA device ID owning the leased event, or @c -1 if empty.
     *
     * @return Owning CUDA device ID or @c -1
     */
    [[nodiscard]] int device_id() const noexcept { return device_id_; }

    /**
     * @brief Checks whether this @c lease holds a non-null @c cudaEvent_t handle.
     *
     * @return @c true if an event handle is held, @c false otherwise
     */
    [[nodiscard]] explicit operator bool() const noexcept { return event_ != nullptr; }

    /**
     * @brief Explicitly converts this @c lease to its underlying @c cudaEvent_t handle.
     *
     * @return Leased @c cudaEvent_t handle or @c nullptr
     */
    [[nodiscard]] explicit operator cudaEvent_t() const noexcept { return event_; }
  };

  /**
   * @brief Move-only RAII registration binding a per-device event pool to a GPU memory space.
   *
   * Registration controls discovery of a pool in the process-wide registry; outstanding @c lease
   * objects independently keep the pool alive. Resetting or destroying a @c registration removes it
   * from the registry without clobbering any newer registration at the same address and drains all
   * currently cached events outside the registry mutex.
   */
  class [[nodiscard]] registration {
    friend class runtime_event_pool;

    cucascade::memory::memory_space const* space_{nullptr};
    std::shared_ptr<pool> pool_;

    registration(cucascade::memory::memory_space const* space,
                 std::shared_ptr<pool> owner_pool) noexcept
      : space_{space}, pool_{std::move(owner_pool)}
    {
    }

   public:
    /**
     * @brief Constructs an empty @c registration owning no pool.
     */
    registration() noexcept = default;

    registration(registration const&)            = delete;
    registration& operator=(registration const&) = delete;

    /**
     * @brief Transfers registration ownership from @p other and leaves @p other empty.
     *
     * @param[in,out] other Source @c registration whose ownership is moved out
     */
    registration(registration&& other) noexcept
      : space_{std::exchange(other.space_, nullptr)}, pool_{std::move(other.pool_)}
    {
    }

    /**
     * @brief Unregisters and drains any current pool, then transfers ownership from @p other.
     *
     * @param[in,out] other Source @c registration whose ownership is moved out
     * @return Reference to @c *this
     */
    registration& operator=(registration&& other) noexcept
    {
      if (this != &other) {
        reset();
        pool_.reset();
        space_ = std::exchange(other.space_, nullptr);
        pool_  = std::move(other.pool_);
      }
      return *this;
    }

    /**
     * @brief Unregisters the pool and drains cached CUDA events.
     */
    ~registration() noexcept
    {
      reset();
      pool_.reset();
    }

    /**
     * @brief Unregisters this pool from the registry and drains its cached CUDA events.
     *
     * Safe to call multiple times or on a moved-from @c registration. Leaves any replacement
     * registration installed at the same @c cucascade::memory::memory_space address intact and
     * destroys cached events outside the registry mutex. If device selection or event destruction
     * fails, retains ownership of the closed pool so a subsequent @c reset() or destruction can
     * retry cleanup instead of discarding cached handles.
     */
    void reset() noexcept
    {
      if (!pool_) { return; }
      if (space_ != nullptr) {
        std::lock_guard lock{registry_mutex_};
        auto const it = pools_.find(space_);
        // An old registration must not erase a replacement at the same address.
        if (it != pools_.end() && it->second.lock() == pool_) { pools_.erase(it); }
        space_ = nullptr;
      }
      // Drain and release CUDA resources outside the registry mutex.
      if (pool_->drain(/*final_teardown=*/false)) { pool_.reset(); }
    }
  };

  /**
   * @brief Installs a per-device CUDA event pool for @p space.
   *
   * Does not perform any CUDA runtime calls; events are created lazily on demand by @c acquire.
   *
   * @param[in] space GPU memory space whose device ID owns pooled events
   * @return RAII @c registration keeping the pool discoverable until reset or destroyed
   */
  [[nodiscard]] static registration install(cucascade::memory::memory_space const& space)
  {
    auto owner_pool = std::make_shared<pool>(space.get_device_id());
    registration result{&space, std::move(owner_pool)};
    {
      std::lock_guard lock{registry_mutex_};
      pools_[&space] = result.pool_;
    }
    return result;
  }

  /**
   * @brief Acquires a timing-disabled CUDA event for @p space.
   *
   * Reuses a cached event from the registered pool for @p space in O(1) when available, or creates
   * a new timing-disabled event on @c space.get_device_id() (restoring the previous current CUDA
   * device). When @p space has no registered pool, falls back to creating an unpooled
   * timing-disabled event destroyed when the returned @c lease is reset or destroyed.
   *
   * @throw cucascade::cuda_error if selecting @c space.get_device_id() or creating a new CUDA
   *        event via @c cudaEventCreateWithFlags fails
   *
   * @param[in] space GPU memory space to acquire an event for
   * @return RAII @c lease owning a non-null timing-disabled @c cudaEvent_t handle
   */
  [[nodiscard]] static lease acquire(cucascade::memory::memory_space const& space)
  {
    std::shared_ptr<pool> found;
    {
      std::lock_guard lock{registry_mutex_};
      if (auto const it = pools_.find(&space); it != pools_.end()) { found = it->second.lock(); }
    }
    if (found != nullptr) {
      int const device_id     = found->device_id();
      cudaEvent_t const event = found->acquire();
      return lease{std::move(found), event, device_id};
    }
    int const device_id     = space.get_device_id();
    cudaEvent_t const event = create_event_on(device_id);
    return lease{nullptr, event, device_id};
  }
};

}  // namespace sirius::memory
