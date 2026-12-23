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

#include <dlfcn.h>

#include <cstddef>

namespace sirius::test {

class scoped_rest_start_fault {
 public:
  [[nodiscard]] static bool available() noexcept { return api() != nullptr; }
  [[nodiscard]] static bool target_resolved() noexcept
  {
    return dlsym(RTLD_DEFAULT, "_ZN9cucascade2io4rest12rest_reactor5startEv") != nullptr;
  }

  scoped_rest_start_fault()
  {
    if (auto* const fn = api()) {
      (void)fn(true);
      armed_ = true;
    }
  }
  ~scoped_rest_start_fault()
  {
    if (armed_) { (void)stop(); }
  }
  scoped_rest_start_fault(scoped_rest_start_fault const&)            = delete;
  scoped_rest_start_fault& operator=(scoped_rest_start_fault const&) = delete;

  [[nodiscard]] unsigned stop() noexcept
  {
    if (!armed_) { return stopped_count_; }
    armed_         = false;
    stopped_count_ = api() != nullptr ? api()(false) : 0u;
    return stopped_count_;
  }

 private:
  using toggle = unsigned (*)(bool) noexcept;
  static toggle api() noexcept
  {
    static auto const fn =
      reinterpret_cast<toggle>(dlsym(RTLD_DEFAULT, "sirius_test_rest_start_fault"));
    return fn;
  }
  bool armed_             = false;
  unsigned stopped_count_ = 0;
};

/**
 * @brief Arms the `operator new` fault helper
 * (`test/cpp/utils/dynamic_filter_host_allocation_fault.cpp`) on the calling thread until
 * destruction.
 */
class scoped_host_allocation_fault {
 public:
  static constexpr int filter_shell_scope = 1;
  /** @brief Matches every allocation. */
  static constexpr int every_allocation_scope            = 2;
  static constexpr int two_consecutive_allocations_scope = 3;

  /**
   * @brief Counts allocations in @p scope and fails the @p ordinal-th; zero only counts.
   */
  scoped_host_allocation_fault(int scope, std::size_t ordinal) { api().arm(scope, ordinal); }
  ~scoped_host_allocation_fault() { (void)api().disarm(); }
  scoped_host_allocation_fault(scoped_host_allocation_fault const&)            = delete;
  scoped_host_allocation_fault& operator=(scoped_host_allocation_fault const&) = delete;

  /**
   * @brief Whether the helper is loaded into this process.
   */
  [[nodiscard]] static bool available() noexcept
  {
    return api().arm != nullptr && api().disarm != nullptr && api().fired != nullptr &&
           api().largest != nullptr;
  }

  /**
   * @brief Disarms early and returns the number of matching allocations.
   */
  [[nodiscard]] std::size_t stop() noexcept { return api().disarm(); }

  /**
   * @brief Whether an allocation was failed.
   */
  [[nodiscard]] bool fired() const noexcept { return api().fired(); }

  /**
   * @brief Largest matching allocation in bytes observed since arming.
   */
  [[nodiscard]] std::size_t largest() const noexcept { return api().largest(); }

  [[nodiscard]] static bool counts_bytes() noexcept { return api().bytes != nullptr; }

  /** @brief Bytes obtained by matching scalar operator new calls since arm(), even after stop(). */
  [[nodiscard]] std::size_t bytes() const noexcept { return api().bytes(); }

  void at_least(std::size_t bytes) const noexcept
  {
    if (api().min_bytes != nullptr) { api().min_bytes(bytes); }
  }
  [[nodiscard]] static bool supports_minimum() noexcept { return api().min_bytes != nullptr; }

 private:
  struct entry_points {
    void (*arm)(int, std::size_t) noexcept;
    std::size_t (*disarm)() noexcept;
    bool (*fired)() noexcept;
    std::size_t (*largest)() noexcept;
    std::size_t (*bytes)() noexcept;
    void (*min_bytes)(std::size_t) noexcept;
  };

  static entry_points const& api() noexcept
  {
    static entry_points const loaded{reinterpret_cast<decltype(entry_points::arm)>(
                                       dlsym(RTLD_DEFAULT, "sirius_test_host_fault_arm")),
                                     reinterpret_cast<decltype(entry_points::disarm)>(
                                       dlsym(RTLD_DEFAULT, "sirius_test_host_fault_disarm")),
                                     reinterpret_cast<decltype(entry_points::fired)>(
                                       dlsym(RTLD_DEFAULT, "sirius_test_host_fault_fired")),
                                     reinterpret_cast<decltype(entry_points::largest)>(
                                       dlsym(RTLD_DEFAULT, "sirius_test_host_fault_largest")),
                                     reinterpret_cast<decltype(entry_points::bytes)>(
                                       dlsym(RTLD_DEFAULT, "sirius_test_host_fault_bytes")),
                                     reinterpret_cast<decltype(entry_points::min_bytes)>(
                                       dlsym(RTLD_DEFAULT, "sirius_test_host_fault_min_bytes"))};
    return loaded;
  }
};

}  // namespace sirius::test
