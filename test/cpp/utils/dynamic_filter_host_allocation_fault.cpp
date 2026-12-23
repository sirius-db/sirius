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

#include <dlfcn.h>
#include <execinfo.h>
#include <link.h>
#include <pthread.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <string_view>

namespace {

struct fault_state {
  int scope             = 0;
  std::size_t fail_at   = 0;
  std::size_t observed  = 0;
  std::size_t largest   = 0;
  std::size_t bytes     = 0;
  std::size_t min_bytes = 0;
  bool inspecting       = false;
  bool fired            = false;
};

thread_local fault_state fault;
thread_local std::size_t capture_size{};
thread_local bool inspecting_start = false;
std::atomic<void*> lookup_site{};
std::atomic<bool> lookup_enabled{false};
std::atomic<unsigned> lookup_count{}, lookup_target{};
std::atomic<std::size_t> lookup_size{};
std::atomic<bool> fail_rest_start{false};
std::atomic<unsigned> failed_starts{0};

struct function_range {
  std::uintptr_t begin;
  std::size_t bytes;
};

function_range load_range(char const* variable)
{
  auto const* value = std::getenv(variable);
  if (value == nullptr) { std::abort(); }
  char* separator    = nullptr;
  auto const address = std::strtoull(value, &separator, 16);
  if (*separator != ':') { std::abort(); }
  auto const bytes    = std::strtoull(separator + 1, nullptr, 16);
  std::uintptr_t base = 0;
  dl_iterate_phdr(
    [](dl_phdr_info* image, std::size_t, void* result) {
      if (image->dlpi_name[0] != '\0') { return 0; }
      *static_cast<std::uintptr_t*>(result) = image->dlpi_addr;
      return 1;
    },
    &base);
  return {base + address, bytes};
}

bool matches_scope() noexcept
{
  if (fault.scope == 2 || fault.scope == 3) { return true; }
  static auto const range = load_range("SIRIUS_HOST_FAULT_SHELL_RANGE");
  void* frames[32];
  auto const count = backtrace(frames, 32);
  for (int index = 0; index < count; ++index) {
    auto const address = reinterpret_cast<std::uintptr_t>(frames[index]);
    if (address >= range.begin && address - range.begin < range.bytes) { return true; }
  }
  return false;
}

}  // namespace

// Capture the allocating instruction with a direct manager lookup, then target that
// same instruction on any worker. A zero ordinal counts matching calls without throwing.
extern "C" void sirius_test_lookup_capture(std::size_t bytes) noexcept
{
  lookup_enabled.store(false, std::memory_order_relaxed);
  lookup_target.store(0, std::memory_order_relaxed);
  lookup_site.store(nullptr, std::memory_order_relaxed);
  capture_size = bytes;
}

extern "C" bool sirius_test_lookup_arm(std::size_t bytes, unsigned ordinal) noexcept
{
  capture_size = 0;
  lookup_count.store(0, std::memory_order_relaxed);
  lookup_size.store(bytes, std::memory_order_relaxed);
  lookup_target.store(ordinal, std::memory_order_relaxed);
  bool const ready = lookup_site.load(std::memory_order_acquire) != nullptr;
  lookup_enabled.store(ready, std::memory_order_release);
  return ready;
}

extern "C" unsigned sirius_test_lookup_disarm() noexcept
{
  lookup_enabled.store(false, std::memory_order_release);
  lookup_target.store(0, std::memory_order_relaxed);
  return lookup_count.load(std::memory_order_acquire);
}

// Route contexts use a fresh registry, not the manager's replaceable SQL factory.
// Fail only worker creation inside the real REST reactor during a scoped test.
extern "C" unsigned sirius_test_rest_start_fault(bool arm) noexcept
{
  fail_rest_start.store(arm, std::memory_order_release);
  return failed_starts.exchange(0, std::memory_order_acq_rel);
}

extern "C" int pthread_create(pthread_t* thread,
                              pthread_attr_t const* attr,
                              void* (*fn)(void*),
                              void* arg) noexcept
{
  static auto const next =
    reinterpret_cast<decltype(&pthread_create)>(dlsym(RTLD_NEXT, "pthread_create"));
  if (next == nullptr) { std::abort(); }
  if (fail_rest_start.load(std::memory_order_acquire) && !inspecting_start) {
    inspecting_start = true;
    void* frames[32];
    auto const n = backtrace(frames, 32);
    for (int i = 0; i < n; ++i) {
      Dl_info symbol{};
      if (dladdr(frames[i], &symbol) != 0 && symbol.dli_sname != nullptr &&
          std::string_view{symbol.dli_sname} == "_ZN9cucascade2io4rest12rest_reactor5startEv") {
        failed_starts.fetch_add(1, std::memory_order_acq_rel);
        inspecting_start = false;
        return EAGAIN;
      }
    }
    inspecting_start = false;
  }
  return next(thread, attr, fn, arg);
}

/**
 * @brief Arms one publisher thread: scope 1 selects filter shells and 2 selects every allocation. A
 * zero ordinal only counts matching allocations.
 *
 * Only isolated fault tests preload this helper.
 */
extern "C" void sirius_test_host_fault_arm(int scope, std::size_t ordinal) noexcept
{
  fault = {.scope = scope, .fail_at = ordinal};
}

extern "C" void sirius_test_host_fault_min_bytes(std::size_t minimum) noexcept
{
  fault.min_bytes = minimum;
}

extern "C" std::size_t sirius_test_host_fault_disarm() noexcept
{
  fault.scope     = 0;
  fault.min_bytes = 0;
  return fault.observed;
}

extern "C" bool sirius_test_host_fault_fired() noexcept { return fault.fired; }

extern "C" std::size_t sirius_test_host_fault_largest() noexcept { return fault.largest; }

extern "C" std::size_t sirius_test_host_fault_bytes() noexcept { return fault.bytes; }

void* operator new(std::size_t bytes)
{
  if (capture_size != 0 && capture_size == bytes) {
    lookup_site.store(__builtin_return_address(0), std::memory_order_release);
    capture_size = 0;
  } else if (lookup_enabled.load(std::memory_order_acquire) &&
             bytes == lookup_size.load(std::memory_order_relaxed) &&
             __builtin_return_address(0) == lookup_site.load(std::memory_order_relaxed)) {
    auto const seen    = lookup_count.fetch_add(1, std::memory_order_acq_rel) + 1;
    auto const ordinal = lookup_target.load(std::memory_order_relaxed);
    if (ordinal != 0 && seen == ordinal) {
      lookup_enabled.store(false, std::memory_order_release);
      lookup_target.store(0, std::memory_order_relaxed);
      throw std::bad_alloc{};
    }
  }
  using allocator            = void* (*)(std::size_t);
  static auto const upstream = reinterpret_cast<allocator>(dlsym(RTLD_NEXT, "_Znwm"));
  if (upstream == nullptr) { std::abort(); }
  bool matches = false;
  if (fault.scope != 0 && bytes >= fault.min_bytes && !fault.inspecting) {
    fault.inspecting = true;
    matches          = matches_scope();
    fault.inspecting = false;
    if (matches) {
      if (bytes > fault.largest) { fault.largest = bytes; }
      if (++fault.observed == fault.fail_at) {
        if (fault.scope == 3) {
          fault.scope = 2;
          ++fault.fail_at;
        } else {
          fault.scope     = 0;
          fault.min_bytes = 0;
        }
        fault.fired = true;
        throw std::bad_alloc{};
      }
    }
  }
  auto* pointer = upstream(bytes);
  if (matches) {
    auto const max = std::numeric_limits<std::size_t>::max();
    fault.bytes    = bytes > max - fault.bytes ? max : fault.bytes + bytes;
  }
  return pointer;
}
