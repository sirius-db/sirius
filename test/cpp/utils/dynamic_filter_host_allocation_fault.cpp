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
  std::size_t bytes     = 0;
  std::size_t min_bytes = 0;
  bool inspecting       = false;
  bool fired            = false;
};

thread_local fault_state fault;
thread_local std::size_t capture_size{};
std::atomic<void*> lookup_site{};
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
// same instruction on any worker. No executable addresses are fixed across builds.
extern "C" void sirius_test_lookup_capture(std::size_t bytes) noexcept
{
  lookup_target = 0;
  lookup_site   = nullptr;
  capture_size  = bytes;
}

extern "C" bool sirius_test_lookup_arm(std::size_t bytes, unsigned ordinal) noexcept
{
  capture_size  = 0;
  lookup_count  = 0;
  lookup_size   = bytes;
  lookup_target = ordinal;
  return lookup_site.load() != nullptr;
}

extern "C" unsigned sirius_test_lookup_disarm() noexcept
{
  lookup_target = 0;
  return lookup_count.load();
}

// Route contexts use a fresh registry, not the manager's replaceable SQL factory.
// Fail only worker creation inside the real REST reactor during a scoped test.
extern "C" unsigned sirius_test_rest_start_fault(bool arm) noexcept
{
  fail_rest_start.store(arm);
  return failed_starts.exchange(0);
}

extern "C" int pthread_create(pthread_t* thread,
                              pthread_attr_t const* attr,
                              void* (*fn)(void*),
                              void* arg) noexcept
{
  static auto const next =
    reinterpret_cast<decltype(&pthread_create)>(dlsym(RTLD_NEXT, "pthread_create"));
  if (fail_rest_start.load()) {
    void* frames[32];
    auto n = backtrace(frames, 32);
    for (int i = 0; i < n; ++i) {
      Dl_info symbol{};
      if (dladdr(frames[i], &symbol) && symbol.dli_sname &&
          std::string_view{symbol.dli_sname} == "_ZN9cucascade2io4rest12rest_reactor5startEv") {
        ++failed_starts;
        return EAGAIN;
      }
    }
  }
  return next(thread, attr, fn, arg);
}

/**
 * @brief Arms one publisher thread: scope 1 selects filter shells and 2 selects every allocation. A
 * zero ordinal only counts matching allocations.
 *
 * This helper is loaded only for the hidden host-allocation tests. Ordinary test runs do not link
 * or load it.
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
  fault.scope = 0;
  return fault.observed;
}

extern "C" bool sirius_test_host_fault_fired() noexcept { return fault.fired; }

extern "C" std::size_t sirius_test_host_fault_bytes() noexcept { return fault.bytes; }

void* operator new(std::size_t bytes)
{
  if (capture_size && capture_size == bytes) {
    lookup_site  = __builtin_return_address(0);
    capture_size = 0;
  } else if (auto ordinal = lookup_target.load(std::memory_order_relaxed);
             ordinal && bytes == lookup_size && __builtin_return_address(0) == lookup_site.load()) {
    if (++lookup_count == ordinal) {
      lookup_target = 0;
      throw std::bad_alloc{};
    }
  }
  using allocator            = void* (*)(std::size_t);
  static auto const upstream = reinterpret_cast<allocator>(dlsym(RTLD_NEXT, "_Znwm"));
  if (upstream == nullptr) { std::abort(); }
  bool count_bytes = false;
  if (fault.scope != 0 && bytes >= fault.min_bytes && !fault.inspecting) {
    fault.inspecting = true;
    count_bytes      = matches_scope();
    fault.inspecting = false;
    if (count_bytes && ++fault.observed == fault.fail_at) {
      // Also fail the next allocation when testing cleanup under sustained pressure.
      if (fault.scope == 3) {
        fault.scope = 2;
        ++fault.fail_at;
      } else {
        fault.scope = 0;
      }
      fault.fired = true;
      throw std::bad_alloc{};
    }
  }
  auto* pointer = upstream(bytes);
  if (count_bytes) {
    auto const max = std::numeric_limits<std::size_t>::max();
    fault.bytes    = bytes > max - fault.bytes ? max : fault.bytes + bytes;
  }
  return pointer;
}
