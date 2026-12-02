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

#include "memory/host_or.hpp"

#include "exec/thread_util.hpp"
#include "log/logging.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stop_token>
#include <thread>
#include <utility>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace sirius::memory {

namespace {

void or_bytes(std::span<std::span<std::byte const> const> inputs,
              std::byte* out,
              std::size_t first,
              std::size_t last) noexcept
{
  for (auto index = first; index < last; ++index) {
    auto value = inputs.front()[index];
    for (auto const& input : inputs.subspan(1)) {
      value |= input[index];
    }
    out[index] = value;
  }
}

void or_words(std::span<std::span<std::byte const> const> inputs, std::span<std::byte> out) noexcept
{
  auto const whole = out.size() - out.size() % sizeof(std::uint64_t);
  for (std::size_t index = 0; index < whole; index += sizeof(std::uint64_t)) {
    std::uint64_t value = 0;
    for (auto const& input : inputs) {
      std::uint64_t word;
      std::memcpy(&word, input.data() + index, sizeof(word));
      value |= word;
    }
    std::memcpy(out.data() + index, &value, sizeof(value));
  }
  or_bytes(inputs, out.data(), whole, out.size());
}

#if defined(__x86_64__)
constexpr std::size_t vector_bytes = 64;

__attribute__((target("avx512f"))) void or_avx512(
  std::span<std::span<std::byte const> const> inputs, std::span<std::byte> out) noexcept
{
  // Non-temporal stores need an aligned destination.
  auto const address = reinterpret_cast<std::uintptr_t>(out.data());
  auto const head    = std::min(out.size(), (vector_bytes - address % vector_bytes) % vector_bytes);
  auto const whole   = head + (out.size() - head) / vector_bytes * vector_bytes;
  or_bytes(inputs, out.data(), 0, head);
  for (auto index = head; index < whole; index += vector_bytes) {
    auto value = _mm512_loadu_si512(inputs.front().data() + index);
    for (auto const& input : inputs.subspan(1)) {
      value = _mm512_or_si512(value, _mm512_loadu_si512(input.data() + index));
    }
    _mm512_stream_si512(reinterpret_cast<__m512i*>(out.data() + index), value);
  }
  // Order the non-temporal stores before whatever reads the output next.
  _mm_sfence();
  or_bytes(inputs, out.data(), whole, out.size());
}
#endif

/// How long a helper polls for another job after its last one.
constexpr std::chrono::microseconds spin_window{500};

void pause() noexcept
{
#if defined(__x86_64__)
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}

}  // namespace

void host_or(std::span<std::span<std::byte const> const> inputs, std::span<std::byte> out) noexcept
{
#if defined(__x86_64__)
  static bool const avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) { return or_avx512(inputs, out); }
#endif
  or_words(inputs, out);
}

unsigned host_or_workers::thread_budget(std::size_t cpus) noexcept
{
  return static_cast<unsigned>(std::clamp<std::size_t>(cpus / 4, 1, 8));
}

host_or_workers::host_or_workers(unsigned threads)
{
  auto const wanted = std::max(threads, 1U) - 1;
  _helpers.reserve(wanted);
  try {
    while (_helpers.size() < wanted) {
      _helpers.emplace_back([this](std::stop_token stop) { help(std::move(stop)); });
    }
  } catch (std::exception const& error) {
    // The system refused another thread. Jobs stay complete with fewer helpers, because the
    // submitting thread runs every part no helper takes; they only run on fewer cores.
    sirius::log::log_noexcept([&] {
      SIRIUS_LOG_WARN(
        "[host_or_workers] started {} of {} helper threads ({}); host ORs use fewer cores.",
        _helpers.size(),
        wanted,
        error.what());
    });
  }
  sirius::log::log_noexcept([&] {
    SIRIUS_LOG_DEBUG("[host_or_workers] {} helper thread(s) on {} CPU(s).",
                     _helpers.size(),
                     sirius::exec::thread_util::get_current_thread_affinity().size());
  });
}

void host_or_workers::work(job& current) noexcept
{
  for (auto part = current.next.fetch_add(1, std::memory_order_relaxed); part < current.parts;
       part      = current.next.fetch_add(1, std::memory_order_relaxed)) {
    current.invoke(current.context, part);
  }
}

void host_or_workers::run_job(unsigned parts, part_function invoke, void* context) noexcept
{
  job current{invoke, context, parts, 0};
  auto const helpers = std::min<std::size_t>(parts == 0 ? 0 : parts - 1, _helpers.size());
  if (helpers != 0) {
    current.wanted = static_cast<unsigned>(helpers);
    _shared_jobs.fetch_add(1, std::memory_order_relaxed);
    {
      std::lock_guard lock{_mutex};
      _open.push_back(&current);
      _open_count.store(static_cast<unsigned>(_open.size()), std::memory_order_release);
    }
    if (helpers == 1) {
      _wake.notify_one();
    } else {
      _wake.notify_all();
    }
  }
  work(current);
  if (helpers == 0) { return; }
  {
    // After this no helper can join; the ones that did are counted in `inside`.
    std::lock_guard lock{_mutex};
    std::erase(_open, &current);
    _open_count.store(static_cast<unsigned>(_open.size()), std::memory_order_release);
  }
  // Helpers finish their last part about when this thread finishes its own.
  for (unsigned spins = 0; current.inside.load(std::memory_order_acquire) != 0; ++spins) {
    if (spins < 4096) {
      pause();
    } else {
      std::this_thread::yield();
    }
  }
}

void host_or_workers::help(std::stop_token stop)
{
  using clock = std::chrono::steady_clock;
  (void)sirius::exec::thread_util::set_current_thread_name("host-or");
  std::unique_lock lock{_mutex};
  // The wait returns false only when a stop was requested and no job is open.
  while (_wake.wait(lock, stop, [this] { return !_open.empty(); })) {
    do {
      // Holding the mutex: join the oldest open job.
      auto* const current = _open.front();
      current->inside.fetch_add(1, std::memory_order_relaxed);
      if (--current->wanted == 0) {
        _open.erase(_open.begin());
        _open_count.store(static_cast<unsigned>(_open.size()), std::memory_order_release);
      }
      lock.unlock();
      work(*current);
      // The submitter may destroy the job as soon as this count drops: do not touch it afterwards.
      current->inside.fetch_sub(1, std::memory_order_release);
      auto const deadline = clock::now() + spin_window;
      while (_open_count.load(std::memory_order_acquire) == 0 && clock::now() < deadline) {
        pause();
      }
      lock.lock();
    } while (!_open.empty());
  }
}

}  // namespace sirius::memory
