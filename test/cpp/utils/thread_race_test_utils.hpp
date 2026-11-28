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

#include <atomic>
#include <concepts>
#include <cstddef>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::test {

/**
 * @brief Threads whose bodies all start at the same moment.
 *
 * Every thread spins on one flag instead of blocking, so no body waits to be woken and the bodies
 * overlap as closely as the machine allows. A body must not use Catch2 assertion macros, which are
 * not thread-safe: it records what it saw and the test asserts after `run()`.
 */
class racing_threads {
 public:
  racing_threads()                                 = default;
  racing_threads(racing_threads const&)            = delete;
  racing_threads& operator=(racing_threads const&) = delete;

  /// Releases bodies that `run()` never started, so their threads can be joined.
  ~racing_threads() { _go.store(true, std::memory_order_release); }

  /// Starts a thread that runs `body` once `run()` releases it.
  template <std::invocable Body>
  void add(Body body)
  {
    _threads.emplace_back([this, body = std::move(body)]() mutable {
      _ready.fetch_add(1, std::memory_order_release);
      while (!_go.load(std::memory_order_acquire)) {}
      body();
    });
  }

  /// Releases every body once all threads are spinning, and returns when all bodies have.
  void run()
  {
    while (_ready.load(std::memory_order_acquire) != _threads.size()) {}
    _go.store(true, std::memory_order_release);
    _threads.clear();
  }

 private:
  std::atomic<std::size_t> _ready{0};
  std::atomic<bool> _go{false};
  std::vector<std::jthread> _threads;
};

}  // namespace sirius::test
