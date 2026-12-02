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

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>

#if defined(__SANITIZE_THREAD__)
#define SIRIUS_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define SIRIUS_TEST_TSAN 1
#endif
#endif
#ifndef SIRIUS_TEST_TSAN
#define SIRIUS_TEST_TSAN 0
#endif
#if SIRIUS_TEST_TSAN
#include <sanitizer/tsan_interface.h>
#endif

namespace sirius::test {

/**
 * @brief Tells ThreadSanitizer that everything the calling thread did so far happens before the
 * host callback that receives @p handoff.
 *
 * `cudaLaunchHostFunc` provides that ordering inside the uninstrumented CUDA driver, whose callback
 * thread ThreadSanitizer cannot otherwise relate to the enqueueing thread.
 */
inline void announce_host_callback_handoff([[maybe_unused]] void* handoff) noexcept
{
#if SIRIUS_TEST_TSAN
  __tsan_release(handoff);
#endif
}

/**
 * @brief The host callback's side of `announce_host_callback_handoff`.
 */
inline void observe_host_callback_handoff([[maybe_unused]] void* handoff) noexcept
{
#if SIRIUS_TEST_TSAN
  __tsan_acquire(handoff);
#endif
}

/**
 * @brief Holds a stream at a host callback until `open()` runs, so tests can observe whether later
 * work waited on the host.
 *
 * The gate also opens by itself after `timeout`, so a caller that waits on the gated stream before
 * opening it (for example `cudaStreamDestroy` under compute-sanitizer) fails the test through
 * `timed_out()` instead of hanging.
 *
 * CUDA can defer a kernel's first launch and library unload until the gate opens. Warm the
 * kernel before enqueuing it behind the gate, and keep the library alive until the gate opens.
 */
class stream_gate {
 public:
  static constexpr std::chrono::seconds timeout{10};

  /**
   * @brief Enqueues the gate on @p stream.
   *
   * Usable on any thread: it reports failure by throwing rather than through a Catch2 assertion.
   *
   * @throw std::runtime_error if the host callback cannot be enqueued
   */
  explicit stream_gate(::cuda::stream_ref stream) : _state{std::make_shared<state>()}
  {
    auto retained = std::make_unique<std::shared_ptr<state>>(_state);
    announce_host_callback_handoff(retained.get());
    if (cudaLaunchHostFunc(stream.get(), &hold, retained.get()) != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error{"stream_gate: cudaLaunchHostFunc failed"};
    }
    (void)retained.release();  // The host callback owns it from here on.
  }
  ~stream_gate() { open(); }
  stream_gate(stream_gate const&)            = delete;
  stream_gate& operator=(stream_gate const&) = delete;

  void open()
  {
    std::scoped_lock lock(_state->mutex);
    _state->opened = true;
    _state->changed.notify_all();
  }

  /**
   * @brief Whether the gate had to open itself because `open()` did not run within `timeout`.
   */
  [[nodiscard]] bool timed_out() const
  {
    std::scoped_lock lock(_state->mutex);
    return _state->timed_out;
  }

  /** @brief Whether the callback has released the stream. */
  [[nodiscard]] bool passed() const
  {
    std::scoped_lock lock(_state->mutex);
    return _state->passed;
  }

 private:
  struct state {
    std::mutex mutex;
    std::condition_variable changed;
    bool opened    = false;
    bool timed_out = false;
    bool passed    = false;
  };

  static void CUDART_CB hold(void* argument)
  {
    observe_host_callback_handoff(argument);
    std::unique_ptr<std::shared_ptr<state>> retained{
      static_cast<std::shared_ptr<state>*>(argument)};
    auto& gate = **retained;
    std::unique_lock lock(gate.mutex);
    if (!gate.changed.wait_for(lock, timeout, [&] { return gate.opened; })) {
      gate.timed_out = true;
    }
    gate.passed = true;
  }

  std::shared_ptr<state> _state;
};

}  // namespace sirius::test
