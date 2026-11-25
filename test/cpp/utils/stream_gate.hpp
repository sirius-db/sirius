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

#include <rmm/cuda_stream.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>

#include <atomic>
#include <chrono>
#include <thread>

namespace sirius::test {

/**
 * Host work that holds a stream until @c open is called or ten seconds pass.
 *
 * The driver holds two things back on every thread while a stream is held: a kernel's first launch
 * in the process, which loads its code, and the unloading of a kernel's library. Launch a kernel
 * once before queuing it behind a gate, and give up no kernel's last owner until the gate has
 * opened.
 */
class stream_gate {
 public:
  explicit stream_gate(rmm::cuda_stream const& stream)
  {
    REQUIRE(cudaLaunchHostFunc(stream.value(), &stream_gate::wait, this) == cudaSuccess);
  }
  void open() { _open.store(true); }
  [[nodiscard]] bool passed() const { return _passed.load(); }

 private:
  static void wait(void* self)
  {
    auto* const gate      = static_cast<stream_gate*>(self);
    auto const give_up_at = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!gate->_open.load() && std::chrono::steady_clock::now() < give_up_at) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    gate->_passed.store(true);
  }

  std::atomic<bool> _open{false};
  std::atomic<bool> _passed{false};
};

}  // namespace sirius::test
