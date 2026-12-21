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

#include "exchange/fabric.hpp"
#include "exchange/messages.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>

namespace cucascade {
class data_batch;
}

namespace sirius::exchange {

/// The consumer of an exchange inbox. Callbacks may run on any thread. The delivery owner
/// defines serialization and reentrancy; static exchange_service replay holds its registry lock.
class inbound {
 public:
  virtual ~inbound() = default;
  /// Numbered per sender from zero in send order unless the sender supplies positions.
  virtual void on_batch(worker_t from,
                        std::uint64_t batch,
                        std::shared_ptr<cucascade::data_batch> data) = 0;
  /// Worker @p from will send no more.
  virtual void on_end(worker_t from) = 0;
  /// Collectives can attach input estimates to the end marker.
  virtual void on_end_with_estimate(worker_t from, input_estimate) { on_end(from); }
  /// A callback already selected for delivery may still run concurrently or afterward.
  virtual void on_error(std::exception_ptr error) = 0;
  /// Static transport clock tick. Throwing fails the receiver's query on every worker.
  virtual void on_tick(std::chrono::steady_clock::time_point /*now*/) {}
};

}  // namespace sirius::exchange
