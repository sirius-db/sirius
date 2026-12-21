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

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>

namespace cucascade {
class data_batch;
}

namespace sirius::exchange {

/**
 * @brief The sending end of one stream (stream_key.hpp): what a sink holds per receiver worker.
 *
 * Batches arrive in the receiver's logical inbox, whether the receiver is in this process or
 * another; the sink does not know which. Whether send() blocks is the channel's rule.
 */
class channel {
 public:
  virtual ~channel() = default;

  /// Sends @p batch (must not be null). @p sequence is what the receiver is told the batch's
  /// number is, for a sender whose batches have an order other than its send order; none: its
  /// place in send order. A stream gives a sequence either on every send or on none, and never the
  /// same one twice.
  /// @throws sirius::invalid_input_exception when @p batch is null.
  /// A retryable local refusal must leave a named source intact, even when
  /// passed with std::move. Sending an lvalue still sends a copy of its owner.
  void send(std::shared_ptr<cucascade::data_batch> const& batch,
            std::optional<std::uint64_t> sequence = std::nullopt)
  {
    send(std::shared_ptr<cucascade::data_batch>{batch}, sequence);
  }
  virtual void send(std::shared_ptr<cucascade::data_batch>&& batch,
                    std::optional<std::uint64_t> sequence = std::nullopt) = 0;
  /// End of stream: this sender sends no more. Also for a stream that sent nothing.
  virtual void finish() = 0;
  /// This sender failed with @p error (must not be null): its execution fails, and the receiving
  /// end with it.
  /// @throws sirius::invalid_input_exception when @p error is null.
  virtual void fail(std::exception_ptr error) = 0;
};

}  // namespace sirius::exchange
