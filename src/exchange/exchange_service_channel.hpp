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

#include "exchange/channel.hpp"
#include "exchange/fabric.hpp"
#include "exchange/stream_key.hpp"

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>

namespace sirius::exchange {

class exchange_service;

/**
 * @brief A channel over an exchange_service, in distributed Sirius's addressing (stream_key.hpp).
 *
 * send() and finish() are the service's send() and close() of the stream to the receiver worker,
 * and block as they do. fail() aborts the stream's query on every worker.
 */
class exchange_service_channel final : public channel {
 public:
  /// @throws sirius::invalid_input_exception when @p service is null, @p key has no stream id, its
  ///         sender is not @p service's worker, or its receiver is no worker of @p service.
  exchange_service_channel(std::shared_ptr<exchange_service> service, stream_key key);

  [[nodiscard]] stream_key const& key() const noexcept { return _key; }

  /// @throws as exchange_service::send.
  using channel::send;
  void send(std::shared_ptr<cucascade::data_batch>&& batch,
            std::optional<std::uint64_t> sequence = std::nullopt) override;
  /// @throws as exchange_service::close.
  void finish() override;
  void fail(std::exception_ptr error) override;

 private:
  std::shared_ptr<exchange_service> _service;
  stream_key _key;
  stream_id _stream;
};

}  // namespace sirius::exchange
