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

#include "exchange/exchange_service_channel.hpp"

#include "exchange/exchange_service.hpp"
#include "sirius/exception.hpp"

#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace sirius::exchange {

namespace {

std::string what_of(std::exception_ptr const& error)
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& e) {
    return e.what();
  } catch (...) {
    return "unknown error";
  }
}

}  // namespace

exchange_service_channel::exchange_service_channel(std::shared_ptr<exchange_service> service,
                                                   stream_key key)
  : _service(std::move(service)), _key(key), _stream(0)
{
  if (!_service) { throw sirius::invalid_input_exception("exchange channel: no exchange service"); }
  if (_key.sender != _service->worker()) {
    throw sirius::invalid_input_exception(
      "exchange channel: sender worker {} is not this worker, {}", _key.sender, _service->worker());
  }
  if (_key.receiver >= _service->world_size()) {
    throw sirius::invalid_input_exception(
      "exchange channel: receiver worker {} of {}", _key.receiver, _service->world_size());
  }
  _stream = stream_id_of(_key.execution, _key.edge);
}

void exchange_service_channel::send(std::shared_ptr<cucascade::data_batch>&& batch,
                                    std::optional<std::uint64_t> sequence)
{
  if (!batch) { throw sirius::invalid_input_exception("exchange channel: null batch"); }
  _service->send(_stream, _key.receiver, std::move(batch), /*wait_for_room=*/true, sequence);
}

void exchange_service_channel::finish() { _service->close(_stream, _key.receiver); }

void exchange_service_channel::fail(std::exception_ptr error)
{
  if (!error) { throw sirius::invalid_input_exception("exchange channel: null error"); }
  _service->abort(query_of(_stream), what_of(error));
}

}  // namespace sirius::exchange
