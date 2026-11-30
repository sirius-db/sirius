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

#include "exchange/exchange_runtime.hpp"

#include "exchange/exchange_service.hpp"
#include "exchange/nixl_fabric.hpp"
#include "sirius/exception.hpp"

#include <rmm/cuda_device.hpp>

#include <cucascade/memory/memory_space.hpp>

#include <utility>

namespace sirius::exchange {

host_staging parse_host_staging(std::string_view value)
{
  if (value == "auto") { return host_staging::automatic; }
  if (value == "always") { return host_staging::always; }
  if (value == "never") { return host_staging::never; }
  throw sirius::invalid_input_exception(
    "sirius_exchange_host_staging must be auto, always or never, not '{}'", value);
}

std::shared_ptr<exchange_service> make_nixl_exchange(worker_t worker,
                                                     std::vector<std::string> peers,
                                                     cucascade::memory::memory_space& gpu,
                                                     cucascade::memory::memory_space* host,
                                                     nixl_exchange_options opts)
{
  // Torn down service first: its transport's engine uses the fabric and both rings.
  struct bundle {
    std::unique_ptr<frame_ring> send;
    std::unique_ptr<frame_ring> recv;
    std::unique_ptr<nixl_fabric> fabric;
    std::unique_ptr<exchange_service> service;
    ~bundle()
    {
      service.reset();
      fabric.reset();
    }
  };
  // The rings, the fabric's registrations and streams, and the transport's streams and engine
  // thread all take the current device.
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{gpu.get_device_id()}};
  // A one-worker world has no peers; still give the receive ring frames, since frame_ring needs
  // one.
  auto const peer_count = static_cast<std::uint32_t>(peers.size() > 1 ? peers.size() - 1 : 1);
  auto b                = std::make_shared<bundle>();
  b->send               = std::make_unique<frame_ring>(opts.send_frames, opts.frame_bytes);
  b->recv = std::make_unique<frame_ring>(opts.recv_frames_per_peer * peer_count, opts.frame_bytes);
  nixl_fabric::config cfg{worker, std::move(peers)};
  cfg.staging = opts.staging;
  b->fabric   = std::make_unique<nixl_fabric>(std::move(cfg), *b->send, *b->recv);
  b->service  = std::make_unique<exchange_service>(
    *b->fabric, *b->send, *b->recv, gpu, host, std::move(opts.transport_options));
  return std::shared_ptr<exchange_service>(b, b->service.get());
}

}  // namespace sirius::exchange
