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
#include "log/logging.hpp"
#include "sirius/exception.hpp"

#include <rmm/cuda_device.hpp>

#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <format>
#include <string>
#include <utility>

namespace sirius::exchange {

namespace {

/// The probe's bar: writes over the network rails top out near 100 GB/s.
constexpr double nvlink_probe_min_gbps = 150;
/// A smaller write is over before its bandwidth shows.
constexpr std::size_t nvlink_probe_min_bytes = std::size_t{32} << 20;
/// Timed writes to one peer, at most.
constexpr int nvlink_probe_tries = 8;
/// A write that takes this long is slow at any size, and is not tried again.
constexpr double nvlink_probe_slow_seconds = 10;

/**
 * @brief Time remote direct NIXL writes and check NVLink bandwidth before starting the transport.
 *
 * Each write lands in this worker's own credit frames on the peer and carries no notification.
 * Skip the NVLink bandwidth check when the transport's largest write is under 32 MiB.
 * @throws sirius::internal_exception when a write fails or times out, or a peer falls below
 *         the bandwidth target with MNNVL required.
 */
void probe_exchange_peers(nixl_fabric& fab, nixl_exchange_options const& opts)
{
  auto const frames =
    std::max<std::uint32_t>(1, std::min(opts.recv_frames_per_peer, opts.send_frames) / 2);
  auto const bytes   = std::size_t{frames} * opts.frame_bytes;
  auto const gbps_of = [](std::size_t written, double seconds) {
    return static_cast<double>(written) / seconds / 1e9;
  };
  // Each worker starts at its next neighbour, so the workers do not all write worker 0 first.
  for (worker_t step = 1; step < fab.world_size(); ++step) {
    auto const peer  = (fab.worker() + step) % fab.world_size();
    auto const route = fab.path_to(peer);
    auto const slot  = fab.worker() < peer ? fab.worker() : fab.worker() - 1;
    auto const dst   = std::size_t{slot} * opts.recv_frames_per_peer * opts.frame_bytes;
    if (route == path::nixl && !fab.same_host(peer)) {
      double seconds;
      try {
        // Warm up the endpoint before timing a full frame.
        static_cast<void>(
          fab.timed_write(peer, dst, std::min<std::size_t>(opts.frame_bytes, 4096)));
        seconds = fab.timed_write(peer, dst, opts.frame_bytes);
      } catch (std::exception const& e) {
        throw sirius::internal_exception(
          "exchange: NIXL startup write from worker {} to worker {} failed: {} "
          "(check UCX_TLS and UCX_NET_DEVICES)",
          fab.worker(),
          peer,
          e.what());
      }
      SIRIUS_LOG_INFO(
        "exchange: direct write to worker {} on another host: {} bytes at {:.1f} GB/s",
        peer,
        opts.frame_bytes,
        gbps_of(opts.frame_bytes, seconds));
      continue;
    }
    if (route != path::nvlink_fabric || bytes < nvlink_probe_min_bytes) { continue; }
    double gbps = 0;
    // The first write also maps the peer's memory.
    if (fab.timed_write(peer, dst, bytes) < nvlink_probe_slow_seconds) {
      // Every worker connects to its peers and maps their rings at the same time, and a write
      // timed meanwhile can read 2 to 60 ms in place of 0.2. That only makes it read slow: no
      // other path reaches the bar, so the first write at it settles the peer.
      for (int t = 0; t < nvlink_probe_tries && gbps < nvlink_probe_min_gbps; ++t) {
        auto const seconds = fab.timed_write(peer, dst, bytes);
        if (seconds >= nvlink_probe_slow_seconds) {
          gbps = 0;
          break;
        }
        gbps = std::max(gbps, gbps_of(bytes, seconds));
      }
    }
    if (gbps >= nvlink_probe_min_gbps) {
      SIRIUS_LOG_INFO(
        "exchange: probe to worker {}: {} MiB at {:.0f} GB/s", peer, bytes >> 20, gbps);
      continue;
    }
    auto const speed =
      gbps > 0 ? std::format("ran at {:.0f} GB/s", gbps) : std::string{"took over ten seconds"};
    if (opts.mnnvl == mnnvl_mode::require) {
      throw sirius::internal_exception(
        "exchange: a write to worker {} over the NVLink fabric {}; UCX did not take cuda_ipc "
        "(check UCX_TLS and UCX_CUDA_IPC_ENABLE_MNNVL)",
        peer,
        speed);
    }
    SIRIUS_LOG_WARN(
      "exchange: a write to worker {} over the NVLink fabric {}; UCX did not take cuda_ipc (check "
      "UCX_TLS and UCX_CUDA_IPC_ENABLE_MNNVL)",
      peer,
      speed);
  }
}

}  // namespace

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
  auto const memory     = ring_memory_for(opts.mnnvl);
  b->send               = std::make_unique<frame_ring>(opts.send_frames, opts.frame_bytes, memory);
  b->recv =
    std::make_unique<frame_ring>(opts.recv_frames_per_peer * peer_count, opts.frame_bytes, memory);
  if (opts.mnnvl != mnnvl_mode::off && !b->recv->in_fabric_memory()) {
    SIRIUS_LOG_WARN(
      "exchange: worker {} has no fabric memory ({}); its rings use cudaMalloc, and peers on other "
      "nodes reach it over the network",
      worker,
      b->recv->why_not_fabric());
  }
  nixl_fabric::config cfg{worker, std::move(peers)};
  cfg.staging           = opts.staging;
  cfg.mnnvl             = opts.mnnvl;
  cfg.lanes             = opts.tcp_lanes;
  cfg.use_shared_memory = opts.use_shared_memory;
  b->fabric             = std::make_unique<nixl_fabric>(std::move(cfg), *b->send, *b->recv);
  probe_exchange_peers(*b->fabric, opts);
  b->service = std::make_unique<exchange_service>(
    *b->fabric, *b->send, *b->recv, gpu, host, std::move(opts.transport_options));
  return std::shared_ptr<exchange_service>(b, b->service.get());
}

}  // namespace sirius::exchange
