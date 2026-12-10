// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "exchange/exchange_service.hpp"
#include "exchange/loopback_fabric.hpp"

#include <cucascade/memory/memory_space.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace sirius::test::exchange_utils {

/// The workers of one world in one process, each with an exchange service over the loopback
/// fabric, all on one engine's GPU space. Declare it before the fragments that hold its
/// services, so it outlives them.
struct loopback_workers {
  struct one {
    std::unique_ptr<frame_ring> send;
    std::unique_ptr<frame_ring> recv;
    std::unique_ptr<sirius::exchange::fabric> fab;
    std::shared_ptr<sirius::exchange::exchange_service> service;
  };
  loopback_hub hub;
  std::vector<one> all;

  loopback_workers(worker_t world, cucascade::memory::memory_space& gpu) : hub(world), all(world)
  {
    constexpr std::size_t frame_bytes = std::size_t{64} << 10;
    for (worker_t r = 0; r < world; ++r) {
      auto& o   = all[r];
      o.send    = std::make_unique<frame_ring>(4, frame_bytes);
      o.recv    = std::make_unique<frame_ring>(8, frame_bytes);
      o.fab     = hub.attach(r, *o.send, *o.recv);
      o.service = std::make_shared<sirius::exchange::exchange_service>(
        *o.fab, *o.send, *o.recv, gpu, nullptr);
    }
  }
  ~loopback_workers()
  {
    for (auto& o : all) {
      o.service.reset();
    }
  }
};

}  // namespace sirius::test::exchange_utils
