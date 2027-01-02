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

#include "exchange/exchange_service.hpp"
#include "exchange/loopback_fabric.hpp"

#include <memory>
#include <vector>

namespace sirius::test::exchange_utils {

/// Workers in one process, each with an exchange service over the loopback fabric.
struct loopback_workers {
  struct one {
    std::unique_ptr<frame_ring> send;
    std::unique_ptr<frame_ring> recv;
    std::unique_ptr<fabric> fab;
    std::shared_ptr<sirius::exchange::exchange_service> service;
  };
  loopback_hub hub;
  std::vector<one> all;

  loopback_workers(worker_t world,
                   cucascade::memory::memory_space& gpu,
                   cucascade::memory::memory_space* host,
                   loopback_hub::options opts                          = {},
                   sirius::exchange::transport::options transport_opts = {})
    : hub(world, opts), all(world)
  {
    for (worker_t r = 0; r < world; ++r) {
      auto& o   = all[r];
      o.send    = std::make_unique<frame_ring>(4, 65536);
      o.recv    = std::make_unique<frame_ring>(8, 65536);
      o.fab     = hub.attach(r, *o.send, *o.recv);
      o.service = std::make_shared<sirius::exchange::exchange_service>(
        *o.fab, *o.send, *o.recv, gpu, host, transport_opts);
    }
  }
  ~loopback_workers()
  {
    for (auto& o : all) {
      o.service.reset();
    }
  }
  [[nodiscard]] worker_t world() const { return static_cast<worker_t>(all.size()); }
};

}  // namespace sirius::test::exchange_utils
