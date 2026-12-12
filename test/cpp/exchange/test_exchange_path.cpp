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

// How the exchange reaches a peer, and the fabric memory that lets a GPU on another node write
// its rings over NVLink.

#include "catch.hpp"
#include "exchange/fabric.hpp"
#include "exchange/path_choice.hpp"
#include "sirius/exception.hpp"
#include "util/env_guard.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace sirius::exchange;

nvlink_domain domain(std::uint8_t cluster, std::uint32_t clique)
{
  nvlink_domain d;
  d.cluster_uuid.fill(cluster);
  d.clique_id = clique;
  return d;
}

endpoint at(worker_t worker, bool fabric_ring, nvlink_domain d)
{
  return endpoint{worker, "0008:01:00.0", fabric_ring, d};
}

}  // namespace

TEST_CASE("a peer in the same NVLink domain, both rings in fabric memory, gets the fabric",
          "[exchange][path]")
{
  auto const me   = at(0, true, domain(7, 32766));
  auto const peer = at(1, true, domain(7, 32766));
  for (auto const staging : {host_staging::automatic, host_staging::never}) {
    for (auto const mnnvl : {mnnvl_mode::automatic, mnnvl_mode::require}) {
      CHECK(choose_path(me, peer, staging, mnnvl, true) == path::nvlink_fabric);
      // Peer access matters only off the fabric.
      CHECK(choose_path(me, peer, staging, mnnvl, false) == path::nvlink_fabric);
    }
  }
  // always stages a same-host peer through shared memory, even on the fabric.
  CHECK(choose_path(me, peer, host_staging::always, mnnvl_mode::automatic, true) ==
        path::shared_memory);
}

TEST_CASE("off the NVLink fabric, the path is what it was", "[exchange][path]")
{
  auto const me = at(0, true, domain(7, 32766));
  std::vector<endpoint> const elsewhere{at(1, true, domain(7, 1)),        // another clique
                                        at(1, true, domain(8, 32766)),    // another cluster
                                        at(1, true, nvlink_domain{}),     // no domain
                                        at(1, false, domain(7, 32766))};  // a cudaMalloc ring
  for (auto const& peer : elsewhere) {
    CHECK(choose_path(me, peer, host_staging::automatic, mnnvl_mode::automatic, true) ==
          path::nixl);
    CHECK(choose_path(me, peer, host_staging::automatic, mnnvl_mode::automatic, false) ==
          path::shared_memory);
    CHECK(choose_path(me, peer, host_staging::never, mnnvl_mode::automatic, false) == path::nixl);
    CHECK_THROWS_WITH(choose_path(me, peer, host_staging::automatic, mnnvl_mode::require, true),
                      Catch::Matchers::ContainsSubstring("cannot write worker 1"));
  }
  // Two invalid domains are not one domain.
  CHECK(choose_path(
          at(0, true, {}), at(1, true, {}), host_staging::never, mnnvl_mode::automatic, true) ==
        path::nixl);
  // off never takes the fabric, even inside one domain.
  CHECK(
    choose_path(me, at(1, true, domain(7, 32766)), host_staging::never, mnnvl_mode::off, true) ==
    path::nixl);
}

TEST_CASE("unset and explicit all UCX_TLS both prefer direct writes", "[exchange][path]")
{
  SECTION("unset")
  {
    sirius::util::env_guard const tls{"UCX_TLS", std::nullopt};
    CHECK(configured_ucx_rdma());
  }
  SECTION("all")
  {
    sirius::util::env_guard const tls{"UCX_TLS", "all"};
    CHECK(configured_ucx_rdma());
  }
}

TEST_CASE("an explicit RDMA UCX profile selects direct writes between hosts", "[exchange][path]")
{
  for (auto const tls : {"srd,sm,self,cuda_copy,cuda_ipc",
                         "rc,sm,self,cuda_copy,cuda_ipc",
                         "cuda,rc_x",
                         "dc_mlx5,cuda",
                         " ib ,cuda"}) {
    CHECK(ucx_tls_uses_rdma(tls));
  }
  for (auto const tls : {"",
                         "cuda_copy,cuda_ipc,tcp,self",
                         "rc, tcp,cuda",
                         "tcp,srd",
                         "all,srd",
                         " ^tcp,srd",
                         "rc,\\tcp",
                         "cuda_copy,self"}) {
    CHECK_FALSE(ucx_tls_uses_rdma(tls));
  }

  auto const me          = endpoint{0, "0000:01:00.0", true, domain(7, 1), "boot-a", true};
  auto const near        = endpoint{1, "0000:02:00.0", false, {}, "boot-a", true};
  auto const far         = endpoint{1, "0000:02:00.0", false, {}, "boot-b", true};
  auto const fabric_peer = endpoint{1, "0000:02:00.0", true, domain(7, 1), "boot-b", true};
  auto const pick        = [&](endpoint const& peer, host_staging staging, bool peer_access) {
    return choose_path(me, peer, staging, mnnvl_mode::automatic, peer_access, {}, true);
  };
  CHECK(pick(fabric_peer, host_staging::automatic, false) == path::nvlink_fabric);
  CHECK(pick(far, host_staging::automatic, false) == path::nixl);
  CHECK(pick(far, host_staging::always, false) == path::tcp_lanes);
  CHECK(pick(near, host_staging::automatic, false) == path::shared_memory);
  CHECK(pick(near, host_staging::automatic, true) == path::nixl);
}

TEST_CASE("a peer on another host gets TCP lanes unless the NVLink fabric reaches it",
          "[exchange][path]")
{
  auto on = [](endpoint e, char const* boot_id) {
    e.boot_id = boot_id;
    return e;
  };
  auto const me      = on(at(0, true, domain(7, 32766)), "boot-a");
  auto const near    = on(at(1, false, {}), "boot-a");
  auto const far     = on(at(1, false, {}), "boot-b");
  auto const far_fab = on(at(1, true, domain(7, 32766)), "boot-b");
  for (bool const peer_access : {true, false}) {
    // Another host: lanes, whatever NVML says of a GPU it cannot see.
    CHECK(choose_path(me, far, host_staging::automatic, mnnvl_mode::automatic, peer_access) ==
          path::tcp_lanes);
    CHECK(choose_path(me, far, host_staging::automatic, mnnvl_mode::off, peer_access) ==
          path::tcp_lanes);
    CHECK(choose_path(me, far_fab, host_staging::automatic, mnnvl_mode::off, peer_access) ==
          path::tcp_lanes);
    CHECK(choose_path(me, far, host_staging::always, mnnvl_mode::automatic, peer_access) ==
          path::tcp_lanes);
    CHECK(choose_path(me, far, host_staging::never, mnnvl_mode::automatic, peer_access) ==
          path::nixl);
    // The NVLink fabric reaches other hosts, and wins there.
    CHECK(choose_path(me, far_fab, host_staging::automatic, mnnvl_mode::automatic, peer_access) ==
          path::nvlink_fabric);
    CHECK(choose_path(me, far_fab, host_staging::never, mnnvl_mode::require, peer_access) ==
          path::nvlink_fabric);
    CHECK(choose_path(me, far_fab, host_staging::always, mnnvl_mode::automatic, peer_access) ==
          path::tcp_lanes);
    // Forced host staging without shared memory uses lanes for every peer.
    for (auto const& peer : {near, far, far_fab}) {
      CHECK(choose_path(me,
                        peer,
                        host_staging::always,
                        mnnvl_mode::automatic,
                        peer_access,
                        {.use_shared_memory = false}) == path::tcp_lanes);
    }
    CHECK(choose_path(me, near, host_staging::always, mnnvl_mode::automatic, peer_access) ==
          path::shared_memory);
  }
  // This host, off the fabric: NIXL with peer access, else shared memory.
  CHECK(choose_path(me, near, host_staging::automatic, mnnvl_mode::automatic, true) == path::nixl);
  CHECK(choose_path(me, near, host_staging::automatic, mnnvl_mode::automatic, false) ==
        path::shared_memory);
  CHECK(choose_path(me,
                    near,
                    host_staging::automatic,
                    mnnvl_mode::automatic,
                    false,
                    {.use_shared_memory = false}) == path::tcp_lanes);
  CHECK(choose_path(me,
                    near,
                    host_staging::automatic,
                    mnnvl_mode::automatic,
                    true,
                    {.use_shared_memory = false}) == path::nixl);
  CHECK_THROWS_WITH(choose_path(me, far, host_staging::automatic, mnnvl_mode::require, true),
                    Catch::Matchers::ContainsSubstring("cannot write worker 1"));
  // require cannot hold where every peer is staged, even for a peer the fabric reaches.
  CHECK_THROWS_WITH(choose_path(me, far_fab, host_staging::always, mnnvl_mode::require, true),
                    Catch::Matchers::ContainsSubstring("stages every peer"));
  CHECK(std::string{describe(path::tcp_lanes)} == "host-staged over TCP lanes");
}

TEST_CASE("on a host with more than two workers, GPUs joined only by PCIe stage each other",
          "[exchange][path]")
{
  auto gpu = [](worker_t worker, char const* bus_id, nvlink_domain d, bool mirror) {
    return endpoint{worker, bus_id, false, d, "boot-a", mirror};
  };
  auto const me        = gpu(0, "0000:01:00.0", {}, true);
  auto const near      = gpu(1, "0000:02:00.0", {}, true);
  auto const bare      = gpu(1, "0000:02:00.0", {}, false);
  auto const automatic = [](endpoint const& a, endpoint const& b, host_view host) {
    return choose_path(a, b, host_staging::automatic, mnnvl_mode::automatic, true, host);
  };
  CHECK(automatic(me, near, {.workers = 2}) == path::nixl);
  for (auto const workers : {std::size_t{3}, std::size_t{8}}) {
    CHECK(automatic(me, near, {.workers = workers}) == path::shared_memory);
    // Staging needs the peer's mirror, whatever this worker has.
    CHECK(automatic(me, bare, {.workers = workers}) == path::nixl);
    CHECK(automatic(gpu(0, "0000:01:00.0", {}, false), near, {.workers = workers}) ==
          path::shared_memory);
    // Workers on one GPU, and a GPU with NVLink, share no PCIe link.
    CHECK(automatic(me, gpu(1, "0000:01:00.0", {}, true), {.workers = workers}) == path::nixl);
    CHECK(automatic(me, near, {.workers = workers, .nvlink = true}) == path::nixl);
    auto far    = near;
    far.boot_id = "boot-b";
    CHECK(automatic(me, far, {.workers = workers}) == path::tcp_lanes);
    // The other modes, and a peer without peer access, are as on any host.
    auto const with = [&](host_staging staging, endpoint const& peer, bool peer_access) {
      return choose_path(
        me, peer, staging, mnnvl_mode::automatic, peer_access, {.workers = workers});
    };
    CHECK(with(host_staging::never, near, true) == path::nixl);
    CHECK(with(host_staging::always, bare, true) == path::shared_memory);
    CHECK(with(host_staging::automatic, bare, false) == path::shared_memory);
    CHECK(choose_path(me,
                      bare,
                      host_staging::automatic,
                      mnnvl_mode::automatic,
                      false,
                      {.workers = workers, .nvlink = true}) == path::shared_memory);
    // The NVLink fabric comes first on a crowded host too.
    auto const fab = [](worker_t worker, char const* bus_id) {
      return endpoint{worker, bus_id, true, domain(7, 32766), "boot-a", true};
    };
    CHECK(automatic(fab(0, "0000:01:00.0"), fab(1, "0000:02:00.0"), {.workers = workers}) ==
          path::nvlink_fabric);
  }
}

TEST_CASE("a worker keeps a mirror where a same-host peer stages to it", "[exchange][path]")
{
  // Every same-host peer can stage to a mirror when staging is forced and mirrors are enabled.
  CHECK(keeps_mirror(host_staging::always, 2, {.workers = 2, .nvlink = true}, false));
  CHECK_FALSE(keeps_mirror(host_staging::always, 1, {}, false));
  CHECK_FALSE(keeps_mirror(host_staging::never, 8, {.workers = 8}, true));
  CHECK_FALSE(keeps_mirror(host_staging::always, 2, {.use_shared_memory = false}, true));
  CHECK_FALSE(keeps_mirror(host_staging::automatic, 2, {.use_shared_memory = false}, true));
  // auto: a GPU without peer access to this one, or a crowded host of GPUs without NVLink.
  CHECK_FALSE(keeps_mirror(host_staging::automatic, 2, {.workers = 2}, false));
  CHECK(keeps_mirror(host_staging::automatic, 2, {.workers = 2}, true));
  CHECK(keeps_mirror(host_staging::automatic, 3, {.workers = 3}, false));
  CHECK_FALSE(keeps_mirror(host_staging::automatic, 8, {.workers = 8, .nvlink = true}, false));
  CHECK(keeps_mirror(host_staging::automatic, 8, {.workers = 8, .nvlink = true}, true));
  // The crowd is this host's workers, not the cluster's.
  CHECK_FALSE(keeps_mirror(host_staging::automatic, 8, {.workers = 2}, false));
}

TEST_CASE("workers that count their host differently never stage to a worker without a mirror",
          "[exchange][path]")
{
  // One machine, four GPUs with peer access: three workers listed under one host name, the fourth
  // under another. Each worker's hello says keeps_mirror() of its own count.
  struct worker_at {
    endpoint self;
    host_view view;
  };
  auto const worker_on = [](worker_t worker, char const* bus_id, host_view view) {
    return worker_at{
      endpoint{
        worker, bus_id, false, {}, "boot-a", keeps_mirror(host_staging::automatic, 4, view, false)},
      view};
  };
  auto const route = [](worker_at const& from, worker_at const& to) {
    return choose_path(
      from.self, to.self, host_staging::automatic, mnnvl_mode::automatic, true, from.view);
  };
  auto const a    = worker_on(0, "0000:01:00.0", {.workers = 3});
  auto const b    = worker_on(1, "0000:02:00.0", {.workers = 3});
  auto const lone = worker_on(3, "0000:04:00.0", {.workers = 1});
  CHECK(route(a, b) == path::shared_memory);
  CHECK(route(b, a) == path::shared_memory);
  CHECK(route(a, lone) == path::nixl);
  CHECK(route(lone, a) == path::nixl);
}

TEST_CASE("sirius_exchange_mnnvl takes auto, require or off", "[exchange][path]")
{
  CHECK(parse_mnnvl("auto") == mnnvl_mode::automatic);
  CHECK(parse_mnnvl("require") == mnnvl_mode::require);
  CHECK(parse_mnnvl("off") == mnnvl_mode::off);
  CHECK_THROWS_AS(parse_mnnvl(""), sirius::invalid_input_exception);
  CHECK_THROWS_AS(parse_mnnvl("on"), sirius::invalid_input_exception);
  CHECK(ring_memory_for(mnnvl_mode::automatic) == ring_memory::fabric_or_plain);
  CHECK(ring_memory_for(mnnvl_mode::require) == ring_memory::fabric);
  CHECK(ring_memory_for(mnnvl_mode::off) == ring_memory::plain);
  CHECK(domain(7, 32766).to_string() == "07070707-0707-0707-0707-070707070707/32766");
  CHECK(nvlink_domain{}.to_string() == "none");
}

TEST_CASE("a frame ring in fabric memory holds what is written to it", "[exchange][path]")
{
  frame_ring plain(2, 4096, ring_memory::plain);
  CHECK_FALSE(plain.in_fabric_memory());
  frame_ring ring(3, 1 << 20, ring_memory::fabric_or_plain);
  if (!ring.in_fabric_memory()) {
    // Not every GPU and driver have fabric handles; then fabric_or_plain falls back.
    CHECK_FALSE(ring.why_not_fabric().empty());
    CHECK_THROWS_AS(frame_ring(1, 4096, ring_memory::fabric), sirius::internal_exception);
    SKIP("no fabric memory here: " << ring.why_not_fabric());
  }
  CHECK(ring.why_not_fabric().empty());
  CHECK(ring.bytes() == 3u << 20);
  std::vector<std::uint32_t> in(ring.bytes() / 4);
  for (std::size_t i = 0; i < in.size(); ++i) {
    in[i] = static_cast<std::uint32_t>(i * 2654435761u);
  }
  REQUIRE(cudaMemcpy(ring.base(), in.data(), ring.bytes(), cudaMemcpyHostToDevice) == cudaSuccess);
  // A device-to-device copy between frames, as the transport stages and lands them.
  REQUIRE(cudaMemcpy(ring.frame(0), ring.frame(2), ring.frame_bytes(), cudaMemcpyDeviceToDevice) ==
          cudaSuccess);
  std::vector<std::uint32_t> out(in.size());
  REQUIRE(cudaMemcpy(out.data(), ring.base(), ring.bytes(), cudaMemcpyDeviceToHost) == cudaSuccess);
  // Frame 0 now holds frame 2's words and the rest is as written. One assertion for the ring, not
  // one for each word: it names the first word that differs.
  auto const per_frame = ring.frame_bytes() / 4;
  auto want            = in;
  std::copy_n(in.begin() + 2 * per_frame, per_frame, want.begin());
  auto const first_wrong = std::mismatch(out.begin(), out.end(), want.begin()).first - out.begin();
  REQUIRE(first_wrong == static_cast<std::ptrdiff_t>(out.size()));
}
