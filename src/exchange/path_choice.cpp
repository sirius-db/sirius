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

#include "exchange/path_choice.hpp"

#include "sirius/exception.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace sirius::exchange {

host_staging parse_host_staging(std::string_view value)
{
  if (value == "auto") { return host_staging::automatic; }
  if (value == "always") { return host_staging::always; }
  if (value == "never") { return host_staging::never; }
  throw sirius::invalid_input_exception(
    "sirius_exchange_host_staging must be auto, always or never, not '{}'", value);
}

mnnvl_mode parse_mnnvl(std::string_view value)
{
  if (value == "auto") { return mnnvl_mode::automatic; }
  if (value == "require") { return mnnvl_mode::require; }
  if (value == "off") { return mnnvl_mode::off; }
  throw sirius::invalid_input_exception(
    "sirius_exchange_mnnvl must be auto, require or off, not '{}'", value);
}

ring_memory ring_memory_for(mnnvl_mode mode) noexcept
{
  switch (mode) {
    case mnnvl_mode::automatic: return ring_memory::fabric_or_plain;
    case mnnvl_mode::require: return ring_memory::fabric;
    case mnnvl_mode::off: return ring_memory::plain;
  }
  return ring_memory::plain;
}

char const* describe(path p) noexcept
{
  switch (p) {
    case path::nixl: return "NIXL";
    case path::nvlink_fabric: return "NIXL over the NVLink fabric";
    case path::shared_memory: return "host-staged through pinned shared memory";
    case path::tcp_lanes: return "host-staged over TCP lanes";
  }
  return "?";
}

bool ucx_tls_uses_rdma(std::string_view tls) noexcept
{
  constexpr std::string_view whitespace = " \t\r\n";
  tls.remove_prefix(std::min(tls.find_first_not_of(whitespace), tls.size()));
  if (tls.starts_with('^')) { return false; }
  if (auto const last = tls.find_last_not_of(whitespace);
      last != std::string_view::npos && tls.substr(0, last + 1) == "all") {
    return true;
  }
  constexpr std::array<std::string_view, 11> rdma_transports{
    "srd", "ib", "rc", "rc_v", "rc_x", "rc_verbs", "rc_mlx5", "rc_gda", "dc", "dc_x", "dc_mlx5"};
  bool rdma = false;
  while (!tls.empty()) {
    auto const comma = tls.find(',');
    auto transport   = tls.substr(0, comma);
    auto const first = transport.find_first_not_of(whitespace);
    transport        = first == std::string_view::npos
                         ? std::string_view{}
                         : transport.substr(first, transport.find_last_not_of(whitespace) - first + 1);
    if (transport == "tcp" || transport == "\\tcp" || transport == "all") { return false; }
    rdma |= std::ranges::find(rdma_transports, transport) != rdma_transports.end();
    if (comma == std::string_view::npos) { break; }
    tls.remove_prefix(comma + 1);
  }
  return rdma;
}

bool configured_ucx_rdma() noexcept
{
  auto const* tls = std::getenv("UCX_TLS");
  return ucx_tls_uses_rdma(tls != nullptr ? tls : "all");
}

path choose_path(endpoint const& me,
                 endpoint const& peer,
                 host_staging staging,
                 mnnvl_mode mnnvl,
                 bool peer_access,
                 host_view host,
                 bool rdma)
{
  bool const fabric = mnnvl != mnnvl_mode::off && me.fabric_ring && peer.fabric_ring &&
                      me.domain.same_as(peer.domain);
  if (mnnvl == mnnvl_mode::require && !fabric) {
    throw sirius::invalid_input_exception(
      "exchange: sirius_exchange_mnnvl is require, but worker {} cannot write worker {} over the "
      "NVLink fabric (fabric rings: {} and {}; NVLink domains: {} and {})",
      me.worker,
      peer.worker,
      me.fabric_ring,
      peer.fabric_ring,
      me.domain.to_string(),
      peer.domain.to_string());
  }
  if (mnnvl == mnnvl_mode::require && staging == host_staging::always) {
    throw sirius::invalid_input_exception(
      "exchange: sirius_exchange_mnnvl is require, but sirius_exchange_host_staging stages "
      "every peer");
  }
  bool const same_host = me.boot_id == peer.boot_id;
  auto const staged_path =
    same_host && host.use_shared_memory ? path::shared_memory : path::tcp_lanes;
  if (staging == host_staging::always) { return staged_path; }
  if (fabric) { return path::nvlink_fabric; }
  if (staging == host_staging::never) { return path::nixl; }
  if (!same_host) { return rdma ? path::nixl : path::tcp_lanes; }
  // NVLink, or one GPU, is no PCIe link to share. A peer with peer access and no mirror is
  // written directly.
  bool const stage_crowded =
    crowded_host(host.workers) && !host.nvlink && peer.mirror && me.pci_bus_id != peer.pci_bus_id;
  return peer_access && !stage_crowded ? path::nixl : staged_path;
}

}  // namespace sirius::exchange
