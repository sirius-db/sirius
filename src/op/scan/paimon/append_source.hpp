// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/gpu_ingestible.hpp"
#include "op/scan/paimon/append_decoder.hpp"

namespace sirius::op::scan::paimon_parquet {
// One ordered source per bound input and attempt. Supply immutable, already
// authorized splits. Bind the query budget wakeup to this coordinator. The
// caller must retain both the plan and budget claim in each returned lease.
gpu_ingestible::preparation_source make_append_source(
  std::vector<std::shared_ptr<append_split const>> splits,
  scan_contract_id contract,
  uint64_t generation,
  group_limits limits,
  reserve_group reserve,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  io::ioctx_resolver resolve);

// Pass input.get_scan_info(). One task takes the group, including on failure.
// The task keeps the returned owner through stream completion, as for decode().
// A failed take/decode is terminal for this input. Never retry it in place.
std::unique_ptr<decoded_group> decode_scheduled(scan_info const& input,
                                                scan_contract_id contract,
                                                uint64_t generation,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr,
                                                scan_manager::preparation_stop_token stop);
}  // namespace sirius::op::scan::paimon_parquet
