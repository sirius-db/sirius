// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "op/scan/paimon/append_source.hpp"

namespace sirius::op::scan::paimon_parquet {
// Each file of these physical reads represents one independent SDK split.
// Footer discovery may shorten the read at any such boundary.
gpu_ingestible::preparation_source make_packed_append_source(
  std::vector<std::shared_ptr<append_split const>> splits,
  scan_contract_id contract,
  uint64_t generation,
  group_limits limits,
  reserve_group reserve,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  io::ioctx_resolver resolve,
  group_hooks hooks = {});
}  // namespace sirius::op::scan::paimon_parquet
