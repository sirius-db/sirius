// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/gpu_ingestible.hpp"
#include "op/scan/paimon/append_source.hpp"
#include "op/scan/paimon/paimon_append_plan.hpp"
#include "op/scan/table_scan/split_validation.hpp"

#include <optional>
#include <utility>

namespace sirius::op::scan::paimon_parquet {
std::shared_ptr<split_validator const> append_split_validator();

// (execution scan ID, bound snapshot ID) for GPU operator delivery events.
std::optional<std::pair<uint64_t, int64_t>> append_scan_identity(gpu_ingestible const&) noexcept;

// Register (host, device, waiting, resident, minimum device bytes per host byte).
// Return the maximum available uncompressed sort storage across all reachable
// tiers after final HOST registration, or 0 if unknown (including disk).
using register_append_bounds =
  std::function<uint64_t(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)>;

// One source per execution. Return all requested fields in plan order, including
// residual inputs. The caller applies predicates and final projection above it.
// The caller supplies the scan contract and a thread-safe query reservation.
std::shared_ptr<gpu_ingestible> make_append_scan(
  std::shared_ptr<paimon_append_plan const> plan,
  scan_contract_id contract,
  group_limits limits,
  reserve_group reserve,
  uint64_t scan_id,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  size_t window,
  register_append_bounds register_bounds,
  std::function<void(std::shared_ptr<void const> const&)> start_group,
  std::function<void(std::shared_ptr<void const> const&)> finish_group,
  std::function<std::shared_ptr<void const>(uint64_t)> reserve_resident,
  std::function<group_capacity()> available                               = {},
  std::function<void(std::shared_ptr<void const> const&)> notify_prepared = {},
  uint64_t dv_capacity_bytes                                              = 0,
  std::optional<append_range> range                                       = std::nullopt);
}  // namespace sirius::op::scan::paimon_parquet
