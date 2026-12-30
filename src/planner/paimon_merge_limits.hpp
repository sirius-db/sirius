// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "op/scan/paimon/append_group.hpp"
#include "op/scan/paimon/paimon_append_plan.hpp"

#include <algorithm>
#include <stdexcept>
#endif

namespace sirius::planner {
// A whole MOR group must fit the qualified HOST and compressed-input
// envelopes. Each footer reservation is bounded by its Parquet envelope.
inline constexpr uint64_t merge_host       = 80ULL << 20;
inline constexpr uint64_t merge_compressed = 64ULL << 20;
inline constexpr uint64_t merge_footer     = 2ULL << 20;

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
// The file count is unknown until the SDK has supplied all complete splits.
inline constexpr op::scan::paimon_parquet::group_limits merge_limits{
  0, merge_compressed, merge_host, 1440ULL << 20, merge_footer, 224ULL << 20};

// A split cannot be divided. The decoder checks the actual nonempty runs
// against that split's files and charges the complete layout and workspace.
inline size_t merge_width(op::scan::paimon_append_plan const& plan, uint64_t handles)
{
  size_t widest = 0;
  // Inspect the entire inventory before turning a width refusal into replay.
  for (size_t i = 0; i < plan.raw_splits.size(); ++i) {
    auto const& split = plan.raw_splits[i];
    if (!split || split->files.empty()) throw std::invalid_argument("Missing Paimon MERGE files");
    if (split->snapshot_id != plan.snapshot_id || split->schema_id != plan.schema_id ||
        split->split_index != i ||
        split->admission != op::scan::paimon_parquet::append_split::eligibility::merge)
      throw std::invalid_argument("Paimon MERGE split identity changed");
    widest = std::max(widest, split->files.size());
  }
  if (!widest) throw std::invalid_argument("Missing Paimon MERGE split");
  if (widest > handles / 2)
    throw op::scan::paimon_capacity_error("Paimon MERGE exceeds file handle share");
  return widest;
}
#endif
}  // namespace sirius::planner
