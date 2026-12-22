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
  for (auto const& split : plan.raw_splits) {
    if (!split || split->files.empty()) throw std::invalid_argument("Missing Paimon MERGE files");
    widest = std::max(widest, split->files.size());
  }
  if (!widest) throw std::invalid_argument("Missing Paimon MERGE split");
  if (widest > handles / 2)
    throw op::scan::paimon_planning_error(op::scan::paimon_refusal::limit,
                                          "Paimon MERGE exceeds file handle share");
  return widest;
}
#endif
}  // namespace sirius::planner
