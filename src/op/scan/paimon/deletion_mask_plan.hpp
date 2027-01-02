/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "op/scan/paimon/deletion_visibility.hpp"

namespace sirius::op::scan::paimon_parquet::dv {
// One record per nonempty run in decoder order. A negative bit means retain all.
struct mask_run {
  int64_t bit;
  int64_t begin;
};
static_assert(sizeof(mask_run) == 16);

struct mask_plan {
  deletion_mask_bytes charge{};
  std::vector<mask_run> runs;
  // Disjoint byte windows into the caller's validated bitmaps, in upload order.
  std::vector<std::span<uint8_t const>> windows;
};

// Check for overlap after row_lineage has validated file bounds.
void validate_disjoint_runs(lineage_domain const& domain);

mask_plan plan_masks(row_lineage const& positions,
                     cudf::size_type rows,
                     std::span<file_deletions const> files,
                     std::stop_token stop);
}  // namespace sirius::op::scan::paimon_parquet::dv
