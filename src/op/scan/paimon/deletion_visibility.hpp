/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "op/scan/row_lineage.hpp"

#include <span>
#include <stop_token>
#include <variant>
#include <vector>

namespace sirius::op::scan::paimon_parquet {

// The planner must establish independent visibility at the bound snapshot.
// Missing metadata cannot be treated as an explicit no-deletions decision.
struct no_deletions {};
struct file_deletions {
  lineage_domain::file source;
  // One bit per physical file row, least significant bit first. Set means deleted.
  std::variant<std::vector<uint8_t>, no_deletions> mask;
};

struct deletion_mask_bytes {
  std::size_t host;
  std::size_t device;
};

// One entry per decoded file, in lineage order. Counts the packed host payload
// and device upload plus BOOL8 retention column. The caller also budgets live
// input, output, allocator rounding and cuDF scratch through its resource.
[[nodiscard]] deletion_mask_bytes measure_deletion_masks(row_lineage const& positions,
                                                         cudf::size_type rows,
                                                         std::span<file_deletions const> files,
                                                         std::stop_token stop = {});

// Consumes the original decoded group before residual filters or projection.
// Keep the stream and memory resource alive through the last use of the result.
[[nodiscard]] owning_table_view apply_deletion_vectors(owning_table_view input,
                                                       row_lineage const& positions,
                                                       std::vector<file_deletions> files,
                                                       deletion_mask_bytes budget,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr,
                                                       std::stop_token stop = {});
}  // namespace sirius::op::scan::paimon_parquet
