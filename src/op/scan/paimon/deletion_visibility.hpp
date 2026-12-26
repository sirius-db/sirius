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
// Before packing an SDK vector, verify its file association, cardinality and
// every zero-based position against that file's original row count.
struct no_deletions {};
struct file_deletions {
  lineage_domain::file source;
  // One bit per physical file row, least significant bit first. Set means deleted.
  std::variant<std::vector<uint8_t>, no_deletions> mask;
};

struct deletion_mask_bytes {
  std::size_t host{};
  std::size_t device{};
};

// One entry per file in lineage order. Host counts the full packed payload.
// Device counts selected bitmap byte windows, 16 bytes per nonempty run and
// one BOOL8 per row, or zero when no selected row is deleted. When device > 0,
// apply_deletion_vectors makes two mask allocations on mr (windows + runs, and
// the BOOL8 column) plus the compacted output columns; cuDF allocates transient
// O(rows) stream-compaction scratch (gather map and CUB selection temporaries,
// freed before apply_deletion_vectors returns) from
// cudf::get_current_device_resource_ref(). The caller budgets host metadata,
// live input/output, per-allocation rounding on mr and device-pool scratch.
[[nodiscard]] deletion_mask_bytes measure_deletion_masks(row_lineage const& positions,
                                                         cudf::size_type rows,
                                                         std::span<file_deletions const> files,
                                                         std::stop_token stop = {});

// Use apply_lineage_visibility for sorted position lists and retained lineage.
// This dense path consumes identity runs before row filtering or reordering.
// Pruning may leave gaps. Output carries no positions and must not be used for
// further positional operations. An insufficient budget throws length_error
// during execution and must not trigger fallback or replay.
// Call directly when the scheduler already reserved an upper bound. Measurement
// is optional. A plan borrows the current bitmap storage and cannot be reused.
// Keep the stream and memory resource alive through the last use of the result.
[[nodiscard]] owning_table_view apply_deletion_vectors(owning_table_view input,
                                                       row_lineage const& positions,
                                                       std::vector<file_deletions> files,
                                                       deletion_mask_bytes budget,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr,
                                                       std::stop_token stop = {});
}  // namespace sirius::op::scan::paimon_parquet
