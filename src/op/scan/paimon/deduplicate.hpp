// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/merge_group.hpp"
#include "scan_manager/preparation_stop_token.hpp"

#include <cudf/table/table.hpp>

#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace sirius::op::scan::paimon_parquet {
struct decoded_merge_file {
  std::string path;
  std::vector<cudf::table_view> batches;
};

struct merge_stats {
  uint64_t runs{}, groups{}, input_rows{}, output_rows{};
};

// Only for the default full-row deduplicate rule, in descriptor file order.
// Input is BIGINT key, signed BIGINT sequence, INT8 kind, then all projected
// payloads. A tie is a data error. Filter only after resolving the entire group.
// The caller retains input buffers through stream completion even on error.
// The resource and deallocation stream must outlive the returned tables.
//
// Submit independently reserved groups separately for parallel execution.
// For one grant spanning disjoint groups, retain one result per group in
// descriptor order. Throws leave stats unchanged. Publish outputs and stats
// only after the caller verifies successful stream completion.
std::vector<std::unique_ptr<cudf::table>> deduplicate_groups(
  merge_layout const& plan,
  std::vector<decoded_merge_file> const& files,
  std::size_t max_runs,
  uint64_t workspace_bytes,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  scan_manager::preparation_stop_token stop,
  merge_stats* stats = nullptr);

// Single-group scan adapter. A partial result must never masquerade as a split.
inline std::unique_ptr<cudf::table> deduplicate(merge_layout const& plan,
                                                std::vector<decoded_merge_file> const& files,
                                                std::size_t max_runs,
                                                uint64_t workspace_bytes,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr,
                                                scan_manager::preparation_stop_token stop,
                                                merge_stats* stats = nullptr)
{
  if (plan.groups.size() != 1) throw std::invalid_argument("Expected one Paimon merge group");
  auto result = deduplicate_groups(plan, files, max_runs, workspace_bytes, stream, mr, stop, stats);
  return std::move(result.front());
}
}  // namespace sirius::op::scan::paimon_parquet
