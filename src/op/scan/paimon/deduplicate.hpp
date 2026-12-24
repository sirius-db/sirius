// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/owning_table_view.hpp"
#include "op/scan/paimon/merge_group.hpp"
#include "scan_manager/preparation_stop_token.hpp"

#include <cudf/table/table.hpp>

#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace sirius::op::scan {
struct lineage_domain;
}

namespace sirius::op::scan::paimon_parquet {
struct decoded_merge_file {
  std::string path;
  std::vector<cudf::table_view> batches;
};

// Borrow the complete decoder output in physical file order. The caller
// retains the table and validates that no rows were selected or removed.
std::vector<decoded_merge_file> split_merge_input(merge_layout const& layout,
                                                  lineage_domain const& domain,
                                                  cudf::table_view decoded,
                                                  ::cuda::stream_ref stream);

struct merge_stats {
  uint64_t runs{}, groups{}, input_rows{}, output_rows{};
  // Actual cuDF merge fan-in summed across calls (zero for a single run)
  // and input rows materialized to make fragmented runs contiguous.
  uint64_t merge_inputs{}, packed_rows{};
};

// The scheduler supplies the admitted reduction bytes with the input. The
// requested cap must match them, including on a retry or out-of-order delivery.
// Keep the decoder's grant, result and capped resource alive together.
// A failed stream join must retain them all. Publish stats only after joining.
owning_table_view merge_owned(merge_layout const& layout,
                              lineage_domain const& domain,
                              owning_table_view decoded,
                              std::size_t max_runs,
                              uint64_t reserved_bytes,
                              uint64_t workspace_bytes,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr,
                              scan_manager::preparation_stop_token stop,
                              merge_stats& stats);

// Only for the default full-row deduplicate rule, in descriptor file order.
// Input is BIGINT key, signed BIGINT sequence, INT8 kind, then all projected
// payloads. A tie is a data error. Filter only after resolving the entire group.
// The caller retains input buffers through stream completion even on error.
// The resource and deallocation stream must outlive the returned tables.
//
// Reserve with deduplicate_workspace(plan, files, max_runs) (or the static
// merge_storage::independent_batches upper bound when batch counts are not yet
// known). Returned tables allocate directly from mr, so mr and its deallocation
// stream must outlive them; use merge_owned when a retained limiting adaptor is
// required. Joins stream before publishing outputs and stats; throws leave stats
// unchanged.
inline uint64_t deduplicate_workspace(merge_layout const& plan,
                                      std::vector<decoded_merge_file> const& files,
                                      std::size_t max_runs)
{
  validate_merge_groups(plan, max_runs);
  if (files.size() != plan.files.size()) throw std::runtime_error("Paimon MERGE file count");
  return merge_detail::validated_workspace_bytes(
    plan, true, [&](std::size_t i) { return files[i].batches.size(); });
}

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
