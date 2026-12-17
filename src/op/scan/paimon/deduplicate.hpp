// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/merge_group.hpp"
#include "scan_manager/preparation_stop_token.hpp"

#include <cudf/table/table.hpp>

#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace sirius::op::scan::paimon_parquet {
struct decoded_merge_file {
  std::string_view path;
  std::vector<cudf::table_view> batches;
};

struct merge_stats {
  uint64_t runs{};
};

// Only for the default full-row deduplicate rule, in descriptor file order.
// Each physical batch has BIGINT key, signed BIGINT sequence, INT8 kind and
// nullable BIGINT payload. Never filter a batch before resolving all versions.
// Caller retains inputs, stream and resource through completion, including
// failure and cancellation. Publish stats and the result only after retirement.
std::unique_ptr<cudf::table> deduplicate(merge_layout const& plan,
                                         std::vector<decoded_merge_file> const& files,
                                         std::size_t max_runs,
                                         uint64_t workspace_bytes,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr,
                                         scan_manager::preparation_stop_token stop,
                                         merge_stats* stats = nullptr);
}  // namespace sirius::op::scan::paimon_parquet
