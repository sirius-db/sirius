// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/append_group.hpp"
#include "op/scan/paimon/merge_group.hpp"

namespace sirius::op::scan::paimon_parquet {
// Caller binds files to the same descriptor as layout and reserves the complete
// group before dispatch. A prefix could discard winning versions.
inline group_size whole_merge_group(std::span<file const> files,
                                    merge_layout const& layout,
                                    group_limits limits)
{
  if (files.empty() || files.size() != layout.files.size())
    throw std::invalid_argument("Incomplete Paimon MERGE input");
  // Paimon exposes key, sequence, INT8 kind and a single BIGINT value.
  if ((!layout.decoded_bounds && layout.groups.size() != 1) || layout.payload.size() != 1 ||
      layout.payload.front().type != merge_field::bigint || layout.payload.front().scale != 0)
    throw std::invalid_argument("Unsupported Paimon MERGE layout");
  auto charge = next_group(files, 4, limits, false, true);
  if (charge.files != files.size()) throw std::length_error("Paimon MERGE split exceeds budget");
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (files[i].path != layout.files[i].path || files[i].row_count != layout.files[i].row_count)
      throw std::invalid_argument("Paimon MERGE input does not match layout");
  }

  // Decode key, sequence, kind and value. Only key and value are delivered.
  charge.delivery_bytes  = 2 * decoded_column_bytes(charge.rows);
  charge.reduction_bytes = deduplicate_workspace(layout, limits.files);
  auto const remaining   = limits.device_bytes - charge.device_bytes;
  if (charge.delivery_bytes > remaining ||
      charge.reduction_bytes > remaining - charge.delivery_bytes)
    throw std::length_error("Paimon MERGE workspace exceeds budget");
  charge.device_bytes += charge.reduction_bytes + charge.delivery_bytes;
  if (limits.grant_limit && charge.device_bytes > limits.grant_limit)
    throw std::length_error("Paimon MERGE needs " + std::to_string(charge.device_bytes) +
                            " device bytes, available " + std::to_string(limits.grant_limit));
  return charge;
}
}  // namespace sirius::op::scan::paimon_parquet
