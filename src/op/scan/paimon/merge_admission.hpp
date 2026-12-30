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
  // A short prefix can also mean incompatible schemas or mappings. Check the
  // entire binding and let the reducer validate all runs before sizing a prefix.
  for (std::size_t i = 0; i < files.size(); ++i) {
    auto const& input = files[i];
    auto const& bound = layout.files[i];
    if (input.path != bound.path || input.row_count != bound.row_count || input.file_size <= 12 ||
        ((layout.decoded_bounds || bound.file_size) && input.file_size != bound.file_size) ||
        input.schema_id != files.front().schema_id || input.mapping != files.front().mapping)
      throw std::invalid_argument("Paimon MERGE input does not match layout");
  }
  auto const workspace = deduplicate_workspace(layout, limits.files);
  auto charge          = next_group(files, 4, limits, false, true);
  if (charge.files != files.size())
    throw decode_capacity_error("Paimon MERGE split exceeds budget");

  // Decode key, sequence, kind and value. Only key and value are delivered.
  charge.delivery_bytes  = 2 * decoded_column_bytes(charge.rows);
  charge.reduction_bytes = workspace;
  auto const total       = __uint128_t{charge.device_bytes} + charge.delivery_bytes + workspace;
  if (total > UINT64_MAX) throw std::overflow_error("Paimon MERGE grant overflow");
  if (total > limits.device_bytes)
    throw decode_capacity_error("Paimon MERGE workspace exceeds budget");
  charge.device_bytes = static_cast<uint64_t>(total);
  if (limits.grant_limit && charge.device_bytes > limits.grant_limit)
    throw decode_capacity_error("Paimon MERGE needs " + std::to_string(charge.device_bytes) +
                                " device bytes, available " + std::to_string(limits.grant_limit));
  return charge;
}
}  // namespace sirius::op::scan::paimon_parquet
