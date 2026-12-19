// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/merge_group.hpp"

#include <paimon/table/source/split_read_descriptor.h>

namespace sirius::op::scan::paimon_parquet {
namespace sdk_merge_detail {
using descriptor = ::paimon::SplitReadDescriptor;

inline int64_t bound(std::vector<::paimon::Literal> const& key)
{
  if (key.size() != 1 || key.front().IsNull() ||
      key.front().GetType() != ::paimon::FieldType::BIGINT)
    throw std::invalid_argument("Invalid Paimon MERGE key bound");
  return key.front().GetValue<int64_t>();
}

inline merge_layout convert(descriptor::Merge const& merge,
                            std::vector<descriptor::File> const& files,
                            std::size_t max_runs)
{
  if (merge.rule != descriptor::Rule::DEDUPLICATE_V1 || merge.key_field_ids.size() != 1 ||
      merge.key_field_ids.front() != 0 || merge.groups.size() != 1 || files.empty())
    throw std::invalid_argument("Unsupported Paimon MERGE descriptor");
  // Writer schema 0 projects exactly one BIGINT value after the system fields.
  merge_layout layout;
  layout.files.reserve(files.size());
  for (auto const& f : files) {
    if (f.offset != 0 || f.length != f.file_size || f.file_size < 12 || f.format != "parquet" ||
        f.schema_id != 0 || f.deletion || f.path.find('\0') != std::string::npos)
      throw std::invalid_argument("Expected a complete Paimon MERGE Parquet file");
    layout.files.push_back({f.path, f.row_count, std::nullopt, std::nullopt});
  }
  // Preserve the SDK run order separately from physical file order.
  auto const& group = merge.groups.front();
  if (group.runs.size() > max_runs) throw std::length_error("Paimon merge run limit");
  auto& runs = layout.groups.emplace_back().runs;
  for (auto const& run : group.runs) {
    auto& ordinals = runs.emplace_back();
    for (auto const& input : run.inputs) {
      auto const i = input.file_index;
      if (i >= files.size()) throw std::invalid_argument("Invalid Paimon MERGE file ordinal");
      if (layout.files[i].min_key) throw std::invalid_argument("Repeated Paimon MERGE file");
      layout.files[i].min_key = bound(input.min_key);
      layout.files[i].max_key = bound(input.max_key);
      ordinals.push_back(i);
    }
  }
  validate_merge_groups(layout, max_runs);
  return layout;
}

}  // namespace sdk_merge_detail

// The planner validates the snapshot, bucket and field IDs against the binding
// and opts in to DEDUPLICATE_V1 without predicate or limit pushdown. One
// complete split is the minimum unit for reservation, decode and execution.
inline merge_layout make_merge_layout(::paimon::SplitReadDescriptor const& split,
                                      std::size_t max_runs)
{
  using D           = ::paimon::SplitReadDescriptor;
  auto const* merge = split.GetMerge();
  if (split.GetRoute() != D::Route::MERGE || !merge || !split.Partition().empty())
    throw std::invalid_argument("Expected unpartitioned Paimon MERGE split");
  auto const* schema = split.WriterSchema(0);
  if (!schema || schema->Id() != 0 || schema->HighestFieldId() != 1 || schema->NumBuckets() <= 0 ||
      !schema->PartitionKeys().empty())
    throw std::invalid_argument("Unsupported Paimon MERGE schema");
  auto const names = schema->FieldNames();
  auto const& pk   = schema->PrimaryKeys();
  if (names.size() != 2 || pk.size() != 1 || pk.front() != names.front())
    throw std::invalid_argument("Expected Paimon MERGE primary key first");
  for (auto const& name : names) {
    auto type = schema->GetFieldType(name);
    if (!type.ok()) throw std::runtime_error(type.status().ToString());
    if (type.value() != ::paimon::FieldType::BIGINT)
      throw std::invalid_argument("Paimon MERGE requires BIGINT columns");
  }
  return sdk_merge_detail::convert(*merge, split.Files(), max_runs);
}
}  // namespace sirius::op::scan::paimon_parquet
