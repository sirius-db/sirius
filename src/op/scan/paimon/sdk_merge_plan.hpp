// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/merge_group.hpp"

#include <paimon/table/source/split_read_descriptor.h>

#include <utility>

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
                            std::array<std::string, 2> names,
                            std::size_t max_runs)
{
  if (merge.rule != descriptor::Rule::DEDUPLICATE_V1 || merge.key_field_ids.size() != 1 ||
      merge.key_field_ids.front() != 0 || merge.groups.size() != 1 || files.empty())
    throw std::invalid_argument("Unsupported Paimon MERGE descriptor");
  // Writer schema 0 projects exactly one BIGINT value after the system fields.
  if (names[0].empty() || names[1].empty() || names[0] == names[1])
    throw std::invalid_argument("Invalid Paimon MERGE column names");
  merge_layout layout;
  layout.names = std::move(names);
  layout.files.reserve(files.size());
  for (auto const& f : files) {
    if (f.offset != 0 || f.length != f.file_size || f.file_size < 12 || f.format != "parquet" ||
        f.schema_id != 0 || f.deletion || f.path.find('\0') != std::string::npos)
      throw std::invalid_argument("Expected a complete Paimon MERGE Parquet file");
    layout.files.push_back({f.path, f.row_count, std::nullopt, std::nullopt, f.file_size});
  }
  // Preserve the SDK run order separately from physical file order.
  auto const& group = merge.groups.front();
  if (group.runs.size() > max_runs) throw std::length_error("Paimon merge run limit");
  if (group.runs.size() > files.size())
    throw std::invalid_argument("Invalid Paimon MERGE run count");
  auto remaining = files.size();
  auto& runs     = layout.groups.emplace_back().runs;
  runs.reserve(group.runs.size());
  for (auto const& run : group.runs) {
    if (run.inputs.empty() || run.inputs.size() > remaining)
      throw std::invalid_argument("Invalid Paimon MERGE run size");
    remaining -= run.inputs.size();
    auto& ordinals = runs.emplace_back();
    ordinals.reserve(run.inputs.size());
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

// Partition literals are part of the primary key but constant within a
// descriptor. Check the planner's tuple before dropping it from comparison.
// Keep the single owned copy in the split that also supplies output constants.
template <typename PartitionValue>
inline void check_partition(std::vector<descriptor::PartitionField> const& actual,
                            std::vector<PartitionValue> const& planned,
                            std::vector<std::string> const& partitions,
                            std::vector<std::string> const& primary,
                            std::string const& key)
{
  if (actual.size() != planned.size() || actual.size() != partitions.size() ||
      primary.size() != partitions.size() + 1 ||
      std::count(primary.begin(), primary.end(), key) != 1)
    throw std::invalid_argument("Unsupported Paimon MERGE partition key");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    auto const& field = actual[i];
    auto const& name  = partitions[i];
    if (name == key || std::count(primary.begin(), primary.end(), name) != 1 ||
        field.field_id < 2 || static_cast<std::size_t>(field.field_id - 2) >= actual.size() ||
        field.field_id != planned[i].field_id || !planned[i].value || field.value.IsNull() ||
        field.value.GetType() != ::paimon::FieldType::BIGINT ||
        field.value.GetValue<int64_t>() != *planned[i].value)
      throw std::invalid_argument("Paimon MERGE partition mismatch");
    for (std::size_t j = 0; j < i; ++j)
      if (actual[j].field_id == field.field_id || partitions[j] == name)
        throw std::invalid_argument("Repeated Paimon MERGE partition field");
  }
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
  // bind_fields and matches_writer have checked the two BIGINTs, their
  // nullability and the writer names against this descriptor. GetFieldType
  // would copy a DataField including its unbounded description in SDK08.
  auto names     = schema->FieldNames();
  auto const& pk = schema->PrimaryKeys();
  if (names.size() != 2 || pk.size() != 1 || pk.front() != names.front())
    throw std::invalid_argument("Expected Paimon MERGE primary key first");
  return sdk_merge_detail::convert(
    *merge, split.Files(), {std::move(names[0]), std::move(names[1])}, max_runs);
}

// The planner pairs a descriptor and its immutable physical split by dense
// index after pruning. Never pool runs by bucket, key range or partition.
template <typename Split>
inline merge_layout make_merge_layout(::paimon::SplitReadDescriptor const& split,
                                      std::size_t max_runs,
                                      Split const& planned)
{
  if (planned.partition.empty()) return make_merge_layout(split, max_runs);
  using D           = ::paimon::SplitReadDescriptor;
  auto const* merge = split.GetMerge();
  if (split.GetRoute() != D::Route::MERGE || !merge)
    throw std::invalid_argument("Expected Paimon MERGE split");
  auto const* schema = split.WriterSchema(0);
  auto const fields  = planned.projection();
  // The binding checked the writer names and types. Copy just the two
  // decoded user names covered by merge_layout_host_bound, not FieldNames().
  if (!schema || schema->Id() != 0 || schema->NumBuckets() <= 0 || schema->HighestFieldId() < 2 ||
      static_cast<std::size_t>(schema->HighestFieldId() - 1) != planned.partition.size() ||
      fields.size() != 4 || fields[0].id != 0 || fields[3].id != 1 ||
      schema->BucketKeys().size() != 1 || schema->BucketKeys().front() != fields[0].name)
    throw std::invalid_argument("Unsupported partitioned Paimon MERGE schema");
  sdk_merge_detail::check_partition(split.Partition(),
                                    planned.partition,
                                    schema->PartitionKeys(),
                                    schema->PrimaryKeys(),
                                    fields[0].name);
  auto const& names = schema->PartitionKeys();
  if (planned.fields.size() < fields.size() + names.size())
    throw std::invalid_argument("Missing Paimon MERGE partition fields");
  for (std::size_t i = 0; i < names.size(); ++i) {
    auto const& field = planned.fields[planned.fields.size() - names.size() + i];
    if (field.id != planned.partition[i].field_id || field.name != names[i] || field.nullable ||
        field.precision || field.scale || field.signed_byte)
      throw std::invalid_argument("Paimon MERGE partition field mismatch");
  }
  return sdk_merge_detail::convert(
    *merge, split.Files(), {fields[0].name, fields[3].name}, max_runs);
}
}  // namespace sirius::op::scan::paimon_parquet
