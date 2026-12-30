// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/merge_group.hpp"

#include <paimon/table/source/split_read_descriptor.h>

namespace sirius::op::scan::paimon_parquet {

inline merge_layout make_merge_layout(auto const& split, size_t max_runs, auto const& planned)
{
  // The planner has already required ReadRowSelection() == ALL for every
  // file and qualified MergeSpec capabilities through FileReaderCapabilities.
  // Repeating index reads here could reopen external indexes and deletion files.
  // delete_row_count below describes in-file retractions only.
  auto const& fields = planned.projection();
  auto info          = split.GetMergeReadInfo();
  using route        = paimon::SplitReadDescriptor::ReadType;
  auto raw           = split.GetReadType() == route::RAW_FILE;
  if ((raw ? info != nullptr : split.GetReadType() != route::MERGE_FILE || !info) ||
      split.Files().size() != planned.files.size() || fields.size() != 4 ||
      (info && (info->merge_spec.HasDeletionVector() || info->sections.empty() ||
                info->sections.size() > planned.files.size())))
    throw std::invalid_argument("Invalid Paimon MERGE split");
  if (info) {
    // These scalar checks need no Arrow schema exports or additional I/O.
    auto const& spec = info->merge_spec;
    if (spec.GetMergeEngine() != paimon::MergeEngine::DEDUPLICATE || spec.IgnoreDelete() ||
        spec.UseLookupMerge())
      throw std::invalid_argument("Unsupported Paimon MERGE spec");
  }
  // Check the exact tuple and ordinal binding before charging or decoding a
  // reducer. Equal values do not make two partition field IDs interchangeable.
  auto const& parts = split.Partition();
  if (parts.size() != planned.partition.size())
    throw std::invalid_argument("Paimon MERGE partition mismatch");
  for (size_t i = 0; i < parts.size(); ++i) {
    auto const& p = parts[i];
    if (p.field_id != planned.partition[i].field_id || p.value.IsNull() ||
        p.value.GetType() != paimon::FieldType::BIGINT ||
        p.value.template GetValue<int64_t>() != planned.partition[i].value)
      throw std::invalid_argument("Paimon MERGE partition mismatch");
    for (size_t j = 0; j < i; ++j)
      if (parts[j].field_id == p.field_id)
        throw std::invalid_argument("Repeated Paimon MERGE partition field");
  }
  // Preserve physical ordinals and run order separately, including [2, 0].
  merge_layout layout;
  layout.decoded_bounds = true;
  layout.names          = {fields[0].name, fields[3].name};
  if (layout.names[0].empty() || layout.names[1].empty() || layout.names[0] == layout.names[1])
    throw std::invalid_argument("Invalid Paimon MERGE column names");
  layout.files.reserve(planned.files.size());
  for (auto const& file : split.Files()) {
    auto const& f     = file.FileMeta();
    auto const& bound = planned.files[layout.files.size()];
    if (f.file_path != bound.path || f.row_count != bound.row_count ||
        f.file_size != bound.file_size || f.schema_id != bound.schema_id || f.file_size <= 0 ||
        f.schema_id != 0 || file.FileFormat() != "parquet" ||
        (f.delete_row_count && (*f.delete_row_count < 0 || *f.delete_row_count > f.row_count)) ||
        (raw && f.delete_row_count != 0))
      throw std::invalid_argument("Paimon MERGE file mismatch");
    layout.files.push_back({f.file_path, f.row_count, {}, {}, f.file_size});
  }
  if (raw) {
    // An independent keyed RAW split has no inter-file ordering contract.
    // Keep one sorted run per file and use the same bounded GPU reducer.
    auto& runs = layout.groups.emplace_back().runs;
    runs.reserve(layout.files.size());
    for (size_t i = 0; i < layout.files.size(); ++i)
      runs.push_back({i});
    validate_merge_groups(layout, max_runs);
    return layout;
  }
  size_t remaining = layout.files.size();
  layout.groups.reserve(info->sections.size());
  for (auto const& section : info->sections) {
    if (section.sorted_runs.empty() || section.sorted_runs.size() > remaining)
      throw std::invalid_argument("Invalid Paimon section");
    auto& runs = layout.groups.emplace_back().runs;
    runs.reserve(section.sorted_runs.size());
    for (auto const& run : section.sorted_runs) {
      if (run.file_indices.empty() || run.file_indices.size() > remaining)
        throw std::invalid_argument("Invalid Paimon sorted run");
      remaining -= run.file_indices.size();
      runs.push_back(run.file_indices);
    }
  }
  validate_merge_groups(layout, max_runs);
  return layout;
}
}  // namespace sirius::op::scan::paimon_parquet
