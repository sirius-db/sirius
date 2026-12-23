// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/merge_group.hpp"

#include <arrow/c/abi.h>
#include <paimon/table/source/split_read_descriptor.h>

#include <charconv>
#include <cstring>
#include <string_view>

namespace sirius::op::scan::paimon_parquet {
namespace merge_detail {
inline int32_t arrow_field_id(char const* metadata)
{
  if (!metadata) throw std::invalid_argument("Missing Paimon primary key field ID");
  auto read_len = [&] {
    int32_t n = 0;
    std::memcpy(&n, metadata, sizeof(n));
    metadata += sizeof(n);
    if (n < 0) throw std::invalid_argument("Invalid Paimon Arrow metadata length");
    return n;
  };
  auto read_str = [&] {
    auto const n = read_len();
    std::string_view text(metadata, static_cast<std::size_t>(n));
    metadata += n;
    return text;
  };
  int32_t id = -1;
  for (auto pairs = read_len(); pairs > 0; --pairs) {
    auto const key   = read_str();
    auto const value = read_str();
    if (key != "paimon.id") continue;
    if (id >= 0) throw std::invalid_argument("Duplicate Paimon primary key field ID");
    auto const* end  = value.data() + value.size();
    auto const parse = std::from_chars(value.data(), end, id);
    if (parse.ec != std::errc{} || parse.ptr != end || id < 0)
      throw std::invalid_argument("Invalid Paimon primary key field ID");
  }
  if (id < 0) throw std::invalid_argument("Missing Paimon primary key field ID");
  return id;
}

inline void validate_merge_spec(auto const& spec, std::string_view key_name)
{
  if (spec.GetMergeEngine() != paimon::MergeEngine::DEDUPLICATE || spec.IgnoreDelete() ||
      spec.UseLookupMerge() || spec.HasDeletionVector())
    throw std::invalid_argument("Unsupported Paimon MERGE spec");
  struct schema_guard {
    ArrowSchema* root;
    ~schema_guard()
    {
      if (root && root->release) root->release(root);
    }
  };
  auto open_struct = [](auto result) {
    if (!result.ok()) throw std::invalid_argument("Missing Paimon MERGE schema");
    auto root = std::move(result).value();
    if (!root || !root->release) throw std::invalid_argument("Missing Paimon MERGE Arrow schema");
    return root;
  };
  auto check_struct = [](ArrowSchema const& root) {
    if (!root.format || std::string_view(root.format) != "+s" || root.dictionary ||
        root.n_children < 0 || (root.n_children && !root.children))
      throw std::invalid_argument("Invalid Paimon MERGE Arrow struct");
  };
  {
    auto seq = open_struct(spec.GetSequenceFieldSchema());
    schema_guard release{seq.get()};
    check_struct(*seq);
    if (seq->n_children != 0)
      throw std::invalid_argument("Unsupported Paimon user-defined sequence field");
  }
  {
    auto pk = open_struct(spec.GetPrimaryKeySchema());
    schema_guard release{pk.get()};
    check_struct(*pk);
    if (pk->n_children != 1)
      throw std::invalid_argument("Unsupported Paimon composite primary key");
    auto const* f = pk->children[0];
    if (!f || !f->release || !f->format || !f->name || !*f->name || f->dictionary ||
        f->n_children || (f->flags & ARROW_FLAG_NULLABLE) || std::string_view(f->format) != "l" ||
        std::string_view(f->name) != key_name || arrow_field_id(f->metadata) != 0)
      throw std::invalid_argument("Unsupported Paimon primary key schema");
  }
}
}  // namespace merge_detail

inline merge_layout make_merge_layout(auto const& split, size_t max_runs, auto const& planned)
{
  // The planner has already required ReadRowSelection() == ALL for every
  // file. Repeating it here could reopen external indexes and deletion files.
  // delete_row_count below describes in-file retractions only.
  auto const& fields = planned.projection();
  auto info          = split.GetMergeReadInfo();
  using route        = paimon::SplitReadDescriptor::ReadType;
  auto raw           = split.GetReadType() == route::RAW_FILE;
  if ((raw ? info != nullptr : split.GetReadType() != route::MERGE_FILE || !info) ||
      split.Files().size() != planned.files.size() || fields.size() != 4 ||
      (info && (info->sections.empty() || info->sections.size() > planned.files.size())))
    throw std::invalid_argument("Invalid Paimon MERGE split");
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
  if (info) merge_detail::validate_merge_spec(info->merge_spec, layout.names[0]);
  layout.files.reserve(planned.files.size());
  for (auto const& file : split.Files()) {
    auto const& f     = file.FileMeta();
    auto const& bound = planned.files[layout.files.size()];
    if (f.file_path != bound.path || f.row_count != bound.row_count ||
        f.file_size != bound.file_size || f.schema_id != bound.schema_id ||
        file.FileFormat() != "parquet" || (raw && f.delete_row_count != 0))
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
    if (section.sorted_runs.size() > max_runs) throw std::length_error("Paimon merge run limit");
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
