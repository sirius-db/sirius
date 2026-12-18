// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace sirius::op::scan::paimon_parquet {

// One already admitted, independent append split. No sorted runs or deletion vectors.
// Put the requested fields (including filters) in output order first. For
// name binding, append every remaining field so even a narrow read checks
// the entire unchanged schema. Only the requested prefix is decoded.
struct field {
  int32_t id;
  std::string name;
  // Zero precision denotes BIGINT. Decimals have precision 10 to 18.
  int32_t precision;
  int32_t scale;
  bool nullable;
  bool operator==(field const&) const = default;
};
struct file {
  std::string path;
  int64_t file_size, row_count, schema_id;
};
struct append_split {
  enum class eligibility { unknown, independent_append };
  int64_t snapshot_id, schema_id;
  std::size_t split_index;
  std::vector<field> fields;
  std::vector<file> files;
  enum class mapping { field_ids, same_schema_names };
  eligibility admission{eligibility::unknown};
  // Name binding requires the planner to prove the same schema, with no rename.
  mapping binding{mapping::field_ids};
  std::optional<std::size_t> projection_count{};

  std::span<field const> projection() const
  {
    auto n = projection_count.value_or(fields.size());
    if (!n || n > fields.size()) throw std::invalid_argument("Invalid Paimon projection");
    return std::span<field const>{fields}.first(n);
  }
};

struct group_limits {
  std::size_t files;
  uint64_t compressed_bytes, host_bytes, device_bytes;
  // Reserved separately from compressed inputs and output buffers.
  uint64_t footer_bytes_per_file, workspace_bytes;
};

struct group_size {
  std::size_t files{};
  uint64_t rows{}, compressed_bytes{}, host_bytes{}, device_bytes{};
};

inline void validate(append_split const& split, std::unordered_set<std::string_view>& paths)
{
  if (split.admission != append_split::eligibility::independent_append || split.snapshot_id <= 0 ||
      split.schema_id < 0 || split.files.empty() ||
      (split.binding != append_split::mapping::field_ids &&
       split.binding != append_split::mapping::same_schema_names))
    throw std::invalid_argument("Incomplete Paimon append split");
  (void)split.projection();
  std::unordered_set<int32_t> ids;
  std::unordered_set<std::string_view> names;
  for (auto const& f : split.fields) {
    if (f.id < 0 || !ids.insert(f.id).second || f.name.empty() ||
        f.name.find('.') != std::string::npos || !names.insert(f.name).second ||
        (f.precision != 0 && (f.precision < 10 || f.precision > 18)) || f.scale < 0 ||
        f.scale > f.precision)
      throw std::invalid_argument("Unsupported Paimon field mapping");
  }
  for (auto const& f : split.files) {
    if (f.schema_id != split.schema_id || f.row_count <= 0 || f.file_size < 12 ||
        !f.path.starts_with('/') || f.path.find('\0') != std::string::npos ||
        !paths.insert(f.path).second)
      throw std::invalid_argument("Unsupported Paimon append file");
  }
}

inline void validate(append_split const& split)
{
  std::unordered_set<std::string_view> paths;
  validate(split, paths);
}

// One input has one snapshot and one projection. Each physical file is
// decoded whole, so it cannot also belong to a second split of this input.
inline void validate_input(std::span<std::shared_ptr<append_split const> const> splits)
{
  if (splits.empty() || !splits.front()) throw std::invalid_argument("Missing Paimon input");
  auto const& first = *splits.front();
  std::unordered_set<size_t> indices;
  std::unordered_set<std::string_view> paths;
  for (auto const& split : splits) {
    if (!split || !indices.insert(split->split_index).second ||
        split->snapshot_id != first.snapshot_id || split->schema_id != first.schema_id ||
        split->binding != first.binding || split->fields != first.fields ||
        split->projection().size() != first.projection().size())
      throw std::invalid_argument("Inconsistent Paimon append input");
    validate(*split, paths);
  }
}

// Pick a prefix of the remaining files from this split only. The full file is
// an upper bound on the selected compressed ranges. Round data and masks per
// column for device allocation. These are reservations, not peak measurements.
inline group_size next_group(std::span<file const> files, std::size_t columns, group_limits limits)
{
  if (!columns || !limits.workspace_bytes || !limits.footer_bytes_per_file)
    throw std::invalid_argument("Missing Paimon decode limits");
  group_size g{};
  for (auto const& f : files) {
    if (f.row_count <= 0 || f.file_size <= 0)
      throw std::invalid_argument("Invalid file dimensions");
    if (g.files >= limits.files ||
        uint64_t(f.row_count) > std::numeric_limits<int32_t>::max() - g.rows ||
        uint64_t(f.file_size) > limits.compressed_bytes - g.compressed_bytes)
      break;
    auto rows       = g.rows + f.row_count;
    auto bytes      = g.compressed_bytes + f.file_size;
    auto round      = [](uint64_t n) { return ((n + 255) / 256) * 256; };
    auto per_column = round(rows * 8) + round((rows + 7) / 8);
    if (bytes > limits.host_bytes ||
        g.files + 1 > (limits.host_bytes - bytes) / limits.footer_bytes_per_file ||
        bytes > limits.device_bytes || limits.workspace_bytes > limits.device_bytes - bytes ||
        columns > (limits.device_bytes - bytes - limits.workspace_bytes) / per_column)
      break;
    g = {g.files + 1,
         rows,
         bytes,
         bytes + (g.files + 1) * limits.footer_bytes_per_file,
         bytes + limits.workspace_bytes + columns * per_column};
  }
  if (!g.files && !files.empty()) throw std::length_error("Paimon file exceeds decode budget");
  return g;
}

// Reject deterministic file-size and row-count failures before admitting
// any work. This does not reserve capacity or advance the live cursor.
inline void validate_input(std::span<std::shared_ptr<append_split const> const> splits,
                           group_limits limits)
{
  validate_input(splits);
  for (auto const& split : splits) {
    auto remaining = std::span<file const>{split->files};
    while (!remaining.empty()) {
      auto const group = next_group(remaining, split->projection().size(), limits);
      remaining        = remaining.subspan(group.files);
    }
  }
}
}  // namespace sirius::op::scan::paimon_parquet
