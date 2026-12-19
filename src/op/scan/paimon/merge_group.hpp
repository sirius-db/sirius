// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace sirius::op::scan::paimon_parquet {
// One snapshot-bound split in descriptor file order. The caller must establish
// the schema, version rule and completeness of the file inventory with the SDK.
// A run lists file ordinals in key order, never in version precedence order.
struct merge_file {
  std::string path;
  int64_t row_count;
  std::optional<int64_t> min_key, max_key;
};
struct merge_group {
  std::vector<std::vector<std::size_t>> runs;
};
// Physical payload types in projection order. Decimal scale is the cuDF
// exponent (e.g. -2 for cents). Every payload column may contain nulls.
struct merge_field {
  enum kind : uint8_t { bigint, decimal64, date } type;
  int32_t scale{};
};
struct merge_layout {
  std::vector<merge_file> files;
  std::vector<merge_group> groups;
  std::vector<merge_field> payload{{merge_field::bigint}};
};

// Validate the partition independently of which eligible version wins.
inline void validate_merge_groups(merge_layout const& plan, std::size_t max_runs)
{
  auto const& files = plan.files;
  if (plan.groups.empty() || plan.groups.size() > files.size())
    throw std::invalid_argument("Missing Paimon merge group");

  int64_t remaining = std::numeric_limits<int32_t>::max();
  std::unordered_set<std::string_view> paths;
  for (auto const& f : files) {
    if (f.path.empty() || !paths.insert(f.path).second || f.row_count <= 0 || !f.min_key ||
        !f.max_key || *f.min_key > *f.max_key)
      throw std::invalid_argument("Invalid Paimon merge file");
    // Strict keys must fit the inclusive interval, including at signed extrema.
    auto span = uint64_t(*f.max_key) - uint64_t(*f.min_key);
    if ((f.row_count == 1 && span != 0) || span < uint64_t(f.row_count - 1))
      throw std::invalid_argument("Impossible Paimon key bounds");
    if (f.row_count > remaining) throw std::length_error("Paimon merge row limit");
    remaining -= f.row_count;
  }

  std::vector<bool> seen(files.size());
  std::optional<int64_t> previous_group_end;
  for (auto const& group : plan.groups) {
    if (group.runs.empty()) throw std::invalid_argument("Empty Paimon merge group");
    if (group.runs.size() > max_runs) throw std::length_error("Paimon merge run limit");
    auto lo = std::numeric_limits<int64_t>::max();
    auto hi = std::numeric_limits<int64_t>::min();
    for (auto const& run : group.runs) {
      if (run.empty()) throw std::invalid_argument("Empty Paimon run");
      std::optional<int64_t> previous;
      for (auto i : run) {
        if (i >= files.size()) throw std::invalid_argument("Invalid Paimon file ordinal");
        if (seen[i]) throw std::invalid_argument("Repeated Paimon merge input");
        seen[i]       = true;
        auto const& f = files[i];
        if (previous && *f.min_key <= *previous)
          throw std::invalid_argument("Unordered Paimon files");
        previous = f.max_key;
        lo       = std::min(lo, *f.min_key);
        hi       = std::max(hi, *f.max_key);
      }
    }
    // Outputs are concatenated in descriptor order. Sorting the bounds here
    // would conceal a reversed group and produce an unordered result.
    if (previous_group_end && lo <= *previous_group_end)
      throw std::invalid_argument("Overlapping or reversed Paimon groups");
    previous_group_end = hi;
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end())
    throw std::invalid_argument("Missing Paimon merge input");
}

// Preflight each complete group before decoding. Budget for the merge input
// and output overlapping inside cuDF, and for either winners or index pairs.
// This estimate cannot bound library scratch. The caller must cap allocations
// through the supplied resource and reserve retained input and delivery separately.
inline uint64_t deduplicate_workspace(merge_layout const& plan, std::size_t max_runs)
{
  validate_merge_groups(plan, max_runs);
  if (plan.payload.empty() || plan.payload.size() > std::numeric_limits<int32_t>::max() - 3)
    throw std::invalid_argument("Invalid Paimon payload width");
  uint64_t wide_fields = 1, dates = 0;  // Key, followed by visible payloads.
  for (auto field : plan.payload) {
    if (field.type == merge_field::decimal64 && field.scale >= -18 && field.scale <= 0)
      ++wide_fields;
    else if (field.type == merge_field::bigint && !field.scale)
      ++wide_fields;
    else if (field.type == merge_field::date && !field.scale)
      ++dates;
    else
      throw std::invalid_argument("Invalid Paimon payload type");
  }
  auto round     = [](uint64_t n) { return (n + 255) / 256 * 256; };
  uint64_t bytes = 8 * 256;  // Scalar data and validity buffers.
  for (auto const& group : plan.groups) {
    uint64_t n = 0;
    for (auto const& run : group.runs)
      for (auto i : run)
        n += plan.files[i].row_count;
    auto mask = round((n + 7) / 8);
    auto wide = round(8 * n) + mask;
    auto kind = round(n) + mask;
    // Check multiplication as well as addition, even for hostile schema sizes.
    auto available = std::numeric_limits<uint64_t>::max() - bytes;
    if (wide_fields + dates + 2 > available / 4 / wide)
      throw std::length_error("Paimon merge workspace overflow");
    auto visible = wide_fields * wide + dates * (round(4 * n) + mask);
    auto winners = visible + kind;
    auto full    = winners + wide;
    // A single run can also contain many independently decoded chunks.
    bytes += 2 * full + std::max(winners, 2 * round(8 * n));
  }
  return bytes;
}
}  // namespace sirius::op::scan::paimon_parquet
