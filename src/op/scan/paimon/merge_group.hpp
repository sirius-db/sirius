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
struct merge_layout {
  std::vector<merge_file> files;
  std::vector<merge_group> groups;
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
        if (i >= files.size() || seen[i])
          throw std::invalid_argument("Invalid Paimon run membership");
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

// Additional device columns beyond the retained decoder grant. Preflight
// before scheduling. The caller must also bound cuDF scratch via its resource.
inline uint64_t deduplicate_workspace(merge_layout const& plan, std::size_t max_runs)
{
  validate_merge_groups(plan, max_runs);
  uint64_t bytes = 4 * 2 * 256;  // Four scalars and their validity flags.
  auto round     = [](uint64_t n) { return (n + 255) / 256 * 256; };
  for (auto const& group : plan.groups) {
    uint64_t n = 0;
    // Each run can be fragmented even within one file. Charge joined
    // columns per run, since each allocation rounds independently.
    uint64_t joined = 0;
    for (auto const& run : group.runs) {
      uint64_t rows = 0;
      for (auto i : run)
        rows += plan.files[i].row_count;
      n += rows;
      joined += 3 * round(rows * 8) + round(rows) + 4 * round((rows + 7) / 8);
    }
    auto validity = round((n + 7) / 8);
    auto wide     = round(n * 8) + validity;
    auto narrow   = round(n) + validity;
    auto merged   = group.runs.size() > 1 ? 3 * wide + narrow : 0;
    auto select   = joined + merged + 2 * wide + narrow;
    // Joined and merged data retire before the three predicates and gather.
    // Summing across disjoint groups also covers all outputs and their concat.
    bytes += std::max(select, 4 * wide + 4 * narrow);
  }
  return bytes;
}
}  // namespace sirius::op::scan::paimon_parquet
