/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "planner/key_range_split.hpp"

#include "log/logging.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_table_scan.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>

namespace sirius::planner {

bool key_range_split::reads(std::size_t file, std::int64_t start_offset) const
{
  return std::ranges::any_of(share(), [&](auto const& f) {
    return f.first == file && std::ranges::any_of(f.second, [&](auto const& range) {
             return range.first == static_cast<std::uint64_t>(start_offset);
           });
  });
}

std::vector<std::int64_t> key_range_boundaries(std::span<key_row_group const> row_groups,
                                               std::size_t world)
{
  std::int64_t total = 0;
  for (auto const& g : row_groups) {
    total += g.rows;
  }
  std::vector<std::int64_t> boundaries;
  std::int64_t before = 0;
  std::size_t next    = 1;
  for (auto const& g : row_groups) {
    if (next >= world) { break; }
    // Range `next` starts at the first row group starting at or after its share of the rows.
    if (g.min <= g.max &&
        before * static_cast<std::int64_t>(world) >= total * static_cast<std::int64_t>(next)) {
      if (boundaries.empty() || g.min > boundaries.back()) { boundaries.push_back(g.min); }
      ++next;
    }
    before += g.rows;
  }
  // Too few row groups for a range each: the last ranges are empty.
  while (boundaries.size() + 1 < world) {
    auto const last =
      boundaries.empty() ? std::numeric_limits<std::int64_t>::max() : boundaries.back();
    boundaries.push_back(last == std::numeric_limits<std::int64_t>::max() ? last : last + 1);
  }
  return boundaries;
}

key_range worker_key_range(std::span<std::int64_t const> boundaries, std::size_t worker)
{
  key_range r;
  if (worker > 0) { r.lo = boundaries[worker - 1]; }
  if (worker < boundaries.size()) { r.hi = boundaries[worker]; }
  r.nulls = worker == 0;
  return r;
}

bool overlaps(key_row_group const& rg, key_range const& range)
{
  if (range.nulls && rg.may_have_nulls) { return true; }
  if (rg.min > rg.max) { return false; }
  if (range.lo && rg.max < *range.lo) { return false; }
  if (range.hi && rg.min >= *range.hi) { return false; }
  return true;
}

std::vector<std::shared_ptr<key_range_split const>> plan_key_range_splits(
  op::sirius_physical_operator& root,
  std::size_t worker,
  std::size_t world,
  scan_sources const& sources)
{
  std::vector<std::shared_ptr<key_range_split const>> out;
  if (world < 2) { return out; }
  auto keys = scan_keys(root);

  // Each class's members that a split could serve.
  struct key_class {
    std::size_t first;  ///< Its first column's index, which orders classes alike on every worker.
    std::vector<key_column> members;
    std::int64_t largest_rows = 0;
    /// The member the boundaries come from: the clustered one of the most rows, of at least a row
    /// group per worker so that every range gets one.
    std::optional<std::size_t> source;
  };
  auto const row_groups = [](key_column const& m) {
    std::size_t n = 0;
    for (auto const& file : m.row_groups) {
      n += file.size();
    }
    return n;
  };
  std::vector<key_class> classes;
  std::map<std::size_t, std::size_t> class_of_root;
  for (std::size_t i = 0; i < keys.columns.size(); ++i) {
    auto const r     = keys.find(i);
    auto [it, fresh] = class_of_root.try_emplace(r, classes.size());
    if (fresh) { classes.push_back({i}); }
    auto& k = classes[it->second];
    auto m  = describe_key_column(keys.columns[i], sources);
    if (!m) { continue; }
    k.largest_rows = std::max(k.largest_rows, m->rows);
    if (m->clustered && row_groups(*m) >= world &&
        (!k.source || m->rows > k.members[*k.source].rows)) {
      k.source = k.members.size();
    }
    k.members.push_back(std::move(*m));
  }
  // Keys of the most rows first: a scan of several keys is split on the largest one.
  std::vector<std::size_t> order(classes.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
    return classes[a].largest_rows > classes[b].largest_rows;
  });
  std::uint32_t next_id = 1;
  for (auto const c : order) {
    auto& k = classes[c];
    if (!k.source) { continue; }
    std::vector<key_row_group> table;
    for (auto const& file : k.members[*k.source].row_groups) {
      table.insert(table.end(), file.begin(), file.end());
    }
    auto const boundaries = key_range_boundaries(by_min_key(std::move(table)), world);
    auto const id         = next_id++;
    for (auto const& m : k.members) {
      if (!m.clustered || m.column.scan->key_range) { continue; }
      auto split           = std::make_shared<key_range_split>();
      split->id            = id;
      split->column        = m.name;
      split->output_column = m.column.column;
      split->boundaries    = boundaries;
      split->worker        = worker;
      split->shares.resize(world);
      for (std::size_t w = 0; w < world; ++w) {
        auto const range = worker_key_range(boundaries, w);
        auto& share      = split->shares[w];
        for (std::size_t f = 0; f < m.row_groups.size(); ++f) {
          std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
          for (auto const& g : m.row_groups[f]) {
            if (overlaps(g, range)) {
              ranges.emplace_back(static_cast<std::uint64_t>(g.start_offset), 1);
            }
          }
          if (!ranges.empty()) { share.emplace_back(f, std::move(ranges)); }
        }
        // A worker with no row group reads the first file's magic bytes, which hold none.
        if (share.empty()) { share.push_back({0, {{0, 1}}}); }
      }
      std::size_t read = 0;
      for (auto const& [file, ranges] : split->share()) {
        read += ranges.size();
      }
      SIRIUS_LOG_INFO(
        "distributed scan: {} split on key range {} of {} by {} ({} of {} row groups)",
        m.files.front(),
        worker,
        world,
        m.name,
        read,
        row_groups(m));
      m.column.scan->key_range = split;
      out.push_back(std::move(split));
    }
  }
  return out;
}

}  // namespace sirius::planner
