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

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace paimon_bench {
struct row {
  int64_t key;
  int64_t sequence;
  int8_t kind;
  int64_t value;
};
using rows   = std::vector<row>;
using result = std::vector<std::pair<int64_t, int64_t>>;

inline void require(bool ok, char const* reason)
{
  if (!ok) throw std::invalid_argument(reason);
}

// One complete overlap group. Each file is an independently sorted run.
// Chunks reference contiguous ranges of the same decoded table.
struct chunk {
  int32_t file;
  int32_t offset;
  int32_t count;
};
struct group {
  std::vector<int32_t> file_rows;
  std::vector<chunk> chunks;
  bool sequence_order_known = false;
};
struct limits {
  int32_t files;
  int32_t records;
};

inline std::vector<int32_t> boundaries(group const& plan, int32_t total, limits cap)
{
  require(plan.sequence_order_known, "unknown version ordering");
  require(!plan.file_rows.empty() && cap.files > 0 &&
            plan.file_rows.size() <= static_cast<size_t>(cap.files),
          "run limit");
  require(total > 0 && total <= cap.records, "row limit");
  std::vector<int32_t> slices;
  size_t next   = 0;
  int32_t start = 0;
  for (size_t file = 0; file < plan.file_rows.size(); ++file) {
    int32_t count = plan.file_rows[file];
    require(count > 0 && count <= total - start, "file length");
    int32_t consumed = 0;
    while (consumed < count) {
      require(next < plan.chunks.size(), "partial group");
      auto const c = plan.chunks[next++];
      require(c.file == static_cast<int32_t>(file) && c.offset == consumed && c.count > 0 &&
                c.count <= count - consumed,
              "chunk membership");
      consumed += c.count;
    }
    slices.push_back(start);
    start += count;
    slices.push_back(start);
  }
  require(start == total && next == plan.chunks.size(), "extra input");
  return slices;
}

struct fixture {
  group plan{{}, {}, true};
  rows data;

  void add(rows const& run, int32_t batch_size)
  {
    require(!run.empty() && batch_size > 0 &&
              run.size() <= std::numeric_limits<int32_t>::max() - data.size(),
            "fixture size");
    auto const id = static_cast<int32_t>(plan.file_rows.size());
    auto const n  = static_cast<int32_t>(run.size());
    plan.file_rows.push_back(n);
    for (int32_t offset = 0; offset < n;) {
      auto count = std::min(batch_size, n - offset);
      plan.chunks.push_back({id, offset, count});
      offset += count;
    }
    data.insert(data.end(), run.begin(), run.end());
  }
};

// Independent host oracle. Never used to build the input to a GPU algorithm.
inline result reference(fixture const& input)
{
  std::map<int64_t, row> latest;
  std::set<std::pair<int64_t, int64_t>> seen;
  auto spans = boundaries(input.plan, static_cast<int32_t>(input.data.size()), {64, 4000000});
  for (size_t i = 0; i < spans.size(); i += 2) {
    for (auto j = spans[i]; j < spans[i + 1]; ++j) {
      auto r = input.data[j];
      require(j == spans[i] || input.data[j - 1].key < r.key, "unordered run");
      require(r.kind >= 0 && r.kind <= 3, "unknown kind");
      require(r.sequence >= 0, "invalid sequence");
      require(seen.emplace(r.key, r.sequence).second, "ambiguous sequence");
      auto [it, added] = latest.emplace(r.key, r);
      if (!added && it->second.sequence < r.sequence) it->second = r;
    }
  }
  result out;
  for (auto const& [key, r] : latest)
    if (r.kind == 0 || r.kind == 2) out.emplace_back(key, r.value);
  return out;
}

inline fixture history()
{
  fixture f;
  // A newer low amount shadows the first high amount. A winning delete
  // suppresses key 2. Key 3 is reinserted after a delete.
  f.add({{1, 10, 0, 100}, {2, 11, 0, 30}, {3, 12, 0, 4}, {4, 13, 0, 19}}, 2);
  f.add({{1, 20, 2, 2}, {2, 21, 3, 30}, {3, 22, 3, 4}, {4, 23, 1, 19}}, 1);
  f.add({{1, 15, 0, 88}, {3, 35, 0, 42}}, 1);
  f.add({{3, 30, 2, 7}, {5, 31, 0, 9}}, 2);
  return f;
}

template <class F>
void rejects(char const* reason, F action)
{
  try {
    action();
  } catch (std::invalid_argument const& err) {
    require(std::string_view(err.what()) == reason, "wrong diagnostic");
    return;
  }
  throw std::runtime_error("invalid input accepted");
}
template <class Resolve>
void check_invalid(Resolve resolve)
{
  auto f = history();
  for (auto [pos, r, reason] :
       std::vector<std::tuple<int, row, char const*>>{{0, {1, 10, 4, 100}, "unknown kind"},
                                                      {8, {1, 15, -1, 88}, "unknown kind"},
                                                      {8, {1, 10, 0, 88}, "ambiguous sequence"},
                                                      {8, {1, 20, 0, 88}, "ambiguous sequence"},
                                                      {2, {2, 12, 0, 4}, "unordered run"},
                                                      {6, {1, 22, 3, 4}, "unordered run"},
                                                      {1, {2, -1, 0, 30}, "invalid sequence"}}) {
    auto bad      = f;
    bad.data[pos] = r;
    rejects(reason, [&] { resolve(bad); });
  }
}

inline fixture workload(int runs, int stride, int delete_every, bool skew)
{
  require(runs > 0 && runs <= 64 && stride > 0 && stride <= 131072, "workload dimensions");
  fixture f;
  for (int file = 0; file < runs; ++file) {
    rows r;
    int step = file == 0 ? 1 : stride;
    int end  = skew && file > 0 ? 4096 : 131072;
    for (int key = 0; key < end; key += step) {
      bool erase = file > 0 && delete_every > 0 && (key / step) % delete_every == 0;
      r.push_back({key, file, static_cast<int8_t>(erase ? 3 : 0), key * 100L + file});
    }
    f.add(r, 2048);
  }
  return f;
}
}  // namespace paimon_bench
