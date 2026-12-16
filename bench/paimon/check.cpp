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

#include "fixture.hpp"

#include <iostream>
using namespace paimon_bench;
int main()
{
  auto f = history();
  result const expected{{1, 2}, {3, 42}, {5, 9}};
  require(reference(f) == expected, "winners");
  auto filtered = expected;
  std::erase_if(filtered, [](auto p) { return p.second <= 5; });
  require(filtered == result{{3, 42}, {5, 9}}, "residual");
  // Physically dropping low amounts would drop the update to 2 and
  // incorrectly expose the earlier value 88.
  fixture early;
  size_t start = 0;
  for (auto count : f.plan.file_rows) {
    rows run(f.data.begin() + start, f.data.begin() + start + count);
    std::erase_if(run, [](row r) { return r.value <= 5; });
    if (!run.empty()) early.add(run, 1);
    start += count;
  }
  require(reference(early) == result{{1, 88}, {3, 42}, {5, 9}}, "stale predicate control");
  auto plan = f.plan;
  require(boundaries(plan, 12, {4, 12}) == std::vector<int32_t>{0, 4, 4, 8, 8, 10, 10, 12},
          "exact budget");
  rejects("run limit", [&] { boundaries(plan, 12, {3, 12}); });
  rejects("row limit", [&] { boundaries(plan, 12, {4, 11}); });
  plan.sequence_order_known = false;
  rejects("unknown version ordering", [&] { boundaries(plan, 12, {4, 12}); });
  plan = f.plan;
  plan.chunks.pop_back();
  rejects("partial group", [&] { boundaries(plan, 12, {4, 12}); });
  plan                  = f.plan;
  plan.chunks[1].offset = 0;
  rejects("chunk membership", [&] { boundaries(plan, 12, {4, 12}); });
  check_invalid([](fixture const& bad) { reference(bad); });
  fixture all_deleted;
  all_deleted.add({{7, 5, 3, 12}}, 1);
  require(reference(all_deleted).empty(), "all deleted");
  for (auto skew : {false, true}) {
    auto many = workload(16, 1, 4, skew);
    auto got  = reference(many);
    require(got.size() == 131072 - (skew ? 4096 : 131072) / 4, "skew");
    require(got.front() == result::value_type{1, 115}, "newest");
  }
  std::cout << "PASS host history, boundaries, refusals and skew\n";
}
