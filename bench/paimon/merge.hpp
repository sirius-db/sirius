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
#include "fixture.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/merge.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>

#include <stop_token>

namespace paimon_bench {
enum class method { narrow, full, sort };

// The caller retains the entire decoded group until gather finishes. File
// boundaries are independent of the chunk boundaries within each file.
inline std::unique_ptr<cudf::table> resolve(cudf::table_view input,
                                            group const& plan,
                                            method algorithm,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr,
                                            std::stop_token stop = {})
{
  using op        = cudf::binary_operator;
  using cv        = cudf::column_view;
  using tv        = cudf::table_view;
  auto checkpoint = [&] {
    if (stop.stop_requested()) throw std::runtime_error("merge stopped");
  };
  checkpoint();
  auto spans = boundaries(plan, input.num_rows(), {64, 4000000});
  require(input.num_columns() == 4, "projection");
  for (int i = 0; i < 4; ++i) {
    auto col = input.column(i);
    require(
      col.type().id() == (i == 2 ? cudf::type_id::INT8 : cudf::type_id::INT64) && !col.has_nulls(),
      "type or null");
  }
  cudf::memory_resources resources{mr, mr};
  auto pred = [&](cv lhs, auto const& rhs, op operation) {
    return cudf::binary_operation(
      lhs, rhs, operation, cudf::data_type{cudf::type_id::BOOL8}, stream, resources);
  };
  auto adjacent = [&](cv c, op operation) {
    auto slices = cudf::slice(c, {0, c.size() - 1, 1, c.size()}, stream);
    return pred(slices[0], slices[1], operation);
  };
  cudf::numeric_scalar<bool> yes(true, true, stream, mr);
  auto any = [&](cv c) { return cudf::contains(c, yes, stream); };
  cudf::numeric_scalar<int8_t> first(0, true, stream, mr), last(3, true, stream, mr);
  cudf::numeric_scalar<int64_t> zero(0, true, stream, mr);
  require(!any(pred(input.column(2), first, op::LESS)->view()) &&
            !any(pred(input.column(2), last, op::GREATER)->view()),
          "unknown kind");
  require(!any(pred(input.column(1), zero, op::LESS)->view()), "invalid sequence");

  // Strictly increasing keys within a file make every input sorted by the
  // two-column comparator, even if its sequence numbers are not monotonic.
  auto work = input;
  std::unique_ptr<cudf::column> indices;
  if (algorithm == method::narrow) {
    cudf::numeric_scalar<int32_t> start(0, true, stream, mr);
    indices = cudf::sequence(input.num_rows(), start, stream, resources);
    work    = tv{{input.column(0), input.column(1), input.column(2), indices->view()}};
  }
  auto runs = cudf::slice(work, spans, stream);
  for (auto const& run : runs) {
    if (run.num_rows() > 1)
      require(!any(adjacent(run.column(0), op::GREATER_EQUAL)->view()), "unordered run");
  }
  checkpoint();
  std::vector<cudf::order> order{cudf::order::ASCENDING, cudf::order::DESCENDING};
  auto merged =
    algorithm == method::sort
      ? cudf::sort_by_key(work, tv{{work.column(0), work.column(1)}}, order, {}, stream, resources)
      : cudf::merge(runs, {0, 1}, order, {}, stream, resources);
  indices.reset();
  checkpoint();
  auto t = merged->view();
  require(t.num_rows() == input.num_rows(), "lost versions");
  if (t.num_rows() > 1) {
    auto keys     = adjacent(t.column(0), op::EQUAL);
    auto versions = adjacent(t.column(1), op::EQUAL);
    require(!any(pred(keys->view(), versions->view(), op::LOGICAL_AND)->view()),
            "ambiguous sequence");
  }
  // Even a losing version can tie. Check before collapsing a key, then
  // remove retractions only after the version with greatest sequence wins.
  auto winners = cudf::unique(tv{{t.column(0), t.column(2), t.column(3)}},
                              {0},
                              cudf::duplicate_keep_option::KEEP_FIRST,
                              cudf::null_equality::EQUAL,
                              stream,
                              resources);
  merged.reset();
  checkpoint();
  auto w = winners->view();
  cudf::numeric_scalar<int8_t> after(2, true, stream, mr);
  auto inserted = pred(w.column(1), first, op::EQUAL);
  auto updated  = pred(w.column(1), after, op::EQUAL);
  auto visible  = pred(inserted->view(), updated->view(), op::LOGICAL_OR);
  if (algorithm != method::narrow)
    return cudf::apply_retention_mask(
      tv{{w.column(0), w.column(2)}}, visible->view(), stream, resources);
  auto selected = cudf::apply_retention_mask(tv{{w.column(2)}}, visible->view(), stream, resources);
  checkpoint();
  return cudf::gather(tv{{input.column(0), input.column(3)}},
                      selected->view().column(0),
                      cudf::out_of_bounds_policy::DONT_CHECK,
                      stream,
                      resources);
}
}  // namespace paimon_bench
