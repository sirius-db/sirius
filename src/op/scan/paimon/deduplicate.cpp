// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/deduplicate.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/merge.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/version_config.hpp>

#include <stdexcept>
#include <system_error>

namespace sirius::op::scan::paimon_parquet {
namespace {
void require(bool ok, char const* reason)
{
  if (!ok) throw std::runtime_error(reason);
}
}  // namespace

std::unique_ptr<cudf::table> deduplicate(merge_layout const& plan,
                                         std::vector<decoded_merge_file> const& files,
                                         std::size_t max_runs,
                                         uint64_t workspace_bytes,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr,
                                         scan_manager::preparation_stop_token stop,
                                         merge_stats* stats)
{
  using op   = cudf::binary_operator;
  using cv   = cudf::column_view;
  using tv   = cudf::table_view;
  auto check = [&] {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  };
  check();
  if (deduplicate_workspace(plan, max_runs) > workspace_bytes)
    throw std::length_error("Paimon MERGE workspace limit");
  require(files.size() == plan.files.size(), "Paimon MERGE file count");
#if CUDF_VERSION_LT(26, 12, 0)
  auto resources = mr;
#else
  cudf::memory_resources resources{mr, mr};
#endif
  auto pred = [&](cv lhs, auto const& rhs, op operation) {
    return cudf::binary_operation(
      lhs, rhs, operation, cudf::data_type{cudf::type_id::BOOL8}, stream, resources);
  };
  auto adjacent = [&](cv c, op operation) {
    auto slices = cudf::slice(c, {0, c.size() - 1, 1, c.size()}, stream);
    return pred(slices[0], slices[1], operation);
  };
  cudf::numeric_scalar<bool> yes(true, true, stream, mr);
  auto any    = [&](cv c) { return cudf::contains(c, yes, stream); };
  auto key_at = [&](tv batch, cudf::size_type row) {
    auto key = cudf::get_element(batch.column(0), row, stream, resources);
    return static_cast<cudf::numeric_scalar<int64_t> const&>(*key).value(stream);
  };
  cudf::numeric_scalar<int8_t> first(0, true, stream, mr), last(3, true, stream, mr);
  merge_stats completed;
  std::vector<std::unique_ptr<cudf::table>> outputs;
  for (auto const& group : plan.groups) {
    std::vector<std::unique_ptr<cudf::table>> joined;
    std::vector<tv> runs;
    int64_t rows = 0;
    for (auto const& run : group.runs) {
      std::vector<tv> chunks;
      for (auto index : run) {
        check();
        auto const& input = plan.files[index];
        require(files[index].path == input.path, "Paimon MERGE file identity");
        auto const& file = files[index].batches;
        auto remaining   = input.row_count;
        for (auto batch : file) {
          check();
          require(batch.num_columns() == 4 && batch.num_rows() > 0 && batch.num_rows() <= remaining,
                  "Paimon MERGE batch shape");
          for (int i = 0; i < 4; ++i) {
            auto col = batch.column(i);
            require(col.type().id() == (i == 2 ? cudf::type_id::INT8 : cudf::type_id::INT64) &&
                      (i == 3 || !col.has_nulls()),
                    "Paimon MERGE type or null");
          }
          remaining -= batch.num_rows();
          chunks.push_back(batch);
        }
        require(remaining == 0, "Paimon MERGE incomplete file");
        require(key_at(file.front(), 0) == *input.min_key &&
                  key_at(file.back(), file.back().num_rows() - 1) == *input.max_key,
                "Paimon MERGE key bounds");
      }
      // Keep file and batch order. Concatenate only fragmented runs, checking
      // the boundary pairs too. Sorting a broken run would hide corruption.
      if (chunks.size() > 1) {
        joined.push_back(cudf::concatenate(chunks, stream, resources));
        runs.push_back(joined.back()->view());
      } else {
        runs.push_back(chunks.front());
      }
      auto r = runs.back();
      rows += r.num_rows();
      if (r.num_rows() > 1)
        require(!any(adjacent(r.column(0), op::GREATER_EQUAL)->view()),
                "Paimon MERGE unordered run");
      require(!any(pred(r.column(2), first, op::LESS)->view()) &&
                !any(pred(r.column(2), last, op::GREATER)->view()),
              "Paimon MERGE unknown kind");
    }
    check();
    // Each run is strictly increasing in key, hence also sorted by (key,
    // sequence DESC). No negation of the signed minimum and no run precedence.
    std::unique_ptr<cudf::table> merged;
    if (runs.size() > 1) {
      merged = cudf::merge(
        runs, {0, 1}, {cudf::order::ASCENDING, cudf::order::DESCENDING}, {}, stream, resources);
    }
    check();
    auto t = merged ? merged->view() : runs.front();
    require(t.num_rows() == rows, "Paimon MERGE lost versions");
    if (merged && rows > 1) {
      auto keys     = adjacent(t.column(0), op::EQUAL);
      auto versions = adjacent(t.column(1), op::EQUAL);
      require(!any(pred(keys->view(), versions->view(), op::LOGICAL_AND)->view()),
              "Paimon MERGE ambiguous sequence");
    }
    check();
    // Detect ties even among losers before collapsing a key. Suppress a
    // winning retraction only after the other versions have been discarded.
    auto winners = cudf::unique(tv{{t.column(0), t.column(2), t.column(3)}},
                                {0},
                                cudf::duplicate_keep_option::KEEP_FIRST,
                                cudf::null_equality::EQUAL,
                                stream,
                                resources);
    merged.reset();
    joined.clear();
    check();
    auto w = winners->view();
    cudf::numeric_scalar<int8_t> after(2, true, stream, mr);
    auto inserted = pred(w.column(1), first, op::EQUAL);
    auto updated  = pred(w.column(1), after, op::EQUAL);
    auto visible  = pred(inserted->view(), updated->view(), op::LOGICAL_OR);
    outputs.push_back(cudf::apply_retention_mask(
      tv{{w.column(0), w.column(2)}}, visible->view(), stream, resources));
    check();
    completed.runs += runs.size();
  }
  std::unique_ptr<cudf::table> result;
  if (outputs.size() == 1) {
    result = std::move(outputs.front());
  } else {
    std::vector<tv> views;
    for (auto const& output : outputs)
      views.push_back(output->view());
    result = cudf::concatenate(views, stream, resources);
  }
  check();
  if (stats) *stats = completed;
  return result;
}
}  // namespace sirius::op::scan::paimon_parquet
