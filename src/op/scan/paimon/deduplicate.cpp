// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/deduplicate.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/merge.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>

#include <stdexcept>
#include <system_error>

namespace sirius::op::scan::paimon_parquet {
namespace {
void require(bool ok, char const* reason)
{
  if (!ok) throw std::runtime_error(reason);
}
}  // namespace

std::vector<std::unique_ptr<cudf::table>> deduplicate_groups(
  merge_layout const& plan,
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
  cudf::memory_resources resources{mr, mr};
  auto pred = [&](cv lhs, auto const& rhs, op operation) {
    return cudf::binary_operation(
      lhs, rhs, operation, cudf::data_type{cudf::type_id::BOOL8}, stream, resources);
  };
  auto adjacent = [&](cv c, op operation) {
    auto slices = cudf::slice(c, {0, c.size() - 1, 1, c.size()}, stream);
    return pred(slices[0], slices[1], operation);
  };
  auto any_agg = cudf::make_any_aggregation<cudf::reduce_aggregation>();
  auto any     = [&](cv c) {
    auto flag = cudf::reduce(c, *any_agg, cudf::data_type{cudf::type_id::BOOL8}, stream, resources);
    return static_cast<cudf::numeric_scalar<bool> const&>(*flag).value(stream);
  };
  using id = cudf::type_id;
  std::vector<cudf::data_type> types{
    cudf::data_type{id::INT64}, cudf::data_type{id::INT64}, cudf::data_type{id::INT8}};
  for (auto field : plan.payload) {
    if (field.type == merge_field::decimal64)
      types.emplace_back(id::DECIMAL64, field.scale);
    else
      types.emplace_back(field.type == merge_field::date ? id::TIMESTAMP_DAYS : id::INT64);
  }
  auto key_at = [&](tv batch, cudf::size_type row) {
    auto key = cudf::get_element(batch.column(0), row, stream, resources);
    return static_cast<cudf::numeric_scalar<int64_t> const&>(*key).value(stream);
  };
  cudf::numeric_scalar<int8_t> insert_kind(0, true, stream, resources),
    max_kind(3, true, stream, resources), update_after_kind(2, true, stream, resources);
  merge_stats completed;
  std::vector<std::unique_ptr<cudf::table>> outputs;
  for (auto const& group : plan.groups) {
    std::vector<tv> chunks;
    int64_t rows = 0;
    for (auto const& run : group.runs) {
      std::optional<int64_t> previous;
      for (auto index : run) {
        check();
        auto const& input = plan.files[index];
        require(files[index].path == input.path, "Paimon MERGE file identity");
        auto const& file = files[index].batches;
        auto remaining   = input.row_count;
        for (auto batch : file) {
          check();
          require(static_cast<size_t>(batch.num_columns()) == types.size() &&
                    batch.num_rows() > 0 && batch.num_rows() <= remaining,
                  "Paimon MERGE batch shape");
          for (cudf::size_type i = 0; i < batch.num_columns(); ++i) {
            auto col = batch.column(i);
            require(col.type() == types[i] && (i >= 3 || !col.has_nulls()),
                    "Paimon MERGE type or null");
          }
          auto first_key = key_at(batch, 0);
          if (remaining == input.row_count)
            require(first_key == *input.min_key, "Paimon MERGE key bounds");
          require(!previous || *previous < first_key, "Paimon MERGE unordered run");
          if (batch.num_rows() > 1)
            require(!any(adjacent(batch.column(0), op::GREATER_EQUAL)->view()),
                    "Paimon MERGE unordered run");
          previous = batch.num_rows() == 1 ? first_key : key_at(batch, batch.num_rows() - 1);
          remaining -= batch.num_rows();
          rows += batch.num_rows();
          chunks.push_back(batch);
        }
        require(remaining == 0, "Paimon MERGE incomplete file");
        require(*previous == *input.max_key, "Paimon MERGE key bounds");
      }
    }
    check();
    // Each chunk is strictly increasing in key, including across boundaries
    // of the same run. Feed views directly to merge without joining runs.
    std::unique_ptr<cudf::table> merged;
    if (chunks.size() > 1) {
      merged = cudf::merge(
        chunks, {0, 1}, {cudf::order::ASCENDING, cudf::order::DESCENDING}, {}, stream, resources);
    }
    check();
    auto t = merged ? merged->view() : chunks.front();
    require(t.num_rows() == rows, "Paimon MERGE lost versions");
    // Check losing versions as well. One reduction covers every chunk.
    {
      auto low  = pred(t.column(2), insert_kind, op::LESS);
      auto high = pred(t.column(2), max_kind, op::GREATER);
      require(!any(pred(low->view(), high->view(), op::LOGICAL_OR)->view()),
              "Paimon MERGE unknown kind");
    }
    if (group.runs.size() > 1) {
      auto keys     = adjacent(t.column(0), op::EQUAL);
      auto versions = adjacent(t.column(1), op::EQUAL);
      require(!any(pred(keys->view(), versions->view(), op::LOGICAL_AND)->view()),
              "Paimon MERGE ambiguous sequence");
    }
    check();
    // Detect ties even among losers before collapsing a key. Suppress a
    // winning retraction only after the other versions have been discarded.
    std::vector<cv> selected{t.column(0)};
    selected.insert(selected.end(), t.begin() + 2, t.end());
    auto winners = cudf::unique(tv{selected},
                                {0},
                                cudf::duplicate_keep_option::KEEP_FIRST,
                                cudf::null_equality::EQUAL,
                                stream,
                                resources);
    merged.reset();
    check();
    auto w = winners->view();

    auto inserted = pred(w.column(1), insert_kind, op::EQUAL);
    auto updated  = pred(w.column(1), update_after_kind, op::EQUAL);
    auto visible  = pred(inserted->view(), updated->view(), op::LOGICAL_OR);
    std::vector<cv> values{w.column(0)};
    values.insert(values.end(), w.begin() + 2, w.end());
    outputs.push_back(cudf::apply_retention_mask(tv{values}, visible->view(), stream, resources));
    check();
    completed.runs += group.runs.size();
    ++completed.groups;
    completed.input_rows += rows;
    completed.output_rows += outputs.back()->num_rows();
  }
  if (stats) *stats = completed;
  return outputs;
}
}  // namespace sirius::op::scan::paimon_parquet
