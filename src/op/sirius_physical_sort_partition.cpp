/*
 * Copyright 2025, Sirius Contributors.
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

#include "op/sirius_physical_sort_partition.hpp"

#include "cudf/cudf_utils.hpp"  // IWYU pragma: keep
#include "data/data_batch_utils.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "log/logging.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/sort_equal_key_cut.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/copying.hpp>
#include <cudf/search.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>

namespace sirius {
namespace op {

sirius_physical_sort_partition::sirius_physical_sort_partition(sirius_physical_order* order_by)
  : sirius_physical_sort_partition(order_by->types,
                                   copy_orders(order_by->orders),
                                   order_by->projections,
                                   order_by->estimated_cardinality)
{
}

sirius_physical_sort_partition::sirius_physical_sort_partition(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<duckdb::BoundOrderByNode> orders,
  duckdb::vector<std::size_t> projections_p,
  std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::SORT_PARTITION, std::move(types), estimated_cardinality),
    orders(std::move(orders)),
    projections(std::move(projections_p))
{
}

std::unique_ptr<operator_data> sirius_physical_sort_partition::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_sort_partition::execute"};
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();

  // In a sort across workers the range exchange's source holds every batch until this worker has
  // its boundaries. One passed through before that would put all its rows in the first range.
  if (_layout && _layout->cross_worker() && !_layout->ready() && !input_batches.empty()) {
    throw internal_exception("Sort partition: a batch arrived before the sort boundaries");
  }

  // If no layout, a layout that is not ready or only 1 partition, pass through
  auto const ready = _layout && _layout->ready();
  if (!ready || _layout->num_partitions() <= 1) {
    SIRIUS_LOG_DEBUG("Sort partition: passthrough ({} batches, {} partitions{})",
                     input_batches.size(),
                     ready ? _layout->num_partitions() : 1,
                     _layout && !ready ? ", layout not ready" : "");
    return std::make_unique<sort_partition_output>(
      input.get_data_batches(), std::vector<std::size_t>(input.get_data_batches().size(), 0));
  }

  auto start            = std::chrono::high_resolution_clock::now();
  size_t num_parts      = _layout->num_partitions();
  auto& boundaries      = *_layout->partition_boundaries();
  auto boundaries_view  = boundaries.view();
  auto const& fractions = _layout->equal_key_fractions();
  // Several boundaries can share one row of the boundary table: see
  // sort_range_layout::boundary_rows().
  auto const& boundary_rows = _layout->boundary_rows();
  auto const per_boundary   = [&boundary_rows](std::vector<int32_t> found) {
    if (boundary_rows.empty()) { return found; }
    std::vector<int32_t> all(boundary_rows.size());
    for (std::size_t i = 0; i < all.size(); ++i) {
      auto const row = boundary_rows[i];
      if (row < 0 || static_cast<std::size_t>(row) >= found.size()) {
        throw internal_exception("Sort partition boundary names a row its boundary keys lack");
      }
      all[i] = found[static_cast<std::size_t>(row)];
    }
    return all;
  };
  if (!fractions.empty() &&
      boundaries.num_columns() < static_cast<cudf::size_type>(orders.size())) {
    throw internal_exception("Sort partition cannot split equal keys with incomplete boundaries");
  }
  bool const split_equal_keys = splits_equal_keys(fractions);

  // Compare on the leading sort keys the boundaries hold, which a batch sorted on the full key is
  // also sorted on. lower_bound cuts before the first row not less than each boundary, so
  // without equal-key fractions rows equal on these keys all fall on the same side of every
  // boundary. Fractions, which need boundaries on every sort key, move a cut into the run of rows
  // equal to its boundary.
  auto const key_count = static_cast<std::size_t>(boundaries_view.num_columns());
  if (key_count == 0 || key_count > orders.size()) {
    throw internal_exception("Sort partition boundaries have " + std::to_string(key_count) +
                             " key columns for " + std::to_string(orders.size()) + " sort keys");
  }
  std::vector<int> order_key_idx;
  std::vector<cudf::order> column_order;
  std::vector<cudf::null_order> null_precedence;
  order_key_idx.reserve(key_count);
  column_order.reserve(key_count);
  null_precedence.reserve(key_count);

  for (std::size_t k = 0; k < key_count; ++k) {
    auto const& ord = orders[k];
    if (ord.expression->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
      throw not_implemented_exception("Sort partition only supports bound reference expressions");
    }
    auto idx = static_cast<int>(ord.expression->Cast<duckdb::BoundReferenceExpression>().Index());
    order_key_idx.push_back(idx);
    column_order.push_back(to_cudf_order(ord.type));
    null_precedence.push_back(to_cudf_null_order(ord.type, ord.null_order));
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  std::vector<std::size_t> output_partitions;

  for (auto const& batch : input_batches) {
    auto* space = batch.get_memory_space();
    if (!space) { continue; }
    auto input_table = get_cudf_table_view(batch);
    auto num_rows    = input_table.num_rows();

    if (num_rows == 0) { continue; }

    // Extract sort key columns from the input batch
    std::vector<cudf::column_view> sort_key_cols;
    for (int idx : order_key_idx) {
      sort_key_cols.push_back(input_table.column(idx));
    }
    cudf::table_view batch_sort_keys(sort_key_cols);

    // Boundary rows were gathered from the sample batches. They can only be compared with this
    // batch if each key column is held in the same physical type in both.
    for (std::size_t k = 0; k < key_count; ++k) {
      if (batch_sort_keys.column(k).type() != boundaries_view.column(k).type()) {
        throw internal_exception("Sort partition key " + std::to_string(k) +
                                 " has a different physical type from the sampled boundaries");
      }
    }

    // Use lower_bound: haystack=batch (sorted), needles=boundaries
    // Returns P-1 split positions in the batch
    auto split_positions_col = cudf::lower_bound(batch_sort_keys,
                                                 boundaries_view,
                                                 column_order,
                                                 null_precedence,
                                                 stream,
                                                 space->get_default_allocator());

    // Copy the positions to host: one for each boundary key, then one for each of the P-1
    // boundaries.
    size_t const num_keys = static_cast<size_t>(split_positions_col->size());
    std::vector<int32_t> found(num_keys);
    CUDF_CUDA_TRY(cudaMemcpyAsync(found.data(),
                                  split_positions_col->view().data<int32_t>(),
                                  num_keys * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    auto splits_host        = per_boundary(std::move(found));
    size_t const num_splits = splits_host.size();

    if (!fractions.empty() && fractions.size() != num_splits) {
      throw internal_exception("Sort partition fraction count does not match boundaries");
    }
    if (split_equal_keys) {
      auto upper_positions_col = cudf::upper_bound(batch_sort_keys,
                                                   boundaries_view,
                                                   column_order,
                                                   null_precedence,
                                                   stream,
                                                   space->get_default_allocator());
      std::vector<int32_t> upper_found(num_keys);
      CUDF_CUDA_TRY(cudaMemcpyAsync(upper_found.data(),
                                    upper_positions_col->view().data<int32_t>(),
                                    num_keys * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
      auto const upper_host = per_boundary(std::move(upper_found));
      cut_within_equal_keys(
        splits_host, upper_host, fractions, batch_cut_offset(batch.get_batch_id()));
    }

    // Build slice indices: [0, split[0], split[0], split[1], ..., split[P-2], num_rows]
    std::vector<cudf::size_type> slice_indices;
    slice_indices.reserve(num_parts * 2);
    cudf::size_type prev = 0;
    for (size_t i = 0; i < num_splits; i++) {
      slice_indices.push_back(prev);
      slice_indices.push_back(splits_host[i]);
      prev = splits_host[i];
    }
    // Last partition: from last split to end
    slice_indices.push_back(prev);
    slice_indices.push_back(num_rows);

    // Slice into partitions
    auto partition_views = cudf::slice(input_table, slice_indices, stream);

    // Create data_batches for non-empty partitions
    for (size_t i = 0; i < partition_views.size(); i++) {
      if (partition_views[i].num_rows() == 0) { continue; }
      auto partition_table =
        std::make_unique<cudf::table>(partition_views[i], stream, space->get_default_allocator());
      output_partitions.push_back(i);
      output_batches.push_back(
        make_data_batch(std::move(partition_table), *space, stream, batch_telemetry()));
    }
  }

  auto end      = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
  SIRIUS_LOG_DEBUG(
    "Sort partition: {} input batches → {} output batches ({} partitions) in {:.2f} ms",
    input_batches.size(),
    output_batches.size(),
    num_parts,
    duration.count() / 1000.0);

  return std::make_unique<sort_partition_output>(std::move(output_batches),
                                                 std::move(output_partitions));
}

void sirius_physical_sort_partition::sink(const operator_data& output, ::cuda::stream_ref)
{
  auto const& slices  = dynamic_cast<const sort_partition_output&>(output);
  auto const& batches = slices.get_data_batches();
  if (batches.size() != slices.partitions.size()) {
    throw internal_exception("Sort partition output is missing range indices");
  }
  // Publish the full range count once before any slice becomes visible. Empty ranges retain
  // their indices; merge-sort skips them after the FULL barrier.
  std::call_once(_initialize_partitions, [&] {
    auto count = _layout ? _layout->num_partitions() : std::size_t{1};
    {
      std::lock_guard lock(_range_sizes_mutex);
      _range_sizes.resize(count);
    }
    for (auto const& next : next_port_after_sink) {
      auto* repo = next.next_operator->get_port(next.next_operator_port_name)->repo;
      if (count > repo->num_partitions()) { repo->set_num_partitions(count); }
    }
  });
  for (std::size_t i = 0; i < batches.size(); ++i) {
    std::size_t rows  = 0;
    std::size_t bytes = 0;
    {
      auto const handle = batches[i]->to_read_only();
      rows              = static_cast<std::size_t>(get_cudf_table_view(handle).num_rows());
      bytes             = handle.get_data()->get_size_in_bytes();
    }
    for (auto const& next : next_port_after_sink) {
      next.next_operator->push_data_batch_partitioned(
        next.next_operator_port_name, batches[i], slices.partitions[i]);
    }
    {
      std::lock_guard lock(_range_sizes_mutex);
      if (slices.partitions[i] >= _range_sizes.size()) {
        _range_sizes.resize(slices.partitions[i] + 1);
      }
      auto& size = _range_sizes[slices.partitions[i]];
      size.rows += rows;
      size.bytes += bytes;
      ++size.slices;
    }
  }
}

void sirius_physical_sort_partition::on_finalize_operator()
{
  sirius::log::log_noexcept([&] {
    auto sizes = get_range_sizes();
    auto const sample =
      _layout && _layout->ready() ? _layout->sample_stats() : sort_range_layout::stats{};
    sizes.resize(std::max(sizes.size(), sample.num_ranges));
    std::vector<std::size_t> rows, bytes;
    rows.reserve(sizes.size());
    bytes.reserve(sizes.size());
    std::size_t empty = 0, rows_total = 0, bytes_total = 0;
    std::ostringstream detail;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      auto const& size = sizes[i];
      rows.push_back(size.rows);
      bytes.push_back(size.bytes);
      rows_total += size.rows;
      bytes_total += size.bytes;
      empty += size.rows == 0;
      if (i != 0) { detail << ','; }
      detail << i << ":rows=" << size.rows << ":bytes=" << size.bytes;
    }
    std::sort(rows.begin(), rows.end());
    std::sort(bytes.begin(), bytes.end());
    auto const median = [](std::vector<std::size_t> const& values) {
      if (values.empty()) { return 0.0; }
      if (values.size() % 2 != 0) { return static_cast<double>(values[values.size() / 2]); }
      return static_cast<double>(values[values.size() / 2 - 1]) / 2.0 +
             static_cast<double>(values[values.size() / 2]) / 2.0;
    };
    auto const rows_min        = rows.empty() ? 0 : rows.front();
    auto const bytes_min       = bytes.empty() ? 0 : bytes.front();
    auto const rows_max        = rows.empty() ? 0 : rows.back();
    auto const bytes_max       = bytes.empty() ? 0 : bytes.back();
    auto const max_over_target = sample.target_range_bytes == 0
                                   ? 0.0
                                   : static_cast<double>(bytes_max) / sample.target_range_bytes;
    auto const largest_share =
      bytes_total == 0 ? 0.0 : static_cast<double>(bytes_max) / bytes_total;
    auto const summary = std::format(
      "Sort ranges: ranges={} empty={} rows_total={} bytes_total={} input_batches={} "
      "target_bytes={} "
      "est_total_bytes={} est_source={} complete_input={} sample_batches={} sample_rows={} "
      "sample_key_rows={} sample_stride={} "
      "repeated_boundaries={} split_equal_keys={} split_boundaries={} "
      "rows_min={} rows_median={} rows_max={} bytes_min={} "
      "bytes_median={} bytes_max={} max_over_target={:.3f} largest_share={:.3f}",
      sizes.size(),
      empty,
      rows_total,
      bytes_total,
      _layout ? _layout->input_batches() : 0,
      sample.target_range_bytes,
      sample.estimated_total_bytes,
      sample.est_source,
      sample.complete_input,
      sample.sample_batches,
      sample.sample_rows,
      sample.sample_key_rows,
      sample.sample_stride,
      sample.repeated_boundaries ? std::to_string(*sample.repeated_boundaries) : "unavailable",
      sample.split_equal_keys,
      sample.split_boundaries,
      rows_min,
      median(rows),
      rows_max,
      bytes_min,
      median(bytes),
      bytes_max,
      max_over_target,
      largest_share);
    if (sizes.size() > 1) {
      SIRIUS_LOG_INFO("{}", summary);
    } else {
      SIRIUS_LOG_DEBUG("{}", summary);
    }
    SIRIUS_LOG_DEBUG("Sort range sizes: {}", detail.str());
  });
  if (_layout) { _layout->release_partition_boundaries(); }
}

}  // namespace op
}  // namespace sirius
