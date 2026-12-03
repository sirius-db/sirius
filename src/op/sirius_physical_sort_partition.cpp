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
#include "op/order/gpu_order_impl.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/search.hpp>

#include <algorithm>
#include <limits>
#include <numeric>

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

namespace {

/// The values of a column of row positions, on the host.
std::vector<cudf::size_type> host_positions(cudf::column_view const& positions,
                                            ::cuda::stream_ref stream)
{
  std::vector<cudf::size_type> host(static_cast<std::size_t>(positions.size()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                positions.data<cudf::size_type>(),
                                host.size() * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  return host;
}

/// Boundaries that repeat name one key value that is frequent enough to fill several ranges.
/// Cut at its first row for each of them, all of its rows land in the range after the last one
/// and the ranges between stay empty: one range as large as the value is frequent, which the
/// merge then handles with one task at a time. The value's rows of a batch are spread evenly
/// over those ranges instead; rows with equal keys may leave in any order.
///
/// @param splits The row each boundary cuts the batch at (lower bound); rewritten for the
///        boundaries after the first of a run of equal ones.
/// @param upper The row after the last one equal to each boundary (upper bound).
/// @param run_end For boundary i, the index after the last boundary equal to it.
void spread_repeated_boundaries(std::vector<cudf::size_type>& splits,
                                std::vector<cudf::size_type> const& upper,
                                std::vector<cudf::size_type> const& run_end)
{
  for (std::size_t begin = 0; begin < splits.size();) {
    auto const end    = static_cast<std::size_t>(run_end[begin]);
    auto const ranges = static_cast<std::int64_t>(end - begin) - 1;  // those the value has alone
    auto const first  = static_cast<std::int64_t>(splits[begin]);
    auto const rows   = static_cast<std::int64_t>(upper[end - 1]) - first;
    for (std::int64_t j = 1; j <= ranges; ++j) {
      splits[begin + static_cast<std::size_t>(j)] =
        static_cast<cudf::size_type>(first + rows * j / ranges);
    }
    begin = end;
  }
}

}  // namespace

std::unique_ptr<operator_data> sirius_physical_sort_partition::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_sort_partition::execute"};
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();

  // After a range exchange the sample runs in another pipeline. Passing rows through to
  // partition 0 before it has stored this process's boundaries would mix every range into one
  // partition: the exchange's source holds its batches until then.
  if (_sample_op && _sample_op->cross_rank_boundaries() != nullptr &&
      !_sample_op->boundaries_computed()) {
    throw internal_exception("Sort partition: a batch arrived before the sort boundaries");
  }

  // If no sample operator or only 1 partition, pass through
  if (!_sample_op || !_sample_op->boundaries_computed() || _sample_op->get_num_partitions() <= 1) {
    SIRIUS_LOG_DEBUG("Sort partition: passthrough ({} batches, {} partitions)",
                     input_batches.size(),
                     _sample_op ? _sample_op->get_num_partitions() : 1);
    return std::make_unique<sort_partition_output>(
      input.get_data_batches(), std::vector<std::size_t>(input.get_data_batches().size(), 0));
  }

  auto start       = std::chrono::high_resolution_clock::now();
  size_t num_parts = _sample_op->get_num_partitions();

  // Build cudf order vectors from BoundOrderByNode
  std::vector<int> order_key_idx;
  std::vector<cudf::order> column_order;
  std::vector<cudf::null_order> null_precedence;
  order_key_idx.reserve(orders.size());
  column_order.reserve(orders.size());
  null_precedence.reserve(orders.size());

  for (auto const& ord : orders) {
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

  // The slices of every input batch, by range.
  struct slice {
    cudf::table_view rows;
    std::size_t bytes = 0;  ///< at the average row size of its batch
  };
  std::vector<std::vector<slice>> slices(num_parts);
  cucascade::memory::memory_space* space = nullptr;
  std::size_t cut_batches                = 0;
  // For boundary i, the index after the last boundary equal to it; empty until the first batch.
  std::vector<cudf::size_type> boundary_run_end;
  bool boundaries_repeat = false;

  for (auto const& batch : input_batches) {
    auto* batch_space = batch.get_memory_space();
    if (!batch_space) { continue; }
    if (space != nullptr && batch_space != space) {
      throw internal_exception("Sort partition: the batches of a task are on several GPUs");
    }
    space            = batch_space;
    auto input_table = get_cudf_table_view(batch);
    auto num_rows    = input_table.num_rows();

    if (num_rows == 0) { continue; }
    ++cut_batches;

    // Extract sort key columns from the input batch
    std::vector<cudf::column_view> sort_key_cols;
    for (int idx : order_key_idx) {
      sort_key_cols.push_back(input_table.column(idx));
    }
    cudf::table_view batch_sort_keys(sort_key_cols);

    // The boundaries as a table on this batch's GPU (the sample operator keeps one copy per GPU)
    auto boundaries_view = _sample_op->get_partition_boundaries(*space, stream);

    // Use lower_bound: haystack=batch (sorted), needles=boundaries
    // Returns P-1 split positions in the batch
    auto split_positions_col = cudf::lower_bound(batch_sort_keys,
                                                 boundaries_view,
                                                 column_order,
                                                 null_precedence,
                                                 stream,
                                                 space->get_default_allocator());

    // Copy split positions to host (only P-1 values)
    auto splits_host  = host_positions(split_positions_col->view(), stream);
    size_t num_splits = splits_host.size();
    if (boundary_run_end.empty() && num_splits > 0) {
      // The boundaries are sorted, so the upper bound of each among them ends its run of equals.
      boundary_run_end = host_positions(cudf::upper_bound(boundaries_view,
                                                          boundaries_view,
                                                          column_order,
                                                          null_precedence,
                                                          stream,
                                                          space->get_default_allocator())
                                          ->view(),
                                        stream);
      for (std::size_t i = 0; i < num_splits && !boundaries_repeat; ++i) {
        boundaries_repeat = static_cast<std::size_t>(boundary_run_end[i]) > i + 1;
      }
    }
    if (boundaries_repeat) {
      auto const upper = host_positions(cudf::upper_bound(batch_sort_keys,
                                                          boundaries_view,
                                                          column_order,
                                                          null_precedence,
                                                          stream,
                                                          space->get_default_allocator())
                                          ->view(),
                                        stream);
      spread_repeated_boundaries(splits_host, upper, boundary_run_end);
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

    auto const batch_bytes     = batch.get_data()->get_size_in_bytes();
    auto const partition_views = cudf::slice(input_table, slice_indices, stream);
    for (size_t i = 0; i < partition_views.size(); i++) {
      auto const rows = partition_views[i].num_rows();
      if (rows == 0) { continue; }
      slices[i].push_back(
        {partition_views[i],
         static_cast<std::size_t>(static_cast<double>(batch_bytes) * rows / num_rows)});
    }
  }

  const bool sort_key_encoding = _pipeline != nullptr
                                   ? _pipeline->get_operator_params().sort_key_encoding
                                   : sirius::operator_params{}.sort_key_encoding;

  // Create data_batches for non-empty partitions: a copy of a single slice, which is sorted as
  // its batch was, or several slices concatenated and sorted as one run.
  for (size_t i = 0; i < num_parts; i++) {
    std::vector<cudf::table_view> run;
    std::size_t run_bytes = 0;
    std::size_t run_rows  = 0;
    auto const flush      = [&] {
      if (run.empty()) { return; }
      std::shared_ptr<cucascade::data_batch> out;
      if (run.size() == 1) {
        out = make_data_batch(
          std::make_unique<cudf::table>(run.front(), stream, space->get_default_allocator()),
          *space,
          stream,
          batch_telemetry());
      } else {
        // The concatenation lives only until its sorted copy exists.
        auto const concatenated =
          make_data_batch(cudf::concatenate(run, stream, space->get_default_allocator()),
                          *space,
                          stream,
                          batch_telemetry());
        std::vector<int> all_columns(static_cast<std::size_t>(run.front().num_columns()));
        std::iota(all_columns.begin(), all_columns.end(), 0);
        out = gpu_order_impl::local_order_by(concatenated->to_read_only(),
                                             order_key_idx,
                                             column_order,
                                             null_precedence,
                                             all_columns,
                                             stream,
                                             *space,
                                             batch_telemetry(),
                                             sort_key_encoding);
      }
      if (out) {
        output_partitions.push_back(i);
        output_batches.push_back(std::move(out));
      }
      run.clear();
      run_bytes = 0;
      run_rows  = 0;
    };
    for (auto const& piece : slices[i]) {
      auto const rows = static_cast<std::size_t>(piece.rows.num_rows());
      if (!run.empty() &&
          (piece.bytes > kMaxRunBytes - std::min(run_bytes, kMaxRunBytes) ||
           rows >
             static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()) - run_rows)) {
        flush();
      }
      run.push_back(piece.rows);
      run_bytes += piece.bytes;
      run_rows += rows;
    }
    flush();
  }
  _tasks.fetch_add(1, std::memory_order_relaxed);
  _input_batches.fetch_add(cut_batches, std::memory_order_relaxed);
  _output_batches.fetch_add(output_batches.size(), std::memory_order_relaxed);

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
    auto count = _sample_op ? _sample_op->get_num_partitions() : std::size_t{1};
    for (auto const& next : next_port_after_sink) {
      auto* repo = next.next_operator->get_port(next.next_operator_port_name)->repo;
      if (count > repo->num_partitions()) { repo->set_num_partitions(count); }
    }
  });
  for (std::size_t i = 0; i < batches.size(); ++i) {
    for (auto const& next : next_port_after_sink) {
      next.next_operator->push_data_batch_partitioned(
        next.next_operator_port_name, batches[i], slices.partitions[i]);
    }
  }
}

void sirius_physical_sort_partition::on_finalize_operator()
{
  if (auto const tasks = _tasks.load(std::memory_order_relaxed); tasks > 0) {
    SIRIUS_LOG_INFO(
      "[sort_partition][stats] op={} tasks={} batches_in={} runs_out={} partitions={}",
      has_operator_id() ? std::to_string(get_operator_id()) : std::string("-"),
      tasks,
      _input_batches.load(std::memory_order_relaxed),
      _output_batches.load(std::memory_order_relaxed),
      _sample_op ? _sample_op->get_num_partitions() : 1);
  }
  if (_sample_op) { _sample_op->clear_partition_boundaries(); }
}

}  // namespace op
}  // namespace sirius
