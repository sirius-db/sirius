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

#include "op/sirius_physical_sort_sample.hpp"

#include "creator/task_creator.hpp"
#include "data/data_batch_utils.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "helper/cuda_launch_error.hpp"
#include "log/logging.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/input_free_operator_data.hpp"
#include "op/sort_range_count.hpp"
#include "pipeline/data_size_estimator.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/merge.hpp>
#include <cudf/reduction/unique_count.hpp>

#include <rmm/error.hpp>

#include <thrust/system/system_error.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>

namespace sirius {
namespace op {

struct sirius_physical_sort_sample::pipeline_wake {
  std::mutex mutex;
  std::weak_ptr<pipeline::sirius_pipeline> pipeline;
  exec::query_lifecycle_registry* lifecycle = nullptr;
  sirius::query_id_t query_id{};

  //! Nominates the pipeline's head for a task, as EXCHANGE_SOURCE does on an arrival.
  void schedule()
  {
    // Before `p`, so this callback lets go of the pipeline while it still holds the plan.
    exec::query_lifecycle_registry::work_lease lease;
    std::shared_ptr<pipeline::sirius_pipeline> p;
    {
      std::lock_guard lock{mutex};
      p = pipeline.lock();
      if (!p) { return; }
      // The pipeline borrows its operators from the plan, which retirement destroys once no work
      // lease is held: a callback that cannot take one must not touch the plan.
      if (lifecycle != nullptr) {
        lease = lifecycle->try_acquire_work(query_id);
        if (!lease) { return; }
      }
    }
    auto* creator = p->get_task_creator();
    auto head     = p->get_source();
    if (creator && head) { creator->schedule(head.get()); }
  }
};

namespace {

//! What a boundary task that takes no batch reserves beyond the key rows it reads: the summaries
//! of the other processes are a few thousand key rows each.
constexpr std::size_t boundary_task_bytes = std::size_t{8} << 20;

//! The key rows of a sample as one sorted table.
struct sorted_sample {
  cudf::table_view keys;
  //! rows_through[j]: the input rows that rows 0 to j of keys stand for.
  std::vector<std::uint64_t> rows_through;
  //! What keys points into when the sample was more than one table.
  std::unique_ptr<cudf::table> merged;
};

//! @p key_tables, each sorted, as one sorted table. The key rows of table t stand for
//! @p input_rows[t] input rows together.
sorted_sample merge_sample(std::vector<cudf::table_view> const& key_tables,
                           std::vector<std::size_t> const& input_rows,
                           std::vector<cudf::order> const& column_order,
                           std::vector<cudf::null_order> const& null_precedence,
                           ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref mr)
{
  // The input rows each key row stands for, table after table: a table's add up to its input
  // rows. No more than the rows of a batch, so they fit an INT32.
  std::vector<int32_t> stands_for;
  for (std::size_t t = 0; t < key_tables.size(); ++t) {
    auto const key_rows = static_cast<std::uint64_t>(key_tables[t].num_rows());
    auto const rows     = static_cast<std::uint64_t>(input_rows[t]);
    for (std::uint64_t r = 0; r < key_rows; ++r) {
      stands_for.push_back(static_cast<int32_t>((r + 1) * rows / key_rows - r * rows / key_rows));
    }
  }

  sorted_sample out;
  if (key_tables.size() == 1) {
    out.keys = key_tables.front();
  } else {
    // The merge carries them as one more column, so they come back in the order of the key rows.
    auto const column = sirius_physical_sort_sample::index_column(stands_for, stream, mr);
    std::vector<cudf::table_view> tables;
    tables.reserve(key_tables.size());
    cudf::size_type offset = 0;
    for (auto const& keys : key_tables) {
      std::vector<cudf::column_view> columns(keys.begin(), keys.end());
      columns.emplace_back(
        column->type(), keys.num_rows(), column->view().head(), nullptr, 0, offset);
      tables.emplace_back(columns);
      offset += keys.num_rows();
    }
    std::vector<cudf::size_type> key_indices(column_order.size());
    std::iota(key_indices.begin(), key_indices.end(), 0);
    out.merged = cudf::merge(tables, key_indices, column_order, null_precedence, stream, mr);
    out.keys   = out.merged->select(key_indices);
    auto const merged_column =
      out.merged->get_column(static_cast<cudf::size_type>(key_indices.size())).view();
    CUDF_CUDA_TRY(cudaMemcpyAsync(stands_for.data(),
                                  merged_column.data<int32_t>(),
                                  stands_for.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  }

  out.rows_through.reserve(stands_for.size());
  std::uint64_t through = 0;
  for (auto const rows : stands_for) {
    through += static_cast<std::uint64_t>(rows);
    out.rows_through.push_back(through);
  }
  return out;
}

std::optional<std::size_t> count_repeated_boundaries(cudf::table const* boundaries,
                                                     ::cuda::stream_ref stream)
{
  if (!boundaries || boundaries->num_rows() == 0) { return 0; }
  auto const view = boundaries->view();
  // Diagnostic only. Retrying boundary computation would re-enter the completed collective's
  // hook, which rejects the retry and fails the query. So an error the task would retry on
  // leaves the count unavailable; any other error propagates.
  try {
    return view.num_rows() - cudf::unique_count(view, cudf::null_equality::EQUAL, stream);
  } catch (rmm::out_of_memory const&) {
    return std::nullopt;
  } catch (thrust::system_error const& error) {
    if (!is_retryable_launch_error(static_cast<cudaError_t>(error.code().value()))) { throw; }
    return std::nullopt;
  }
}

//! The boundary task's input. That task's peak is set by the key rows of the whole input, not by
//! its one batch, so it stays out of the pipeline's memory history: SORT_SAMPLE sizes the task,
//! and the task leaves no record for the later ones.
class boundary_task_input final : public pipelineable_operator_data {
 public:
  using pipelineable_operator_data::pipelineable_operator_data;

  [[nodiscard]] bool exclude_from_memory_history() const noexcept override { return true; }

  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const override
  {
    auto replacement = std::make_unique<boundary_task_input>(std::move(batches));
    replacement->adopt_row_identity(*this);
    return replacement;
  }
};

}  // namespace

std::unique_ptr<cudf::column> sirius_physical_sort_sample::index_column(
  std::vector<int32_t> const& indices, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  auto column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                          static_cast<cudf::size_type>(indices.size()),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().data<int32_t>(),
                                indices.data(),
                                indices.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  return column;
}

std::unique_ptr<cudf::table> sirius_physical_sort_sample::evenly_spaced(
  cudf::table_view sorted,
  cudf::size_type first,
  cudf::size_type rows,
  std::size_t parts,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::vector<int32_t> indices;
  for (std::size_t i = 1; i < parts; ++i) {
    auto const at = static_cast<std::size_t>(rows) * i / parts;
    indices.push_back(first + static_cast<int32_t>(std::min<std::size_t>(at, rows - 1)));
  }
  auto const column = index_column(indices, stream, mr);
  return cudf::gather(sorted, column->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
}

std::vector<int32_t> sirius_physical_sort_sample::rows_at_parts(
  std::span<std::uint64_t const> rows_through,
  std::size_t rows,
  std::size_t first,
  std::size_t parts)
{
  std::vector<int32_t> indices;
  if (rows == 0 || parts <= first) { return indices; }
  indices.reserve(parts - first);
  // i * total / parts, without a product past 64 bits.
  auto const part_start = [parts](std::uint64_t total, std::size_t i) {
    return total / parts * i + total % parts * i / parts;
  };
  auto at = rows_through.begin();
  for (std::size_t i = first; i < parts; ++i) {
    auto row = static_cast<std::size_t>(part_start(rows, i));
    if (!rows_through.empty()) {
      // The row that holds the part's first input row: the first one the rows through it pass.
      at  = std::upper_bound(at, rows_through.end(), part_start(rows_through.back(), i));
      row = static_cast<std::size_t>(at - rows_through.begin());
    }
    indices.push_back(static_cast<int32_t>(std::min(row, rows - 1)));
  }
  return indices;
}

sort_boundaries sirius_physical_sort_sample::local_boundaries(
  cudf::table_view sample_keys,
  std::span<std::uint64_t const> rows_through,
  std::size_t num_parts,
  cucascade::memory::memory_space* space,
  ::cuda::stream_ref stream)
{
  auto const rows = static_cast<std::size_t>(sample_keys.num_rows());
  // More partitions than key rows would take a key row twice and leave partitions empty.
  num_parts = std::min(num_parts, rows);
  // Single partition — no boundaries needed
  if (num_parts <= 1) { return {}; }
  auto indices = rows_at_parts(rows_through, rows, 1, num_parts);
  // A key row that stands for more than a partition's rows holds more than one boundary. Each
  // takes a row of its own: past the one before it, with a row left for each one after it.
  for (std::size_t i = 0; i < indices.size(); ++i) {
    auto const least = i == 0 ? std::size_t{1} : static_cast<std::size_t>(indices[i - 1]) + 1;
    auto const most  = rows - (indices.size() - i);
    indices[i] =
      static_cast<int32_t>(std::clamp(static_cast<std::size_t>(indices[i]), least, most));
  }
  auto const mr     = space->get_default_allocator();
  auto const column = index_column(indices, stream, mr);
  return {
    num_parts,
    cudf::gather(sample_keys, column->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr)};
}

sirius_physical_sort_sample::sirius_physical_sort_sample(sirius_physical_order* order_by,
                                                         uint64_t sort_sample_bytes,
                                                         uint64_t max_partition_bytes,
                                                         double max_partition_memory_fraction)
  : sirius_physical_sort_sample(order_by->types,
                                copy_orders(order_by->orders),
                                order_by->estimated_cardinality,
                                sort_sample_bytes,
                                max_partition_bytes,
                                max_partition_memory_fraction)
{
}

sirius_physical_sort_sample::sirius_physical_sort_sample(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<duckdb::BoundOrderByNode> orders,
  std::size_t estimated_cardinality,
  uint64_t sort_sample_bytes,
  uint64_t max_partition_bytes,
  double max_partition_memory_fraction)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::SORT_SAMPLE, std::move(types), estimated_cardinality),
    orders(std::move(orders)),
    _sort_sample_bytes(sort_sample_bytes),
    _max_partition_bytes_override(max_partition_bytes),
    _max_partition_memory_fraction(max_partition_memory_fraction),
    _wake(std::make_shared<pipeline_wake>())
{
}

void sirius_physical_sort_sample::set_cross_rank_boundaries(
  std::shared_ptr<cross_rank_sort_boundaries> hook, uint64_t sample_bytes)
{
  if (boundary_state() != BoundaryState::NOT_DONE) {
    throw std::logic_error(
      "[sirius_physical_sort_sample::set_cross_rank_boundaries] the plan cannot change during "
      "execution");
  }
  _cross_rank_boundaries = std::move(hook);
  if (_sort_sample_bytes == 0) { _sort_sample_bytes = sample_bytes; }
  if (_cross_rank_boundaries) {
    _cross_rank_boundaries->on_ready([wake = _wake] { wake->schedule(); });
  }
}

void sirius_physical_sort_sample::set_query_lifecycle(exec::query_lifecycle_registry& lifecycle)
{
  std::lock_guard lock{_wake->mutex};
  _wake->lifecycle = &lifecycle;
}

void sirius_physical_sort_sample::set_pipeline(std::shared_ptr<pipeline::sirius_pipeline> pipeline)
{
  {
    std::lock_guard lock{_wake->mutex};
    _wake->pipeline = pipeline;
    _wake->query_id = pipeline->get_query_id();
  }
  sirius_physical_operator::set_pipeline(std::move(pipeline));
}

bool sirius_physical_sort_sample::all_ports_empty()
{
  if (_cross_rank_boundaries && boundary_state() != BoundaryState::DONE) { return false; }
  return sirius_physical_operator::all_ports_empty();
}

std::size_t sirius_physical_sort_sample::no_history_peak_memory_estimate(
  input_stats const& stats) const
{
  auto const ordinary = sirius_physical_operator::no_history_peak_memory_estimate(stats);
  // A boundary task that takes no batch: the key rows on the GPU and their merged copy. None are
  // left for the second one.
  if (stats.type == operator_data_type::INPUT_FREE) {
    return std::max(ordinary, memory::saturating_add(boundary_sample_bytes(), boundary_task_bytes));
  }
  if (boundary_state() != BoundaryState::SCHEDULED) { return ordinary; }
  // The boundary task that takes one batch also holds the kept key rows on the GPU twice, copied
  // and merged.
  return memory::saturating_add(ordinary, boundary_sample_bytes());
}

std::size_t sirius_physical_sort_sample::boundary_sample_bytes() const
{
  auto const stands_for = memory::saturating_mul(_key_sample->host_key_rows(), sizeof(int32_t));
  return memory::saturating_mul(memory::saturating_add(_key_sample->host_key_bytes(), stands_for),
                                2);
}

std::optional<task_creation_hint> sirius_physical_sort_sample::get_next_task_hint()
{
  const auto state = _boundary_state.load(std::memory_order_acquire);

  // Boundaries already computed — process batches one at a time.
  if (state == BoundaryState::DONE) { return sirius_physical_operator::get_next_task_hint(); }

  // A boundary task is claimed; wait for it to finish before creating more tasks.
  if (state == BoundaryState::SCHEDULED || state == BoundaryState::SHARING) { return std::nullopt; }

  // SHARED: the task that makes the boundaries waits for every process's sample. No thread
  // waits with it: the hook's wake-up asks for this hint again.
  if (state == BoundaryState::SHARED && _cross_rank_boundaries->ready()) {
    return task_creation_hint{TaskCreationHint::READY, this};
  }

  auto port_ids = get_port_ids();
  if (port_ids.empty()) { return std::nullopt; }

  auto* p = get_port(port_ids[0]);
  if (!p || !p->repo) { return std::nullopt; }

  bool upstream_finished = p->src_pipeline && p->src_pipeline->is_pipeline_finished();
  // NOT_DONE: wait until enough input was handed over before scheduling the boundary task.
  if (state == BoundaryState::NOT_DONE && boundary_input_ready(*p)) {
    return task_creation_hint{TaskCreationHint::READY, this};
  }

  if (p->src_pipeline && !upstream_finished) {
    auto* producer = &(p->src_pipeline->get_operators()[0].get());
    return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
  }

  return std::nullopt;
}

std::unique_ptr<operator_data> sirius_physical_sort_sample::get_next_task_input_data()
{
  const auto state = _boundary_state.load(std::memory_order_acquire);

  // After boundaries are computed, process one batch at a time (passthrough mode).
  if (state == BoundaryState::DONE) {
    auto input = sirius_physical_operator::get_next_task_input_data();
    if (input) {
      auto const& batches =
        dynamic_cast<pipelineable_operator_data const&>(*input).get_data_batches();
      _input_batches.fetch_add(batches.size(), std::memory_order_relaxed);
    }
    return input;
  }

  // A boundary task is claimed and in flight.
  if (state == BoundaryState::SCHEDULED || state == BoundaryState::SHARING) { return nullptr; }

  // SHARED: the task that makes the boundaries, once every process's sample is in. It takes no
  // batch.
  if (state == BoundaryState::SHARED) {
    if (!_cross_rank_boundaries->ready()) { return nullptr; }
    _boundary_state.store(BoundaryState::SCHEDULED, std::memory_order_release);
    return std::make_unique<input_free_operator_data>(0);
  }

  // NOT_DONE: the first boundary task. Its sample is the key rows handed over.
  auto port_ids = get_port_ids();
  if (port_ids.empty()) { return nullptr; }

  auto* p = get_port(port_ids[0]);
  if (!p || !p->repo) { return nullptr; }
  if (!boundary_input_ready(*p)) { return nullptr; }

  // With a cross-rank hook it takes no batch, and runs with no input at all, since the other
  // processes wait for this one's sample. The batches stay in the port, where they can be
  // spilled, until the boundaries are made.
  if (_cross_rank_boundaries) {
    _boundary_state.store(BoundaryState::SHARING, std::memory_order_release);
    return std::make_unique<input_free_operator_data>(0);
  }

  // Without one it takes one batch.
  std::vector<std::shared_ptr<::cucascade::data_batch>> input_batch;
  if (auto batch = p->repo->pop_next_data_batch()) {
    _input_batches.fetch_add(1, std::memory_order_relaxed);
    input_batch.push_back(std::move(batch));
  }
  if (input_batch.empty()) { return nullptr; }

  _boundary_state.store(BoundaryState::SCHEDULED, std::memory_order_release);
  return std::make_unique<boundary_task_input>(std::move(input_batch));
}

sirius_physical_sort_sample::key_order sirius_physical_sort_sample::sort_key_order() const
{
  key_order keys;
  keys.columns.reserve(orders.size());
  keys.column_order.reserve(orders.size());
  keys.null_precedence.reserve(orders.size());
  for (auto const& ord : orders) {
    if (ord.expression->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
      throw not_implemented_exception("Sort sample only supports bound reference expressions");
    }
    keys.columns.push_back(
      static_cast<int>(ord.expression->Cast<duckdb::BoundReferenceExpression>().Index()));
    keys.column_order.push_back(to_cudf_order(ord.type));
    keys.null_precedence.push_back(to_cudf_null_order(ord.type, ord.null_order));
  }
  return keys;
}

bool sirius_physical_sort_sample::boundary_input_ready(port const& input) const
{
  // Upstream done with no rows still needs a READY signal so the pipeline can drain.
  if (input.src_pipeline && input.src_pipeline->is_pipeline_finished()) { return true; }
  if (input.repo->total_size() == 0) { return false; }
  // 0 waits for the input to end; a port with no source pipeline has no end to wait for.
  if (_sort_sample_bytes == 0) { return !input.src_pipeline; }
  return _key_sample->seen().bytes >= _sort_sample_bytes;
}

sirius_physical_sort_sample::range_sizing sirius_physical_sort_sample::size_ranges(
  sample_summary const& summary,
  cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream) const
{
  // Size ranges from a finished input, runtime projection, or planner fallback.
  range_sizing sizing;
  sizing.estimated_total_bytes = summary.bytes;
  std::size_t rows_for_sizing  = summary.rows;
  if (summary.upstream_finished) {
    sizing.est_source = "measured";
  } else {
    auto const rows_for_bytes = [&](std::size_t bytes) {
      if (summary.bytes == 0 || summary.rows == 0) { return std::size_t{0}; }
      auto const projected =
        std::ceil(static_cast<long double>(bytes) * summary.rows / summary.bytes);
      auto const limit = static_cast<long double>(std::numeric_limits<std::size_t>::max());
      return projected >= limit ? std::numeric_limits<std::size_t>::max()
                                : static_cast<std::size_t>(projected);
    };
    if (summary.projected_bytes) {
      sizing.est_source            = "projected";
      sizing.estimated_total_bytes = std::max(*summary.projected_bytes, summary.bytes);
    } else if (summary.rows > 0 && estimated_cardinality > 0) {
      sizing.est_source = "planner";
      auto const scaled =
        std::ceil(static_cast<long double>(summary.bytes) * estimated_cardinality / summary.rows);
      auto const limit = static_cast<long double>(std::numeric_limits<std::size_t>::max());
      sizing.estimated_total_bytes =
        std::max(scaled >= limit ? std::numeric_limits<std::size_t>::max()
                                 : static_cast<std::size_t>(scaled),
                 summary.bytes);
    }
    rows_for_sizing = std::max(summary.rows, rows_for_bytes(sizing.estimated_total_bytes));
  }

  auto const available_memory = space.get_available_memory(stream);
  sizing.target_range_bytes   = _max_partition_bytes_override > 0
                                  ? _max_partition_bytes_override
                                  : static_cast<std::size_t>(static_cast<double>(available_memory) *
                                                           _max_partition_memory_fraction);
  sizing.num_parts            = choose_sort_range_count(
    sizing.estimated_total_bytes, rows_for_sizing, sizing.target_range_bytes, summary.rows);
  SIRIUS_LOG_DEBUG(
    "Sort sample: est_source={}, complete_input={}, sample_rows={}, sample_bytes={}, "
    "bytes_for_sizing={}, rows_for_sizing={}, available_memory={}, max_partition_bytes={}, "
    "num_partitions={}",
    sizing.est_source,
    summary.complete_input,
    summary.rows,
    summary.bytes,
    sizing.estimated_total_bytes,
    rows_for_sizing,
    available_memory,
    sizing.target_range_bytes,
    sizing.num_parts);
  return sizing;
}

void sirius_physical_sort_sample::set_boundaries_without_sample(range_sample_stats stats)
{
  _num_partitions = 1;
  _partition_boundaries.reset();
  stats.num_ranges          = _num_partitions;
  stats.repeated_boundaries = 0;
  _range_stats              = stats;
  _boundary_state.store(BoundaryState::DONE, std::memory_order_release);
}

void sirius_physical_sort_sample::set_boundaries(sample_summary const& summary,
                                                 range_sizing const& sizing,
                                                 key_order const& keys,
                                                 sort_key_sample::device_keys const& sample,
                                                 cucascade::memory::memory_space& space,
                                                 ::cuda::stream_ref stream)
{
  range_sample_stats stats{.complete_input        = summary.complete_input,
                           .sample_batches        = summary.batches,
                           .sample_rows           = summary.rows,
                           .sample_stride         = sample.stride,
                           .sample_bytes          = summary.bytes,
                           .estimated_total_bytes = sizing.estimated_total_bytes,
                           .est_source            = sizing.est_source,
                           .target_range_bytes    = sizing.target_range_bytes};
  if (sample.tables.empty()) {
    set_boundaries_without_sample(stats);
    return;
  }
  auto const sorted = merge_sample(sample.tables,
                                   sample.input_rows,
                                   keys.column_order,
                                   keys.null_precedence,
                                   stream,
                                   space.get_default_allocator());
  auto made = local_boundaries(sorted.keys, sorted.rows_through, sizing.num_parts, &space, stream);
  _num_partitions           = made.num_partitions;
  _partition_boundaries     = std::move(made.table);
  stats.sample_key_rows     = static_cast<std::size_t>(sorted.keys.num_rows());
  stats.num_ranges          = _num_partitions;
  stats.repeated_boundaries = count_repeated_boundaries(_partition_boundaries.get(), stream);
  _range_stats              = stats;

  // sort_partition runs in the same gpu_pipeline_task immediately after execute() returns, so
  // _partition_boundaries is visible before partition runs.
  _boundary_state.store(BoundaryState::DONE, std::memory_order_release);
}

void sirius_physical_sort_sample::share_sample(sample_summary const& summary,
                                               range_sizing const& sizing,
                                               key_order const& keys,
                                               sort_key_sample::device_keys const& sample,
                                               cucascade::memory::memory_space& space,
                                               ::cuda::stream_ref stream)
{
  range_sample_stats stats{.complete_input        = summary.complete_input,
                           .sample_batches        = summary.batches,
                           .sample_rows           = summary.rows,
                           .sample_stride         = sample.stride,
                           .sample_bytes          = summary.bytes,
                           .estimated_total_bytes = sizing.estimated_total_bytes,
                           .est_source            = sizing.est_source,
                           .target_range_bytes    = sizing.target_range_bytes};
  // No key rows: this process still takes part, since the others wait for it.
  if (sample.tables.empty()) {
    _cross_rank_boundaries->share({{}, 0, _sort_sample_bytes, 1, batch_telemetry()}, stream);
    _range_stats = stats;
    return;
  }
  auto const sorted = merge_sample(sample.tables,
                                   sample.input_rows,
                                   keys.column_order,
                                   keys.null_precedence,
                                   stream,
                                   space.get_default_allocator());
  _cross_rank_boundaries->share({sorted.keys,
                                 summary.bytes,
                                 _sort_sample_bytes,
                                 sizing.num_parts,
                                 batch_telemetry(),
                                 sorted.rows_through},
                                stream);
  stats.sample_key_rows = static_cast<std::size_t>(sorted.keys.num_rows());
  _range_stats          = stats;
}

void sirius_physical_sort_sample::set_shared_boundaries(::cuda::stream_ref stream)
{
  auto made                        = _cross_rank_boundaries->make(stream);
  _num_partitions                  = made.num_partitions;
  _partition_boundaries            = std::move(made.table);
  _range_stats.num_ranges          = _num_partitions;
  _range_stats.repeated_boundaries = count_repeated_boundaries(_partition_boundaries.get(), stream);
  // The range exchange's source holds what the other processes send until this is set, so
  // sort_partition never cuts a batch before _partition_boundaries is visible.
  _boundary_state.store(BoundaryState::DONE, std::memory_order_release);
}

std::unique_ptr<operator_data> sirius_physical_sort_sample::execute(const operator_data& input_data,
                                                                    ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_sort_sample::execute"};
  // The boundary tasks of an operator with a cross-rank hook take no batch.
  auto const* no_input = dynamic_cast<const input_free_operator_data*>(&input_data);
  auto const* input =
    no_input ? nullptr : &dynamic_cast<const pipelineable_operator_data&>(input_data);
  auto const pass_on = [&]() -> std::unique_ptr<operator_data> {
    if (!input) {
      return std::make_unique<pipelineable_operator_data>(
        std::vector<std::shared_ptr<::cucascade::data_batch>>{});
    }
    return std::make_unique<pipelineable_operator_data>(input->get_data_batches());
  };
  auto const state = _boundary_state.load(std::memory_order_acquire);

  // Fast path: boundaries already computed — just pass through.
  if (state == BoundaryState::DONE) {
    SIRIUS_LOG_DEBUG("Sort sample: passthrough ({} batches)",
                     input ? input->get_data_batches().size() : std::size_t{0});
    return pass_on();
  }

  auto start = std::chrono::high_resolution_clock::now();
  if (_cross_rank_boundaries) {
    if (!no_input) {
      throw internal_exception(
        "[sort_sample] a batch reached a SORT_SAMPLE that takes its boundaries from every process "
        "before they were made");
    }
    // The second task: every process's sample is in.
    if (state == BoundaryState::SHARED || state == BoundaryState::SCHEDULED) {
      set_shared_boundaries(stream);
      auto const duration = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - start);
      SIRIUS_LOG_DEBUG("Sort sample: computed {} partitions with {} boundaries in {:.2f} ms",
                       _num_partitions,
                       _partition_boundaries ? _partition_boundaries->num_rows() : 0,
                       duration.count() / 1000.0);
      return pass_on();
    }
  }

  // do boundary computation
  SIRIUS_LOG_DEBUG("Sort sample: computing partition boundaries ({} bytes target)",
                   _sort_sample_bytes);

  cucascade::memory::memory_space* space = no_input ? &no_input->get_gpu_memory_space() : nullptr;
  if (input) {
    for (auto const& batch : input->get_read_only_batches()) {
      if (!space) { space = batch.get_memory_space(); }
    }
  }

  sample_summary summary;
  // Read before the key rows: once upstream has finished, every batch has been handed over.
  auto port_ids = get_port_ids();
  if (!port_ids.empty()) {
    auto* port                = get_port(port_ids[0]);
    summary.upstream_finished = port->src_pipeline && port->src_pipeline->is_pipeline_finished();
  }
  summary.complete_input = summary.upstream_finished;

  if (!space) {
    range_sample_stats stats{.complete_input = summary.complete_input};
    // An input that ended without a batch is measured: it has no bytes.
    if (summary.upstream_finished) { stats.est_source = "measured"; }
    set_boundaries_without_sample(stats);
    _key_sample->close();
    _key_sample->clear();
    return pass_on();
  }

  // If the GPU work below throws (e.g. rmm::out_of_memory) the state stays claimed and the
  // handed-over key rows stay. The rescheduled task carries the same input and retries here, and
  // task_creator spawns no duplicate boundary task.
  auto const keys   = sort_key_order();
  auto const sample = _key_sample->on_device(*space, stream);
  summary.batches   = sample.input.batches;
  summary.rows      = sample.input.rows;
  summary.bytes     = sample.input.bytes;
  if (!summary.upstream_finished && !port_ids.empty()) {
    if (auto projected = pipeline::estimate_port_total_input_bytes(*this, port_ids[0])) {
      summary.projected_bytes = projected->bytes;
    }
  }
  auto const sizing = size_ranges(summary, *space, stream);
  if (_cross_rank_boundaries) {
    // The first task: gives this process's sample and ends, without waiting for the others'.
    share_sample(summary, sizing, keys, sample, *space, stream);
    _key_sample->close();
    _key_sample->clear();
    _boundary_state.store(BoundaryState::SHARED, std::memory_order_release);
    // Every process's sample may be in already: the hook's wake-up then found this task still
    // claimed, and asked for nothing.
    if (_cross_rank_boundaries->ready()) { _wake->schedule(); }
    auto const duration = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::high_resolution_clock::now() - start);
    SIRIUS_LOG_DEBUG("Sort sample: shared {} key rows in {:.2f} ms",
                     _range_stats.sample_key_rows,
                     duration.count() / 1000.0);
    return pass_on();
  }
  set_boundaries(summary, sizing, keys, sample, *space, stream);
  _key_sample->close();
  _key_sample->clear();

  auto end      = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
  SIRIUS_LOG_DEBUG("Sort sample: computed {} partitions with {} boundaries in {:.2f} ms",
                   _num_partitions,
                   _partition_boundaries ? _partition_boundaries->num_rows() : 0,
                   duration.count() / 1000.0);

  return pass_on();
}

}  // namespace op
}  // namespace sirius
