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
#include "helper/cuda_launch_error.hpp"
#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/input_free_operator_data.hpp"
#include "op/pipeline_wake.hpp"
#include "op/sort_range_count.hpp"
#include "pipeline/data_size_estimator.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/merge.hpp>
#include <cudf/reduction/unique_count.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>

#include <rmm/error.hpp>

#include <cuda/memory_resource>
#include <thrust/system/system_error.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>

namespace sirius {
namespace op {

struct sirius_physical_sort_sample::pipeline_wake {
  std::mutex mutex;
  pipeline_wake_target target;

  //! Nominates the pipeline's head for a task, as EXCHANGE_SOURCE does on an arrival.
  void schedule() { schedule_pipeline_head(mutex, target); }
};

namespace {

//! What a boundary task that takes no batch reserves beyond the rows it is sized from: the summary
//! it shares, or the boundaries it makes.
constexpr std::size_t boundary_task_bytes = std::size_t{8} << 20;

//! @p key_tables, each sorted, as one sorted table; null when there is only one.
std::unique_ptr<cudf::table> merged_key_rows(std::vector<cudf::table_view> const& key_tables,
                                             std::vector<cudf::order> const& column_order,
                                             std::vector<cudf::null_order> const& null_precedence,
                                             ::cuda::stream_ref stream,
                                             ::cuda::mr::device_resource_ref mr)
{
  if (key_tables.size() < 2) { return nullptr; }
  std::vector<cudf::size_type> key_indices(column_order.size());
  std::iota(key_indices.begin(), key_indices.end(), 0);
  return cudf::merge(key_tables, key_indices, column_order, null_precedence, stream, mr);
}

std::optional<std::size_t> count_repeated_boundaries(sort_boundaries const& made,
                                                     ::cuda::stream_ref stream)
{
  auto const* boundaries = made.table.get();
  if (!boundaries || boundaries->num_rows() == 0) { return 0; }
  auto const view = boundaries->view();
  // Boundaries that share one row of the table repeat its key.
  auto const rows   = static_cast<std::size_t>(view.num_rows());
  auto const shared = made.rows.size() > rows ? made.rows.size() - rows : std::size_t{0};
  // Diagnostic only. Retrying boundary computation would re-enter the completed collective's
  // hook, which rejects the retry and fails the query. So an error the task would retry on
  // leaves the count unavailable; any other error propagates.
  try {
    return shared + rows -
           static_cast<std::size_t>(cudf::unique_count(view, cudf::null_equality::EQUAL, stream));
  } catch (rmm::out_of_memory const&) {
    return std::nullopt;
  } catch (thrust::system_error const& error) {
    if (!is_retryable_launch_error(static_cast<cudaError_t>(error.code().value()))) { throw; }
    return std::nullopt;
  }
}

//! Keeps the leading @p key_count columns of the boundaries.
//!
//! The boundaries are sorted on every sort key, so they are also sorted on a leading prefix of
//! them, and SORT_PARTITION compares only the columns the boundaries hold.
void keep_boundary_keys(sort_boundaries& made, std::size_t key_count)
{
  if (!made.table || static_cast<std::size_t>(made.table->num_columns()) <= key_count) { return; }
  auto columns = made.table->release();
  columns.resize(key_count);
  made.table = std::make_unique<cudf::table>(std::move(columns));
}

//! Drops repeated boundary rows.
//!
//! SORT_PARTITION never splits rows that are equal on the boundary keys, so several quantiles
//! that fall inside one run of equal keys give repeated boundaries, and every range between two
//! repeats would be empty. The boundaries are sorted, so dropping adjacent duplicates leaves
//! distinct boundaries, and no range between two boundaries is empty by construction. The first
//! range can still be empty: rows equal to a boundary fall after it, so when the first boundary is
//! the smallest key nothing sorts before it.
//!
//! Repeats only make empty ranges, so an error the task would retry on keeps them: retrying a
//! cross-worker boundary computation would fail the query (see count_repeated_boundaries()).
//!
//! Boundaries that carry equal-key fractions are left alone. There, repeated keys with different
//! fractions are different cuts inside one run of equal keys, and the fractions must stay aligned
//! with the boundary rows.
void drop_repeated_boundaries(sort_boundaries& made,
                              ::cuda::stream_ref stream,
                              ::cuda::mr::device_resource_ref mr)
{
  if (!made.table || made.table->num_rows() == 0) { return; }
  if (!made.equal_key_fractions.empty() || !made.rows.empty()) { return; }
  std::vector<cudf::size_type> all_columns(made.table->num_columns());
  std::iota(all_columns.begin(), all_columns.end(), 0);
  try {
    made.table          = cudf::unique(made.table->view(),
                              all_columns,
                              cudf::duplicate_keep_option::KEEP_FIRST,
                              cudf::null_equality::EQUAL,
                              stream,
                              mr);
    made.num_partitions = static_cast<std::size_t>(made.table->num_rows()) + 1;
  } catch (rmm::out_of_memory const&) {
  } catch (thrust::system_error const& error) {
    if (!is_retryable_launch_error(static_cast<cudaError_t>(error.code().value()))) { throw; }
  }
}

//! The boundaries that cut inside the rows equal to them.
std::size_t count_split_boundaries(std::vector<double> const& fractions)
{
  return static_cast<std::size_t>(std::count_if(
    fractions.begin(), fractions.end(), [](double fraction) { return fraction > 0; }));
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
  std::vector<int32_t> const& indices,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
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
  ::cuda::mr::device_resource_ref mr)
{
  std::vector<int32_t> indices;
  for (std::size_t i = 1; i < parts; ++i) {
    indices.push_back(static_cast<int32_t>(evenly_spaced_row(
      static_cast<std::size_t>(first), static_cast<std::size_t>(rows), i, parts)));
  }
  auto const column = index_column(indices, stream, mr);
  return cudf::gather(sorted, column->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
}

sort_boundaries sirius_physical_sort_sample::local_boundaries(
  cudf::table_view sample_keys,
  std::size_t num_parts,
  cucascade::memory::memory_space* space,
  ::cuda::stream_ref stream)
{
  auto const rows = sample_keys.num_rows();
  // More partitions than key rows would take a key row twice and leave partitions empty.
  num_parts = std::min(num_parts, static_cast<std::size_t>(rows));
  // Single partition — no boundaries needed
  if (num_parts <= 1) { return {}; }
  auto boundaries =
    evenly_spaced(sample_keys, 0, rows, num_parts, stream, space->get_default_allocator());
  if (_split_equal_keys == op::split_equal_keys::no) {
    return {num_parts, std::move(boundaries), {}};
  }

  std::vector<cudf::order> column_order;
  std::vector<cudf::null_order> null_precedence;
  for (auto const& ord : orders) {
    column_order.push_back(to_cudf_order(ord.type));
    null_precedence.push_back(to_cudf_null_order(ord.type, ord.null_order));
  }
  auto fractions = equal_key_fractions(sample_keys,
                                       0,
                                       rows,
                                       num_parts,
                                       boundaries->view(),
                                       column_order,
                                       null_precedence,
                                       stream,
                                       space->get_default_allocator());
  return {num_parts, std::move(boundaries), std::move(fractions)};
}

std::vector<sirius_physical_sort_sample::equal_key_run> sirius_physical_sort_sample::equal_key_runs(
  cudf::table_view sorted,
  cudf::table_view keys,
  std::vector<cudf::order> const& column_order,
  std::vector<cudf::null_order> const& null_precedence,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  auto const count = static_cast<std::size_t>(keys.num_rows());
  if (count == 0) { return {}; }
  auto lo = cudf::lower_bound(sorted, keys, column_order, null_precedence, stream, mr);
  auto hi = cudf::upper_bound(sorted, keys, column_order, null_precedence, stream, mr);
  std::vector<int32_t> run_first(count), run_past(count);
  CUDF_CUDA_TRY(cudaMemcpyAsync(run_first.data(),
                                lo->view().data<int32_t>(),
                                run_first.size() * sizeof(int32_t),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(run_past.data(),
                                hi->view().data<int32_t>(),
                                run_past.size() * sizeof(int32_t),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  std::vector<equal_key_run> runs(count);
  for (std::size_t i = 0; i < count; ++i) {
    runs[i] = {run_first[i], run_past[i]};
  }
  return runs;
}

std::vector<double> sirius_physical_sort_sample::equal_key_fractions(
  cudf::table_view sorted,
  cudf::size_type first,
  cudf::size_type rows,
  std::size_t parts,
  cudf::table_view boundaries,
  std::vector<cudf::order> const& column_order,
  std::vector<cudf::null_order> const& null_precedence,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  if (parts <= 1) { return {}; }
  if (static_cast<std::size_t>(boundaries.num_rows()) != parts - 1) {
    throw internal_exception("Sort sample boundary count does not match its partitions");
  }
  auto const runs = equal_key_runs(sorted, boundaries, column_order, null_precedence, stream, mr);
  std::vector<double> fractions(parts - 1);
  auto const begin = static_cast<std::size_t>(first);
  auto const end   = begin + static_cast<std::size_t>(rows);
  for (std::size_t i = 1; i < parts; ++i) {
    auto const q = evenly_spaced_row(begin, static_cast<std::size_t>(rows), i, parts);
    auto const a = std::max(begin, static_cast<std::size_t>(runs[i - 1].first));
    auto const b = std::min(end, static_cast<std::size_t>(runs[i - 1].past));
    if (a > q || q >= b) {
      throw internal_exception("Sort sample boundary is outside its equal-key run");
    }
    fractions[i - 1] = static_cast<double>(q - a) / static_cast<double>(b - a);
  }
  return fractions;
}

sirius_physical_sort_sample::sirius_physical_sort_sample(sirius_physical_order* order_by,
                                                         op::split_equal_keys split,
                                                         uint64_t sort_sample_bytes,
                                                         uint64_t max_partition_bytes,
                                                         double max_partition_memory_fraction)
  : sirius_physical_sort_sample(order_by->types,
                                copy_orders(order_by->orders),
                                order_by->estimated_cardinality,
                                split,
                                sort_sample_bytes,
                                max_partition_bytes,
                                max_partition_memory_fraction)
{
}

sirius_physical_sort_sample::sirius_physical_sort_sample(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<duckdb::BoundOrderByNode> orders,
  std::size_t estimated_cardinality,
  op::split_equal_keys split,
  uint64_t sort_sample_bytes,
  uint64_t max_partition_bytes,
  double max_partition_memory_fraction)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::SORT_SAMPLE, std::move(types), estimated_cardinality),
    orders(std::move(orders)),
    _split_equal_keys(split),
    _sort_sample_bytes(sort_sample_bytes),
    _max_partition_bytes_override(max_partition_bytes),
    _max_partition_memory_fraction(max_partition_memory_fraction),
    _wake(std::make_shared<pipeline_wake>())
{
}

void sirius_physical_sort_sample::set_cross_worker_boundaries(
  std::shared_ptr<cross_worker_sort_boundaries> hook, uint64_t sample_bytes)
{
  if (boundary_state() != BoundaryState::NOT_DONE) {
    throw std::logic_error(
      "[sirius_physical_sort_sample::set_cross_worker_boundaries] the plan cannot change during "
      "execution");
  }
  _cross_worker_boundaries = std::move(hook);
  _layout->set_cross_worker(_cross_worker_boundaries != nullptr);
  if (_sort_sample_bytes == 0) { _sort_sample_bytes = sample_bytes; }
  if (_cross_worker_boundaries) {
    _cross_worker_boundaries->on_ready([wake = _wake] { wake->schedule(); });
  }
}

void sirius_physical_sort_sample::set_query_lifecycle(exec::query_lifecycle_registry& lifecycle)
{
  std::lock_guard lock{_wake->mutex};
  _wake->target.lifecycle = &lifecycle;
}

void sirius_physical_sort_sample::set_pipeline(std::shared_ptr<pipeline::sirius_pipeline> pipeline)
{
  {
    std::lock_guard lock{_wake->mutex};
    _wake->target.pipeline = pipeline;
    _wake->target.query_id = pipeline->get_query_id();
  }
  sirius_physical_operator::set_pipeline(std::move(pipeline));
}

bool sirius_physical_sort_sample::all_ports_empty()
{
  if (_cross_worker_boundaries && boundary_state() != BoundaryState::DONE) { return false; }
  return sirius_physical_operator::all_ports_empty();
}

void sirius_physical_sort_sample::schedule_next_task()
{
  if (!runs_ahead_of_producer()) { return; }
  if (auto pipeline = get_pipeline()) {
    if (auto* creator = pipeline->get_task_creator()) { creator->schedule(this); }
  }
}

bool sirius_physical_sort_sample::input_backlogged(std::string_view /*port_id*/)
{
  if (!runs_ahead_of_producer() || boundary_state() != BoundaryState::DONE) { return false; }
  auto port_ids = get_port_ids();
  if (port_ids.empty()) { return false; }
  auto* p = get_port(port_ids[0]);
  if (!p || !p->repo || !p->src_pipeline || p->src_pipeline->is_pipeline_finished()) {
    return false;
  }
  std::size_t waiting = 0;
  std::size_t runs    = 0;
  for (std::size_t part = 0; part < p->repo->num_partitions(); ++part) {
    for (auto batch_id : p->repo->get_batch_ids(part)) {
      auto batch = p->repo->get_data_batch_by_id(batch_id, part);
      if (!batch) { continue; }
      // A run that is being moved between tiers is exclusively locked: do not wait for it.
      auto const read_only = batch->try_to_read_only();
      if (!read_only || !read_only->get_data()) { continue; }
      waiting = memory::saturating_add(
        waiting, read_only->get_data()->get_uncompressed_data_size_in_bytes());
      ++runs;
    }
  }
  // A producer task counts as finished before this operator is scheduled for its output, so the
  // request that follows the last of them sees only the parked runs, and every parked run gets
  // a task, each of which schedules this operator again.
  if (runs != 0) {
    auto const created    = p->src_pipeline->get_tasks_created();
    auto const completed  = p->src_pipeline->get_tasks_completed();
    auto const unfinished = created - std::min(created, completed);
    waiting = memory::saturating_add(waiting, memory::saturating_mul(unfinished, waiting / runs));
  }
  return waiting >= _input_backlog_bytes;
}

void sirius_physical_sort_sample::set_boundary_key_count(std::size_t count)
{
  if (count == 0 || count > orders.size()) {
    throw std::invalid_argument("Sort sample boundary key count must be in [1, " +
                                std::to_string(orders.size()) + "], got " + std::to_string(count));
  }
  if (_split_equal_keys == op::split_equal_keys::yes && count != orders.size()) {
    throw std::invalid_argument(
      "Sort sample cannot split equal keys with boundaries on a key prefix: " +
      std::to_string(count) + " of " + std::to_string(orders.size()) + " sort keys");
  }
  _boundary_key_count = count;
}

std::size_t sirius_physical_sort_sample::no_history_peak_memory_estimate(
  input_stats const& stats) const
{
  auto const ordinary = sirius_physical_operator::no_history_peak_memory_estimate(stats);
  // A boundary task that takes no batch. The first holds the key rows on the GPU and their merged
  // copy. None are left for the second, which holds what the hook makes of every process's sample.
  if (stats.type == operator_data_type::INPUT_FREE) {
    auto const shared = _cross_worker_boundaries ? _cross_worker_boundaries->make_peak_bytes() : 0;
    return std::max(ordinary, 2 * _key_sample->host_key_bytes() + shared + boundary_task_bytes);
  }
  if (boundary_state() != BoundaryState::SCHEDULED) { return ordinary; }
  // The boundary task that takes one batch also holds the kept key rows on the GPU twice, copied
  // and merged.
  return memory::saturating_add(ordinary, memory::saturating_mul(_key_sample->host_key_bytes(), 2));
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
  if (state == BoundaryState::SHARED && _cross_worker_boundaries->ready()) {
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
      _layout->add_input_batches(batches.size());
    }
    return input;
  }

  // A boundary task is claimed and in flight.
  if (state == BoundaryState::SCHEDULED || state == BoundaryState::SHARING) { return nullptr; }

  // SHARED: the task that makes the boundaries, once every process's sample is in. It takes no
  // batch.
  if (state == BoundaryState::SHARED) {
    if (!_cross_worker_boundaries->ready()) { return nullptr; }
    // A sharing that failed fails the query from here, where no GPU memory is waited for.
    _cross_worker_boundaries->throw_if_failed();
    _boundary_state.store(BoundaryState::SCHEDULED, std::memory_order_release);
    return std::make_unique<input_free_operator_data>(0);
  }

  // NOT_DONE: the first boundary task. Its sample is the key rows handed over.
  auto port_ids = get_port_ids();
  if (port_ids.empty()) { return nullptr; }

  auto* p = get_port(port_ids[0]);
  if (!p || !p->repo) { return nullptr; }
  if (!boundary_input_ready(*p)) { return nullptr; }

  // With a cross-worker hook it takes no batch, and runs with no input at all, since the other
  // processes wait for this one's sample. The batches stay in the port, where they can be
  // spilled, until the boundaries are made.
  if (_cross_worker_boundaries) {
    _boundary_state.store(BoundaryState::SHARING, std::memory_order_release);
    return std::make_unique<input_free_operator_data>(0);
  }

  // Without one it takes one batch.
  std::vector<std::shared_ptr<::cucascade::data_batch>> input_batch;
  if (auto batch = p->repo->pop_next_data_batch()) {
    _layout->add_input_batches(1);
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
    if (summary.projection) {
      sizing.est_source            = "projected";
      sizing.estimated_total_bytes = std::max(summary.projection->bytes, summary.bytes);
    } else if (summary.rows > 0 && estimated_cardinality > 0) {
      sizing.est_source   = "planner";
      sizing.from_planner = true;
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

  sizing.estimated_total_rows = rows_for_sizing;
  auto const available_memory = space.get_available_memory(stream);
  // In a distributed sort a planner estimate covers every worker's input.
  auto const planner_estimate =
    !summary.upstream_finished &&
    (sizing.from_planner || (summary.projection && summary.projection->planner_derived));
  auto const choice = choose_sort_ranges(
    {.total_bytes         = sizing.estimated_total_bytes,
     .total_rows          = rows_for_sizing,
     .sample_rows         = summary.rows,
     .avg_batch_bytes     = summary.batches == 0 ? 0 : summary.bytes / summary.batches,
     .gpu_limit_bytes     = space.get_max_memory(),
     .gpu_available_bytes = available_memory,
     .max_range_bytes     = _max_partition_bytes_override,
     .memory_fraction     = _max_partition_memory_fraction,
     .estimate_workers =
       _cross_worker_boundaries && planner_estimate ? _range_policy.num_workers : 1,
     .policy = _range_policy});
  sizing.target_range_bytes = choice.target_range_bytes;
  sizing.num_parts          = choice.num_ranges;
  sizing.rule               = choice.rule;
  SIRIUS_LOG_DEBUG(
    "Sort sample: est_source={}, complete_input={}, sample_rows={}, sample_bytes={}, "
    "bytes_for_sizing={}, rows_for_sizing={}, available_memory={}, gpu_limit={}, "
    "max_partition_bytes={}, num_partitions={}, rule={}, auto_sizing={}",
    sizing.est_source,
    summary.complete_input,
    summary.rows,
    summary.bytes,
    sizing.estimated_total_bytes,
    rows_for_sizing,
    available_memory,
    space.get_max_memory(),
    sizing.target_range_bytes,
    sizing.num_parts,
    sizing.rule,
    _range_policy.auto_sizing);
  return sizing;
}

void sirius_physical_sort_sample::set_boundaries_without_sample(range_sample_stats stats)
{
  stats.num_ranges          = 1;
  stats.repeated_boundaries = 0;
  stats.split_equal_keys    = equal_key_fractions_enabled();
  _layout->set_partitions(1, nullptr, {}, stats);
  _boundary_state.store(BoundaryState::DONE, std::memory_order_release);
}

void sirius_physical_sort_sample::set_boundaries(sample_summary const& summary,
                                                 range_sizing const& sizing,
                                                 key_order const& keys,
                                                 std::vector<cudf::table_view> const& key_tables,
                                                 std::size_t stride,
                                                 cucascade::memory::memory_space& space,
                                                 ::cuda::stream_ref stream)
{
  range_sample_stats stats{.complete_input        = summary.complete_input,
                           .sample_batches        = summary.batches,
                           .sample_rows           = summary.rows,
                           .sample_stride         = stride,
                           .sample_bytes          = summary.bytes,
                           .estimated_total_bytes = sizing.estimated_total_bytes,
                           .est_source            = sizing.est_source,
                           .target_range_bytes    = sizing.target_range_bytes};
  if (key_tables.empty()) {
    set_boundaries_without_sample(stats);
    return;
  }
  auto const merged_keys = merged_key_rows(
    key_tables, keys.column_order, keys.null_precedence, stream, space.get_default_allocator());
  cudf::table_view const sort_keys_view = merged_keys ? merged_keys->view() : key_tables.front();
  auto const sample_key_rows            = static_cast<std::size_t>(sort_keys_view.num_rows());
  auto made = local_boundaries(sort_keys_view, sizing.num_parts, &space, stream);
  keep_boundary_keys(made, boundary_key_count());
  // Counted before they are dropped.
  stats.repeated_boundaries = count_repeated_boundaries(made, stream);
  drop_repeated_boundaries(made, stream, space.get_default_allocator());
  // partition boundaries may be read on another stream as soon as the layout is ready.
  stream.sync();
  stats.sample_key_rows  = sample_key_rows;
  stats.num_ranges       = made.num_partitions;
  stats.split_equal_keys = equal_key_fractions_enabled();
  stats.split_boundaries = count_split_boundaries(made.equal_key_fractions);

  // sort_partition runs in the same gpu_pipeline_task immediately after execute() returns, so
  // the layout is ready before partition runs.
  _layout->set_partitions(made.num_partitions,
                          std::move(made.table),
                          std::move(made.equal_key_fractions),
                          stats,
                          std::move(made.rows));
  _boundary_state.store(BoundaryState::DONE, std::memory_order_release);
}

void sirius_physical_sort_sample::share_sample(sample_summary const& summary,
                                               range_sizing const& sizing,
                                               key_order const& keys,
                                               std::vector<cudf::table_view> const& key_tables,
                                               std::size_t stride,
                                               cucascade::memory::memory_space& space,
                                               ::cuda::stream_ref stream)
{
  range_sample_stats stats{.complete_input        = summary.complete_input,
                           .sample_batches        = summary.batches,
                           .sample_rows           = summary.rows,
                           .sample_stride         = stride,
                           .sample_bytes          = summary.bytes,
                           .estimated_total_bytes = sizing.estimated_total_bytes,
                           .est_source            = sizing.est_source,
                           .target_range_bytes    = sizing.target_range_bytes};
  exchange::input_estimate input;
  exchange::input_size const estimate{sizing.estimated_total_bytes, sizing.estimated_total_rows};
  if (sizing.from_planner || (summary.projection && summary.projection->planner_derived)) {
    input.local   = {summary.bytes, summary.rows};
    input.planner = estimate;
  } else {
    input.local = estimate;
    if (!summary.upstream_finished) { input.observed_rows = summary.rows; }
  }
  // Empty senders contribute zero but still need their local target to size incoming rows.
  cross_worker_sort_boundaries::request request{.sample_keys         = {},
                                                .sample_bytes        = summary.bytes,
                                                .target_sample_bytes = _sort_sample_bytes,
                                                .num_parts           = sizing.num_parts,
                                                .telemetry           = batch_telemetry(),
                                                .split_equal_keys   = equal_key_fractions_enabled(),
                                                .input              = input,
                                                .target_range_bytes = sizing.target_range_bytes,
                                                .plan_rows          = estimated_cardinality};
  auto const merged_keys = merged_key_rows(
    key_tables, keys.column_order, keys.null_precedence, stream, space.get_default_allocator());
  if (!key_tables.empty()) {
    request.sample_keys = merged_keys ? merged_keys->view() : key_tables.front();
  }
  _cross_worker_boundaries->share(request, stream);
  stats.sample_key_rows = static_cast<std::size_t>(request.sample_keys.num_rows());
  _shared_sample_stats  = stats;
}

void sirius_physical_sort_sample::set_shared_boundaries(cucascade::memory::memory_space& space,
                                                        ::cuda::stream_ref stream)
{
  auto made = _cross_worker_boundaries->make(stream);
  keep_boundary_keys(made, boundary_key_count());
  auto stats = _shared_sample_stats;
  // Counted before they are dropped.
  stats.repeated_boundaries = count_repeated_boundaries(made, stream);
  drop_repeated_boundaries(made, stream, space.get_default_allocator());
  // partition boundaries may be read on another stream as soon as the layout is ready.
  stream.sync();
  stats.num_ranges       = made.num_partitions;
  stats.split_equal_keys = equal_key_fractions_enabled();
  stats.split_boundaries = count_split_boundaries(made.equal_key_fractions);
  // The range exchange's source holds what the other processes send until the layout is ready,
  // which is also what sort_partition checks: it never cuts a batch before that.
  _layout->set_partitions(made.num_partitions,
                          std::move(made.table),
                          std::move(made.equal_key_fractions),
                          stats,
                          std::move(made.rows));
  _boundary_state.store(BoundaryState::DONE, std::memory_order_release);
}

std::unique_ptr<operator_data> sirius_physical_sort_sample::execute(const operator_data& input_data,
                                                                    ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_sort_sample::execute"};
  // The boundary tasks of an operator with a cross-worker hook take no batch.
  auto const* no_input = dynamic_cast<const input_free_operator_data*>(&input_data);
  auto const* input =
    no_input ? nullptr : &dynamic_cast<const pipelineable_operator_data&>(input_data);
  auto const pass_on = [&]() -> std::unique_ptr<operator_data> {
    schedule_next_task();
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
  if (_cross_worker_boundaries) {
    if (!no_input) {
      throw internal_exception(
        "[sort_sample] a batch reached a SORT_SAMPLE that takes its boundaries from every process "
        "before they were made");
    }
    // The second task: every process's sample is in.
    if (state == BoundaryState::SCHEDULED) {
      set_shared_boundaries(no_input->get_gpu_memory_space(), stream);
      auto const duration = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - start);
      auto const* boundaries = _layout->partition_boundaries();
      SIRIUS_LOG_DEBUG("Sort sample: computed {} partitions with {} boundaries in {:.2f} ms",
                       _layout->num_partitions(),
                       boundaries ? boundaries->num_rows() : 0,
                       duration.count() / 1000.0);
      return pass_on();
    }
    if (state != BoundaryState::SHARING) {
      throw internal_exception(
        "[sort_sample] distributed boundary task executed in {} without a task claim",
        state == BoundaryState::SHARED ? "SHARED" : "NOT_DONE");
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
    summary.projection = pipeline::estimate_port_total_input_bytes(*this, port_ids[0]);
  }
  auto const sizing = size_ranges(summary, *space, stream);
  if (_cross_worker_boundaries) {
    // The first task: gives this process's sample and ends, without waiting for the others'.
    share_sample(summary, sizing, keys, sample.tables, sample.stride, *space, stream);
    _key_sample->close();
    _key_sample->clear();
    _boundary_state.store(BoundaryState::SHARED, std::memory_order_release);
    // Every process's sample may be in already: the hook's wake-up then found this task still
    // claimed, and asked for nothing.
    if (_cross_worker_boundaries->ready()) { _wake->schedule(); }
    auto const duration = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::high_resolution_clock::now() - start);
    SIRIUS_LOG_DEBUG("Sort sample: shared {} key rows in {:.2f} ms",
                     _shared_sample_stats.sample_key_rows,
                     duration.count() / 1000.0);
    return pass_on();
  }
  set_boundaries(summary, sizing, keys, sample.tables, sample.stride, *space, stream);
  _key_sample->close();
  _key_sample->clear();

  auto end               = std::chrono::high_resolution_clock::now();
  auto duration          = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
  auto const* boundaries = _layout->partition_boundaries();
  SIRIUS_LOG_DEBUG("Sort sample: computed {} partitions with {} boundaries in {:.2f} ms",
                   _layout->num_partitions(),
                   boundaries ? boundaries->num_rows() : 0,
                   duration.count() / 1000.0);

  return pass_on();
}

}  // namespace op
}  // namespace sirius
