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

#include "op/sirius_physical_concat.hpp"

#include "data/data_batch_utils.hpp"
#include "log/logging.hpp"
#include "op/merge/gpu_merge_impl.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "telemetry/nvtx.hpp"

#include <limits>

namespace sirius {
namespace op {

sirius_physical_concat::sirius_physical_concat(duckdb::vector<sirius::logical_type> types,
                                               std::size_t estimated_cardinality,
                                               bool concat_all,
                                               uint64_t concat_batch_bytes)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::CONCAT, std::move(types), estimated_cardinality)
{
  _concat_all         = concat_all;
  _concat_batch_bytes = concat_batch_bytes;
}

std::optional<std::vector<uint64_t>> sirius_physical_concat::plan_pull_for_partition(
  ::cucascade::shared_data_repository& repo,
  std::size_t partition_idx,
  bool pipeline_finished) const
{
  auto batch_ids = repo.get_batch_ids(partition_idx);
  if (batch_ids.empty()) { return std::nullopt; }

  // A concat-all group is the whole partition, so it can only form once the source is done.
  if (_concat_all && !pipeline_finished) { return std::nullopt; }

  std::vector<uint64_t> group;
  std::size_t total_batch_size = 0;
  std::size_t total_rows       = 0;
  constexpr auto row_limit = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  // A partition that may split is packed by actual rows in execute().
  bool const may_split = _concat_all && _before_split;
  for (auto const batch_id : batch_ids) {
    auto batch_idle  = repo.get_data_batch_by_id(batch_id, partition_idx);
    auto const stats = get_batch_rows_and_bytes(*batch_idle);
    if (stats.rows.has_value() && !may_split) {
      if (*stats.rows > row_limit - total_rows) {
        if (!_concat_all && !group.empty()) { return group; }
        throw std::overflow_error("CONCAT partition exceeds the cuDF row-count limit");
      }
      total_rows += *stats.rows;
    }
    // Unknown row counts are checked against the actual tables after preparation. The byte count
    // is the decoded size: a compressed batch occupies a fraction of what the task will decode.
    total_batch_size = memory::saturating_add(total_batch_size, stats.bytes);
    if (!_concat_all && total_batch_size > _concat_batch_bytes) {
      // The accumulated group is complete; the overflowing batch seeds the next group.
      if (!group.empty()) { return group; }
      // The first batch alone exceeds the threshold. Release it as a single-batch group unless
      // it is the only batch and more data may still arrive.
      if (pipeline_finished || batch_ids.size() > 1) { return std::vector<uint64_t>{batch_id}; }
      return std::nullopt;
    }
    group.push_back(batch_id);
  }

  // The whole partition fits under the threshold: keep accumulating until the source is done.
  if (!pipeline_finished) { return std::nullopt; }
  return group;
}

std::optional<task_creation_hint> sirius_physical_concat::get_next_task_hint()
{
  std::lock_guard<std::mutex> lg(lock);

  if (ports.size() != 1) {
    throw std::runtime_error("sirius_physical_concat: there should be only one port");
  }

  auto const port_ptr          = ports.begin()->second;
  bool const pipeline_finished = is_source_pipeline_finished();

  // If the source pipeline is done, we're ready to process whatever data remains
  if (pipeline_finished) {
    if (port_ptr->repo->total_size() > 0) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
    return std::nullopt;
  }

  if (_concat_all) {
    // if we need to concat all then we need to wait for the pipeline to be finished
    return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                              &(port_ptr->src_pipeline->get_operators()[0].get())};
  }

  // Source pipeline still running — fire early only if some partition already holds a group
  // that get_next_task_input_data would release.
  for (std::size_t i = 0; i < port_ptr->repo->num_partitions(); i++) {
    if (plan_pull_for_partition(*port_ptr->repo, i, /*pipeline_finished=*/false)) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
  }

  // Not enough data yet — wait for more from the source pipeline
  return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                            &(port_ptr->src_pipeline->get_operators()[0].get())};
}

std::unique_ptr<operator_data> sirius_physical_concat::get_next_task_input_data()
{
  std::lock_guard<std::mutex> lg(lock);

  // assert that there is only one port
  if (ports.size() != 1) {
    throw std::runtime_error("sirius_physical_concat: there should be only one port");
  }

  auto const port_ptr          = ports.begin()->second;
  bool const pipeline_finished = is_source_pipeline_finished();

  // Pull from the first partition where the group-forming policy releases a group.
  for (std::size_t i = 0; i < port_ptr->repo->num_partitions(); i++) {
    auto plan = plan_pull_for_partition(*port_ptr->repo, i, pipeline_finished);
    if (!plan) { continue; }
    auto const placement = this->placement();
    std::vector<std::shared_ptr<::cucascade::data_batch>> input_batch;
    input_batch.reserve(plan->size());
    _input_claimed = true;
    for (auto const batch_id : *plan) {
      input_batch.push_back(port_ptr->repo->pop_data_batch_by_id(batch_id, i));
    }
    if (_unsunk_groups.size() <= i) { _unsunk_groups.resize(i + 1, 0); }
    ++_unsunk_groups[i];
    // Preserve the existing partition placement for the downstream consumer.
    return std::make_unique<partitioned_operator_data>(std::move(input_batch), i, *placement);
  }
  return nullptr;
}

std::unique_ptr<operator_data> sirius_physical_concat::execute(const operator_data& input_data,
                                                               ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_concat::execute"};
  auto partitioned_input_data = dynamic_cast<const partitioned_operator_data*>(&input_data);
  if (partitioned_input_data == nullptr) {
    throw std::runtime_error(
      "sirius_physical_concat: input_data is not a partitioned_operator_data");
  }
  const auto& input_batches = partitioned_input_data->get_read_only_batches();
  // CONCAT coalesces one partition at a time, so its input is always indexed; unindexed data
  // would silently collapse every partition into slot 0.
  auto const partition_idx_opt = partitioned_input_data->get_partition_idx();
  if (!partition_idx_opt.has_value()) {
    throw std::runtime_error("sirius_physical_concat: input_data carries no partition index");
  }
  auto partition_idx   = *partition_idx_opt;
  auto const placement = this->placement();
  if (input_batches.empty()) {
    return std::make_unique<partitioned_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{}, partition_idx, *placement);
  }

  cucascade::memory::memory_space* space = input_batches[0].get_memory_space();
  if (space == nullptr) { throw std::runtime_error("sirius_physical_concat: space is nullptr"); }
  // Validate the actual GPU tables even when callers supply plain partitioned_operator_data
  // or a representation had no row-count metadata during group selection.
  constexpr auto row_limit = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  bool const may_split     = _concat_all && _before_split;
  std::size_t const chunk_rows = may_split ? _max_chunk_rows : row_limit;
  // The first input batch of each output batch. A split closes a chunk before the batch that
  // would take it past chunk_rows.
  std::vector<std::size_t> chunk_starts{0};
  std::size_t rows = 0;
  for (std::size_t i = 0; i < input_batches.size(); ++i) {
    auto const& batch = input_batches[i];
    if (batch.get_memory_space() != space) {
      throw std::runtime_error("CONCAT input was not prepared on one memory space");
    }
    auto const batch_rows = static_cast<std::size_t>(get_cudf_table_view(batch).num_rows());
    if (rows + batch_rows > chunk_rows) {
      if (!may_split) {
        throw std::overflow_error("CONCAT partition exceeds the cuDF row-count limit");
      }
      if (i > chunk_starts.back()) {
        chunk_starts.push_back(i);
        rows = 0;
      }
    }
    rows += batch_rows;
  }
  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(chunk_starts.size());
  for (std::size_t c = 0; c < chunk_starts.size(); ++c) {
    auto const begin = chunk_starts[c];
    auto const end   = c + 1 < chunk_starts.size() ? chunk_starts[c + 1] : input_batches.size();
    if (end - begin == 1) {
      // Forward the owned input batch (idle at park); no read lock carried.
      output_batches.push_back(partitioned_input_data->get_data_batches()[begin]);
    } else if (chunk_starts.size() == 1) {
      output_batches.push_back(
        gpu_merge_impl::concat(input_batches, stream, *space, batch_telemetry()));
    } else {
      std::vector<cucascade::read_only_data_batch> const chunk(input_batches.begin() + begin,
                                                               input_batches.begin() + end);
      output_batches.push_back(gpu_merge_impl::concat(chunk, stream, *space, batch_telemetry()));
    }
  }
  if (output_batches.size() > 1) {
    SIRIUS_LOG_INFO("CONCAT id {}: split partition {} into {} batches of at most {} rows",
                    get_operator_id(),
                    partition_idx,
                    output_batches.size(),
                    chunk_rows);
  }
  return std::make_unique<partitioned_operator_data>(output_batches, partition_idx, *placement);
}

void sirius_physical_concat::sink(const operator_data& output_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_concat::sink"};
  auto partitioned_output_data = dynamic_cast<const partitioned_operator_data*>(&output_data);
  if (partitioned_output_data == nullptr) {
    throw std::runtime_error("CONCAT sink requires partitioned output data");
  }
  auto const partition_idx_opt = partitioned_output_data->get_partition_idx();
  if (!partition_idx_opt.has_value()) {
    throw std::runtime_error("sirius_physical_concat: output_data carries no partition index");
  }
  auto partition_idx         = *partition_idx_opt;
  auto const& output_batches = partitioned_output_data->get_data_batches();
  // The consumer learns of a split before its first batch arrives, so it waits for all of them.
  if (output_batches.size() > 1 && _concat_all && _before_split) { _before_split(); }
  for (auto& batch : output_batches) {
    for (auto& next_port_info : next_port_after_sink) {
      next_port_info.next_operator->push_data_batch_partitioned(
        next_port_info.next_operator_port_name, batch, partition_idx);
    }
  }
  // Consumers poll partition_output_complete under their own mutex, so pushing under `lock`
  // could deadlock. Retire the claim only after every push has landed.
  std::lock_guard<std::mutex> lg(lock);
  if (partition_idx < _unsunk_groups.size() && _unsunk_groups[partition_idx] > 0) {
    --_unsunk_groups[partition_idx];
  }
}

bool sirius_physical_concat::partition_output_complete(std::size_t partition_idx)
{
  std::unique_lock<std::mutex> lg(lock, std::try_to_lock);
  if (!lg.owns_lock() || ports.size() != 1) { return false; }
  auto const port_ptr = ports.begin()->second;
  // Check the source first: once it has finished, nothing new reaches the input repository.
  if (!is_source_pipeline_finished() || port_ptr->repo == nullptr) { return false; }
  if (partition_idx >= port_ptr->repo->num_partitions() ||
      port_ptr->repo->size(partition_idx) != 0) {
    return false;
  }
  return partition_idx >= _unsunk_groups.size() || _unsunk_groups[partition_idx] == 0;
}

bool concat_partition_output_complete(sirius_physical_operator::port const& port,
                                      std::size_t partition_idx)
{
  if (!port.src_pipeline) { return false; }
  auto* const producer = port.src_pipeline->get_sink().get();
  if (producer == nullptr || producer->type != SiriusPhysicalOperatorType::CONCAT ||
      port.src_pipeline->get_source().get() != producer) {
    return false;
  }
  return producer->Cast<sirius_physical_concat>().partition_output_complete(partition_idx);
}

std::string sirius_physical_concat::get_name() const { return "CONCAT"; }

bool sirius_physical_concat::is_source() const { return true; }

bool sirius_physical_concat::is_sink() const { return true; }

MemoryBarrierType sirius_physical_concat::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  using T = SiriusPhysicalOperatorType;
  if (producer.type == T::PARTITION || producer.type == T::UNGROUPED_AGGREGATE ||
      producer.type == T::TOP_N || producer.type == T::SORT_PARTITION) {
    return MemoryBarrierType::PARTIAL;
  }
  return sirius_physical_operator::input_barrier_for(producer);
}

void sirius_physical_concat::allow_build_split(std::function<void()> before_split,
                                               std::size_t max_chunk_rows)
{
  std::lock_guard<std::mutex> lg(lock);
  if (_input_claimed) {
    throw std::logic_error("CONCAT split allowed after the first input claim");
  }
  _before_split   = std::move(before_split);
  _max_chunk_rows = max_chunk_rows;
}

void sirius_physical_concat::set_concat_all(bool concat_all)
{
  std::lock_guard<std::mutex> lg(lock);
  if (_input_claimed && _concat_all != concat_all) {
    throw std::logic_error("CONCAT requirement changed after the first input claim");
  }
  _concat_all = concat_all;
}

std::size_t sirius_physical_concat::no_history_peak_memory_estimate(
  const op::input_stats& stats) const
{
  if (stats.num_batches <= 1) { return 0; }
  return stats.bytes;
}

}  // namespace op
}  // namespace sirius
