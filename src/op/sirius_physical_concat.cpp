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
#include "op/sirius_physical_hash_join.hpp"
#include "pipeline/sirius_pipeline.hpp"

#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <bit>
#include <string>

namespace sirius {
namespace op {

sirius_physical_concat::sirius_physical_concat(duckdb::vector<sirius::logical_type> types,
                                               std::size_t estimated_cardinality,
                                               sirius_physical_operator* downstream_join,
                                               bool is_build,
                                               uint64_t concat_batch_bytes)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::CONCAT, std::move(types), estimated_cardinality)
{
  _is_build           = is_build;
  _concat_batch_bytes = concat_batch_bytes;
  // `downstream_join` (the HJ/NLJ this CONCAT feeds — not the tree parent) picks
  // `_concat_all` and is stashed for the legacy converter's destination lookup.
  _downstream_join = downstream_join;
  if (downstream_join->type == SiriusPhysicalOperatorType::HASH_JOIN) {
    auto hash_join = dynamic_cast<sirius_physical_hash_join*>(downstream_join);
    if (hash_join->join_type == duckdb::JoinType::LEFT ||
        hash_join->join_type == duckdb::JoinType::ANTI ||
        hash_join->join_type == duckdb::JoinType::SEMI) {
      // if the join type is left or anti, then we need to concat all the batches into one batch for
      // the build side
      _concat_all = is_build;
    } else if (hash_join->is_right_family()) {
      // if the join type is right or right anti, then we need to concat all the batches into one
      // batch for the probe side
      _concat_all = !is_build;
    } else if (hash_join->join_type == duckdb::JoinType::INNER ||
               hash_join->join_type == duckdb::JoinType::MARK) {
      _concat_all = false;
    } else if (hash_join->join_type == duckdb::JoinType::OUTER) {
      _concat_all = true;
    } else {
      throw std::runtime_error("sirius_physical_concat: unsupported join type: " +
                               duckdb::JoinTypeToString(hash_join->join_type));
    }
  } else if (downstream_join->type == SiriusPhysicalOperatorType::NESTED_LOOP_JOIN) {
    _concat_all = false;
  } else {
    throw std::runtime_error("sirius_physical_concat: downstream_join is not a hash/nlj: " +
                             SiriusPhysicalOperatorToString(downstream_join->type));
  }
}

namespace {

uint64_t batch_bytes(const cucascade::read_only_data_batch& ro)
{
  auto const* data = ro.get_data();
  return data ? static_cast<uint64_t>(data->get_size_in_bytes()) : 0;
}

}  // namespace

sirius_physical_operator::port* sirius_physical_concat::single_port_locked() const
{
  if (ports.size() != 1) {
    throw std::runtime_error("sirius_physical_concat: there should be only one port");
  }
  return ports.begin()->second;
}

std::optional<std::pair<size_t, uint64_t>> sirius_physical_concat::find_sized_batch_locked() const
{
  auto* repo = single_port_locked()->repo;
  for (size_t i = 0; i < repo->num_partitions(); i++) {
    for (auto batch_id : repo->get_batch_ids(i)) {
      auto batch_idle = repo->get_data_batch_by_id(batch_id, i);
      if (!batch_idle) { continue; }
      // Non-blocking: a batch another reader holds is skipped rather than waited on under `lock`.
      auto batch_ro = batch_idle->try_to_read_only();
      if (batch_ro && batch_bytes(*batch_ro) >= _concat_batch_bytes) {
        return std::make_pair(i, batch_id);
      }
    }
  }
  return std::nullopt;
}

sirius_physical_concat::small_group sirius_physical_concat::plan_small_group_locked(
  size_t partition_idx) const
{
  auto* repo     = single_port_locked()->repo;
  auto batch_ids = repo->get_batch_ids(partition_idx);
  small_group group;
  uint64_t total_batch_size = 0;
  for (auto batch_id : batch_ids) {
    auto batch_idle = repo->get_data_batch_by_id(batch_id, partition_idx);
    auto batch_ro   = batch_idle->to_read_only();
    total_batch_size += batch_bytes(batch_ro);
    if (total_batch_size > _concat_batch_bytes) {
      // This batch overflows the target. An oversized first batch is pulled alone; otherwise the
      // overflowing batch stays queued. Either way the group is complete iff a batch stays queued.
      if (group.batch_ids.empty()) { group.batch_ids.push_back(batch_id); }
      group.complete = batch_ids.size() > group.batch_ids.size();
      return group;
    }
    group.batch_ids.push_back(batch_id);
  }
  return group;
}

std::optional<task_creation_hint> sirius_physical_concat::get_next_task_hint()
{
  std::lock_guard<std::mutex> lg(lock);

  auto port_ptr          = single_port_locked();
  bool pipeline_finished = port_ptr->src_pipeline && port_ptr->src_pipeline->is_pipeline_finished();

  // If the source pipeline is done, we're ready to process whatever data remains
  if (pipeline_finished) {
    if (port_ptr->repo->total_size() > 0) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
    return std::nullopt;
  } else if (_concat_all) {
    // if we need to concat all then we need to wait for the pipeline to be finished
    return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                              &(port_ptr->src_pipeline->get_operators()[0].get())};
  }

  // A sized batch is a complete output by itself, even when alone in its partition. The claim
  // (get_next_task_input_data) pops exactly this kind of batch first, so hint and claim agree.
  if (sized_forwarding_active_locked() && find_sized_batch_locked()) {
    return task_creation_hint{TaskCreationHint::READY, this};
  }

  // Source pipeline still running — check if there is enough data to fire a task early.
  // "Enough" means: for some partition, the cumulative grouping would pull a group of batches AND
  // there would still be at least one batch left in that partition afterward.
  for (size_t i = 0; i < port_ptr->repo->num_partitions(); i++) {
    if (plan_small_group_locked(i).complete) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
  }

  // Not enough data yet — wait for more from the source pipeline
  return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                            &(port_ptr->src_pipeline->get_operators()[0].get())};
}

std::unique_ptr<operator_data> sirius_physical_concat::get_next_task_input_data()
{
  // iterate through all the partition and pull
  std::lock_guard<std::mutex> lg(lock);

  auto port_ptr = single_port_locked();

  // Claim rule with sized-batch forwarding on, !concat_all, and the source pipeline still running
  // (a port with no source pipeline counts as finished), matching get_next_task_hint:
  //   1. scan ALL partitions for a sized batch (>= _concat_batch_bytes) and pop the first one
  //      found, alone;
  //   2. otherwise take the first partition's small group only if it is "complete" (a batch stays
  //      queued after the pull) — an undersized group is never flushed while upstream runs;
  //   3. otherwise claim nothing.
  // Once the pipeline finishes, the end-of-input grouping below applies unchanged.
  bool const upstream_running =
    port_ptr->src_pipeline && !port_ptr->src_pipeline->is_pipeline_finished();
  if (sized_forwarding_active_locked() && upstream_running) {
    std::vector<std::shared_ptr<::cucascade::data_batch>> input_batch;
    if (auto sized = find_sized_batch_locked()) {
      auto [partition_idx, batch_id] = *sized;
      input_batch.push_back(port_ptr->repo->pop_data_batch_by_id(batch_id, partition_idx));
      return std::make_unique<partitioned_operator_data>(std::move(input_batch), partition_idx);
    }
    for (size_t i = 0; i < port_ptr->repo->num_partitions(); i++) {
      auto group = plan_small_group_locked(i);
      if (!group.complete) { continue; }
      for (auto batch_id : group.batch_ids) {
        input_batch.push_back(port_ptr->repo->pop_data_batch_by_id(batch_id, i));
      }
      return std::make_unique<partitioned_operator_data>(std::move(input_batch), i);
    }
    return nullptr;
  }

  for (size_t i = 0; i < port_ptr->repo->num_partitions(); i++) {
    std::vector<std::shared_ptr<::cucascade::data_batch>> input_batch;
    // get all the batch ids from the partition
    auto batch_ids = port_ptr->repo->get_batch_ids(i);
    if (sized_forwarding_active_locked()) {
      // End of input: pop a sized (>= target) batch alone, skipping queued smaller ones: the HJ
      // consumer has no ordered-delivery requirement on this path. The grouping below then sees
      // only small batches.
      for (auto& batch_id : batch_ids) {
        auto batch_idle = port_ptr->repo->get_data_batch_by_id(batch_id, i);
        auto batch_ro   = batch_idle->try_to_read_only();
        if (batch_ro && batch_bytes(*batch_ro) >= _concat_batch_bytes) {
          input_batch.push_back(port_ptr->repo->pop_data_batch_by_id(batch_id, i));
          return std::make_unique<partitioned_operator_data>(std::move(input_batch), i);
        }
      }
    }
    size_t total_batch_size = 0;
    for (auto& batch_id : batch_ids) {
      auto batch_idle = port_ptr->repo->get_data_batch_by_id(batch_id, i);
      auto batch_ro   = batch_idle->to_read_only();
      auto batch_size = batch_ro.get_data()->get_size_in_bytes();
      total_batch_size += batch_size;
      // Check if the batch size is already exceed the threshold
      if (!_concat_all && total_batch_size > _concat_batch_bytes) {
        // if the batch size is already exceed the threshold, then we need to return the batch right
        // away
        if (input_batch.size() == 0) {
          // this mean that there is a batch that is bigger than the threshold, then we just output
          // that batch right away
          auto popped_batch = port_ptr->repo->pop_data_batch_by_id(batch_id, i);
          input_batch.push_back(std::move(popped_batch));
        }
        break;
      } else {
        // if the batch size does not exceed the threshold, then we need to add the batch to the
        // input batch
        auto popped_batch = port_ptr->repo->pop_data_batch_by_id(batch_id, i);
        input_batch.push_back(std::move(popped_batch));
      }
    }
    if (input_batch.size() != 0) {
      return std::make_unique<partitioned_operator_data>(std::move(input_batch), i);
    }
  }
  return nullptr;
}

std::unique_ptr<operator_data> sirius_physical_concat::execute(const operator_data& input_data,
                                                               rmm::cuda_stream_view stream)
{
  nvtx3::scoped_range nvtx_range{"sirius_physical_concat::execute"};
  auto partitioned_input_data = dynamic_cast<const partitioned_operator_data*>(&input_data);
  if (partitioned_input_data == nullptr) {
    throw std::runtime_error(
      "sirius_physical_concat: input_data is not a partitioned_operator_data");
  }
  const auto& input_batches = partitioned_input_data->get_read_only_batches();
  auto partition_idx        = partitioned_input_data->get_partition_idx();
  if (input_batches.empty()) {
    return std::make_unique<partitioned_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{}, partition_idx);
  }

  cucascade::memory::memory_space* space = input_batches[0].get_memory_space();
  if (space == nullptr) { throw std::runtime_error("sirius_physical_concat: space is nullptr"); }

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(1);
  if (input_batches.size() == 1) {
    auto const out_bytes = batch_bytes(input_batches[0]);
    auto copy            = input_batches[0];
    auto output          = cucascade::data_batch::to_idle(std::move(copy));
    output_batches.push_back(std::move(output));
    _forwarded_tasks.fetch_add(1, std::memory_order_relaxed);
    record_output_size(out_bytes);
  } else {
    uint64_t in_bytes = 0;
    for (auto const& ro : input_batches) {
      in_bytes += batch_bytes(ro);
    }
    auto merged_batch  = gpu_merge_impl::concat(input_batches, stream, *space, batch_telemetry());
    uint64_t out_bytes = 0;
    if (merged_batch) { out_bytes = batch_bytes(merged_batch->to_read_only()); }
    output_batches.push_back(std::move(merged_batch));
    _concat_tasks.fetch_add(1, std::memory_order_relaxed);
    _concat_input_batches.fetch_add(input_batches.size(), std::memory_order_relaxed);
    _bytes_copied.fetch_add(in_bytes, std::memory_order_relaxed);
    record_output_size(out_bytes);
  }
  return std::make_unique<partitioned_operator_data>(output_batches, partition_idx);
}

void sirius_physical_concat::sink(const operator_data& output_data, rmm::cuda_stream_view stream)
{
  nvtx3::scoped_range nvtx_range{"sirius_physical_concat::sink"};
  auto partitioned_output_data = dynamic_cast<const partitioned_operator_data*>(&output_data);
  auto partition_idx           = partitioned_output_data->get_partition_idx();
  for (auto& batch : partitioned_output_data->get_data_batches()) {
    for (auto& next_port_info : next_port_after_sink) {
      auto partition_consumer_op =
        dynamic_cast<sirius_physical_partition_consumer_operator*>(next_port_info.next_operator);
      if (partition_consumer_op) {
        partition_consumer_op->push_data_batch_partitioned(
          next_port_info.next_operator_port_name, batch, partition_idx);
      } else {
        throw std::runtime_error(
          "sirius_physical_concat::sink(): Next operator is not a partition consumer operator: " +
          SiriusPhysicalOperatorToString(next_port_info.next_operator->type));
      }
    }
  }
}

std::string sirius_physical_concat::get_name() const { return "CONCAT"; }

bool sirius_physical_concat::is_source() const { return true; }

bool sirius_physical_concat::is_sink() const { return true; }

bool sirius_physical_concat::is_build_concat() const { return _is_build; }

void sirius_physical_concat::set_concat_all(bool concat_all)
{
  std::lock_guard<std::mutex> lg(lock);
  _concat_all = concat_all;
}

bool sirius_physical_concat::is_concat_all() const
{
  // The base-class `lock` is not mutable and its header is outside this operator.
  std::lock_guard<std::mutex> lg(const_cast<std::mutex&>(lock));
  return _concat_all;
}

uint64_t sirius_physical_concat::get_concat_batch_bytes() const noexcept
{
  return _concat_batch_bytes;
}

void sirius_physical_concat::enable_sized_batch_forwarding()
{
  std::lock_guard<std::mutex> lg(lock);
  _forward_sized_batches = true;
}

bool sirius_physical_concat::is_sized_batch_forwarding_enabled() const
{
  std::lock_guard<std::mutex> lg(const_cast<std::mutex&>(lock));
  return _forward_sized_batches;
}

void sirius_physical_concat::record_output_size(uint64_t bytes) noexcept
{
  auto const bucket = static_cast<std::size_t>(std::bit_width(std::max<uint64_t>(bytes, 1)) - 1);
  _output_size_log2_histogram[bucket].fetch_add(1, std::memory_order_relaxed);
}

sirius_physical_concat::forwarding_stats sirius_physical_concat::get_forwarding_stats()
  const noexcept
{
  forwarding_stats stats{};
  stats.forwarded_tasks      = _forwarded_tasks.load(std::memory_order_relaxed);
  stats.concat_tasks         = _concat_tasks.load(std::memory_order_relaxed);
  stats.concat_input_batches = _concat_input_batches.load(std::memory_order_relaxed);
  stats.bytes_copied         = _bytes_copied.load(std::memory_order_relaxed);
  for (std::size_t b = 0; b < stats.output_size_log2_histogram.size(); ++b) {
    stats.output_size_log2_histogram[b] =
      _output_size_log2_histogram[b].load(std::memory_order_relaxed);
  }
  return stats;
}

void sirius_physical_concat::on_finalize_operator()
{
  auto const stats = get_forwarding_stats();
  std::string histogram;
  for (std::size_t b = 0; b < stats.output_size_log2_histogram.size(); ++b) {
    if (stats.output_size_log2_histogram[b] == 0) { continue; }
    if (!histogram.empty()) { histogram += ' '; }
    histogram +=
      "2^" + std::to_string(b) + ":" + std::to_string(stats.output_size_log2_histogram[b]);
  }
  SIRIUS_LOG_DEBUG(
    "CONCAT[{}] {}: forwarding={} concat_all={} target_bytes={} forwarded_tasks={} "
    "concat_tasks={} concat_input_batches={} bytes_copied={} output_size_log2_hist=[{}]",
    has_operator_id() ? static_cast<int64_t>(operator_id) : int64_t{-1},
    _is_build ? "build" : "probe",
    is_sized_batch_forwarding_enabled(),
    is_concat_all(),
    _concat_batch_bytes,
    stats.forwarded_tasks,
    stats.concat_tasks,
    stats.concat_input_batches,
    stats.bytes_copied,
    histogram);
}

std::size_t sirius_physical_concat::no_history_peak_memory_estimate(
  const op::input_stats& stats) const
{
  if (stats.num_batches <= 1) { return 0; }
  return stats.bytes;
}

}  // namespace op
}  // namespace sirius
