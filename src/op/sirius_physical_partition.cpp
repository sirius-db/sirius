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

#include "op/sirius_physical_partition.hpp"

#include "config.hpp"
#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "expression/ast/to_duckdb.hpp"
#include "log/logging.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius_context.hpp"

#include <rmm/error.hpp>

#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>

namespace sirius {
namespace op {

namespace {

std::optional<std::size_t> extract_bound_ref_index(const duckdb::Expression& expr)
{
  if (expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
    return expr.Cast<duckdb::BoundReferenceExpression>().index;
  }
  if (expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_CAST) {
    auto& cast_expr = expr.Cast<duckdb::BoundCastExpression>();
    if (cast_expr.child->GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
      return cast_expr.child->Cast<duckdb::BoundReferenceExpression>().index;
    }
  }
  return std::nullopt;
}

uint64_t ro_batch_bytes(const cucascade::read_only_data_batch& ro)
{
  auto const* data = ro.get_data();
  return data ? static_cast<uint64_t>(data->get_size_in_bytes()) : 0;
}

/// Upper bound on the rows of one batch, for the cudf::size_type group bound. GPU batches report
/// their exact row count; other tiers expose no cheap count, so their byte size (>= rows for any
/// table with at least one column) stands in as a conservative bound.
uint64_t ro_batch_row_bound(const cucascade::read_only_data_batch& ro)
{
  auto const* data = ro.get_data();
  if (data == nullptr) { return 0; }
  if (auto const* gpu = dynamic_cast<const cucascade::gpu_table_representation*>(data)) {
    return static_cast<uint64_t>(gpu->get_table_view().num_rows());
  }
  return static_cast<uint64_t>(data->get_size_in_bytes());
}

/// Memory-space identity for grouping: tier + device (nullptr is its own space).
bool same_memory_space(const cucascade::memory::memory_space* a,
                       const cucascade::memory::memory_space* b)
{
  if (a == nullptr || b == nullptr) { return a == b; }
  return a->get_tier() == b->get_tier() && a->get_device_id() == b->get_device_id();
}

}  // namespace

sirius_physical_partition::sirius_physical_partition(
  duckdb::vector<sirius::logical_type> types,
  std::size_t estimated_cardinality,
  sirius_physical_operator* key_source,
  bool is_build,
  duckdb::SiriusContext* compressed_materialization_observer,
  bool enable_coalesce)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::PARTITION, std::move(types), estimated_cardinality),
    _compressed_materialization_observer(compressed_materialization_observer),
    _coalesce_enabled(enable_coalesce),
    _coalesce_row_limit(static_cast<uint64_t>(std::numeric_limits<cudf::size_type>::max()))
{
  _is_build = is_build;
  // Capture partition keys/types from `key_source` and, for joins, the downstream sizing consumer.
  // The tree parent is `_parent_op`, stamped later by `set_parent_ops`.
  get_partition_keys_and_type(key_source, is_build);
  _drives_partition_count = _is_build;
}

std::string sirius_physical_partition::get_name() const { return "PARTITION"; }

bool sirius_physical_partition::is_source() const { return true; }

bool sirius_physical_partition::is_sink() const { return true; }

void sirius_physical_partition::build_pipelines(pipeline::sirius_pipeline& current,
                                                pipeline::sirius_meta_pipeline& meta_pipeline)
{
  // PARTITION is always its own single-operator pipeline. The child is guaranteed to be
  // a sink (its `_parent_op` is this PARTITION, so the base `is_sink()` returns true), so
  // create our own meta and let the child's protocol build its own boundary.
  D_ASSERT(children.size() == 1);
  D_ASSERT(children[0]->is_sink());
  auto& partition_meta = meta_pipeline.create_child_meta_pipeline(current, *this);
  children[0]->build_pipelines(*partition_meta.get_base_pipeline(), partition_meta);
}

void sirius_physical_partition::get_partition_keys_and_type(sirius_physical_operator* op,
                                                            bool is_build)
{
  if (op->type == SiriusPhysicalOperatorType::HASH_JOIN) {
    // For a join, key_source is the join itself, which is also the downstream sizing consumer.
    _downstream_consumer_op = op;
    _partition_type         = PartitionType::HASH;
    auto& hash_join_op      = op->Cast<sirius_physical_hash_join>();
    for (std::size_t cond_idx = 0; cond_idx < hash_join_op.conditions.size(); cond_idx++) {
      auto& condition = hash_join_op.conditions[cond_idx];
      if (condition.comparison != sirius::comparison_type::equal &&
          condition.comparison != sirius::comparison_type::not_distinct_from) {
        continue;
      }
      auto left_owned  = sirius::ast::to_duckdb(*hash_join_op.conditions[cond_idx].left);
      auto right_owned = sirius::ast::to_duckdb(*hash_join_op.conditions[cond_idx].right);
      std::optional<std::size_t> left_index  = extract_bound_ref_index(*left_owned);
      std::optional<std::size_t> right_index = extract_bound_ref_index(*right_owned);
      if (left_index.has_value() && right_index.has_value()) {
        // Determine if a type cast is needed for hash alignment.
        // When the join condition has a BOUND_CAST on one side, the two sides have different
        // physical column types (e.g. INT32 vs INT64). cuDF's murmur3 produces different hash
        // values for the same integer in different representations, so without a cast, matching
        // keys would land in different partitions. We apply the same cast used by the join
        // condition so both sides hash identically.
        const auto& key_expr = is_build ? *right_owned : *left_owned;
        if (is_build) {
          _partition_keys.push_back(right_index.value());
        } else {
          _partition_keys.push_back(left_index.value());
        }
        if (key_expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_CAST) {
          _partition_key_cast_types.push_back(duckdb::GetCudfType(key_expr.return_type));
        } else {
          _partition_key_cast_types.push_back(cudf::data_type{cudf::type_id::EMPTY});
        }
      }
    }
  } else if (op->type == SiriusPhysicalOperatorType::NESTED_LOOP_JOIN) {
    // NLJ is the downstream sizing consumer too; it always reports a single partition.
    _downstream_consumer_op = op;
    _partition_type         = PartitionType::NONE;
  } else if (op->type == SiriusPhysicalOperatorType::HASH_GROUP_BY) {
    _partition_type            = PartitionType::HASH;
    auto& grouped_aggregate_op = op->Cast<sirius_physical_grouped_aggregate>();
    _partition_keys            = grouped_aggregate_op.get_output_grouping_indices();

    // WSM TODO: this is the original code for getting the partition keys from the grouped aggregate
    // operator which may be what we want to use when we care about grouping sets for (std::size_t
    // i = 0; i < grouped_aggregate_op.groupings.size(); i++) {
    //   auto& grouping = grouped_aggregate_op.groupings[i];
    //   for (auto& group_idx : grouped_aggregate_op.grouping_sets[i]) {
    //     auto& group = grouped_aggregate_op.grouped_aggregate_data.groups[group_idx];
    //     if (group->GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
    //       _partition_keys.push_back(group->Cast<duckdb::BoundReferenceExpression>().index);
    //     }
    //   }
    // }
  } else if (op->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY) {
    // key_source is the merge itself, which is also the downstream sizing consumer.
    _downstream_consumer_op          = op;
    _partition_type                  = PartitionType::HASH;
    auto& grouped_aggregate_merge_op = op->Cast<sirius_physical_grouped_aggregate_merge>();
    _partition_keys                  = grouped_aggregate_merge_op.get_output_grouping_indices();

  } else {
    // `key_source` must be a key-bearing consumer (HJ/NLJ or HGB/MERGE_GROUP_BY);
    // callers pass the join/group-by directly, never a CONCAT wrapper.
    throw std::runtime_error("Unsupported key_source for partition: " + op->get_name());
  }
}

bool sirius_physical_partition::is_build_partition() const { return _is_build; }

std::unique_ptr<operator_data> sirius_physical_partition::execute(const operator_data& input_data,
                                                                  rmm::cuda_stream_view stream)
{
  nvtx3::scoped_range nvtx_range{"sirius_physical_partition::execute"};
  auto& input = dynamic_cast<const pipelineable_operator_data&>(input_data);
  // The mode is frozen under `lock` before the first claim, so the unlocked read is stable here.
  if (_execution_mode == partition_execution_mode::COALESCE) {
    return execute_coalesce(input, stream);
  }
  const auto& input_batches = input.get_read_only_batches();
  if (input_batches.size() != 1) {
    throw std::runtime_error("We expect only one input batch for partition operator " +
                             std::to_string(this->get_operator_id()));
  }
  if (!_num_partitions.has_value()) {
    throw std::runtime_error("Num partitions was not set in sirius_physical_partition operator " +
                             std::to_string(this->get_operator_id()));
  }

  auto const& input_batch_ro = input_batches[0];
  auto* space                = input_batch_ro.get_memory_space();

  // Broadcast mode never hash-partitions: the build side replicates its (small) batch to every
  // slot and the probe side streams through unpartitioned. In both cases execute() just forwards
  // the input batches; the fan-out to slots happens in sink().
  _stat_tasks.fetch_add(1, std::memory_order_relaxed);
  _stat_input_batches.fetch_add(1, std::memory_order_relaxed);
  if (_broadcast || _num_partitions.value() < 2 || _partition_keys.empty()) {
    _stat_output_batches.fetch_add(1, std::memory_order_relaxed);
    return std::make_unique<pipelineable_operator_data>(input.get_read_only_batches());
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> partitioned_results;
  switch (_partition_type) {
    case PartitionType::HASH:
      record_narrow_carrier_columns(input_batch_ro);
      partitioned_results = gpu_partition_impl::hash_partition(input_batch_ro,
                                                               _partition_keys,
                                                               _partition_key_cast_types,
                                                               _num_partitions.value(),
                                                               stream,
                                                               *space,
                                                               batch_telemetry());
      break;
    case PartitionType::RANGE:
      throw std::runtime_error("Range partitioning is not implemented yet");
    case PartitionType::EVENLY:
      partitioned_results = gpu_partition_impl::evenly_partition(
        input_batch_ro, _num_partitions.value(), stream, *space, batch_telemetry());
      break;
    case PartitionType::NONE: {
      const auto clone_batch_id = sirius::get_next_batch_id();
      partitioned_results       = {input_batch_ro.clone(
        clone_batch_id,
        stream,
        telemetry::quent_data_batch_probe::create(batch_telemetry(), clone_batch_id))};
      break;
    }
    case PartitionType::CUSTOM:
      throw std::runtime_error("Custom partitioning is not implemented yet");
    default:
      throw std::runtime_error("Unsupported partition type: " +
                               partition_type_to_string(_partition_type));
  }
  _stat_output_batches.fetch_add(partitioned_results.size(), std::memory_order_relaxed);
  return std::make_unique<pipelineable_operator_data>(partitioned_results);
}

void sirius_physical_partition::record_narrow_carrier_columns(
  const cucascade::read_only_data_batch& input)
{
  // Narrow-passthrough observability: count input columns whose actual carrier is narrower than
  // the native mapping of this operator's logical schema. The counter reads actual batch types, so
  // a regression anywhere in the narrow-carrier chain drops it to zero.
  if (!has_physical_overrides() || _compressed_materialization_observer == nullptr) { return; }
  auto const view = get_cudf_table_view(input);
  auto const width =
    std::min<std::size_t>(static_cast<std::size_t>(view.num_columns()), types.size());
  uint64_t narrow_columns = 0;
  for (std::size_t column_idx = 0; column_idx < width; ++column_idx) {
    if (view.column(static_cast<cudf::size_type>(column_idx)).type() !=
        sirius::get_cudf_type(types[column_idx])) {
      ++narrow_columns;
    }
  }
  if (narrow_columns > 0) {
    _compressed_materialization_observer
      ->record_compressed_materialization_partition_narrow_columns(narrow_columns);
  }
}

std::unique_ptr<operator_data> sirius_physical_partition::execute_coalesce(
  const pipelineable_operator_data& input, rmm::cuda_stream_view stream)
{
  if (!_num_partitions.has_value()) {
    throw std::runtime_error("Num partitions was not set in sirius_physical_partition operator " +
                             std::to_string(this->get_operator_id()));
  }
  // COALESCE is only selected for HASH routing with n >= 2, keys and no broadcast.
  const auto& input_batches = input.get_read_only_batches();
  if (input_batches.empty()) {
    throw std::runtime_error("sirius_physical_partition " +
                             std::to_string(this->get_operator_id()) +
                             ": coalesce execute received no input batches");
  }
  _stat_tasks.fetch_add(1, std::memory_order_relaxed);
  _stat_input_batches.fetch_add(input_batches.size(), std::memory_order_relaxed);
  for (auto const& in : input_batches) {
    record_narrow_carrier_columns(in);
  }
  auto* space = input_batches[0].get_memory_space();
  if (space == nullptr) {
    throw std::runtime_error("sirius_physical_partition " +
                             std::to_string(this->get_operator_id()) +
                             ": coalesce input has no memory space");
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> partitioned_results;
  try {
    // TEST ONLY hook: consume one injected OOM, if any.
    uint32_t pending = _injected_oom_count.load(std::memory_order_relaxed);
    while (pending > 0 && !_injected_oom_count.compare_exchange_weak(
                            pending, pending - 1, std::memory_order_relaxed)) {}
    if (pending > 0) { throw rmm::out_of_memory("injected coalesce OOM (test hook)"); }

    if (input_batches.size() == 1) {
      partitioned_results = gpu_partition_impl::hash_partition(input_batches[0],
                                                               _partition_keys,
                                                               _partition_key_cast_types,
                                                               _num_partitions.value(),
                                                               stream,
                                                               *space,
                                                               batch_telemetry());
    } else {
      partitioned_results = gpu_partition_impl::hash_partition_coalesce(input_batches,
                                                                        _partition_keys,
                                                                        _partition_key_cast_types,
                                                                        _num_partitions.value(),
                                                                        stream,
                                                                        *space,
                                                                        batch_telemetry());
    }
  } catch (const rmm::out_of_memory&) {
    // Later claims form smaller groups; the reschedule path retries this same input. The frozen
    // mode never changes.
    shrink_coalesce_group_limit();
    throw;
  }
  _stat_output_batches.fetch_add(partitioned_results.size(), std::memory_order_relaxed);
  return std::make_unique<pipelineable_operator_data>(partitioned_results);
}

void sirius_physical_partition::shrink_coalesce_group_limit() noexcept
{
  uint64_t current = _coalesce_group_limit_bytes.load(std::memory_order_relaxed);
  while (!_coalesce_group_limit_bytes.compare_exchange_weak(
    current, std::max<uint64_t>(current / 2, 1), std::memory_order_relaxed)) {}
  _stat_oom_shrinks.fetch_add(1, std::memory_order_relaxed);
}

void sirius_physical_partition::sink(const operator_data& input_data, rmm::cuda_stream_view stream)
{
  nvtx3::scoped_range nvtx_range{"sirius_physical_partition::sink"};
  auto& pipelineable_input  = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = pipelineable_input.get_data_batches();
  (void)stream;  // sink does not use stream for push_data_batch_partitioned

  auto deposit = [&](const std::shared_ptr<cucascade::data_batch>& batch, std::size_t slot) {
    for (auto& next_port_info : next_port_after_sink) {
      // the next operator is a partition consumer operator, so we push the batch into the slot
      auto partition_consumer_op =
        dynamic_cast<sirius_physical_partition_consumer_operator*>(next_port_info.next_operator);
      if (!partition_consumer_op) {
        throw std::runtime_error("Next operator is not a partition consumer operator");
      }
      partition_consumer_op->push_data_batch_partitioned(
        next_port_info.next_operator_port_name, batch, slot);
    }
  };

  if (_broadcast) {
    // Broadcast mode (small build table replicated across GPUs):
    //  - Build side: deposit each (zero-copy shared_ptr) batch into EVERY slot. The executor
    //    peer-clones it onto each slot's GPU on demand at build time, non-destructively.
    //  - Probe side: stream each batch into the slot matching its CURRENT GPU, so the per-GPU
    //    join task finds its probe data already local (no cross-device copy).
    auto const slots = static_cast<std::size_t>(_num_partitions.value());
    for (auto& batch : input_batches) {
      if (_is_build) {
        for (std::size_t slot = 0; slot < slots; ++slot) {
          deposit(batch, slot);
        }
      } else {
        std::size_t slot = 0;
        auto ro          = batch->to_read_only();
        if (auto* ms = ro.get_memory_space(); ms != nullptr) {
          slot = slot_for_device(ms->get_device_id());
        }
        deposit(batch, slot);
      }
    }
    return;
  }

  std::size_t partition_id = 0;
  for (auto& batch : input_batches) {
    deposit(batch, partition_id);
    partition_id++;
  }
}

uint64_t sirius_physical_partition::compute_total_bytes()
{
  if (ports.find("default") == ports.end()) {
    throw std::runtime_error(
      "sirius_physical_partition::compute_total_bytes() did not find default repo for id " +
      std::to_string(this->get_operator_id()));
  }
  auto& repo           = ports.at("default")->repo;
  auto batch_ids       = repo->get_batch_ids(0);
  uint64_t total_bytes = 0;
  for (auto batch_id : batch_ids) {
    auto batch = repo->get_data_batch_by_id(batch_id, 0);
    if (batch) {
      auto ro = batch->to_read_only();
      if (ro.get_data()) { total_bytes += ro.get_data()->get_size_in_bytes(); }
    }
  }
  return total_bytes;
}

void sirius_physical_partition::set_num_partitions(int num_partitions)
{
  std::lock_guard<std::mutex> guard(lock);
  _num_partitions = num_partitions;
}

std::size_t sirius_physical_partition::slot_for_device(int device_id) const
{
  for (std::size_t i = 0; i < _active_gpu_ids.size(); ++i) {
    if (_active_gpu_ids[i] == device_id) { return i; }
  }
  SIRIUS_LOG_WARN(
    "slot_for_device: device_id {} not found in active GPU list, falling back to slot 0",
    device_id);
  return 0;
}

std::optional<task_creation_hint> sirius_physical_partition::get_next_task_hint()
{
  std::lock_guard<std::mutex> guard(lock);
  if (!_num_partitions.has_value() && !_drives_partition_count &&
      _sibling_partition_op != nullptr) {
    // The non-driver normally waits for the sizing side. If that side finished
    // without input, no task can negotiate a count; elect one partition so the
    // downstream zero-side path can proceed.
    auto& sizing_partition     = _sibling_partition_op->Cast<sirius_physical_partition>();
    bool sizing_finished_empty = false;
    if (sizing_partition.ports.size() == 1) {
      auto sizing_port      = sizing_partition.ports.begin()->second;
      sizing_finished_empty = sizing_port->src_pipeline &&
                              sizing_port->src_pipeline->is_pipeline_finished() &&
                              sizing_port->repo && sizing_port->repo->total_size() == 0;
    }
    if (!sizing_finished_empty) { return _sibling_partition_op->get_next_task_hint(); }
    _num_partitions = 1;
    sizing_partition.set_num_partitions(1);
  }
  if (_num_partitions.has_value() && !_is_build && _sibling_partition_op != nullptr) {
    // If this is part of a join and its on the probe side, and we have determined the number of
    // partitions, we have this behave as a pipeline operator and just schedule tasks

    if (ports.size() != 1) {  // Ensure that it only has one port
      throw std::runtime_error("sirius_physical_concat: there should be only one port");
    }
    auto port_ptr = ports.begin()->second;
    if (_execution_mode == partition_execution_mode::COALESCE &&
        port_ptr->type != MemoryBarrierType::FULL && port_ptr->src_pipeline &&
        !port_ptr->src_pipeline->is_pipeline_finished()) {
      // Coalesce, upstream still streaming: wait for a full group, as CONCAT does. READY on (a) a
      // sized batch or (b) one memory space holding >= the group limit. Once the source pipeline
      // finishes, (c) any non-empty repo is READY through the branch below.
      if (port_ptr->repo->total_size() > 0 && coalesce_group_ready_locked()) {
        return task_creation_hint{TaskCreationHint::READY, this};
      }
      auto* producer = &(port_ptr->src_pipeline->get_operators()[0].get());
      return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
    }
    if (port_ptr->repo->total_size() > 0) {
      return task_creation_hint{TaskCreationHint::READY, this};
    } else if (port_ptr->src_pipeline && !port_ptr->src_pipeline->is_pipeline_finished()) {
      auto* producer = &(port_ptr->src_pipeline->get_operators()[0].get());
      return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
    } else {
      return std::nullopt;
    }
  } else {
    return sirius_physical_operator::get_next_task_hint();
  }
}

std::unique_ptr<operator_data> sirius_physical_partition::get_next_task_input_data()
{
  // Detect whether either partition has a build-side CONCAT downstream that can fold the build side
  // into a single batch. BUILD_PROBE mode requires exactly one build batch at runtime; the only
  // mechanism that guarantees it is the build-side CONCAT with concat_all enabled. The consumer
  // needs this fact to decide BUILD_PROBE eligibility, and it is partition-side wiring the consumer
  // cannot see, so we compute it here and pass it in.
  auto has_build_concat = [](sirius_physical_operator& part_op) {
    for (auto& next_port : part_op.get_next_ports_after_sink()) {
      if (next_port.next_operator->type != SiriusPhysicalOperatorType::CONCAT) { continue; }
      auto& concat = next_port.next_operator->Cast<sirius_physical_concat>();
      if (concat.is_build_concat()) { return true; }
    }
    return false;
  };
  // Once BUILD_PROBE is chosen, the build-side CONCAT must be told to fold all build batches into
  // one. Either sibling may run the decision first, so both configure the build-side CONCAT.
  // Returns whether a build-side CONCAT was found, so the caller can enforce the BUILD_PROBE
  // invariant: BUILD_PROBE needs exactly one folded build batch at runtime, which only a
  // concat_all'd build-side CONCAT guarantees.
  auto enable_build_concat_all = [](sirius_physical_operator& part_op) {
    bool found = false;
    for (auto& next_port : part_op.get_next_ports_after_sink()) {
      if (next_port.next_operator->type != SiriusPhysicalOperatorType::CONCAT) { continue; }
      auto& concat = next_port.next_operator->Cast<sirius_physical_concat>();
      if (concat.is_build_concat()) {
        concat.set_concat_all(true);
        found = true;
      }
    }
    return found;
  };

  auto* consumer =
    dynamic_cast<sirius_physical_partition_consumer_operator*>(_downstream_consumer_op);
  if (consumer == nullptr) {
    throw std::runtime_error("sirius_physical_partition id " +
                             std::to_string(this->get_operator_id()) +
                             " has no downstream partition-sizing consumer set");
  }

  // Lock both this and the sibling partition atomically to prevent ABBA deadlock: without this, two
  // threads entering get_next_task_input_data on sibling partitions simultaneously would each hold
  // their own lock while trying to acquire the other's.
  if (_sibling_partition_op) {
    auto& sibling = _sibling_partition_op->Cast<sirius_physical_partition>();
    std::scoped_lock guard(lock, sibling.lock);
    if (!_num_partitions.has_value()) {
      auto& sizing_partition = _drives_partition_count ? *this : sibling;
      partition_sizing_input const in{sizing_partition.compute_total_bytes(),
                                      sizing_partition._is_build,
                                      has_build_concat(*this) || has_build_concat(sibling)};
      // The consumer owns the decision: it computes the count / broadcast flag, updates its own
      // execution state (e.g. hash-join BUILD_PROBE mode), and pre-sizes its own input repos.
      auto const strategy      = consumer->get_partition_strategy(in);
      auto* hash_join          = dynamic_cast<sirius_physical_hash_join*>(consumer);
      bool build_arrives_whole = false;
      if (strategy.build_probe) {
        // Configure both siblings' build-side CONCAT (do not short-circuit) and require that at
        // least one build-side CONCAT exists — BUILD_PROBE cannot run without a concat_all'd build.
        bool const found_this    = enable_build_concat_all(*this);
        bool const found_sibling = enable_build_concat_all(sibling);
        if (!found_this && !found_sibling) {
          throw std::runtime_error("sirius_physical_partition id " +
                                   std::to_string(this->get_operator_id()) +
                                   ": BUILD_PROBE was selected but no build-side CONCAT was found "
                                   "to fold the build into a "
                                   "single batch (concat_all)");
        }
        build_arrives_whole = strategy.num_partitions == 1 || strategy.broadcast;
      } else if (in.is_build_side && strategy.num_partitions == 1 && hash_join != nullptr &&
                 hash_join->publishes_dynamic_filters()) {
        // Not BUILD_PROBE, but the build lands in one partition and this join publishes a filter
        // from a single build batch, so folding it only moves a batch boundary. Best-effort: no
        // build-side CONCAT means no publication. Build-side sizing is required — right-family
        // joins size from the probe, where one partition says nothing about the build's size.
        bool const found_this    = enable_build_concat_all(*this);
        bool const found_sibling = enable_build_concat_all(sibling);
        build_arrives_whole      = found_this || found_sibling;
      }
      if (hash_join != nullptr) { hash_join->set_build_arrives_whole(build_arrives_whole); }
      _broadcast              = strategy.broadcast;
      sibling._broadcast      = strategy.broadcast;
      _num_partitions         = strategy.num_partitions;
      sibling._num_partitions = strategy.num_partitions;
      // Layout and every concat_all override are final: freeze each side's execution mode before
      // any claim or reservation.
      freeze_execution_mode_locked();
      sibling.freeze_execution_mode_locked();
      SIRIUS_LOG_DEBUG(
        "sirius_physical_partition id {} sized {} partitions on sizing id {} ({} side){}, sibling "
        "id {}",
        this->get_operator_id(),
        strategy.num_partitions,
        sizing_partition.get_operator_id(),
        (sizing_partition._is_build ? "build" : "probe"),
        (strategy.broadcast ? " [broadcast]" : ""),
        _sibling_partition_op->get_operator_id());
    }
    _first_claim_done = true;
    if (_execution_mode == partition_execution_mode::COALESCE) {
      return claim_coalesce_group_locked();
    }
  } else {
    std::lock_guard<std::mutex> guard(lock);
    if (!_num_partitions.has_value()) {
      partition_sizing_input const in{compute_total_bytes(),
                                      _is_build,
                                      /*build_foldable=*/false};
      auto const strategy = consumer->get_partition_strategy(in);
      _num_partitions     = strategy.num_partitions;
      SIRIUS_LOG_DEBUG("sirius_physical_partition id {} sized {} partitions",
                       this->get_operator_id(),
                       strategy.num_partitions);
    }
    _first_claim_done = true;
  }
  return sirius_physical_operator::get_next_task_input_data();
}

void sirius_physical_partition::freeze_execution_mode_locked()
{
  bool followed_by_concat       = !next_port_after_sink.empty();
  bool any_following_concat_all = false;
  uint64_t target               = std::numeric_limits<uint64_t>::max();
  std::vector<sirius_physical_concat*> following_concats;
  for (auto& next_port : next_port_after_sink) {
    if (next_port.next_operator == nullptr ||
        next_port.next_operator->type != SiriusPhysicalOperatorType::CONCAT) {
      followed_by_concat = false;
      continue;
    }
    auto& concat = next_port.next_operator->Cast<sirius_physical_concat>();
    following_concats.push_back(&concat);
    // Takes the CONCAT lock: partition → concat order, as set_concat_all already uses.
    if (concat.is_concat_all()) { any_following_concat_all = true; }
    target = std::min(target, concat.get_concat_batch_bytes());
  }
  partition_mode_selection_input const in{_coalesce_enabled,
                                          followed_by_concat,
                                          any_following_concat_all,
                                          _partition_type,
                                          !_partition_keys.empty(),
                                          _num_partitions.value_or(0),
                                          _broadcast};
  _execution_mode = select_partition_execution_mode(in);
  if (_execution_mode == partition_execution_mode::COALESCE) {
    _coalesce_target_bytes = target;
    _coalesce_group_limit_bytes.store(std::max<uint64_t>(target, 1), std::memory_order_relaxed);
    for (auto* concat : following_concats) {
      concat->enable_sized_batch_forwarding();
    }
  }
  SIRIUS_LOG_DEBUG("sirius_physical_partition {} ({} side) frozen mode={} n={} broadcast={}",
                   has_operator_id() ? static_cast<int64_t>(operator_id) : int64_t{-1},
                   (_is_build ? "build" : "probe"),
                   partition_execution_mode_to_string(_execution_mode),
                   _num_partitions.value_or(0),
                   _broadcast);
}

bool sirius_physical_partition::coalesce_group_ready_locked() const
{
  auto* repo       = ports.begin()->second->repo;
  auto batch_ids   = repo->get_batch_ids(0);
  auto const limit = _coalesce_group_limit_bytes.load(std::memory_order_relaxed);
  std::vector<std::pair<const cucascade::memory::memory_space*, uint64_t>> space_bytes;
  for (auto batch_id : batch_ids) {
    auto batch = repo->get_data_batch_by_id(batch_id, 0);
    if (!batch) { continue; }
    // Non-blocking: a batch another reader holds is skipped rather than waited on under `lock`.
    auto ro = batch->try_to_read_only();
    if (!ro) { continue; }
    auto const bytes = ro_batch_bytes(*ro);
    if (bytes >= _coalesce_target_bytes) { return true; }  // (a) sized batch
    auto const* space = ro->get_memory_space();
    auto it           = std::find_if(space_bytes.begin(), space_bytes.end(), [&](auto const& e) {
      return same_memory_space(e.first, space);
    });
    if (it == space_bytes.end()) {
      space_bytes.emplace_back(space, bytes);
      it = std::prev(space_bytes.end());
    } else {
      it->second += bytes;
    }
    if (it->second >= limit) { return true; }  // (b) one space holds a full group
  }
  return false;
}

std::unique_ptr<operator_data> sirius_physical_partition::claim_coalesce_group_locked()
{
  auto port_it = ports.find("default");
  if (port_it == ports.end() || port_it->second->repo == nullptr) {
    throw std::runtime_error("sirius_physical_partition " +
                             std::to_string(this->get_operator_id()) +
                             ": coalesce claim found no default repo");
  }
  auto* port        = port_it->second;
  auto* repo        = port->repo;
  auto const limit  = _coalesce_group_limit_bytes.load(std::memory_order_relaxed);
  auto const target = _coalesce_target_bytes;

  // Snapshot the repo in order (size, row bound, memory space), without popping anything.
  struct candidate {
    uint64_t batch_id;
    uint64_t bytes;
    uint64_t rows;
    const cucascade::memory::memory_space* space;
  };
  std::vector<candidate> candidates;
  for (auto batch_id : repo->get_batch_ids(0)) {
    auto batch = repo->get_data_batch_by_id(batch_id, 0);
    if (!batch) { continue; }  // concurrently drained
    auto ro = batch->to_read_only();
    candidates.push_back(
      {batch_id, ro_batch_bytes(ro), ro_batch_row_bound(ro), ro.get_memory_space()});
  }

  // Plan the group seeded at candidates[seed]. A sized seed (>= target) is a complete group by
  // itself. Otherwise later same-space, non-sized batches are added in repo order while
  // Σ bytes <= limit and Σ rows <= row limit; other-space batches are skipped (left for a later
  // group) and sized batches are never mixed in. The group is complete when the walk stopped on a
  // same-space overflow (byte or row bound) or Σ bytes reached the limit.
  struct group_plan {
    std::vector<uint64_t> batch_ids;
    bool complete{false};
  };
  auto plan_from = [&](std::size_t seed) {
    group_plan plan;
    auto const& first = candidates[seed];
    plan.batch_ids.push_back(first.batch_id);
    if (first.bytes >= target) {
      plan.complete = true;
      return plan;
    }
    uint64_t group_bytes = first.bytes;
    uint64_t group_rows  = first.rows;
    for (std::size_t i = seed + 1; i < candidates.size(); ++i) {
      auto const& c = candidates[i];
      if (!same_memory_space(c.space, first.space)) { continue; }
      if (c.bytes >= target) { continue; }
      if (group_bytes + c.bytes > limit || group_rows + c.rows > _coalesce_row_limit) {
        plan.complete = true;
        return plan;
      }
      plan.batch_ids.push_back(c.batch_id);
      group_bytes += c.bytes;
      group_rows += c.rows;
    }
    plan.complete = group_bytes >= limit;
    return plan;
  };

  auto pop_plan = [&](const group_plan& plan) -> std::unique_ptr<operator_data> {
    std::vector<std::shared_ptr<cucascade::data_batch>> group;
    for (auto batch_id : plan.batch_ids) {
      auto popped = repo->pop_data_batch_by_id(batch_id, 0);
      if (popped) { group.push_back(std::move(popped)); }
    }
    if (group.empty()) { return nullptr; }
    return std::make_unique<pipelineable_operator_data>(std::move(group));
  };

  if (candidates.empty()) { return nullptr; }

  // Claim rule while the probe side streams (non-FULL port, source pipeline still running), kept
  // in agreement with get_next_task_hint / coalesce_group_ready_locked so that the task creator's
  // drain loop (which claims until nullptr) never flushes undersized groups early:
  //   1. the first sized batch (>= target) in repo order is claimed alone;
  //   2. otherwise, for each memory space in order of first appearance, plan the group seeded at
  //      that space's first batch and claim the first one that is complete;
  //   3. otherwise claim nothing.
  // Once the source pipeline has finished (or there is none, or the port is a FULL barrier) the
  // greedy claim below applies: the group seeded at the first batch, complete or not, which
  // flushes the tail.
  bool const streaming = !_is_build && port->type != MemoryBarrierType::FULL &&
                         port->src_pipeline && !port->src_pipeline->is_pipeline_finished();
  if (streaming) {
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      if (candidates[i].bytes >= target) { return pop_plan(group_plan{{candidates[i].batch_id}}); }
    }
    std::vector<const cucascade::memory::memory_space*> seen_spaces;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      auto const* space = candidates[i].space;
      if (std::any_of(seen_spaces.begin(), seen_spaces.end(), [&](auto const* s) {
            return same_memory_space(s, space);
          })) {
        continue;
      }
      seen_spaces.push_back(space);
      auto plan = plan_from(i);
      if (plan.complete) { return pop_plan(plan); }
    }
    return nullptr;
  }
  return pop_plan(plan_from(0));
}

partition_execution_mode sirius_physical_partition::get_execution_mode() const
{
  // The base-class `lock` is not mutable and its header is outside this operator.
  std::lock_guard<std::mutex> guard(const_cast<std::mutex&>(lock));
  return _execution_mode;
}

uint64_t sirius_physical_partition::get_coalesce_group_limit_bytes() const noexcept
{
  return _coalesce_group_limit_bytes.load(std::memory_order_relaxed);
}

sirius_physical_partition::partition_coalesce_stats sirius_physical_partition::get_coalesce_stats()
  const noexcept
{
  partition_coalesce_stats stats{};
  stats.tasks          = _stat_tasks.load(std::memory_order_relaxed);
  stats.input_batches  = _stat_input_batches.load(std::memory_order_relaxed);
  stats.output_batches = _stat_output_batches.load(std::memory_order_relaxed);
  stats.oom_shrinks    = _stat_oom_shrinks.load(std::memory_order_relaxed);
  return stats;
}

void sirius_physical_partition::resolve_layout_for_testing(int num_partitions, bool broadcast)
{
  std::lock_guard<std::mutex> guard(lock);
  if (_first_claim_done) {
    throw duckdb::InternalException(
      "sirius_physical_partition::resolve_layout_for_testing called after the first claim");
  }
  _num_partitions = num_partitions;
  _broadcast      = broadcast;
  freeze_execution_mode_locked();
}

void sirius_physical_partition::inject_coalesce_oom_for_testing(uint32_t count) noexcept
{
  _injected_oom_count.store(count, std::memory_order_relaxed);
}

void sirius_physical_partition::set_coalesce_row_limit_for_testing(uint64_t rows)
{
  std::lock_guard<std::mutex> guard(lock);
  _coalesce_row_limit = rows;
}

void sirius_physical_partition::on_finalize_operator()
{
  auto const stats     = get_coalesce_stats();
  std::string const op = has_operator_id() ? std::to_string(operator_id)
                                           : std::to_string(reinterpret_cast<std::uintptr_t>(this));
  SIRIUS_LOG_DEBUG(
    "{}",
    "PARTITION coalesce_stats op=" + op + " side=" + (_is_build ? "build" : "probe") +
      " mode=" + std::string(partition_execution_mode_to_string(get_execution_mode())) +
      " group_limit=" + std::to_string(get_coalesce_group_limit_bytes()) + " tasks=" +
      std::to_string(stats.tasks) + " input_batches=" + std::to_string(stats.input_batches) +
      " output_batches=" + std::to_string(stats.output_batches) +
      " oom_shrinks=" + std::to_string(stats.oom_shrinks));
}

std::size_t sirius_physical_partition::no_history_peak_memory_estimate(
  const op::input_stats& stats) const
{
  // COALESCE: reordered tables (~bytes, plus cast keys) plus outputs (~bytes). Resident inputs are
  // charged separately by the reservation, so only the additional allocations are estimated.
  if (_execution_mode == partition_execution_mode::COALESCE) { return stats.bytes * 2; }
  if (_num_partitions.has_value() && *_num_partitions == 1) { return 0; }
  return stats.bytes * 2;
}

}  // namespace op
}  // namespace sirius
