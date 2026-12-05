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

#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/input_free_operator_data.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius_context.hpp"
#include "telemetry/nvtx.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <string_view>

namespace sirius {
namespace op {

namespace {

constexpr bool producer_requires_full_partition_input(SiriusPhysicalOperatorType type) noexcept
{
  switch (type) {
    case SiriusPhysicalOperatorType::PARTITION:
    case SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE:
    case SiriusPhysicalOperatorType::TOP_N:
    case SiriusPhysicalOperatorType::SORT_PARTITION: return true;
    default: return false;
  }
}

/// Output of a task that drained producer state (pending_state_source): batches that sink()
/// publishes to this partition's own input port instead of routing them.
class requeued_operator_data final : public pipelineable_operator_data {
 public:
  using pipelineable_operator_data::pipelineable_operator_data;
};

}  // namespace

const char* sirius_physical_partition::sizing_basis_name(sizing_basis basis)
{
  switch (basis) {
    case sizing_basis::measured: return "measured";
    case sizing_basis::upstream_complete: return "upstream-complete";
    case sizing_basis::projected: return "projected";
  }
  return "unknown";
}

sirius_physical_partition::sirius_physical_partition(duckdb::vector<sirius::logical_type> types,
                                                     std::size_t estimated_cardinality,
                                                     partition_spec spec,
                                                     MemoryBarrierType input_barrier,
                                                     duckdb::SiriusContext* observer,
                                                     bool enable_size_estimation)
  : sirius_physical_operator(TYPE, std::move(types), estimated_cardinality),
    _spec(std::move(spec)),
    _input_barrier(input_barrier),
    _compressed_materialization_observer(observer),
    _enable_size_estimation(enable_size_estimation)
{
  if (_spec.mode != partition_mode::hash && _spec.mode != partition_mode::single) {
    throw std::invalid_argument("partition input specification must be hash or single");
  }
  if (_spec.mode == partition_mode::hash && _spec.key_columns.empty()) {
    throw std::invalid_argument("hash partition requires keys");
  }
  if (_spec.mode == partition_mode::single && !_spec.key_columns.empty()) {
    throw std::invalid_argument("single-destination partition cannot have hash keys");
  }
  if (!_spec.key_cast_types.empty() && _spec.key_cast_types.size() != _spec.key_columns.size()) {
    throw std::invalid_argument("partition key/cast count mismatch");
  }
  for (auto key : _spec.key_columns) {
    if (key < 0 || static_cast<std::size_t>(key) >= this->types.size()) {
      throw std::invalid_argument("partition key is outside the input schema");
    }
  }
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

MemoryBarrierType sirius_physical_partition::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  // Producer protocol takes precedence over the explicitly declared ingress preference.
  if (producer.type == SiriusPhysicalOperatorType::ORDER_BY) {
    return sirius_physical_operator::input_barrier_for(producer);
  }
  if (producer_requires_full_partition_input(producer.type)) { return MemoryBarrierType::FULL; }
  return _input_barrier;
}

std::unique_ptr<operator_data> sirius_physical_partition::execute(const operator_data& input_data,
                                                                  ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_partition::execute"};
  if (_pending_state && dynamic_cast<input_free_operator_data const*>(&input_data) != nullptr) {
    // A unit of the producer's state, claimed in get_next_task_input_data(). Its rows become
    // input batches of this partition; sink() publishes them.
    return std::make_unique<requeued_operator_data>(
      _pending_state->emit(input_data, stream, batch_telemetry()));
  }
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();
  if (input_batches.empty()) {
    throw std::runtime_error("No input batch for partition operator " +
                             std::to_string(this->get_operator_id()));
  }
  auto const routing = layout();
  if (!routing) {
    throw std::runtime_error("Num partitions was not set in sirius_physical_partition operator " +
                             std::to_string(this->get_operator_id()));
  }

  auto const count           = static_cast<int>(routing->placement->num_partitions());
  auto const& input_batch_ro = input_batches[0];
  auto* space                = input_batch_ro.get_memory_space();
  if (space != nullptr && space->get_tier() == cucascade::memory::Tier::GPU) {
    _gpu_limit_bytes.store(space->get_max_memory(), std::memory_order_relaxed);
  }

  auto record_actual_bytes = [&] {
    // Only successful executions contribute to the final projection-error report. In particular,
    // an OOM-rescheduled task must not count the same input once for every attempt.
    if (!_enable_size_estimation) { return; }
    for (auto const& batch : input_batches) {
      if (batch.get_data()) {
        _actual_bytes.fetch_add(batch.get_data()->get_size_in_bytes(), std::memory_order_relaxed);
      }
    }
  };

  // Broadcast mode never hash-partitions: the build side replicates its (small) batch to every
  // slot and the probe side streams through unpartitioned. In both cases execute() just forwards
  // the input batches; the fan-out to slots happens in sink().
  if (routing->mode != partition_mode::hash || count < 2) {
    if (input_batches.size() != 1) {
      throw std::logic_error("a partition that does not hash takes one input batch per task");
    }
    std::vector<std::size_t> destinations;
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    auto add = [&](std::size_t destination) {
      destinations.push_back(destination);
      batches.push_back(input.get_data_batches().front());
    };
    if (routing->mode == partition_mode::broadcast) {
      for (std::size_t i = 0; i < routing->placement->num_partitions(); ++i) {
        add(i);
      }
    } else if (routing->mode == partition_mode::local) {
      std::optional<std::size_t> device;
      if (space != nullptr && space->get_tier() == cucascade::memory::Tier::GPU) {
        device = routing->placement->first_partition_for_device(space->get_device_id());
        if (!device) {
          SIRIUS_LOG_WARN(
            "sirius_physical_partition id {}: batch on GPU {} has no slot in local placement {}; "
            "using slot 0",
            this->get_operator_id(),
            space->get_device_id(),
            routing->placement->to_string());
        }
      }
      add(device.value_or(0));
    } else {
      add(0);
    }
    auto result =
      std::make_unique<routed_operator_data>(std::move(batches), std::move(destinations));
    record_actual_bytes();
    return result;
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> partitioned_results;
  std::vector<std::uint64_t> publication_ids;
  // Narrow-passthrough observability: count input columns whose actual carrier is narrower
  // than the native mapping of this operator's logical schema. The event reports actual batch
  // types, so a regression anywhere in the narrow-carrier chain drops it to zero.
  if (has_physical_overrides() && _compressed_materialization_observer != nullptr) {
    auto& publisher = _compressed_materialization_observer->get_event_publisher();
    // Inspect columns only when someone observes this activity.
    if (publisher.has_subscribers(sirius::event::event_type::compressed_materialization)) {
      auto const view = get_cudf_table_view(input_batch_ro);
      auto const width =
        std::min<std::size_t>(static_cast<std::size_t>(view.num_columns()), types.size());
      uint64_t narrow_columns = 0;
      for (std::size_t column_idx = 0; column_idx < width; ++column_idx) {
        auto const actual = view.column(static_cast<cudf::size_type>(column_idx)).type();
        // An alternate carrier (a widened SUM partial) is wider, not narrow.
        if (actual != sirius::require_cudf_type(types[column_idx]) &&
            !is_alternate_physical_type(column_idx, actual)) {
          ++narrow_columns;
        }
      }
      if (narrow_columns > 0) {
        publisher.publish_compressed_materialization(
          sirius::event::compressed_materialization_activity::partition_narrow_columns,
          narrow_columns);
      }
    }
  }
  for (auto const& batch : input_batches) {
    if (batch.get_memory_space() != space) {
      throw std::runtime_error("PARTITION input was not prepared on one memory space");
    }
  }
  // Contribute to the accumulated filter before scattering to partitions: each batch of a group
  // on its own, as the observer accounts for its input batch by batch.
  if (_input_observer) {
    for (std::size_t i = 0; i < input_batches.size(); ++i) {
      if (auto const id = _input_observer->before_transform(input, i, input_batches[i], stream)) {
        publication_ids.push_back(*id);
      }
    }
  }
  std::vector<std::size_t> destinations;
  if (input_batches.size() > 1) {
    // A group claimed by claim_input_group(): the inputs' rows of one partition leave as one batch.
    _grouped_input.store(true, std::memory_order_release);
    auto grouped = gpu_partition_impl::hash_partition(input_batches,
                                                      _spec.key_columns,
                                                      _spec.key_cast_types,
                                                      count,
                                                      stream,
                                                      *space,
                                                      batch_telemetry(),
                                                      cudf::DEFAULT_HASH_SEED);
    partitioned_results.reserve(grouped.size());
    destinations.reserve(grouped.size());
    for (auto& output : grouped) {
      destinations.push_back(output.partition);
      partitioned_results.push_back(std::move(output.batch));
    }
  } else {
    partitioned_results = gpu_partition_impl::hash_partition(input_batch_ro,
                                                             _spec.key_columns,
                                                             _spec.key_cast_types,
                                                             count,
                                                             stream,
                                                             *space,
                                                             batch_telemetry(),
                                                             cudf::DEFAULT_HASH_SEED,
                                                             _spec.preserve_input_order);
    destinations.resize(partitioned_results.size());
    std::iota(destinations.begin(), destinations.end(), std::size_t{0});
  }
  _hash_tasks.fetch_add(1, std::memory_order_relaxed);
  _hash_input_batches.fetch_add(input_batches.size(), std::memory_order_relaxed);
  _hash_output_batches.fetch_add(partitioned_results.size(), std::memory_order_relaxed);
  auto result =
    std::make_unique<routed_operator_data>(std::move(partitioned_results), std::move(destinations));
  for (auto const id : publication_ids) {
    _input_observer->after_transform(id, *space, stream);
  }
  record_actual_bytes();
  return result;
}

void sirius_physical_partition::sink(operator_data const& input_data, ::cuda::stream_ref)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_partition::sink"};
  if (auto const* requeued = dynamic_cast<requeued_operator_data const*>(&input_data)) {
    // The task that produced these is still counted as running, so this pipeline cannot finish
    // between the push and the tasks that claim the batches.
    for (auto const& batch : requeued->get_data_batches()) {
      push_data_batch("default", batch);
    }
    return;
  }
  auto const& output = dynamic_cast<routed_operator_data const&>(input_data);
  auto const routing = layout();
  if (!routing) { throw std::logic_error("partition sink has no layout"); }
  auto const& batches = output.get_data_batches();
  for (std::size_t i = 0; i < batches.size(); ++i) {
    auto const destination = output.destinations()[i];
    if (destination >= routing->placement->num_partitions()) {
      throw std::out_of_range("partition output destination is outside the layout");
    }
    for (auto const& next : next_port_after_sink) {
      next.next_operator->push_data_batch_partitioned(
        next.next_operator_port_name, batches[i], destination);
    }
  }
}

namespace {

/// `rows * (to_bytes / from_bytes)`, saturating; zero when `from_bytes` is zero.
uint64_t scale_rows(uint64_t rows, uint64_t to_bytes, uint64_t from_bytes)
{
  if (from_bytes == 0 || rows == 0) { return 0; }
  double const scaled =
    static_cast<double>(rows) * (static_cast<double>(to_bytes) / static_cast<double>(from_bytes));
  constexpr double kMaxRows = 9.0e18;  // Within uint64_t.
  if (!(scaled < kMaxRows)) { return static_cast<uint64_t>(kMaxRows); }
  return static_cast<uint64_t>(std::llround(scaled));
}

}  // namespace

partition_input_stats sirius_physical_partition::compute_input_totals()
{
  if (ports.find("default") == ports.end()) {
    throw std::runtime_error(
      "sirius_physical_partition::compute_input_totals() did not find default repo for id " +
      std::to_string(this->get_operator_id()));
  }
  auto& repo                   = ports.at("default")->repo;
  auto batch_ids               = repo->get_batch_ids(0);
  partition_input_stats totals = {};
  uint64_t counted_bytes       = 0;
  uint64_t uncounted_bytes     = 0;
  for (auto batch_id : batch_ids) {
    auto batch = repo->get_data_batch_by_id(batch_id, 0);
    if (batch) {
      auto ro = batch->to_read_only();
      if (ro.get_data()) {
        auto const bytes         = ro.get_data()->get_uncompressed_data_size_in_bytes();
        totals.bytes             = memory::saturating_add(totals.bytes, bytes);
        totals.resident_bytes    = memory::saturating_add(*totals.resident_bytes, bytes);
        auto const measured_rows = representation_num_rows(*ro.get_data());
        if (totals.measured_rows) {
          totals.measured_rows = measured_rows ? std::optional<uint64_t>{memory::saturating_add(
                                                   *totals.measured_rows, *measured_rows)}
                                               : std::nullopt;
        }
        if (auto const rows = representation_num_rows(ro.get_data())) {
          totals.rows += *rows;
          counted_bytes += bytes;
        } else {
          uncounted_bytes += bytes;
        }
      } else {
        totals.measured_rows = std::nullopt;
      }
    }
  }
  totals.rows += scale_rows(totals.rows, uncounted_bytes, counted_bytes);
  return totals;
}

std::optional<uint64_t> sirius_physical_partition::estimated_total_input_bytes()
{
  if (!_enable_size_estimation) { return std::nullopt; }
  if (ports.size() != 1) { return std::nullopt; }

  if (!_size_estimate.has_value()) {
    _size_estimate = pipeline::estimate_port_total_input_bytes(*this, ports.begin()->first);
    if (!_size_estimate.has_value()) { return std::nullopt; }
    SIRIUS_LOG_DEBUG(
      "sirius_physical_partition id {} projected {} bytes on its input port (exact={}, hops={}, "
      "samples={})",
      this->get_operator_id(),
      _size_estimate->bytes,
      _size_estimate->exact,
      _size_estimate->hops,
      _size_estimate->ratio_samples);
  }

  // An estimate cannot invalidate bytes already received.
  return std::max(static_cast<uint64_t>(_size_estimate->bytes), compute_total_bytes());
}

void sirius_physical_partition::set_layout(partition_layout resolved)
{
  std::lock_guard guard(lock);
  if (resolved.placement->num_partitions() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("partition destination count exceeds the kernel limit");
  }
  if (resolved.mode == partition_mode::hash && _spec.mode != partition_mode::hash) {
    throw std::invalid_argument("hash layout requires hash input keys");
  }
  auto const installed = layout();
  if (installed) {
    if (installed->mode != resolved.mode || *installed->placement != *resolved.placement) {
      throw std::logic_error("partition layout is already resolved differently");
    }
    // A fixed layout may have been declared before repository materialization. Reapply its
    // original placement to endpoints once they exist, retaining the immutable routing decision.
    resolved = *installed;
  }
  auto placement = resolved.placement;
  for (auto const& next : next_port_after_sink) {
    if (auto* receiver =
          dynamic_cast<sirius_physical_partition_consumer_operator*>(next.next_operator)) {
      receiver->set_placement(placement);
    }
    auto* port = next.next_operator->try_get_port(next.next_operator_port_name);
    if (port && port->repo && placement->num_partitions() > port->repo->num_partitions()) {
      port->repo->set_num_partitions(placement->num_partitions());
    }
  }
  if (!installed) {
    _layout.store(std::make_shared<partition_layout const>(std::move(resolved)),
                  std::memory_order_release);
  }
}

bool sirius_physical_partition::input_complete() const
{
  return std::all_of(get_ports().begin(), get_ports().end(), [](auto const& p) {
    return !p->src_pipeline || p->src_pipeline->is_pipeline_finished();
  });
}

bool sirius_physical_partition::input_empty() const
{
  // State the producer still holds is input that has not arrived yet.
  if (_pending_state && _pending_state->has_unclaimed()) { return false; }
  return std::all_of(get_ports().begin(), get_ports().end(), [](auto const& p) {
    return !p->repo || p->repo->total_size() == 0;
  });
}

bool sirius_physical_partition::pending_state_claimable() const
{
  return _pending_state && input_complete() && _pending_state->has_unclaimed();
}

bool sirius_physical_partition::all_ports_empty()
{
  // Unclaimed producer state keeps this pipeline open the way a waiting batch does.
  return !pending_state_claimable() && sirius_physical_operator::all_ports_empty();
}

std::optional<task_creation_hint> sirius_physical_partition::sizing_hint()
{
  std::lock_guard guard(lock);
  if (_enable_size_estimation && !estimated_total_input_bytes() && !input_complete()) {
    auto* source = ports.begin()->second->src_pipeline.get();
    if (source != nullptr) {
      return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                                &source->get_operators()[0].get()};
    }
  }
  return sirius_physical_operator::get_next_task_hint();
}

partition_input_stats sirius_physical_partition::input_statistics(bool use_estimate)
{
  std::lock_guard guard(lock);
  auto received = compute_input_totals();
  if (pending_state_claimable()) {
    // Rows the producer still holds reach this port through the end-of-input tasks. Count them
    // now: the layout is fixed before the first claim.
    auto const pending = _pending_state->unclaimed_totals();
    received.bytes     = memory::saturating_add(received.bytes, pending.bytes);
    received.rows      = memory::saturating_add(received.rows, pending.rows);
    if (received.measured_rows) {
      received.measured_rows = memory::saturating_add(*received.measured_rows, pending.rows);
    }
    if (received.resident_bytes) {
      received.resident_bytes = memory::saturating_add(*received.resident_bytes, pending.bytes);
    }
  }
  auto estimated = use_estimate ? estimated_total_input_bytes() : std::nullopt;
  _sizing_bytes  = estimated.value_or(received.bytes);
  _sizing_basis  = !estimated              ? sizing_basis::measured
                   : _size_estimate->exact ? sizing_basis::upstream_complete
                                           : sizing_basis::projected;
  return {_sizing_bytes,
          estimated ? scale_rows(received.rows, *estimated, received.bytes) : received.rows,
          estimated ? std::nullopt : received.measured_rows,
          estimated ? std::nullopt : received.resident_bytes};
}

std::optional<task_creation_hint> sirius_physical_partition::get_next_task_hint()
{
  if (_exchange) {
    // A right-family build can publish before the complete probe fixes the layout. Follow only
    // the installed build stage and do not add a dependency through the sizing input.
    if (!layout() && !_exchange->is_sizing_input(*this) && children.size() == 1 &&
        children.front()->type == SiriusPhysicalOperatorType::BUILD_FILTER && ports.size() == 1) {
      auto const* input = ports.begin()->second;
      if (input->src_pipeline && !input->src_pipeline->is_pipeline_finished()) {
        auto* producer = &(input->src_pipeline->get_operators()[0].get());
        return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
      }
    }
    if (auto readiness = _exchange->hint()) { return readiness; }
    // The layout was sized from the deferred scan while this input was still arriving: its
    // barrier no longer holds it, and each batch is partitioned when it arrives.
    if (_exchange->scan_holds() && _exchange->is_sizing_input(*this) && ports.size() == 1) {
      auto const* input = ports.begin()->second;
      if (input->repo && input->repo->total_size() > 0) {
        return task_creation_hint{TaskCreationHint::READY, this};
      }
      if (input->src_pipeline && !input->src_pipeline->is_pipeline_finished()) {
        auto* producer = &(input->src_pipeline->get_operators()[0].get());
        return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
      }
      return std::nullopt;
    }
  } else {
    auto const fixed = layout();
    if (!fixed) {
      throw std::logic_error("partition has neither a fixed layout nor an input policy");
    }
    set_layout(*fixed);
  }
  // With an empty port the base sees nothing to do, but the producer's state is still to drain.
  if (pending_state_claimable()) { return task_creation_hint{TaskCreationHint::READY, this}; }
  if (awaits_input_group()) {
    return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                              &ports.begin()->second->src_pipeline->get_operators()[0].get()};
  }
  return sirius_physical_operator::get_next_task_hint();
}

std::unique_ptr<operator_data> sirius_physical_partition::get_next_task_input_data()
{
  if (_exchange) {
    if (_exchange->prepare()) { return nullptr; }
  } else {
    auto const fixed = layout();
    if (!fixed) {
      throw std::logic_error("partition has neither a fixed layout nor an input policy");
    }
    set_layout(*fixed);
  }
  if (_input_observer && !_input_observer->before_claim()) { return nullptr; }
  if (pending_state_claimable()) {
    // One input-free task per unit of producer state, pinned to the GPU that holds the unit.
    if (auto unit = _pending_state->claim()) { return unit; }
  }
  if (awaits_input_group()) { return nullptr; }
  if (auto group = claim_input_group()) { return group; }
  return sirius_physical_operator::get_next_task_input_data();
}

bool sirius_physical_partition::awaits_input_group()
{
  if (ports.size() != 1) { return false; }
  auto const routing = layout();
  auto const budget  = operator_options().concat_batch_bytes;
  if (!routing || routing->mode != partition_mode::hash ||
      routing->placement->num_partitions() < 2 || budget == 0) {
    return false;
  }
  // Where claim_input_group() gives no group, a task takes one batch as it arrives.
  if (_spec.preserve_input_order && _spec.key_columns.size() == 1) { return false; }
  auto* port = ports.begin()->second;
  // Without an estimate only a PARTIAL port waits: a PIPELINE port takes each batch as it arrives.
  if (!_enable_size_estimation && port->type != MemoryBarrierType::PARTIAL) { return false; }
  if (!port->repo || port->repo->get_ordering() == cucascade::data_repository_ordering::ORDERED ||
      port->type == MemoryBarrierType::FULL || !port->src_pipeline ||
      port->src_pipeline->is_pipeline_finished()) {
    return false;
  }
  auto const group_bytes = input_group_bytes(
    budget, routing->placement->num_partitions(), _gpu_limit_bytes.load(std::memory_order_relaxed));
  std::lock_guard guard(lock);
  uint64_t waiting = 0;
  for (auto const id : port->repo->get_batch_ids(0)) {
    if (auto const batch = port->repo->get_data_batch_by_id(id, 0)) {
      waiting = memory::saturating_add(
        waiting, static_cast<uint64_t>(batch->get_last_known_uncompressed_size_in_bytes()));
    }
    if (waiting >= group_bytes) { return false; }
  }
  return true;
}

uint64_t sirius_physical_partition::input_group_bytes(uint64_t concat_batch_bytes,
                                                      std::size_t partitions,
                                                      uint64_t gpu_limit_bytes) noexcept
{
  auto const for_outputs =
    memory::saturating_mul(static_cast<uint64_t>(partitions), kGroupOutputBatchBytes);
  return std::max(concat_batch_bytes, std::min(for_outputs, gpu_limit_bytes / kGroupGpuShare));
}

std::unique_ptr<operator_data> sirius_physical_partition::claim_input_group()
{
  auto const routing = layout();
  // A task that hashes one batch into n partitions leaves n batches, so many small inputs leave
  // n times as many smaller ones: an exchange cuts every batch of its producer into one piece per
  // rank before they arrive here. The inputs of one task are instead taken up to
  // concat_batch_bytes, and their rows of one partition leave as one batch.
  auto group_bytes = operator_options().concat_batch_bytes;
  if (!routing || routing->mode != partition_mode::hash ||
      routing->placement->num_partitions() < 2 || group_bytes == 0 || ports.size() != 1) {
    return nullptr;
  }
  // With many partitions that budget leaves batches too small to be compressed when they are
  // spilled (see kGroupOutputBatchBytes): the group is sized for its outputs, within a share of
  // the GPU. Before a batch was seen on a GPU the limit is not known and the budget stays.
  group_bytes = input_group_bytes(group_bytes,
                                  routing->placement->num_partitions(),
                                  _gpu_limit_bytes.load(std::memory_order_relaxed));
  // A sorted single key keeps its row order within each partition (see partition_spec), which a
  // concatenation of several sorted batches would not.
  if (_spec.preserve_input_order && _spec.key_columns.size() == 1) { return nullptr; }
  auto* port = ports.begin()->second;
  if (!port->repo || port->repo->get_ordering() == cucascade::data_repository_ordering::ORDERED) {
    return nullptr;
  }
  // The batches are chosen and removed under the operator's lock: producers only append.
  std::lock_guard guard(lock);
  std::vector<std::shared_ptr<cucascade::data_batch>> group;
  uint64_t bytes                                     = 0;
  cucascade::memory::memory_space const* group_space = nullptr;
  for (auto const id : port->repo->get_batch_ids(0)) {
    auto const batch = port->repo->get_data_batch_by_id(id, 0);
    if (!batch) { continue; }
    // A group is of one memory space, so that its task copies no batch from another GPU: where
    // a batch is tells where its task runs. A batch whose lock is taken (a spill in flight) joins
    // no group now.
    cucascade::memory::memory_space const* space = nullptr;
    if (auto const locked = batch->try_to_read_only()) { space = locked->get_memory_space(); }
    if (!group.empty() && (space == nullptr || space != group_space)) { continue; }
    // The decoded size, read without the batch's lock.
    auto const batch_bytes = batch->get_last_known_uncompressed_size_in_bytes();
    // A batch that passes the budget alone is a task of its own, as before.
    if (!group.empty() && batch_bytes > group_bytes - std::min(bytes, group_bytes)) { break; }
    if (auto claimed = port->repo->pop_data_batch_by_id(id, 0)) {
      group.push_back(std::move(claimed));
      group_space = space;
      bytes       = memory::saturating_add(bytes, static_cast<uint64_t>(batch_bytes));
      // A first batch that could not be read is a task of its own.
      if (group_space == nullptr) { break; }
    }
  }
  if (group.empty()) { return nullptr; }
  auto input = std::make_unique<pipelineable_operator_data>(std::move(group));
  input->set_materialize_on_gpu(port->residency.materialize_inputs_on_gpu);
  return input;
}

void sirius_physical_partition::on_input_batch_pushed(std::string_view port,
                                                      cucascade::data_batch& batch)
{
  if (_count_received) {
    if (auto arrived = batch.try_to_read_only(); arrived && arrived->get_data()) {
      _received_bytes.fetch_add(arrived->get_data()->get_uncompressed_data_size_in_bytes(),
                                std::memory_order_relaxed);
    }
  }
  if (_gpu_limit_bytes.load(std::memory_order_relaxed) == 0) {
    if (auto arrived = batch.try_to_read_only()) {
      auto const* space = arrived->get_memory_space();
      if (space != nullptr && space->get_tier() == cucascade::memory::Tier::GPU) {
        _gpu_limit_bytes.store(space->get_max_memory(), std::memory_order_relaxed);
      }
    }
  }
  if (_input_observer) { _input_observer->on_arrival(port, batch); }
}

void sirius_physical_partition::on_finalize_operator()
{
  if (_input_observer) { _input_observer->finalize_input(); }
  if (auto const tasks = _hash_tasks.load(std::memory_order_relaxed); tasks > 0) {
    SIRIUS_LOG_INFO(
      "sirius_physical_partition id {}: hashed {} input batches in {} tasks into {} output "
      "batches over {} partitions",
      this->get_operator_id(),
      _hash_input_batches.load(std::memory_order_relaxed),
      tasks,
      _hash_output_batches.load(std::memory_order_relaxed),
      layout() ? layout()->placement->num_partitions() : 0);
  }
  if (!_enable_size_estimation) { return; }
  std::lock_guard<std::mutex> guard(lock);
  auto const actual = _actual_bytes.load(std::memory_order_relaxed);

  if (_sizing_basis == sizing_basis::measured) {
    SIRIUS_LOG_INFO(
      "sirius_physical_partition id {} size estimate: sized from measured input ({} bytes); "
      "no projection was available; partitions {}",
      this->get_operator_id(),
      _sizing_bytes,
      layout() ? layout()->placement->num_partitions() : 0);
    return;
  }

  double const error_pct = actual == 0
                             ? 0.0
                             : (static_cast<double>(_sizing_bytes) - static_cast<double>(actual)) /
                                 static_cast<double>(actual) * 100.0;
  SIRIUS_LOG_INFO(
    "sirius_physical_partition id {} size estimate: sized from {} {} bytes (exact={}, hops={}, "
    "samples={}), actual {} bytes, error {:+.1f}%, partitions {}",
    this->get_operator_id(),
    sizing_basis_name(_sizing_basis),
    _sizing_bytes,
    _size_estimate.has_value() && _size_estimate->exact,
    _size_estimate.has_value() ? _size_estimate->hops : 0,
    _size_estimate.has_value() ? _size_estimate->ratio_samples : 0,
    actual,
    error_pct,
    layout() ? layout()->placement->num_partitions() : 0);
}

std::size_t sirius_physical_partition::no_history_peak_memory_estimate(
  input_stats const& stats) const
{
  auto const resolved = layout();
  if (resolved &&
      (resolved->mode != partition_mode::hash || resolved->placement->num_partitions() == 1)) {
    return 0;
  }
  return sirius::memory::saturating_mul(stats.bytes, std::size_t{2});
}

}  // namespace op
}  // namespace sirius
