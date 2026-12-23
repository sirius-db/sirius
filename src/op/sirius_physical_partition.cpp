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
#include "op/partition/gpu_partition_impl.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius_context.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/utilities/traits.hpp>

#include <rmm/aligned.hpp>

#include <cuda_runtime_api.h>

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

/// The most rows one early merge takes, half of cuDF's row limit.
constexpr std::uint64_t max_early_merge_rows = std::uint64_t{1} << 30;

/// The result of an early merge, on its way back to the partition it came from.
class early_merged_data : public routed_operator_data {
 public:
  early_merged_data(std::vector<std::shared_ptr<cucascade::data_batch>> batches,
                    std::vector<std::size_t> destinations,
                    std::uint64_t rows_in,
                    std::uint64_t bytes_in)
    : routed_operator_data(std::move(batches), std::move(destinations)),
      _rows_in(rows_in),
      _bytes_in(bytes_in)
  {
  }
  [[nodiscard]] std::uint64_t rows_in() const { return _rows_in; }
  [[nodiscard]] std::uint64_t bytes_in() const { return _bytes_in; }
  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches) const override
  {
    auto replacement =
      std::make_unique<early_merged_data>(std::move(batches), destinations(), _rows_in, _bytes_in);
    replacement->adopt_row_identity(*this);
    return replacement;
  }

 private:
  std::uint64_t _rows_in;
  std::uint64_t _bytes_in;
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
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();
  if (input_batches.empty()) {
    throw std::runtime_error("No input batch for partition operator " +
                             std::to_string(this->get_operator_id()));
  }
  if (auto const* waiting = dynamic_cast<partitioned_operator_data const*>(&input);
      _early_merges && waiting && waiting->get_partition_idx()) {
    std::uint64_t rows  = 0;
    std::uint64_t bytes = 0;
    for (auto const& batch : input_batches) {
      rows += static_cast<std::uint64_t>(get_cudf_table_view(batch).num_rows());
      bytes += batch.get_data()->get_size_in_bytes();
    }
    return std::make_unique<early_merged_data>(
      std::vector{_early_merge->merge_partials(input_batches, stream)},
      std::vector{*waiting->get_partition_idx()},
      rows,
      bytes);
  }
  auto const routing = layout();
  if (!routing) {
    throw std::runtime_error("Num partitions was not set in sirius_physical_partition operator " +
                             std::to_string(this->get_operator_id()));
  }

  // Publish the bound before any output leaves. A concurrent task or a retry with fewer
  // inputs must not lower it for batches already on their way to the merge.
  auto observed = _max_input_batches.load(std::memory_order_relaxed);
  while (input_batches.size() > observed &&
         !_max_input_batches.compare_exchange_weak(
           observed, input_batches.size(), std::memory_order_release, std::memory_order_relaxed)) {}

  auto const count           = static_cast<int>(routing->placement->num_partitions());
  auto const& input_batch_ro = input_batches[0];
  auto* space                = input_batch_ro.get_memory_space();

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
      uint64_t narrow_columns = 0;
      // Every batch of the task's input: a group can hold native and narrow batches.
      for (auto const& batch : input_batches) {
        auto const view = get_cudf_table_view(batch);
        auto const width =
          std::min<std::size_t>(static_cast<std::size_t>(view.num_columns()), types.size());
        for (std::size_t column_idx = 0; column_idx < width; ++column_idx) {
          auto const actual = view.column(static_cast<cudf::size_type>(column_idx)).type();
          // An alternate carrier (a widened SUM partial) is wider, not narrow.
          if (actual != sirius::require_cudf_type(types[column_idx]) &&
              !is_alternate_physical_type(column_idx, actual)) {
            ++narrow_columns;
          }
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
    // The IDs are resolved once for the group. A null batch has no ID, and then an index no
    // longer names the same batch in both lists: the observer gets no ID.
    auto const ids     = input.original_batch_ids();
    auto const aligned = ids.size() == input.get_data_batches().size();
    for (std::size_t i = 0; i < input_batches.size(); ++i) {
      auto const original = aligned ? std::optional{ids[i]} : std::nullopt;
      if (auto const id = _input_observer->before_transform(original, input_batches[i], stream)) {
        publication_ids.push_back(*id);
      }
    }
  }
  std::vector<std::size_t> destinations;
  if (input_batches.size() > 1) {
    // A group claimed by claim_input_group(): the inputs' rows of one partition leave as one batch.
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
  auto const& output = dynamic_cast<routed_operator_data const&>(input_data);
  auto const routing = layout();
  if (!routing) { throw std::logic_error("partition sink has no layout"); }
  auto const& batches = output.get_data_batches();
  auto const* merged  = dynamic_cast<early_merged_data const*>(&output);
  for (std::size_t i = 0; i < batches.size(); ++i) {
    auto const destination = output.destinations()[i];
    if (destination >= routing->placement->num_partitions()) {
      throw std::out_of_range("partition output destination is outside the layout");
    }
    // Read before the push: afterwards a spill can hold the batch.
    auto const stats =
      _early_merges ? get_batch_rows_and_bytes(*batches[i]) : batch_rows_and_bytes{};
    for (auto const& next : next_port_after_sink) {
      next.next_operator->push_data_batch_partitioned(
        next.next_operator_port_name, batches[i], destination);
    }
    if (merged) {
      _early_merges->on_merged(destination, merged->rows_in(), stats.rows.value_or(0), stats.bytes);
      if (auto const own_pipeline = get_pipeline()) {
        own_pipeline->get_memory_history().take_back_output(merged->bytes_in());
      }
    } else if (_early_merges) {
      _early_merges->on_arrival(destination, stats.rows.value_or(0), stats.bytes);
    }
  }
}

void sirius_physical_partition::start_early_merges(std::size_t num_partitions)
{
  _early_merges =
    std::make_unique<early_merge_schedule>(num_partitions, _early_merge_limits.held_bytes());
}

std::unique_ptr<operator_data> sirius_physical_partition::claim_early_merge()
{
  if (!_early_merges) { return nullptr; }
  auto const& next = next_port_after_sink.front();
  auto& repo       = *next.next_operator->get_port(next.next_operator_port_name)->repo;
  while (auto const partition = _early_merges->claim()) {
    // Only this operator's tasks touch the queue until its pipeline ends. A retry after an
    // out-of-memory holds the same batches again, so one merge stays within what a GPU can hold
    // several times over.
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    uint64_t rows  = 0;
    uint64_t bytes = 0;
    for (auto const id : repo.get_batch_ids(*partition)) {
      auto const batch = repo.get_data_batch_by_id(id, *partition);
      if (!batch) { continue; }
      // This runs under the pipeline's task creation lock: pass over a batch that a spill holds.
      auto const locked = batch->try_to_read_only();
      if (!locked || !locked->get_data()) { continue; }
      auto const batch_rows  = representation_num_rows(*locked->get_data());
      auto const batch_bytes = locked->get_data()->get_uncompressed_data_size_in_bytes();
      if (!batch_rows || rows + *batch_rows > max_early_merge_rows ||
          (!batches.empty() && bytes + batch_bytes > _early_merge_limits.merge_bytes)) {
        break;
      }
      rows += *batch_rows;
      bytes += batch_bytes;
      batches.push_back(repo.pop_data_batch_by_id(id, *partition));
    }
    if (batches.size() > 1) {
      _early_merges->on_taken(bytes);
      return std::make_unique<partitioned_operator_data>(
        std::move(batches), *partition, *layout()->placement);
    }
    for (auto& batch : batches) {
      repo.add_data_batch(batch, *partition);
    }
    _early_merges->release(*partition);
  }
  return nullptr;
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
  return std::all_of(get_ports().begin(), get_ports().end(), [](auto const& p) {
    return !p->repo || p->repo->total_size() == 0;
  });
}

std::optional<task_creation_hint> sirius_physical_partition::sizing_hint()
{
  std::lock_guard guard(lock);
  bool const waits_for_early_start =
    may_merge_early() &&
    _arrived_bytes.load(std::memory_order_relaxed) < _early_merge_limits.start_bytes();
  if ((waits_for_early_start || (_enable_size_estimation && !estimated_total_input_bytes())) &&
      !input_complete()) {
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
  auto received  = compute_input_totals();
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
  } else {
    auto const fixed = layout();
    if (!fixed) {
      throw std::logic_error("partition has neither a fixed layout nor an input policy");
    }
    set_layout(*fixed);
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
  if (auto merge = claim_early_merge()) { return merge; }
  if (waits_for_input_group()) { return nullptr; }
  if (_input_observer && !_input_observer->before_claim()) { return nullptr; }
  if (auto group = claim_input_group()) { return group; }
  return sirius_physical_operator::get_next_task_input_data();
}

bool sirius_physical_partition::waits_for_input_group() const
{
  if (!_early_merges || input_complete()) { return false; }
  // Every arrival, and the end of the input, asks for a task again.
  auto const batches = _arrived_batches.load(std::memory_order_relaxed);
  if (batches == 0) { return false; }
  auto const waiting =
    memory::saturating_mul(ports.begin()->second->repo->total_size(),
                           _arrived_bytes.load(std::memory_order_relaxed) / batches);
  return waiting < std::min<uint64_t>(operator_options().concat_batch_bytes,
                                      _early_merge_limits.start_bytes());
}

std::unique_ptr<operator_data> sirius_physical_partition::claim_input_group()
{
  auto const routing = layout();
  // A task that hashes one batch into n partitions leaves n batches, so many small inputs leave
  // n times as many smaller ones: an exchange cuts every batch of its producer into one piece per
  // worker before they arrive here. The inputs of one task are instead taken up to
  // concat_batch_bytes, and their rows of one partition leave as one batch.
  // The cap aims to keep the characters of a group's STRING columns under the size where cuDF
  // moves a strings column to 64-bit offsets. A batch's size can be an estimate (a projection's
  // view), so hash_partition() checks the characters again. Neither bounds a dictionary carrier
  // that concatenate_carriers() decodes: its strings can be larger than the group.
  // An early start has more partitions than the input may need. It leaves the characters to that
  // check, so that a group is large enough for its output batches not to get small: small ones are
  // slow to move to host memory and back.
  auto group_bytes = operator_options().concat_batch_bytes;
  if (!_early_merges) {
    group_bytes = std::min<uint64_t>(
      group_bytes, static_cast<uint64_t>(std::numeric_limits<cudf::size_type>::max()));
  }
  if (!routing || routing->mode != partition_mode::hash ||
      routing->placement->num_partitions() < 2 || group_bytes == 0 || ports.size() != 1) {
    return nullptr;
  }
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
  // The queue's IDs are copied when the last copy has been walked to its end, not once per task:
  // a task stops at the first batch that does not fit, and the next task starts there.
  bool copied = false;
  // The first batch this task passed over, in _claim_ids.
  std::optional<std::size_t> passed_over;
  while (true) {
    if (_claim_next == _claim_ids.size()) {
      if (copied) { break; }
      _claim_ids  = port->repo->get_batch_ids(0);
      _claim_next = 0;
      copied      = true;
      passed_over.reset();
      continue;
    }
    auto const id    = _claim_ids[_claim_next];
    auto const batch = port->repo->get_data_batch_by_id(id, 0);
    if (!batch) {
      ++_claim_next;
      continue;
    }
    // A group is of one memory space, so that its task copies no batch from another GPU: where
    // a batch is tells where its task runs. A batch whose lock is taken (a spill in flight) joins
    // no group now.
    cucascade::memory::memory_space const* space = nullptr;
    uint64_t batch_bytes                         = 0;
    if (auto const locked = batch->try_to_read_only(); locked && locked->get_data()) {
      space       = locked->get_memory_space();
      batch_bytes = locked->get_data()->get_uncompressed_data_size_in_bytes();
    }
    if (!group.empty() && (space == nullptr || space != group_space)) {
      if (!passed_over) { passed_over = _claim_next; }
      ++_claim_next;
      continue;
    }
    // A batch that passes the budget alone is a task of its own, as before.
    if (!group.empty() && batch_bytes > group_bytes - std::min(bytes, group_bytes)) { break; }
    ++_claim_next;
    if (auto claimed = port->repo->pop_data_batch_by_id(id, 0)) {
      group.push_back(std::move(claimed));
      group_space = space;
      bytes       = memory::saturating_add(bytes, batch_bytes);
      // A first batch that could not be read is a task of its own.
      if (group_space == nullptr) { break; }
      // A task holds its inputs, a reordered copy of each and its outputs at once, about three
      // times its group, and a retry after an out-of-memory holds the same group again. A group
      // on a GPU therefore stays under an eighth of what that GPU may use, by the sizes its
      // batches report. A group of batches on the host tier is not capped: where its task will
      // run is not known here.
      if (group.size() == 1 && group_space->get_tier() == cucascade::memory::Tier::GPU &&
          group_space->get_max_memory() > 0) {
        group_bytes = std::min<uint64_t>(group_bytes, group_space->get_max_memory() / 8);
      }
    }
  }
  // A batch that was passed over is first in line for the next task: the walk goes back to it,
  // and finds no batch for the IDs this task claimed after it.
  if (passed_over) { _claim_next = *passed_over; }
  if (group.empty()) { return nullptr; }
  return std::make_unique<pipelineable_operator_data>(std::move(group));
}

void sirius_physical_partition::on_input_batch_pushed(std::string_view port,
                                                      cucascade::data_batch& batch)
{
  if (may_merge_early()) {
    _arrived_bytes.fetch_add(get_batch_rows_and_bytes(batch).bytes, std::memory_order_relaxed);
    _arrived_batches.fetch_add(1, std::memory_order_relaxed);
  }
  if (_input_observer) { _input_observer->on_arrival(port, batch); }
}

void sirius_physical_partition::on_finalize_operator()
{
  if (_input_observer) { _input_observer->finalize_input(); }
  if (_early_merges) {
    auto const merged = _early_merges->merged();
    SIRIUS_LOG_INFO(
      "sirius_physical_partition id {}: merged grouped partials early in {} tasks, {} rows in, {} "
      "rows out, {} bytes arrived",
      this->get_operator_id(),
      merged.merges,
      merged.rows_in,
      merged.rows_out,
      _arrived_bytes.load(std::memory_order_relaxed));
  }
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
  auto const fallback = memory::saturating_mul(stats.bytes, std::size_t{2});
  // These statistics contain total bytes, not per-column sizes. Variable-width columns,
  // key normalization, and stable sorting can expand the temporary; retain the old estimate
  // when the schema alone cannot describe the column-cloning working set.
  if (!resolved || types.size() < 2 || _spec.preserve_input_order ||
      std::any_of(get_alternate_physical_types().begin(),
                  get_alternate_physical_types().end(),
                  [](auto const& type) { return type.has_value(); })) {
    return fallback;
  }
  std::size_t row_width     = 0;
  std::size_t largest_width = 0;
  for (std::size_t c = 0; c < types.size(); ++c) {
    auto const physical = has_physical_overrides()
                            ? std::optional<cudf::data_type>{get_physical_types()[c]}
                            : get_cudf_type(types[c]);
    if (!physical || !cudf::is_fixed_width(*physical)) { return fallback; }
    for (std::size_t k = 0; k < _spec.key_cast_types.size(); ++k) {
      if (_spec.key_columns[k] == static_cast<int>(c) &&
          _spec.key_cast_types[k].id() != cudf::type_id::EMPTY &&
          _spec.key_cast_types[k] != *physical) {
        return fallback;
      }
    }
    auto const width = static_cast<std::size_t>(cudf::size_of(*physical));
    row_width        = memory::saturating_add(row_width, width);
    largest_width    = std::max(largest_width, width);
  }
  if (row_width == 0 || stats.bytes == 0) { return fallback; }

  // Byte-derived rows deliberately include any masks/padding in the input. Allow one
  // validity bit per row for the largest column and alignment for data/mask buffers in
  // the reordered table and every nonempty output partition.
  auto const rows    = stats.bytes / row_width + (stats.bytes % row_width != 0);
  auto const mask    = rows / 8 + (rows % 8 != 0);
  auto const largest = std::min(
    stats.bytes, memory::saturating_add(memory::saturating_mul(rows, largest_width), mask));
  auto const partitions = std::min(rows, resolved->placement->num_partitions());
  auto const padding    = memory::saturating_mul(
    memory::saturating_mul(memory::saturating_add(partitions, 1), types.size()),
    std::size_t{2} * rmm::CUDA_ALLOCATION_ALIGNMENT);
  // Mirror cuDF 26.10's dispatch: the global-memory path has no per-block histograms.
  // The executor manager selects its execution device before requesting this estimate.
  // If device attributes are unavailable, retain the larger per-block estimate.
  auto const num_partitions = resolved->placement->num_partitions();
  bool per_block_histograms = true;
  int device = 0, shared_memory_bytes = 0;
  if (cudaGetDevice(&device) == cudaSuccess &&
      cudaDeviceGetAttribute(&shared_memory_bytes, cudaDevAttrMaxSharedMemoryPerBlock, device) ==
        cudaSuccess &&
      shared_memory_bytes > 0) {
    per_block_histograms =
      num_partitions < static_cast<std::size_t>(shared_memory_bytes) / sizeof(cudf::size_type);
  }
  // Both paths keep row maps and a global histogram. Allow a third row-index array for
  // nullable/wide-column gathering or scatter. Count empty partitions in the histograms too.
  auto histogram_entries = memory::saturating_add(num_partitions, std::size_t{1});
  if (per_block_histograms) {
    auto const rows_per_block = num_partitions <= 1024 ? std::size_t{4096} : std::size_t{256};
    auto const blocks         = rows / rows_per_block + (rows % rows_per_block != 0);
    histogram_entries         = memory::saturating_add(
      histogram_entries,
      memory::saturating_mul(memory::saturating_mul(blocks, num_partitions), std::size_t{2}));
  }
  auto const workspace = memory::saturating_mul(
    memory::saturating_add(memory::saturating_mul(rows, std::size_t{3}), histogram_entries),
    sizeof(cudf::size_type));
  auto const hashing_peak =
    memory::saturating_add(memory::saturating_add(stats.bytes, workspace), padding);
  // Additional allocations only: the remaining reordered columns and completed outputs
  // total roughly N, with at most one column's source and destination overlapping. Input
  // materialization is charged separately by the executor. Other cuDF scratch is still
  // heuristic; execution history and OOM retry floors continue to apply. Do not cap hashing
  // at 2N: row-index workspace can exceed the payload for narrow schemas.
  auto const cloning_peak = std::min(
    fallback, memory::saturating_add(memory::saturating_add(stats.bytes, largest), padding));
  return std::max(hashing_peak, cloning_peak);
}

}  // namespace op
}  // namespace sirius
