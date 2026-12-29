/*
 * Copyright 2026, Sirius Contributors.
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

#include "scan_manager/load_balancing_scan_batch_coalescer.hpp"

#include "op/scan/duckdb_native_gpu_ingestible.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "scan_manager/readahead_scan_manager.hpp"
#include "sirius_context.hpp"
#include "transparent/read_view_registry.hpp"  // IWYU pragma: keep

#include <stdexcept>
#include <stop_token>
#include <utility>

namespace sirius::scan_manager {

load_balancing_scan_batch_coalescer::metadata_processing_state*
load_balancing_scan_batch_coalescer::register_pipeline(
  op::scan::sirius_gpu_scan_operator* scan_op,
  std::shared_ptr<balancing_strategy> balancer,
  std::shared_ptr<readahead_scan_manager> readahead)
{
  if (!scan_op) return nullptr;

  auto connector   = scan_op->get_split_connector().shared_from_this();
  auto ingestible  = scan_op->get_ingestible().shared_from_this();
  auto coalescer   = ingestible->create_batch_coalescer();
  auto uid         = scan_op->get_operator_id();
  auto pipeline_id = scan_op->get_pipeline()->get_pipeline_id();
  auto state       = std::make_unique<metadata_processing_state>(uid,
                                                           pipeline_id,
                                                           std::move(coalescer),
                                                           std::move(connector),
                                                           std::move(balancer),
                                                           std::move(readahead));
  _pipeline_order.push_back(uid);
  auto state_ptr = state.get();
  _slots[uid]    = std::move(state);
  return state_ptr;
}

void load_balancing_scan_batch_coalescer::register_coordinator_source(
  op::scan::sirius_gpu_scan_operator* scan,
  split_provider& provider,
  preparation_coordinator& coordinator)
{
  auto slot = _slots.at(scan->get_operator_id());
  if (slot->batch_provider) throw std::logic_error("cached slot cannot have a disk consumer");
  if (slot->publication) throw std::logic_error("scan slot already has a coordinator consumer");
  auto const* native =
    dynamic_cast<op::scan::duckdb_native_gpu_ingestible const*>(&scan->get_ingestible());
  if (native && native->metadata_walk_pending())
    throw std::logic_error("native metadata must be prepared on the statement path before start");

  auto provider_sources = provider.make_preparation_sources();
  if (native && provider_sources.size() != 1)
    throw std::logic_error("native disk visibility requires a single source");
  std::vector<preparation_coordinator::source> sources;
  sources.reserve(provider_sources.size());
  for (auto& provider_source : provider_sources) {
    if (!provider_source.try_claim || !provider_source.close)
      throw std::invalid_argument("incomplete provider preparation source");
    preparation_coordinator::source source;
    source.coalescer = std::move(provider_source.coalescer);
    if (!source.coalescer && provider_sources.size() == 1) source.coalescer = slot->coalescer;
    if (native) {
      if (!source.coalescer || source.coalescer != slot->coalescer)
        throw std::logic_error("native disk coalescer changed");
      native->check_disk_binding(*source.coalescer, scan->query_token(), slot->op_id);
    }
    source.execution = provider_source.execution;
    source.try_claim = std::move(provider_source.try_claim);
    source.construct = [slot, disk = native != nullptr, query = scan->query_token()](
                         std::unique_ptr<op::scan::scan_info> batch) {
      mvcc_chunk_mask mask;
      if (disk) {
        auto const* split = dynamic_cast<op::scan::duckdb_native_scan_info const*>(batch.get());
        if (!split || split->is_insert_delta || !split->visibility ||
            !split->visibility->matches(query, slot->op_id, split->contract_id()))
          throw std::logic_error("missing or mismatched native batch visibility");
        mask = split->visibility->mask;
      }
      auto device = slot->balancer->get_next_gpu(slot->pipeline_id);
      auto input  = std::make_unique<op::scan::scan_operator_input>(
        std::move(batch),
        slot->readahead,
        slot->op_id,
        device,
        op::scan::scan_operator_input::prefetch_start::deferred);
      if (disk) input->mvcc_keep_mask = std::move(mask);
      auto bytes = input->get_estimated_size_in_bytes();
      return preparation_coordinator::publication{std::move(input), bytes};
    };
    source.destination = slot->connector;
    source.close       = std::move(provider_source.close);
    source.bind_wakeup = std::move(provider_source.bind_wakeup);
    sources.push_back(std::move(source));
  }
  coordinator.add_sources(std::move(sources), [slot] {
    if (slot->readahead) slot->readahead->mark_operator_closed(slot->op_id);
  });
  slot->publication = coordinator.publication_gate();
}

void load_balancing_scan_batch_coalescer::use_cached_entries_for_pipeline(
  op::scan::sirius_gpu_scan_operator* scan_op, std::unique_ptr<databatch_provider> provider)
{
  if (!scan_op) return;
  auto uid = scan_op->get_operator_id();
  auto it  = _slots.find(uid);
  if (it == _slots.end()) { return; }
  auto& state = *it->second;
  // Cached batches always reach post_filter_and_project unfiltered, so the
  // op's row filter (when present) runs against every drained split — record
  // that so each split's working-set estimate covers the filter-by-copy peak.
  state.row_filter_pending = scan_op->get_ingestible().has_row_filter();
  state.scan_op            = scan_op;
  state.attach_batch_provider(std::move(provider));
}

void load_balancing_scan_batch_coalescer::slot_loop(std::size_t pipeline_id,
                                                    std::stop_token const& stop)
{
  if (stop.stop_requested()) { return; }
  auto it = _slots.find(pipeline_id);
  if (it == _slots.end()) { return; }
  auto& state = *it->second;
  if (state.batch_provider) process_cached_entries(state, stop);
}

void load_balancing_scan_batch_coalescer::process_cached_entries(metadata_processing_state& state,
                                                                 std::stop_token const& stop)
{
  auto* scan = state.scan_op;
  if (!scan) {
    state.connector->close(
      std::make_exception_ptr(std::logic_error("cached scan slot is missing its scan operator")));
    return;
  }
  drain_cached_provider(*state.batch_provider,
                        *state.connector,
                        stop,
                        state.row_filter_pending,
                        scan->contract_id(),
                        scan->query_token(),
                        scan->certificate_observer(),
                        scan->read_views() && scan->read_views()->injections.invalidate_pin_witness,
                        dynamic_cast<op::scan::duckdb_native_ingestible_table_info const*>(
                          &scan->get_ingestible().table_info()) != nullptr,
                        state.readahead,
                        state.op_id,
                        state.publication);
}

void load_balancing_scan_batch_coalescer::drain_cached_provider(databatch_provider& provider,
                                                                split_connector& connector,
                                                                std::stop_token const& stop,
                                                                bool row_filter_pending)
{
  drain_cached_provider(
    provider, connector, stop, row_filter_pending, op::scan::scan_contract_id{0}, uint64_t{0});
}

void load_balancing_scan_batch_coalescer::drain_cached_provider(
  databatch_provider& provider,
  split_connector& connector,
  std::stop_token const& stop,
  bool row_filter_pending,
  std::shared_ptr<readahead_scan_manager> readahead,
  std::size_t operator_id)
{
  drain_cached_provider(provider,
                        connector,
                        stop,
                        row_filter_pending,
                        op::scan::scan_contract_id{0},
                        uint64_t{0},
                        nullptr,
                        false,
                        false,
                        std::move(readahead),
                        operator_id);
}

void load_balancing_scan_batch_coalescer::drain_cached_provider(
  databatch_provider& provider,
  split_connector& connector,
  std::stop_token const& stop,
  bool row_filter_pending,
  op::scan::scan_contract_id expected,
  uint64_t query_token,
  duckdb::SiriusContext* observer,
  bool invalidate_witness,
  bool native_pin,
  std::shared_ptr<readahead_scan_manager> readahead,
  std::size_t operator_id,
  std::shared_ptr<preparation_gate> publication)
{
  auto publish = [&](std::unique_ptr<op::operator_data> split) {
    auto bytes = split->get_estimated_size_in_bytes();
    std::unique_lock<std::mutex> gate;
    if (publication) {
      gate = std::unique_lock(publication->mutex);
      if (publication->closed) return false;
      publication->check_interrupted();
    }
    auto& input = static_cast<op::scan::scan_operator_input&>(*split);
    if (input.has_scan_metadata()) input.initialize_prefetch();
    connector.push_split_sized(std::move(split), bytes);
    return true;
  };
  // Close on every exit so readahead can retire the operator after its last split.
  auto close_slot = [&connector, &readahead, operator_id](std::exception_ptr const& ex = nullptr) {
    if (readahead) { readahead->mark_operator_closed(operator_id); }
    connector.close(ex);
  };

  try {
    while (!stop.stop_requested()) {
      if (publication) {
        std::lock_guard gate(publication->mutex);
        if (publication->closed) break;
        publication->check_interrupted();
      }
      auto next = provider.get_next_batch();
      // The external-use guard was acquired before this worker could touch the query.
      if (publication) {
        std::lock_guard gate(publication->mutex);
        if (publication->closed) break;
        publication->check_interrupted();
      }
      if (next.data) {
        auto validation = provider.validation;
        if (expected != 0) {
          // Nothing has published this batch yet: even the memory prefetcher
          // must only see batches that passed admission for this operator/query.
          if (invalidate_witness) validation.query_token ^= 1;
          try {
            if (provider.contract_id != expected)
              throw std::runtime_error("resident scan contract mismatch");
            if (native_pin && (!validation.iteration.applies || !validation.visibility.applies))
              throw op::scan::certificate_incomplete(
                expected, {}, "resident native applicability missing");
            op::scan::admit_resident_batch(expected, validation, query_token);
          } catch (op::scan::certificate_incomplete const&) {
            if (observer) observer->record_transparent_certificate_incomplete();
            throw;
          } catch (...) {
            if (observer) observer->record_transparent_certificate_mismatch();
            throw;
          }
        }
        auto split = std::make_unique<op::scan::scan_operator_input>(
          std::move(next.data), readahead, operator_id);
        if (expected != 0) {
          split->resident_contract_id = expected;
          split->resident_validation  = validation;
        }
        split->mvcc_keep_mask               = std::move(next.mvcc_keep_mask);
        split->needs_carrier_conversion     = next.needs_carrier_conversion;
        split->conversion_destination_bytes = next.conversion_destination_bytes;
        split->row_filter_pending           = row_filter_pending;
        split->origin                       = std::move(next.origin);
        split->decode_attached              = std::move(next.decode_attached);
        if (!publish(std::move(split))) break;
        continue;
      }
      if (next.scan_info) {
        // Insert-delta split. row_filter_pending stays false: scan_info
        // splits fold filter costs into their own estimates. Prefetch initialization
        // follows publication admission; host-backed splits have no file ranges,
        // so the hints no-op.
        std::optional<int> device;
        if (next.preferred_device >= 0) { device = next.preferred_device; }
        auto split = std::make_unique<op::scan::scan_operator_input>(
          std::move(next.scan_info),
          readahead,
          operator_id,
          device,
          op::scan::scan_operator_input::prefetch_start::deferred);
        split->mvcc_keep_mask = std::move(next.mvcc_keep_mask);
        if (!publish(std::move(split))) break;
        continue;
      }
      break;  // end-of-stream
    }
    close_slot();
  } catch (...) {
    // Surface the provider failure to the consumer: get_next_split() rethrows
    // once the queue drains. Without this close the connector never closes —
    // the dispatcher swallows task exceptions — and the query hangs silently.
    auto error = std::current_exception();
    if (publication && publication->report_error) publication->report_error(error);
    close_slot(error);
  }
}

}  // namespace sirius::scan_manager
