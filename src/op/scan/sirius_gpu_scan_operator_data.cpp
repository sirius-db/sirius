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

// sirius
#include "compression/compressed_representation.hpp"
#include "transparent/replay_admission.hpp"

#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/memory_resource>

#include <compression/decompression_pushdown_policy.hpp>
#include <cucascade/cudf/datasource.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/io_context.hpp>
#include <data/sirius_converter_registry.hpp>
#include <late_mat/column_origin.hpp>
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>
#include <op/scan/decoded_batch_representation.hpp>
#include <op/scan/sirius_gpu_scan_operator_data.hpp>
#include <pipeline/batch_lock_utils.hpp>
#include <scan_manager/readahead_scan_manager.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace sirius::op::scan {

namespace {

// What a decode of this resident split's compressed batch is expected to do to
// its size. All-false for anything else — including post-convert states, where
// the data is no longer a compressed representation.
sirius::decompression_pushdown_scan::compaction_forecast pushdown_compaction_forecast(
  scan_operator_input const& split)
{
  if (!split.is_resident()) { return {}; }
  auto batch      = split.get_cached_batch();
  auto ro         = batch->to_read_only();
  auto const* rep = dynamic_cast<sirius::compressed_device_representation const*>(ro.get_data());
  if (rep == nullptr || !rep->pushdown_scan()) { return {}; }
  auto const& indices = rep->selected_indices();
  std::vector<std::size_t> identity;
  if (!indices.has_value()) {
    identity.resize(rep->column_names().size());
    std::iota(identity.begin(), identity.end(), std::size_t{0});
  }
  return rep->pushdown_scan()->forecast_compaction(rep->table(),
                                                   indices.has_value() ? *indices : identity);
}

// Ask every cache @p split staged chunks in to run an eviction pass.  The
// cache's evictor only runs when something is queued for it, and disposing a
// request queues nothing: under `eviction: idle` the chunks of the last splits
// of a scan would otherwise stay pinned until some later request arrived.  The
// byte count only has to be non-zero -- an idle cache reclaims every chunk no
// live request names on each pass.
void wake_cache_evictors(scan_info const& split)
{
  cucascade::io::cache::fs_cache* woken = nullptr;
  for (auto const& ds : split.datasources()) {
    auto const chunks = ds->cache_chunk_count();
    if (chunks == 0) { continue; }
    auto const io_ctx = ds->io_ctx();
    auto* cache       = io_ctx ? io_ctx->cache() : nullptr;
    // One wake per cache is enough; a split's datasources almost always share one.
    if (cache == nullptr || cache == woken) { continue; }
    cache->evict(chunks * cache->chunk_size());
    woken = cache;
  }
}

}  // namespace

membership_snapshot snapshot_membership_probes(decode_selection const& selection,
                                               std::size_t n_slots)
{
  membership_snapshot snap;
  snap.generation  = selection.generation;
  snap.measurement = {.measure = selection.measure, .complete = selection.complete};
  snap.probes.resize(n_slots);
  for (std::size_t order = 0; order < selection.steps.size(); ++order) {
    auto const& step       = selection.steps[order];
    auto const& filter     = step.representative.filter;
    auto const* applicable = dynamic_cast<sirius::op::sirius_mask_applicable const*>(filter.get());
    if (applicable == nullptr || step.column_index < 0 ||
        std::cmp_greater_equal(step.column_index, n_slots)) {
      throw std::invalid_argument(
        "decode selection step names a filter that cannot compute masks or a missing slot");
    }
    // The actual execution device is selected after attachment. The closure retains its filter
    // and resolves the local replica when the decoder invokes it on that device.
    int const use_current_device = -1;
    // Equal ranks with ascending key counts make the decoder keep the consumer's probe order. The
    // tag is the position of the step's representative in `attached`, which becomes the batch's
    // decode history.
    snap.probes[step.column_index].push_back(
      {[f = filter, applicable](cudf::column_view const& keys,
                                std::uint32_t const* prior_mask_words,
                                ::cuda::stream_ref stream,
                                ::cuda::mr::device_resource_ref mr) {
         return applicable->compute_mask(keys, prior_mask_words, use_current_device, stream, mr);
       },
       0,
       order + 1,
       snap.attached.size()});
    snap.attached.insert(snap.attached.end(), step.represented.begin(), step.represented.end());
  }
  return snap;
}

std::optional<detail::membership_refresh> detail::refresh_membership_probes(
  std::shared_ptr<const sirius::decompression_pushdown_scan> const& current,
  std::size_t n_slots,
  dynamic_filter_consumer const* consumer,
  membership_attach_options options)
{
  if (!consumer && !current) { return std::nullopt; }
  std::vector<binding> bindings;
  if (options.enable_fused_scan_filter &&
      (!current || current->request().enable_fused_scan_filter) && consumer &&
      !options.selection_unprofitable && !options.uncomposed_mvcc_mask) {
    for (auto const& entry : consumer->decode_bindings()) {
      if (entry.column_index >= 0 && std::cmp_less(entry.column_index, n_slots)) {
        bindings.push_back(entry);
      }
    }
  }
  // Without bindings there is nothing to select, so skip the channel snapshot and gate locks.
  auto selection = bindings.empty() ? decode_selection{} : consumer->select_for_decode(bindings);
  auto const clears_probes =
    current && std::ranges::any_of(current->request().columns,
                                   [](auto const& column) { return !column.membership.empty(); });
  // A decode request without probes decodes exactly like none.
  if (selection.steps.empty() && !clears_probes) { return membership_refresh{}; }
  auto snap = snapshot_membership_probes(selection, n_slots);
  sirius::pushdown_request fallback;
  fallback.enable_fused_scan_filter = options.enable_fused_scan_filter;
  fallback.fused_scan               = options.fused_scan;
  auto const base =
    current ? current
            : std::make_shared<const sirius::decompression_pushdown_scan>(std::move(fallback));
  return membership_refresh{
    base->with_membership_probes(std::move(snap.probes), snap.generation, snap.measurement),
    std::move(snap.attached)};
}

scan_operator_input::scan_operator_input(
  std::shared_ptr<scan_info> metadata,
  std::shared_ptr<scan_manager::readahead_scan_manager> readahead,
  std::size_t operator_id,
  std::optional<int> preferred_device,
  prefetch_start start)
  : materialization_info(std::move(metadata)),
    _readahead(std::move(readahead)),
    _operator_id(operator_id)
{
  auto const& stored = std::get<std::shared_ptr<scan_info>>(materialization_info);
  if (auto required = stored ? stored->required_device_id() : std::nullopt) {
    int devices = 0;
    CUDF_CUDA_TRY(cudaGetDeviceCount(&devices));
    if (*required < 0 || *required >= devices)
      throw transparent::classified_execution_error(
        transparent::late_failure_cause::physical_input,
        "arrow_layout_unsupported: required source device is unavailable");
    preferred_device = required;
  }
  if (preferred_device.has_value() && *preferred_device >= 0) {
    set_preferred_device_id(*preferred_device);
  }
  if (start == prefetch_start::immediate) initialize_prefetch();
}

void scan_operator_input::initialize_prefetch()
{
  prepare_prefetch();
  publish_prefetch();
}

void scan_operator_input::prepare_prefetch()
{
  if (_prefetch_phase != prefetch_phase::idle) {
    throw std::logic_error("scan input prefetch initialization already attempted");
  }
  _prefetch_phase = prefetch_phase::preparing;
  if (!has_scan_metadata()) {
    _prefetch_phase = prefetch_phase::prepared;
    return;
  }
  auto const& stored    = std::get<std::shared_ptr<scan_info>>(materialization_info);
  auto preferred_device = get_preferred_device_id();

  // Hint BEFORE publishing.  Registration below is what makes this split
  // eligible for prefetching, and the readahead worker can act on it the moment
  // it returns -- so a split published before its datasources carry prefetch
  // handles is one the worker collects, finds nothing to issue for, and retires
  // from the prefetch order for good.
  for (auto const& hint : stored->fadvise_hints()) {
    if (hint.datasource && !hint.ranges.empty()) {
      hint.datasource->fadvise(hint.ranges, preferred_device);
    }
  }
  // Ordered before any read by the publication below, like the hints themselves.
  stored->set_prefetch_device(preferred_device);

  // fadvise only creates chunk entries; preparation attaches the buffers that
  // demand reads can claim and fill even when there is no readahead worker.
  // A readahead worker can prepare again later: already-prepared requests return
  // immediately, and allocation failures remain queued for its eviction retry.
  // Never wait for synchronous eviction while initializing a scan input.
  //
  // Skipped when staging is deferred: the readahead attaches the buffers of the
  // splits it takes, within its memory bound, and every other split is read
  // through the reactor's own staging without ever holding cache memory.
  if (!_prefetch_staging_deferred) { static_cast<void>(stored->prepare_for_prefetching(false)); }

  _prefetch_phase = prefetch_phase::prepared;
}

void scan_operator_input::publish_prefetch()
{
  if (_prefetch_phase != prefetch_phase::prepared)
    throw std::logic_error("scan input must be prepared exactly once before publication");
  _prefetch_phase = prefetch_phase::published;
  if (!has_scan_metadata()) return;
  auto const& stored = std::get<std::shared_ptr<scan_info>>(materialization_info);
  // The publication barrier.  register_scan_task takes the readahead's mutex,
  // which the worker also takes to collect, so the hints above are ordered
  // before any read of them on the worker's side.  Keep this last.
  if (_readahead) { _readahead->register_scan_task(stored, _operator_id); }
}

scan_operator_input::~scan_operator_input()
{
  // The split is done: its slot is free and the readahead worker should pull
  // the next scan off the prefetching order.  Nothing else reports `disposed` —
  // queued/preparing/reading are all reported on the way in — so without this
  // the scheduler would never retire an operator and the budget would never
  // refill.
  try {
    update(cucascade::io::cache::scan_stage::disposed);
  } catch (...) {  // NOLINT(bugprone-empty-catch)
    // A destructor must not throw; a lost dispose costs a delayed refill, and
    // the next split's update recomputes the same state anyway.
  }
}

scan_operator_input::scan_operator_input(
  std::shared_ptr<cucascade::data_batch> cached_batch,
  std::shared_ptr<scan_manager::readahead_scan_manager> readahead,
  std::size_t operator_id)
  : materialization_info(std::move(cached_batch)),
    _readahead(std::move(readahead)),
    _operator_id(operator_id)
{
}

void scan_operator_input::update(cucascade::io::cache::scan_stage site) const
{
  // The manager tracks progress per split, not per operator: one operator emits
  // many splits and they advance independently, so it needs to know which one
  // moved.  Null for a resident cached batch, which has no scan_info.
  scan_info const* task = has_scan_metadata()
                            ? std::get<std::shared_ptr<scan_info>>(materialization_info).get()
                            : nullptr;
  if (task != nullptr) {
    // Publish the split and datasource state before notifying readahead. In
    // particular, a disposed notification is the condition that wakes a memory
    // retry, so the evictor must already be able to observe the cache handles as
    // disposable when that worker wakes.
    std::get<std::shared_ptr<scan_info>>(materialization_info)->set_scan_stage(site);
    // Datasources only, not the fadvise hints: this runs on every stage
    // transition of every split, and the hints carry the split's entire
    // byte-range list with them.
    for (auto const& ds : get_datasources()) {
      ds->update(site);
    }
    // After the handles above read as disposed, so the pass this starts can
    // take their chunks.  Best effort: a wake that cannot be queued must not
    // keep the disposal from reaching the readahead below, and the chunks are
    // still reclaimed on the evictor's next pass.
    if (site == cucascade::io::cache::scan_stage::disposed && _prefetch_staging_deferred) {
      try {
        wake_cache_evictors(*task);
      } catch (...) {  // NOLINT(bugprone-empty-catch)
      }
    }
  }
  if (_readahead) { _readahead->update_scan_state(_operator_id, task, site); }
}

void scan_operator_input::prepare_for_processing(
  const ::cucascade::memory::memory_space* requested_memory_space, ::cuda::stream_ref stream)
{
  gpu_memory_space = const_cast<::cucascade::memory::memory_space*>(requested_memory_space);
  if (!std::holds_alternative<std::shared_ptr<cucascade::data_batch>>(materialization_info)) {
    update(cucascade::io::cache::scan_stage::preparing);
    return;
  }
  auto batch = std::get<std::shared_ptr<cucascade::data_batch>>(materialization_info);

  if (batch && keep_compressed && !mvcc_keep_mask.has_mask()) {
    auto ro         = batch->to_read_only();
    auto const* rep = dynamic_cast<sirius::compressed_device_representation const*>(ro.get_data());
    compressed_passthrough = rep != nullptr && rep->has_table() && !rep->pushdown_scan() &&
                             !rep->visibility_mask().has_mask() && requested_memory_space &&
                             ro.get_memory_space() &&
                             ro.get_memory_space()->get_id() == requested_memory_space->get_id();
  }

  if (batch && !stolen_table && !stolen_table_consumed && !compressed_passthrough) {
    bool needs_upload      = false;
    bool needs_device_copy = false;
    {
      auto ro          = batch->to_read_only();
      auto const* data = ro.get_data();
      // Convert when the data is not on the GPU tier, OR when it is on the GPU
      // tier but not already a plain gpu_table_representation (e.g. a
      // compressed_device_representation, which its converter decodes in place on the
      // GPU that holds it and copies to the assigned GPU first on any other).
      auto const* gpu_rep = dynamic_cast<const ::cucascade::gpu_table_representation*>(data);
      needs_upload =
        data != nullptr && (ro.get_current_tier() != ::cucascade::memory::Tier::GPU || !gpu_rep);
      needs_device_copy = gpu_rep && requested_memory_space && ro.get_memory_space() &&
                          ro.get_memory_space()->get_id() != requested_memory_space->get_id();
      if (!needs_upload && gpu_rep) { record_decode_outcome(data); }
    }
    if (needs_device_copy) {
      // Admission may override the pinned table's locality. Reuse the pipeline
      // clone path: keep shared pin storage on its original GPU, and bind only
      // this input to the copy on the executor's device. The helper rechecks
      // residency under its lock and waits for the source writer before copying.
      auto prepared =
        pipeline::lock_and_prepare_batch(batch, requested_memory_space, stream, preparation_stop());
      if (!prepared) throw std::runtime_error("Cannot prepare cached scan on its assigned GPU");
      std::visit(
        [&](auto& locked) {
          record_decode_outcome(locked.ro_lock.get_data());
          if constexpr (std::is_same_v<std::decay_t<decltype(locked)>,
                                       pipeline::lock_to_new_batch>) {
            batch                = locked.new_batch;
            materialization_info = batch;
          }
        },
        *prepared);
    }
    if (needs_upload && requested_memory_space) {
      auto& registry = ::sirius::converter_registry::get();
      // Only this exclusive wait observes the query's stop; the shared lock above still blocks.
      auto mut = pipeline::acquire_mutable_batch(batch, preparation_stop());
      // Prefetch can finish between the read-only check and this exclusive lock.
      bool const converted_here =
        mut.get_current_tier() != ::cucascade::memory::Tier::GPU ||
        dynamic_cast<cucascade::gpu_table_representation*>(mut.get_data()) == nullptr;
      if (converted_here) {
        bool const selection_unprofitable =
          pushdown_selection_unprofitable &&
          pushdown_selection_unprofitable->load(std::memory_order_relaxed);
        if (selection_unprofitable || !enable_fused_scan_filter) {
          // An earlier batch of this scan reported that compacting during decode
          // does not pay off; selectivity is uniform across batches, so drop the
          // row selection and stop paying for the attempt. Only the per-query
          // projected clone is touched — never the shared pin — and only this
          // operator's splits: another query's scan decides fresh.
          auto drop_row_selection = [this](auto* rep) {
            if (!enable_fused_scan_filter) {
              auto request =
                rep->pushdown_scan() ? rep->pushdown_scan()->request() : sirius::pushdown_request{};
              request.enable_fused_scan_filter = false;
              request.fused_scan               = fused_scan;
              rep->set_pushdown_scan(
                std::make_shared<const sirius::decompression_pushdown_scan>(std::move(request)));
            }
            if (rep->pushdown_scan()) {
              rep->set_pushdown_scan(rep->pushdown_scan()->without_row_selection());
            }
          };
          if (auto* device_rep =
                dynamic_cast<::sirius::compressed_device_representation*>(mut.get_data())) {
            drop_row_selection(device_rep);
          } else if (auto* host_rep =
                       dynamic_cast<::sirius::compressed_host_representation*>(mut.get_data())) {
            drop_row_selection(host_rep);
          }
        }
        // Hand the scan's restore types to the decode, so a compacted decode can write a
        // narrow-stored column directly in the type the scan would otherwise cast it to.
        if (!decode_restore_types.empty()) {
          // A dictionary carrier changes even a plain decode, so it gets a request of its own;
          // widening targets only matter to a compacted decode.
          bool const any_dictionary = std::ranges::any_of(
            decode_restore_types, [](auto t) { return t.id() == cudf::type_id::DICTIONARY32; });
          auto attach_output_types = [&](auto* rep) {
            auto const current = rep->pushdown_scan();
            if (!current && !any_dictionary) { return; }
            std::vector<std::optional<cudf::data_type>> types(decode_restore_types.begin(),
                                                              decode_restore_types.end());
            rep->set_pushdown_scan(
              current ? current->with_output_types(std::move(types))
                      : std::make_shared<const sirius::decompression_pushdown_scan>(
                          sirius::pushdown_request{.output_types = std::move(types)}));
          };
          if (auto* device_rep =
                dynamic_cast<::sirius::compressed_device_representation*>(mut.get_data())) {
            attach_output_types(device_rep);
          } else if (auto* host_rep =
                       dynamic_cast<::sirius::compressed_host_representation*>(mut.get_data())) {
            attach_output_types(host_rep);
          }
        }
        // Only original compressed input can become a clean sampling opportunity. A reused
        // conversion keeps its history, including when a previous prepare failed after conversion.
        if (!_decoded_input_reused) {
          auto refresh = [&](auto* rep) {
            attach_membership_probes(*rep,
                                     consumer.get(),
                                     {.enable_fused_scan_filter = enable_fused_scan_filter,
                                      .fused_scan               = fused_scan,
                                      .selection_unprofitable   = selection_unprofitable,
                                      .uncomposed_mvcc_mask     = mvcc_keep_mask.has_mask() &&
                                                              !rep->visibility_mask().has_mask()},
                                     decode_attached);
          };
          if (auto* rep = dynamic_cast<sirius::compressed_device_representation*>(mut.get_data())) {
            refresh(rep);
          } else if (auto* rep =
                       dynamic_cast<sirius::compressed_host_representation*>(mut.get_data())) {
            refresh(rep);
          }
        }
        // A deferral on this scan makes the rowid positional in the pinned chunk, so a decode
        // that compacts has to say which rows it kept. Only added where a request already
        // exists: with none the decode drops no rows.
        if (late_mat_wants_survivors) {
          auto ask_for_survivors = [](auto* rep) {
            if (rep->pushdown_scan()) {
              rep->set_pushdown_scan(rep->pushdown_scan()->with_survivor_reporting());
            }
          };
          if (auto* device_rep =
                dynamic_cast<::sirius::compressed_device_representation*>(mut.get_data())) {
            ask_for_survivors(device_rep);
          } else if (auto* host_rep =
                       dynamic_cast<::sirius::compressed_host_representation*>(mut.get_data())) {
            ask_for_survivors(host_rep);
          }
        }
        try {
          mut.convert_to<cucascade::gpu_table_representation>(
            registry, requested_memory_space, stream);
        } catch (...) {
          _decoded_input_reused =
            _decoded_input_reused ||
            dynamic_cast<cucascade::gpu_table_representation*>(mut.get_data()) != nullptr;
          throw;
        }
      }
      record_decode_outcome(mut.get_data());

      // Conversion produces a fresh owned table for this split (raw GPU pins and prefetched
      // tables fail converted_here), so a filter-free scan may
      // transfer its columns without touching shared pin storage. A decode-row-filtered split has
      // no filter copy left to make, so it regains the steal regardless of row_filter_pending.
      // Masked splits keep the view path: they filter by copy and need the source view alive. A
      // carrier-converting split retains the whole source until execute's transactional steal has
      // built every replacement cast; a non-converting split can detach immediately because no
      // allocating GPU operation follows the take, so an OOM retry can never re-enter materialize
      // on a consumed split. A deferring split breaks that premise — substitution allocates the
      // rowid after the take — so it keeps the view path and the wrapper keeps its source.
      if (converted_here && converted_table_transferable() && late_mat_wants_survivors) {
        _decoded_table_kept = true;
      } else if (converted_here && converted_table_transferable()) {
        if (auto* gpu_rep = dynamic_cast<::cucascade::gpu_table_representation*>(mut.get_data())) {
          auto& space        = gpu_rep->get_memory_space();
          stolen_table_bytes = gpu_rep->get_size_in_bytes();
          if (needs_carrier_conversion) {
            // Same eligibility as the direct steal below (the enclosing gate): unfiltered, or
            // decode-row-filtered. Execute additionally requires the ingestible's assembly to be
            // a leading identity before consuming a decode-filtered pending split, because the
            // transactional steal bypasses post_filter_and_project.
            converted_table_steal_pending = true;
          } else {
            stolen_table = gpu_rep->release_table(stream);
            // The batch cannot hold null data and its size/view queries dereference the table, so
            // leave a valid empty placeholder.
            mut.set_data(std::make_unique<::cucascade::gpu_table_representation>(
              std::make_unique<cudf::table>(), space, ::cuda::stream_ref{cudaStream_t{}}));
          }
        }
      }
    }
  }

  if (batch) {
    auto ro          = batch->to_read_only();
    gpu_memory_space = ro.get_memory_space();
    if (requested_memory_space && gpu_memory_space &&
        gpu_memory_space->get_id() != requested_memory_space->get_id()) {
      throw std::runtime_error("Cached scan batch is not on its assigned GPU");
    }
  }
}

void scan_operator_input::record_decode_outcome(::cucascade::idata_representation const* data)
{
  // A decoded table, fresh or adopted, is a reused conversion on any retry: it keeps its history.
  if (dynamic_cast<::cucascade::gpu_table_representation const*>(data) != nullptr) {
    _decoded_input_reused = true;
  }
  auto const* decoded =
    dynamic_cast<::sirius::decompression_pushdown_batch_representation const*>(data);
  if (decoded == nullptr) { return; }
  report_membership_keep(decoded->outcome().membership_keep);
  // Join filters the decode skipped left these rows unfiltered, so the endpoint may sample them
  // as clean input instead of a decode the filters might have touched.
  if (decoded->outcome().membership_skipped) { decode_attached.clear(); }
  // The converter reports what the decode did as a value on the representation. row_filtered
  // means the whole table-filter conjunction was applied and every column is compacted to the
  // surviving rows — materialize_table maps it to filter_state::ROW_FILTERED so the filter is
  // not re-evaluated. selection_unprofitable means the attempt did not pay off, so the scan's
  // remaining splits skip it. Off-gate the converters install the plain representation and both
  // stay false. Established by src/compression/compressed_scan.cpp: build_chunk_pushdown_config
  // sets config.covers_whole_filter only when the request covered the whole filter and no
  // conjunct was dropped or left untranslated, and decompress_with_pushdown sets
  // outcome.row_filtered only when a compaction was applied under that flag. The transactional
  // steal's filter bypass depends on this — if that gate ever weakens, the steal must stop
  // honoring pushdown_row_filtered; the decode's omission of filter-only columns depends on the
  // same gate.
  auto const& outcome                  = decoded->outcome();
  pushdown_row_filtered                = outcome.row_filtered;
  pushdown_filter_only_columns_dropped = outcome.filter_only_columns_dropped;
  pushdown_predicate_columns           = outcome.predicate_columns;
  pushdown_predicates_enforced         = outcome.predicates_enforced;
  pushdown_compacted                   = outcome.compacted;
  pushdown_survivors                   = outcome.survivor_rows;
  if (pushdown_selection_unprofitable && outcome.selection_unprofitable) {
    pushdown_selection_unprofitable->store(true, std::memory_order_relaxed);
  }
  if (late_mat_wants_survivors && pushdown_compacted && !pushdown_survivors) {
    throw std::runtime_error(
      "[scan_operator_input::prepare_for_processing] the decode compacted this split but could "
      "not report which rows it kept, and a deferral needs those positions to build its "
      "pin-order rowid");
  }
  // The decode consumed the mask: clear it, since re-applying selects wrong rows and clearing
  // re-enables the zero-copy steal in prepare_for_processing.
  if (outcome.visibility_mask_applied && mvcc_keep_mask.has_mask()) {
    mvcc_keep_mask = scan_manager::mvcc_chunk_mask{};
  }
  if (pushdown_row_filtered && mvcc_keep_mask.has_mask()) {
    // The keep-mask is positional over the chunk's full row range; a
    // decode-compacted table no longer aligns with it. A masked chunk may only drop
    // rows when the decode consumed the mask (cleared above), so throw instead.
    throw std::runtime_error(
      "[scan_operator_input::prepare_for_processing] decode-time row filtering is "
      "incompatible with an unconsumed mvcc keep-mask; the attach must compose the "
      "visibility mask on masked chunks");
  }
}

void scan_operator_input::report_membership_keep(
  std::optional<pushdown_outcome::membership_keep_observation> const& observation) const noexcept
{
  // Only a decode that carried this consumer's probes has anything to report. The consumer ignores
  // reports once it has decided, so a decode selected after the decision reports harmlessly.
  if (!consumer || decode_attached.empty() || !observation) { return; }
  auto const generation = static_cast<std::size_t>(observation->generation);
  for (auto const& probe : observation->probes) {
    // The tag indexes the representative binding of the probe's decode step.
    if (probe.tag >= decode_attached.size()) { continue; }
    consumer->record_decode_filter_keep_ratio(
      decode_attached[probe.tag], probe.rows_before, probe.rows_after, generation);
  }
  consumer->record_decode_keep_ratio(
    observation->rows_before, observation->rows_after, generation, observation->complete);
}

std::unique_ptr<cudf::table> scan_operator_input::transactionally_steal_converted_table(
  std::size_t output_width, const converted_table_builder& builder, ::cuda::stream_ref stream) const
{
  // This gate is deliberately narrower than the generic resident path. Only prepare's own fresh
  // conversion may set pending; raw GPU pins and splits with filtering still ahead of them stay
  // view-backed. A decode-row-filtered split's filter is already applied, so it qualifies — the
  // caller vouches for the projection this path skips (see execute's leading-identity check).
  // Predicate-substituted columns are trailing pure-filter columns and thus can never pass the
  // width check below, but a values-only source is a correctness invariant here, so refuse them
  // explicitly rather than by that coincidence.
  if (!converted_table_steal_pending || !needs_carrier_conversion || stolen_table_consumed ||
      stolen_table || !converted_table_transferable() || !pushdown_predicate_columns.empty()) {
    return nullptr;
  }

  auto batch = get_cached_batch();
  if (!batch) { return nullptr; }

  // Keep the exclusive lock and the complete source table through every potentially allocating
  // builder operation. In particular, rmm::out_of_memory unwinds only the replacement columns and
  // this lock; the wrapper still owns every source column for the scheduler's retry.
  auto mut      = pipeline::acquire_mutable_batch(batch, execution.stop);
  auto* gpu_rep = dynamic_cast<::cucascade::gpu_table_representation*>(mut.get_data());
  if (gpu_rep == nullptr) { return nullptr; }

  auto const source_view = gpu_rep->get_table_view();
  if (static_cast<std::size_t>(source_view.num_columns()) != output_width) { return nullptr; }

  // First mutation only after every refusal above, so a refused candidate leaves the wrapper
  // byte-identical. The rebind's requirement — replaced source columns must free on the caller's
  // stream — still holds: it precedes the builder's casts and the commit.
  mut.rebind_stream(stream);

  auto& space    = gpu_rep->get_memory_space();
  auto empty_rep = std::make_unique<::cucascade::gpu_table_representation>(
    std::make_unique<cudf::table>(), space, ::cuda::stream_ref{cudaStream_t{}});
  auto replacements = builder(source_view);
  if (replacements.size() != output_width) {
    throw std::runtime_error(
      "[scan_operator_input::transactionally_steal_converted_table] builder returned the wrong "
      "number of replacement columns");
  }
  for (auto const& replacement : replacements) {
    if (replacement && replacement->size() != source_view.num_rows()) {
      throw std::runtime_error(
        "[scan_operator_input::transactionally_steal_converted_table] replacement column has the "
        "wrong row count");
    }
  }

  // Commit point: pending provenance guarantees this is the owned-table arm, so release_table
  // moves rather than materializes. No allocating GPU operation follows this source surrender.
  auto source_table = gpu_rep->release_table(stream);
  if (!source_table) {
    throw std::runtime_error(
      "[scan_operator_input::transactionally_steal_converted_table] converted source table was "
      "already released");
  }
  auto columns = source_table->release();
  for (std::size_t column_idx = 0; column_idx < replacements.size(); ++column_idx) {
    if (replacements[column_idx]) { columns[column_idx] = std::move(replacements[column_idx]); }
  }
  // cudf::table's move assignment is deleted, so splice by rebuilding around the column vector.
  // Host-only: no device allocation, copy, or kernel between release() and the rebuilt table. The
  // rebuild's lone throw (host bad_alloc) is query-fatal, never rescheduled — the wrapper has
  // already surrendered its table here, so this window must never gain retry support.
  source_table = std::make_unique<cudf::table>(std::move(columns));
  mut.set_data(std::move(empty_rep));
  converted_table_steal_pending = false;
  stolen_table_consumed         = true;
  return source_table;
}

std::size_t scan_operator_input::get_estimated_size_in_bytes() const
{
  if (std::holds_alternative<std::shared_ptr<scan_info>>(materialization_info)) {
    return std::get<std::shared_ptr<scan_info>>(materialization_info)->estimated_bytes();
  }
  if (std::holds_alternative<std::shared_ptr<cucascade::data_batch>>(materialization_info)) {
    // Once prepare_for_processing has taken the wrapper's table the batch only
    // holds an empty placeholder; answer from the stolen table so OOM-retry
    // estimates keep covering the live data.
    if (stolen_table_bytes > 0) { return stolen_table_bytes; }
    auto batch = std::get<std::shared_ptr<cucascade::data_batch>>(materialization_info);

    auto ro          = batch->to_read_only();
    auto const* data = ro.get_data();
    if (!data) { return 0; }
    // prepare_for_processing decompresses a compressed cache batch, so the task's
    // working set (hence its reservation) is the UNCOMPRESSED footprint, not the
    // resident compressed payload. get_size_in_bytes() reports only the compressed
    // bytes for a compressed entry; using it under-reserves, and the on-demand
    // decompress then over-allocates into the downgrade path — which cannot evict
    // the pinned GPU entry, so the query deadlocks. Uncompressed batches report
    // equal sizes, so this is a no-op for them.
    return std::max(data->get_size_in_bytes(), data->get_uncompressed_data_size_in_bytes());
  }
  return 0;
}

std::size_t scan_operator_input::get_estimated_working_set_size_in_bytes() const
{
  return get_estimated_working_set_size_in_bytes(std::nullopt);
}

bool scan_operator_input::keeps_decoded_table() const
{
  if (!late_mat_wants_survivors || !is_resident() || stolen_table || stolen_table_consumed) {
    return false;
  }
  if (_decoded_table_kept) { return true; }
  auto const& batch = std::get<std::shared_ptr<cucascade::data_batch>>(materialization_info);
  if (!batch || _decoded_input_reused) { return false; }
  auto ro          = batch->to_read_only();
  auto const* data = ro.get_data();
  return data != nullptr &&
         (ro.get_current_tier() != ::cucascade::memory::Tier::GPU ||
          dynamic_cast<::cucascade::gpu_table_representation const*>(data) == nullptr);
}

std::size_t scan_operator_input::deferred_rowid_bytes() const
{
  if (!late_mat_wants_survivors || !origin) { return 0; }
  auto const rows = pushdown_survivors ? static_cast<std::size_t>(pushdown_survivors->size())
                                       : static_cast<std::size_t>(origin->range.rows);
  return rows * sizeof(std::uint64_t);
}

std::size_t scan_operator_input::get_estimated_working_set_size_in_bytes(
  std::optional<int> device) const
{
  if (std::holds_alternative<std::shared_ptr<scan_info>>(materialization_info)) {
    auto const& metadata    = std::get<std::shared_ptr<scan_info>>(materialization_info);
    auto const decode_bytes = device ? metadata->estimated_working_set_bytes_for_device(*device)
                                     : metadata->estimated_working_set_bytes();
    if (mvcc_keep_mask.has_mask()) {
      // A partially visible insert-delta split is mask-filtered right after
      // decode: the decoded input and the compacted output (up to input-sized)
      // coexist at peak, alongside the BOOL8 expansion column (1 B/row) and
      // the uploaded bitmask words — the same envelope as the cached branch
      // below.
      return 2 * decode_bytes + mvcc_keep_mask.row_count + mvcc_keep_mask.view().size_bytes();
    }
    return decode_bytes;
  }
  auto const batch_bytes = get_estimated_size_in_bytes();
  // A deferral's rowid column is allocated beside every envelope below, whether or not the table
  // was stolen.
  auto const rowid_bytes = deferred_rowid_bytes();
  if (mvcc_keep_mask.has_mask()) {
    // A masked resident chunk is filtered by copy at materialize: the input
    // batch and the compacted output (up to input-sized) coexist at peak,
    // alongside the BOOL8 expansion column (1 B/row) and the uploaded bitmask
    // words. A pending row filter needs no extra headroom: its phase peaks at
    // mask output + predicate + compacted output, inside the same envelope.
    return 2 * batch_bytes + mvcc_keep_mask.row_count + mvcc_keep_mask.view().size_bytes() +
           rowid_bytes;
  }
  if (pushdown_row_filtered) {
    // The decode already compacted this split to its surviving rows, and batch_bytes reports that
    // compacted footprint (the conversion replaced the compressed representation; a stolen split
    // answers from stolen_table_bytes). A stolen table is moved into the scan
    // output with no copy; the view path still copies once at materialize, so
    // input + output stay within 2x compacted either way — the pre-decode 2x
    // FULL-WIDTH envelope below no longer applies.
    bool const stolen = stolen_table != nullptr || stolen_table_consumed;
    return (stolen ? batch_bytes : 2 * batch_bytes) + rowid_bytes;
  }
  // A dynamic-filter consumer is wired to this operator whenever it sits downstream of a join
  // build, regardless of whether that build has published yet -- consumer is stamped before task
  // preparation, and the planner fixes its decode bindings (from scan_decode_bindings) when it
  // creates the consumer, so both are stable pre-decode facts, unlike has_filters().
  // prepare_for_processing selects fresh per-batch membership probes right before decode, whether
  // or not the scan also carries a static row filter: each attached probe decodes its key column
  // and allocates a BOOL8 result mask, on top of whatever compaction it drives. Reservation cannot
  // know in advance whether a probe will actually attach (publication may race the estimate), so a
  // consumer that can attach probes gets the same conservative envelope as a known static filter
  // rather than falling through to the zero-copy view estimate below. A consumer without decode
  // bindings never attaches a probe.
  //
  // The scan's cached checkpoint filters a borrowed resident batch whether or not decompression
  // pushdown is enabled: it builds the membership masks over the batch, then gathers the survivors
  // into a new table.
  //
  // The branches below that assume the decoded table moves into the output add that output's copy
  // back for a split whose deferral keeps the table in the cached batch.
  bool const kept                    = keeps_decoded_table();
  bool const cached_checkpoint       = cached_checkpoint_possible();
  bool const dynamic_filter_possible = enable_fused_scan_filter && consumer != nullptr &&
                                       !consumer->decode_bindings().empty() &&
                                       !mvcc_keep_mask.has_mask();
  if (row_filter_pending || dynamic_filter_possible || cached_checkpoint) {
    // Once compaction has been measured unprofitable, later batches drop the
    // row selection and decode full width — keep the full-width envelope.
    bool const unprofitable = pushdown_selection_unprofitable &&
                              pushdown_selection_unprofitable->load(std::memory_order_relaxed);
    // The forecast reads the cached batch, so it is skipped when its result cannot matter.
    auto const forecast =
      enable_fused_scan_filter && row_filter_pending && !dynamic_filter_possible && !unprofitable
        ? pushdown_compaction_forecast(*this)
        : sirius::decompression_pushdown_scan::compaction_forecast{};
    if (forecast.compacts) {
      // Reservation for a compacting decode: the selection mask (1 bit/row per
      // filtered column — <= batch/4 across the source limit at >= 4 B/row
      // columns) plus the compacted outputs, and such splits steal their table,
      // so there is no second output copy unless a deferral keeps the table in
      // the cached batch. The surviving row count is bounded
      // by the selectivity ceiling unless a column is exempt from it, in which
      // case size for up to full width. A decode that gives compaction up
      // re-runs the full-width path and over-allocates into the adaptor's
      // over-reservation handling; by policy that only happens where the
      // forecast was wrong. Replaces a ~5x over-reservation on
      // highly-selective batches.
      //
      // The forecast only knows about this split's STATIC request — a
      // membership probe attaches fresh per batch and adds its own key
      // decode + BOOL8 mask on top, which this envelope has no way to
      // size. Excluded here so that extra cost falls back to the
      // conservative branch below instead of being silently unreserved.
      //
      // The cached checkpoint needs no more: such a split's table leaves the cached batch once
      // decoded, unless a refused carrier-converting transfer leaves the checkpoint the compacted
      // table, which this envelope sizes as it does post_filter_and_project's copy.
      auto const cap       = forecast.max_surviving_fraction;
      auto const compacted = static_cast<std::size_t>(static_cast<double>(batch_bytes) * cap);
      auto const rowids    = static_cast<std::size_t>(static_cast<double>(rowid_bytes) * cap);
      return batch_bytes / 4 + (kept ? 2 * compacted : compacted) + rowids;
    }
    if (!row_filter_pending && !cached_checkpoint) {
      // A wired dynamic filter, NO static one and no cached checkpoint, so nothing here filters by
      // copy. The decode either compacts (output far below full width) or declines and hands back
      // full-width columns it did NOT row-filter -- see pushdown_outcome::selection_unprofitable --
      // and post_filter_and_project then has no predicate to apply. Either way the peak is one
      // full-width decode plus the probe's BOOL8 mask (1 B/row, under batch/4 at the >= 4 B/row a
      // projected column carries), not two full widths.
      return (kept ? 2 * batch_bytes : batch_bytes) + batch_bytes / 4 + rowid_bytes;
    }
    // post_filter_and_project or the cached checkpoint filters by copy: the materialized input and
    // the compacted output (up to input-sized) coexist at peak. The BOOL8 predicate column (1
    // B/row) hides inside the 2x conservatism (any projected column is >= 4 B/row).
    return 2 * batch_bytes + rowid_bytes;
  }
  // An unmasked, unfiltered chunk serves a zero-copy view whose output copy is
  // at most batch-sized, so plain batch_bytes stays accurate.
  return (kept ? 2 * batch_bytes : batch_bytes) + rowid_bytes;
}

}  // namespace sirius::op::scan
