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

#include "scan_manager/sirius_scan_manager.hpp"

#include "compression/decompression_pushdown_policy.hpp"
#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "exec/thread_pool.hpp"
#include "exec/thread_util.hpp"
#include "helper/numeric_narrowing.hpp"
#include "helper/type_conversions.hpp"
#include "io/ioctx_resolver.hpp"
#include "io/parquet_helpers.hpp"
#include "io/path_utils.hpp"
#include "log/logging.hpp"
#include "memory/topology_index.hpp"
#include "op/scan/duckdb_native_gpu_ingestible.hpp"
#include "op/scan/gpu_ingestible.hpp"
#include "op/scan/iceberg_gpu_ingestible.hpp"  // IWYU pragma: keep
#include "op/scan/parquet_gpu_ingestible.hpp"  // IWYU pragma: keep
#include "op/scan/parquet_materialize.hpp"
#include "op/scan/parquet_metadata.hpp"
#include "op/scan/scan_filter_analysis.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/late_mat_plan_pass.hpp"
#include "planner/query.hpp"
#include "scan_manager/late_mat_resolver.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "scan_manager/query_running_check.hpp"
#include "scan_manager/round_robin_strategy.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <api/simpatico_codegen.hpp>
#include <cucascade/cudf/datasource.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#ifdef CUCASCADE_HAS_CUFILE
#include <cucascade/io/cufile/cufile_ioctx.hpp>
#endif
#include <rmm/cuda_device.hpp>

#include <cucascade/io/io_context.hpp>
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/uring/uring_ioctx.hpp>
#include <cucascade/memory/column_metadata.hpp>
#include <cucascade/memory/cpu_constraints.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb/common/error_data.hpp>
#include <duckdb/common/exception.hpp>
#include <duckdb/main/attached_database.hpp>
#include <duckdb/planner/table_filter.hpp>
#include <duckdb/planner/table_filter_set.hpp>
#include <duckdb/storage/data_table.hpp>
#include <duckdb/storage/single_file_block_manager.hpp>
#include <duckdb/storage/storage_manager.hpp>
#include <duckdb/transaction/duck_transaction.hpp>
#include <duckdb/transaction/duck_transaction_manager.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <latch>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace sirius::scan_manager {

char const* to_string(cucascade::io::io_context_type type) noexcept
{
  switch (type) {
    case cucascade::io::io_context_type::uring: return "uring";
    case cucascade::io::io_context_type::restful: return "restful";
    case cucascade::io::io_context_type::cufile: return "cufile";
    case cucascade::io::io_context_type::s3rdma: return "s3rdma";
  }
  return "unknown";
}

namespace {

/// Enable/disable the keep-mask version cache (default on). SIRIUS_MVCC_MASK_CACHE=0
/// rebuilds every query, bounding the pinned host memory a cached set would hold.
bool mvcc_mask_cache_enabled()
{
  static const bool enabled = []() {
    char const* v = std::getenv("SIRIUS_MVCC_MASK_CACHE");
    return v == nullptr || !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

/// Keyed per attached database: each has its own MVCC counter domain.
mvcc_mask_snapshot_key capture_mvcc_mask_snapshot_key(mvcc_mask_job_request const& request)
{
  auto& attached = request.storage->GetAttached();
  auto& txn      = duckdb::DuckTransaction::Get(*request.context, attached);
  auto& manager  = duckdb::DuckTransactionManager::Get(attached);
  return {manager.GetLastCommit(), txn.start_time, txn.ChangesMade()};
}

using sirius::pinned_column_storage_matrix;
using sirius::pinned_column_storage_meta;

/// The readahead strategy a backend of @p type prefers, used when the config
/// does not name one.  An object-store round trip is dead time no matter what
/// else is running, so only queue depth hides it; a local device read competes
/// with the executor's own reads, so issuing one mid-scan reorders the queue
/// rather than adding throughput.  See @ref prefetch_strategy.
prefetch_strategy backend_prefetch_strategy(cucascade::io::io_context_type type) noexcept
{
  switch (type) {
    // s3rdma is an object store too (a placeholder in cuCascade today, never built).
    case cucascade::io::io_context_type::restful:
    case cucascade::io::io_context_type::s3rdma: return prefetch_strategy::eager;
    case cucascade::io::io_context_type::uring:
    case cucascade::io::io_context_type::cufile: return prefetch_strategy::opportunistic;
  }
  return prefetch_strategy::eager;
}

/// Cache initialization can decline without failing the context.
void warn_if_cache_not_built(cucascade::io::ioctx& io_ctx)
{
  if (io_ctx.cache() != nullptr) { return; }
  SIRIUS_LOG_WARN(
    "[sirius_scan_manager] cache.mode is 'cucs' but backend {} did not build its prefetching "
    "cache (construction failed, or its chunk size differs from the backend's staging block "
    "size); running without a cache",
    to_string(io_ctx.type()));
}

// Actual cuDF carrier of one column of an uncompressed pinned host chunk, rebuilt from the
// chunk's host column metadata. Keyed on the DECIMAL type ids, not on a nonzero scale: a
// DECIMAL(p,0) column has cuDF scale 0 and must still take the two-argument fixed-point
// constructor.
cudf::data_type host_column_carrier(cucascade::memory::column_metadata const& meta)
{
  auto const id         = static_cast<cudf::type_id>(meta.type_id);
  auto const is_decimal = id == cudf::type_id::DECIMAL32 || id == cudf::type_id::DECIMAL64 ||
                          id == cudf::type_id::DECIMAL128;
  return is_decimal ? cudf::data_type{id, meta.scale} : cudf::data_type{id};
}

namespace {

/// Chunks a GPU-tier entry holds, whichever storage form it uses.
std::size_t pinned_chunk_count(pinned_entry const& entry)
{
  if (!entry.device_chunks.empty()) { return entry.device_chunks.size(); }
  auto const& names = entry.cache_info.column_names();
  if (names.empty()) { return 0; }
  auto const it = entry.data_batches_by_column.find(names.front());
  return it == entry.data_batches_by_column.end() ? 0 : it->second.size();
}

/// Rows in one chunk of a GPU-tier entry. Every column of a chunk shares its
/// row count, so any present one answers.
std::int64_t pinned_chunk_rows(pinned_entry const& entry, std::size_t index)
{
  if (!entry.device_chunks.empty()) {
    if (index >= entry.device_chunks.size()) { return 0; }
    auto const& chunk = entry.device_chunks[index];
    if (chunk.compressed) { return chunk.compressed->num_rows(); }
    return chunk.columns.empty() || !chunk.columns.front() ? 0 : chunk.columns.front()->size();
  }
  auto const& names = entry.cache_info.column_names();
  if (names.empty()) { return 0; }
  auto const it = entry.data_batches_by_column.find(names.front());
  if (it == entry.data_batches_by_column.end() || index >= it->second.size()) { return 0; }
  return it->second[index] ? it->second[index]->size() : 0;
}

}  // namespace

struct cached_databatch_provider : public databatch_provider {
  /// Dereference the owned entry, refusing a null. The reference member below binds to the
  /// result, so a null here would be an unnoticed UB rather than a loud failure.
  static pinned_entry const& deref_or_throw(std::shared_ptr<pinned_entry const> const& entry)
  {
    if (!entry) {
      throw std::invalid_argument("[cached_databatch_provider] pinned entry must be non-null");
    }
    return *entry;
  }

  cached_databatch_provider(std::shared_ptr<pinned_entry const> entry,
                            std::span<std::size_t const> selected_columns,
                            cached_scan_plan plan,
                            const telemetry::batch_telemetry_info& telemetry_info,
                            mvcc_chunk_mask_set mvcc_masks,
                            std::vector<insert_delta_split> delta_splits,
                            std::vector<cudf::data_type> normalization_targets,
                            bool has_physical_overrides,
                            sirius::pushdown_request pushdown_req,
                            std::shared_ptr<op::scan::dynamic_filter_consumer> consumer)
    : _plan(std::move(plan)),
      _entry_owner(std::move(entry)),
      _entry(deref_or_throw(_entry_owner)),
      _telemetry_info(telemetry_info),
      _mvcc_masks(std::move(mvcc_masks)),
      _delta_splits(std::move(delta_splits)),
      _normalization_targets(std::move(normalization_targets)),
      _has_physical_overrides(has_physical_overrides),
      _pushdown_req(std::move(pushdown_req)),
      _consumer(std::move(consumer))
  {
    auto const& entry_column_names = _entry.cache_info.column_names();
    std::ranges::for_each(selected_columns, [this, &entry_column_names](size_t idx) {
      _column_names.emplace_back(entry_column_names[idx]);
      _column_indices.push_back(idx);
    });
    prepare_origin_annotation();
  }

  /// Precompute what every served batch's origin annotation shares: the column
  /// origins, and where each chunk starts in pin order.
  ///
  /// Pin-order positions run over ALL the entry's chunks, not the ones this
  /// scan happens to serve — zone-map pruning may skip chunks, and a row's
  /// global id has to mean the same thing to a scan that read it and one that
  /// did not.
  ///
  /// Refuses, leaving no annotation, whenever a served batch would not be one
  /// pinned chunk's contiguous rows: an MVCC keep-mask drops rows after
  /// serving, and an insert-delta split is not a pinned chunk at all. Deferred
  /// ids would then address rows the batch no longer holds.
  void prepare_origin_annotation()
  {
    // Origins are pin metadata; query-local policy controls whether a ride is installed.
    // A scan that is not stamped looks exactly like one that is stamped and
    // never used, so each refusal says which one it was.
    auto const decline = [this](char const* why) {
      if (_pushdown_req.fused_scan.diagnostics) {
        std::fprintf(stderr, "sirius: late-mat origin not stamped: %s\n", why);
      }
    };
    if (!_entry.late_mat_handle) { return decline("the pinned entry has no late-mat handle"); }
    if (has_any_mask(_mvcc_masks)) { return decline("the scan carries MVCC keep-masks"); }
    if (!_delta_splits.empty()) { return decline("the scan carries insert-delta splits"); }
    if (_entry.tier != cucascade::memory::Tier::GPU) {
      return decline("the pinned entry is not device-resident");
    }

    auto columns = std::make_shared<std::vector<late_mat::column_origin>>();
    columns->reserve(_column_indices.size());
    for (auto const idx : _column_indices) {
      late_mat::column_origin origin;
      origin.handle     = _entry.late_mat_handle;
      origin.column_pos = static_cast<std::uint32_t>(idx);
      origin.generation = _entry.late_mat_handle->generation();
      columns->push_back(std::move(origin));
    }

    auto const chunk_count = pinned_chunk_count(_entry);
    _chunk_row_start.assign(chunk_count + 1, 0);
    for (std::size_t c = 0; c < chunk_count; ++c) {
      _chunk_row_start[c + 1] = _chunk_row_start[c] + pinned_chunk_rows(_entry, c);
    }
    _origin_columns = std::move(columns);
    if (_pushdown_req.fused_scan.diagnostics) {
      std::fprintf(stderr,
                   "sirius: late-mat origin stamped: chunks=%zu rows=%lld columns=%zu\n",
                   chunk_count,
                   static_cast<long long>(_chunk_row_start.back()),
                   _origin_columns->size());
    }
  }

  /// The annotation for chunk @p index, or null when this scan is not stamped.
  [[nodiscard]] std::shared_ptr<late_mat::scan_batch_origin const> origin_for(
    std::size_t index) const
  {
    if (!_origin_columns || index + 1 >= _chunk_row_start.size()) { return nullptr; }
    auto stamped         = std::make_shared<late_mat::scan_batch_origin>();
    stamped->columns     = _origin_columns;
    stamped->chunk_index = index;
    stamped->range       = late_mat::row_range{_chunk_row_start[index],
                                         _chunk_row_start[index + 1] - _chunk_row_start[index]};
    return stamped;
  }

  databatch_provider::batch get_next_batch() override
  {
    // The atomic cursor walks survivor positions, each mapping to a chunk
    // index; positions past the survivors yield the insert-delta splits.
    // The cursor hands out unique positions, so each split is moved out once.
    auto const cursor = _index.fetch_add(1);
    if (cursor >= _plan.survivor_chunk_indices.size()) {
      auto const delta_idx = cursor - _plan.survivor_chunk_indices.size();
      if (delta_idx >= _delta_splits.size()) { return {}; }
      auto& delta = _delta_splits[delta_idx];
      databatch_provider::batch out;
      out.mvcc_keep_mask   = std::move(delta.mask);
      out.scan_info        = std::move(delta.info);
      out.preferred_device = delta.preferred_device;
      return out;
    }
    auto const index = _plan.survivor_chunk_indices[cursor];
    std::shared_ptr<cucascade::data_batch> data;
    std::vector<op::scan::applied_entry> decode_attached;
    if (_entry.tier == cucascade::memory::Tier::GPU) {
      data = get_device_databatch(index, decode_attached);
    } else if (_entry.tier == cucascade::memory::Tier::HOST) {
      data = get_host_databatch(index, decode_attached);
    }
    if (!data) { return {}; }
    auto mask             = index < _mvcc_masks.size() ? _mvcc_masks[index] : mvcc_chunk_mask{};
    auto const converts   = chunk_needs_carrier_conversion(index);
    auto const dest_bytes = converts ? conversion_destination_bytes_for_chunk(index) : 0;
    databatch_provider::batch out{std::move(data), std::move(mask), converts, dest_bytes};
    out.origin          = origin_for(index);
    out.decode_attached = std::move(decode_attached);
    return out;
  }

 private:
  /// Shared by every batch this provider serves — the content is identical, and
  /// output column j is (*_origin_columns)[j]. Null when the scan is not
  /// stamped, which is what every consumer checks.
  std::shared_ptr<std::vector<late_mat::column_origin> const> _origin_columns;
  /// Exclusive scan of per-chunk rows over ALL the entry's chunks.
  std::vector<std::int64_t> _chunk_row_start;

  template <typename Representation>
  void attach_memberships(Representation& projected,
                          std::vector<op::scan::applied_entry>& history) const
  {
    // Prefetch may decode before a scan worker sees the split, so it must carry the same policy.
    op::scan::attach_membership_probes(
      projected,
      _consumer.get(),
      {.enable_fused_scan_filter = _pushdown_req.enable_fused_scan_filter,
       .fused_scan               = _pushdown_req.fused_scan},
      history);
  }

  std::shared_ptr<cucascade::data_batch> get_host_databatch(
    std::size_t index, std::vector<op::scan::applied_entry>& history)
  {
    if (index >= _entry.host_chunks.size()) { return nullptr; }
    const auto& chunk = _entry.host_chunks.at(index);
    if (!chunk) { return nullptr; }
    if (auto* compressed = dynamic_cast<sirius::compressed_host_representation*>(chunk.get())) {
      auto projected = compressed->select_columns(_column_indices);
      // The host payload's plans become available after reconstruction. Attach only to
      // this query's projection; the converter narrows the request against those plans.
      if (!_pushdown_req.empty() || !_pushdown_req.enable_fused_scan_filter ||
          _pushdown_req.fused_scan.diagnostics) {
        projected->set_pushdown_scan(
          std::make_shared<const sirius::decompression_pushdown_scan>(_pushdown_req));
      }
      // Host-tier mirror of the device path: carrying the mask lets the decode-time
      // membership snapshot compose with it rather than skip the split.
      if (chunk_has_mvcc_mask(index)) {
        auto const& mask = _mvcc_masks[index];
        projected->set_visibility_mask(sirius::decode_visibility_mask{mask.words, mask.row_count});
      }
      attach_memberships(*projected, history);
      return cucascade::data_batch::make(get_next_batch_id(), std::move(projected));
    }
    auto& host          = chunk->cast<cucascade::host_data_representation>();
    auto data_rep       = host.slice(_column_indices);
    const auto batch_id = get_next_batch_id();
    return cucascade::data_batch::make(
      batch_id,
      std::move(data_rep),
      telemetry::quent_data_batch_probe::create(_telemetry_info, batch_id));
  }

  std::shared_ptr<cucascade::data_batch> get_device_databatch(
    std::size_t index, std::vector<op::scan::applied_entry>& history)
  {
    // GPU-tier compression-enabled pin: one device_pin_chunk per batch, in
    // emission order. Dispatch per chunk on the populated form — a single pin may
    // interleave compressed and uncompressed chunks.
    if (!_entry.device_chunks.empty()) {
      if (index >= _entry.device_chunks.size()) { return nullptr; }
      const auto& chunk = _entry.device_chunks.at(index);
      if (chunk.compressed) {
        // Hand out the projected compressed chunk; decompressed on demand by
        // scan_operator_input::prepare_for_processing.
        auto projected = chunk.compressed->select_columns(_column_indices);
        // Attach the scan's decode request to this projection only — never to
        // the shared pinned chunk, which other queries filter differently.
        // for_chunk narrows it to what this chunk's compression plans can evaluate. Row
        // dropping stays on for a masked chunk: the mask attached below is ANDed into the
        // same selection, so the compacted rows are the visible ones.
        std::shared_ptr<const sirius::decompression_pushdown_scan> pushdown_scan;
        if (!_pushdown_req.empty() || !_pushdown_req.enable_fused_scan_filter ||
            _pushdown_req.fused_scan.diagnostics) {
          auto const scan =
            std::make_shared<const sirius::decompression_pushdown_scan>(_pushdown_req);
          pushdown_scan = scan->for_chunk(chunk.compressed->table(), _column_indices);
        }
        // Carrying the mask lets the decode AND it into the wave-1 selection and compact
        // to the visible survivors; the outcome reports whether it did. A non-applied
        // outcome stays full-width and the scan applies the mask positionally.
        if (chunk_has_mvcc_mask(index)) {
          auto const& mask = _mvcc_masks[index];
          projected->set_visibility_mask(
            sirius::decode_visibility_mask{mask.words, mask.row_count});
        }
        if (pushdown_scan) { projected->set_pushdown_scan(std::move(pushdown_scan)); }
        attach_memberships(*projected, history);
        return cucascade::data_batch::make(get_next_batch_id(), std::move(projected));
      }
      // Uncompressed chunk: project the requested columns (positions into the
      // pinned column set) and serve directly as a gpu_table_representation.
      std::vector<std::shared_ptr<cudf::column>> columns;
      std::vector<cudf::column_view> column_views;
      std::size_t alloc_size = 0;
      for (auto const& col_idx : _column_indices) {
        if (col_idx >= chunk.columns.size() || !chunk.columns[col_idx]) { return nullptr; }
        columns.push_back(chunk.columns[col_idx]);
        column_views.emplace_back(columns.back()->view());
        alloc_size += columns.back()->alloc_size();
      }
      cudf::table_view view(column_views);
      auto* chunk_space = chunk.memory_space ? chunk.memory_space : _entry.memory_space;
      auto gpu_repr     = std::make_unique<::cucascade::gpu_table_representation>(
        view, std::move(columns), alloc_size, *chunk_space, ::cuda::stream_ref{cudaStream_t{}});
      const auto batch_id = ::sirius::get_next_batch_id();
      return ::cucascade::data_batch::make(
        batch_id,
        std::move(gpu_repr),
        telemetry::quent_data_batch_probe::create(_telemetry_info, batch_id));
    }
    if (index >= _entry.chunk_memory_spaces.size()) { return nullptr; }
    std::vector<std::shared_ptr<cudf::column>> columns;
    std::vector<cudf::column_view> column_views;
    std::size_t alloc_size = 0;
    for (const auto& col_idx : _column_names) {
      const auto& col_chunks = _entry.data_batches_by_column.at(col_idx);
      if (index >= col_chunks.size()) { return nullptr; }
      columns.push_back(col_chunks.at(index));
      column_views.emplace_back(columns.back()->view());
      alloc_size += columns.back()->alloc_size();
    }
    cudf::table_view view(column_views);
    auto* chunk_space = !_entry.chunk_memory_spaces.empty() ? _entry.chunk_memory_spaces.at(index)
                                                            : _entry.memory_space;
    auto gpu_repr     = std::make_unique<::cucascade::gpu_table_representation>(
      view, std::move(columns), alloc_size, *chunk_space, ::cuda::stream_ref{cudaStream_t{}});
    const auto batch_id = ::sirius::get_next_batch_id();
    return ::cucascade::data_batch::make(
      batch_id,
      std::move(gpu_repr),
      telemetry::quent_data_batch_probe::create(_telemetry_info, batch_id));
  }

  // True when chunk @p index carries a real (non-default) mvcc keep-mask.
  //
  // Set emptiness must never stand in for slot presence: the set is slot-sized
  // whenever the entry has MVCC state at all, so one committed refresh would
  // otherwise strip the decode-side pushdown from every chunk of the table.
  [[nodiscard]] bool chunk_has_mvcc_mask(std::size_t index) const
  {
    return index < _mvcc_masks.size() && _mvcc_masks[index].has_mask();
  }

  // True when scan normalization will cast the recorded stored @p carrier to @p target: the same
  // predicate normalize_physical_schema applies per column.
  [[nodiscard]] bool will_convert(cudf::data_type carrier, cudf::data_type target) const
  {
    if (carrier == target) { return false; }
    return sirius::can_restore_to(carrier, target) ||
           (_has_physical_overrides && sirius::can_narrow_to(carrier, target));
  }

  // The plan carrier scan normalization holds selected slot @p sel to, or `std::nullopt` when the
  // column reaches no normalization target: a pure-filter column, which both ingestibles
  // materialize after every output column, or a scan that normalizes nothing.
  [[nodiscard]] std::optional<cudf::data_type> target_for(std::size_t sel) const
  {
    return sel < _normalization_targets.size()
             ? std::optional<cudf::data_type>{_normalization_targets[sel]}
             : std::nullopt;
  }

  // True when any selected column of chunk @p index converts. Decided from types alone, so a
  // chunk whose row count is unreadable still reports the conversion and the caller keeps its
  // conservative bound.
  [[nodiscard]] bool chunk_needs_carrier_conversion(std::size_t index) const
  {
    auto const& matrix = _entry.column_storage;
    if (matrix.empty() || index >= matrix.size()) { return false; }
    auto const& chunk_meta = matrix[index];
    for (std::size_t sel = 0; sel < _column_indices.size(); ++sel) {
      auto const entry_pos = _column_indices[sel];
      if (entry_pos >= chunk_meta.size()) { continue; }
      auto const target = target_for(sel);
      if (target && will_convert(chunk_meta[entry_pos].carrier, *target)) { return true; }
    }
    return false;
  }

  // Estimate the cast destinations for one chunk from the target width and row count. Include a
  // validity mask when the source is nullable. Compressed representations do not expose
  // per-column nullability, so their estimate always includes a mask and may overestimate a
  // non-nullable destination. Return zero when a destination cannot be sized; the caller then uses
  // the maximum-expansion fallback. The fixed-width guard protects cudf::size_of.
  [[nodiscard]] std::size_t conversion_destination_bytes_for_chunk(std::size_t index) const
  {
    auto const& matrix = _entry.column_storage;
    if (matrix.empty() || index >= matrix.size()) { return 0; }
    auto const& chunk_meta = matrix[index];
    std::size_t total      = 0;
    for (std::size_t sel = 0; sel < _column_indices.size(); ++sel) {
      auto const entry_pos = _column_indices[sel];
      if (entry_pos >= chunk_meta.size()) { continue; }
      auto const target = target_for(sel);
      if (!target || !will_convert(chunk_meta[entry_pos].carrier, *target)) { continue; }
      if (!cudf::is_fixed_width(*target)) { return 0; }
      std::size_t rows   = 0;
      bool has_null_mask = false;
      if (_entry.tier == cucascade::memory::Tier::GPU) {
        if (!_entry.device_chunks.empty()) {
          if (index >= _entry.device_chunks.size()) { return 0; }
          auto const& chunk = _entry.device_chunks[index];
          if (chunk.compressed) {
            rows          = static_cast<std::size_t>(chunk.compressed->num_rows());
            has_null_mask = true;
          } else {
            if (entry_pos >= chunk.columns.size() || !chunk.columns[entry_pos]) { return 0; }
            rows          = static_cast<std::size_t>(chunk.columns[entry_pos]->size());
            has_null_mask = chunk.columns[entry_pos]->nullable();
          }
        } else {
          auto const it = _entry.data_batches_by_column.find(_column_names[sel]);
          if (it == _entry.data_batches_by_column.end() || index >= it->second.size() ||
              !it->second[index]) {
            return 0;
          }
          auto const& column = *it->second[index];
          rows               = static_cast<std::size_t>(column.size());
          has_null_mask      = column.nullable();
        }
      } else {
        if (index >= _entry.host_chunks.size() || !_entry.host_chunks[index]) { return 0; }
        if (auto const* compressed = dynamic_cast<sirius::compressed_host_representation const*>(
              _entry.host_chunks[index].get())) {
          rows          = static_cast<std::size_t>(compressed->num_rows());
          has_null_mask = true;
        } else {
          auto const* host = dynamic_cast<cucascade::host_data_representation const*>(
            _entry.host_chunks[index].get());
          if (host == nullptr || !host->get_host_table()) { return 0; }
          auto const& host_columns = host->get_host_table()->columns;
          if (entry_pos >= host_columns.size()) { return 0; }
          rows          = static_cast<std::size_t>(host_columns[entry_pos].num_rows);
          has_null_mask = host_columns[entry_pos].has_null_mask;
        }
      }
      total += rows * cudf::size_of(*target);
      if (has_null_mask) {
        total += cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(rows));
      }
    }
    return total;
  }

  cached_scan_plan _plan;
  std::vector<std::string> _column_names;
  std::vector<size_t> _column_indices;
  /// Shared ownership of the served entry, keeping it alive for this provider's whole life.
  /// A concurrent unpin drops the scan manager's map slot but not the data underneath us.
  /// MUST stay declared before _entry, which binds to it.
  std::shared_ptr<pinned_entry const> _entry_owner;
  const pinned_entry& _entry;
  telemetry::batch_telemetry_info _telemetry_info;
  /// This provider's own copy of the entry's per-chunk keep-masks (empty for
  /// parquet pins); word storage is shared through each mask's owning pointer.
  mvcc_chunk_mask_set _mvcc_masks;
  /// This operator's insert-delta splits, yielded after the resident chunks
  /// (staging and mask words shared with sibling operators' cuts).
  std::vector<insert_delta_split> _delta_splits;
  // The scan's carrier targets in output order, which is also the order the served columns
  // arrive in (see the note at the make_provider_for_pinned_entry call site). Shorter than the
  // served column list exactly when the scan materializes trailing pure-filter columns.
  std::vector<cudf::data_type> _normalization_targets;
  // Whether the scan carries an explicit plan sidecar. Normalization narrows a stored carrier
  // only with one installed, so it belongs in the conversion predicate.
  bool _has_physical_overrides{false};
  /// The scan's filter as the decompressor can use it, parallel to
  /// @c _column_indices. Only the GPU-tier compressed path consumes it: the
  /// host path would have to parse the chunk header to know what its plans can
  /// exploit, and that tier is not where the decode costs anything.
  sirius::pushdown_request _pushdown_req;
  std::shared_ptr<op::scan::dynamic_filter_consumer> _consumer;
  std::atomic<std::size_t> _index{0};
};

/// The scan's column primary index per served slot: @p selected_columns are
/// positions in the pinned entry's column list, while a filter analysis is
/// keyed by primary index. Out-of-range slots map to a sentinel no filter can
/// match, so they simply carry no request.
std::vector<std::size_t> primary_index_by_slot(pinned_entry const& entry,
                                               std::span<std::size_t const> selected_columns)
{
  std::vector<std::size_t> mapping(selected_columns.size(),
                                   std::numeric_limits<std::size_t>::max());
  for (std::size_t i = 0; i < selected_columns.size(); ++i) {
    auto const entry_pos = selected_columns[i];
    if (entry_pos >= entry.cache_info.column_ids.size()) { continue; }
    mapping[i] = static_cast<std::size_t>(entry.cache_info.column_ids[entry_pos].GetPrimaryIndex());
  }
  return mapping;
}

/// Filter view extracted from the scan's ingestible info: the pushed-down TableFilterSet plus the
/// scan's column_ids its keys index into.
struct scan_filter_view {
  duckdb::TableFilterSet const* table_filters{nullptr};
  duckdb::vector<duckdb::ColumnIndex> const* column_ids{nullptr};
};

scan_filter_view extract_scan_filters(op::scan::ingestible_table_info const& info)
{
  if (auto const* p = dynamic_cast<op::scan::parquet_ingestible_table_info const*>(&info)) {
    return {p->table_filters.get(), &p->column_ids};
  } else if (auto const* p =
               dynamic_cast<op::scan::duckdb_native_ingestible_table_info const*>(&info)) {
    return {p->table_filters.get(), &p->column_ids};
  }
  return {};
}

/// Strip a leading "file://" scheme (case-insensitive) so the path can be
/// resolved by a local-file backend. Thin alias for the shared helper — kept so
/// the cache-key and routing call sites below read as they did, while there is
/// exactly ONE implementation of the rule (sirius::io::strip_file_scheme).
std::string normalize_path(std::string const& p)
{
  auto normalized  = sirius::io::strip_file_scheme(p);
  auto const delim = normalized.find("://");
  if (delim == 2 && std::tolower(static_cast<unsigned char>(normalized[0])) == 's' &&
      std::tolower(static_cast<unsigned char>(normalized[1])) == '3') {
    normalized[0] = 's';
    normalized[1] = '3';
  }
  return normalized;
}

/// One operator's output schema as cuDF carriers, or empty when some column has
/// no native carrier — which is a reason not to defer, not an error.
std::vector<cudf::data_type> physical_schema_of(op::sirius_physical_operator const& op)
{
  if (op.has_physical_overrides()) { return op.get_physical_types(); }
  std::vector<cudf::data_type> schema;
  schema.reserve(op.types.size());
  for (auto const& type : op.types) {
    auto const native = sirius::get_cudf_type(type);
    if (!native) { return {}; }
    schema.push_back(*native);
  }
  return schema;
}

/// The rowid width this pin can address with: 32 bits when the table's row count fits,
/// halving the rowid payload, and 64 bits otherwise.
[[nodiscard]] cudf::type_id rowid_type_for(pinned_entry const& entry)
{
  return entry.num_rows <= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())
           ? late_mat::kNarrowRowidType
           : late_mat::kRowidType;
}

/// Nulls one compressed chunk records for a column, or nullopt when the chunk
/// cannot say.
///
/// Compression strips a column's validity into a sidecar the .hpln header
/// carries, so the count is a header read and no decode happens here. A chunk
/// carrying no blob at all is a legitimate shape (serving paths that need only
/// a row count never load one), and it answers nothing.
[[nodiscard]] std::optional<std::size_t> compressed_chunk_null_count(
  sirius::compressed_device_representation const& compressed, std::size_t column_position)
{
  if (!compressed.has_table()) { return std::nullopt; }
  auto const count = simpatico::column_null_count(compressed.table(), column_position);
  if (!count.has_value()) { return std::nullopt; }
  return static_cast<std::size_t>(*count);
}

/// Nulls in one pinned column across every chunk, or nullopt when the storage
/// cannot say without decompressing — which reads as "assume the worst".
[[nodiscard]] std::optional<std::size_t> pinned_column_null_count(pinned_entry const& entry,
                                                                  std::size_t column_position)
{
  if (entry.tier != cucascade::memory::Tier::GPU) { return std::nullopt; }
  std::size_t nulls = 0;
  if (!entry.device_chunks.empty()) {
    for (auto const& chunk : entry.device_chunks) {
      if (chunk.compressed) {
        auto const compressed_nulls =
          compressed_chunk_null_count(*chunk.compressed, column_position);
        if (!compressed_nulls.has_value()) { return std::nullopt; }
        nulls += *compressed_nulls;
        continue;
      }
      if (column_position >= chunk.columns.size() || !chunk.columns[column_position]) {
        return std::nullopt;
      }
      nulls += static_cast<std::size_t>(chunk.columns[column_position]->null_count());
    }
    return nulls;
  }
  if (column_position >= entry.cache_info.names.size()) { return std::nullopt; }
  auto const it = entry.data_batches_by_column.find(entry.cache_info.names[column_position]);
  if (it == entry.data_batches_by_column.end()) { return std::nullopt; }
  for (auto const& chunk : it->second) {
    if (!chunk) { return std::nullopt; }
    nulls += static_cast<std::size_t>(chunk->null_count());
  }
  return nulls;
}

/// Whether materialization can carry this column's validity through.
///
/// Every uncompressed gather shape (single-batch, multi-batch fixed-width,
/// multi-batch variable-width) propagates validity. A compressed chunk does too,
/// provided its blob is loaded and records the column's validity sidecar: a full
/// decode reattaches the mask, and the two compacting routes gather it by the
/// same rows they selected the values by (materialize.cpp's
/// attach_selected_validity). A chunk carrying no blob answers nothing and is
/// unsafe, which is also where resolve_pinned_column refuses — the two checks
/// must agree.
[[nodiscard]] bool pinned_column_nulls_are_safe(pinned_entry const& entry,
                                                std::size_t column_position)
{
  if (entry.tier != cucascade::memory::Tier::GPU) { return false; }
  if (!entry.device_chunks.empty()) {
    return std::all_of(
      entry.device_chunks.begin(), entry.device_chunks.end(), [&](auto const& chunk) {
        if (chunk.compressed) {
          return compressed_chunk_null_count(*chunk.compressed, column_position).has_value();
        }
        return column_position < chunk.columns.size() && chunk.columns[column_position] != nullptr;
      });
  }
  if (column_position >= entry.cache_info.names.size()) { return false; }
  auto const it = entry.data_batches_by_column.find(entry.cache_info.names[column_position]);
  return it != entry.data_batches_by_column.end() &&
         std::all_of(
           it->second.begin(), it->second.end(), [](auto const& col) { return col != nullptr; });
}

/// Whether the port will find every deferred origin, asked of the same resolver
/// materialize_at_port reads them through. Admission must not accept a shape that
/// resolver refuses — a column whose chunks were narrowed to different carriers is
/// one — because by the port the scan has already given the values up.
[[nodiscard]] bool deferred_origins_resolve(std::span<late_mat::column_origin const> origins)
{
  if (origins.empty() || !resolve_pinned_layout(origins.front())) { return false; }
  return std::ranges::all_of(
    origins, [](auto const& origin) { return resolve_pinned_column(origin).has_value(); });
}

/// Whether every chunk of a GPU-tier pin records the memory space it lives in,
/// which is how a consumer on another GPU reaches it.
[[nodiscard]] bool pinned_chunks_have_placement(pinned_entry const& entry)
{
  if (!entry.device_chunks.empty()) {
    return std::all_of(entry.device_chunks.begin(),
                       entry.device_chunks.end(),
                       [](auto const& chunk) { return chunk.memory_space != nullptr; });
  }
  auto const& names = entry.cache_info.column_names();
  if (names.empty()) { return false; }
  auto const it = entry.data_batches_by_column.find(names.front());
  if (it == entry.data_batches_by_column.end()) { return false; }
  return entry.chunk_memory_spaces.size() == it->second.size() &&
         std::none_of(entry.chunk_memory_spaces.begin(),
                      entry.chunk_memory_spaces.end(),
                      [](auto const* space) { return space == nullptr; });
}

/// Admit the plan's group-by-rowid extension, or refuse it with a reason.
///
/// The plan pass found a ride that continues past the aggregates and reported
/// what it would take (@ref planner::group_key_extension). Everything checked
/// here is what the pass could not see:
///
///  * THE PROOF. One of the candidate columns — riding real, a group key at
///    every ridden aggregate — must be distinct across the whole pinned table.
///    Then every row of a group carries one and the same rowid, so grouping by
///    the rowid produces exactly the groups grouping by the values would.
///    Without it the aggregate would group by a per-row id and every row would
///    become its own group: wrong answers, not slow ones.
///  * THE PIPELINES. The bundle materializes at a port, and a port is fed by a
///    pipeline. Each hop from the aggregate's pipeline to the far consumer's
///    must have exactly ONE next port, or a batch from some other producer
///    could reach the port and be materialized against origins that do not
///    describe it.
///
/// @return the proving column's name when the ride is admitted.
std::optional<std::string> admit_group_key_extension(
  planner::planned_deferral const& planned,
  pinned_entry const& entry,
  std::span<std::size_t const> selected_columns,
  std::function<void(std::string_view)> const& refuse,
  bool log_refusal = true)
{
  auto const say = [&](std::string_view why) {
    if (log_refusal) { refuse(why); }
  };
  auto const& extension = *planned.group_extension;

  auto const proven_name = [&](std::size_t position) -> std::optional<std::string> {
    if (position >= selected_columns.size()) { return std::nullopt; }
    auto const entry_position = selected_columns[position];
    if (entry_position >= entry.proven_unique_columns.size() ||
        !entry.proven_unique_columns[entry_position]) {
      return std::nullopt;
    }
    return entry_position < entry.cache_info.names.size()
             ? entry.cache_info.names[entry_position]
             : ("entry column " + std::to_string(entry_position));
  };

  std::optional<std::string> proof;
  for (auto const position : extension.unique_key_candidates) {
    if ((proof = proven_name(position))) { break; }
  }
  // Failing that, a DEFERRED column can prove the ride itself. If one of the
  // columns riding as a rowid is distinct over the pinned table, the rowid is a
  // bijective relabelling of it — grouping by the id yields exactly the groups
  // grouping by the value did — and the rest of the bundle comes from the same
  // pinned row, so the id determines those too. q10's `nation` rides on this:
  // `n_name` is unique across the 25 rows, and nothing else of `nation` is a
  // group key that could carry the proof.
  if (!proof.has_value()) {
    for (auto const position : planned.positions) {
      if ((proof = proven_name(position))) { break; }
    }
  }
  if (!proof.has_value()) {
    say(
      "neither a group key riding real nor a deferred column is proven unique over the "
      "pinned table");
    return std::nullopt;
  }

  // Walk the pipelines from the sound port to the far one. The sound port is
  // the first ridden aggregate's input, so its pipeline is where the bundle
  // would otherwise have materialized.
  if (planned.port == nullptr || extension.port == nullptr) {
    say("the ride has no port to move");
    return std::nullopt;
  }
  auto pipeline           = planned.port->get_pipeline();
  auto const far_pipeline = extension.port->get_pipeline();
  if (!pipeline || !far_pipeline) {
    say("an operator on the ride has no pipeline");
    return std::nullopt;
  }
  constexpr int kMaxHops = 16;
  for (int hop = 0; hop < kMaxHops && pipeline.get() != far_pipeline.get(); ++hop) {
    auto const next_ports = pipeline->get_next_ports_after_sink();
    if (next_ports.size() != 1 || next_ports.front().next_operator == nullptr) {
      say("a pipeline on the ride feeds more than one port");
      return std::nullopt;
    }
    auto next = next_ports.front().next_operator->get_pipeline();
    if (!next) {
      say("an operator on the ride has no pipeline");
      return std::nullopt;
    }
    pipeline = std::move(next);
  }
  if (pipeline.get() != far_pipeline.get()) {
    say("the far consumer's pipeline is not reachable from the aggregate's");
    return std::nullopt;
  }
  return proof;
}

/// Complete and install one pinned scan's deferral, or leave the plan alone and
/// say why (query setting: enable_late_materialization).
///
/// The plan side weighs the ride; only here is it known whether this scan's rows
/// are ADDRESSABLE — a pin-order id means something exactly when a served batch
/// is one pinned chunk's whole row span, which is also the condition
/// `cached_databatch_provider::prepare_origin_annotation` stamps origins under.
/// The two must agree: a scan that substitutes with no origin stamped on its
/// batches has thrown the values away with no way to get them back.
///
/// A scan that RESTRICTS ROWS is refused: substitution runs on the finished scan
/// output, so admitting one means moving the substitution ahead of the filter's
/// gather and carrying the rowid through it.
///
/// A scan a join may publish a filter into is admitted. What the rowid needs is that a served batch
/// still be the chunk's rows in order, so a deferring scan's decode carries no dynamic membership
/// probes: `sirius_gpu_scan_operator::decode_consumer` is null once a deferral is installed, and
/// the endpoint applies the filters after substitution instead. prepare_for_query therefore
/// installs every deferral before it builds any provider.
///
/// What the install did, for the rider pass that runs after every assignment.
struct late_mat_outcome {
  /// The scan is ADDRESSABLE (its batches carry pin-order origins) but deferred
  /// nothing of its own — the state in which it may still join somebody else's
  /// ride as a rider.
  bool may_ride_along = false;
  /// The port a ride installed at, or nullptr when none did.
  op::sirius_physical_operator const* port = nullptr;
};

late_mat_outcome install_late_materialization(op::scan::sirius_gpu_scan_operator& scan_op,
                                              pinned_entry const& entry,
                                              std::span<std::size_t const> selected_columns,
                                              bool serves_whole_chunks,
                                              std::size_t gpu_space_count)
{
  if (!scan_op.operator_options().enable_late_materialization) { return {}; }
  // An uninstalled deferral looks exactly like one that installed and did
  // nothing, so every refusal says which it was.
  auto const decline = [&scan_op](std::string_view why) {
    SIRIUS_LOG_INFO("[late-mat] operator {}: not deferring — {}", scan_op.get_operator_id(), why);
    return late_mat_outcome{};
  };

  if (!entry.late_mat_handle) { return decline("the pinned entry has no late-mat handle"); }
  if (entry.tier != cucascade::memory::Tier::GPU) {
    return decline("the pinned entry is not device-resident");
  }
  bool const has_compressed_chunk =
    std::any_of(entry.device_chunks.begin(), entry.device_chunks.end(), [](auto const& chunk) {
      return chunk.compressed != nullptr;
    });
  if (gpu_space_count > 1) {
    // A chunk on another GPU than the consumer is gathered where it lives
    // (late_mat::materialize), which needs its placement on record. A compressed
    // chunk decodes only on the GPU that holds it.
    if (!pinned_chunks_have_placement(entry)) {
      return decline("the pin spans more than one GPU and a chunk's placement is not recorded");
    }
    if (has_compressed_chunk) {
      return decline("the pin spans more than one GPU and holds compressed chunks");
    }
  }
  if (!serves_whole_chunks) {
    return decline("a served batch is not one pinned chunk's whole row span");
  }
  if (scan_op.get_ingestible().has_row_filter()) {
    // A filtered batch is no longer the chunk's rows in order, so the rowid has
    // to come from the survivor positions the filter produced. A COMPRESSED
    // chunk may be restricted twice — inside the fused decode and again by
    // whatever conjuncts the decode could not carry — and both stages report
    // their survivors: the decode through pushdown_outcome::survivor_rows,
    // requested per split by late_mat_wants_survivors, and the residual through
    // post_filter_and_project. The scan composes them
    // (sirius_gpu_scan_operator's compose_survivors) and throws rather than
    // guess if a compaction arrives unaccounted for.
    if (!entry.host_chunks.empty()) {
      return decline("the scan restricts rows and its pin is host-tier");
    }
    // Accepting the survivors out-parameter is not the same as answering it:
    // the duckdb-native ingestible filters with a plain select and hands back a
    // compacted table with no record of which rows lived. Without those
    // positions the rowid would have to be invented, so refuse here rather than
    // at substitution time, where the only symptom is a row count that no
    // longer matches the pinned chunk.
    if (!scan_op.get_ingestible().can_report_survivors()) {
      return decline(
        "the scan restricts rows and its ingestible cannot report which rows survived");
    }
  }

  // A bundle whose pinned columns are COMPRESSED is worth more than its ride
  // alone once the scan can skip decoding what it replaces with a rowid, so it
  // gets its own floor. The two are the same number until someone measures the
  // difference (late_materialization_min_value_compressed).
  late_mat::defer_policy policy;
  auto const& options           = scan_op.operator_options();
  policy.min_boundaries         = options.late_materialization_min_boundaries;
  policy.min_value_x_boundaries = options.late_materialization_min_value_x_boundaries;
  if (has_compressed_chunk) {
    policy.min_value_bytes = options.late_materialization_min_value_compressed;
  }
  auto const planned = sirius::planner::plan_deferral(scan_op, policy);
  for (auto const& outcome : planned.census) {
    SIRIUS_LOG_INFO("[late-mat] operator {}: {} — {} ({} B/row over {} boundaries)",
                    scan_op.get_operator_id(),
                    outcome.slot,
                    sirius::late_mat::describe(outcome.refusal),
                    outcome.net_value_bytes,
                    outcome.boundaries);
  }
  if (planned.nullable_columns_skipped > 0) {
    SIRIUS_LOG_INFO("[late-mat] operator {}: {} column(s) withheld — an outer join could null them",
                    scan_op.get_operator_id(),
                    planned.nullable_columns_skipped);
  }
  if (planned.join_keys_skipped > 0) {
    SIRIUS_LOG_INFO("[late-mat] operator {}: {} column(s) withheld — a partition hashes them",
                    scan_op.get_operator_id(),
                    planned.join_keys_skipped);
  }
  // Addressable, but nothing of its own to install: it can still ride along
  // with another scan's bundle (see install_rider_deferrals).
  if (!planned.installable()) { return late_mat_outcome{.may_ride_along = true}; }

  // Count-on-deferred: a bundle nothing reads the VALUES of needs no far end at
  // all — the aggregate counts the rowid and gets the same answer. Two things
  // must hold, and the second is the one the plan pass cannot see: the pinned
  // values must carry no nulls, or counting a rowid that is never null would
  // count rows COUNT(col) skips.
  if (options.late_materialization_count_defer && planned.count_only_bundle) {
    bool null_free = true;
    for (auto const position : planned.positions) {
      if (position >= selected_columns.size()) {
        null_free = false;
        break;
      }
      auto const nulls = pinned_column_null_count(entry, selected_columns[position]);
      if (!nulls.has_value() || *nulls != 0) {
        null_free = false;
        break;
      }
    }
    if (!null_free) {
      decline("its columns are only counted, but the pinned values are nullable (or unreadable)");
    } else if (sirius::planner::install_count_deferral(
                 scan_op,
                 late_mat::deferred_scan_output{planned.positions, rowid_type_for(entry)})) {
      SIRIUS_LOG_INFO(
        "[late-mat] operator {}: deferring {} column(s) with NO far end — every read is a count "
        "— {} B/row over {} boundaries",
        scan_op.get_operator_id(),
        planned.positions.size(),
        planned.net_value_bytes,
        planned.boundaries);
      return late_mat_outcome{};
    }
  }

  // What the group-by-rowid extension would buy, and what it would need to be
  // admitted. Reported before the install so a run that does NOT take the
  // longer ride still says why — the alternative is a census that looks
  // identical whether the extension was refused or never found.
  // Where the bundle materializes: the aggregate's input, or — when the ride
  // past the aggregates is admitted — the far consumer, one row per group
  // instead of one per join match.
  auto* port                                     = planned.port;
  std::vector<std::size_t> const* port_positions = &planned.port_positions;
  op::sirius_physical_operator const* port_input = planned.port_input;
  int boundaries                                 = planned.boundaries;
  if (planned.group_extension.has_value()) {
    auto const& extension = *planned.group_extension;
    auto const refuse     = [&](std::string_view why) {
      SIRIUS_LOG_INFO(
        "[late-mat] operator {}: group-by-rowid ride to {} (id={}) REFUSED — {}; materializing at "
            "the aggregate instead",
        scan_op.get_operator_id(),
        extension.port->get_name(),
        extension.port->get_operator_id(),
        why);
    };
    if (extension.fanned_out_at_port) {
      refuse(
        "a join below that port multiplied the rows and nothing collapsed them again, so the "
        "gather would run over the fan-out rather than the scan's rows");
    } else if (auto const proof =
                 admit_group_key_extension(planned, entry, selected_columns, refuse)) {
      port           = extension.port;
      port_positions = &extension.port_positions;
      port_input     = extension.port_input;
      boundaries     = extension.boundaries;
      SIRIUS_LOG_INFO(
        "[late-mat] operator {}: group-by-rowid ride to {} (id={}) through {} group-by stage(s) — "
        "unique key '{}', {} boundaries instead of {}",
        scan_op.get_operator_id(),
        port->get_name(),
        port->get_operator_id(),
        extension.group_bys.size(),
        *proof,
        extension.boundaries,
        planned.boundaries);
    }
  }

  // At the port that actually installs. The group-by-rowid ride passes on its
  // own merits: its port sits above the aggregate that collapses the fan-out.
  if (port == planned.port && planned.fanned_out_at_port) {
    return decline(
      "a join on the ride multiplied the rows and nothing collapsed them again, so materializing "
      "at the port would gather the fan-out rather than the scan's rows");
  }

  // The pinned SOURCE being nullable is only the pin's to answer, so it's checked here,
  // before install, unless the gather shape can carry validity through (see
  // pinned_column_nulls_are_safe).
  for (auto const position : planned.positions) {
    if (position >= selected_columns.size()) { continue; }  // caught again, and reported, below
    if (!pinned_column_nulls_restorable(entry, selected_columns[position])) {
      return decline(
        "a deferred column's pinned values may contain nulls, which materialization cannot "
        "restore");
    }
  }

  // Output position p is served slot p is entry column selected_columns[p] —
  // the same mapping prepare_origin_annotation stamps its shared origins by,
  // and the one materialized_column_order guarantees (output columns first, in
  // output order).
  std::vector<late_mat::column_origin> origins;
  origins.reserve(planned.positions.size());
  for (auto const position : planned.positions) {
    if (position >= selected_columns.size()) {
      return decline("a deferred output position has no served column");
    }
    late_mat::column_origin origin;
    origin.handle     = entry.late_mat_handle;
    origin.column_pos = static_cast<std::uint32_t>(selected_columns[position]);
    origin.generation = entry.late_mat_handle->generation();
    origins.push_back(std::move(origin));
  }
  if (!deferred_origins_resolve(origins)) {
    return decline(
      "a deferred column would not resolve at the port (its chunks disagree on the carrier, or "
      "one carries no readable blob)");
  }

  // The port sees the batch its INPUT produced, not the scan's output: a join
  // on the ride widens the table and reorders it, so the two halves are built
  // from two schemas. Getting this wrong does not refuse a deferral — it
  // installs a port whose whole-schema match never fires, and the reader gets
  // the rowid.
  if (port_input == nullptr) { return decline("the ride has no last step"); }
  auto const port_schema = physical_schema_of(*port_input);
  if (port_schema.empty()) {
    return decline("the operator feeding the port has no native cuDF schema");
  }

  auto const rowid_type = rowid_type_for(entry);

  // A port carries one ride. A scan that arrives after a bigger bundle claimed the port installs
  // nothing of its own and is offered to the rider pass instead, which can still attach it to
  // that ride (q10's `nation` riding along with `customer`).
  if (!port->port_directive().empty()) {
    SIRIUS_LOG_INFO(
      "[late-mat] operator {}: not deferring on its own — {} (id={}) already carries a ride; "
      "offering it as a rider",
      scan_op.get_operator_id(),
      port->get_name(),
      port->get_operator_id());
    return late_mat_outcome{.may_ride_along = true};
  }

  auto pair = late_mat::make_defer_pair(scan_op.normalization_targets(),
                                        planned.positions,
                                        port_schema,
                                        *port_positions,
                                        std::move(origins),
                                        rowid_type);
  if (!sirius::planner::install_deferral(scan_op, *port, std::move(pair))) {
    return decline("the pair would not install (the port already carries one, or it is malformed)");
  }
  // Only once the pair is committed: this rewrites the plan.
  sirius::planner::neutralize_carrier_restores(planned.carrier_restores, *port);
  SIRIUS_LOG_INFO(
    "[late-mat] operator {}: deferring {} column(s) to {} (id={}) — {} B/row over {} boundaries",
    scan_op.get_operator_id(),
    planned.positions.size(),
    port->get_name(),
    port->get_operator_id(),
    planned.net_value_bytes,
    boundaries);
  return late_mat_outcome{.may_ride_along = false, .port = port};
}

/// One addressable scan that installed nothing of its own, kept for the rider
/// pass. The columns are copied because the assignment they came from does not
/// outlive the loop.
struct rider_candidate {
  op::scan::sirius_gpu_scan_operator* scan = nullptr;
  pinned_entry const* entry                = nullptr;
  std::vector<std::size_t> columns;
};

/// A ride that DID install, so a rider can be argued against the scan that owns
/// it — the functional-dependency route needs the primary's key roles, not just
/// its port.
struct installed_ride {
  op::sirius_physical_operator const* port       = nullptr;
  op::scan::sirius_gpu_scan_operator const* scan = nullptr;
};

/// Whether the rider's row is FUNCTIONALLY DETERMINED by the ride's row.
///
/// The second way to admit a rider, for the bundle whose own columns prove
/// nothing. Two scans meeting on the two sides of ONE equality condition of ONE
/// join, with the RIDER's side proven distinct over its pinned table, means at
/// most one rider row per row of the other side. The other side is the primary
/// scan, whose row IS the group (its proven-unique key is a group key at every
/// ridden aggregate — that is what admitted the ride). So the rider's row, and
/// therefore its rowid, is constant within a group, which is exactly what
/// grouping by that rowid requires.
///
/// Same condition, opposite sides: a multi-condition join where the two scans
/// meet in DIFFERENT conditions says nothing about how many rider rows a group
/// sees.
///
/// And the condition itself must be a plain `column = column`. Distinctness of
/// the rider's side bounds the matches at ONE only under equality between the
/// values themselves: `A.x < B.unique_id` matches many rider rows however
/// distinct `unique_id` is, and `A.x = B.unique_id + 1` compares a value the
/// proof never covered. Either would split a group across several rider rowids
/// and corrupt the aggregate.
[[nodiscard]] std::optional<std::string> rider_determined_by_ride(
  op::scan::sirius_gpu_scan_operator const& rider_scan,
  pinned_entry const& rider_entry,
  std::span<std::size_t const> rider_columns,
  op::scan::sirius_gpu_scan_operator const& primary_scan)
{
  auto const rider_lifetimes   = sirius::planner::analyze_column_lifetimes(rider_scan);
  auto const primary_lifetimes = sirius::planner::analyze_column_lifetimes(primary_scan);

  for (auto const& rider_life : rider_lifetimes) {
    auto const position = rider_life.scan_output_position;
    if (position >= rider_columns.size()) { continue; }
    auto const entry_position = rider_columns[position];
    if (entry_position >= rider_entry.proven_unique_columns.size() ||
        !rider_entry.proven_unique_columns[entry_position]) {
      continue;
    }
    for (auto const& rider_role : rider_life.join_key_at) {
      for (auto const& primary_life : primary_lifetimes) {
        for (auto const& primary_role : primary_life.join_key_at) {
          if (primary_role.join != rider_role.join) { continue; }
          if (primary_role.condition != rider_role.condition) { continue; }
          if (primary_role.from_lhs == rider_role.from_lhs) { continue; }
          // Both sides observe the same condition, so either flag answers for
          // it; requiring both is the cheap way to not depend on that.
          if (!rider_role.bare_column_equality || !primary_role.bare_column_equality) { continue; }
          return entry_position < rider_entry.cache_info.names.size()
                   ? rider_entry.cache_info.names[entry_position]
                   : ("entry column " + std::to_string(entry_position));
        }
      }
    }
  }
  return std::nullopt;
}

/// Second pass: let a scan that deferred nothing of its own join a ride that is
/// already installed at the same port.
///
/// Two pinned tables can materialize at one consumer when that consumer sits
/// past a group-by whose groups are already pinned down (see
/// planner::group_key_extension). q10 is the shape — `customer` rides five wide
/// columns, `nation` rides `n_name` — and the rider's own bundle would never
/// install alone: it is too narrow to repay a ride of its own, and the ride it
/// joins has already paid the fixed costs. So the value floor is dropped to
/// "any saving at all" here, and everything else about the admission is the
/// same as for a primary.
///
/// Runs after every assignment, because the primary may install after the rider
/// was visited: q10 reaches `nation` (op 10) before `customer` (op 13).
void install_rider_deferrals(std::vector<rider_candidate> const& candidates,
                             std::vector<installed_ride> const& rides)
{
  if (candidates.empty()) { return; }

  for (auto const& candidate : candidates) {
    auto& scan_op = *candidate.scan;
    if (!scan_op.operator_options().enable_late_materialization) { continue; }
    auto const& entry  = *candidate.entry;
    auto const decline = [&scan_op](std::string_view why) {
      SIRIUS_LOG_INFO(
        "[late-mat] operator {}: not riding along — {}", scan_op.get_operator_id(), why);
    };

    // The ride it would join has paid the crossing already; what this bundle
    // must still repay is its own rowid.
    // A rider repays only its own rowid: it joins a ride somebody else already
    // argued for, so the floor that prices INSTALLING one does not apply.
    late_mat::defer_policy const rider_policy{
      .min_value_bytes        = 1,
      .min_value_x_boundaries = 0,
      .min_boundaries         = scan_op.operator_options().late_materialization_min_boundaries};
    auto const planned = sirius::planner::plan_deferral(scan_op, rider_policy);
    if (!planned.installable() || !planned.group_extension.has_value()) { continue; }
    auto const& extension = *planned.group_extension;
    auto* port            = extension.port;
    if (port == nullptr || port->port_directive().empty()) {
      continue;  // no ride at that port to join — silent, this is the common case
    }

    // Either the rider's own columns prove it, or the ride it joins does. The
    // second route is silent about the first's refusal — a rider that gets in by
    // functional dependency did not fail, it took the other door.
    auto proof = admit_group_key_extension(
      planned, entry, candidate.columns, [](std::string_view) {}, /*log_refusal=*/false);
    if (!proof.has_value()) {
      op::scan::sirius_gpu_scan_operator const* primary = nullptr;
      for (auto const& ride : rides) {
        if (ride.port == port) { primary = ride.scan; }
      }
      if (primary != nullptr) {
        proof = rider_determined_by_ride(scan_op, entry, candidate.columns, *primary);
      }
      if (!proof.has_value()) {
        decline(
          "neither its own columns nor a join with the ride's scan determines its row in a group");
        continue;
      }
    }

    // Same gap and exemption as the primary bundle's install, above.
    bool const rider_null_free = std::ranges::all_of(planned.positions, [&](std::size_t position) {
      return position >= candidate.columns.size() ||  // caught again below
             pinned_column_nulls_restorable(entry, candidate.columns[position]);
    });
    if (!rider_null_free) {
      decline(
        "a deferred column's pinned values may contain nulls, which materialization cannot "
        "restore");
      continue;
    }

    std::vector<late_mat::column_origin> origins;
    origins.reserve(planned.positions.size());
    for (auto const position : planned.positions) {
      if (position >= candidate.columns.size()) {
        origins.clear();
        break;
      }
      late_mat::column_origin origin;
      origin.handle     = entry.late_mat_handle;
      origin.column_pos = static_cast<std::uint32_t>(candidate.columns[position]);
      origin.generation = entry.late_mat_handle->generation();
      origins.push_back(std::move(origin));
    }
    if (origins.empty()) {
      decline("a deferred output position has no served column");
      continue;
    }
    if (!deferred_origins_resolve(origins)) {
      decline(
        "a deferred column would not resolve at the port (its chunks disagree on the carrier, or "
        "one carries no readable blob)");
      continue;
    }

    auto const rowid_type = rowid_type_for(entry);

    // The batch at the port already carries the primary's substitutions, so the
    // rider's half is built against THAT schema — not the port input's declared
    // one, which no batch will look like any more.
    auto pair = late_mat::make_defer_pair(scan_op.normalization_targets(),
                                          planned.positions,
                                          port->port_directive().expected_schema,
                                          extension.port_positions,
                                          std::move(origins),
                                          rowid_type);
    if (!sirius::planner::install_rider(scan_op, *port, std::move(pair))) {
      decline("the rider would not attach (positions collide, or the schemas disagree)");
      continue;
    }
    // A rider's columns ride the same stretch of plan as the primary's, and a
    // restore below the port is as opaque to its rowid as to the primary's.
    sirius::planner::neutralize_carrier_restores(planned.carrier_restores, *port);
    SIRIUS_LOG_INFO(
      "[late-mat] operator {}: riding along with the bundle at {} (id={}) — {} column(s), {} B/row "
      "over {} boundaries, unique key '{}'",
      scan_op.get_operator_id(),
      port->get_name(),
      port->get_operator_id(),
      planned.positions.size(),
      planned.net_value_bytes,
      extension.boundaries,
      *proof);
  }
}

}  // namespace

bool pinned_column_nulls_restorable(pinned_entry const& entry, std::size_t column_position)
{
  if (pinned_column_nulls_are_safe(entry, column_position)) { return true; }
  auto const nulls = pinned_column_null_count(entry, column_position);
  return nulls.has_value() && *nulls == 0;
}

sirius_scan_manager::sirius_scan_manager(
  sirius::exec::query_lifecycle_registry& lifecycle,
  const scan_manager_config& config,
  cucascade::memory::memory_reservation_manager& reservation_manager,
  std::shared_ptr<const sirius::memory::topology_index> topology_index,
  std::shared_ptr<op::scan::physical_check_counters> physical_counters)
  : _query_lifecycle(lifecycle),
    _config([&] {
      auto resolved = validate_scan_manager_config(config);
      if (resolved.startup_cpus.empty())
        resolved.startup_cpus = cucascade::memory::discover_cpu_constraints().allowed_cpus;
      auto& pool_cpus = resolved.thread_pool.cpu_affinity_list;
      pool_cpus       = pool_cpus.empty()
                          ? resolved.startup_cpus
                          : cucascade::memory::intersect_cpu_affinity(pool_cpus, resolved.startup_cpus);
      if (pool_cpus.empty())
        throw std::invalid_argument("scan workers have no CPUs within the process boundary");
      resolved.worker_startup_cpus = resolved.worker_startup_cpus.empty()
                                       ? resolved.startup_cpus
                                       : cucascade::memory::intersect_cpu_affinity(
                                           resolved.worker_startup_cpus, resolved.startup_cpus);
      if (resolved.worker_startup_cpus.empty())
        throw std::invalid_argument(
          "scan control workers have no CPUs within the process boundary");
      return resolved;
    }()),
    _reservation_manager(reservation_manager),
    _topology_index(std::move(topology_index)),
    _physical_counters(std::move(physical_counters)),
    _metadata_placement(
      _topology_index ? resolve_metadata_placement(*_topology_index, _config.startup_cpus, _config)
                      : throw std::invalid_argument("scan manager requires topology")),
    _thread_pool(_config.thread_pool.num_threads,
                 _config.thread_pool.thread_name_prefix,
                 {},
                 nullptr,
                 _metadata_placement.cpus),
    _native_readers(_config.preparation.resolved_native_workers(),
                    _config.preparation.resolved_native_readers(),
                    _config.worker_startup_cpus),
    _coordinators(_config.preparation.resolved_coordinator_workers(), _config.worker_startup_cpus),
    _ioctx_registry(_config.to_io_config(), reservation_manager)
{
  if (!_topology_index) {
    throw std::invalid_argument("[sirius_scan_manager] topology_index must be non-null");
  }

  for (size_t domain = 0; domain < _metadata_placement.cpus.size(); ++domain) {
    std::string cpus;
    for (int cpu : _metadata_placement.cpus[domain]) {
      if (!cpus.empty()) cpus += ",";
      cpus += std::to_string(cpu);
    }
    SIRIUS_LOG_INFO("scan metadata domain={} numa_node={} cpus={}",
                    domain,
                    _metadata_placement.nodes[domain],
                    cpus);
  }

  // The configured local context is mandatory: uring for native, cuFile for
  // cufile.  The registry routes s3:// paths independently to the REST backend;
  // there is no catch-all backend for other URL schemes.

  //
  // The default ioctx is mandatory, so its failure is thrown rather than logged:
  // the cause is explained once, in the exception.
  auto const make_default_ioctx =
    [this](cucascade::io::io_context_type type) -> std::shared_ptr<cucascade::io::ioctx> {
#ifdef CUCASCADE_HAS_CUFILE
    if (type == cucascade::io::io_context_type::cufile) {
      // The registry's noexcept factory discards construction exceptions. This
      // configured local context is mandatory: build it directly so its actual
      // failure reaches the caller.
      try {
        return std::make_shared<cucascade::io::cufile::cufile_ioctx>(
          _config.resolved_cufile(_topology_index->gpu_ids()));
      } catch (std::exception const& e) {
        throw std::runtime_error(std::string{"[sirius_scan_manager] failed to create cufile "
                                             "io_context: "} +
                                 e.what());
      }
    }
#endif
    auto io_ctx = _ioctx_registry.make_ioctx(type);
    if (!io_ctx) {
      throw std::runtime_error(std::string{"[sirius_scan_manager] failed to create "} +
                               to_string(type) +
                               " io_context: " + explain_ioctx_failure(type).cause);
    }
    return io_ctx;
  };
  switch (_config.backend) {
    case scan_manager::io_backend::native:
      _io_ctx = make_default_ioctx(cucascade::io::io_context_type::uring);
      SIRIUS_LOG_DEBUG(
        "[sirius_scan_manager] default io context: uring read reactors={} (over all GPUs, plus "
        "a write reactor per GPU) slices_per_pass={} range_batch_slices={}",
        _config.uring_n_reactors,
        _config.uring.slices_per_pass,
        _config.uring.range_batch_slices);
      break;
    case scan_manager::io_backend::cufile:
      _io_ctx = make_default_ioctx(cucascade::io::io_context_type::cufile);
      SIRIUS_LOG_DEBUG(
        "[sirius_scan_manager] default io context: cufile lanes={} lane_bytes={} (per GPU)",
        _config.cufile.lanes,
        _config.cufile.lane_bytes);
      // cuCascade's cuFile backend does not ask for the bulk route (prefers_bulk_io is a
      // compile-time false), but its lanes only coalesce the slices of one request: read
      // each file's column chunks of a split in one vectored request unless configured off.
      if (_config.reads_cufile_in_bulk()) {
        _cufile_bulk_read = sirius::io::bulk_read_registration{*_io_ctx};
        SIRIUS_LOG_INFO(
          "[sirius_scan_manager] cuFile Parquet scans take the bulk route: one vectored read per "
          "file per split");
      }
      break;
  }

  // Build the fs_cache when cache.mode is cucs and the backend can use one;
  // otherwise the context runs without a cache and callers check cache().
  init_cache_for(*_io_ctx);

  // start() spawns one worker thread per reactor (for uring each with its own
  // ring and pinned staging).
  try {
    _io_ctx->start();
  } catch (std::exception const& e) {
    throw std::runtime_error(std::string{"[sirius_scan_manager] failed to start mandatory "} +
                             to_string(_io_ctx->type()) + " io_context: " + e.what());
  }

  // The `[uring_gauges]` DEBUG sampler polls the uring reactors' gauges; it only
  // does work while the log sink accepts DEBUG.
  if (auto uring = std::dynamic_pointer_cast<cucascade::io::uring::uring_ioctx>(_io_ctx)) {
    _uring_gauges_sampler = std::make_unique<uring_gauges_sampler>(std::move(uring));
    _uring_gauges_sampler->start();
  }
}

sirius_scan_manager::~sirius_scan_manager()
{
  // A file handle DuckDB still holds may ask for a sweep at any time: from here on it gets none.
  _idle_rest_sweeper->detach();
  if (_io_ctx && _io_ctx->cache()) {
    try {
      SIRIUS_LOG_INFO("[sirius_scan_manager] cache summary: {}", _io_ctx->cache()->summary());
    } catch (...) {
      // Diagnostics must not prevent shutdown during exception unwinding.
    }
  }
  // Drain the dispatcher (and the worker pool) first so no in-flight
  // metadata-scan / sequencer task can still be reaching into the
  // cache via _io_ctx when we tear it down below.
  stop();
  // Tear down the cache (which owns its buffer_pool).  shutdown_cache drains
  // in-flight IO before the pool is destroyed, so callbacks release their
  // chunks safely.
  if (_io_ctx) { _io_ctx->shutdown_cache(); }
  // Same drain for any path-routed ioctxs; their reactors stop when the
  // shared_ptrs in _routed_io_ctxs are released (member destruction below).
  std::lock_guard lk{_routed_io_ctxs_mtx};
  for (auto& [key, io_ctx] : _routed_io_ctxs) {
    if (io_ctx) { io_ctx->shutdown_cache(); }
  }
}

parquet_bind_result sirius_scan_manager::describe_parquet(std::string const& uri,
                                                          s3_config_snapshot const* planned)
{
  // Footer-probe only when we will actually read + parse the footer.  On a warm
  // re-bind the metadata_store already holds the parsed footer, so a suffix GET
  // would download footer bytes we won't reuse — a plain HEAD resolves the size.
  auto const cache_key     = normalize_path(uri);
  auto const io_ctx        = ioctx_for_path(uri, planned);
  bool const footer_cached = io_ctx && io_ctx->metadata_store().has_path(cache_key);
  auto const hint          = footer_cached ? cucascade::io::open_hint::generic
                                           : cucascade::io::open_hint::parquet_footer_probe;

  if (!io_ctx) {
    throw std::runtime_error("[sirius_scan_manager::describe_parquet] no backend supports URI: " +
                             uri);
  }
  // Opened on the context resolved above, so a planned configuration builds at most one.
  std::shared_ptr<cucascade::io::datasource> datasource =
    sirius::io::open_datasource(io_ctx, cache_key, hint);

  // Reuse a previously parsed footer when present — a prior bind or scan of the
  // same file parks it in the ioctx metadata store, which lives for the ioctx's
  // lifetime. On a miss, fetch + Thrift-parse the footer once and park it so the
  // subsequent scan reuses it. Mirrors parquet_gpu_ingestible::build_file_scan_info,
  // so the footer is parsed exactly once per file per process.
  auto const reader_options    = cudf::io::parquet_reader_options::builder().build();
  auto const expected_identity = datasource->get_io_object().identity_cache_key();
  auto const resolution =
    op::scan::resolve_parquet_metadata_with_identity(*datasource, 0, uri, reader_options);
  if (resolution.identity != expected_identity) {
    if (_physical_counters)
      _physical_counters->metadata_provenance_mismatches.fetch_add(1, std::memory_order_relaxed);
    throw duckdb::BinderException("[scan] footer identity mismatch for " + uri);
  }
  auto file_metadata = resolution.artifact->file_metadata();

  auto schema = sirius::io::parquet_helpers::extract_schema(*file_metadata);

  parquet_bind_result result;
  result.return_types   = std::move(schema.types);
  result.names          = std::move(schema.names);
  result.object_size    = datasource->size();
  result.total_num_rows = static_cast<std::size_t>(file_metadata->num_rows);
  return result;
}

std::shared_ptr<cudf::io::parquet::FileMetaData const> sirius_scan_manager::parquet_footer(
  std::string const& uri, s3_config_snapshot const* planned)
{
  // A planned configuration that no path maps to any more gets a new, uncached context on every
  // call (see ioctx_for_type). The proof that reads these footers is optional, so it does without
  // this one rather than build a context per file.
  if (planned != nullptr && !_s3_configs.contains(planned->id)) { return nullptr; }
  auto const cache_key = normalize_path(uri);
  auto const io_ctx    = ioctx_for_path(uri, planned);
  if (!io_ctx) { return nullptr; }
  // Opened on the context resolved above, as describe_parquet does, so the footer is read from
  // the object the scan reads and a planned configuration builds at most one context.
  auto datasource = sirius::io::open_datasource(io_ctx,
                                                cache_key,
                                                io_ctx->metadata_store().has_path(cache_key)
                                                  ? cucascade::io::open_hint::generic
                                                  : cucascade::io::open_hint::parquet_footer_probe);
  if (!datasource) { return nullptr; }
  auto const reader_options = cudf::io::parquet_reader_options::builder().build();
  auto const resolution =
    op::scan::resolve_parquet_metadata_with_identity(*datasource, 0, uri, reader_options);
  if (resolution.identity != datasource->get_io_object().identity_cache_key()) { return nullptr; }
  return resolution.artifact->file_metadata();
}

void sirius_scan_manager::prepare_for_query(
  const sirius::planner::query& query,
  bool enable_pinned_zone_map_pruning,
  const std::vector<int>& allocated_gpu_ids,
  std::shared_ptr<pipeline::completion_handler> completion,
  std::function<bool()> interrupted)
{
  auto const query_id = query.query_id();
  _execution_completion.store(completion);

  // No global reset here. It used to be how the previous query's state was dropped; with
  // concurrent queries that would tear down whatever is still running. Each query's state is
  // dropped by its own reset(query_id) at window cleanup.
  //
  // A duplicate id means the previous window's cleanup never ran (a failed query on a
  // latched-unavailable runtime). Drain and replace it rather than leaking a live dispatcher.
  if (get_query_state(query_id) != nullptr) {
    SIRIUS_LOG_WARN(
      "[sirius_scan_manager::prepare_for_query] query {} was already registered; its cleanup "
      "never ran. Draining and replacing the stale state.",
      query_id);
    reset(query_id);
  }

  // Open/validate all bound provider transactions before any scan can hold a native
  // checkpoint key. A later provider must not start its backend behind a forced checkpoint
  // waiting on an earlier scan's key. Keep this pass before cache matching as well.
  auto check_running = [&] {
    check_query_running(_query_lifecycle, query_id, completion.get(), interrupted);
  };
  auto check_preflight = [&] {
    check_running();
    if (checkpoint_key_count(query_id) != 0) {
      throw std::logic_error("provider preflight requires an attempt without checkpoint keys");
    }
  };
  std::unordered_set<op::scan::gpu_ingestible*> preflighted;
  for (auto const& scan_op : query.get_scan_operators()) {
    if (scan_op->type != ::sirius::op::SiriusPhysicalOperatorType::GPU_SCAN) { continue; }
    auto& input = scan_op->Cast<op::scan::sirius_gpu_scan_operator>().get_ingestible();
    if (!preflighted.insert(&input).second) { continue; }
    check_preflight();
    input.preflight_for_query();
  }
  check_preflight();

  // Refresh synchronized cache accounting; cache entries retain their own IO/read leases.
  if (_io_ctx && _io_ctx->cache()) {
    auto const report = _io_ctx->cache()->prepare_for_query();
    SIRIUS_LOG_INFO("[sirius_scan_manager] cache summary: {}", report);
  }

  // Refresh accounting for lazily created backend caches too.
  {
    std::lock_guard lk{_routed_io_ctxs_mtx};
    for (auto& [key, io_ctx] : _routed_io_ctxs) {
      if (io_ctx && io_ctx->cache()) { io_ctx->cache()->prepare_for_query(); }
    }
  }

  auto round_robin = std::make_shared<round_robin_strategy>(allocated_gpu_ids);

  auto state = std::make_shared<query_scan_manager_state>(
    _config.preparation.resolve(_config.thread_pool.num_threads));
  state->query_token       = sirius::value_of(query_id);
  state->physical_counters = _physical_counters;
  state->pruning_enabled   = enable_pinned_zone_map_pruning;
  if (!completion) completion = std::make_shared<pipeline::completion_handler>();
  state->completion = completion;
  state->active_gpu_ids.assign(allocated_gpu_ids.begin(), allocated_gpu_ids.end());
  // Deliberately NOT divided by the query count: a lone query must still be able to use the
  // whole pool across its eligible domains. Dispatchers yield between tasks; the shared
  // pool selects older queries first among work eligible for each worker. Within a query,
  // pending metadata/coalescing classes alternate, with FIFO order within each class.
  auto const priority = sirius::query_priority_bits(query_id);
  state->dispatcher =
    std::make_unique<exec::scoped_dispatcher>(_thread_pool, _thread_pool.num_threads(), priority);
  state->metadata_processor = std::make_unique<load_balancing_scan_batch_coalescer>();

  // Build this set from the scans in *this* query so a manager-owned context
  // created for an earlier query (or for an object-store LIST) cannot lend its
  // budget and strategy to unrelated work. A query may genuinely mix local
  // and object-store scans, so inspect every advertised path and deduplicate
  // the shared contexts.
  std::vector<std::shared_ptr<cucascade::io::ioctx>> query_io_ctxs;
  std::unordered_set<cucascade::io::ioctx const*> seen_query_io_ctxs;
  auto planned_io_ctxs = std::make_shared<planned_s3_io_ctxs>();
  // Collection and warm-up precede the split provider. At split time the reader handles
  // failures from its resolver, including resolvers other than the manager's.
  auto const prepare_context = [&](ingestible_table_info const& info, std::string_view path) {
    auto const* parquet  = info.bound_routes_only
                             ? dynamic_cast<op::scan::parquet_ingestible_table_info const*>(&info)
                             : nullptr;
    auto const* declared = parquet ? parquet->declared.get() : nullptr;
    if (declared) declared->check_stop();
    std::shared_ptr<cucascade::io::ioctx> io_ctx;
    try {
      io_ctx = ioctx_for_scan(info, path, *planned_io_ctxs);
    } catch (...) {
      if (!declared) throw;
      op::scan::rethrow_io_context_failure(
        *declared, !path.starts_with('/'), std::current_exception());
    }
    // Selection can block or call an observer. Recheck before issuing a warm-up.
    if (declared) declared->check_stop();
    return io_ctx;
  };
  for (auto const& scan_op : query.get_scan_operators()) {
    if (scan_op->type != ::sirius::op::SiriusPhysicalOperatorType::GPU_SCAN) { continue; }
    auto const& op   = scan_op->Cast<op::scan::sirius_gpu_scan_operator>();
    auto const& info = op.get_ingestible().table_info();
    for (auto const& path : info.file_paths()) {
      auto io_ctx = prepare_context(info, path);
      if (io_ctx && seen_query_io_ctxs.insert(io_ctx.get()).second) {
        query_io_ctxs.push_back(std::move(io_ctx));
      }
    }
  }

  // Settle the readahead's terms before building it: the budget rations device
  // IO between the readahead and the executor, so it has to be in place before
  // the manager is subscribed and can start being told about executor work.
  //
  // Order scans ahead of demand, on the terms resolve_readahead settles: an
  // explicit `max_readahead_scans` / `readahead_strategy`, or what the serving
  // backend wants.  A backend that cannot use the prefetching cache is
  // excluded from selection; a budget of zero means "do not read ahead" — and
  // then no manager is built at all: merely not starting its worker would
  // still leave it subscribed to the publisher, buffering one event per
  // deployed task in a mailbox nothing drains, and still collecting a deque
  // entry per split, for the whole query.  Every consumer takes a null manager,
  // so leaving `state->readahead` unset is what "do not read ahead" costs.
  //
  // The serving backend is not necessarily the default `_io_ctx`: a path-routed
  // backend serves its own scans (an `s3://` query reads through the REST ioctx
  // while `_io_ctx` is the local uring one) and one readahead manager covers
  // them all. Take the current query backend publishing the widest budget,
  // since object-store reads are latency-bound rather than bandwidth-bound and
  // need the deeper queue to keep the link busy — clamping them to the local
  // disk's depth starves the link — and take its strategy preference with it,
  // so budget and strategy describe the same backend.
  {
    std::vector<backend_readahead_policy> backend_policies;
    backend_policies.reserve(query_io_ctxs.size());
    for (auto const& io_ctx : query_io_ctxs) {
      // Nowhere to read ahead into on this backend, so it has no say in the
      // readahead's terms: it cannot cache at all, or a requested pinned cache
      // failed to build and has nothing to read ahead into.  `os` mode keeps the
      // readahead enabled by configuration; it has no pinned cache to fill
      // (page-cache warming would need cuCascade support).
      if (!io_ctx->can_use_fs_cache() ||
          (_config.cache.use_fs_cache() && io_ctx->cache() == nullptr)) {
        continue;
      }
      backend_policies.push_back({.budget   = io_ctx->n_max_concurrent_scans(),
                                  .strategy = backend_prefetch_strategy(io_ctx->type())});
    }
    auto const backend = select_readahead_backend(backend_policies);
    auto const plan    = _config.resolve_readahead(backend.budget, backend.strategy);

    // A budget override cannot make an ineligible backend fill a cache. Do not
    // subscribe or start a worker for cuFile-only queries, failed pinned
    // caches, or queries that advertise no IO backend at all.
    if (!backend_policies.empty() && plan.budget > 0) {
      // Registers its mailbox for the query's lifetime; unregistered in reset().
      state->readahead = std::make_shared<readahead_scan_manager>(*_query_event_publisher,
                                                                  plan.budget,
                                                                  _shared_readahead_budget,
                                                                  _config.max_readahead_scans,
                                                                  _physical_counters);
      state->readahead->prepare_for_query(query);
      state->readahead->start(plan.strategy);
    }
  }

  // Hash joins are pipeline sources. Only a join with a conditional proof needs to know
  // which pin snapshots serve this execution.
  std::vector<op::sirius_physical_hash_join*> pin_joins;
  for (auto const& pipeline : query.get_pipelines()) {
    auto source = pipeline->get_source();
    if (!source || source->type != op::SiriusPhysicalOperatorType::HASH_JOIN) { continue; }
    auto& join = source->Cast<op::sirius_physical_hash_join>();
    if (!join.unique_build_pins.empty()) { pin_joins.push_back(&join); }
  }
  op::sirius_physical_hash_join::scan_pins serving_pins;
  std::vector<cached_assignment> cached_assignments;
  for (auto const& scan_op : query.get_scan_operators()) {
    if (scan_op->type != ::sirius::op::SiriusPhysicalOperatorType::GPU_SCAN) { continue; }
    auto* op = &scan_op->Cast<op::scan::sirius_gpu_scan_operator>();
    // One container for cached and disk-read scans alike, so this guard covers both. The old
    // providers-map guard missed cache-matched operators (they were recorded only in the
    // order vector), which would have let a repeated operator register its coalescer slot
    // twice and clobber itself.
    if (std::ranges::any_of(state->scans, [op](auto const& s) { return s.op == op; })) { continue; }
    // Open the backend's connections before this operator's reads need them.
    // One path per operator, not per file: the backend warms per endpoint and
    // rate-limits itself, so the extra paths would only re-ask the same
    // question. A no-op for local backends, which have nothing to connect.
    auto const* info = &op->get_ingestible().table_info();
    if (auto const paths = info->file_paths(); !paths.empty()) {
      if (auto io_ctx = prepare_context(*info, paths.front())) { io_ctx->warmup(paths.front()); }
    }
    state->metadata_processor->register_pipeline(op, round_robin, state->readahead);
    // On a pinned-cache hit the coalescer serves this operator from a cached
    // batch_provider (process_cached_entries); skip the disk-reading
    // split_provider entirely so no read is issued for the cached scan. The
    // provider itself is built after the mask jobs run (below), so it can
    // take a copy of the entry's finished mask set.
    auto assignment = try_match_cached_entry(op, *state);
    // Record the actual provider decision, including misses. Repeated table indices cannot
    // identify one scan unambiguously, so they cannot confirm a plan-time pin proof.
    if (!pin_joins.empty() && !op->operator_options().distributed()) {
      auto const* parquet = dynamic_cast<op::scan::parquet_ingestible_table_info const*>(info);
      if (parquet && parquet->physical_contract.table_index != duckdb::DConstants::INVALID_INDEX) {
        auto [it, inserted] = serving_pins.try_emplace(parquet->physical_contract.table_index);
        it->second = inserted && assignment ? assignment->entry->snapshot_identity : nullptr;
      }
    }
    if (assignment) {
      cached_assignments.push_back(std::move(*assignment));
      state->scans.push_back({op, query_scan_manager_state::cached_scan{}});
      continue;
    }
    // This scan reads disk, so it needs any walk the ingestible deferred. Must run here on the
    // query thread: GetPartitionStats touches ClientContext/LocalStorage.
    auto* native = dynamic_cast<op::scan::duckdb_native_gpu_ingestible*>(&op->get_ingestible());
    if (native) { acquire_checkpoint_key(query_id, native->attached_database()); }
    auto pause_native_with_key_for_testing = [&] {
      if (!native) { return; }
      auto const& native_info =
        static_cast<op::scan::duckdb_native_ingestible_table_info const&>(native->table_info());
      auto state =
        native_info.context->registered_state
          ? native_info.context->registered_state->Get<duckdb::SiriusContext>("sirius_state")
          : nullptr;
      if (state && state->native_checkpoint_hook_for_testing) {
        bool const pending = native->metadata_walk_pending();
        state->observe_native_checkpoint_for_testing(
          *native_info.context,
          pending ? "native_walk_failed" : "native_prepared",
          pending ? 0 : native->checkpoint_iteration());
      }
      duckdb::Value pause_ms;
      if (native_info.context->TryGetCurrentSetting("sirius_test_pause_native_decode_ms",
                                                    pause_ms) &&
          !pause_ms.IsNull() && pause_ms.GetValue<uint64_t>() > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms.GetValue<uint64_t>()));
      }
    };
    try {
      op->get_ingestible().ensure_metadata_prepared();
    } catch (...) {
      // Pause with the checkpoint key held after metadata preparation fails, so tests can
      // observe FORCE CHECKPOINT waiting before cleanup and replay.
      pause_native_with_key_for_testing();
      throw;
    }
    if (native) { pause_native_with_key_for_testing(); }
    auto provider = std::make_unique<split_provider>(
      op->get_ingestible(),
      sirius::io::ioctx_resolver{[this, info, planned_io_ctxs](std::string_view file_path)
                                   -> std::shared_ptr<cucascade::io::ioctx> {
        auto io_ctx = ioctx_for_scan(*info, file_path, *planned_io_ctxs);
        if (!io_ctx) {
          auto message        = "scan_manager: no backend supports path: " + std::string(file_path);
          const auto* parquet = dynamic_cast<const op::scan::parquet_ingestible_table_info*>(info);
          if (parquet && parquet->validate_declared_schema) { throw duckdb::IOException(message); }
          throw std::runtime_error(message);
        }
        return io_ctx;
      }});
    state->scans.push_back({op, query_scan_manager_state::disk_scan{std::move(provider)}});
  }

  // Recheck even when no scan matched, so a reused join cannot retain an earlier proof.
  for (auto* join : pin_joins) {
    join->confirm_unique_build_keys(serving_pins);
  }

  if (state->scans.empty()) {
    SIRIUS_LOG_WARN(
      "[sirius_scan_manager::prepare_for_query] no GPU scan operators found in query");
    // A configured readahead has already subscribed to the query event publisher and must
    // remain alive until this query's cleanup. Keep that resource keyed by query id, but do
    // not count it as active scan work (num_active_queries deliberately counts non-empty
    // scan states). With no readahead there is nothing to tear down and reset(query_id) is a
    // harmless no-op.
    if (state->readahead) {
      std::lock_guard lk{_query_states_mutex};
      _query_states.emplace(query_id, std::move(state));
    }
    return;
  }

  for (auto const& request : state->pending_mvcc_mask_jobs) {
    acquire_checkpoint_key(query_id, request.storage->GetAttached());
  }

  for (auto& request : state->pending_insert_delta_jobs) {
    auto const* database = &request.storage->GetAttached();
    std::optional<uint64_t> held_token;
    {
      std::lock_guard lk{_checkpoint_locks_mutex};
      auto const it = _checkpoint_locks.find(query_id);
      if (it != _checkpoint_locks.end()) {
        auto const match = std::ranges::find_if(
          it->second, [&](auto const& entry) { return entry.database == database && entry.key; });
        if (match != it->second.end()) { held_token = match->query_token; }
      }
    }
    if (!held_token)
      throw std::logic_error("insert-delta capture requires the query checkpoint key");
    request.checkpoint_witness = op::scan::key_held_witness{
      database, request.storage->GetAttached().GetStorageManager().GetDBPath(), *held_token};
  }

  // A manual CHECKPOINT can replace DuckDB's on-disk base while the pinned
  // cache still holds the preceding image. Auto-checkpoint is suppressed for
  // pins, but explicit checkpoints remain possible; reject a changed database
  // generation before serving any cached rows.
  for (auto const& request : state->pending_mvcc_mask_jobs) {
    auto const* block_manager = dynamic_cast<duckdb::SingleFileBlockManager const*>(
      &request.storage->GetAttached().GetStorageManager().GetBlockManager());
    if (block_manager == nullptr ||
        block_manager->GetCheckpointIteration() != request.metadata.checkpoint_iteration) {
      throw transparent::classified_execution_error(
        transparent::late_failure_cause::checkpoint_revalidation,
        "Sirius cannot safely scan pinned DuckDB table '" + request.entry_name +
          "': its database was checkpointed after pin_table, so the pinned cache may be stale. "
          "Run CALL unpin_table('" +
          request.entry_name + "'), then pin_table again");
    }
  }

  // Compute this query's duckdb MVCC keep-masks BEFORE serving starts, so
  // masks are finished plain buffers when the sequencer runs (it walks all
  // ops' slots serially; a wait there would be head-of-line blocking across
  // every scan op). The dispatcher is fresh and otherwise idle here. Errors
  // are loud: transparent execution can replay its retained CPU plan, while
  // fallback-disabled callers receive the error instead of stale results.
  //
  // Version cache: visible state only changes at commits, so a set built at the same
  // snapshot serves this query unchanged. Keys are captured before the build — a
  // concurrent commit increments last_commit under DuckDB's transaction lock before any
  // transaction observing it begins, so a stored key can never be too permissive.
  std::vector<mvcc_mask_snapshot_key> mask_snapshot_keys(state->pending_mvcc_mask_jobs.size());
  if (mvcc_mask_cache_enabled()) {
    for (std::size_t i = 0; i < state->pending_mvcc_mask_jobs.size(); ++i) {
      auto& request         = state->pending_mvcc_mask_jobs[i];
      mask_snapshot_keys[i] = capture_mvcc_mask_snapshot_key(request);
      auto const assignment = std::ranges::find_if(
        cached_assignments,
        [&](cached_assignment const& item) { return item.entry_name == request.entry_name; });
      if (assignment == cached_assignments.end()) { continue; }
      std::shared_ptr<mvcc_mask_version_cache> cache_ptr;
      {
        std::lock_guard pin_lk{_pinned_entries_mutex};
        cache_ptr = assignment->entry->mvcc_mask_cache;
      }
      if (!cache_ptr) { continue; }
      auto& cache = *cache_ptr;
      std::lock_guard<std::mutex> lock(cache.mutex);
      if (cache.valid && mvcc_mask_cache_reusable(cache.built, mask_snapshot_keys[i])) {
        request.masks       = cache.masks;
        request.masks_ready = true;
        SIRIUS_LOG_DEBUG(
          "[sirius_scan_manager] mvcc mask cache HIT for pinned entry '{}' (last_commit {})",
          request.entry_name,
          mask_snapshot_keys[i].last_commit);
      }
    }
  }
  if (!state->pending_mvcc_mask_jobs.empty()) {
    run_mvcc_mask_jobs(state->pending_mvcc_mask_jobs,
                       *state->dispatcher,
                       _reservation_manager,
                       *_topology_index,
                       check_running);
  }
  if (mvcc_mask_cache_enabled()) {
    // Only writer-free builds whose snapshot covers every existing commit qualify.
    for (std::size_t i = 0; i < state->pending_mvcc_mask_jobs.size(); ++i) {
      auto& request = state->pending_mvcc_mask_jobs[i];
      if (request.masks_ready || !mvcc_mask_cache_publishable(mask_snapshot_keys[i])) { continue; }
      auto const assignment = std::ranges::find_if(
        cached_assignments,
        [&](cached_assignment const& item) { return item.entry_name == request.entry_name; });
      if (assignment == cached_assignments.end()) { continue; }
      std::shared_ptr<mvcc_mask_version_cache> cache_ptr;
      {
        std::lock_guard pin_lk{_pinned_entries_mutex};
        auto& cache_slot = assignment->entry->mvcc_mask_cache;
        if (!cache_slot) { cache_slot = std::make_shared<mvcc_mask_version_cache>(); }
        cache_ptr = cache_slot;
      }
      std::lock_guard<std::mutex> lock(cache_ptr->mutex);
      cache_ptr->built = mask_snapshot_keys[i];
      cache_ptr->masks = request.masks;
      cache_ptr->valid = true;
    }
  }
  // Insert-delta jobs block in prepare for the same reason: staging and
  // masks must be finished before serving starts. No-op when no pinned
  // table has rows beyond its prefix.
  if (!state->pending_insert_delta_jobs.empty()) {
    std::vector<int> const delta_gpu_ids(allocated_gpu_ids.begin(), allocated_gpu_ids.end());
    run_insert_delta_jobs(state->pending_insert_delta_jobs,
                          *state->dispatcher,
                          _reservation_manager,
                          *_topology_index,
                          delta_gpu_ids,
                          check_running);
  }

  // Provider handoff, deferred to behind the mask run so ownership is a
  // sequential handoff instead of sharing: each matched op's provider takes
  // its own copy of its entry's completed set (slot-sized — word storage is
  // shared through the masks' owning pointers), then the requests release
  // theirs. The sequencer only spawns in start_metadata_processing, so
  // serving still starts with finished masks.
  // Scans that can be addressed but deferred nothing of their own; the rider
  // pass below revisits them once every ride that exists has been installed.
  std::vector<rider_candidate> rider_candidates;
  // The rides that DID install, so a rider can be argued against the scan that
  // owns the port it would join.
  std::vector<installed_ride> installed_rides;
  // A port carries one ride, and the scan that installs there first owns it: a later scan whose
  // bundle lands at the same port can only ride along. Visit the scans whose own bundle would save
  // the most (bytes per row times port crossings) first, so the plan's value decides who owns the
  // port rather than the order the scans happen to be listed in. With DuckDB v2's TPC-H q10 join
  // order, `nation` is listed before `customer`, and its 16 B/row ride would otherwise shut out
  // customer's 96 B/row one. Ties keep the listed order. Only the visiting order changes; every
  // scan is still visited exactly once.
  if (cached_assignments.size() > 1 &&
      cached_assignments.front().op->operator_options().enable_late_materialization) {
    std::vector<std::pair<std::int64_t, std::size_t>> saving_and_index;
    saving_and_index.reserve(cached_assignments.size());
    for (std::size_t index = 0; index < cached_assignments.size(); ++index) {
      auto const planned  = sirius::planner::plan_deferral(*cached_assignments[index].op);
      std::int64_t saving = 0;
      if (planned.installable()) {
        int const boundaries = planned.group_extension.has_value()
                                 ? std::max(planned.boundaries, planned.group_extension->boundaries)
                                 : planned.boundaries;
        saving               = planned.net_value_bytes * boundaries;
      }
      saving_and_index.emplace_back(saving, index);
    }
    std::ranges::stable_sort(
      saving_and_index, std::ranges::greater{}, [](auto const& entry) { return entry.first; });
    std::vector<cached_assignment> ordered;
    ordered.reserve(cached_assignments.size());
    for (auto const& [saving, index] : saving_and_index) {
      ordered.push_back(std::move(cached_assignments[index]));
    }
    cached_assignments = std::move(ordered);
  }
  // Two passes: the first installs every deferral, riders included, and the second builds the
  // providers. A provider attaches decode probes through its scan's decode_consumer(), which an
  // installed deferral withholds, so no provider may exist before the last deferral does.
  struct provider_inputs {
    mvcc_chunk_mask_set masks;
    std::vector<insert_delta_split> delta_splits;
    sirius::pushdown_request pushdown_req;
  };
  std::vector<provider_inputs> provider_inputs_by_assignment;
  provider_inputs_by_assignment.reserve(cached_assignments.size());
  auto const gpu_space_count =
    _reservation_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU).size();
  for (auto& assignment : cached_assignments) {
    mvcc_chunk_mask_set masks;  // stays empty for parquet pins
    std::vector<insert_delta_split> delta_splits;
    if (assignment.entry->mvcc != nullptr) {
      auto request = std::ranges::find_if(
        state->pending_mvcc_mask_jobs,
        [&](mvcc_mask_job_request const& r) { return r.entry_name == assignment.entry_name; });
      if (request == state->pending_mvcc_mask_jobs.end()) {
        throw std::runtime_error(
          "[sirius_scan_manager::prepare_for_query] no mask job was queued for mvcc-pinned "
          "entry '" +
          assignment.entry_name + "'");
      }
      masks = request->masks;

      auto delta_request = std::ranges::find_if(
        state->pending_insert_delta_jobs,
        [&](insert_delta_job_request const& r) { return r.entry_name == assignment.entry_name; });
      if (delta_request != state->pending_insert_delta_jobs.end() &&
          !delta_request->bundles.empty()) {
        auto const* duckdb_info =
          dynamic_cast<op::scan::duckdb_native_ingestible_table_info const*>(
            &assignment.op->get_ingestible().table_info());
        if (duckdb_info == nullptr) {
          throw std::runtime_error(
            "[sirius_scan_manager::prepare_for_query] delta bundles pending for a non-duckdb "
            "scan of entry '" +
            assignment.entry_name + "'");
        }
        auto io_ctx = ioctx_for_path(duckdb_info->db_path);
        if (!io_ctx) {
          throw std::runtime_error(
            "[sirius_scan_manager::prepare_for_query] no io backend supports the pinned "
            "database path '" +
            duckdb_info->db_path + "'");
        }
        auto const* sf_bm = dynamic_cast<duckdb::SingleFileBlockManager const*>(
          &duckdb_info->storage->GetAttached().GetStorageManager().GetBlockManager());
        delta_splits =
          cut_delta_splits_for_op(*delta_request,
                                  duckdb_info->projected_cols,
                                  sirius::io::open_datasource(io_ctx, duckdb_info->db_path),
                                  sf_bm,
                                  assignment.op->contract_id());
        SIRIUS_LOG_INFO(
          "[sirius_scan_manager] operator '{}' serves {} insert-delta split(s) of pinned entry "
          "'{}' ({} delta row(s))",
          assignment.op->get_operator_id(),
          delta_splits.size(),
          assignment.entry_name,
          delta_request->plan.delta_rows());
      }
    }
    // The scan's filter as the decompressor can use it: columns the query only
    // ever tests for equality and never projects can come back as the boolean
    // answer instead of values, and range conjuncts can drop rows while the
    // batch decodes rather than after it. The ingestible analysed its filter
    // once at bind; here it is only mapped onto the slots this entry serves.
    auto const slot_map    = primary_index_by_slot(*assignment.entry, assignment.columns);
    auto const& ingestible = assignment.op->get_ingestible();
    auto pushdown_req      = sirius::op::build_pushdown_request(
      ingestible.filter_analysis(), slot_map, ingestible.output_prefix_width());
    pushdown_req.enable_fused_scan_filter =
      assignment.op->operator_options().enable_fused_scan_filter;
    pushdown_req.fused_scan = assignment.op->operator_options().fused_scan;
    if (!assignment.op->operator_options().enable_fused_scan_filter) {
      // Answering an equality off a dictionary is independent of the gate; row
      // dropping is not, so give it up when the gate is off.
      auto const unfiltered =
        sirius::decompression_pushdown_scan{std::move(pushdown_req)}.without_row_selection();
      pushdown_req = unfiltered ? unfiltered->request() : sirius::pushdown_request{};
    }
    // Both halves of the deferral, installed before a single task runs. Read
    // the eligibility conditions here against prepare_origin_annotation's: the
    // scan side must substitute only for batches the provider stamps.
    auto const late_mat = install_late_materialization(
      *assignment.op,
      *assignment.entry,
      assignment.columns,
      /*serves_whole_chunks=*/!has_any_mask(masks) && delta_splits.empty(),
      gpu_space_count);
    if (late_mat.may_ride_along) {
      // Addressable but deferring nothing of its own: it may still join another
      // scan's ride, which can only be decided once every assignment has been
      // visited (q10 reaches `nation` before the `customer` ride exists).
      rider_candidates.push_back(
        rider_candidate{assignment.op, assignment.entry.get(), assignment.columns});
    } else if (late_mat.port != nullptr) {
      installed_rides.push_back(installed_ride{late_mat.port, assignment.op});
    }
    provider_inputs_by_assignment.push_back(
      provider_inputs{std::move(masks), std::move(delta_splits), std::move(pushdown_req)});
  }
  install_rider_deferrals(rider_candidates, installed_rides);

  for (std::size_t i = 0; i < cached_assignments.size(); ++i) {
    auto& assignment = cached_assignments[i];
    auto& inputs     = provider_inputs_by_assignment[i];
    auto consumer    = assignment.op->decode_consumer();
    if (assignment.op->operator_options().enable_fused_scan_filter) {
      if (assignment.op->consumer() && !consumer) {
        SIRIUS_LOG_INFO(
          "[late-mat] operator {}: dynamic decode attachments withheld — deferral addresses whole "
          "chunks",
          assignment.op->get_operator_id());
      }
      SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
        assignment.op->operator_options().fused_scan.diagnostics,
        "[decompression-pushdown] entry '{}': consumer={} request: {} slot(s), "
        "covers_whole_filter={}",
        assignment.entry_name,
        static_cast<void const*>(consumer.get()),
        inputs.pushdown_req.columns.size(),
        inputs.pushdown_req.ranges_cover_whole_filter);
    }
    // The provider charges a served column only for the cast scan normalization will make, so
    // it needs the scan's carrier targets. They are passed in output order, which is also the
    // order the cached chunks are served in: assignment.columns follows the ingestible's
    // materialized order, and both ingestibles materialize the output columns first (in output
    // order) and any pure-filter columns after them, so served slot k is output column k for
    // every k below the output arity. Only a hive-partition output column would decouple the
    // two -- it occupies an output position with no materialized column -- and such a scan
    // cannot serve from a pin, since a pin never captures a partition column and a scan
    // requesting one therefore misses the cache.
    auto provider                 = make_provider_for_pinned_entry(assignment.entry,
                                                   assignment.columns,
                                                   std::move(assignment.plan),
                                                   assignment.op->batch_telemetry(),
                                                   std::move(inputs.masks),
                                                   std::move(inputs.delta_splits),
                                                   assignment.op->normalization_targets(),
                                                   assignment.op->has_physical_overrides(),
                                                   std::move(inputs.pushdown_req),
                                                   std::move(consumer));
    provider->contract_id         = assignment.op->contract_id();
    provider->validation.identity = assignment.entry->identity_evidence;
    provider->validation.layout   = assignment.entry->layout_evidence;
    bool const native_pin = dynamic_cast<op::scan::duckdb_native_ingestible_table_info const*>(
                              &assignment.op->get_ingestible().table_info()) != nullptr;
    bool const native_validated      = native_pin && assignment.entry->mvcc != nullptr;
    provider->validation.iteration   = {native_pin, native_validated};
    provider->validation.visibility  = {native_pin, native_validated};
    provider->validation.structure   = {true, true};
    provider->validation.query_token = sirius::value_of(query_id);
    state->metadata_processor->use_cached_entries_for_pipeline(assignment.op, std::move(provider));
  }
  state->pending_mvcc_mask_jobs.clear();
  state->pending_insert_delta_jobs.clear();

  auto const query_token = sirius::value_of(query_id);
  for (auto const& scan_entry : state->scans) {
    auto* scan = scan_entry.op;
    std::optional<op::scan::key_held_witness> expected_key;
    if (auto* native =
          dynamic_cast<op::scan::duckdb_native_gpu_ingestible*>(&scan->get_ingestible())) {
      auto* database = &native->attached_database();
      bool key_held  = false;
      {
        std::lock_guard lk{_checkpoint_locks_mutex};
        auto const it = _checkpoint_locks.find(query_id);
        if (it != _checkpoint_locks.end()) {
          key_held = std::ranges::any_of(it->second, [&](auto const& entry) {
            return entry.database == database && entry.key && entry.query_token == query_token;
          });
        }
      }
      if (key_held) {
        expected_key = op::scan::key_held_witness{
          database, database->GetStorageManager().GetDBPath(), query_token};
      }
    }
    scan->set_query_validation(query_token, std::move(expected_key));
    scan->get_ingestible().set_execution_completion(completion);
  }

  // Publish only once the state is fully built: a prepare that threw above destroys `state`
  // locally and never leaves a half-built entry visible to reset() or a concurrent prepare.
  start_metadata_processing(*state, std::move(interrupted));
  {
    std::lock_guard lk{_query_states_mutex};
    _query_states.emplace(query_id, state);
  }
}

std::unique_ptr<preparation_coordinator> sirius_scan_manager::make_preparation_coordinator(
  query_scan_manager_state& state)
{
  std::vector<int> domains;
  for (int gpu : state.active_gpu_ids) {
    auto node = _topology_index->numa_node_of(gpu);
    auto it   = std::find(_metadata_placement.nodes.begin(), _metadata_placement.nodes.end(), node);
    if (it != _metadata_placement.nodes.end()) {
      auto domain = static_cast<int>(it - _metadata_placement.nodes.begin());
      if (std::find(domains.begin(), domains.end(), domain) == domains.end())
        domains.push_back(domain);
    }
  }
  // CPU restrictions may exclude every GPU-local domain for this query. Use the
  // first permitted manager domain, even when it is remote from the query's GPUs.
  if (domains.empty()) domains.push_back(0);
  rotate_metadata_domains(domains, _next_metadata_domain);
  auto options                 = state.preparation;
  options.control_cpu_affinity = _config.worker_startup_cpus;
  return std::make_unique<preparation_coordinator>(
    *state.completion,
    *state.dispatcher,
    std::move(options),
    &_native_readers,
    _config.preparation.resolved_coordinator_workers() ? &_coordinators : nullptr,
    std::move(domains));
}

void sirius_scan_manager::start_metadata_processing(query_scan_manager_state& state,
                                                    std::function<bool()> interrupted)
{
  std::shared_ptr<preparation_admission> admission;
  for (auto const& entry : state.scans) {
    auto& ingestible = entry.op->get_ingestible();
    auto requested   = ingestible.preparation_admission();
    if (!requested) continue;
    if (!admission) {
      admission    = std::move(requested);
      state.ledger = admission->consume();
    } else if (admission != requested) {
      throw std::logic_error("scans must share the statement preparation admission");
    }
    ingestible.attach_preparation_ledger(state.ledger);
  }
  state.coordinator = make_preparation_coordinator(state);
  for (auto& scan : state.scans)
    if (auto* disk = std::get_if<query_scan_manager_state::disk_scan>(&scan.source))
      state.metadata_processor->register_coordinator_source(
        scan.op, *disk->provider, *state.coordinator);
  state.coordinator->set_interrupt_check(std::move(interrupted));
  state.coordinator->arm();
}

void sirius_scan_manager::start_preparation(sirius::query_id_t id)
{
  auto state = get_query_state(id);
  if (!state) return;
  std::lock_guard execution_lock(state->execution_mutex);
  if (state->draining || state->drained || !state->coordinator) return;
  auto cached = state->metadata_processor->prepare_cached_workers(*state->coordinator);
  for (auto& work : cached)
    state->dispatcher->enqueue(std::move(work));
  maybe_start_memory_prefetcher(*state);
  state->coordinator->start();
}

void sirius_scan_manager::await_query_completion(sirius::query_id_t id,
                                                 std::future<void>& future,
                                                 std::function<bool()> interrupted)
{
  // Retain the attempt through the wait. Registry and execution locks must never
  // be held while entering a thread-affine provider operation.
  auto state = get_query_state(id);
  while (future.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
    bool cancelled = false;
    try {
      cancelled = interrupted && interrupted();
      if (cancelled) throw duckdb::InterruptException();
    } catch (...) {
      if (!state || !state->completion) throw;
      // Record the cause before waking cleanup, which can itself fail.
      state->completion->report_error(std::current_exception());
      if (state->coordinator)
        state->coordinator->request_stop(cancelled ? stop_reason::user_cancel
                                                   : stop_reason::failure_induced);
      break;  // Cancellation and health failures must preserve the first execution error.
    }
    // One operation per turn: recheck logical completion and cancellation before
    // another pull. Logical completion still needs the owner's retirement barrier.
    if (state && state->coordinator) {
      state->coordinator->advance(std::chrono::milliseconds(25));
    } else {
      future.wait_for(std::chrono::milliseconds(25));
    }
  }
  future.get();
}

void sirius_scan_manager::close_preparation(sirius::query_id_t id, stop_reason reason) noexcept
{
  if (auto state = get_query_state(id); state && state->coordinator)
    state->coordinator->request_stop(reason);
}

void sirius_scan_manager::maybe_start_memory_prefetcher(query_scan_manager_state& state)
{
  const auto& cfg = _config.memory_prefetcher;
  if (!cfg.enable) { return; }

  std::vector<cucascade::memory::memory_space*> gpu_spaces;
  for (auto* space :
       _reservation_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU)) {
    if (state.active_gpu_ids.empty() ||
        std::find(state.active_gpu_ids.begin(),
                  state.active_gpu_ids.end(),
                  space->get_device_id()) != state.active_gpu_ids.end()) {
      if (auto* mutable_space = _reservation_manager.get_memory_space(cucascade::memory::Tier::GPU,
                                                                      space->get_device_id())) {
        gpu_spaces.push_back(mutable_space);
      } else {
        SIRIUS_LOG_WARN("[memory_prefetcher] GPU {} has no mutable memory space; skipping",
                        space->get_device_id());
      }
    }
  }
  // Admission determines the allowed devices, not each scan task's placement.
  // A task can latch its device while a batch is still on the host; prefetching
  // it onto another allowed GPU would leave that task with a foreign-device table.
  // Keep background conversion on a single eligible GPU until placement is shared.
  if (gpu_spaces.size() != 1) {
    SIRIUS_LOG_WARN(
      "[memory_prefetcher] enabled but skipped: query has {} eligible GPUs; exactly one is "
      "required",
      gpu_spaces.size());
    return;
  }

  std::vector<std::shared_ptr<split_connector>> connectors;
  connectors.reserve(state.scans.size());
  for (auto& scan : state.scans) {
    connectors.push_back(scan.op->get_shared_split_connector());
  }

  state.prefetcher = std::make_unique<memory_prefetcher>(
    cfg, std::move(connectors), std::move(gpu_spaces), _query_lifecycle);
}

std::shared_ptr<cucascade::io::datasource> sirius_scan_manager::create_datasource(
  std::string_view path, cucascade::io::open_hint hint, s3_config_snapshot const* planned)
{
  auto file_path = normalize_path(std::string(path));
  auto io_ctx    = ioctx_for_path(file_path, planned);
  if (!io_ctx) { return nullptr; }  // no backend supports the path
  // Real I/O / HEAD / auth / missing-object errors propagate as exceptions;
  // only "no backend" is reported as nullptr (callers map it to that message).
  return sirius::io::open_datasource(std::move(io_ctx), std::move(file_path), hint);
}

cucascade::io::cache::metadata_store::counters sirius_scan_manager::metadata_cache_statistics()
  const
{
  cucascade::io::cache::metadata_store::counters total;
  auto add = [&total](cucascade::io::cache::metadata_store::counters const& current) {
    total.entries += current.entries;
    total.hits += current.hits;
    total.misses += current.misses;
    total.replacements += current.replacements;
    total.bypasses += current.bypasses;
    total.joined += current.joined;
    total.builds += current.builds;
    total.failures += current.failures;
    total.cancelled_waiters += current.cancelled_waiters;
    total.stale += current.stale;
  };
  if (_io_ctx) add(_io_ctx->metadata_store().statistics());
  std::lock_guard lock{_routed_io_ctxs_mtx};
  for (auto const& [key, io_ctx] : _routed_io_ctxs) {
    (void)key;
    if (io_ctx) add(io_ctx->metadata_store().statistics());
  }
  return total;
}

void sirius_scan_manager::list_objects_paged(
  std::string const& s3_prefix_uri,
  std::size_t page_size,
  std::function<bool(cucascade::io::rest::s3::list_objects_v2_page const&)> const& sink,
  std::optional<std::size_t> max_scanned,
  s3_config_snapshot const* planned)
{
  // Hand-split rather than cucascade::io::parse — a LIST prefix URI legitimately
  // has an EMPTY key part (bucket-root glob: "s3://bucket/"), which parse()
  // rejects as an object URI.
  constexpr std::string_view k_scheme = "s3://";
  if (s3_prefix_uri.size() <= k_scheme.size() ||
      s3_prefix_uri.compare(0, k_scheme.size(), k_scheme) != 0) {
    throw std::runtime_error("sirius_scan_manager::list_objects_paged: malformed prefix URI '" +
                             s3_prefix_uri + "'");
  }
  auto const rest_uri     = std::string_view{s3_prefix_uri}.substr(k_scheme.size());
  auto const bucket_slash = rest_uri.find('/');
  auto const bucket       = rest_uri.substr(0, bucket_slash);
  auto const prefix =
    bucket_slash == std::string_view::npos ? std::string_view{} : rest_uri.substr(bucket_slash + 1);
  if (bucket.empty()) {
    throw std::runtime_error("sirius_scan_manager::list_objects_paged: malformed prefix URI '" +
                             s3_prefix_uri + "'");
  }
  auto rest = rest_ioctx_for_list(s3_prefix_uri, planned);
  if (!rest) {
    throw std::runtime_error("sirius_scan_manager::list_objects_paged: '" + s3_prefix_uri +
                             "' does not route to an object-store backend that supports LIST");
  }
  rest->list_objects_paged(bucket, prefix, page_size, sink, max_scanned);
}

std::size_t sirius_scan_manager::s3_list_max_matches(std::string const& s3_uri,
                                                     s3_config_snapshot const* planned)
{
  constexpr std::string_view k_scheme = "s3://";
  if (s3_uri.size() <= k_scheme.size() || s3_uri.compare(0, k_scheme.size(), k_scheme) != 0) {
    throw std::runtime_error("sirius_scan_manager::s3_list_max_matches: malformed URI '" + s3_uri +
                             "'");
  }
  auto rest = rest_ioctx_for_list(s3_uri, planned);
  if (!rest) {
    throw std::runtime_error("sirius_scan_manager::s3_list_max_matches: '" + s3_uri +
                             "' does not route to an object-store backend that supports LIST");
  }
  return rest->list_max_matches();
}

std::shared_ptr<cucascade::io::ioctx> sirius_scan_manager::ioctx_for_path(
  std::string_view path, s3_config_snapshot const* planned, retired_io_ctxs* retired)
{
  // Normalize here so every caller (incl. the scan resolver, which forwards raw
  // ingestible paths) routes `file://` the same way create_datasource does.
  auto file_path = normalize_path(std::string(path));
  if (file_path.starts_with("http://") || file_path.starts_with("https://")) {
    throw std::invalid_argument(
      "[sirius_scan_manager] unsupported URL scheme: raw HTTP(S) paths are not supported; "
      "use s3://bucket/key with an object_store endpoint");
  }
  auto type = _ioctx_registry.lookup_path(file_path);
  if (!type) { return nullptr; }
  return ioctx_for_type(*type, file_path, planned, retired);
}

void sirius_scan_manager::observe_io_context_requests_for_testing(
  std::function<void(std::string_view path)> observer)
{
  auto installed =
    observer ? std::make_shared<std::function<void(std::string_view)> const>(std::move(observer))
             : nullptr;
  std::lock_guard lk{_io_context_request_observer_mtx};
  _io_context_request_observer.swap(installed);
  _has_io_context_request_observer.store(bool(_io_context_request_observer),
                                         std::memory_order_release);
}

std::shared_ptr<cucascade::io::ioctx> sirius_scan_manager::ioctx_for_scan(
  ingestible_table_info const& info, std::string_view path, planned_s3_io_ctxs& planned)
{
  if (info.bound_routes_only) { return ioctx_for_bound_scan(info, path, planned); }
  if (_has_io_context_request_observer.load(std::memory_order_acquire)) {
    std::shared_ptr<std::function<void(std::string_view)> const> observer;
    {
      std::lock_guard lk{_io_context_request_observer_mtx};
      observer = _io_context_request_observer;
    }
    if (observer) { (*observer)(path); }
  }
  auto const config = info.s3_configs.find(std::string(path));
  if (config == info.s3_configs.end()) { return ioctx_for_path(path); }
  // Building the context may drop idle ones of other configurations. Declared before the
  // lock, so they are destroyed after it is released: a context joins its reactors when
  // destroyed, and every scan of this query that needs a planned context waits on this lock.
  retired_io_ctxs retired;
  // One lookup per config and query: a context this query had to build for itself is built
  // once and lives as long as its scans.
  std::lock_guard lk{planned.mtx};
  auto& io_ctx = planned.by_config[config->second.id];
  if (!io_ctx) { io_ctx = ioctx_for_path(path, &config->second, &retired); }
  return io_ctx;
}

std::shared_ptr<cucascade::io::ioctx> sirius_scan_manager::ioctx_for_bound_scan(
  ingestible_table_info const& info, std::string_view path, planned_s3_io_ctxs& planned)
{
  // The last owner can join reactors. Keep it outside the query and builder locks on unwind.
  std::shared_ptr<cucascade::io::ioctx> io_ctx;
  std::string_view endpoint;
  try {
    auto const config = info.s3_configs.find(std::string(path));
    if (config == info.s3_configs.end()) {
      if (!path.starts_with('/')) { throw std::logic_error("a bound remote path has no route"); }
      auto const file_path = normalize_path(std::string(path));
      if (auto const type = _ioctx_registry.lookup_path(file_path)) {
        if (*type != cucascade::io::io_context_type::uring &&
            *type != cucascade::io::io_context_type::cufile) {
          throw std::logic_error("a bound local path requires a local backend");
        }
        io_ctx = ioctx_for_type(*type, file_path);
      }
    } else {
      auto const& entry = config->second.config;
      if (!entry) { throw std::logic_error("a bound route has no configuration"); }
      std::lock_guard lk{planned.mtx};
      if (auto found = planned.by_route.find(entry); found != planned.by_route.end()) {
        io_ctx = found->second;
      } else {
        start_route_ioctx(*entry, io_ctx);
        planned.by_route.emplace(entry, io_ctx);
      }
      endpoint = entry->endpoint;
    }
  } catch (...) {
    if (info.on_io_context_request) {
      try {
        info.on_io_context_request(path, {});
      } catch (...) {
        // An observer cannot replace a failed lookup or start.
      }
    }
    throw;
  }
  if (info.on_io_context_request) { info.on_io_context_request(path, endpoint); }
  return io_ctx;
}

void sirius_scan_manager::start_route_ioctx(cucascade::io::object_store_config const& config,
                                            std::shared_ptr<cucascade::io::ioctx>& io_ctx)
{
  auto const type            = cucascade::io::io_context_type::restful;
  auto const build_and_start = [&] {
    io_ctx = make_ioctx_or_explain(type, &config, /*explain=*/false).io_ctx;
    if (!io_ctx) { throw std::runtime_error("no REST backend serves a bound route"); }
    io_ctx->start();
  };
  try {
    std::lock_guard build_lk{_routed_io_ctxs_build_mtx};
    // Use the CPU mask the reactor reservation was planned from, not a worker's mask.
    if (!_config.startup_cpus.empty()) {
      exec::scoped_startup_affinity affinity(_config.startup_cpus);
      build_and_start();
    } else {
      build_and_start();
    }
    init_cache_for(*io_ctx);
  } catch (...) {
    log::log_noexcept([] {
      SIRIUS_LOG_ERROR("[sirius_scan_manager] REST route failed to start or initialize its cache");
    });
    throw;
  }
}

std::optional<cucascade::io::io_context_type> sirius_scan_manager::planning_io_backend(
  std::string_view path) const
{
  // The registry checker is deliberately the only operation here. In
  // particular, do not call ioctx_for_path(): that starts reactors, allocates
  // cache state, and may construct an authorizer. This method is used by the
  // Iceberg planner before it chooses the eager/deferred Puffin route.
  return _ioctx_registry.lookup_path(normalize_path(std::string(path)));
}

std::shared_ptr<cucascade::io::ioctx> sirius_scan_manager::ioctx_for_type(
  cucascade::io::io_context_type type,
  std::string_view path,
  s3_config_snapshot const* planned,
  retired_io_ctxs* retired_by_caller)
{
  auto const canonical_path = path.empty() ? std::string{} : normalize_path(std::string(path));
  bool const uses_object_store_config = type == cucascade::io::io_context_type::restful;
  bool const uses_planned_config      = uses_object_store_config && planned != nullptr;
  auto const snapshot                 = uses_planned_config ? std::optional{*planned}
                                        : uses_object_store_config && !canonical_path.empty()
                                          ? _s3_configs.resolve(canonical_path)
                                          : std::optional<s3_config_snapshot>{};
  auto const config_id                = snapshot ? snapshot->id : 0;
  auto const cache_key                = routed_ioctx_key{type, config_id};
  // The local default `_io_ctx` already serves uring/cufile; only an off-default
  // backend (e.g. s3:// -> restful) needs a separate, lazily-built context.
  if (_io_ctx && _io_ctx->type() == type && !snapshot) { return _io_ctx; }

  {
    std::lock_guard lk{_routed_io_ctxs_mtx};
    if (auto it = _routed_io_ctxs.find(cache_key); it != _routed_io_ctxs.end()) {
      _routed_io_ctx_last_use[cache_key] = ++_routed_io_ctx_clock;
      return it->second;
    }
  }
  // Idle REST contexts dropped by this call when it builds one. Declared before the build
  // and map locks, so it is destroyed after both on a return and on an exception alike: a
  // context joins its reactors and tears its cache down when it is destroyed. A caller that
  // holds a lock of its own across this call passes its list instead, and destroys them
  // after that lock too.
  retired_io_ctxs retired_here;
  auto& retired = retired_by_caller != nullptr ? *retired_by_caller : retired_here;
  // Build outside the map mutex: make_ioctx/start spawn reactor threads and
  // initialize_cache allocates, so holding _routed_io_ctxs_mtx across them would
  // park every concurrent lookup behind one long critical section. The build
  // mutex serializes builders instead, so two first-touches of the same type
  // never construct twice (a losing ioctx would need drain/stop teardown).
  std::unique_lock build_lk{_routed_io_ctxs_build_mtx};
  // A context is retired when the last path leaves its config. One cached for a planned config
  // that no path maps to any more would never be retired, so the caller owns it instead.
  bool const cached = !uses_planned_config || _s3_configs.contains(config_id);
  if (!uses_planned_config && uses_object_store_config && !canonical_path.empty()) {
    auto latest          = _s3_configs.resolve(canonical_path);
    auto const latest_id = latest ? latest->id : 0;
    if (latest_id != config_id) {
      build_lk.unlock();
      return ioctx_for_type(type, canonical_path, nullptr, &retired);
    }
  }
  {
    std::lock_guard lk{_routed_io_ctxs_mtx};
    if (auto it = _routed_io_ctxs.find(cache_key); it != _routed_io_ctxs.end()) {
      _routed_io_ctx_last_use[cache_key] = ++_routed_io_ctx_clock;
      return it->second;
    }
  }
  // A failed build is remembered per config snapshot. A failure the
  // configuration explains (an unconfigured object store) is final: the same
  // config can only fail the same way, and a newly installed S3 secret changes
  // the key. Any other failure is tried again on every lookup and explained only
  // the first time: cuCascade's factories return null for every exception their
  // construction throws, which includes transient ones (an allocation failure,
  // no spare file descriptor for the reactor's wakeup eventfd), so one such
  // failure must not leave the backend unavailable for the manager's lifetime.
  auto const failed = _failed_io_ctxs.find(cache_key);
  if (failed != _failed_io_ctxs.end() && failed->second) { return nullptr; }
  ioctx_build build;
  // A start or cache-allocation failure is transient, unlike a factory decline: log its cause and
  // rethrow, caching nothing. The partially started context is torn down when it goes out of
  // scope; the next lookup of this key rebuilds it.
  auto const log_start_failure = [type](std::exception const& e) {
    SIRIUS_LOG_ERROR("[sirius_scan_manager] {} backend failed to start or initialize its cache: {}",
                     to_string(type),
                     e.what());
  };
  auto const build_and_start = [&] {
    build = make_ioctx_or_explain(type,
                                  snapshot ? snapshot->config.get() : nullptr,
                                  /*explain=*/failed == _failed_io_ctxs.end());
    if (!build.io_ctx) { return; }
    try {
      build.io_ctx->start();
    } catch (std::exception const& e) {
      log_start_failure(e);
      throw;
    }
  };
  // A REST pool plans its reactor placement from the building thread's mask and its reactors
  // inherit it. First use may come from a pool thread whose mask excludes the CPUs reserved for
  // the reactors (e.g. a deferred Puffin read on a metadata worker), so build from the mask the
  // reservation was planned from.
  if (type == cucascade::io::io_context_type::restful && !_config.startup_cpus.empty()) {
    exec::scoped_startup_affinity affinity(_config.startup_cpus);
    build_and_start();
  } else {
    build_and_start();
  }
  auto& [io_ctx, failure] = build;
  if (!io_ctx) {
    if (cached) { _failed_io_ctxs.insert_or_assign(cache_key, failure.by_configuration); }
    return nullptr;
  }
  _failed_io_ctxs.erase(cache_key);
  try {
    init_cache_for(*io_ctx);
  } catch (std::exception const& e) {
    log_start_failure(e);
    throw;
  }
  if (!cached) { return std::move(io_ctx); }
  std::shared_ptr<cucascade::io::ioctx> kept;
  {
    std::lock_guard lk{_routed_io_ctxs_mtx};
    kept = _routed_io_ctxs.emplace(cache_key, std::move(io_ctx)).first->second;
    _routed_io_ctx_last_use[cache_key] = ++_routed_io_ctx_clock;
    // The contexts grow in number only here.
    if (type == cucascade::io::io_context_type::restful) { detach_idle_rest_contexts(retired); }
  }
  build_lk.unlock();
  return kept;
}

void sirius_scan_manager::detach_idle_rest_contexts(retired_io_ctxs& retired) noexcept
{
  auto const limit = _physical_counters && _physical_counters->track_units &&
                         _physical_counters->idle_rest_context_limit_for_testing
                       ? *_physical_counters->idle_rest_context_limit_for_testing
                       : kMaxIdleRestContexts;
  if (_routed_io_ctxs.size() <= limit) { return; }
  try {
    std::vector<std::pair<std::uint64_t, routed_ioctx_key>> idle;
    for (auto const& [key, io_ctx] : _routed_io_ctxs) {
      if (key.type != cucascade::io::io_context_type::restful || io_ctx.use_count() != 1) {
        continue;
      }
      auto const used = _routed_io_ctx_last_use.find(key);
      idle.emplace_back(used == _routed_io_ctx_last_use.end() ? 0 : used->second, key);
    }
    if (idle.size() <= limit) { return; }
    std::ranges::sort(idle, {}, [](auto const& entry) { return entry.first; });
    idle.resize(idle.size() - limit);
    // The last allocation. Once it succeeds every context to move has a place in the caller's
    // list, so moving them there cannot fail half way and leave one to be destroyed under a
    // lock.
    retired.reserve(retired.size() + idle.size());
    for (auto const& [last_use, key] : idle) {
      auto const it = _routed_io_ctxs.find(key);
      retired.push_back(std::move(it->second));
      _routed_io_ctxs.erase(it);
      _routed_io_ctx_last_use.erase(key);
    }
    SIRIUS_LOG_DEBUG("[sirius_scan_manager] dropped {} idle REST context(s)", idle.size());
  } catch (...) {
    // Out of memory. If it was while listing the idle contexts, none has left the map: the
    // reserve is the last step before the first one moves, and they stay cached until the
    // next call. If it was the log line, they are all in the caller's list already.
  }
}

void sirius_scan_manager::release_idle_rest_contexts() noexcept
{
  retired_io_ctxs retired;
  std::lock_guard lk{_routed_io_ctxs_mtx};
  detach_idle_rest_contexts(retired);
}

void sirius_scan_manager::idle_rest_context_sweeper::sweep() noexcept
{
  // Shared, so that sweeps do not wait for each other; the manager's destructor takes it
  // exclusively and so waits for every sweep that has started.
  std::shared_lock lk{_mtx};
  if (_manager != nullptr) { _manager->release_idle_rest_contexts(); }
}

void sirius_scan_manager::idle_rest_context_sweeper::detach() noexcept
{
  std::unique_lock lk{_mtx};
  _manager = nullptr;
}

std::size_t sirius_scan_manager::rest_context_count() const
{
  std::lock_guard lk{_routed_io_ctxs_mtx};
  return static_cast<std::size_t>(std::ranges::count_if(_routed_io_ctxs, [](auto const& entry) {
    return entry.first.type == cucascade::io::io_context_type::restful;
  }));
}

sirius_scan_manager::ioctx_failure sirius_scan_manager::explain_ioctx_failure(
  cucascade::io::io_context_type type, cucascade::io::object_store_config const* scoped) const
{
  switch (type) {
    case cucascade::io::io_context_type::restful: {
      // cuCascade's REST factory declines when any of these is empty.
      auto const& store = scoped != nullptr ? *scoped : _config.object_store;
      std::string empty;
      auto const note = [&empty](bool is_empty, std::string_view name) {
        if (!is_empty) { return; }
        if (!empty.empty()) { empty += ", "; }
        empty += name;
      };
      note(store.endpoint.empty(), "endpoint");
      note(store.region.empty(), "region");
      note(store.access_key.empty(), "access_key");
      note(store.secret_key.empty(), "secret_key");
      if (!empty.empty()) {
        return {.cause = "object store not configured (empty object_store fields: " + empty +
                         "); REST backend disabled",
                .by_configuration = true};
      }
      return {.cause            = "REST backend could not be constructed (check rest.* settings)",
              .by_configuration = false};
    }
    case cucascade::io::io_context_type::uring:
      // The uring factory stages through the first HOST-tier space's pinned resource.
      if (_reservation_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).empty()) {
        return {.cause = "no HOST-tier memory space for pinned staging", .by_configuration = false};
      }
      return {.cause = "invalid uring configuration (check uring.n_max_concurrent_scans)",
              .by_configuration = false};
    case cucascade::io::io_context_type::cufile:
      return {.cause =
                "cuFile reader could not be constructed (requires cuCascade built with "
                "CUCASCADE_HAS_CUFILE; check cufile.devices, cufile.lanes and "
                "cufile.lane_bytes). It requires libcufile with an openable driver and a "
                "usable io_uring",
              .by_configuration = false};
    case cucascade::io::io_context_type::s3rdma: break;
  }
  return {.cause = "the io registry has no factory for this backend", .by_configuration = false};
}

sirius_scan_manager::ioctx_build sirius_scan_manager::make_ioctx_or_explain(
  cucascade::io::io_context_type type,
  cucascade::io::object_store_config const* scoped,
  bool explain)
{
  std::shared_ptr<cucascade::io::ioctx> io_ctx;
  if (scoped == nullptr) {
    io_ctx = _ioctx_registry.make_ioctx(type);
  } else {
    // The shared registry holds only the default config. A path-scoped S3 config
    // builds through a throwaway registry; its constructor only registers the
    // backend factories, which capture the reservation manager, not the registry.
    auto backend_config         = _config;
    backend_config.object_store = *scoped;
    io_ctx = cucascade::io::io_context_registry{backend_config.to_io_config(), _reservation_manager}
               .make_ioctx(type);
  }
  if (io_ctx) { return {.io_ctx = std::move(io_ctx), .failure = {}}; }
  auto failure = explain_ioctx_failure(type, scoped);
  if (!explain) {
    // Explained on an earlier attempt with this configuration.
  } else if (failure.by_configuration) {
    SIRIUS_LOG_WARN(
      "[sirius_scan_manager] {} backend unavailable: {}", to_string(type), failure.cause);
  } else {
    SIRIUS_LOG_ERROR(
      "[sirius_scan_manager] {} backend unavailable: {}", to_string(type), failure.cause);
  }
  return {.io_ctx = nullptr, .failure = std::move(failure)};
}

bool sirius_scan_manager::init_cache_for(cucascade::io::ioctx& io_ctx)
{
  if (!_config.cache.use_fs_cache() || !io_ctx.can_use_fs_cache()) { return false; }
  io_ctx.initialize_cache(_reservation_manager, _config.cache, _topology_index);
  warn_if_cache_not_built(io_ctx);
  return true;
}

std::shared_ptr<cucascade::io::rest::rest_ioctx> sirius_scan_manager::rest_ioctx_for_list(
  std::string_view path, s3_config_snapshot const* planned)
{
  auto io_ctx = ioctx_for_type(cucascade::io::io_context_type::restful, path, planned);
  return std::dynamic_pointer_cast<cucascade::io::rest::rest_ioctx>(io_ctx);
}

std::optional<sirius_scan_manager::s3_config_snapshot> sirius_scan_manager::install_s3_config(
  std::string_view path, cucascade::io::object_store_config config)
{
  auto scope = normalize_path(std::string(path));
  std::vector<std::shared_ptr<cucascade::io::ioctx>> retired;
  std::lock_guard build_lk{_routed_io_ctxs_build_mtx};
  auto superseded_id = _s3_configs.install(scope, std::move(config));
  auto installed     = _s3_configs.resolve(scope);
  if (!superseded_id) { return installed; }
  std::lock_guard ctx_lk{_routed_io_ctxs_mtx};
  routed_ioctx_key const key{cucascade::io::io_context_type::restful, *superseded_id};
  _failed_io_ctxs.erase(key);
  auto it = _routed_io_ctxs.find(key);
  if (it != _routed_io_ctxs.end()) {
    retired.push_back(std::move(it->second));
    _routed_io_ctxs.erase(it);
    _routed_io_ctx_last_use.erase(key);
  }
  return installed;
}

void sirius_scan_manager::query_scan_manager_state::drain() noexcept
{
  // The engine retires scans while their operators are alive. Window cleanup and state
  // destruction repeat this barrier after a prepared statement may have released its plan.
  // Keep providers alive for batch disposal, but never revisit the borrowed operators.
  {
    std::lock_guard execution_lock(execution_mutex);
    if (drained) return;
    if (!draining) {
      draining = true;  // Close start admission, not the completed-retirement barrier.
      if (coordinator) coordinator->request_stop(stop_reason::normal_eos);
      if (completion && completion->injections)
        completion->release_footer_for_testing(completion->injections->hold_footer_index);
      // Prefetch workers do not enter provider code. Stop them before retiring
      // the coordinator; only this first caller owns their stop/join and reset.
      if (prefetcher) {
        prefetcher->stop();
        if (physical_counters)
          physical_counters->prefetcher_conversions(query_token, prefetcher->batches_prefetched());
        prefetcher.reset();
      }
    }
  }
  // All callers may enter this barrier. An external caller waits while Q pumps
  // accepted work and close controls; it must not hold a lock Q needs to retire.
  if (coordinator) coordinator->drain();

  // Provider close has finished. Serialize the remaining resource teardown once,
  // and only mark drained after every caller can safely observe physical retirement.
  std::lock_guard execution_lock(execution_mutex);
  if (drained) return;
  if (coordinator && physical_counters && physical_counters->track_units) {
    try {
      auto stats = coordinator->snapshot();
      physical_counters->preparation_finished(query_token,
                                              {.execute_owner         = completion->execution_owner,
                                               .preparation_owner     = stats.owner,
                                               .preparation_runner    = stats.runner,
                                               .preparation_publisher = stats.publisher,
                                               .preparation_runs      = stats.runs,
                                               .partial_emissions     = stats.partial_emissions,
                                               .max_residence         = stats.max_residence});
    } catch (...) {  // Snapshot observation must not interrupt retirement.
    }
  }
  if (!dispatcher) {
    drained = true;
    return;
  }
  dispatcher->request_stop();
  dispatcher->wait_for_all();
  if (metadata_processor) metadata_processor->close_all_slots();
  // Stop explicitly rather than relying on the destructor: the coalescer's
  // slots and in-flight splits may still own shared_ptr copies.
  if (readahead) { readahead->stop(); }
  readahead.reset();
  if (ledger) ledger->close();
  for (auto const& entry : scans)
    entry.op->get_ingestible().stop_preparation();
  ledger.reset();
  drained = true;
}

std::shared_ptr<sirius_scan_manager::query_scan_manager_state> sirius_scan_manager::get_query_state(
  sirius::query_id_t query_id) const
{
  std::lock_guard lk{_query_states_mutex};
  auto it = _query_states.find(query_id);
  return it == _query_states.end() ? nullptr : it->second;
}

void sirius_scan_manager::quiesce(sirius::query_id_t query_id)
{
  if (auto state = get_query_state(query_id)) { state->drain(); }
}

void sirius_scan_manager::finish_preparation(sirius::query_id_t query_id) noexcept
{
  if (auto state = get_query_state(query_id)) {
    for (auto const& entry : state->scans) {
      entry.op->get_ingestible().finish_preparation();
    }
  }
}

void sirius_scan_manager::reset(sirius::query_id_t query_id)
{
  drain_query(query_id);
  release_checkpoint_keys(query_id);
  // The query's private routes can retire in drain_query. Sweep idle SQL contexts only
  // after releasing the keys: dropping the last owner joins the context's reactors.
  release_idle_rest_contexts();
}

void sirius_scan_manager::drain_query(sirius::query_id_t query_id)
{
  auto state = get_query_state(query_id);
  if (!state) return;
  // Keep the state discoverable while an external caller waits for Q-owned
  // work/close. Q may still need to resolve this id in its wait or retirement path.
  // Neither the registry lock nor a once-only cleanup lock covers this barrier.
  state->drain();
  {
    std::lock_guard lk{_query_states_mutex};
    auto it = _query_states.find(query_id);
    if (it != _query_states.end() && it->second == state) _query_states.erase(it);
  }
  // Destruction stays outside the registry lock, after coordinator and dispatcher
  // retirement. Concurrent callers retain their own references through the same barrier.
}

void sirius_scan_manager::reset_all()
{
  std::vector<sirius::query_id_t> query_ids;
  {
    std::lock_guard lk{_query_states_mutex};
    query_ids.reserve(_query_states.size());
    for (auto const& [query_id, state] : _query_states) {
      query_ids.push_back(query_id);
    }
  }
  {
    std::lock_guard lk{_checkpoint_locks_mutex};
    for (auto const& [query_id, keys] : _checkpoint_locks) {
      query_ids.push_back(query_id);
    }
  }
  for (auto const query_id : query_ids) {
    reset(query_id);
  }
}

std::size_t sirius_scan_manager::num_active_queries() const noexcept
{
  std::lock_guard lk{_query_states_mutex};
  return std::ranges::count_if(_query_states,
                               [](auto const& entry) { return !entry.second->scans.empty(); });
}

bool sirius_scan_manager::has_readahead_for_testing() const noexcept
{
  std::lock_guard lk{_query_states_mutex};
  return std::ranges::any_of(_query_states,
                             [](auto const& entry) { return entry.second->readahead != nullptr; });
}

void sirius_scan_manager::reset_caches()
{
  // A tier='parquet' pin is nothing but these retained datasources and the
  // chunks they hold in the cache we are about to destroy, and the teardown
  // reclaims those chunks whether or not a handle still points at them.  So
  // drop them here, while the cache is still alive: the handles die against a
  // live cache and the registry stops claiming a residency that is gone.
  if (!_pinned_parquet_sources.empty()) {
    std::string names;
    for (auto const& pin : _pinned_parquet_sources) {
      if (!names.empty()) { names += ", "; }
      names += pin.first;
    }
    SIRIUS_LOG_WARN(
      "[sirius_scan_manager] resetting the caches drops {} parquet-tier pin(s) ({}); their "
      "chunks go with the cache, so re-pin after the reset",
      _pinned_parquet_sources.size(),
      names);
    _pinned_parquet_sources.clear();
    // Those datasources may have been the last readers of their REST contexts.
    release_idle_rest_contexts();
  }

  // Rebuild one context's cache.  shutdown_cache drains the evictor and every
  // in-flight IO before releasing the chunks, so by the time it returns nothing
  // is left pointing into what we are about to replace.
  auto refresh = [this](cucascade::io::ioctx& io_ctx) {
    bool const had_cache = io_ctx.cache() != nullptr;
    io_ctx.shutdown_cache();
    // The same wiring the constructor uses, so a context that was never given a
    // cache is not given one here either.  Nothing to rebuild is only worth a
    // word when there WAS a cache: a configuration that never had one is not a
    // surprise worth logging on every call.
    if (!init_cache_for(io_ctx) && had_cache) {
      SIRIUS_LOG_INFO(
        "[sirius_scan_manager] dropped the prefetching cache for backend {}; the "
        "configuration does not support caching, so none was rebuilt",
        to_string(io_ctx.type()));
    }
  };

  if (_io_ctx) {
    if (_io_ctx->cache()) {
      // The last account of what this cache did, on the way out -- the counters
      // go with it, so this is the final moment they mean anything.
      SIRIUS_LOG_INFO("[sirius_scan_manager] cache summary before reset: {}",
                      _io_ctx->cache()->summary());
    }
    if (_reset_fault) {
      _io_ctx->shutdown_cache();
      std::rethrow_exception(std::exchange(_reset_fault, nullptr));
    }
    refresh(*_io_ctx);
  }

  // Held across the rebuild rather than over a copy of the map: a routed
  // context built while we are half-way through would come up with a cache of
  // its own and then be handed one again here.  The build path takes
  // _routed_io_ctxs_build_mtx too, so a concurrent first-touch waits rather
  // than racing.
  std::lock_guard build_lk{_routed_io_ctxs_build_mtx};
  std::lock_guard lk{_routed_io_ctxs_mtx};
  for (auto& [key, io_ctx] : _routed_io_ctxs) {
    if (io_ctx) { refresh(*io_ctx); }
  }
}

void sirius_scan_manager::acquire_checkpoint_key(sirius::query_id_t query_id,
                                                 duckdb::AttachedDatabase& database)
{
  auto key = duckdb::DuckTransactionManager::Get(database).SharedCheckpointLock();
  std::lock_guard lk{_checkpoint_locks_mutex};
  _checkpoint_locks[query_id].push_back(
    checkpoint_lock_entry{&database, std::move(key), sirius::value_of(query_id)});
}

void sirius_scan_manager::release_checkpoint_keys(sirius::query_id_t query_id)
{
  std::vector<checkpoint_lock_entry> keys;
  {
    std::lock_guard lk{_checkpoint_locks_mutex};
    auto it = _checkpoint_locks.find(query_id);
    if (it == _checkpoint_locks.end()) { return; }
    keys = std::move(it->second);
    _checkpoint_locks.erase(it);
  }
}

bool sirius_scan_manager::holds_checkpoint_key(
  duckdb::AttachedDatabase const& database) const noexcept
{
  std::lock_guard lk{_checkpoint_locks_mutex};
  for (auto const& [query_id, keys] : _checkpoint_locks) {
    if (std::any_of(keys.begin(), keys.end(), [&](auto const& entry) {
          return entry.database == &database;
        })) {
      return true;
    }
  }
  return false;
}

bool sirius_scan_manager::holds_checkpoint_key(
  sirius::query_id_t query_id, duckdb::AttachedDatabase const& database) const noexcept
{
  std::lock_guard lk{_checkpoint_locks_mutex};
  auto const it = _checkpoint_locks.find(query_id);
  return it != _checkpoint_locks.end() &&
         std::any_of(it->second.begin(), it->second.end(), [&](auto const& entry) {
           return entry.database == &database;
         });
}

std::size_t sirius_scan_manager::checkpoint_key_count(sirius::query_id_t query_id) const noexcept
{
  std::lock_guard lk{_checkpoint_locks_mutex};
  auto it = _checkpoint_locks.find(query_id);
  return it == _checkpoint_locks.end() ? 0 : it->second.size();
}

std::size_t sirius_scan_manager::checkpoint_key_count() const noexcept
{
  std::lock_guard lk{_checkpoint_locks_mutex};
  std::size_t count = 0;
  for (auto const& [query_id, keys] : _checkpoint_locks) {
    count += keys.size();
  }
  return count;
}

bool sirius_scan_manager::holds_any_checkpoint_key() const noexcept
{
  return checkpoint_key_count() != 0;
}

void sirius_scan_manager::start() {}

void sirius_scan_manager::stop_workers()
{
  // Runtime admission must be closed before taking this snapshot. Retain providers while the
  // caller checks GPU completion; host worker retirement alone is insufficient.
  std::vector<std::shared_ptr<query_scan_manager_state>> states;
  {
    std::lock_guard lock(_query_states_mutex);
    for (auto const& [id, state] : _query_states)
      states.push_back(state);
  }
  for (auto const& state : states)
    state->drain();
  _coordinators.stop();
  _native_readers.stop();
  _thread_pool.stop();
  // Before any ioctx is released: the sampler polls the uring ioctx's reactors.
  if (_uring_gauges_sampler) { _uring_gauges_sampler->stop(); }
}

void sirius_scan_manager::stop()
{
  stop_workers();
  reset_all();
}

namespace {

// Gather positions into @p cached_ids for each requested primary (storage) index, in the
// given order. Empty when any requested column is absent — i.e. the cache is not a superset.
std::vector<std::size_t> gather_by_primary_index(
  duckdb::vector<duckdb::ColumnIndex> const& cached_ids,
  std::vector<std::size_t> const& requested_primary_indices)
{
  std::unordered_map<std::uint64_t, std::size_t> pos;
  pos.reserve(cached_ids.size());
  for (std::size_t i = 0; i < cached_ids.size(); ++i) {
    pos.emplace(cached_ids[i].GetPrimaryIndex(), i);
  }
  std::vector<std::size_t> projection;
  projection.reserve(requested_primary_indices.size());
  for (auto const primary_idx : requested_primary_indices) {
    auto it = pos.find(primary_idx);
    if (it == pos.end()) { return {}; }  // cache lacks a requested column
    projection.push_back(it->second);
  }
  return projection;
}

// Gather projection that lets a cache holding @p cached_ids (by primary/storage
// index) serve a scan requesting @p requested_ids: for each requested column,
// its position within @p cached_ids, in the requested order. Empty when any
// requested column is absent — i.e. the cache is not a column superset.
std::vector<std::size_t> column_superset_projection(
  duckdb::vector<duckdb::ColumnIndex> const& cached_ids,
  duckdb::vector<duckdb::ColumnIndex> const& requested_ids)
{
  std::vector<std::size_t> requested_primary_indices;
  requested_primary_indices.reserve(requested_ids.size());
  for (auto const& c : requested_ids) {
    requested_primary_indices.push_back(c.GetPrimaryIndex());
  }
  return gather_by_primary_index(cached_ids, requested_primary_indices);
}

// column_ids-aligned names: for each column_ids[i], the full-schema name at its
// primary (storage) index — the keys data_batches_by_column / the gather use.
std::vector<std::string> aligned_column_names(duckdb::vector<std::string> const& full_names,
                                              duckdb::vector<duckdb::ColumnIndex> const& column_ids)
{
  std::vector<std::string> out;
  out.reserve(column_ids.size());
  for (auto const& c : column_ids) {
    auto const p = static_cast<std::size_t>(c.GetPrimaryIndex());
    out.push_back(p < full_names.size() ? full_names[p] : std::string{});
  }
  return out;
}

}  // namespace

cache_entry_info cache_entry_info::from(const op::scan::ingestible_table_info& info)
{
  cache_entry_info ci;
  if (auto const* p = dynamic_cast<op::scan::parquet_ingestible_table_info const*>(&info)) {
    // Cache identity is spelling-independent, so canonicalize here — at the
    // identity boundary — rather than in the bind info, whose resolved_file_paths
    // stay as bound so Hive partition parsing sees the original (un-symlink-
    // resolved) path.
    ci.resolved_file_paths = p->resolved_file_paths;
    op::scan::canonicalize_scan_file_paths(ci.resolved_file_paths);
    ci.column_ids = p->column_ids;
    ci.names      = aligned_column_names(p->names, p->column_ids);
  } else if (auto const* d =
               dynamic_cast<op::scan::duckdb_native_ingestible_table_info const*>(&info)) {
    ci.catalog_name   = d->catalog_name;
    ci.schema_name    = d->schema_name;
    ci.table_name     = d->table_name;
    ci.table_identity = d->table_identity;
    ci.column_ids     = d->column_ids;
    ci.names          = aligned_column_names(d->names, d->column_ids);
  }
  return ci;
}

std::vector<std::size_t> cache_entry_info::can_serve_with_columns(
  const op::scan::ingestible_table_info& other) const
{
  // A parquet pin serves a parquet scan over the same file set; a duckdb pin
  // serves a duckdb scan over the same catalog.schema.table. A cache of one format
  // never serves a scan of the other — the identity check below falls through (a
  // duckdb cache has empty resolved_file_paths; a parquet cache has an empty table_name).
  // The adapter owns visibility semantics.  A source with deletes, overlays,
  // or other row-level state absent from the pinned entry vetoes reuse here.
  if (!other.allows_cached_rows()) return {};
  if (auto const* p = dynamic_cast<op::scan::parquet_ingestible_table_info const*>(&other)) {
    // Cached parquet batches have no per-row file provenance.
    if (p->has_requested_user_virtual_columns()) { return {}; }
    if (!matches_parquet_files(p->resolved_file_paths)) { return {}; }
    // A pin holds every row group of its files. A distributed worker's byte range of a file owns
    // only some of them, and the other workers read the rest.
    for (std::size_t i = 0; i < p->resolved_file_paths.size(); ++i) {
      if (!p->covers_whole_file(i)) { return {}; }
    }
    return column_projection_for(p->column_ids, p->names);
  }
  if (auto const* d = dynamic_cast<op::scan::duckdb_native_ingestible_table_info const*>(&other)) {
    if (!matches_duckdb_table(d->catalog_name, d->schema_name, d->table_name, d->table_identity)) {
      return {};
    }
    return column_projection_for(d->column_ids);
  }
  return {};
}

bool cache_entry_info::matches_duckdb_table_name(std::string_view catalog,
                                                 std::string_view schema,
                                                 std::string_view table) const
{
  // Same duckdb table by qualified name (catalog.schema.table), derived on both
  // pin and query sides from the resolved DuckTableEntry — so the stored casing is
  // the table's canonical (case-preserved) name on both sides and a byte-exact
  // compare is correct. (If a future site ever populates these from parsed input
  // rather than the resolved entry, switch to a case-insensitive compare.)
  // A parquet cache has an empty table_name, so it never matches a duckdb scan.
  if (table_name.empty()) { return false; }
  return catalog_name == catalog && schema_name == schema && table_name == table;
}

bool cache_entry_info::matches_duckdb_table(std::string_view catalog,
                                            std::string_view schema,
                                            std::string_view table,
                                            sirius::duckdb_table_identity const& identity) const
{
  return matches_duckdb_table_name(catalog, schema, table) && table_identity.matches(identity);
}

bool cache_entry_info::same_source_as(const cache_entry_info& other) const
{
  // A DuckDB entry never matches a parquet entry.
  if (!table_name.empty() || !other.table_name.empty()) {
    return matches_duckdb_table(
      other.catalog_name, other.schema_name, other.table_name, other.table_identity);
  }
  // Reuse the canonical parquet identity matcher. Empty file sets do not match.
  return matches_parquet_files(other.resolved_file_paths);
}

bool cache_entry_info::matches_parquet_files(std::span<std::string const> files) const
{
  if (files.empty() || resolved_file_paths.empty()) { return false; }
  if (files.size() != resolved_file_paths.size()) { return false; }
  // `this` is a stored entry (already canonical via cache_entry_info::from);
  // `files` arrives from a fresh bind whose paths are still as-bound, so
  // canonicalize the comparison copy to match. Every parquet identity check —
  // the serve-time cache-hit match and the plan-time residency-gate probe —
  // routes through here, so both see the same identity.
  auto these_files = resolved_file_paths;
  std::vector<std::string> those_files{files.begin(), files.end()};
  op::scan::canonicalize_scan_file_paths(those_files);
  std::ranges::sort(these_files);
  std::ranges::sort(those_files);
  return these_files == those_files;
}

std::vector<std::size_t> cache_entry_info::column_projection_for(
  duckdb::vector<duckdb::ColumnIndex> const& requested_ids) const
{
  for (auto const& c : requested_ids) {
    // rowid/virtual/empty/field-identifier columns are never cached; a
    // request for one is a miss. (GetPrimaryIndex on such an index is a
    // sentinel — or a throw for field identifiers — not a real column.)
    if (!c.HasPrimaryIndex() || c.IsRowIdColumn() || c.IsVirtualColumn() || c.IsEmptyColumn()) {
      return {};
    }
  }
  return column_superset_projection(column_ids, requested_ids);
}

std::vector<std::size_t> cache_entry_info::column_projection_for(
  duckdb::vector<duckdb::ColumnIndex> const& requested_ids,
  duckdb::vector<std::string> const& scan_names) const
{
  auto projection = column_projection_for(requested_ids);
  // An empty projection is already a miss, and may hold an id that has no position to name.
  if (projection.empty() || !table_name.empty()) { return projection; }
  // A column without a recorded name, on either side, has the empty name.
  auto const requested_names = aligned_column_names(scan_names, requested_ids);
  for (std::size_t i = 0; i < projection.size(); ++i) {
    auto const pinned =
      projection[i] < names.size() ? std::string_view{names[projection[i]]} : std::string_view{};
    if (pinned != requested_names[i]) { return {}; }
  }
  return projection;
}

namespace {
void validate_declared_unique_columns(cache_entry_info const& info,
                                      pinned_entry_metadata const& metadata)
{
  if (metadata.declared_unique_columns.empty()) { return; }
  if (!info.table_name.empty() || info.resolved_file_paths.empty()) {
    throw std::invalid_argument("pin declarations require a materialized Parquet source");
  }
  for (auto const& name : metadata.declared_unique_columns) {
    if (std::find(info.names.begin(), info.names.end(), name) == info.names.end()) {
      throw std::invalid_argument("pin declaration names an uncached column: " + name);
    }
  }
}

void apply_pin_metadata(pinned_entry& entry,
                        pinned_entry_metadata metadata,
                        std::span<const std::string> stored_columns)
{
  auto& declared = entry.declared_unique_columns;
  declared.insert(declared.end(),
                  metadata.declared_unique_columns.begin(),
                  metadata.declared_unique_columns.end());
  std::sort(declared.begin(), declared.end());
  declared.erase(std::unique(declared.begin(), declared.end()), declared.end());
  if (metadata.mvcc) {
    entry.mvcc = std::make_unique<duckdb_mvcc_metadata>(std::move(*metadata.mvcc));
    entry.mvcc_mask_cache.reset();
  }
  if (metadata.proven_unique_columns.empty()) return;
  entry.proven_unique_columns.resize(entry.cache_info.names.size(), false);
  for (auto const& name : metadata.proven_unique_columns) {
    if (std::find(stored_columns.begin(), stored_columns.end(), name) == stored_columns.end())
      continue;
    auto it = std::find(entry.cache_info.names.begin(), entry.cache_info.names.end(), name);
    if (it != entry.cache_info.names.end())
      entry.proven_unique_columns[it - entry.cache_info.names.begin()] = true;
  }
}
}  // namespace

std::vector<std::string> sirius_scan_manager::insert_pinned_entry(
  const std::string& name,
  cache_entry_info cache_info,
  std::vector<std::unique_ptr<cudf::table>> data_tables,
  std::vector<cucascade::memory::memory_space*> chunk_memory_spaces,
  duckdb::vector<duckdb::LogicalType> column_types,
  std::vector<std::vector<duckdb::unique_ptr<duckdb::BaseStatistics>>> chunk_stats,
  sirius::pinned_column_storage_matrix column_storage,
  pinned_entry_metadata metadata)
{
  pin_registry_mutation_scope const registry_mutation{*this};
  validate_declared_unique_columns(cache_info, metadata);
  // chunk_memory_spaces is parallel to data_tables — the caller
  // (PinTableFunction) emits one memory_space* per coalesced batch, and
  // there is exactly one
  // cudf::table per chunk in data_tables. Reject any misalignment loudly
  // rather than silently aliasing chunks to the wrong GPU.
  if (chunk_memory_spaces.size() != data_tables.size()) {
    throw std::invalid_argument(
      "[sirius_scan_manager::insert_pinned_entry] chunk_memory_spaces.size() (" +
      std::to_string(chunk_memory_spaces.size()) + ") must equal data_tables.size() (" +
      std::to_string(data_tables.size()) + ")");
  }

  // Compute the total row count of the incoming tables before releasing them
  // (release() empties the table; num_rows() would then return 0).
  std::size_t new_num_rows = 0;
  for (auto const& table : data_tables) {
    if (table) { new_num_rows += static_cast<std::size_t>(table->num_rows()); }
  }

  // Column names (aligned with the cached column_ids) key data_batches_by_column.
  // Copied out before cache_info is moved into the entry below.
  std::vector<std::string> column_names = cache_info.column_names();

  // column_ids and names within cache_info are built aligned 1:1 by
  // cache_entry_info::from; the merge path below indexes column_ids by the same
  // position as the column names, so reject any misalignment loudly rather than
  // risk an out-of-bounds access.
  if (cache_info.column_ids.size() != column_names.size()) {
    throw std::invalid_argument(
      "[sirius_scan_manager::insert_pinned_entry] cache_info.column_ids.size() (" +
      std::to_string(cache_info.column_ids.size()) + ") must equal column_names size (" +
      std::to_string(column_names.size()) + ")");
  }

  // The recorded storage metadata must cover the tables about to be stored, and a recorded
  // carrier that contradicts a stored type is a recorder bug that throws before anything is
  // cached.
  constexpr std::string_view kInsertContext = "[sirius_scan_manager::insert_pinned_entry]";
  validate_recorded_column_storage(
    column_storage,
    data_tables.size(),
    column_names.size(),
    kInsertContext,
    [&data_tables](std::size_t chunk, std::size_t column) -> std::optional<cudf::data_type> {
      if (!data_tables[chunk]) { return std::nullopt; }
      auto const& table = *data_tables[chunk];
      if (column >= static_cast<std::size_t>(table.num_columns())) { return std::nullopt; }
      return table.get_column(static_cast<cudf::size_type>(column)).type();
    });

  // Normalize the optional zone-map capture.
  bool const stats_supplied = !column_types.empty() && !chunk_stats.empty();
  auto pin_zone_maps        = pinned_zone_maps::from_capture(std::move(column_types),
                                                      std::move(chunk_stats),
                                                      cache_info.column_ids.size(),
                                                      data_tables.size());
  if (stats_supplied && !pin_zone_maps.has_stats()) {
    SIRIUS_LOG_WARN(
      "[sirius_scan_manager::insert_pinned_entry] zone-map capture failure; pinning '{}' without "
      "statistics",
      name);
  }

  std::lock_guard pin_lk{_pinned_entries_mutex};

  auto existing_it = _pinned_entries.find(name);
  if (existing_it != _pinned_entries.end()) {
    // Merge only pins for the same source and row coverage. Device-chunked GPU
    // entries must be replaced when an automatic re-pin falls back to raw storage.
    // Shape checks alone cannot distinguish equally sized tables.
    if (existing_it->second->cache_info.same_source_as(cache_info) &&
        existing_it->second->num_rows == new_num_rows &&
        existing_it->second->device_chunks.empty()) {
      // SQL re-pin holds exclusive maintenance. Preserve the direct API's existing
      // refusal while readers borrow this generation; online replacement is not enabled.
      if (existing_it->second.use_count() > 1) {
        throw std::runtime_error(
          "[sirius_scan_manager::insert_pinned_entry] cannot re-pin '" + name +
          "': a query is currently reading the pinned entry. Retry once it completes, or UNPIN "
          "and pin again (an unpin is safe mid-query).");
      }
      auto const& previous = *existing_it->second;
      // This merge extends column-major GPU storage only. Chunk-count checks cannot
      // distinguish empty host/device-chunked entries; those still carry memory_space.
      if (previous.tier != cucascade::memory::Tier::GPU || previous.memory_space != nullptr ||
          !previous.host_chunks.empty() || !previous.device_chunks.empty()) {
        throw std::runtime_error(
          "[sirius_scan_manager::insert_pinned_entry] cannot merge '" + name +
          "': existing pin does not use column-major GPU storage. UNPIN and pin again to "
          "change storage format.");
      }
      // A merge is only valid when the new pin reproduces the existing batch
      // boundaries and placement. The round-robin counter restarts at chunk 0
      // per pin_table call, and chunks at index i across all columns share a
      // memory_space because they came from the same coalesced batch. Batch
      // boundaries depend on the projected column set, so a re-pin can slice
      // the same files differently. Reject any mismatch loudly rather than
      // silently aliasing.
      // Build privately: validation/allocation failure leaves the published generation intact.
      pinned_entry entry;
      // The source is unchanged. Preserve its evidence; revalidate the merged layout below.
      entry.identity_evidence       = previous.identity_evidence;
      entry.cache_info              = previous.cache_info;
      entry.data_batches_by_column  = previous.data_batches_by_column;
      entry.chunk_memory_spaces     = previous.chunk_memory_spaces;
      entry.column_storage          = previous.column_storage;
      entry.num_rows                = previous.num_rows;
      entry.zone_maps               = previous.zone_maps.clone();
      entry.proven_unique_columns   = previous.proven_unique_columns;
      entry.declared_unique_columns = previous.declared_unique_columns;
      if (!metadata.mvcc && previous.mvcc) {
        entry.mvcc = std::make_unique<duckdb_mvcc_metadata>(*previous.mvcc);
      }
      if (entry.chunk_memory_spaces.size() != chunk_memory_spaces.size()) {
        throw std::runtime_error(
          "[sirius_scan_manager::insert_pinned_entry] merge mismatch — "
          "existing.chunk_memory_spaces.size() (" +
          std::to_string(entry.chunk_memory_spaces.size()) +
          ") != new chunk_memory_spaces.size() (" + std::to_string(chunk_memory_spaces.size()) +
          ")");
      }
      for (std::size_t i = 0; i < chunk_memory_spaces.size(); ++i) {
        if (entry.chunk_memory_spaces[i] != chunk_memory_spaces[i]) {
          throw std::runtime_error(
            "[sirius_scan_manager::insert_pinned_entry] merge mismatch — "
            "chunk_memory_spaces[" +
            std::to_string(i) + "] differs between existing and new entry");
        }
      }
      // Per-chunk ROW counts must match too: the byte-budget coalescer can slice
      // the same table at different row-group boundaries for a different column
      // set (varchar byte budgets are data-dependent), which still yields equal
      // chunk counts and — because round-robin placement is a function of chunk
      // index alone — identical memory_spaces. Merging such chunks would corrupt
      // the entry positionally (columns disagreeing on chunk boundaries) and
      // silently invalidate the per-chunk MVCC row-count map a duckdb pin stamps
      // in its publication metadata. Reject loudly instead.
      if (!entry.data_batches_by_column.empty()) {
        auto const& existing_chunks = entry.data_batches_by_column.begin()->second;
        if (existing_chunks.size() != data_tables.size()) {
          throw std::runtime_error(
            "[sirius_scan_manager::insert_pinned_entry] merge mismatch — existing entry has " +
            std::to_string(existing_chunks.size()) + " chunks but the new materialization has " +
            std::to_string(data_tables.size()));
        }
        for (std::size_t i = 0; i < data_tables.size(); ++i) {
          if (!data_tables[i]) { continue; }
          if (existing_chunks[i]->size() != data_tables[i]->num_rows()) {
            throw std::runtime_error(
              "[sirius_scan_manager::insert_pinned_entry] merge mismatch — chunk " +
              std::to_string(i) + " has " + std::to_string(existing_chunks[i]->size()) +
              " rows in the existing entry but " + std::to_string(data_tables[i]->num_rows()) +
              " in the new materialization (same total, different chunk boundaries)");
          }
        }
      }
      // Only now that the merge is known to be legal: the append below grows the existing
      // matrix row by row alongside cache_info, so an existing matrix that does not already
      // cover every chunk and column would desynchronize the two silently. Checked after the
      // guards above so a genuine boundary mismatch reports itself, not a shape error.
      validate_column_storage_shape(entry.column_storage,
                                    entry.chunk_memory_spaces.size(),
                                    entry.cache_info.column_ids.size(),
                                    "[sirius_scan_manager::insert_pinned_entry existing entry]",
                                    /*allow_empty=*/false);
      // Invalidate derived caches before any mutation, including a partial merge
      // that later throws. A re-pin conservatively requires an ANN index rebuild.
      entry.snapshot_identity = std::make_shared<const pin_snapshot_identity>();
      // Same row count → merge unique columns into the existing entry.
      // Decide which column INDICES are new BEFORE iterating chunks. Doing
      // the contains() check per-chunk would let chunk 0 install a new
      // column and then chunks 1..N-1 see contains()==true and skip — leaving
      // the new column with only chunk 0; the cached provider would then read
      // the short column vector as end-of-stream and silently truncate the scan.
      std::vector<bool> is_new_col(column_names.size(), false);
      for (std::size_t i = 0; i < column_names.size(); ++i) {
        is_new_col[i] = !entry.data_batches_by_column.contains(column_names[i]);
      }
      for (auto& table : data_tables) {
        if (!table) { continue; }
        auto cols = table->release();
        if (cols.size() != column_names.size()) {
          throw std::runtime_error(
            "[sirius_scan_manager::insert_pinned_entry] table column count " +
            std::to_string(cols.size()) + " does not match column_names size " +
            std::to_string(column_names.size()));
        }
        for (std::size_t i = 0; i < cols.size(); ++i) {
          if (!is_new_col[i]) {
            // Column was already cached before this merge call — drop the
            // duplicate chunk.
            continue;
          }
          entry.data_batches_by_column[std::string{column_names[i]}].emplace_back(
            std::move(cols[i]));
        }
      }
      // Reflect the merged columns in cache_info so can_serve_with_columns'
      // superset match — and the gather it drives — actually see them. Append
      // only columns that received data above (an empty data_tables call must
      // not list a column with no backing chunks in data_batches_by_column).
      // column_ids and names grow together and we only append, so the projection
      // positions already handed out for existing columns stay valid.
      bool const entry_had_stats = entry.zone_maps.has_stats();
      for (std::size_t i = 0; i < is_new_col.size(); ++i) {
        if (!is_new_col[i]) { continue; }
        if (!entry.data_batches_by_column.contains(column_names[i])) { continue; }
        for (std::size_t chunk_idx = 0; chunk_idx < entry.column_storage.size(); ++chunk_idx) {
          entry.column_storage[chunk_idx].push_back(column_storage[chunk_idx][i]);
        }
        entry.cache_info.column_ids.push_back(cache_info.column_ids[i]);
        entry.cache_info.names.push_back(column_names[i]);
        entry.zone_maps.append_column_from(pin_zone_maps, i);
      }
      if (entry_had_stats && !entry.zone_maps.has_stats()) {
        // append_from_column() cleared the sidecar stats because the new column's zone-map shape
        // disagreed with the existing entry's shape. Warn but still pin the entry.
        SIRIUS_LOG_WARN(
          "[sirius_scan_manager::insert_pinned_entry] merge appended columns without "
          "statistics; dropping zone-map statistics for entry '{}'",
          name);
      }
      // A statless entry adopts the incoming capture when it covers every entry column (by
      // primary index) — the re-pin recovery path for entries pinned while capture was off.
      // Safe because the merge guards above proved identical chunk boundaries.
      if (!entry.zone_maps.has_stats() && pin_zone_maps.has_stats()) {
        std::unordered_map<std::uint64_t, std::size_t> incoming_pos_by_primary;
        incoming_pos_by_primary.reserve(cache_info.column_ids.size());
        for (std::size_t i = 0; i < cache_info.column_ids.size(); ++i) {
          incoming_pos_by_primary.emplace(cache_info.column_ids[i].GetPrimaryIndex(), i);
        }
        std::vector<std::size_t> incoming_pos_by_entry_pos;
        incoming_pos_by_entry_pos.reserve(entry.cache_info.column_ids.size());
        for (auto const& col : entry.cache_info.column_ids) {
          auto it = incoming_pos_by_primary.find(col.GetPrimaryIndex());
          if (it == incoming_pos_by_primary.end()) { break; }
          incoming_pos_by_entry_pos.push_back(it->second);
        }
        if (incoming_pos_by_entry_pos.size() == entry.cache_info.column_ids.size()) {
          entry.zone_maps =
            pinned_zone_maps::remap(std::move(pin_zone_maps), incoming_pos_by_entry_pos);
        }
      }
      // Only the appended columns hold data from THIS materialization; the rest
      // kept the chunks they were already cached with.
      std::vector<std::string> stored;
      for (std::size_t i = 0; i < is_new_col.size(); ++i) {
        if (is_new_col[i] && entry.data_batches_by_column.contains(column_names[i])) {
          stored.push_back(column_names[i]);
        }
      }
      std::vector<std::size_t> evidence_columns(entry.cache_info.column_ids.size());
      std::iota(evidence_columns.begin(), evidence_columns.end(), 0);
      try {
        validate_pinned_entry_for_serving(entry, evidence_columns);
        entry.layout_evidence = {true, true};
      } catch (std::exception const&) {
        entry.layout_evidence = {true, false};
      }
      apply_pin_metadata(entry, std::move(metadata), stored);
      publish_pinned_entry(name, std::move(entry));
      return stored;
    }
    // A changed layout builds a replacement before changing registry visibility.
    // Keep the previous generation until the replacement is fully constructed.
  }

  pinned_entry entry;
  entry.cache_info          = std::move(cache_info);
  entry.chunk_memory_spaces = std::move(chunk_memory_spaces);
  entry.tier                = cucascade::memory::Tier::GPU;
  entry.column_storage      = std::move(column_storage);
  entry.num_rows            = new_num_rows;
  entry.zone_maps           = std::move(pin_zone_maps);

  for (auto& table : data_tables) {
    if (!table) { continue; }
    auto cols = table->release();
    if (cols.size() != column_names.size()) {
      throw std::runtime_error("[sirius_scan_manager::insert_pinned_entry] table column count " +
                               std::to_string(cols.size()) + " does not match column_names size " +
                               std::to_string(column_names.size()));
    }
    for (std::size_t i = 0; i < cols.size(); ++i) {
      entry.data_batches_by_column[std::string{column_names[i]}].emplace_back(std::move(cols[i]));
    }
  }

  // A new object gets a new handle. Any query still serving the old object keeps
  // that exact object alive; its origins never resolve through this name.
  entry.identity_evidence = {true, true};
  std::vector<std::size_t> evidence_columns(entry.cache_info.column_ids.size());
  std::iota(evidence_columns.begin(), evidence_columns.end(), 0);
  try {
    validate_pinned_entry_for_serving(entry, evidence_columns);
    entry.layout_evidence = {true, true};
  } catch (std::exception const&) {
    entry.layout_evidence = {true, false};
  }
  apply_pin_metadata(entry, std::move(metadata), entry.cache_info.names);
  publish_pinned_entry(name, std::move(entry));
  // The replace path stored every column.
  return column_names;
}

namespace {

/// Row count of one pinned host chunk, dispatching on its concrete
/// representation (a host pin may mix compressed and uncompressed chunks).
std::size_t pinned_host_chunk_rows(cucascade::idata_representation const& chunk)
{
  return sirius::representation_num_rows(chunk).value_or(0);
}

}  // namespace

void sirius_scan_manager::insert_pinned_entry_host(
  const std::string& name,
  cache_entry_info cache_info,
  std::vector<std::shared_ptr<cucascade::idata_representation>> host_chunks,
  cucascade::memory::memory_space& memory_space,
  duckdb::vector<duckdb::LogicalType> column_types,
  std::vector<std::vector<duckdb::unique_ptr<duckdb::BaseStatistics>>> chunk_stats,
  sirius::pinned_column_storage_matrix column_storage,
  pinned_entry_metadata metadata)
{
  pin_registry_mutation_scope const registry_mutation{*this};
  validate_declared_unique_columns(cache_info, metadata);
  // The host-tier path captures one chunk per emitted batch; each chunk holds every
  // pinned column (compressed or uncompressed). Re-insert always replaces — there is
  // no per-column merge analog to the GPU path because the chunk-vs-column dimensions
  // are flipped.
  std::size_t new_num_rows = 0;
  for (auto const& chunk : host_chunks) {
    if (!chunk) { continue; }
    new_num_rows += pinned_host_chunk_rows(*chunk);
  }

  auto const column_count = cache_info.column_names().size();
  if (cache_info.column_ids.size() != column_count) {
    throw std::invalid_argument(
      "[sirius_scan_manager::insert_pinned_entry_host] cache_info column shape mismatch");
  }
  constexpr std::string_view kInsertContext = "[sirius_scan_manager::insert_pinned_entry_host]";
  for (auto const& chunk : host_chunks) {
    // Column-shape cross-check on the uncompressed form only: a compressed chunk
    // holds every pinned column by construction (compress_with_plan consumed the
    // whole batch) and exposes no per-column host metadata to count.
    auto const* host =
      chunk ? dynamic_cast<cucascade::host_data_representation const*>(chunk.get()) : nullptr;
    if (host && host->get_host_table() && host->get_host_table()->columns.size() != column_count) {
      throw std::invalid_argument(
        "[sirius_scan_manager::insert_pinned_entry_host] host chunk column shape mismatch");
    }
  }
  validate_recorded_column_storage(
    column_storage,
    host_chunks.size(),
    column_count,
    kInsertContext,
    [&host_chunks](std::size_t chunk, std::size_t column) -> std::optional<cudf::data_type> {
      auto const* host =
        host_chunks[chunk]
          ? dynamic_cast<cucascade::host_data_representation const*>(host_chunks[chunk].get())
          : nullptr;
      if (host == nullptr || !host->get_host_table()) { return std::nullopt; }
      auto const& host_columns = host->get_host_table()->columns;
      if (column >= host_columns.size()) { return std::nullopt; }
      return host_column_carrier(host_columns[column]);
    });
  // Normalize the optional zone-map capture
  bool const stats_supplied = !column_types.empty() && !chunk_stats.empty();
  auto pin_zone_maps        = pinned_zone_maps::from_capture(std::move(column_types),
                                                      std::move(chunk_stats),
                                                      cache_info.column_ids.size(),
                                                      host_chunks.size());
  if (stats_supplied && !pin_zone_maps.has_stats()) {
    // Only reason stats failed to append is a shape mismatch between the captured stats and the
    // pinned entry; warn but still pin the entry.
    SIRIUS_LOG_WARN(
      "[sirius_scan_manager::insert_pinned_entry_host] zone-map capture shape mismatch; "
      "pinning '{}' without statistics",
      name);
  }

  pinned_entry entry;
  entry.cache_info     = std::move(cache_info);
  entry.tier           = cucascade::memory::Tier::HOST;
  entry.memory_space   = &memory_space;
  entry.num_rows       = new_num_rows;
  entry.host_chunks    = std::move(host_chunks);
  entry.column_storage = std::move(column_storage);
  entry.zone_maps      = std::move(pin_zone_maps);

  // Replace, never mutate: a query already serving the old entry holds its own shared_ptr and
  // keeps both its data and exact-object late-mat handle valid to completion. Only the map slot
  // is swapped here, all under one lock so a concurrent lookup sees either whole entry.
  entry.identity_evidence = {true, true};
  std::vector<std::size_t> evidence_columns(entry.cache_info.column_ids.size());
  std::iota(evidence_columns.begin(), evidence_columns.end(), 0);
  try {
    validate_pinned_entry_for_serving(entry, evidence_columns);
    entry.layout_evidence = {true, true};
  } catch (std::exception const&) {
    entry.layout_evidence = {true, false};
  }
  std::lock_guard pin_lk{_pinned_entries_mutex};
  apply_pin_metadata(entry, std::move(metadata), entry.cache_info.names);
  publish_pinned_entry(name, std::move(entry));
}

void sirius_scan_manager::insert_pinned_entry_device(
  const std::string& name,
  cache_entry_info cache_info,
  std::vector<sirius::device_pin_chunk> chunks,
  cucascade::memory::memory_space& memory_space,
  sirius::pinned_column_storage_matrix column_storage,
  pinned_entry_metadata metadata,
  duckdb::vector<duckdb::LogicalType> column_types,
  std::vector<std::vector<duckdb::unique_ptr<duckdb::BaseStatistics>>> chunk_stats)
{
  pin_registry_mutation_scope const registry_mutation{*this};
  validate_declared_unique_columns(cache_info, metadata);
  std::size_t new_num_rows = 0;
  for (auto const& chunk : chunks) {
    if (chunk.compressed) {
      new_num_rows += static_cast<std::size_t>(chunk.compressed->num_rows());
    } else if (!chunk.columns.empty() && chunk.columns.front()) {
      new_num_rows += static_cast<std::size_t>(chunk.columns.front()->size());
    }
  }

  auto const column_count = cache_info.column_names().size();
  if (cache_info.column_ids.size() != column_count) {
    throw std::invalid_argument(
      "[sirius_scan_manager::insert_pinned_entry_device] cache_info column shape mismatch");
  }
  constexpr std::string_view kInsertContext = "[sirius_scan_manager::insert_pinned_entry_device]";
  validate_recorded_column_storage(
    column_storage,
    chunks.size(),
    column_count,
    kInsertContext,
    [&chunks](std::size_t chunk, std::size_t column) -> std::optional<cudf::data_type> {
      if (chunks[chunk].compressed) { return std::nullopt; }
      if (column >= chunks[chunk].columns.size() || !chunks[chunk].columns[column]) {
        return std::nullopt;
      }
      return chunks[chunk].columns[column]->type();
    });

  // Compression changes the payload representation, not the validity of the
  // native min/max capture. Preserve it just as the raw and host pin paths do.
  bool const stats_supplied = !column_types.empty() && !chunk_stats.empty();
  auto pin_zone_maps        = pinned_zone_maps::from_capture(
    std::move(column_types), std::move(chunk_stats), column_count, chunks.size());
  if (stats_supplied && !pin_zone_maps.has_stats()) {
    SIRIUS_LOG_WARN(
      "[sirius_scan_manager::insert_pinned_entry_device] zone-map capture shape mismatch; "
      "pinning '{}' without statistics",
      name);
  }

  pinned_entry entry;
  entry.cache_info     = std::move(cache_info);
  entry.tier           = cucascade::memory::Tier::GPU;
  entry.memory_space   = &memory_space;
  entry.num_rows       = new_num_rows;
  entry.device_chunks  = std::move(chunks);
  entry.column_storage = std::move(column_storage);
  entry.zone_maps      = std::move(pin_zone_maps);

  SIRIUS_LOG_DEBUG("[sirius_scan_manager::insert_pinned_entry_device] '{}' chunks={} rows={}",
                   name,
                   entry.device_chunks.size(),
                   new_num_rows);

  // Replace, never mutate — see insert_pinned_entry_host. Existing query leases keep the old
  // entry and its handle alive without redirecting either through this registry name.
  entry.identity_evidence = {true, true};
  std::vector<std::size_t> evidence_columns(entry.cache_info.column_ids.size());
  std::iota(evidence_columns.begin(), evidence_columns.end(), 0);
  try {
    validate_pinned_entry_for_serving(entry, evidence_columns);
    entry.layout_evidence = {true, true};
  } catch (std::exception const&) {
    entry.layout_evidence = {true, false};
  }
  std::lock_guard pin_lk{_pinned_entries_mutex};
  apply_pin_metadata(entry, std::move(metadata), entry.cache_info.names);
  publish_pinned_entry(name, std::move(entry));
}

void sirius_scan_manager::remove_pinned_entry(const std::string& name)
{
  {
    pin_registry_mutation_scope const registry_mutation{*this};
    // Safe mid-query by construction: dropping the map slot only removes visibility to new
    // queries and releases this map's reference. A query serving the exact entry holds its own
    // shared_ptr, and the entry's weak late-mat handle continues to resolve through that owner.
    std::lock_guard pin_lk{_pinned_entries_mutex};
    _pinned_entries.erase(name);
    // Dropping the datasources releases their prefetching handles, which disposes
    // each request's consumer and hands the chunks back to the evictor. That is
    // the whole of unpinning a parquet-tier entry.
    _pinned_parquet_sources.erase(name);
  }
  // Those datasources may have been the last readers of their REST contexts, and nothing need
  // follow an unpin: drop the idle contexts beyond the bound, outside the registry lock.
  release_idle_rest_contexts();
}
void sirius_scan_manager::publish_pinned_entry(const std::string& name, pinned_entry entry)
{
  // Caller holds the registry lock. Allocate all fallible metadata before publication.
  auto generation = std::make_shared<pinned_entry>(std::move(entry));
  // Pins can be shared by connections with different query policies. Always retain the handle.
  {
    auto handle = std::make_shared<late_mat::pin_entry_handle>(
      name, _next_pin_generation.fetch_add(1, std::memory_order_relaxed));
    handle->set_entry(generation);
    generation->late_mat_handle = std::move(handle);
  }
  _pinned_entries.insert_or_assign(name, std::move(generation));
}

std::size_t sirius_scan_manager::pin_parquet_ranges(
  std::string const& name,
  std::vector<std::string> const& file_paths,
  std::optional<std::vector<std::string>> const& cols)
{
  auto* cache = _io_ctx ? _io_ctx->cache() : nullptr;
  if (cache == nullptr || !cache->is_armed()) {
    throw std::runtime_error(
      "pin_table tier='parquet' needs the cuCascade prefetching cache: set "
      "sirius.executor.scan_manager.cache.mode to 'cucs' on a backend that supports it");
  }
  // Worth warning rather than failing: the pin still populates the cache and
  // still serves reads either way, it is just not durable. Even with the
  // settings recommended here, HOST memory pressure can force-reclaim pinned
  // chunks above the prefetch reservation; only the gpu/host tiers hold theirs.
  if (_config.cache.dispose_on_idle) {
    SIRIUS_LOG_WARN(
      "[pin_table] cache.eviction is 'idle', so pinned parquet chunks are reclaimed as soon "
      "as nothing is reading them; set eviction to 'lru' to keep them while HOST memory "
      "allows (HOST memory pressure can still reclaim them; use tier 'host' or 'gpu' for "
      "guaranteed residency)");
  } else if (_config.cache.eviction_threshold_fraction < 1.0) {
    SIRIUS_LOG_WARN(
      "[pin_table] cache.eviction_threshold_fraction is {}, so the evictor starts before the "
      "pool is full and can reclaim pinned chunks; set it to 1.0 to keep them while HOST "
      "memory allows (HOST memory pressure can still reclaim them; use tier 'host' or 'gpu' "
      "for guaranteed residency)",
      _config.cache.eviction_threshold_fraction);
  }

  // Built locally and published only once every file is pinned: a throw part
  // way through destroys the handles taken so far, which is the rollback --
  // and leaves whatever was already pinned under @p name untouched.
  std::vector<std::shared_ptr<cucascade::io::datasource>> retained;
  retained.reserve(file_paths.size());

  std::size_t total_bytes = 0;
  for (auto const& path : file_paths) {
    auto const cache_key     = normalize_path(path);
    auto const io_ctx        = ioctx_for_path(path);
    auto const footer_cached = io_ctx && io_ctx->metadata_store().has_path(cache_key);
    auto datasource =
      create_datasource(path,
                        footer_cached ? cucascade::io::open_hint::generic
                                      : cucascade::io::open_hint::parquet_footer_probe);
    if (!datasource) {
      throw std::runtime_error("[pin_table] no backend supports parquet path: " + path);
    }

    // Same footer resolution as describe_parquet / build_file_scan_info, so a
    // file is parsed at most once per process however it is first touched.
    auto const probe_options     = cudf::io::parquet_reader_options::builder().build();
    auto const expected_identity = datasource->get_io_object().identity_cache_key();
    auto resolution =
      op::scan::resolve_parquet_metadata_with_identity(*datasource, 0, path, probe_options);
    if (resolution.identity != expected_identity) {
      // A stale local footer from a previous open must never poison a pin. Clear the
      // backend's metadata generation and retry once after observing the new object.
      if (io_ctx) io_ctx->metadata_store().invalidate(datasource->get_io_object().object_path());
      resolution =
        op::scan::resolve_parquet_metadata_with_identity(*datasource, 0, path, probe_options);
    }
    if (resolution.identity != expected_identity) {
      if (_physical_counters)
        _physical_counters->metadata_provenance_mismatches.fetch_add(1, std::memory_order_relaxed);
      throw duckdb::BinderException("[scan] footer identity mismatch for " + path);
    }
    auto file_metadata = resolution.artifact->file_metadata();

    if (file_metadata->row_groups.empty()) { continue; }
    std::vector<cudf::size_type> row_groups(file_metadata->row_groups.size());
    std::iota(row_groups.begin(), row_groups.end(), 0);

    // The column selection rides on the reader options, which is what narrows
    // the enumerated chunks to the pinned columns.
    auto builder = cudf::io::parquet_reader_options::builder();
    if (cols && !cols->empty()) { builder.column_names(*cols); }
    auto reader_options = builder.build();

    auto ranges = op::scan::column_chunk_ranges(*file_metadata, reader_options, row_groups);
    if (ranges.empty()) { continue; }
    for (auto const& r : ranges) {
      total_bytes += static_cast<std::size_t>(r.size());
    }

    // insert -> stage -> read. prepare_prefetch is what attaches the staging
    // buffers; without it the request names chunks but owns no memory and the
    // prefetch settles having done nothing.
    datasource->fadvise(ranges, std::nullopt);
    auto const prepared = datasource->prepare_prefetch(/*wait_for_eviction=*/true);
    if (prepared == cucascade::io::prepare_result::allocation_failed) {
      throw std::runtime_error("[pin_table] the prefetching cache could not stage " + path +
                               ": the pool is too small for the requested columns");
    }
    // Block until the bytes are actually resident: a pin that returned with its
    // IO still in flight would report success before it was true. on_done fires
    // exactly once either way -- inline when no IO was issued -- so the latch
    // cannot be left waiting.
    std::latch settled{1};
    bool loaded = false;
    std::ignore = datasource->prefetch_async(
      [&settled, &loaded](cucascade::io::cache::prefetch_result result) noexcept {
        bool const ok = result.ok;
        loaded        = ok;
        settled.count_down();
      });
    settled.wait();
    if (!loaded) { throw std::runtime_error("[pin_table] prefetch failed while pinning " + path); }

    retained.push_back(std::move(datasource));
  }

  SIRIUS_LOG_INFO("[pin_table] pinned {} parquet file(s) as '{}' ({} bytes of column chunks)",
                  retained.size(),
                  name,
                  total_bytes);
  // Replace rather than accumulate: a re-pin under the same name should leave
  // one set of handles, not two covering the same chunks.
  _pinned_parquet_sources[name] = std::move(retained);
  // The handles replaced may have been the last readers of their REST contexts.
  release_idle_rest_contexts();
  return total_bytes;
}

void sirius_scan_manager::visit_pinned_entries(
  const std::function<bool(std::string_view, const pinned_entry&)>& visitor) const
{
  std::lock_guard pin_lk{_pinned_entries_mutex};
  for (auto const& [name, entry] : _pinned_entries) {
    if (!visitor(name, *entry)) { break; }
  }
}

bool pinned_native_types_match_columns(pinned_entry const& entry,
                                       duckdb::vector<duckdb::ColumnIndex> const& column_ids,
                                       duckdb::vector<duckdb::LogicalType> const& returned_types)
{
  if (entry.column_storage.empty()) { return true; }

  std::unordered_map<std::uint64_t, std::size_t> entry_pos_by_primary;
  entry_pos_by_primary.reserve(entry.cache_info.column_ids.size());
  for (std::size_t i = 0; i < entry.cache_info.column_ids.size(); ++i) {
    entry_pos_by_primary.emplace(entry.cache_info.column_ids[i].GetPrimaryIndex(), i);
  }

  for (auto const& col_idx : column_ids) {
    if (!col_idx.HasPrimaryIndex() || col_idx.IsRowIdColumn() || col_idx.IsVirtualColumn() ||
        col_idx.IsEmptyColumn()) {
      continue;
    }
    auto const primary = col_idx.GetPrimaryIndex();
    auto const it      = entry_pos_by_primary.find(primary);
    if (it == entry_pos_by_primary.end()) { continue; }
    std::optional<cudf::data_type> native;
    if (primary < returned_types.size()) {
      native = sirius::get_cudf_type(sirius::from_duckdb(returned_types[primary]));
    }
    if (!native) { return false; }
    for (auto const& row : entry.column_storage) {
      if (it->second >= row.size() || row[it->second].native != *native) { return false; }
    }
  }
  return true;
}

std::shared_ptr<const pinned_entry> sirius_scan_manager::find_pinned_entry_for_duckdb_table(
  std::string_view catalog_name,
  std::string_view schema_name,
  std::string_view table_name,
  sirius::duckdb_table_identity const& table_identity,
  duckdb::vector<duckdb::ColumnIndex> const* requested_ids,
  duckdb::vector<duckdb::LogicalType> const* returned_types) const
{
  bool const match_columns = requested_ids != nullptr && !requested_ids->empty();
  std::shared_ptr<const pinned_entry> identity_match;
  std::shared_ptr<const pinned_entry> covering_mismatch;
  std::lock_guard pin_lk{_pinned_entries_mutex};
  for (auto const& [name, entry] : _pinned_entries) {
    if (!entry->cache_info.matches_duckdb_table(
          catalog_name, schema_name, table_name, table_identity)) {
      continue;
    }
    if (identity_match == nullptr) { identity_match = entry; }
    if (!match_columns) { return entry; }
    if (entry->cache_info.column_projection_for(*requested_ids).empty()) { continue; }
    // The guard reads a type-mismatched entry as unpinned, so preferring one loses a hit.
    if (returned_types == nullptr ||
        pinned_native_types_match_columns(*entry, *requested_ids, *returned_types)) {
      return entry;
    }
    if (covering_mismatch == nullptr) { covering_mismatch = entry; }
  }
  return covering_mismatch != nullptr ? covering_mismatch : identity_match;
}

std::optional<std::string> sirius_scan_manager::pinned_entry_name_for_superseded_duckdb_table(
  std::string_view catalog_name,
  std::string_view schema_name,
  std::string_view table_name,
  sirius::duckdb_table_identity const& table_identity) const
{
  std::lock_guard pin_lk{_pinned_entries_mutex};
  for (auto const& [name, entry] : _pinned_entries) {
    if (entry->cache_info.matches_duckdb_table_name(catalog_name, schema_name, table_name) &&
        !entry->cache_info.table_identity.matches(table_identity)) {
      return name;
    }
  }
  return std::nullopt;
}

std::shared_ptr<const pinned_entry> sirius_scan_manager::find_pinned_entry_for_parquet_files(
  std::span<std::string const> resolved_file_paths) const
{
  std::lock_guard pin_lk{_pinned_entries_mutex};
  for (auto const& [name, entry] : _pinned_entries) {
    if (entry->cache_info.matches_parquet_files(resolved_file_paths)) { return entry; }
  }
  return nullptr;
}

std::vector<std::shared_ptr<const pinned_entry>>
sirius_scan_manager::find_pinned_entries_for_parquet_files(
  std::span<std::string const> resolved_file_paths) const
{
  std::vector<std::shared_ptr<const pinned_entry>> matches;
  std::lock_guard pin_lk{_pinned_entries_mutex};
  for (auto const& [name, entry] : _pinned_entries) {
    if (entry->cache_info.matches_parquet_files(resolved_file_paths)) { matches.push_back(entry); }
  }
  return matches;
}

std::vector<std::shared_ptr<const pinned_entry>>
sirius_scan_manager::find_pinned_entries_within_parquet_files(
  std::span<std::string const> resolved_file_paths) const
{
  // Stored entries hold canonical paths (cache_entry_info::from).
  std::vector<std::string> files{resolved_file_paths.begin(), resolved_file_paths.end()};
  op::scan::canonicalize_scan_file_paths(files);
  std::ranges::sort(files);
  std::vector<std::shared_ptr<const pinned_entry>> matches;
  std::lock_guard pin_lk{_pinned_entries_mutex};
  for (auto const& [name, entry] : _pinned_entries) {
    auto const& pinned = entry->cache_info.resolved_file_paths;
    if (!pinned.empty() && std::ranges::all_of(pinned, [&](auto const& file) {
          return std::ranges::binary_search(files, file);
        })) {
      matches.push_back(entry);
    }
  }
  return matches;
}

void validate_column_storage_shape(pinned_column_storage_matrix const& matrix,
                                   std::size_t expected_chunks,
                                   std::size_t expected_columns,
                                   std::string_view context,
                                   bool allow_empty)
{
  if (matrix.empty() && allow_empty) { return; }
  if (matrix.size() != expected_chunks) {
    throw std::invalid_argument(std::string{context} + ": column_storage has " +
                                std::to_string(matrix.size()) + " chunks; expected " +
                                std::to_string(expected_chunks));
  }
  for (std::size_t chunk_idx = 0; chunk_idx < matrix.size(); ++chunk_idx) {
    if (matrix[chunk_idx].size() != expected_columns) {
      throw std::invalid_argument(std::string{context} + ": column_storage[" +
                                  std::to_string(chunk_idx) + "] has " +
                                  std::to_string(matrix[chunk_idx].size()) + " columns; expected " +
                                  std::to_string(expected_columns));
    }
  }
}

void throw_recorded_carrier_mismatch(std::string_view context,
                                     std::size_t chunk_idx,
                                     std::size_t column_idx,
                                     cudf::data_type recorded,
                                     cudf::data_type stored)
{
  throw std::invalid_argument(
    std::string{context} + ": recorded carrier " + cudf::type_to_name(recorded) + " for column " +
    std::to_string(column_idx) + " of chunk " + std::to_string(chunk_idx) +
    " contradicts the stored type " + cudf::type_to_name(stored));
}

void validate_pinned_entry_for_serving(pinned_entry const& entry,
                                       std::span<std::size_t const> selected_columns)
{
  auto const& entry_column_names = entry.cache_info.column_names();

  if (entry.tier == cucascade::memory::Tier::GPU) {
    // Compression-enabled pin: one device_pin_chunk per batch, each holding every
    // pinned column. A compressed chunk projects all columns internally; an
    // uncompressed chunk must carry every selected column as a non-null device
    // column (the serving loop reads a nullptr batch as end-of-stream).
    if (!entry.device_chunks.empty()) {
      validate_column_storage_shape(entry.column_storage,
                                    entry.device_chunks.size(),
                                    entry_column_names.size(),
                                    "pinned device entry",
                                    /*allow_empty=*/true);
      for (auto const& chunk : entry.device_chunks) {
        if (chunk.compressed) { continue; }
        for (auto idx : selected_columns) {
          if (idx >= chunk.columns.size() || !chunk.columns[idx]) {
            throw std::runtime_error("pinned device chunk is missing selected column " +
                                     std::to_string(idx));
          }
        }
      }
      return;
    }
    if (entry.data_batches_by_column.empty()) {
      validate_column_storage_shape(entry.column_storage,
                                    0,
                                    entry_column_names.size(),
                                    "pinned GPU entry",
                                    /*allow_empty=*/true);
      return;  // legitimate zero-chunk entry
    }
    auto const n_chunks = entry.data_batches_by_column.begin()->second.size();
    validate_column_storage_shape(entry.column_storage,
                                  n_chunks,
                                  entry_column_names.size(),
                                  "pinned GPU entry",
                                  /*allow_empty=*/true);
    if (entry.chunk_memory_spaces.size() != n_chunks) {
      throw std::runtime_error(
        "pinned entry's chunk_memory_spaces does not cover every chunk of the entry");
    }
    for (auto const* space : entry.chunk_memory_spaces) {
      if (!space) { throw std::runtime_error("pinned entry has a null chunk memory_space"); }
    }
    for (auto idx : selected_columns) {
      auto const& name = entry_column_names.at(idx);
      auto it          = entry.data_batches_by_column.find(name);
      if (it == entry.data_batches_by_column.end() || it->second.size() != n_chunks) {
        throw std::runtime_error("pinned column '" + name +
                                 "' does not cover every chunk of the entry");
      }
      for (auto const& chunk : it->second) {
        if (!chunk) { throw std::runtime_error("pinned column '" + name + "' has a null chunk"); }
      }
    }
    return;
  }

  if (entry.tier == cucascade::memory::Tier::HOST) {
    validate_column_storage_shape(entry.column_storage,
                                  entry.host_chunks.size(),
                                  entry_column_names.size(),
                                  "pinned HOST entry",
                                  /*allow_empty=*/true);
    for (auto const& chunk : entry.host_chunks) {
      if (!chunk) { throw std::runtime_error("pinned entry has a null host chunk"); }
    }
    return;
  }

  throw std::runtime_error("pinned entry has an unsupported tier");
}

bool pinned_column_narrowed_in_all_chunks(pinned_entry const& entry, std::size_t entry_position)
{
  if (entry.column_storage.empty()) { return false; }
  return std::ranges::all_of(entry.column_storage,
                             [&](std::vector<pinned_column_storage_meta> const& row) {
                               return entry_position < row.size() && row[entry_position].narrowed;
                             });
}

std::optional<cudf::data_type> pinned_column_narrow_carrier(pinned_entry const& entry,
                                                            std::size_t entry_position,
                                                            cudf::data_type native_type)
{
  if (!pinned_column_narrowed_in_all_chunks(entry, entry_position)) { return std::nullopt; }

  // The recorded matrix is pinned to the cached column count at insertion; refuse to answer from
  // a position the entry's own column list does not cover. This runs at plan time, before any
  // serving validator has inspected the entry this query.
  if (entry_position >= entry.cache_info.column_ids.size()) { return std::nullopt; }

  // Native equality preserves the logical domain: width and family alone cannot distinguish a
  // narrowed DATE from a narrowed INTEGER. Valid carriers then share a family and decimal scale,
  // making the widest carrier well-defined.
  std::optional<cudf::data_type> widest;
  for (auto const& row : entry.column_storage) {
    if (row[entry_position].native != native_type) { return std::nullopt; }
    auto const carrier = row[entry_position].carrier;
    if (!sirius::can_narrow_to(native_type, carrier)) { return std::nullopt; }
    if (!widest || cudf::size_of(carrier) > cudf::size_of(*widest)) { widest = carrier; }
  }
  return widest;
}

bool pinned_column_dictionary_carriable(pinned_entry const& entry,
                                        std::size_t entry_position,
                                        std::size_t max_keys_bytes)
{
  return std::ranges::any_of(
    entry.column_storage, [&](std::vector<pinned_column_storage_meta> const& row) {
      return entry_position < row.size() && row[entry_position].dictionary_keys_bytes &&
             *row[entry_position].dictionary_keys_bytes <= max_keys_bytes;
    });
}

std::unique_ptr<databatch_provider> make_provider_for_pinned_entry(
  std::shared_ptr<pinned_entry const> entry,
  std::span<std::size_t const> selected_columns,
  cached_scan_plan plan,
  const telemetry::batch_telemetry_info& telemetry_info,
  mvcc_chunk_mask_set mvcc_masks,
  std::vector<insert_delta_split> delta_splits,
  std::vector<cudf::data_type> normalization_targets,
  bool has_physical_overrides,
  sirius::pushdown_request pushdown_req,
  std::shared_ptr<op::scan::dynamic_filter_consumer> consumer)
{
  return std::make_unique<cached_databatch_provider>(std::move(entry),
                                                     selected_columns,
                                                     std::move(plan),
                                                     telemetry_info,
                                                     std::move(mvcc_masks),
                                                     std::move(delta_splits),
                                                     std::move(normalization_targets),
                                                     has_physical_overrides,
                                                     std::move(pushdown_req),
                                                     std::move(consumer));
}

cached_scan_plan build_cached_scan_plan(pinned_entry const& entry,
                                        duckdb::TableFilterSet const* table_filters,
                                        duckdb::vector<duckdb::ColumnIndex> const* column_ids)
{
  std::size_t n_chunks = 0;
  if (entry.tier == cucascade::memory::Tier::GPU) {
    // A compression-enabled pin serves from device_chunks (one per batch); a plain
    // GPU pin serves the column-major data_batches_by_column. device_chunks takes
    // priority, matching the serving provider.
    if (!entry.device_chunks.empty()) {
      n_chunks = entry.device_chunks.size();
    } else {
      n_chunks = entry.data_batches_by_column.empty()
                   ? 0
                   : entry.data_batches_by_column.begin()->second.size();
    }
  } else if (entry.tier == cucascade::memory::Tier::HOST) {
    n_chunks = entry.host_chunks.size();
  }

  // Identity plan (serve everything) until proven otherwise.
  cached_scan_plan plan;
  plan.survivor_chunk_indices.reserve(n_chunks);
  for (std::size_t c = 0; c < n_chunks; ++c) {
    plan.survivor_chunk_indices.push_back(c);
  }
  if (n_chunks == 0 || !entry.zone_maps.has_stats() || table_filters == nullptr ||
      !table_filters->HasFilters() || column_ids == nullptr) {
    return plan;
  }

  // Filter keys are positions into the QUERY's column_ids (remapped at plan time by
  // create_table_filter_set); map each to its primary/storage index, then to the entry's positional
  // column.
  std::unordered_map<std::uint64_t, std::size_t> entry_pos_by_primary;
  entry_pos_by_primary.reserve(entry.cache_info.column_ids.size());
  for (std::size_t i = 0; i < entry.cache_info.column_ids.size(); ++i) {
    entry_pos_by_primary.emplace(entry.cache_info.column_ids[i].GetPrimaryIndex(), i);
  }

  struct usable_filter {
    duckdb::TableFilter const* filter;
    std::size_t entry_pos;
  };
  std::vector<usable_filter> usable;
  for (auto const& filter_entry : *table_filters) {
    auto const col_idx = filter_entry.GetIndex().GetIndex();
    auto const* filter = &filter_entry.Filter();
    if (col_idx >= column_ids->size()) { continue; }  // defensive
    auto const& column_id = (*column_ids)[col_idx];
    // rowid / empty / virtual sentinels have no storage stats.
    if (!column_id.HasPrimaryIndex() || column_id.IsRowIdColumn() || column_id.IsEmptyColumn() ||
        column_id.IsVirtualColumn()) {
      continue;
    }
    auto it = entry_pos_by_primary.find(column_id.GetPrimaryIndex());
    if (it == entry_pos_by_primary.end()) { continue; }
    auto const pos = it->second;
    if (pos >= entry.zone_maps.column_count()) { continue; }  // absent for this column
    if (!filter_safe_for_stats(*filter, entry.zone_maps.column_type(pos))) { continue; }
    usable.push_back({filter, pos});
  }
  if (usable.empty()) { return plan; }

  plan.survivor_chunk_indices.clear();
  for (std::size_t c = 0; c < n_chunks; ++c) {
    bool pruned = false;
    for (auto const& uf : usable) {
      auto const* cell = entry.zone_maps.cell(uf.entry_pos, c);
      if (cell != nullptr && chunk_provably_empty(*uf.filter, *cell)) {
        pruned = true;
        break;
      }
    }
    if (!pruned) { plan.survivor_chunk_indices.push_back(c); }
  }
  plan.pruned = n_chunks - plan.survivor_chunk_indices.size();

  // Sentinel chunk: an all-pruned scan must not become a zero-batch scan (zero
  // splits => zero tasks => pipeline completion never fires — the hazard both
  // disk paths guard against). Keep chunk 0; the GPU filter empties it.
  if (plan.survivor_chunk_indices.empty()) {
    plan.survivor_chunk_indices.push_back(0);
    plan.pruned = n_chunks - 1;
  }
  return plan;
}

namespace {

// DuckDB cache-serve native-type gate. Every non-rowid projection must be present and retain its
// pin-time native mapping across all chunks. False is a clean cache miss; an empty matrix passes
// for zero-chunk and hand-built entry compatibility.
bool pinned_native_types_match_scan(pinned_entry const& entry,
                                    op::scan::duckdb_native_ingestible_table_info const& info)
{
  if (entry.column_storage.empty()) { return true; }

  std::unordered_map<std::uint64_t, std::size_t> entry_pos_by_primary;
  entry_pos_by_primary.reserve(entry.cache_info.column_ids.size());
  for (std::size_t i = 0; i < entry.cache_info.column_ids.size(); ++i) {
    entry_pos_by_primary.emplace(entry.cache_info.column_ids[i].GetPrimaryIndex(), i);
  }

  for (std::size_t ci = 0; ci < info.projected_cols.size(); ++ci) {
    auto const& pc = info.projected_cols[ci];
    if (pc.is_rowid) { continue; }
    auto const it = entry_pos_by_primary.find(pc.storage_idx.GetPrimaryIndex());
    if (it == entry_pos_by_primary.end()) { return false; }
    std::optional<cudf::data_type> native;
    if (ci < info.projected_types.size()) {
      native = sirius::get_cudf_type(info.projected_types[ci]);
    }
    if (!native) { return false; }
    for (auto const& row : entry.column_storage) {
      if (it->second >= row.size() || row[it->second].native != *native) { return false; }
    }
  }
  return true;
}

}  // namespace

std::optional<sirius_scan_manager::cached_assignment> sirius_scan_manager::try_match_cached_entry(
  op::scan::sirius_gpu_scan_operator* op, query_scan_manager_state& state)
{
  const auto& table_info = op->get_ingestible().table_info();

  // Snapshot the pin table as read-only owners, then match outside the lock. Each snapshotted
  // shared_ptr pins the entry for the rest of this match, so a concurrent unpin cannot
  // invalidate an entry mid-match — and the matching below (can_serve_with_columns, validate,
  // zone-map plan building, the MVCC branch) is slow enough that holding
  // _pinned_entries_mutex across it would serialize every concurrent query's prepare against
  // every other's.
  std::vector<std::pair<std::string, std::shared_ptr<const pinned_entry>>> snapshot;
  {
    std::lock_guard pin_lk{_pinned_entries_mutex};
    snapshot.reserve(_pinned_entries.size());
    for (auto const& [pinned_name, entry] : _pinned_entries) {
      snapshot.emplace_back(pinned_name, entry);
    }
  }

  for (auto const& [pinned_name, entry_ptr] : snapshot) {
    auto const& entry = *entry_ptr;
    // Identity + serviceability gate: empty when this cache cannot serve the scan
    // (wrong format / file-set / table, or missing a requested column).
    if (entry.cache_info.can_serve_with_columns(table_info).empty()) { continue; }
    // Check native types before strict MVCC handling so a type-mismatched pin is a clean cache
    // miss rather than an MVCC error or a hit under the wrong type.
    if (auto const* native_info =
          dynamic_cast<op::scan::duckdb_native_ingestible_table_info const*>(&table_info);
        native_info != nullptr && !pinned_native_types_match_scan(entry, *native_info)) {
      SIRIUS_LOG_INFO(
        "[sirius_scan_manager] pinned entry '{}' matches operator '{}' by table identity but its "
        "pin-time native column types differ from the scan's; treating as a cache miss",
        pinned_name,
        op->get_operator_id());
      continue;
    }
    // After identity, serviceability, and native-type checks, an MVCC pin must serve from cache.
    // The disk path is MVCC-blind under checkpoint suppression, so later failures are errors.
    bool const mvcc_strict = entry.mvcc != nullptr;
    try {
      // Serve cached columns in the ingestible's materialized (disk-decode) order rather
      // than raw column_ids order, so post_filter_and_project's index-based filter and
      // projection bind to the same columns they would on the disk read path.
      auto cols = gather_by_primary_index(entry.cache_info.column_ids,
                                          op->get_ingestible().materialized_column_order());
      if (cols.empty()) {
        throw std::runtime_error("materialized column set is not a subset of the cached columns");
      }
      // Serve-time defense: a malformed entry would end the cached batch stream
      // early (nullptr mid-stream reads as end-of-stream) and silently truncate
      // the scan; validate up front so it throws here and the catch below moves
      // on to the next entry instead.
      validate_pinned_entry_for_serving(entry, cols);
      if (_serve_probe) { _serve_probe(pinned_name); }
      // Zone-map survivor plan
      auto const filter_view =
        state.pruning_enabled ? extract_scan_filters(table_info) : scan_filter_view{};
      auto plan = build_cached_scan_plan(entry, filter_view.table_filters, filter_view.column_ids);
      auto const total_chunks = plan.survivor_chunk_indices.size() + plan.pruned;
      if (plan.pruned > 0) {
        SIRIUS_LOG_INFO(
          "[sirius_scan_manager] zone-map pruning for pinned entry '{}' ({} tier): {}/{} chunks "
          "pruned, serving {}",
          pinned_name,
          entry.tier == cucascade::memory::Tier::GPU ? "GPU" : "HOST",
          plan.pruned,
          total_chunks,
          plan.survivor_chunk_indices.size());
      } else {
        SIRIUS_LOG_DEBUG(
          "[sirius_scan_manager] zone-map pruning for pinned entry '{}': nothing pruned ({} "
          "chunks served)",
          pinned_name,
          total_chunks);
      }

      if (entry.mvcc) {
        auto const* duckdb_info =
          dynamic_cast<op::scan::duckdb_native_ingestible_table_info const*>(&table_info);
        if (duckdb_info == nullptr || duckdb_info->storage == nullptr ||
            duckdb_info->context == nullptr) {
          throw std::runtime_error("mvcc-pinned entry matched a scan without duckdb table state");
        }
        auto const n_chunks = entry.mvcc->base_row_count_per_chunk.size();
        // A compression-enabled DuckDB GPU pin stores its chunks in
        // device_chunks (one entry per batch); the older column-major GPU path
        // uses data_batches_by_column. Derive the count from whichever backs this
        // entry, mirroring get_device_databatch's dispatch — otherwise a
        // device_chunks pin reads as 0 chunks and fails validation below.
        std::size_t stored_chunks = 0;
        if (entry.tier == cucascade::memory::Tier::GPU) {
          if (!entry.device_chunks.empty()) {
            stored_chunks = entry.device_chunks.size();
          } else if (!entry.data_batches_by_column.empty()) {
            stored_chunks = entry.data_batches_by_column.begin()->second.size();
          }
        } else {
          stored_chunks = entry.host_chunks.size();
        }
        if (stored_chunks != n_chunks) {
          // Pin-time metadata and entry chunks are kept in lock-step (the
          // insert merge-path guard); a mismatch means masks would bind to
          // the wrong rows.
          throw std::runtime_error("mvcc metadata covers " + std::to_string(n_chunks) +
                                   " chunk(s) but the entry stores " +
                                   std::to_string(stored_chunks));
        }
        // One mask job per entry per query: a second scan op over the same
        // entry (e.g. a self-join) shares the pending job's completed set at
        // handoff instead of re-running the capture+fill walk.
        auto const already_pending = std::ranges::any_of(
          state.pending_mvcc_mask_jobs,
          [&](mvcc_mask_job_request const& r) { return r.entry_name == pinned_name; });
        if (already_pending) {
          SIRIUS_LOG_INFO(
            "[sirius_scan_manager] operator '{}' shares pinned entry '{}''s pending mvcc mask "
            "job",
            op->get_operator_id(),
            pinned_name);
        } else {
          mvcc_mask_job_request request;
          request.masks    = mvcc_chunk_mask_set(n_chunks);
          request.metadata = *entry.mvcc;
          request.storage  = duckdb_info->storage;
          request.context  = duckdb_info->context;
          // Per-chunk memory spaces, sourced from the same storage that backs
          // the chunk count above so device_chunks pins get real spaces instead
          // of an empty vector.
          std::vector<cucascade::memory::memory_space*> chunk_spaces;
          if (entry.tier == cucascade::memory::Tier::GPU) {
            if (!entry.device_chunks.empty()) {
              chunk_spaces.reserve(entry.device_chunks.size());
              for (auto const& chunk : entry.device_chunks) {
                chunk_spaces.push_back(chunk.memory_space ? chunk.memory_space
                                                          : entry.memory_space);
              }
            } else {
              chunk_spaces = entry.chunk_memory_spaces;
            }
          } else {
            chunk_spaces.assign(n_chunks, entry.memory_space);
          }
          request.chunk_spaces = std::move(chunk_spaces);
          request.entry_name   = pinned_name;
          state.pending_mvcc_mask_jobs.push_back(std::move(request));
        }

        // One insert-delta job per entry per query, deduped like the mask
        // jobs. The job no-ops when no rows are beyond the pinned prefix, so
        // queuing unconditionally is safe. Later operators union their
        // columns in so the staging covers every requester; per-operator
        // splits are cut at handoff.
        auto delta_request = std::ranges::find_if(
          state.pending_insert_delta_jobs,
          [&](insert_delta_job_request const& r) { return r.entry_name == pinned_name; });
        if (delta_request == state.pending_insert_delta_jobs.end()) {
          insert_delta_job_request request;
          request.storage                  = duckdb_info->storage;
          request.context                  = duckdb_info->context;
          request.n_cache                  = entry.mvcc->n_cache();
          request.approximate_batch_size   = duckdb_info->approximate_batch_size;
          request.entry_name               = pinned_name;
          request.first_consuming_contract = op->contract_id();
          request.profiles                 = duckdb_info->profiles;
          request.storage_version          = static_cast<uint64_t>(
            duckdb_info->storage->GetAttached().GetStorageManager().GetStorageVersion());
          state.pending_insert_delta_jobs.push_back(std::move(request));
          delta_request = std::prev(state.pending_insert_delta_jobs.end());
        }
        for (std::size_t ci = 0; ci < duckdb_info->projected_cols.size(); ++ci) {
          auto const& pc = duckdb_info->projected_cols[ci];
          if (pc.is_rowid) { continue; }
          auto const sidx = pc.storage_idx.GetPrimaryIndex();
          if (std::find(delta_request->union_cols.begin(), delta_request->union_cols.end(), sidx) ==
              delta_request->union_cols.end()) {
            delta_request->union_cols.push_back(sidx);
            delta_request->union_types.push_back(duckdb_info->projected_types[ci]);
          }
        }
      }

      SIRIUS_LOG_INFO("[sirius_scan_manager] assigned pinned entry '{}' to operator '{}'",
                      pinned_name,
                      op->get_operator_id());
      return cached_assignment{op, entry_ptr, std::move(cols), pinned_name, std::move(plan)};
    } catch (duckdb::InterruptException const&) {
      throw;
    } catch (std::exception const& e) {
      if (mvcc_strict) {
        duckdb::ErrorData(e).Throw("[sirius_scan_manager] mvcc-pinned entry '" + pinned_name +
                                   "' matched operator '" + std::to_string(op->get_operator_id()) +
                                   "' but cannot serve from the cache: ");
      }
      // Try another covering pin before falling back to disk. The final assignment determines
      // which pin proofs the hash joins can use.
      SIRIUS_LOG_ERROR(
        "[sirius_scan_manager] pinned entry '{}' cannot serve operator '{}', trying the next: {}",
        pinned_name,
        op->get_operator_id(),
        e.what());
    } catch (...) {
      if (mvcc_strict) { throw; }
      SIRIUS_LOG_ERROR(
        "[sirius_scan_manager] pinned entry '{}' cannot serve operator '{}', trying the next",
        pinned_name,
        op->get_operator_id());
    }
  }
  return std::nullopt;
}

void reserve_cufile_arenas(scan_manager_config const& config,
                           std::span<int const> gpu_ids,
                           bool spills_through_cufile,
                           std::span<std::size_t const> pool_bytes)
{
#ifdef CUCASCADE_HAS_CUFILE
  namespace cufile = cucascade::io::cufile;
  if (config.backend == io_backend::cufile) {
    // Mandatory: the scan context needs it.  Its shape is the scan's alone.
    auto const cfg = config.resolved_cufile(gpu_ids);
    for (int const gpu : cfg.devices) {
      cufile::reserve_arena(gpu, cfg);
      SIRIUS_LOG_INFO(
        "[sirius_scan_manager] reserved the cuFile arena on GPU {} ahead of its memory pool, for "
        "scans: {} MiB outside RMM",
        gpu,
        cfg.arena_bytes() >> 20);
    }
  }
  if (!spills_through_cufile) { return; }
  // Optional: the DISK tier's shared cuFile context runs with cuCascade's defaults and takes the
  // GPU's arena when it covers that shape (the scan's does with the default block).  Otherwise
  // the GPU gets one arena covering both; when that cannot be allocated now, the first spill
  // tries again and spills through io_uring if it fails too.
  auto const spill = cucascade::io::io_config{}.cufile;
  if (config.backend == io_backend::cufile &&
      config.cufile.register_per_slot != spill.register_per_slot) {
    // An arena covering both would be registered the spills' way, which the scan arena does not
    // cover: its replacement would leave the scan context to allocate again after the pools.
    SIRIUS_LOG_WARN(
      "[sirius_scan_manager] cufile.register_per_slot differs from the DISK tier's cuFile context; "
      "no arena is reserved for spills ahead of the memory pools (the first spill through cuFile "
      "takes one, or spills through io_uring)");
    return;
  }
  for (std::size_t i = 0; i < gpu_ids.size(); ++i) {
    int const gpu = gpu_ids[i];
    try {
      // The spills' arena is only worth taking while the GPU's pool, primed with its whole
      // capacity once the arenas are taken, still fits beside what taking it allocates: nothing
      // when the GPU's arena (the scan's) covers the spills, else an arena covering both, which
      // is allocated while the GPU still holds the scan's.
      auto const needed = i < pool_bytes.size() ? cufile::arena_bytes_to_reserve(gpu, spill) : 0;
      if (needed != 0) {
        rmm::cuda_set_device_raii const device{rmm::cuda_device_id{gpu}};
        auto const free = rmm::available_device_memory().first;
        if (free < pool_bytes[i] || free - pool_bytes[i] < needed) {
          SIRIUS_LOG_WARN(
            "[sirius_scan_manager] no cuFile arena is reserved for spills on GPU {}: the {} MiB "
            "it takes would leave {} MiB free, less than its memory pool's {} MiB (the GPU keeps "
            "the arena it has; the first spill through cuFile tries again, and spills through "
            "io_uring if that fails)",
            gpu,
            needed >> 20,
            (free > needed ? free - needed : 0) >> 20,
            pool_bytes[i] >> 20);
          continue;
        }
      }
      cufile::reserve_arena(gpu, spill);
      SIRIUS_LOG_INFO(
        "[sirius_scan_manager] the cuFile arena on GPU {} serves spills too (at least {} MiB "
        "outside RMM)",
        gpu,
        spill.arena_bytes() >> 20);
    } catch (std::exception const& e) {
      SIRIUS_LOG_WARN(
        "[sirius_scan_manager] cannot reserve a cuFile arena for spills on GPU {} ahead of its "
        "memory pool ({}); the first spill through cuFile tries again, and spills through io_uring "
        "if that fails",
        gpu,
        e.what());
    }
  }
#else
  (void)config;
  (void)gpu_ids;
  (void)spills_through_cufile;
  (void)pool_bytes;
#endif
}

}  // namespace sirius::scan_manager
