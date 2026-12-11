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

#include "compressed_scan.hpp"

#include "decompression_pushdown_policy.hpp"
#include "helper/numeric_narrowing.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>

#include <api/simpatico_codegen.hpp>
#include <codegen/selection/selection.hpp>
#include <codegen/util/stream_pool.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <sirius/exception.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius {

bool pushdown_request::empty() const noexcept
{
  return std::all_of(columns.begin(), columns.end(), [](auto const& c) { return c.empty(); });
}

bool pushdown_request::selects_rows() const noexcept
{
  return std::any_of(columns.begin(), columns.end(), [](auto const& c) {
    return c.range.has_value() || !c.membership.empty();
  });
}

namespace {

// Lane submission stays on the calling host thread for per-thread reservation accounting.
constexpr std::size_t kDecodeStreams = 4;

//===----------------------------------------------------------------------===//
// Per-chunk capability probe
//===----------------------------------------------------------------------===//

/// What one column of a chunk can contribute to a filtered decode: the
/// decoder's own probe plus the one thing only this layer knows — whether the
/// dtype is comparable at all.
struct column_capability {
  /// The dtype decodes into a lane the row-selecting kernels can compare as a
  /// signed 64-bit integer. Every unsigned width is excluded: the JIT decode
  /// lane for an N-bit unsigned column is the same-width *signed* C++ type
  /// (see `dtype_to_cxx`), and the range/pair ballot widens that lane to
  /// int64 with a plain `static_cast`, which sign-extends. A stored value
  /// whose top bit is set (e.g. a uint32 above INT32_MAX) would decode to a
  /// negative int64 instead of its true unsigned value, silently corrupting
  /// the ballot for any such row.
  bool comparable_lane = false;
  simpatico::column_decode_caps decode;

  /// True iff the column can evaluate a range conjunct while it decodes.
  [[nodiscard]] bool can_select_rows() const noexcept
  {
    return comparable_lane && decode.can_produce_mask();
  }
};

column_capability probe_column(simpatico::compressed_table const& table, std::size_t column_index)
{
  column_capability capability;
  if (column_index >= table.columns.size()) { return capability; }
  auto const& column = table.columns[column_index];
  switch (column.dtype.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::DECIMAL32:
    case cudf::type_id::DECIMAL64: capability.comparable_lane = true; break;
    default: break;
  }
  auto const* tree = column.plan_tree.get();
  if (tree != nullptr) { capability.decode = simpatico::probe_column(*tree); }
  return capability;
}

//===----------------------------------------------------------------------===//
// Per-chunk pushdown config
//===----------------------------------------------------------------------===//

/// A request narrowed to what one chunk can actually do with it.
struct chunk_pushdown_config {
  /// One selected column's row-restricting bounds after the narrowing.
  struct range_slot {
    /// The scan asked for these bounds.
    bool requested = false;
    /// This chunk will evaluate them while decoding. False with @c requested
    /// true means the conjunct was dropped from the decode — still sound, the
    /// scan's own filter rejects those rows.
    bool selects = false;
    decode_range bounds;
  };

  /// At least one row-restricting conjunct survives on this chunk.
  bool enabled = false;
  /// The decode carries EVERY row-restricting conjunct of the scan's own filter (see
  /// `pushdown_outcome::row_filtered`), so a batch it compacts needs no further filtering.
  bool covers_whole_filter = false;
  std::vector<range_slot> ranges;                     ///< parallel to selected columns
  std::vector<sirius::codegen::decode_route> routes;  ///< parallel to selected columns
};

/// Narrow @p request to what @p table can honour for @p selected_columns.
///
/// A conjunct on a column that cannot evaluate it while decoding is DROPPED (sound: the decode then
/// only under-filters, and the scan's residual filter still runs) and clears `covers_whole_filter`.
/// The config is disabled only when nothing survives.
///
/// @p has_external_selection means the request carries a row-selecting source that is not a range
/// (a dictionary-answered equality or a join filter), which lets the config enable with no range at
/// all. Coverage concerns only the scan's own filter; see `pushdown_outcome::row_filtered`.
chunk_pushdown_config build_chunk_pushdown_config(simpatico::compressed_table const& table,
                                                  std::span<const std::size_t> selected_columns,
                                                  pushdown_request const& request,
                                                  bool has_external_selection)
{
  chunk_pushdown_config config;
  bool const any_range = std::any_of(request.columns.begin(),
                                     request.columns.end(),
                                     [](auto const& c) { return c.range.has_value(); });
  if (!any_range && !has_external_selection) {
    SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
      request.fused_scan.diagnostics,
      "[decompression-pushdown] config: {} column entr(ies), no ranges, no in-place/membership "
      "sources — plain decode",
      request.columns.size());
    return config;
  }
  if (request.columns.size() > selected_columns.size()) {
    throw std::runtime_error(
      "[decompression_pushdown_scan] decode request wider than the projection");
  }

  auto const count = selected_columns.size();
  config.ranges.resize(count);
  config.routes.assign(count, sirius::codegen::decode_route::full);
  for (std::size_t i = 0; i < request.columns.size(); ++i) {
    if (auto const& range = request.columns[i].range) {
      config.ranges[i].requested = true;
      config.ranges[i].bounds    = *range;
    }
  }

  std::size_t selecting_columns = 0;
  std::size_t compactable       = 0;
  bool dropped_conjunct         = false;
  for (std::size_t i = 0; i < count; ++i) {
    auto const capability = probe_column(table, selected_columns[i]);
    auto const physical   = selected_columns[i];
    SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
      request.fused_scan.diagnostics,
      "[decompression-pushdown] config col[{}] physical={} dtype={} route={} comparable_lane={} "
      "range_requested={} range=[{}, {}]",
      i,
      physical,
      physical < table.columns.size() ? type_id_to_name(table.columns[physical].dtype)
                                      : "OUT-OF-RANGE",
      static_cast<int>(capability.decode.compact_route),
      capability.comparable_lane,
      config.ranges[i].requested,
      config.ranges[i].bounds.lo,
      config.ranges[i].bounds.hi);
    config.routes[i] = capability.decode.compact_route;
    if (capability.decode.compact_route != sirius::codegen::decode_route::full) { ++compactable; }
    if (!config.ranges[i].requested) { continue; }
    if (config.ranges[i].bounds.lo > config.ranges[i].bounds.hi) {
      // A provably empty bound (e.g. `x >= 5 AND x <= 3`) is valid SQL that
      // simply selects nothing — sound to drop like any other conjunct this
      // narrowing can't evaluate. Forwarding it to the JIT assembly instead
      // would refuse the WHOLE decode (simpatico_codegen.cpp's `lo > hi`
      // check), abandoning every other source in this request too; dropping
      // it here keeps the rest of the plan on the fast path and leaves the
      // scan's own residual filter to correctly return no rows.
      SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
        request.fused_scan.diagnostics,
        "[decompression-pushdown] config: DROPPING provably empty range conjunct on selected pos "
        "{} (physical {}): [{}, {}]",
        i,
        physical,
        config.ranges[i].bounds.lo,
        config.ranges[i].bounds.hi);
      config.ranges[i].requested = false;
      dropped_conjunct           = true;
      continue;
    }
    if (!capability.can_select_rows()) {
      SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
        request.fused_scan.diagnostics,
        "[decompression-pushdown] config: DROPPING range conjunct on selected pos {} (physical {}) "
        "— the "
        "column cannot evaluate it while decoding (route={} comparable_lane={})",
        i,
        physical,
        static_cast<int>(capability.decode.compact_route),
        capability.comparable_lane);
      config.ranges[i].requested = false;
      dropped_conjunct           = true;
      continue;
    }
    config.ranges[i].selects = true;
    ++selecting_columns;
  }

  if (selecting_columns == 0 && !has_external_selection) {
    SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
      request.fused_scan.diagnostics,
      "[decompression-pushdown] config: no row-selecting source survived — plain decode");
    return {};
  }
  config.enabled = true;
  // A dictionary-answered equality does NOT clear coverage: it is validated
  // up front (simpatico_codegen.cpp's bool8_filters check) and any failure
  // there refuses the whole decode, so one reaching this point is guaranteed
  // applied — an extra guaranteed source only ever removes MORE rows, which
  // cannot make a surviving row stop satisfying the scan's own filter.
  //
  // Join filters do not bear on coverage either way: coverage is a claim about the scan's own
  // filter, which every surviving row satisfies whether or not a join filter ran. One that ran
  // removed only rows the join rejects; one that declined on this batch or was dropped by the probe
  // cap (fused_scan_max_membership_sources) left such rows for the join to reject.
  config.covers_whole_filter =
    request.ranges_cover_whole_filter && !dropped_conjunct && selecting_columns > 0;
  SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
    request.fused_scan.diagnostics,
    "[decompression-pushdown] config ENABLED: {} row-selecting range column(s), "
    "external_sources={}, {}/{} column(s) decode compacted, covers_whole_filter={}",
    selecting_columns,
    has_external_selection,
    compactable,
    count,
    config.covers_whole_filter);
  return config;
}

//===----------------------------------------------------------------------===//
// Mechanism
//===----------------------------------------------------------------------===//

/// The in-place equality answers of @p request, padded to @p count so they line
/// up 1:1 with the columns being decoded. Empty when nothing is asked for,
/// which lets callers stay on the plain decompress overload.
std::vector<simpatico::decode_predicate> to_decode_predicates(pushdown_request const& request,
                                                              std::size_t count)
{
  bool const any = std::any_of(request.columns.begin(), request.columns.end(), [](auto const& c) {
    return !c.equals_any.empty();
  });
  if (!any) { return {}; }
  if (request.columns.size() > count) {
    throw std::runtime_error(
      "[decompression_pushdown_scan] decode request wider than the projection");
  }
  std::vector<simpatico::decode_predicate> predicates(count);
  for (std::size_t i = 0; i < request.columns.size(); ++i) {
    predicates[i].equals_any = request.columns[i].equals_any;
  }
  return predicates;
}

/// One row-selecting source: a conjunct the decode evaluates in wave 1 to
/// produce one mask, whatever kind it is. Collecting all four kinds into one
/// list means the source count, the cap and the ordering are each computed
/// once, rather than per kind with rules that can drift apart.
struct selection_source {
  enum class kind : std::uint8_t { range, equality, membership };

  kind what                     = kind::range;
  std::size_t column            = 0;        ///< the source column
  membership_probe const* probe = nullptr;  ///< membership only

  /// Ascending EXPECTED keep-rate: the scarce mask slots go to the strongest
  /// source first, regardless of kind.
  ///
  /// Only the join filters carry a real signal (their kind rank, then the
  /// build-side key count). A range or equality conjunct has no
  /// statistics behind it, but it is exact and costs no probe launch, so it
  /// sorts ahead of every join filter and otherwise keeps request order — the
  /// same order they were emitted in before this list existed.
  [[nodiscard]] std::pair<int, std::uint64_t> order_key() const noexcept
  {
    if (what != kind::membership) { return {-1, 0}; }
    // 0 = unknown key count: sort after known counts within the same kind.
    return {probe->selectivity_rank,
            probe->num_keys == 0 ? std::numeric_limits<std::uint64_t>::max() : probe->num_keys};
  }
};

/// The most row-selecting sources one decode can carry. Beyond it the request
/// is structurally impossible and the round-trip is skipped.
constexpr std::size_t kMaxSelectionSources = 8;

/// Every membership probe the request carries, including any on columns past the decode's
/// selection.
std::size_t requested_membership_probes(pushdown_request const& request) noexcept
{
  std::size_t count = 0;
  for (auto const& column : request.columns) {
    count += column.membership.size();
  }
  return count;
}

/// The rows a filtered decode kept, as ascending chunk-local INT32 positions.
///
/// The selection wave already holds the answer: the tier-B route materialized
/// the index list to gather by, and every other route left the counted mask it
/// balloted. So this either wraps a buffer that exists or expands one, never
/// re-derives the selection.
///
/// Returns null when the result cannot account for its survivors exactly — an
/// uncounted mask, or a count the buffers do not cover. A caller that asked for
/// the positions must treat that as a refusal rather than as "no rows dropped".
[[nodiscard]] std::unique_ptr<cudf::column> survivor_positions(
  sirius::codegen::scan_filter_result& result,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (result.survivor_count < 0) { return nullptr; }
  auto const count = static_cast<cudf::size_type>(result.survivor_count);
  auto column      = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                          count,
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          cudf::memory_resources{mr, mr});
  if (count == 0) { return column; }
  auto* out       = column->mutable_view().data<std::int32_t>();
  auto const need = static_cast<std::size_t>(count) * sizeof(std::int32_t);
  if (result.row_indices.size() >= need) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      out, result.row_indices.data(), need, cudaMemcpyDeviceToDevice, stream.get()));
    return column;
  }
  if (result.mask_words.size() == 0 || result.chunk_offsets.size() == 0) { return nullptr; }
  auto mask = result.view();
  sirius::codegen::mask_to_row_indices(mask, out, stream);
  return column;
}

/// Decompress @p selected columns of @p chunk with @p request applied during
/// the decode. Returns a null table when the attempt is declined here
/// (nothing to configure, shape checks) or when the assembly refuses — the
/// caller then decodes plainly. @p outcome reports what a non-null return did.
///
/// An in-place equality answer survives EVERY outcome: whether the pushdown
/// decode applies or falls back internally, the column's slot carries the BOOL8
/// answer (compacted to the surviving rows when the decode compacted), so the
/// scan's residual filter reads a boolean instead of re-comparing strings.
///
/// @p keep_mask is one additional AND source, keeping a masked chunk compactable.
std::unique_ptr<cudf::table> decompress_with_pushdown(simpatico::compressed_table const& chunk,
                                                      std::span<const std::size_t> selected,
                                                      pushdown_request const& request,
                                                      decode_visibility_mask const& keep_mask,
                                                      std::span<const ::cuda::stream_ref> lanes,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr,
                                                      pushdown_outcome& outcome)
{
  // The conjuncts the chunk's compression plans cannot influence: an equality
  // answered off a dictionary, and the join filters. Collected first because
  // planning needs to know they exist — they let a chunk with no usable range
  // still be worth filtering.
  std::vector<selection_source> sources;
  for (std::size_t i = 0; i < request.columns.size() && i < selected.size(); ++i) {
    if (!request.columns[i].equals_any.empty()) {
      sources.push_back({selection_source::kind::equality, i});
    }
    for (auto const& probe : request.columns[i].membership) {
      sources.push_back({selection_source::kind::membership, i, &probe});
    }
  }

  auto const config = build_chunk_pushdown_config(chunk, selected, request, !sources.empty());
  if (!config.enabled) { return nullptr; }

  // Then the conjuncts planning just decided this chunk can evaluate.
  for (std::size_t i = 0; i < config.ranges.size(); ++i) {
    if (config.ranges[i].selects) { sources.push_back({selection_source::kind::range, i}); }
  }

  if (sources.size() > kMaxSelectionSources ||
      chunk.num_rows() > std::numeric_limits<std::int32_t>::max()) {
    SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
      request.fused_scan.diagnostics,
      "[decompression-pushdown] declined on shape ({} row-selecting sources, {} rows) — plain "
      "decode",
      sources.size(),
      chunk.num_rows());
    return nullptr;
  }

  // Strongest first. The decode keeps a PREFIX when it cannot carry every
  // source, so this order decides which ones survive.
  std::stable_sort(sources.begin(), sources.end(), [](auto const& a, auto const& b) {
    return a.order_key() < b.order_key();
  });

  sirius::codegen::scan_filter_request wave_request;
  wave_request.enable_fused_scan_filter = request.enable_fused_scan_filter;
  wave_request.fused_scan               = request.fused_scan;
  wave_request.routes.reserve(selected.size());
  for (std::size_t i = 0; i < selected.size(); ++i) {
    wave_request.routes.push_back(config.routes[i]);
  }
  // A pure-filter column is dead once this decode carries the scan's whole filter -- exactly the
  // condition row_filtered is set under below -- so only the output prefix is delivered.
  if (config.covers_whole_filter && request.output_prefix_width &&
      *request.output_prefix_width < selected.size()) {
    wave_request.delivered_prefix = *request.output_prefix_width;
  }
  std::string order_echo;
  // membership_probe::tag of each wave_request.membership_filters entry.
  std::vector<std::size_t> membership_tags;
  for (auto const& source : sources) {
    switch (source.what) {
      case selection_source::kind::range: {
        auto const& slot = config.ranges[source.column];
        wave_request.filters.push_back({source.column, {slot.bounds.lo, slot.bounds.hi}});
        order_echo += " range(c" + std::to_string(source.column) + ")";
        break;
      }
      case selection_source::kind::equality:
        wave_request.bool8_filters.push_back(
          {source.column, request.columns[source.column].equals_any});
        order_echo += " equality(c" + std::to_string(source.column) + ")";
        break;
      case selection_source::kind::membership:
        wave_request.membership_filters.push_back({source.column, source.probe->probe});
        membership_tags.push_back(source.probe->tag);
        order_echo += " join(c" + std::to_string(source.column) + ",rank " +
                      std::to_string(source.probe->selectivity_rank) + ")";
        break;
    }
  }
  SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
    request.fused_scan.diagnostics,
    "[decompression-pushdown] wave-1 sources, ascending expected keep:{}",
    order_echo);
  wave_request.source_generation  = request.membership_generation;
  wave_request.measure_membership = request.membership_measurement.measure;
  wave_request.output_types.assign(
    request.output_types.begin(),
    request.output_types.begin() + std::min(request.output_types.size(), selected.size()));
  // Safe as a raw pointer: the source representation owns the words, and
  // decompress_scan_filter synchronizes on every return path.
  if (keep_mask.has_mask()) {
    wave_request.keep_mask_words = keep_mask.words.get();
    wave_request.keep_mask_rows  = static_cast<std::int64_t>(keep_mask.row_count);
  }

  sirius::codegen::scan_filter_result result;
  auto table =
    simpatico::decompress_scan_filter(chunk, selected, wave_request, result, lanes, stream, mr);
  // Rebind selection buffers so their deallocation follows the caller's stream ordering.
  result.set_stream(stream);
  // row_filtered only when the decode carried every conjunct of the scan's own filter: a partially
  // applied request must leave the batch untagged so the scan evaluates the residual (re-checking
  // already-applied conjuncts on the surviving rows is idempotent).
  if (result.status == sirius::codegen::scan_filter_status::declined_unselective) {
    outcome.selection_unprofitable = true;
  } else if (result.applied && config.covers_whole_filter) {
    outcome.row_filtered                = true;
    outcome.filter_only_columns_dropped = wave_request.delivered_prefix.has_value();
  }
  auto const expected_width =
    outcome.filter_only_columns_dropped ? *wave_request.delivered_prefix : selected.size();
  if (static_cast<std::size_t>(table->num_columns()) != expected_width) {
    throw sirius::internal_exception(
      "[decompression_pushdown_scan] the decode returned {} column(s), expected {} "
      "(filter_only_columns_dropped={})",
      table->num_columns(),
      expected_width,
      outcome.filter_only_columns_dropped);
  }
  // Rows were dropped whenever the filtered decode applied, whether or not it
  // carried the whole filter. A consumer that addresses the chunk by position
  // needs that fact separately from row_filtered, and it must be reported even
  // when the positions themselves were not asked for — otherwise "not asked"
  // and "nothing dropped" look the same.
  outcome.compacted = result.applied;
  if (result.applied && request.report_survivors) {
    outcome.survivor_rows = survivor_positions(result, stream, mr);
  }
  // Every equality the request carried was ANDed into the batch mask before
  // wave 2 ran, so on an applied decode the surviving rows already satisfy
  // them. On any other outcome the equality answers come from the plain
  // predicated rerun, which drops no rows.
  outcome.predicates_enforced     = result.applied && !wave_request.bool8_filters.empty();
  outcome.visibility_mask_applied = result.keep_mask_applied;
  // Only an applied decode returns the probes' survivors; any other outcome returns every row.
  outcome.membership_skipped = !wave_request.membership_filters.empty() &&
                               (!result.applied || result.membership_probes_applied == 0);
  if (result.membership_rows_in >= 0 && result.membership_rows_out >= 0) {
    // A probe the decoder capped or declined did not filter these rows, so the ratio describes
    // the whole requested set only when every probe ran.
    outcome.membership_keep = pushdown_outcome::membership_keep_observation{
      .generation  = request.membership_generation,
      .rows_before = static_cast<std::size_t>(result.membership_rows_in),
      .rows_after  = static_cast<std::size_t>(result.membership_rows_out),
      .complete    = request.membership_measurement.complete &&
                  result.membership_probes_applied == wave_request.membership_filters.size() &&
                  wave_request.membership_filters.size() == requested_membership_probes(request)};
    for (std::size_t m = 0; m < result.membership_probe_rows.size(); ++m) {
      auto const& rows = result.membership_probe_rows[m];
      if (rows.rows_in < 0) { continue; }
      outcome.membership_keep->probes.push_back(
        {.tag         = membership_tags[m],
         .rows_before = static_cast<std::size_t>(rows.rows_in),
         .rows_after  = static_cast<std::size_t>(rows.rows_out)});
    }
    SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
      request.fused_scan.diagnostics,
      "[decompression-pushdown] join filters kept {}/{} rows ({} of {} probe(s) ran, complete={})",
      outcome.membership_keep->rows_after,
      outcome.membership_keep->rows_before,
      result.membership_probes_applied,
      requested_membership_probes(request),
      outcome.membership_keep->complete);
  }
  SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
    request.fused_scan.diagnostics,
    "[decompression-pushdown] decode {} (status={} generation={}): ranges={} equalities={} "
    "join_filters={} survivors={}/{} column(s)={} covers_whole_filter={} row_filtered={} "
    "selection_unprofitable={} filter_only_columns_dropped={}",
    result.applied ? "APPLIED" : "NOT applied (plain output)",
    static_cast<int>(result.status),
    result.source_generation,
    wave_request.filters.size(),
    wave_request.bool8_filters.size(),
    wave_request.membership_filters.size(),
    result.survivor_count,
    result.num_rows,
    table->num_columns(),
    config.covers_whole_filter,
    outcome.row_filtered,
    outcome.selection_unprofitable,
    outcome.filter_only_columns_dropped);
  return table;
}

/// Whether @p request asks the decode to return a column as a DICTIONARY32 carrier.
bool requests_dictionary_output(pushdown_request const& request)
{
  return std::ranges::any_of(request.output_types, [](auto const& type) {
    return type && type->id() == cudf::type_id::DICTIONARY32;
  });
}

}  // namespace

//===----------------------------------------------------------------------===//
// decompression_pushdown_scan
//===----------------------------------------------------------------------===//

std::shared_ptr<const decompression_pushdown_scan>
decompression_pushdown_scan::without_row_selection() const
{
  pushdown_request narrowed;
  narrowed.enable_fused_scan_filter = _request.enable_fused_scan_filter;
  narrowed.fused_scan               = _request.fused_scan;
  narrowed.columns.reserve(_request.columns.size());
  for (auto const& column : _request.columns) {
    narrowed.columns.push_back({column.equals_any, std::nullopt, {}});
  }
  narrowed.output_types = _request.output_types;
  if (narrowed.empty() && narrowed.enable_fused_scan_filter && !narrowed.fused_scan.diagnostics &&
      !requests_dictionary_output(narrowed)) {
    return nullptr;
  }
  narrowed.row_selection_disabled = true;
  narrowed.report_survivors       = _request.report_survivors;
  return std::make_shared<const decompression_pushdown_scan>(std::move(narrowed));
}

std::shared_ptr<const decompression_pushdown_scan> decompression_pushdown_scan::with_output_types(
  std::vector<std::optional<cudf::data_type>> output_types) const
{
  auto refreshed         = _request;
  refreshed.output_types = std::move(output_types);
  return std::make_shared<const decompression_pushdown_scan>(std::move(refreshed));
}

std::shared_ptr<const decompression_pushdown_scan>
decompression_pushdown_scan::with_survivor_reporting() const
{
  auto refreshed             = _request;
  refreshed.report_survivors = true;
  return std::make_shared<const decompression_pushdown_scan>(std::move(refreshed));
}

std::shared_ptr<const decompression_pushdown_scan>
decompression_pushdown_scan::with_membership_probes(
  std::vector<std::vector<membership_probe>> probes,
  std::uint64_t generation,
  membership_measurement_request measurement) const
{
  auto refreshed = _request;
  if (refreshed.columns.size() < probes.size()) { refreshed.columns.resize(probes.size()); }
  for (std::size_t i = 0; i < refreshed.columns.size(); ++i) {
    refreshed.columns[i].membership =
      i < probes.size() ? std::move(probes[i]) : std::vector<membership_probe>{};
  }
  refreshed.membership_generation  = generation;
  refreshed.membership_measurement = measurement;
  return std::make_shared<const decompression_pushdown_scan>(std::move(refreshed));
}

std::shared_ptr<const decompression_pushdown_scan> decompression_pushdown_scan::for_chunk(
  simpatico::compressed_table const& chunk, std::span<const std::size_t> selected) const
{
  // Non-dictionary BOOL8 requests disable fused row filtering, so retain only dictionary
  // predicates.
  auto narrowed  = _request;
  bool any_asked = false;
  for (std::size_t i = 0; i < narrowed.columns.size(); ++i) {
    auto& column = narrowed.columns[i];
    if (!column.equals_any.empty() &&
        (i >= selected.size() || !probe_column(chunk, selected[i]).decode.can_answer_equality)) {
      column.equals_any.clear();
    }
    any_asked = any_asked || !column.empty();
  }
  // A dictionary output changes even a plain decode.
  if (!any_asked && narrowed.enable_fused_scan_filter && !narrowed.fused_scan.diagnostics &&
      !requests_dictionary_output(narrowed)) {
    return nullptr;
  }
  return std::make_shared<const decompression_pushdown_scan>(std::move(narrowed));
}

decompression_pushdown_scan::compaction_forecast decompression_pushdown_scan::forecast_compaction(
  simpatico::compressed_table const& chunk, std::span<const std::size_t> selected) const
{
  compaction_forecast forecast{};
  if (!_request.enable_fused_scan_filter) { return forecast; }
  if (_request.row_selection_disabled) { return forecast; }
  if (!_request.ranges_cover_whole_filter) { return forecast; }

  // Count every source the real decode would carry into wave 1 (range +
  // equality + one entry per membership probe, mirroring
  // decompress_with_pushdown's `sources` list — a range not yet known to
  // survive planning is counted too, which only makes this conservative)
  // against kMaxSelectionSources: beyond it the real decode declines
  // outright and falls back to the full envelope, which this forecast must
  // not under-reserve for.
  std::size_t total_sources = 0;
  bool any_range            = false;
  for (auto const& column : _request.columns) {
    if (column.range.has_value()) {
      any_range = true;
      ++total_sources;
    }
    if (!column.equals_any.empty()) { ++total_sources; }
    total_sources += column.membership.size();
  }
  if (!any_range) { return forecast; }
  if (total_sources > kMaxSelectionSources) { return forecast; }

  // Mirrors the planning above: every column this projection decodes must come
  // back compacted, else the decode runs plain and the caller must reserve the
  // full envelope. A column decoded through a dictionary gather also lifts the
  // selectivity ceiling — that shape wins at every selectivity, so the decode
  // never gives compaction up for it; str_split is unbounded the same way,
  // since one surviving row's string length is not bounded by how many rows
  // survive. Neither lets the reservation shrink below the full envelope.
  bool any_unbounded     = false;
  bool any_mask_producer = false;
  for (std::size_t i = 0; i < selected.size(); ++i) {
    auto const index = selected[i];
    if (index >= chunk.columns.size()) { return forecast; }
    auto const& plan_tree = chunk.columns[index].plan_tree;
    if (!plan_tree) { return forecast; }
    auto const capability = simpatico::probe_column(*plan_tree);
    auto const route      = capability.compact_route;
    if (route == sirius::codegen::decode_route::full) { return forecast; }
    any_unbounded = any_unbounded || route == sirius::codegen::decode_route::dict_codes ||
                    route == sirius::codegen::decode_route::str_split;
    // A range conjunct on this column can only drive compaction if this
    // column's own plan can PRODUCE the mask (bitpack_mask); delta_mask,
    // dict_codes and str_split can only CONSUME an already-produced one —
    // see column_decode_caps::can_produce_mask. Without at least one
    // mask-producing range column, planning drops every range conjunct and
    // the decode never compacts at all.
    if (i < _request.columns.size() && _request.columns[i].range.has_value() &&
        capability.can_produce_mask()) {
      any_mask_producer = true;
    }
  }
  if (!any_mask_producer) { return forecast; }
  forecast.compacts          = true;
  forecast.survivors_bounded = !any_unbounded;
  forecast.max_surviving_fraction =
    any_unbounded ? 1.0 : std::min(1.0, _request.fused_scan.max_selectivity);
  return forecast;
}

//===----------------------------------------------------------------------===//
// Entry point
//===----------------------------------------------------------------------===//

decompress_result decompress_chunk(
  simpatico::compressed_table const& chunk,
  std::span<const std::size_t> selected,
  decompression_pushdown_scan const* scan,
  decode_visibility_mask const& keep_mask,
  cucascade::memory::memory_space const& space,
  cucascade::memory::reservation_aware_resource_adaptor::AllocationTrackingScope tracking_scope,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  decompress_result out;
  static pushdown_request const no_request;
  auto const& request = scan != nullptr ? scan->request() : no_request;

  auto const predicates = to_decode_predicates(request, selected.size());
  SIRIUS_DECOMPRESSION_PUSHDOWN_DIAG(
    request.fused_scan.diagnostics,
    "[decompression-pushdown] chunk: columns={} equalities={} request_empty={}",
    selected.size(),
    predicates.size(),
    request.empty());

  if (space.get_tier() != cucascade::memory::Tier::GPU ||
      space.get_device_id() != rmm::get_current_cuda_device().value()) {
    throw std::logic_error(
      "decompress_chunk: the memory space is not a GPU space on the current device");
  }
  if (space.get_memory_resource_of<cucascade::memory::Tier::GPU>() == nullptr) {
    throw std::logic_error("decompress_chunk: missing GPU reservation allocator");
  }
  // Per-stream reservations require the caller's stream; per-thread reservations cover auxiliary
  // lanes. Count mask sources as well as output columns so multiple filters on one column can run
  // concurrently.
  std::size_t lane_count = 1;
  if (tracking_scope ==
      cucascade::memory::reservation_aware_resource_adaptor::AllocationTrackingScope::PER_THREAD) {
    std::size_t mask_sources = 0;
    if (!request.empty() && !request.row_selection_disabled) {
      for (auto const& entry : request.columns) {
        mask_sources +=
          (entry.range ? 1 : 0) + (entry.equals_any.empty() ? 0 : 1) + entry.membership.size();
      }
    }
    lane_count =
      std::clamp<std::size_t>(std::max(selected.size(), mask_sources), 1, kDecodeStreams);
  }

  auto all_lanes = [stream]<std::size_t... I>(std::index_sequence<I...>) {
    return std::array<::cuda::stream_ref, kDecodeStreams>{((void)I, stream)...};
  }(std::make_index_sequence<kDecodeStreams>{});
  if (lane_count > 1) {
    auto& pool = simpatico::thread_device_stream_pool(kDecodeStreams);
    if (pool.streams.size() < lane_count) {
      throw std::logic_error("decompress_chunk: decode pool has too few streams");
    }
    // Order lane reads after input writes queued on the caller's stream.
    auto const inputs_ready = stream.record_event();
    for (std::size_t i = 0; i < lane_count; ++i) {
      all_lanes[i] = ::cuda::stream_ref{pool.streams[i]};
      all_lanes[i].wait(inputs_ready);
    }
  }
  std::span<const ::cuda::stream_ref> const lanes{all_lanes.data(), lane_count};
  // A visibility mask can still participate in pushdown when scan row selection is disabled.
  // If no supported filter source remains, the ordinary decode leaves the mask for the scan to
  // apply.
  bool const has_pushdown =
    (!request.empty() && !request.row_selection_disabled) || keep_mask.has_mask();
  if (has_pushdown) {
    out.table =
      decompress_with_pushdown(chunk, selected, request, keep_mask, lanes, stream, mr, out.outcome);
  }
  if (!out.table) {
    // The plain decode below applies no join filter.
    out.outcome.membership_skipped = requested_membership_probes(request) > 0;
    // Only a DICTIONARY32 entry changes a plain decode; widening targets apply to compacted ones.
    auto const requested     = std::min(request.output_types.size(), selected.size());
    auto const is_dictionary = [&](std::size_t i) {
      return request.output_types[i] &&
             request.output_types[i]->id() == cudf::type_id::DICTIONARY32;
    };
    static_assert(
      simpatico::dictionary_output_max_keys_bytes == sirius::dictionary_carrier_max_keys_bytes,
      "a pin plans the dictionary carriers its decode returns");
    if (std::ranges::any_of(std::views::iota(std::size_t{0}, requested), is_dictionary)) {
      std::vector<std::optional<cudf::data_type>> dictionary_outputs(selected.size());
      for (std::size_t i = 0; i < requested; ++i) {
        if (is_dictionary(i)) { dictionary_outputs[i] = request.output_types[i]; }
      }
      out.table = simpatico::decompress(chunk, selected, predicates, dictionary_outputs, lanes, mr);
    } else {
      out.table = predicates.empty()
                    ? simpatico::decompress(chunk, selected, lanes, mr)
                    : simpatico::decompress(chunk, selected, predicates, lanes, mr);
    }
  }
  // An active equality directive yields BOOL8 on every path — the filtered decode and the plain
  // rerun alike — so the substituted positions are exactly the active entries the decoded table
  // still holds (a filter-only column past the delivered prefix is not in it, and neither is its
  // answer).
  auto const width = static_cast<std::size_t>(out.table->num_columns());
  for (std::size_t i = 0; i < predicates.size() && i < width; ++i) {
    if (predicates[i].active()) { out.outcome.predicate_columns.push_back(i); }
  }
  return out;
}

}  // namespace sirius
