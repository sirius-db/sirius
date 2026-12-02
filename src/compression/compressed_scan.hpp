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

#pragma once

#include "simpatico_codegen/src/codegen/selection/decompression_pushdown_policy.hpp"

#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cudf {
class column;
class column_view;
class table;
}  // namespace cudf

namespace simpatico {
class compressed_table;
}  // namespace simpatico

namespace cucascade::memory {
class memory_space;
}  // namespace cucascade::memory

namespace sirius {

//===----------------------------------------------------------------------===//
// Decoding a compressed chunk under a scan's filter
//===----------------------------------------------------------------------===//
//
// A scan can hand the decompressor its row filter instead of evaluating it
// afterwards. Where a column's compression plan allows it, the filter is
// answered from the compressed form and the surviving rows are written out
// already compacted, so the rows a filter rejects are never fully decoded.
//
// This header is the whole boundary between the scan and that machinery. The
// scan says what it wants (@ref pushdown_request, built from its pushed-down
// filter by @c sirius::op::analyze_scan_filters), the decoder answers with what
// it managed to do (@ref pushdown_outcome). Which parts of the request a given
// chunk can honour is decided per chunk, inside — the scan never inspects a
// compression plan and never names a kernel.
//
// The query's enable_fused_scan_filter policy travels with each request;
// when disabled every request is simply left unapplied, which is
// indistinguishable from an ordinary decompress.

/// Inclusive bounds in the DECODED integer domain — the values a decoder
/// reconstructs: DATE → stored day count, DECIMAL → unscaled integer at the
/// *column's* scale, plain integers as-is. @c lo > @c hi is a provably empty
/// range (e.g. an equality against a constant the column's scale cannot
/// represent) and legitimately selects nothing.
struct decode_range {
  std::int64_t lo = 0;
  std::int64_t hi = 0;
};

/// Type-erased set-membership test for a dynamic join filter: evaluates the
/// published device structure (small in-list / hash set / Bloom) over a decoded
/// key column and returns a BOOL8 keep-mask. The closure co-owns the filter for
/// the call's duration and must enqueue only on the handed stream.
///
/// The second argument is an OPTIONAL prior keep-mask over the key column's rows — packed
/// 1 bit/row (bit `row % 32` of word `row / 32`, 1 = keep), or null. A hint the probe may
/// ignore: its result is ANDed with that same mask by the caller.
using membership_probe_fn =
  std::function<std::unique_ptr<cudf::column>(cudf::column_view const&,
                                              std::uint32_t const*,
                                              ::cuda::stream_ref,
                                              rmm::device_async_resource_ref)>;

/// One membership test plus the signal used to order it.
///
/// The decoder can only carry a bounded number of filters into one decode, and
/// it keeps a prefix of the list, so the caller ranks by ascending EXPECTED
/// keep-rate — strongest first. Best static signals, in priority order:
///   @c selectivity_rank — 0 = small in-list, 1 = hash in-list set, 2 = Bloom
///   (the set forms are exact; a Bloom filter over-keeps by construction);
///   255 = unknown, ordered last.
///   @c num_keys — build-side key count where the filter exposes it (fewer ⇒
///   stronger); 0 = unknown. Ties keep publication order.
struct membership_probe {
  membership_probe_fn probe;
  std::uint8_t selectivity_rank = 255;
  std::uint64_t num_keys        = 0;
  /// Echoed with this probe's own keep ratio
  /// (@ref pushdown_outcome::membership_keep_observation::probes), so the caller can tell which
  /// filter it measured.
  std::size_t tag = 0;
};

/// One chunk's MVCC visibility mask: ceil(row_count / 32) packed words in cuDF bitmask
/// convention (bit `row % 32` of word `row / 32`, 1 = keep). Bits past @ref row_count
/// must be zero — the decode's tail-zero invariant depends on it.
struct decode_visibility_mask {
  std::shared_ptr<const std::uint32_t[]> words;
  std::size_t row_count = 0;

  [[nodiscard]] bool has_mask() const noexcept { return words != nullptr; }
};

/// Whether a decode should report how many rows its join filters kept.
///
/// A scan asks while it is still deciding whether its join filters are worth applying, or which of
/// them are. Measuring adds a few counting kernels to the decode, but no host synchronization.
struct membership_measurement_request {
  /// Report the keep ratios on @ref pushdown_outcome::membership_keep.
  bool measure = false;
  /// The membership probes are every dynamic filter the scan would otherwise apply after decode,
  /// so a measurement covering every probe describes the whole set.
  bool complete = false;
};

/// What one scan asks the decoder to do to one chunk.
///
/// Immutable once built and shared by every batch; per-batch variations (a
/// fresher join-filter set, or dropping the row selection once measured
/// unprofitable) are made by copy — see @ref decompression_pushdown_scan.
struct pushdown_request {
  /// Query-local master policy; retained even when this request has no predicates.
  bool enable_fused_scan_filter = true;
  sirius::codegen::fused_scan_policy fused_scan;
  /// One selected column's share of the filter. Entries are parallel to the
  /// column list the decode is asked for; a shorter vector leaves the tail
  /// unfiltered.
  struct column_entry {
    /// Non-empty ⇒ this column's whole filter is `value IN {…}` over string
    /// constants, and the column is never projected. A dictionary-rooted plan
    /// answers it off its key set, so the column arrives as the BOOL8 ANSWER
    /// rather than its declared type (see @ref pushdown_outcome::predicate_columns).
    std::vector<std::string> equals_any;
    /// Set ⇒ this column's whole filter is `value [NOT] LIKE like` instead, answered the same
    /// way by a str_split over `onpair_strings` chars. Such a chunk decodes plainly: the fused
    /// row selection carries no LIKE source.
    std::optional<std::string> like;
    bool like_negated = false;
    /// Row-restricting bounds on this column, evaluated while it decodes.
    std::optional<decode_range> range;
    /// Join filters to test this column against while it decodes. Dynamic:
    /// snapshotted per batch, since builds publish mid-scan.
    std::vector<membership_probe> membership;

    [[nodiscard]] bool empty() const noexcept
    {
      return equals_any.empty() && !like.has_value() && !range.has_value() && membership.empty();
    }
  };

  std::vector<column_entry> columns;

  /// Version of the dynamic filter set the @c membership probes were taken
  /// from (0 = none). Echoed back on the outcome so a scan that stopped using
  /// the request can reconsider when a tighter set arrives.
  std::uint64_t membership_generation = 0;

  /// Types the scan restores each slot to (parallel to @c columns), or empty. A compacted decode
  /// may write a slot directly in its restore type, saving the scan's widening cast (see
  /// @ref decompression_pushdown_scan::with_output_types).
  std::vector<std::optional<cudf::data_type>> output_types;
  /// Whether the decode reports the @c membership probes' keep ratio. Replaced together with the
  /// probes.
  membership_measurement_request membership_measurement;

  /// True iff the @c range entries are the scan's WHOLE row-restricting
  /// filter. Only then can a chunk come back needing no filter at all; a
  /// partial request always leaves a residual for the scan to evaluate.
  bool ranges_cover_whole_filter = false;

  /// Set by @ref decompression_pushdown_scan::without_row_selection. Refuses
  /// the compacting decode outright, regardless of what sources this request
  /// still carries: an equality answer alone is sufficient to drive
  /// compaction (its ballot feeds the same combined mask as a range or
  /// membership source), and a later per-batch refresh (join filters
  /// publishing mid-scan) can repopulate @c membership on a copy of this
  /// request after row selection was deliberately dropped. Neither may
  /// silently re-enable compaction, so the refusal is a sticky property of
  /// the request rather than something inferred from which fields are empty
  /// — it survives @ref decompression_pushdown_scan::for_chunk and
  /// @ref decompression_pushdown_scan::with_membership_probes, both of which
  /// copy it along with everything else.
  bool row_selection_disabled = false;

  /// The scan reads VALUES only from slots [0, output_prefix_width); the slots after them are
  /// pure-filter columns, read only by the scan's filter. Set only when it lies in [1,
  /// columns.size()); unset means every slot is read. Static knowledge about the projection: it
  /// adds no conjunct and counts towards neither @ref empty nor @ref selects_rows.
  std::optional<std::size_t> output_prefix_width;

  /// Ask the decode to hand back the positions of the rows it kept, as
  /// ascending chunk-local indices (@ref pushdown_outcome::survivor_rows).
  ///
  /// Set only by a scan carrying a late-materialization deferral: its rowid
  /// addresses the pinned chunk, and a compacted batch no longer holds that
  /// chunk's rows in order. Costs one index-list expansion of the selection
  /// mask the decode already built, plus 4 bytes per surviving row; off, the
  /// decode does neither.
  bool report_survivors = false;

  [[nodiscard]] bool empty() const noexcept;
  /// True iff any entry asks for rows to be DROPPED (as opposed to a column
  /// being answered in place, which changes no row count).
  [[nodiscard]] bool selects_rows() const noexcept;
};

/**
 * @brief What the decode did to a batch, beyond producing its columns.
 *
 * Facts the decoder knows exactly and the scan would otherwise have to infer.
 * Carried as a value so it survives copying and can grow a field without
 * growing a class.
 */
struct pushdown_outcome {
  /// The decode applied the scan's ENTIRE row filter and every column is
  /// compacted to the surviving rows, so the scan can skip filtering
  /// altogether and only project.
  ///
  /// The scan's filter is its own pushed-down filter. Join filters
  /// (`pushdown_request::column_entry::membership`) are not part of it: they are optional, so
  /// whether any of them ran on a batch does not bear on this flag.
  ///
  /// A partially applied request must leave this false: the residual conjuncts
  /// still have to run, and re-checking already-applied ones on the surviving
  /// rows is idempotent.
  bool row_filtered = false;

  /// The decode measured too many surviving rows for compaction to pay for
  /// itself and produced the ordinary full-width columns instead (NOT
  /// row-filtered).
  ///
  /// Selectivity is near-uniform across one scan's batches (chunks are
  /// unclustered), so one such batch predicts the rest: the scan drops the row
  /// selection from its remaining batches and stops paying for the attempt.
  bool selection_unprofitable = false;

  /// Positions in the decoded table delivered as a BOOL8 predicate RESULT
  /// rather than the column's declared type (see
  /// @ref pushdown_request::column_entry::equals_any).
  ///
  /// Reported because the decoder knows it exactly. The alternative — the scan
  /// re-deriving it per batch by testing each candidate column for
  /// type_id::BOOL8 — is only unambiguous while candidates are VARCHAR-only;
  /// the day the substitution covers numeric or boolean equality, a genuine
  /// BOOL8 column becomes indistinguishable from a substituted one.
  std::vector<std::size_t> predicate_columns;

  /// The decode also APPLIED those answers to the rows: every equality it
  /// answered was folded into the row selection, so the surviving rows already
  /// satisfy those conjuncts and the scan can drop them from its residual
  /// rather than AND the answer back in.
  ///
  /// False when the filtering declined and the columns came back through the
  /// plain predicated decode instead — the answers are there, but no row was
  /// dropped for them, so the scan must still evaluate them.
  bool predicates_enforced = false;

  /// The decode ANDed the chunk's @ref decode_visibility_mask into its selection, so the
  /// scan must not re-apply it: a positional mask over a compacted batch selects wrongly.
  bool visibility_mask_applied = false;

  /// The decoded table holds only the request's leading @ref pushdown_request::output_prefix_width
  /// columns: the pure-filter columns after them were tested while decoding but never delivered.
  /// Set only together with @ref row_filtered, which is what makes their absence safe -- no
  /// residual filter is left to read them.
  bool filter_only_columns_dropped = false;

  /// How many rows the join filters kept, for a request that asked
  /// (@ref pushdown_request::membership_measurement). Empty when the decode evaluated none of
  /// its join filters, for example because it declined the request.
  struct membership_keep_observation {
    /// @ref pushdown_request::membership_generation of the probes that ran.
    std::uint64_t generation = 0;
    /// Rows the probes were evaluated on: the chunk's rows that passed every other row source.
    std::size_t rows_before = 0;
    /// Rows among those that every probe that ran kept.
    std::size_t rows_after = 0;
    /// Every probe of a complete request ran
    /// (@ref membership_measurement_request::complete), so the ratio covers the whole set.
    bool complete = false;
    /// One join filter's share of the measurement.
    struct probe_keep {
      /// @ref membership_probe::tag of the probe.
      std::size_t tag = 0;
      /// Rows the probe was evaluated on: those that passed every other row source and every
      /// join filter that ran before it.
      std::size_t rows_before = 0;
      /// Rows among those that the probe kept.
      std::size_t rows_after = 0;
    };
    /// Every probe that ran, in the order they ran.
    std::vector<probe_keep> probes;
  };
  std::optional<membership_keep_observation> membership_keep;

  /// The request carried join filters, but none of them removed rows from this batch: the decode
  /// refused or declined them, or gave compaction up and returned every row. The batch is then
  /// as unfiltered by them as one decoded without them.
  bool membership_skipped = false;

  /// The decode DROPPED rows: the columns are compacted to the survivors, so
  /// the batch no longer holds the chunk's rows in order.
  ///
  /// Distinct from @ref row_filtered, which additionally claims the whole
  /// filter was carried. A partially applied request compacts without setting
  /// that, and a consumer addressing the pinned chunk by position has to know.
  bool compacted = false;

  /// Chunk-local positions of the rows @ref compacted kept, ascending, INT32,
  /// one entry per output row. Populated only when the request asked
  /// (@ref pushdown_request::report_survivors); null otherwise.
  ///
  /// Shared rather than owned so the outcome stays copyable, which is what lets
  /// it ride on the representation as a value.
  std::shared_ptr<cudf::column const> survivor_rows;

  [[nodiscard]] bool any() const noexcept
  {
    return row_filtered || selection_unprofitable || compacted || !predicate_columns.empty() ||
           visibility_mask_applied || filter_only_columns_dropped || membership_keep.has_value() ||
           membership_skipped;
  }
};

/// A decompressed chunk and what its decode did.
struct decompress_result {
  std::unique_ptr<cudf::table> table;
  pushdown_outcome outcome;
};

/**
 * @brief One logical scan's decode-time filtering, as the decoder sees it.
 *
 * Built once per scan from the analysed filter and attached to each compressed
 * batch the scan serves; the batch's converter decodes against it. Held by
 * @c shared_ptr and never mutated, so the per-batch adjustments below hand back
 * a new object rather than editing one that other batches are reading.
 */
class decompression_pushdown_scan {
 public:
  explicit decompression_pushdown_scan(pushdown_request request) : _request(std::move(request)) {}

  [[nodiscard]] pushdown_request const& request() const noexcept { return _request; }

  /// This scan without its row-dropping conjuncts — what to attach to the
  /// remaining batches once a decode has reported
  /// @c pushdown_outcome::selection_unprofitable. Columns answered in place keep
  /// working; only the attempt to compact is given up. Null if nothing is left
  /// to ask for.
  [[nodiscard]] std::shared_ptr<const decompression_pushdown_scan> without_row_selection() const;

  /// A copy of this scan whose request carries the scan's per-slot restore types.
  [[nodiscard]] std::shared_ptr<const decompression_pushdown_scan> with_output_types(
    std::vector<std::optional<cudf::data_type>> output_types) const;

  /// This scan with @c pushdown_request::report_survivors set — what a split
  /// carrying a late-materialization deferral attaches before its decode.
  /// Never null: it only adds an obligation to a request that already exists.
  [[nodiscard]] std::shared_ptr<const decompression_pushdown_scan> with_survivor_reporting() const;

  /// This scan with its join filters replaced by a fresher snapshot. @p probes
  /// is parallel to the selected column list; @p measurement says whether the decode reports
  /// their keep ratio.
  [[nodiscard]] std::shared_ptr<const decompression_pushdown_scan> with_membership_probes(
    std::vector<std::vector<membership_probe>> probes,
    std::uint64_t generation,
    membership_measurement_request measurement = {}) const;

  /// This scan narrowed to what @p chunk is worth asking: a column is only
  /// answered in place where its compression plan can resolve the predicate
  /// without materialising the column. Null when nothing is left to ask for.
  ///
  /// The row-selecting conjuncts are NOT narrowed here — which of those a chunk
  /// can evaluate is decided inside the decode, where the answer is used.
  [[nodiscard]] std::shared_ptr<const decompression_pushdown_scan> for_chunk(
    simpatico::compressed_table const& chunk, std::span<const std::size_t> selected) const;

  /// What a decode of @p selected columns of @p chunk is expected to do to the
  /// batch size, from host metadata alone (plan-tree walks, no device work).
  /// Used to reserve memory before the decode runs.
  struct compaction_forecast {
    /// The decode is expected to hand back compacted columns.
    bool compacts = false;
    /// The surviving row count is bounded by the decoder's selectivity ceiling
    /// (above it the decode gives up compaction and returns full-width
    /// columns). False when a column is exempt from that ceiling, in which case
    /// the reservation must cover the full width.
    bool survivors_bounded = false;
    /// The request's surviving-row ceiling, capped at full width for thresholds above one.
    double max_surviving_fraction = 1.0;
  };
  [[nodiscard]] compaction_forecast forecast_compaction(
    simpatico::compressed_table const& chunk, std::span<const std::size_t> selected) const;

 private:
  pushdown_request _request;
};

/**
 * @brief Decompress selected columns and report which scan filters were applied.
 *
 * Unsupported filters remain for the scan to evaluate. A declined filtering attempt decodes all
 * selected columns normally. The visibility mask participates only with a supported filter source;
 * check pushdown_outcome::visibility_mask_applied before omitting it downstream.
 *
 * @p tracking_scope must match @p space. Per-stream tracking uses @p stream alone; per-thread
 * tracking may use private streams ordered after its queued input writes. @p space and @p mr must
 * belong to the current GPU.
 *
 * Results are complete on return. Rebind returned buffers and selection storage to @p stream before
 * they can outlive the calling thread's private streams.
 *
 * @throw std::logic_error if @p space is not on the current GPU, lacks a GPU allocator, or the
 * private pool has too few streams
 */
decompress_result decompress_chunk(
  simpatico::compressed_table const& chunk,
  std::span<const std::size_t> selected,
  decompression_pushdown_scan const* scan,
  decode_visibility_mask const& keep_mask,
  cucascade::memory::memory_space const& space,
  cucascade::memory::reservation_aware_resource_adaptor::AllocationTrackingScope tracking_scope,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

}  // namespace sirius
