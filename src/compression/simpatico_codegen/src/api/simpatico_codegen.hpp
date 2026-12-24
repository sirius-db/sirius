// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "codegen/plan/plan_interpreter.hpp"
#include "codegen/selection/chunk_row_set.hpp"
#include "codegen/selection/selection.hpp"
#include "codegen/util/stream_pool.hpp"

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/mr/per_device_resource.hpp>

#include <cuda/memory_resource>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace simpatico {

/// A single column after compression: metadata plus the compressed plan tree.
struct compressed_column {
  /// Optional name copied from the source table (populated when column names are
  /// passed to compress_with_plan).
  std::optional<std::string> name;
  /// Original element type of the column.
  cudf::data_type dtype{};
  /// Number of logical rows in the original column.
  std::int64_t num_rows = 0;
  /// Plan tree describing the compression layout; owns every compressed rep.
  std::unique_ptr<PlanTree> plan_tree;
};

/// Compressed representation of a cuDF table: one compressed_column per source
/// column, in the same order, with optional per-column names.
class compressed_table {
 public:
  std::vector<compressed_column> columns;

  /// Number of compressed columns.
  std::size_t num_columns() const { return columns.size(); }

  /// Common row count across all columns (0 if the table is empty).
  std::int64_t num_rows() const;

  /// Return a flat leaf descriptor for every stored representation in each
  /// column. The outer vector is indexed by column; the inner by leaf within
  /// that column. Leaf order follows PlanTree node order (node.rep before
  /// node.channels; channels in output_paths order where available).
  std::vector<std::vector<simpatico::leaf_desc>> describe(
    ::cuda::stream_ref stream = cudf::get_default_stream()) const;

  /// Decompress on a single CUDA stream.
  ///
  /// Equivalent to calling the free function simpatico::decompress(*this, ...).
  std::unique_ptr<cudf::table> decompress(
    ::cuda::stream_ref stream          = cudf::get_default_stream(),
    ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref()) const;
};

// ── Utilities ─────────────────────────────────────────────────────────────────

/// Split a multi-column plan DSL string on `---` separator lines.
///
/// Lines that are blank or begin with `#` are skipped. Each resulting block is
/// trimmed of leading/trailing whitespace. The returned vector contains one
/// entry per column plan, in order.
///
/// @param plan_dsl  Multi-column plan string in Simpatico DSL format.
std::vector<std::string> split_plan_dsl(std::string_view plan_dsl);

// ── Compression ───────────────────────────────────────────────────────────────

/// Compress all columns of @p table sequentially on a single CUDA stream.
///
/// @param table         Source table. Column count must equal the number of
///                      `---`-separated blocks in @p plan_dsl.
/// @param plan_dsl      Multi-column plan DSL string.
/// @param stream        CUDA stream used for all GPU operations.
/// @param mr            Device memory resource; nullptr selects the RMM default.
/// @param column_names  Optional per-column names stored in the result. Must be
///                      empty or exactly @p table.num_columns() long.
/// @throws std::runtime_error  plan/table column count mismatch or GPU error.
compressed_table compress_with_plan(
  cudf::table_view table,
  std::string_view plan_dsl,
  ::cuda::stream_ref stream             = cudf::get_default_stream(),
  ::cuda::mr::device_resource_ref mr    = rmm::mr::get_current_device_resource_ref(),
  std::vector<std::string> column_names = {});

/// Compress all columns in parallel using @p column_threads worker threads.
///
/// `max(1, column_threads)` streams are leased from a process-lifetime internal
/// cache (never destroyed), so the returned table's buffers are safe to free on
/// any stream — including the RMM default — after the call returns.
///
/// @param table          Source table.
/// @param plan_dsl       Multi-column plan DSL string.
/// @param column_threads Number of parallel CUDA streams / worker threads.
/// @param mr             Device memory resource; nullptr selects the RMM default.
/// @param column_names   Optional per-column names.
/// @throws std::runtime_error  plan/table column count mismatch or GPU error.
compressed_table compress_with_plan(
  cudf::table_view table,
  std::string_view plan_dsl,
  int column_threads,
  ::cuda::mr::device_resource_ref mr    = rmm::mr::get_current_device_resource_ref(),
  std::vector<std::string> column_names = {});

/// Compress all columns in parallel using a caller-owned stream pool.
///
/// The pool must remain valid for the duration of the call. Reusing the same
/// pool across multiple calls is safe and avoids repeated stream allocation.
///
/// @param table          Source table.
/// @param plan_dsl       Multi-column plan DSL string.
/// @param pool           Caller-supplied stream pool.
/// @param mr             Device memory resource; nullptr selects the RMM default.
/// @param column_names   Optional per-column names.
/// @throws std::runtime_error  plan/table column count mismatch or GPU error.
compressed_table compress_with_plan(
  cudf::table_view table,
  std::string_view plan_dsl,
  simpatico::stream_pool& pool,
  ::cuda::mr::device_resource_ref mr    = rmm::mr::get_current_device_resource_ref(),
  std::vector<std::string> column_names = {});

/// The column compress_with_plan makes of @p column under ``input -> identity``, which takes over
/// @p column's buffers instead of copying them when it can, leaving @p column null: then it
/// allocates only for a copy of the null mask. Otherwise, and on failure, @p column is left as it
/// was. Returns after the work on @p stream completes.
/// @throws std::runtime_error  GPU error.
compressed_column store_column(
  std::unique_ptr<cudf::column>& column,
  ::cuda::stream_ref stream          = cudf::get_default_stream(),
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

// ── Decompression ─────────────────────────────────────────────────────────────

/// Decompress all columns of @p table sequentially on a single CUDA stream.
///
/// @param table   Compressed table.
/// @param stream  CUDA stream for all GPU operations.
/// @param mr      Device memory resource; nullptr selects the RMM default.
/// @returns  Newly allocated decompressed table (column order matches input).
/// @throws std::runtime_error on GPU error.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  ::cuda::stream_ref stream          = cudf::get_default_stream(),
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/// Decompress all columns in parallel using @p column_threads worker threads.
///
/// @param table          Compressed table.
/// @param column_threads Number of parallel CUDA streams / worker threads.
/// @param mr             Device memory resource; nullptr selects the RMM default.
/// @throws std::runtime_error on GPU error.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  int column_threads,
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/// Decompress all columns in parallel using a caller-owned stream pool.
///
/// @param table  Compressed table.
/// @param pool   Caller-supplied stream pool.
/// @param mr     Device memory resource; nullptr selects the RMM default.
/// @throws std::runtime_error on GPU error.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  simpatico::stream_pool& pool,
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

// ── Selective decompression ───────────────────────────────────────────────────
//
// Decompress only a subset of columns from a cached compressed_table, avoiding
// a full re-fetch when only a projection is needed. The output table contains
// exactly the requested columns in the order given by @p selected_columns.
// Out-of-range indices throw std::runtime_error.

/// Decompress a column subset sequentially on a single CUDA stream.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  ::cuda::stream_ref stream          = cudf::get_default_stream(),
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/// Decompress a column subset in parallel using @p column_threads worker threads.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  int column_threads,
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/// Decompress a column subset in parallel using a caller-owned stream pool.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  simpatico::stream_pool& pool,
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

// ── Predicate-pushdown decompression ─────────────────────────────────────────

/// Decompress a column subset, answering a set-membership predicate on selected
/// columns instead of reconstructing them.
///
/// @p predicates is parallel to @p selected_columns; an entry with an empty
/// @c equals_any reconstructs that column normally. A column with an active
/// directive comes back as BOOL8 of the same row count (`value ∈ equals_any`,
/// nulls propagated) — never its declared dtype — so the caller must be prepared
/// for the type change.
///
/// The point is to skip the decode entirely for dictionary-compressed columns
/// consumed only by an equality / IN filter: the predicate is resolved against
/// the key set and mapped over the indices, so the key chars are never gathered
/// into a full-width column. Use @c simpatico::probe_column's
/// @c can_answer_equality to check that a column's plan can actually do this
/// before pushing a predicate into it.
///
/// @throws std::runtime_error if @p predicates and @p selected_columns differ in
///         size, or on the usual decompression failures.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  std::span<const decode_predicate> predicates,
  simpatico::stream_pool& pool,
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/// Decompress a column subset with the caller's row filter applied DURING the
/// decode (experimental, query policy enable_fused_scan_filter). @p request
/// carries the conjuncts a decode can resolve plus the output shape tag per
/// selected column (see codegen/selection/selection.hpp).
///
/// When the gate is on and every precondition holds, columns are decoded with the two-wave mask
/// pipeline: wave 1 ballots each filter column's rows into mask words, the masks are AND-combined
/// and counted (one host sync for the survivor count), then wave 2 decodes the compactable columns
/// straight into survivor_count-row columns and gathers the rest to survivor rows on their own
/// streams. Membership probes join wave 1 only when there is no range, BOOL8, or keep-mask source;
/// otherwise they run between the combine and the count, one at a time on the first stream, each
/// given the running combined mask as its prior. @p result comes back with applied=true, the
/// selection mask/offsets, and the gather map (row_indices) it used. The returned table is
/// uniformly survivor-sized, so the caller only has to skip its own filter pass.
///
/// Nullable columns take part on every route. A range or equality source never selects a null row
/// (the conjunct is NULL there). A membership probe receives its keys with their validity and
/// decides a null row by its own NULL policy. A delivered nullable column comes back with its
/// validity compacted to the survivors.
///
/// When the gate is off, @p request is empty, or any precondition fails
/// (non-bitpack filter column, ...), this is EXACTLY the unfiltered
/// decompress(table, selected_columns, pool, mr) — same kernels, same
/// allocations — returned as released columns, and result.applied is false.
/// result.status refines the applied=false cases: `refused` (unsupported request or completed
/// policy decline), `declined_unselective` (too many rows survived for compaction to pay off — the
/// caller should remember this per scan and drop the row selection from its remaining batches).
/// Execution failures set `failed` and propagate their original exception; they are not retried as
/// ordinary decoding.
///
/// Equality conjuncts answerable off a dictionary ride INSIDE the request
/// (scan_filter_request::bool8_filters): wave 1 resolves them via the
/// decode_predicate path, packs the BOOL8 result to mask words and ANDs it into
/// the batch mask. On any successful non-applied outcome with bool8_filters
/// present, the rerun is the PREDICATED decompress — those columns come back as BOOL8
/// substitution columns exactly like the ordinary pushdown, never a plain
/// decode (the dictionary win survives every fallback). Callers must therefore
/// be ready for BOOL8 at those columns whenever result.applied is false.
/// Malformed output shape or assembly failures throw; a caller never sees a half-filtered batch.
///
/// When the filtering applied, all work the call queued has completed before it returns, so the
/// caller may free or rebind the inputs immediately. The filtered path queues nothing on @p stream;
/// it is kept for compatibility, and the unfiltered fallback does not use it either.
///
/// @p error_out is kept for source compatibility and is never written: failures throw.
// ── Per-column decode, for a caller-supplied selection ──────────────────────
//
// Late materialization produces one deferred column at a time. Unsupported selection routes and
// invalid selection preflight return nullptr with @p error_out set, allowing the caller to try
// another route. Full decode is the general capability fallback. Failures during accepted execution
// throw after draining submitted work; these APIs do not retry them as ordinary decoding.
//
// The three functions below (decompress_column_rows, decompress_column_compacted,
// decompress_column_full) all re-tag the decode's storage type to the column's stored
// dtype. That is not cosmetic: a DECIMAL64 returned as its INT64 storage silently drops
// its scale, which is a wrong-results bug rather than a type complaint.

/// The validity one column of @p table carries, or nullptr when the column has
/// no plan tree.
///
/// Compression strips a column's nulls into this sidecar before the walk and
/// reattaches them after the decode, so the record is readable straight from a
/// loaded header — no decode, no device work.
[[nodiscard]] validity_sidecar const* column_validity(const compressed_table& table,
                                                      std::size_t column_index);

/// How many of one column's rows are null, or nullopt when the blob cannot say.
///
/// Fails closed: a column with no plan tree, an index past the table's width and
/// a negative recorded count all read as unknown rather than as "no nulls". A
/// blob written before the validity record existed does not reach here at all —
/// the reader rejects any header version it does not know.
[[nodiscard]] std::optional<std::int64_t> column_null_count(const compressed_table& table,
                                                            std::size_t column_index);

/// One column decoded for a chunk-bucketed row set — the sparse walk, one block
/// per touched chunk. Refuses any plan without random access (dictionary,
/// str_split, delta roots). Re-tags the decode's storage type to the column's
/// stored dtype (see the per-column decode note above).
///
/// A compacted output holds only the selected rows, while the stored bitmask
/// describes every row of the chunk, so a nullable column is refused unless the
/// caller opts in by passing @p stripped_validity. Doing so returns the values
/// alone and points @p stripped_validity at the chunk's full-width sidecar,
/// which the caller must compact against the very selection it passed here.
std::unique_ptr<cudf::column> decompress_column_rows(
  const compressed_table& table,
  std::size_t column_index,
  sirius::codegen::chunk_row_set const& rows,
  ::cuda::stream_ref stream                  = cudf::get_default_stream(),
  ::cuda::mr::device_resource_ref mr         = rmm::mr::get_current_device_resource_ref(),
  std::string* error_out                     = nullptr,
  validity_sidecar const** stripped_validity = nullptr);

/// One column decoded compacted against a mask the caller already holds — the
/// shipped mask route, reached as the capability fallback when the sparse walk
/// refuses. The mask must have been counted (chunk_offsets present). Re-tags
/// the decode's storage type to the column's stored dtype (see the per-column
/// decode note above).
///
/// Carries validity on the same opt-in terms as decompress_column_rows.
std::unique_ptr<cudf::column> decompress_column_compacted(
  const compressed_table& table,
  std::size_t column_index,
  sirius::codegen::selection_mask const& mask,
  ::cuda::stream_ref stream                  = cudf::get_default_stream(),
  ::cuda::mr::device_resource_ref mr         = rmm::mr::get_current_device_resource_ref(),
  std::string* error_out                     = nullptr,
  validity_sidecar const** stripped_validity = nullptr);

/// One column decoded full width without a selection-route restriction. Re-tags the decode's
/// storage type to the column's stored dtype (see the per-column decode note above).
std::unique_ptr<cudf::column> decompress_column_full(
  const compressed_table& table,
  std::size_t column_index,
  ::cuda::stream_ref stream          = cudf::get_default_stream(),
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref(),
  std::string* error_out             = nullptr);

/// On an applied decode the table holds the request's delivered prefix of @p selected_columns (see
/// `sirius::codegen::scan_filter_request::delivered_prefix`); every successful non-applied return
/// holds every selected column. Execution failures throw without publishing output.
std::unique_ptr<cudf::table> decompress_scan_filter(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  sirius::codegen::scan_filter_request const& request,
  sirius::codegen::scan_filter_result& result,
  simpatico::stream_pool& pool,
  ::cuda::stream_ref stream          = cudf::get_default_stream(),
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref(),
  std::string* error_out             = nullptr);

// ── Decompression across borrowed streams ────────────────────────────────────
//
// Each overload below behaves like its stream_pool counterpart above, which forwards to it, but
// borrows the streams as `::cuda::stream_ref` handles, for callers whose streams are owned
// elsewhere (for example, a memory space's stream pool). `streams` must be non-empty, and every
// stream must belong to the current device. A call neither creates nor destroys the streams and
// does not keep the span, but returned allocations may record a stream for deallocation: returned
// columns record the stream that produced them (one of `streams`, or the scan-filter output
// stream), and the mask, offset, and index buffers of a scan_filter_result record
// `streams.front()`. The streams must outlive those allocations. Streams may repeat: requests are
// assigned to them in rotation, and each wait covers each distinct stream at most once. They may
// include the scan-filter output stream and may carry other callers' work, which every wait on that
// stream also covers, so work on the supplied streams, including other callers', must never be
// host-gated.

/// Decompress a column subset across borrowed streams from the calling CPU thread.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  std::span<const ::cuda::stream_ref> streams,
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/// Decompress a column subset with predicate pushdown across borrowed streams.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  std::span<const decode_predicate> predicates,
  std::span<const ::cuda::stream_ref> streams,
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/// Decompress a column subset across borrowed streams, honoring per-slot output types.
///
/// @p output_types is parallel to @p selected_columns or empty. A DICTIONARY32 entry returns a
/// column whose value root is a string `dictionary` as that DICTIONARY32 column (keys plus codes)
/// rather than gathering its keys; other entries, and other plans, decode as usual. @p predicates
/// is parallel to @p selected_columns or empty, and an active predicate takes precedence.
std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  std::span<const decode_predicate> predicates,
  std::span<const std::optional<cudf::data_type>> output_types,
  std::span<const ::cuda::stream_ref> streams,
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/// Decompress a column subset with the scan's row filter applied, across borrowed streams.
std::unique_ptr<cudf::table> decompress_scan_filter(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  sirius::codegen::scan_filter_request const& request,
  sirius::codegen::scan_filter_result& result,
  std::span<const ::cuda::stream_ref> streams,
  ::cuda::stream_ref stream          = cudf::get_default_stream(),
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref());

}  // namespace simpatico
