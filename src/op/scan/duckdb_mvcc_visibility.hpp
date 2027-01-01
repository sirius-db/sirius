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

#include <duckdb/common/shared_ptr.hpp>
#include <duckdb/common/typedefs.hpp>
#include <duckdb/transaction/transaction_data.hpp>
#include <scan_manager/duckdb_mvcc_metadata.hpp>
#include <scan_manager/mvcc_chunk_mask.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace duckdb {
class ClientContext;
class DataTable;
class RowGroup;
}  // namespace duckdb

namespace sirius::op::scan {

namespace detail {

[[nodiscard]] constexpr std::size_t mask_word_count(std::size_t rows) noexcept
{
  return rows / 32 + (rows % 32 != 0);
}

}  // namespace detail

/// A resolved physical interval. Empty words mean all rows in this interval are visible.
struct native_mask_view {
  std::size_t rows;
  std::span<std::uint32_t const> words;
};

/// Query-thread allocation, charged to DuckDB's buffer allocator. The output arena can be
/// carved in any decode order without touching a transaction or waiting for a host reservation.
struct native_mask_arena {
  std::shared_ptr<std::uint32_t[]> words;
  std::size_t remaining = 0;
};

native_mask_arena allocate_native_words(duckdb::ClientContext& context, std::size_t count);

scan_manager::mvcc_chunk_mask capture_native_group_mask(
  duckdb::ClientContext& context,
  duckdb::shared_ptr<duckdb::RowGroup> const& group,
  duckdb::TransactionData snapshot,
  std::size_t start,
  std::size_t rows,
  std::function<void()> const& check_running);

/// Returns the physical row count even for a fully visible batch with no mask.
struct native_batch_mask {
  std::size_t rows;
  scan_manager::mvcc_chunk_mask mask;
};

native_batch_mask compose_native_mask(std::span<native_mask_view const> groups,
                                     native_mask_arena& output);

/**
 * @brief One row group's contribution to one cached chunk's keep-mask.
 *
 * The pointed-to RowGroup is owned by the table's segment tree and only
 * removed by checkpoint compaction (suppressed while a duckdb table is
 * pinned), so the raw pointer is stable for the query's prepare/serve window.
 */
struct mvcc_row_group_slice {
  duckdb::RowGroup* row_group{nullptr};
  duckdb::idx_t row_group_start{0};  ///< absolute rowid of the RG's first row
  std::size_t chunk_offset{0};       ///< where its rows land in the chunk's mask
  std::size_t row_count{0};          ///< rows covered by the pin (last RG clamped)
  bool has_version_state{false};     ///< capture's non-loading dirty probe (skip signal)
};

/**
 * @brief Per-query visibility work plan over a pinned entry's cached prefix.
 *
 * Slot i of @ref mvcc_row_groups holds the slices for cached chunk i,
 * paralleling base_row_count_per_chunk[i]. Holds copies
 * and tree-owned pointers only — no pinned_entry references escape into it.
 */
struct mvcc_visibility_plan {
  explicit mvcc_visibility_plan(duckdb::TransactionData transaction) : transaction(transaction) {}

  duckdb::TransactionData transaction;  ///< query txn on the pinned table's own database
  std::vector<std::vector<mvcc_row_group_slice>> mvcc_row_groups;
  std::vector<bool> chunk_has_version_state;  ///< OR of each chunk's slice probes

  /// True when any chunk has version state — the mask job's do-anything-at-all
  /// signal. False = every mask slot stays null; no allocation, no tasks.
  [[nodiscard]] bool any_version_state() const;
};

/**
 * @brief Build the visibility plan for one pinned duckdb table. SERIAL —
 *        prepare/query thread only (the ClientContext discipline of
 *        prepare_duckdb_native_walk).
 *
 * Captures the query transaction with BOTH ids off the table's own database
 * (so the query's own uncommitted deletes are honored) and walks the row
 * groups covering the pinned prefix [0, metadata.n_cache()), clamping the
 * last row group to pin coverage (its live count grows under appends). The
 * same pass compares each row group's transaction-visible count with physical
 * coverage. An approximate count or a mismatch requires a visibility mask.
 * Exact counts that exclude committed deletes must still take the mask path.
 *
 * Throws std::runtime_error on invariants validated at pin time
 * (validate_duckdb_pin_chunk): start_time < v_base (a re-pin raced
 * plan->prepare), non-contiguous or short row-group coverage, or a chunk
 * boundary off a row-group start. Slice offsets may be unaligned
 * (checkpoint-grown tables have row groups of arbitrary sizes); the mask job
 * fills such chunks through a single task.
 */
mvcc_visibility_plan capture_mvcc_visibility_plan(
  duckdb::DataTable& storage,
  duckdb::ClientContext& context,
  scan_manager::duckdb_mvcc_metadata const& metadata);

/**
 * @brief Fill the keep-mask bits for @p slices (all belonging to ONE chunk).
 *
 * Worker-safe with plain stores as long as concurrent callers never share a
 * mask word: the mask job slices parallel tasks only on word-aligned slice
 * offsets and fills unaligned chunks through a single task. Writes exactly
 * bits [chunk_offset, chunk_offset + row_count) per slice, 1 = keep;
 * read-modify-write at word edges preserves neighbouring slices' bits (the
 * words start zeroed). A slice without version state bulk-sets ones with no
 * MVCC calls or locks; otherwise each 2048-row vector goes through
 * RowGroup::GetSelVector.
 *
 * @return true when any row in the covered range was dropped.
 */
bool fill_keep_mask_for_row_groups(std::span<mvcc_row_group_slice const> slices,
                                   duckdb::TransactionData transaction,
                                   std::span<std::uint32_t> chunk_mask_words);

/**
 * @brief True when any row group intersecting rowids [0, row_prefix) carries
 *        an in-memory update chain (UpdateSegment) on any of
 *        @p storage_column_indices.
 *
 * Update chains version VALUES in place, invisibly to GetSelVector, so the
 * cached base (and the on-disk image) would serve stale data. SERIAL — may
 * lazily load column data.
 */
bool any_update_chains(duckdb::DataTable& storage,
                       std::span<duckdb::storage_t const> storage_column_indices,
                       std::size_t row_prefix);

/**
 * True when any row group carries TRANSIENT (in-memory, uncheckpointed)
 * segments on any of @p storage_column_indices.
 *
 * Small committed appends land as transient segments the pin's disk-image
 * walk cannot stage, so pin_table refuses such tables; CHECKPOINT folds them
 * into the persistent image. Bulk-flushed appends (MergeStorage after a
 * row-group-sized insert) are persistent and checkpoint-shaped, so they are
 * not detected here. SERIAL — may lazily load column data.
 */
bool any_uncheckpointed_appends(duckdb::DataTable& storage,
                                std::span<duckdb::storage_t const> storage_column_indices);

/// Whether the MVCC-blind disk-native read of a table is exact for a given
/// snapshot, and if not, why.
enum class native_read_mvcc_state : std::uint8_t {
  exact,               ///< raw bytes match this snapshot's visibility
  has_update_chains,   ///< a scanned column has in-memory UpdateSegment values
  has_invisible_rows,  ///< tombstones or in-flight inserts at this snapshot
};

/**
 * @brief Single row-group walk checking update chains and row visibility
 *        together, early-out on the first finding.
 *
 * Per row group, cheapest first: update-chain checks on the scanned columns,
 * the non-loading version-state probe, and only probe-dirty row groups pay
 * RowGroup::GetVisibleRowCount(transaction) == count. The last tier keeps
 * session-written tables on the GPU: their RowVersionManager stays attached
 * forever, so the probe alone would report them dirty long after every row
 * became visible. SERIAL — prepare/query thread only.
 *
 * Transaction-local appends live in LocalStorage, outside the segment tree —
 * callers check those separately.
 */
native_read_mvcc_state check_native_read_mvcc_state(
  duckdb::DataTable& storage,
  std::span<duckdb::storage_t const> scanned_columns,
  duckdb::TransactionData transaction);

}  // namespace sirius::op::scan
