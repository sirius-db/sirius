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

// Pin-time proof that a column's values are distinct across a whole pinned
// table. Every integer and string column of a pin (and a small table's other columns) is observed
// when `pin_table_prove_unique_keys` is set and the pin is a parquet one or late materialization
// is on; the join planner and late materialization both read the facts.
//
// This fact is what lets a ride survive a GROUP BY: if the deferred columns are
// functionally determined by a key that is unique over the pinned table, the
// aggregate can group by the rowid instead of the wide keys and materialize at
// its OUTPUT (one row per group) instead of its INPUT (one row per join match).
// On q10 that is the difference between ~150k gathered rows and tens of
// millions.
//
// The cheap stage is INTEGER-ONLY, but that is a limit of the cheap stage, not
// of the fact: a column it cannot judge (a string, say) is reported UNDECIDED so
// the exact check still gets its turn. `nation.n_name` is exactly that case, and
// it is the column a q10 rider needs proven.
//
// The proof is chunk-local plus a range check, so it costs one sortedness test,
// one run count and one minmax per observed column per chunk, and never holds
// more than the current chunk:
//
//   a column is distinct across the pinned table  IFF
//     every chunk has no nulls, and
//     every chunk's distinct count equals its row count, and
//     the chunks' [min, max] ranges are pairwise disjoint.
//
// The count comes off SORTEDNESS rather than a hash set on purpose: pinned
// chunks are sized in gigabytes, and a hash-based distinct_count over one of
// them overruns cuco's representable extent and fails the whole pin. An
// unsorted chunk is reported UNDECIDED instead, for the exact stage to settle.

//
// Pairwise-disjoint, NOT strictly increasing in emission order: our `orders`
// and `lineitem` files are named `part.0 … part.14` and glob
// lexicographically, so `part.10` is read before `part.2` and any test phrased
// against emission order fails on data that is in fact unique. Disjointedness is
// the property that actually matters and is order-free; with ~15 chunks the
// sort that checks it is free.
//
// ABSENCE OF A FACT MUST READ AS *UNKNOWN*, NEVER AS "NOT UNIQUE" — and a
// false positive is far worse than a missed one. Claiming uniqueness that does
// not hold collapses distinct groups into one, which is wrong answers rather
// than slow ones. So every path that cannot decide (unsupported type, a null,
// an empty selection, a chunk whose column count disagrees with the selection)
// drops the column to "not proven" and the probe never guesses.
//
// The probe observes the table BEFORE narrowing: the fact describes VALUES, and
// same-family narrowing preserves them, so pre-narrow observation is both
// cheaper (native carriers) and equally valid.

#include <cudf/table/table_view.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sirius::late_mat {

/// Byte cap on what the exact stage retains across all columns
/// (`pin_table_unique_exact_max_bytes`):
/// @p configured_bytes when non-zero, otherwise `config::PIN_TABLE_UNIQUE_EXACT_MEMORY_FRACTION`
/// of @p gpu_capacity_bytes.
/// The check's peak GPU use is about three times the cap; a column that no longer fits stays
/// UNKNOWN.
[[nodiscard]] std::size_t exact_uniqueness_byte_cap(std::uint64_t configured_bytes,
                                                    std::uint64_t gpu_capacity_bytes);

/// What the per-chunk pass concluded about one pinned column. The distinction
/// that matters is @c refused vs @c undecided: a refused column is one the
/// exact check cannot help either (it repeats a value, is nullable, or is not
/// an integer), so running one would be pure pin-time cost, while an undecided
/// column is one whose chunks merely overlap in range — the common case on
/// real pins, and exactly what the exact check is for.
enum class unique_verdict : std::uint8_t {
  not_observed = 0,  ///< the column was not selected for the probe
  refused,           ///< cannot be unique, or cannot be decided by any check here
  undecided,         ///< chunk-distinct everywhere, but the chunk ranges overlap
  proven,            ///< distinct across the whole pinned table
};

/// GPU bytes to set aside, per byte of a column, for the sort a column's chunk may
/// undergo: the sorted copy plus the radix sort's own buffers.
inline constexpr std::size_t sort_scratch_factor = 3;

/// Rows up to which a non-integer column stays in the running whatever it holds (see
/// unique_probe::observe). A dimension table's name column fits. Past it only a string column
/// stays, and only while each of its chunks holds no value twice: a big dimension's second
/// identifier does, and a fact table's string ends its chances at its first chunk, after one sort
/// and before anything is retained.
inline constexpr std::size_t small_table_max_rows = 1'000'000;

/// Rows at the head of a chunk that are judged for a repeat before the whole chunk is (see
/// unique_probe::observe). A column of few values repeats one within them, and then costs a sort
/// of these rows and not of the chunk. A chunk of under twice as many rows is judged whole at
/// once.
inline constexpr std::size_t chunk_screen_rows = 1'000'000;

/// How many batches' worth of free GPU memory the pin keeps beside an optional retained copy: the
/// next required batch and its working data (narrowing and compression buffers).
inline constexpr std::size_t retention_headroom_batches = 2;

/// Whether a copy of @p copy_bytes may be retained for the exact stage while @p available_bytes
/// of GPU memory are free and a decoded batch is @p batch_bytes. The copy is optional and the
/// batches the pin still has to decode and store are not, so the copy yields when it would leave
/// less than retention_headroom_batches batches free.
[[nodiscard]] constexpr bool retention_has_headroom(std::size_t available_bytes,
                                                    std::size_t copy_bytes,
                                                    std::size_t batch_bytes) noexcept
{
  return available_bytes >= copy_bytes + retention_headroom_batches * batch_bytes;
}

/// Column positions in the order the exact stage's retained copies claim memory, from @p types
/// (positional with the pinned columns): integer columns first, then the others, each by position.
/// A non-integer column is a candidate only while its table is small or, for a string, while its
/// chunks hold no repeat (see unique_probe::observe), so it must not crowd out an integer key for
/// good and then be refused itself.
[[nodiscard]] std::vector<std::size_t> exact_retention_priority(
  std::span<cudf::data_type const> types);

/// Makes room for a retained copy of column @p column_pos by giving up the copies of columns of
/// lower priority in @p priority (from exact_retention_priority), lowest first, until @p fits
/// holds. @p holds_copies(c) tells whether column c retains anything, and @p give_up(c) releases
/// column c's copies and takes it out of the exact stage. Columns of higher priority than
/// @p column_pos are never given up. Returns whether @p fits holds in the end.
template <typename Fits, typename HoldsCopies, typename GiveUp>
bool make_room_for_retained_copy(std::span<std::size_t const> priority,
                                 std::size_t column_pos,
                                 Fits&& fits,
                                 HoldsCopies&& holds_copies,
                                 GiveUp&& give_up)
{
  auto lower = priority.rbegin();
  while (!fits()) {
    while (lower != priority.rend() && *lower != column_pos && !holds_copies(*lower)) {
      ++lower;
    }
    if (lower == priority.rend() || *lower == column_pos) { return false; }
    give_up(*lower);
    ++lower;
  }
  return true;
}

/// Runs @p required, work the pin cannot do without, and survives an out-of-memory failure caused
/// by optional copies. When @p required throws std::bad_alloc (which covers rmm::out_of_memory) and
/// @p release_optional returns true, having given the optional memory back, @p required runs once
/// more. A second failure, a failure with nothing to release (@p release_optional returns false)
/// and any other exception propagate unchanged. Only for work that leaves nothing behind when it
/// fails, so that repeating it is safe.
template <typename Required, typename ReleaseOptional>
auto retry_after_releasing_optional(Required&& required, ReleaseOptional&& release_optional)
{
  try {
    return required();
  } catch (std::bad_alloc const&) {
    if (!release_optional()) { throw; }
  }
  return required();
}

/// Exact whole-column check, for the columns the cheap per-chunk pass could not
/// decide: assemble @p chunks into one column, sort it, and count consecutive
/// equal runs (over sorted data that IS the exact distinct count — nothing
/// approximate is ever recorded, since the consumer is a correctness
/// transform). True iff the assembled column holds @p chunks 's rows with no
/// repeat.
///
/// This is not a luxury: on our data the cheap pass decides almost nothing.
/// Pinning SF1000 `customer` produces chunks whose c_custkey ranges OVERLAP —
/// the coalescer interleaves the two files' row groups rather than partitioning
/// the key space — so the range test cannot conclude, even though the column is
/// in fact unique. Cost is one sort of one column, paid once at pin time.
///
/// Works on anything cuDF can sort — strings included, which is what lets a
/// dimension's name column carry a rider's proof.
///
/// Returns nullopt when the check could not run at all (a chunk is nullable or
/// of a type with no ordering, the chunks disagree on type, or the assembled
/// column would exceed a cudf column) — undecidable stays UNKNOWN and must not
/// be confused with a column shown to repeat.
[[nodiscard]] std::optional<bool> exact_distinct_over_chunks(
  std::span<cudf::column_view const> chunks,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Accumulates the per-chunk evidence behind a whole-table distinctness proof.
 *
 * One probe per pin, fed every materialized chunk in any order. Columns it
 * cannot decide are dropped as they are observed, so a table whose first chunk
 * disproves every candidate costs nothing on the remaining chunks.
 */
class unique_probe {
 public:
  /// @param selected  positional with the pinned columns; true = observe.
  explicit unique_probe(std::vector<bool> selected);

  /// True while at least one column is still a candidate — the drivers use this
  /// to skip the call (and its stream work) entirely.
  [[nodiscard]] bool active() const noexcept { return _live_candidates > 0; }

  /// Observe one materialized chunk. @p chunk must have one column per entry of
  /// the selection; a mismatch abandons the whole proof (fails closed) rather
  /// than risking a positional misread. Runs on @p stream and synchronizes it
  /// via the scalar reads it performs.
  /// A column whose chunk is unsorted is sorted on the spot, which needs about
  /// sort_scratch_factor times the column's bytes of GPU memory. The first chunk_screen_rows rows
  /// of a big chunk are judged before the chunk, as a sort of their own, so a column that
  /// repeats a value there is dropped without a sort of the chunk. @p try_reserve_sort_memory is
  /// asked for each sort's bytes first and is expected to reserve them until its next call; when it
  /// declines, or the sort fails for want of memory, the column is dropped without a proof and the
  /// pin goes on. The reservation is a pledge only: the sort allocates its output and temporary
  /// buffers through @p mr, rather than directly from the reservation.
  void observe(cudf::table_view const& chunk,
               ::cuda::stream_ref stream,
               rmm::device_async_resource_ref mr,
               std::function<bool(std::size_t bytes)> const& try_reserve_sort_memory = {});

  /// Per-column verdicts, positional with the selection.
  [[nodiscard]] std::vector<unique_verdict> verdicts() const;

  /// Tells the probe that the exact stage can no longer settle @p column_pos: it was declined for
  /// want of budget, or the pin abandoned the stage. A column that only chunk ranges that never
  /// overlap could still prove is then dropped as soon as a chunk's range overlaps an earlier one,
  /// before that chunk is sorted.
  void exact_unavailable(std::size_t column_pos);

  /// True while the column is still possibly unique. The pin driver retains values for the exact
  /// stage only for these columns.
  [[nodiscard]] bool candidate(std::size_t column_pos) const
  {
    return column_pos < _columns.size() && _columns[column_pos].candidate;
  }

  /// Shorthand for `verdicts()[i] == unique_verdict::proven`.
  [[nodiscard]] std::vector<bool> proven() const;

  /// The proven columns' names, for the attach-by-name path and for logging.
  [[nodiscard]] std::vector<std::string> proven_names(
    std::span<std::string const> column_names) const;

 private:
  /// Value domain of the observed ranges. Wide enough to hold INT64 and UINT64
  /// together, so signed and unsigned columns compare without a special case.
  using value_type = __int128_t;

  struct range {
    value_type min{0};
    value_type max{0};
  };

  struct column_state {
    bool observed{false};   ///< selected for the probe
    bool candidate{false};  ///< still possibly unique
    /// The cheap stage cannot judge this column (not an integer, or its
    /// min/max could not be read). Not a refusal — the exact check may still
    /// decide it, so the verdict is `undecided` rather than `refused`.
    bool cheap_undecidable{false};
    /// The exact stage may still settle this column. Cleared by exact_unavailable().
    bool exact_available{true};
    std::vector<range> ranges;  ///< one per observed non-empty chunk
    /// Rows seen so far of a non-integer column, compared with small_table_max_rows.
    std::size_t observed_rows{0};
  };

  std::vector<column_state> _columns;
  std::size_t _live_candidates{0};

  void drop(std::size_t column_pos, std::string_view why);
};

}  // namespace sirius::late_mat
