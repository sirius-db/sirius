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

// Unit tests for probe_match_tracker, which a LEFT or ANTI hash join uses when the build of a
// partition stays in several batches: it remembers which rows of a probe batch matched across the
// batch's pair tasks, and says when the last of them has completed.

#include "op/join/probe_match_tracker.hpp"

#include <catch.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

using sirius::op::join::match_word;
using sirius::op::join::match_words;
using sirius::op::join::matched_rows;
using sirius::op::join::probe_match_tracker;

namespace {

// One bit per row of a batch of @p rows rows, set for the rows in @p set.
std::vector<match_word> bits_of(std::size_t rows, std::vector<std::size_t> const& set)
{
  std::vector<match_word> bits(match_words(rows), 0);
  for (auto const row : set) {
    bits[row / 32] |= match_word{1} << (row % 32);
  }
  return bits;
}

}  // namespace

TEST_CASE("probe match tracker: a batch is ready only after its last pair completes",
          "[probe_match_tracker]")
{
  probe_match_tracker tracker;
  constexpr std::uint64_t batch = 7;
  for (int i = 0; i < 3; ++i) {
    tracker.note_pair_issued(batch, /*partition=*/2, /*build_batches=*/3);
  }
  REQUIRE(tracker.pending() == 1);

  // All three pairs are issued, none has completed: issuing is not completing.
  REQUIRE_FALSE(tracker.has_ready());
  REQUIRE_FALSE(tracker.claim_ready().has_value());

  // The pairs complete out of order.
  REQUIRE_FALSE(tracker.complete_pair(batch, /*build_batch_id=*/102, 40, bits_of(40, {1})));
  REQUIRE_FALSE(tracker.has_ready());
  REQUIRE_FALSE(tracker.complete_pair(batch, 100, 40, bits_of(40, {})));
  REQUIRE_FALSE(tracker.has_ready());
  REQUIRE(tracker.complete_pair(batch, 101, 40, bits_of(40, {39})));
  REQUIRE(tracker.has_ready());

  auto const ready = tracker.claim_ready();
  REQUIRE(ready.has_value());
  REQUIRE(ready->probe_batch_id == batch);
  REQUIRE(ready->partition == 2);
  // Claimed once.
  REQUIRE_FALSE(tracker.has_ready());
  REQUIRE_FALSE(tracker.claim_ready().has_value());
}

TEST_CASE("probe match tracker: pairs may complete while later pairs are still being issued",
          "[probe_match_tracker]")
{
  probe_match_tracker tracker;
  constexpr std::uint64_t batch = 1;
  tracker.note_pair_issued(batch, 0, 2);
  // The first pair completes before the second is issued: the batch is not ready, because it has
  // two build batches.
  REQUIRE_FALSE(tracker.complete_pair(batch, 100, 8, bits_of(8, {0})));
  REQUIRE_FALSE(tracker.has_ready());
  tracker.note_pair_issued(batch, 0, 2);
  REQUIRE(tracker.complete_pair(batch, 101, 8, bits_of(8, {3})));
}

TEST_CASE("probe match tracker: a pair that completes twice counts once", "[probe_match_tracker]")
{
  probe_match_tracker tracker;
  constexpr std::uint64_t batch = 4;
  tracker.note_pair_issued(batch, 0, 2);
  tracker.note_pair_issued(batch, 0, 2);
  REQUIRE_FALSE(tracker.complete_pair(batch, 100, 8, bits_of(8, {2})));
  // The same pair again: its bits change nothing, and the batch is not ready, because the pair
  // with the other build batch has not completed.
  REQUIRE_FALSE(tracker.complete_pair(batch, 100, 8, bits_of(8, {2})));
  REQUIRE_FALSE(tracker.has_ready());
  REQUIRE(tracker.complete_pair(batch, 101, 8, bits_of(8, {5})));
  // A repeat after the batch became ready does not make it ready a second time.
  REQUIRE_FALSE(tracker.complete_pair(batch, 101, 8, bits_of(8, {5})));
  REQUIRE(tracker.claim_ready().has_value());
  REQUIRE_FALSE(tracker.claim_ready().has_value());
  REQUIRE(tracker.matched(batch).bits == bits_of(8, {2, 5}));
}

TEST_CASE("probe match tracker: the matches of every pair are merged", "[probe_match_tracker]")
{
  probe_match_tracker tracker;
  constexpr std::uint64_t batch = 3;
  constexpr std::size_t rows    = 70;  // three words, the last one partly used
  for (int i = 0; i < 3; ++i) {
    tracker.note_pair_issued(batch, 0, 3);
  }
  tracker.complete_pair(batch, 100, rows, bits_of(rows, {0, 33}));
  // The same row matched by two build batches, and a row in the last word.
  tracker.complete_pair(batch, 101, rows, bits_of(rows, {33, 69}));
  tracker.complete_pair(batch, 102, rows, bits_of(rows, {}));
  REQUIRE(tracker.claim_ready().has_value());

  auto const matched = tracker.matched(batch);
  REQUIRE(matched.rows == rows);
  REQUIRE(matched.bits == bits_of(rows, {0, 33, 69}));
  REQUIRE(matched.unmatched_count() == rows - 3);

  // The unmatched bits are the complement within the batch's rows: bits past the last row stay
  // zero, so they select no row.
  auto const unmatched = matched.unmatched_bits();
  REQUIRE(unmatched.size() == match_words(rows));
  REQUIRE((unmatched[0] & 1U) == 0);
  REQUIRE((unmatched[0] & 2U) == 2U);
  REQUIRE((unmatched[1] & 2U) == 0);
  REQUIRE(unmatched[2] == ((match_word{1} << 5) - 1));  // rows 64 to 68; row 69 matched
}

TEST_CASE("probe match tracker: a full last word and an empty batch", "[probe_match_tracker]")
{
  SECTION("64 rows fill two words")
  {
    matched_rows const none{64, bits_of(64, {})};
    REQUIRE(none.unmatched_count() == 64);
    REQUIRE(none.unmatched_bits() == std::vector<match_word>{~match_word{0}, ~match_word{0}});
  }
  SECTION("a batch with no rows has no bits")
  {
    probe_match_tracker tracker;
    tracker.note_pair_issued(9, 0, 1);
    REQUIRE(tracker.complete_pair(9, 100, 0, {}));
    REQUIRE(tracker.claim_ready().has_value());
    auto const matched = tracker.matched(9);
    REQUIRE(matched.rows == 0);
    REQUIRE(matched.bits.empty());
    REQUIRE(matched.unmatched_count() == 0);
    REQUIRE(matched.unmatched_bits().empty());
  }
}

TEST_CASE("probe match tracker: ready batches are claimed oldest first", "[probe_match_tracker]")
{
  probe_match_tracker tracker;
  for (std::uint64_t batch : {10, 11, 12}) {
    tracker.note_pair_issued(batch, batch % 2, 1);
  }
  REQUIRE(tracker.pending() == 3);
  // They become ready in the order 12, 10, 11.
  for (std::uint64_t batch : {12, 10, 11}) {
    REQUIRE(tracker.complete_pair(batch, 100, 4, bits_of(4, {})));
  }
  for (std::uint64_t expected : {12, 10, 11}) {
    auto const ready = tracker.claim_ready();
    REQUIRE(ready.has_value());
    REQUIRE(ready->probe_batch_id == expected);
    REQUIRE(ready->partition == expected % 2);
  }
  REQUIRE_FALSE(tracker.claim_ready().has_value());

  // A record lasts until it is finished, so a retried last step still finds its bits.
  REQUIRE(tracker.pending() == 3);
  REQUIRE(tracker.matched(10).rows == 4);
  tracker.finish(10);
  tracker.finish(10);  // repeated: ignored
  REQUIRE(tracker.pending() == 2);
  REQUIRE_THROWS_AS(tracker.matched(10), std::logic_error);
}

TEST_CASE("probe match tracker: misuse is an error", "[probe_match_tracker]")
{
  probe_match_tracker tracker;
  SECTION("a pair without a build batch")
  {
    REQUIRE_THROWS_AS(tracker.note_pair_issued(1, 0, 0), std::logic_error);
  }
  SECTION("more pairs than build batches")
  {
    tracker.note_pair_issued(1, 0, 1);
    REQUIRE_THROWS_AS(tracker.note_pair_issued(1, 0, 1), std::logic_error);
  }
  SECTION("a batch whose partition or build batch count changes")
  {
    tracker.note_pair_issued(1, 0, 2);
    REQUIRE_THROWS_AS(tracker.note_pair_issued(1, 1, 2), std::logic_error);
    REQUIRE_THROWS_AS(tracker.note_pair_issued(1, 0, 3), std::logic_error);
  }
  SECTION("a completion without a record, or of a pair that was not issued")
  {
    REQUIRE_THROWS_AS(tracker.complete_pair(1, 100, 4, bits_of(4, {})), std::logic_error);
    tracker.note_pair_issued(1, 0, 2);
    tracker.complete_pair(1, 100, 4, bits_of(4, {}));
    // One pair was issued and has completed; a second build batch cannot complete yet.
    REQUIRE_THROWS_AS(tracker.complete_pair(1, 101, 4, bits_of(4, {})), std::logic_error);
  }
  SECTION("a row count that changes between pairs, or bits of the wrong size")
  {
    tracker.note_pair_issued(1, 0, 2);
    tracker.note_pair_issued(1, 0, 2);
    tracker.complete_pair(1, 100, 4, bits_of(4, {}));
    REQUIRE_THROWS_AS(tracker.complete_pair(1, 101, 5, bits_of(5, {})), std::logic_error);
    REQUIRE_THROWS_AS(tracker.complete_pair(1, 101, 40, bits_of(4, {})), std::logic_error);
  }
  SECTION("reading a batch that has not been claimed")
  {
    tracker.note_pair_issued(1, 0, 1);
    tracker.complete_pair(1, 100, 4, bits_of(4, {}));
    REQUIRE_THROWS_AS(tracker.matched(1), std::logic_error);
  }
}
