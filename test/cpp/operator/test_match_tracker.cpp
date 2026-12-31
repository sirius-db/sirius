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

// Unit tests for match_tracker, which a hash join that preserves a side uses when both sides of a
// partition stay in several batches: it says when a recorded batch has completed a pair with
// every batch of the other side, and for the kernel that sets a batch's match bits.

#include "op/join/match_bits.hpp"
#include "op/join/match_tracker.hpp"

#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <catch.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

using sirius::op::join::join_side;
using sirius::op::join::match_tracker;
using sirius::op::join::match_word;
using sirius::op::join::match_words;

TEST_CASE("match tracker: a probe batch is ready once every pair has completed", "[match_tracker]")
{
  match_tracker tracker;
  // The build side is complete when a probe batch's first pair is issued, so its pairs are
  // declared at once.
  for (int build = 0; build < 3; ++build) {
    tracker.note_pair_issued(join_side::probe, 7, 2);
    CHECK_FALSE(tracker.close(join_side::probe, 7, 2, 3));
  }
  CHECK(tracker.pending() == 1);
  CHECK_FALSE(tracker.has_ready());
  CHECK_FALSE(tracker.complete_pair(join_side::probe, 7, 100));
  CHECK_FALSE(tracker.complete_pair(join_side::probe, 7, 102));
  CHECK_FALSE(tracker.has_ready());
  CHECK(tracker.complete_pair(join_side::probe, 7, 101));

  auto const ready = tracker.claim_ready();
  REQUIRE(ready.has_value());
  CHECK(ready->batch_id == 7);
  CHECK(ready->partition == 2);
  CHECK(ready->side == join_side::probe);
  CHECK_FALSE(tracker.claim_ready().has_value());

  tracker.finish(join_side::probe, 7);
  tracker.finish(join_side::probe, 7);
  CHECK(tracker.pending() == 0);
}

TEST_CASE("match tracker: a build batch waits for the probe side to be complete", "[match_tracker]")
{
  match_tracker tracker;
  // Probe batches arrive while the build batch is paired, so the number of pairs is unknown.
  tracker.note_pair_issued(join_side::build, 9, 0);
  CHECK_FALSE(tracker.complete_pair(join_side::build, 9, 1));
  tracker.note_pair_issued(join_side::build, 9, 0);
  CHECK_FALSE(tracker.complete_pair(join_side::build, 9, 2));
  CHECK_FALSE(tracker.has_ready());

  SECTION("every pair had completed when the probe side closed")
  {
    CHECK(tracker.close(join_side::build, 9, 0, 2));
    CHECK_FALSE(tracker.close(join_side::build, 9, 0, 2));  // repeated: nothing changes
  }
  SECTION("a pair is still to be issued when the probe side closes")
  {
    CHECK_FALSE(tracker.close(join_side::build, 9, 0, 3));
    tracker.note_pair_issued(join_side::build, 9, 0);
    CHECK(tracker.complete_pair(join_side::build, 9, 3));
  }
  auto const ready = tracker.claim_ready();
  REQUIRE(ready.has_value());
  CHECK(ready->batch_id == 9);
  CHECK(ready->side == join_side::build);
  CHECK_FALSE(tracker.claim_ready().has_value());
}

TEST_CASE("match tracker: a batch closed before its first pair starts a record", "[match_tracker]")
{
  match_tracker tracker;
  CHECK_FALSE(tracker.close(join_side::build, 4, 1, 1));
  CHECK(tracker.pending() == 1);
  tracker.note_pair_issued(join_side::build, 4, 1);
  CHECK(tracker.complete_pair(join_side::build, 4, 50));
}

TEST_CASE("match tracker: a pair that completes twice counts once", "[match_tracker]")
{
  match_tracker tracker;
  tracker.note_pair_issued(join_side::probe, 1, 0);
  tracker.note_pair_issued(join_side::probe, 1, 0);
  CHECK_FALSE(tracker.close(join_side::probe, 1, 0, 2));
  CHECK_FALSE(tracker.complete_pair(join_side::probe, 1, 10));
  CHECK_FALSE(tracker.complete_pair(join_side::probe, 1, 10));
  CHECK_FALSE(tracker.has_ready());
  CHECK(tracker.complete_pair(join_side::probe, 1, 11));
  CHECK_FALSE(tracker.complete_pair(join_side::probe, 1, 11));
  REQUIRE(tracker.claim_ready().has_value());
  CHECK_FALSE(tracker.claim_ready().has_value());
}

TEST_CASE("match tracker: both sides of a pair are recorded apart", "[match_tracker]")
{
  match_tracker tracker;
  // One probe batch against two build batches, as a FULL OUTER join records them.
  for (std::uint64_t build : {20U, 21U}) {
    tracker.note_pair_issued(join_side::probe, 5, 0);
    tracker.close(join_side::probe, 5, 0, 2);
    tracker.note_pair_issued(join_side::build, build, 0);
  }
  CHECK(tracker.bits(join_side::probe, 5) != tracker.bits(join_side::build, 20));
  CHECK_FALSE(tracker.complete_pair(join_side::probe, 5, 20));
  CHECK_FALSE(tracker.complete_pair(join_side::build, 20, 5));
  CHECK(tracker.complete_pair(join_side::probe, 5, 21));
  CHECK_FALSE(tracker.complete_pair(join_side::build, 21, 5));
  // The probe side closes with its one batch: both build batches are ready, oldest first.
  CHECK(tracker.close(join_side::build, 21, 0, 1));
  CHECK(tracker.close(join_side::build, 20, 0, 1));
  CHECK(tracker.claim_ready()->batch_id == 5);
  CHECK(tracker.claim_ready()->batch_id == 21);
  CHECK(tracker.claim_ready()->batch_id == 20);
}

// A join of an input with itself can receive one batch on both sides: the id says which batch,
// not which side.
TEST_CASE("match tracker: a batch id on both sides has a record on each", "[match_tracker]")
{
  match_tracker tracker;
  tracker.note_pair_issued(join_side::probe, 3, 0);
  CHECK_FALSE(tracker.close(join_side::probe, 3, 0, 1));
  tracker.note_pair_issued(join_side::build, 3, 0);
  CHECK(tracker.pending() == 2);
  CHECK(tracker.bits(join_side::probe, 3) != tracker.bits(join_side::build, 3));

  // The pair of the batch with itself completes once for each side.
  CHECK(tracker.complete_pair(join_side::probe, 3, 3));
  CHECK_FALSE(tracker.complete_pair(join_side::build, 3, 3));
  CHECK(tracker.close(join_side::build, 3, 0, 1));

  auto const first = tracker.claim_ready();
  REQUIRE(first.has_value());
  CHECK(first->batch_id == 3);
  CHECK(first->side == join_side::probe);
  tracker.finish(join_side::probe, 3);
  CHECK(tracker.pending() == 1);
  auto const second = tracker.claim_ready();
  REQUIRE(second.has_value());
  CHECK(second->batch_id == 3);
  CHECK(second->side == join_side::build);
  tracker.finish(join_side::build, 3);
  CHECK(tracker.pending() == 0);
}

TEST_CASE("match tracker: release_all drops every record and returns their bits", "[match_tracker]")
{
  match_tracker tracker;
  tracker.note_pair_issued(join_side::probe, 1, 0);
  tracker.note_pair_issued(join_side::build, 2, 0);
  // A batch that is ready and not yet claimed is dropped too.
  CHECK_FALSE(tracker.close(join_side::build, 6, 1, 1));
  tracker.note_pair_issued(join_side::build, 6, 1);
  CHECK(tracker.complete_pair(join_side::build, 6, 40));
  auto const kept = tracker.bits(join_side::probe, 1);

  auto const released = tracker.release_all();
  CHECK(released.size() == 3);
  CHECK(std::ranges::find(released, kept) != released.end());
  CHECK(tracker.pending() == 0);
  CHECK_FALSE(tracker.has_ready());
  CHECK_FALSE(tracker.claim_ready().has_value());
  CHECK(tracker.release_all().empty());
}

TEST_CASE("match tracker: misuse is an error", "[match_tracker]")
{
  match_tracker tracker;
  CHECK_THROWS_AS(tracker.complete_pair(join_side::probe, 1, 2), std::logic_error);
  CHECK_THROWS_AS(tracker.bits(join_side::probe, 1), std::logic_error);
  CHECK_THROWS_AS(tracker.close(join_side::probe, 1, 0, 0), std::logic_error);

  tracker.note_pair_issued(join_side::probe, 1, 0);
  // The batch has a record on the probe side only.
  CHECK_THROWS_AS(tracker.complete_pair(join_side::build, 1, 9), std::logic_error);
  CHECK_THROWS_AS(tracker.bits(join_side::build, 1), std::logic_error);
  CHECK_THROWS_AS(tracker.note_pair_issued(join_side::probe, 1, 3), std::logic_error);
  CHECK_FALSE(tracker.close(join_side::probe, 1, 0, 1));
  CHECK_THROWS_AS(tracker.close(join_side::probe, 1, 0, 2), std::logic_error);
  CHECK_THROWS_AS(tracker.note_pair_issued(join_side::probe, 1, 0), std::logic_error);
  CHECK(tracker.complete_pair(join_side::probe, 1, 9));
  CHECK_THROWS_AS(tracker.complete_pair(join_side::probe, 1, 8), std::logic_error);

  // A batch closed with two pairs and issued one cannot be closed at the pairs issued.
  tracker.note_pair_issued(join_side::build, 5, 0);
  CHECK_FALSE(tracker.close(join_side::build, 5, 0, 2));
  CHECK_THROWS_AS(tracker.close_issued(join_side::build, 5, 0), std::logic_error);
}

// A kept build is one recorded build batch. Its pairs are its probe tasks, which are issued one
// by one, so close_issued() declares them once no more can come.
TEST_CASE("match tracker: a kept build is ready once it is closed and its probe tasks completed",
          "[match_tracker][kept_build]")
{
  match_tracker tracker;
  for (int probe = 0; probe < 3; ++probe) {
    tracker.note_pair_issued(join_side::build, 40, 1);
  }
  CHECK_FALSE(tracker.complete_pair(join_side::build, 40, 100));
  CHECK_FALSE(tracker.complete_pair(join_side::build, 40, 101));
  CHECK(tracker.unclaimed() == 1);

  SECTION("closed before the last probe task completes")
  {
    CHECK_FALSE(tracker.close_issued(join_side::build, 40, 1));
    CHECK_FALSE(tracker.has_ready());
    CHECK(tracker.complete_pair(join_side::build, 40, 102));
  }
  SECTION("closed after the last probe task completed")
  {
    // Every issued task has completed, but more could still be issued: not ready.
    CHECK_FALSE(tracker.complete_pair(join_side::build, 40, 102));
    CHECK_FALSE(tracker.has_ready());
    CHECK(tracker.close_issued(join_side::build, 40, 1));
    CHECK_FALSE(tracker.close_issued(join_side::build, 40, 1));  // repeated: nothing changes
  }

  auto const ready = tracker.claim_ready();
  REQUIRE(ready.has_value());
  CHECK(ready->batch_id == 40);
  CHECK(ready->partition == 1);
  CHECK(ready->side == join_side::build);
  // Claimed once, and counted as issued from then on though its record stays until it finishes.
  CHECK_FALSE(tracker.claim_ready().has_value());
  CHECK(tracker.unclaimed() == 0);
  CHECK(tracker.pending() == 1);
  CHECK_FALSE(tracker.close_issued(join_side::build, 40, 1));
  CHECK_FALSE(tracker.has_ready());
  tracker.finish(join_side::build, 40);
  CHECK(tracker.pending() == 0);
}

TEST_CASE("match tracker: a kept build no probe task reached is ready when closed",
          "[match_tracker][kept_build]")
{
  match_tracker tracker;
  CHECK(tracker.close_issued(join_side::build, 8, 0));
  CHECK(tracker.unclaimed() == 1);
  auto const ready = tracker.claim_ready();
  REQUIRE(ready.has_value());
  CHECK(ready->batch_id == 8);
  // No task made its bits.
  CHECK(tracker.bits(join_side::build, 8)->words == nullptr);
  CHECK_THROWS_AS(tracker.note_pair_issued(join_side::build, 8, 0), std::logic_error);
}

TEST_CASE("match tracker: a kept build's probe task that runs twice counts once",
          "[match_tracker][kept_build]")
{
  match_tracker tracker;
  tracker.note_pair_issued(join_side::build, 2, 0);
  tracker.note_pair_issued(join_side::build, 2, 0);
  CHECK_FALSE(tracker.close_issued(join_side::build, 2, 0));
  // The task of probe batch 11 ran out of memory after it had completed once, and ran again.
  CHECK_FALSE(tracker.complete_pair(join_side::build, 2, 11));
  CHECK_FALSE(tracker.complete_pair(join_side::build, 2, 11));
  CHECK_FALSE(tracker.has_ready());
  CHECK(tracker.complete_pair(join_side::build, 2, 12));
  REQUIRE(tracker.claim_ready().has_value());
  CHECK_FALSE(tracker.claim_ready().has_value());
}

TEST_CASE("match tracker: a kept build is made ready once by probe tasks completing at once",
          "[match_tracker][kept_build]")
{
  constexpr std::uint64_t probes  = 64;
  constexpr std::size_t threads_n = 8;
  match_tracker tracker;
  for (std::uint64_t probe = 0; probe < probes; ++probe) {
    tracker.note_pair_issued(join_side::build, 5, 3);
  }
  // Closing races with the completions, as the poll that closes a build does with its tasks.
  std::atomic<int> made_ready{0};
  std::vector<std::thread> threads;
  for (std::size_t t = 0; t < threads_n; ++t) {
    threads.emplace_back([&, t] {
      for (std::uint64_t probe = t; probe < probes; probe += threads_n) {
        if (tracker.complete_pair(join_side::build, 5, probe)) { ++made_ready; }
      }
    });
  }
  threads.emplace_back([&] {
    if (tracker.close_issued(join_side::build, 5, 3)) { ++made_ready; }
  });
  for (auto& thread : threads) {
    thread.join();
  }
  CHECK(made_ready.load() == 1);
  REQUIRE(tracker.claim_ready().has_value());
  CHECK_FALSE(tracker.claim_ready().has_value());
}

TEST_CASE("match tracker: a kept build that stops early gives its bits back",
          "[match_tracker][kept_build]")
{
  match_tracker tracker;
  tracker.note_pair_issued(join_side::build, 30, 0);
  tracker.note_pair_issued(join_side::build, 30, 0);
  auto const bits = tracker.bits(join_side::build, 30);
  CHECK_FALSE(tracker.complete_pair(join_side::build, 30, 1));
  // A LIMIT above the join was met: its second probe task never completes.
  auto const released = tracker.release_all();
  REQUIRE(released.size() == 1);
  CHECK(released.front() == bits);
  CHECK(tracker.pending() == 0);
  CHECK(tracker.unclaimed() == 0);
  CHECK_FALSE(tracker.has_ready());
}

TEST_CASE("mark_row_bits sets the bit of every named row, from several streams at once",
          "[match_tracker][match_bits]")
{
  constexpr std::size_t rows      = 1000;
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  rmm::device_uvector<match_word> bits(match_words(rows), stream);
  REQUIRE(cudaMemsetAsync(bits.data(), 0, bits.size() * sizeof(match_word), stream.get()) ==
          cudaSuccess);
  stream.sync();

  // Four tasks mark the rows of one residue class each; rows of the fifth class stay unmarked.
  // Rows of different classes share words, so a plain store would lose bits. Catch2 assertions
  // are not thread-safe, so each task reports its CUDA status instead.
  constexpr std::size_t classes = 5;
  std::vector<cudaError_t> copied(classes - 1, cudaSuccess);
  std::vector<std::thread> tasks;
  for (std::size_t residue = 0; residue + 1 < classes; ++residue) {
    tasks.emplace_back([&, residue] {
      rmm::cuda_stream own;
      ::cuda::stream_ref const own_ref{own};
      std::vector<cudf::size_type> host;
      for (std::size_t row = residue; row < rows; row += classes) {
        host.push_back(static_cast<cudf::size_type>(row));
        host.push_back(static_cast<cudf::size_type>(row));  // a row may repeat
      }
      rmm::device_uvector<cudf::size_type> indices(host.size(), own_ref);
      copied[residue] = cudaMemcpyAsync(indices.data(),
                                        host.data(),
                                        host.size() * sizeof(cudf::size_type),
                                        cudaMemcpyHostToDevice,
                                        own_ref.get());
      sirius::op::join::mark_row_bits(bits, indices, own_ref);
      own_ref.sync();
    });
  }
  for (auto& task : tasks) {
    task.join();
  }
  for (auto const status : copied) {
    REQUIRE(status == cudaSuccess);
  }

  std::vector<match_word> host(bits.size());
  REQUIRE(cudaMemcpy(
            host.data(), bits.data(), host.size() * sizeof(match_word), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  std::size_t wrong = 0;
  for (std::size_t bit = 0; bit < host.size() * sirius::op::join::match_word_bits; ++bit) {
    bool const set =
      (host[sirius::op::join::match_word_of(bit)] & sirius::op::join::match_bit_of(bit)) != 0U;
    bool const expected = bit < rows && bit % classes != classes - 1;
    if (set != expected) { ++wrong; }
  }
  // Bits past the last row stay zero, and no bit of a marked row was lost.
  CHECK(wrong == 0);
}

TEST_CASE("set_row_indices and unset_row_indices list the marked and the unmarked rows in order",
          "[match_tracker][match_bits]")
{
  // Not a multiple of the word size: the unset bits past the last row are not rows.
  constexpr std::size_t rows      = 1000;
  ::cuda::stream_ref const stream = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();
  rmm::device_uvector<match_word> bits(match_words(rows), stream);
  REQUIRE(cudaMemsetAsync(bits.data(), 0, bits.size() * sizeof(match_word), stream.get()) ==
          cudaSuccess);
  auto const rows_where = [&](bool set, std::size_t covered) {
    auto const count   = static_cast<cudf::size_type>(covered);
    auto const indices = set ? sirius::op::join::set_row_indices(bits, count, stream, mr)
                             : sirius::op::join::unset_row_indices(bits, count, stream, mr);
    stream.sync();
    std::vector<cudf::size_type> host(indices.size());
    if (!host.empty()) {
      REQUIRE(cudaMemcpy(host.data(),
                         indices.data(),
                         host.size() * sizeof(cudf::size_type),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    return host;
  };
  auto const unset_rows = [&](std::size_t covered) { return rows_where(false, covered); };
  auto const set_rows   = [&](std::size_t covered) { return rows_where(true, covered); };
  auto const mark       = [&](std::vector<cudf::size_type> const& marked) {
    rmm::device_uvector<cudf::size_type> indices(marked.size(), stream);
    REQUIRE(cudaMemcpyAsync(indices.data(),
                            marked.data(),
                            marked.size() * sizeof(cudf::size_type),
                            cudaMemcpyHostToDevice,
                            stream.get()) == cudaSuccess);
    sirius::op::join::mark_row_bits(bits, indices, stream);
    stream.sync();
  };

  // No bit is set: every row, and none of a batch without rows.
  std::vector<cudf::size_type> all_rows(rows);
  std::iota(all_rows.begin(), all_rows.end(), 0);
  CHECK(unset_rows(rows) == all_rows);
  CHECK(unset_rows(0).empty());
  CHECK(set_rows(rows).empty());
  CHECK(set_rows(0).empty());

  // Every third row is marked.
  std::vector<cudf::size_type> marked;
  std::vector<cudf::size_type> expected;
  for (auto const row : all_rows) {
    (row % 3 == 0 ? marked : expected).push_back(row);
  }
  mark(marked);
  CHECK(unset_rows(rows) == expected);
  CHECK(set_rows(rows) == marked);

  // Every row is marked: no row is left.
  mark(all_rows);
  CHECK(unset_rows(rows).empty());
  CHECK(set_rows(rows) == all_rows);
}
