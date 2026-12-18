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

// Unit tests for the pure decision helpers that drive the STANDARD / MIXED_JOIN
// partial-barrier hash-join path (batches arrive progressively on each side):
//   - next_cross_schedule_pair():    finds/claims the next per-partition
//                                    (probe, build) cross-product pair.
//   - collect_cross_schedule_discards(): frees batches once fully consumed.
//   - peek_cross_schedule_kind():    non-mutating hint classification.
//
// These are GPU-free and pipeline-free, so they exercise the highest-risk logic
// (progressive discovery, the exact pop-when-safe rule, completion) determin-
// istically. End-to-end multi-batch streaming is covered by the [mgpu] tests,
// which also exercise refresh_cross_schedule's non-INNER whole-side guard.

#include "op/join_cross_schedule.hpp"

#include <catch.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

using sirius::op::collect_cross_schedule_discards;
using sirius::op::cross_schedule_discard;
using sirius::op::cross_schedule_kind;
using sirius::op::cross_schedule_orphan;
using sirius::op::has_pending_cross_orphan;
using sirius::op::merge_cross_schedule_batch_ids;
using sirius::op::next_cross_schedule_orphan;
using sirius::op::next_cross_schedule_pair;
using sirius::op::pairing_weighted_probe_bytes;
using sirius::op::partition_cross_schedule;
using sirius::op::peek_cross_schedule_kind;

namespace {

// Build one partition's schedule pre-populated with the given probe/build batch IDs, mirroring what
// refresh_cross_schedule would have discovered (paired counts start at zero).
partition_cross_schedule make_partition(std::vector<uint64_t> const& probe_ids,
                                        std::vector<uint64_t> const& build_ids)
{
  partition_cross_schedule c;
  for (uint64_t id : probe_ids) {
    c.probe_id_seen.insert(id);
    c.probe_ids.push_back(id);
    c.probe_paired_count.push_back(0);
  }
  for (uint64_t id : build_ids) {
    c.build_id_seen.insert(id);
    c.build_ids.push_back(id);
    c.build_paired_count.push_back(0);
  }
  return c;
}

// Drain every schedulable pair, returning the emitted (partition, probe_idx, build_idx) triples.
std::vector<std::array<std::size_t, 3>> drain_all_pairs(
  std::vector<partition_cross_schedule>& cross, bool probe_finished, bool build_finished)
{
  std::vector<std::array<std::size_t, 3>> out;
  for (;;) {
    auto step = next_cross_schedule_pair(cross, probe_finished, build_finished);
    if (step.kind != cross_schedule_kind::emit_pair) { break; }
    out.push_back({step.partition, step.probe_idx, step.build_idx});
  }
  return out;
}

bool has_discard(std::vector<cross_schedule_discard> const& ds,
                 std::size_t partition,
                 bool is_build,
                 uint64_t batch_id)
{
  return std::any_of(ds.begin(), ds.end(), [&](cross_schedule_discard const& d) {
    return d.partition == partition && d.is_build == is_build && d.batch_id == batch_id;
  });
}

}  // namespace

//===----------------------------------------------------------------------===//
// next_cross_schedule_pair — enumeration & completion
//===----------------------------------------------------------------------===//

TEST_CASE("cross schedule enumerates the full per-partition grid once", "[cross_schedule]")
{
  // LEFT shape: build folded to one batch, probe streams three batches.
  std::vector<partition_cross_schedule> cross{make_partition({10, 11, 12}, {20})};

  auto pairs = drain_all_pairs(cross, /*probe_finished=*/false, /*build_finished=*/false);
  REQUIRE(pairs.size() == 3);
  // Each probe index paired exactly once against the single build index 0.
  REQUIRE(pairs == std::vector<std::array<std::size_t, 3>>{{0, 0, 0}, {0, 1, 0}, {0, 2, 0}});
  REQUIRE(cross[0].probe_paired_count == std::vector<uint32_t>{1, 1, 1});
  REQUIRE(cross[0].build_paired_count == std::vector<uint32_t>{3});

  // No pair remains; build producer not finished -> wait on build.
  auto again = next_cross_schedule_pair(cross, false, false);
  REQUIRE(again.kind == cross_schedule_kind::wait_build);
}

TEST_CASE("cross schedule produces the INNER cross product over both streaming sides",
          "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({10, 11}, {20, 21})};
  auto pairs = drain_all_pairs(cross, false, false);
  REQUIRE(pairs.size() == 4);
  REQUIRE(cross[0].probe_paired_count == std::vector<uint32_t>{2, 2});
  REQUIRE(cross[0].build_paired_count == std::vector<uint32_t>{2, 2});
}

TEST_CASE("cross schedule waits on the still-running producer, done only when both finish",
          "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({10}, {20})};
  (void)drain_all_pairs(cross, false, false);  // schedule the lone pair

  // Build still producing -> wait_build; then probe still producing -> wait_probe; both done ->
  // done.
  REQUIRE(next_cross_schedule_pair(cross, false, false).kind == cross_schedule_kind::wait_build);
  REQUIRE(next_cross_schedule_pair(cross, false, true).kind == cross_schedule_kind::wait_probe);
  REQUIRE(next_cross_schedule_pair(cross, true, true).kind == cross_schedule_kind::done);
}

TEST_CASE("cross schedule discovers newly-arrived batches on later calls", "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({10}, {20})};
  REQUIRE(next_cross_schedule_pair(cross, false, false).kind == cross_schedule_kind::emit_pair);
  REQUIRE(next_cross_schedule_pair(cross, false, false).kind != cross_schedule_kind::emit_pair);

  // A new probe batch arrives (as refresh_cross_schedule would append it).
  cross[0].probe_id_seen.insert(11);
  cross[0].probe_ids.push_back(11);
  cross[0].probe_paired_count.push_back(0);

  auto step = next_cross_schedule_pair(cross, false, false);
  REQUIRE(step.kind == cross_schedule_kind::emit_pair);
  REQUIRE(step.probe_idx == 1);
  REQUIRE(step.build_idx == 0);
  // The already-scheduled (0,0) pair is not re-emitted.
  REQUIRE(next_cross_schedule_pair(cross, false, false).kind != cross_schedule_kind::emit_pair);
}

//===----------------------------------------------------------------------===//
// peek_cross_schedule_kind — non-mutating hint classification
//===----------------------------------------------------------------------===//

TEST_CASE("peek reports emit_pair while any pair is unscheduled, even after both finish",
          "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({10}, {20})};
  // Unscheduled pair must be emitted (drained) before the operator can be done.
  REQUIRE(peek_cross_schedule_kind(cross, true, true) == cross_schedule_kind::emit_pair);
  (void)next_cross_schedule_pair(cross, true, true);
  REQUIRE(peek_cross_schedule_kind(cross, true, true) == cross_schedule_kind::done);
  REQUIRE(peek_cross_schedule_kind(cross, false, true) == cross_schedule_kind::wait_probe);
  REQUIRE(peek_cross_schedule_kind(cross, true, false) == cross_schedule_kind::wait_build);
}

//===----------------------------------------------------------------------===//
// collect_cross_schedule_discards — the exact pop-when-safe rule
//===----------------------------------------------------------------------===//

TEST_CASE("discards free a probe batch only after build finishes and it is fully paired",
          "[cross_schedule]")
{
  // LEFT shape: probe {10,11,12} x build {20}.
  std::vector<partition_cross_schedule> cross{make_partition({10, 11, 12}, {20})};
  (void)drain_all_pairs(cross, false, false);

  // Nothing frees while producers still run.
  REQUIRE(collect_cross_schedule_discards(cross, false, false).empty());

  // Build finished: every fully-paired probe batch frees; the build batch stays (probe not done).
  auto d1 =
    collect_cross_schedule_discards(cross, /*probe_finished=*/false, /*build_finished=*/true);
  REQUIRE(d1.size() == 3);
  REQUIRE(has_discard(d1, 0, /*is_build=*/false, 10));
  REQUIRE(has_discard(d1, 0, false, 11));
  REQUIRE(has_discard(d1, 0, false, 12));
  // Idempotent: already-popped probe batches are not returned again.
  REQUIRE(collect_cross_schedule_discards(cross, false, true).empty());

  // Probe finished too: the folded build batch (paired with all 3 probes) frees.
  auto d2 =
    collect_cross_schedule_discards(cross, /*probe_finished=*/true, /*build_finished=*/true);
  REQUIRE(d2.size() == 1);
  REQUIRE(has_discard(d2, 0, /*is_build=*/true, 20));
}

TEST_CASE("discards never free a batch while the opposite producer is still open",
          "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({10}, {20})};
  (void)drain_all_pairs(cross, false, false);

  // Probe finished but build still open: the build batch frees (paired with all probes), but the
  // probe batch must NOT free (a new build batch could still pair with it).
  auto d =
    collect_cross_schedule_discards(cross, /*probe_finished=*/true, /*build_finished=*/false);
  REQUIRE(d.size() == 1);
  REQUIRE(has_discard(d, 0, /*is_build=*/true, 20));
  REQUIRE_FALSE(has_discard(d, 0, /*is_build=*/false, 10));
}

TEST_CASE("discards skip the empty-opposite-side case (handled by the orphan path)",
          "[cross_schedule]")
{
  // A probe batch with no build batches at all: no pair exists, so the discard sweep does not free
  // it; the empty-opposite case is drained by the orphan path instead (tested below).
  std::vector<partition_cross_schedule> cross{make_partition({10}, {})};
  REQUIRE(collect_cross_schedule_discards(cross, true, true).empty());
}

//===----------------------------------------------------------------------===//
// collect_cross_schedule_discards — per-partition completion
//===----------------------------------------------------------------------===//

namespace {

// Every discarded batch must already have been paired with every batch of its partition's
// opposite side; otherwise a later pair would read a freed batch.
void require_discards_fully_paired(std::vector<partition_cross_schedule> const& cross,
                                   std::vector<cross_schedule_discard> const& ds)
{
  for (auto const& d : ds) {
    auto const& c   = cross[d.partition];
    auto const& own = d.is_build ? c.build_ids : c.probe_ids;
    auto const& opp = d.is_build ? c.probe_ids : c.build_ids;
    auto const index =
      static_cast<std::size_t>(std::find(own.begin(), own.end(), d.batch_id) - own.begin());
    REQUIRE(index < own.size());
    REQUIRE((d.is_build ? c.probe_complete : c.build_complete));
    for (std::size_t k = 0; k < opp.size(); ++k) {
      auto const key = d.is_build ? sirius::op::encode_cross_pair(k, index)
                                  : sirius::op::encode_cross_pair(index, k);
      REQUIRE(c.scheduled_pairs.count(key) == 1);
    }
  }
}

}  // namespace

TEST_CASE("a complete build partition frees its paired probe batches while producers run",
          "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({10, 11}, {20}),
                                              make_partition({12}, {21})};
  (void)drain_all_pairs(cross, false, false);

  // Partition 0's build side is complete; partition 1's is not. Neither producer has finished.
  cross[0].build_complete = true;
  auto d                  = collect_cross_schedule_discards(cross, false, false);
  REQUIRE(d.size() == 2);
  REQUIRE(has_discard(d, 0, /*is_build=*/false, 10));
  REQUIRE(has_discard(d, 0, false, 11));
  // The build batch waits for its own partition's probe side, and partition 1 keeps its probe.
  REQUIRE_FALSE(has_discard(d, 0, /*is_build=*/true, 20));
  REQUIRE_FALSE(has_discard(d, 1, false, 12));

  cross[0].probe_complete = true;
  auto d2                 = collect_cross_schedule_discards(cross, false, false);
  REQUIRE(d2.size() == 1);
  REQUIRE(has_discard(d2, 0, /*is_build=*/true, 20));
  REQUIRE(collect_cross_schedule_discards(cross, false, false).empty());
}

TEST_CASE("an early-complete partition frees each batch only after its last pair",
          "[cross_schedule]")
{
  // INNER grid with both sides streaming: 3 probe x 2 build batches. Both sides complete before
  // any pair is scheduled.
  std::vector<partition_cross_schedule> cross{make_partition({10, 11, 12}, {20, 21})};
  cross[0].probe_complete = true;
  cross[0].build_complete = true;
  REQUIRE(collect_cross_schedule_discards(cross, false, false).empty());

  std::size_t freed = 0;
  for (;;) {
    auto step = next_cross_schedule_pair(cross, false, false);
    if (step.kind != cross_schedule_kind::emit_pair) { break; }
    auto d = collect_cross_schedule_discards(cross, false, false);
    require_discards_fully_paired(cross, d);
    freed += d.size();
  }
  REQUIRE(freed == 5);
}

TEST_CASE("a partition that retains its probe batches frees only its build batches",
          "[cross_schedule]")
{
  // 2 probe x 2 build batches, both sides complete and every pair scheduled. The consumer still
  // needs each probe batch for one more task, so pairing must not free them.
  std::vector<partition_cross_schedule> cross{make_partition({10, 11}, {20, 21}),
                                              make_partition({12}, {22})};
  cross[0].retain_probe = true;
  for (auto& c : cross) {
    c.probe_complete = true;
    c.build_complete = true;
  }
  (void)drain_all_pairs(cross, true, true);

  auto d = collect_cross_schedule_discards(cross, true, true);
  REQUIRE(d.size() == 4);
  REQUIRE(has_discard(d, 0, /*is_build=*/true, 20));
  REQUIRE(has_discard(d, 0, true, 21));
  REQUIRE_FALSE(has_discard(d, 0, /*is_build=*/false, 10));
  REQUIRE_FALSE(has_discard(d, 0, false, 11));
  // A partition without the flag frees both sides as before.
  REQUIRE(has_discard(d, 1, false, 12));
  REQUIRE(has_discard(d, 1, true, 22));
  REQUIRE(cross[0].probe_popped.empty());
  REQUIRE(collect_cross_schedule_discards(cross, true, true).empty());
}

TEST_CASE("a partition that retains its build batches frees only its probe batches",
          "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({10, 11}, {20, 21})};
  cross[0].retain_build   = true;
  cross[0].probe_complete = true;
  cross[0].build_complete = true;
  (void)drain_all_pairs(cross, true, true);

  auto d = collect_cross_schedule_discards(cross, true, true);
  REQUIRE(d.size() == 2);
  REQUIRE(has_discard(d, 0, /*is_build=*/false, 10));
  REQUIRE(has_discard(d, 0, false, 11));
  REQUIRE(cross[0].build_popped.empty());
}

TEST_CASE("further probe batches are claimed for the build batch of a pair", "[cross_schedule]")
{
  // 4 probe x 2 build batches. The first pair is (probe 10, build 20).
  std::vector<partition_cross_schedule> cross{make_partition({10, 11, 12, 13}, {20, 21})};
  auto const step = next_cross_schedule_pair(cross, false, false);
  REQUIRE(step.kind == cross_schedule_kind::emit_pair);
  REQUIRE(step.probe_idx == 0);
  REQUIRE(step.build_idx == 0);
  cross[0].probe_popped.insert(13);  // already freed: never offered

  // The pair's own probe batch is not offered again; of the others, the caller takes probe 12.
  std::vector<std::size_t> offered;
  auto const claimed = claim_cross_schedule_probes(cross[0], step.build_idx, [&](std::size_t i) {
    offered.push_back(i);
    return i == 2;
  });
  REQUIRE(offered == std::vector<std::size_t>{1, 2});
  REQUIRE(claimed == std::vector<std::size_t>{2});
  REQUIRE(cross[0].probe_paired_count[2] == 1);
  REQUIRE(cross[0].build_paired_count[0] == 2);

  // The claimed pair is not issued again: (10,21), (11,20), (11,21), (12,21), (13,20), (13,21).
  std::size_t pairs = 0;
  for (;;) {
    auto const next = next_cross_schedule_pair(cross, false, false);
    if (next.kind != cross_schedule_kind::emit_pair) { break; }
    REQUIRE_FALSE((next.probe_idx == 2 && next.build_idx == 0));
    ++pairs;
  }
  REQUIRE(pairs == 6);
}

TEST_CASE("with complete_build_only a partition's pairs wait for its build side to complete",
          "[cross_schedule]")
{
  // Partition 0 has two build batches so far and may get more; partition 1's build is complete.
  std::vector<partition_cross_schedule> cross{make_partition({10}, {20, 21}),
                                              make_partition({11}, {22})};
  cross[1].build_complete = true;

  REQUIRE(peek_cross_schedule_kind(cross, false, false, /*complete_build_only=*/true) ==
          cross_schedule_kind::emit_pair);
  auto step = next_cross_schedule_pair(cross, false, false, /*complete_build_only=*/true);
  REQUIRE(step.kind == cross_schedule_kind::emit_pair);
  REQUIRE(step.partition == 1);
  // Partition 0 has unscheduled pairs, but they wait on the build producer.
  REQUIRE(peek_cross_schedule_kind(cross, false, false, true) == cross_schedule_kind::wait_build);
  REQUIRE(next_cross_schedule_pair(cross, false, false, true).kind ==
          cross_schedule_kind::wait_build);
  REQUIRE(cross[0].scheduled_pairs.empty());
  // Without the restriction they are schedulable at once.
  REQUIRE(peek_cross_schedule_kind(cross, false, false) == cross_schedule_kind::emit_pair);

  // A third build batch arrives and the partition completes: all three pairs are issued.
  merge_cross_schedule_batch_ids(cross[0], {}, {23});
  cross[0].build_complete = true;
  std::size_t pairs       = 0;
  while (next_cross_schedule_pair(cross, false, false, true).kind ==
         cross_schedule_kind::emit_pair) {
    ++pairs;
  }
  REQUIRE(pairs == 3);
  REQUIRE(cross[0].probe_paired_count[0] == 3);

  // A finished build producer completes every partition.
  std::vector<partition_cross_schedule> late{make_partition({10}, {20, 21})};
  REQUIRE(peek_cross_schedule_kind(late, false, /*build_finished=*/true, true) ==
          cross_schedule_kind::emit_pair);
}

TEST_CASE("a partition completing late frees its already-paired batches at once",
          "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({10}, {20})};
  (void)drain_all_pairs(cross, false, false);
  REQUIRE(collect_cross_schedule_discards(cross, false, false).empty());

  // More batches arrive on both sides before either side completes.
  merge_cross_schedule_batch_ids(cross[0], {10, 11}, {20, 21});
  (void)drain_all_pairs(cross, false, false);
  REQUIRE(collect_cross_schedule_discards(cross, false, false).empty());

  cross[0].build_complete = true;
  auto d                  = collect_cross_schedule_discards(cross, false, false);
  require_discards_fully_paired(cross, d);
  REQUIRE(d.size() == 2);
  REQUIRE(has_discard(d, 0, /*is_build=*/false, 10));
  REQUIRE(has_discard(d, 0, false, 11));
}

TEST_CASE("an incomplete opposite partition keeps a batch for late arrivals", "[cross_schedule]")
{
  // The probe side of the partition is complete, the build side is not.
  std::vector<partition_cross_schedule> cross{make_partition({10, 11}, {20})};
  cross[0].probe_complete = true;
  (void)drain_all_pairs(cross, false, false);

  // The build batch has seen every probe batch, so it frees; the probe batches stay.
  auto d = collect_cross_schedule_discards(cross, false, false);
  REQUIRE(d.size() == 1);
  REQUIRE(has_discard(d, 0, /*is_build=*/true, 20));

  // A late build batch still pairs with both retained probe batches.
  merge_cross_schedule_batch_ids(cross[0], {}, {21});
  auto pairs = drain_all_pairs(cross, false, false);
  REQUIRE(pairs.size() == 2);
  auto d2 = collect_cross_schedule_discards(cross, false, false);
  REQUIRE(d2.size() == 1);
  REQUIRE(has_discard(d2, 0, /*is_build=*/true, 21));

  cross[0].build_complete = true;
  auto d3                 = collect_cross_schedule_discards(cross, false, false);
  require_discards_fully_paired(cross, d3);
  REQUIRE(d3.size() == 2);
}

TEST_CASE("a complete but empty opposite partition leaves survivors to the orphan path",
          "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({10}, {}), make_partition({}, {20})};
  cross[0].build_complete = true;
  cross[1].probe_complete = true;
  REQUIRE(collect_cross_schedule_discards(cross, false, false).empty());
  // Orphans still wait for both producers, so per-partition completion changes nothing here.
  REQUIRE_FALSE(has_pending_cross_orphan(cross, false, false));
  REQUIRE_FALSE(next_cross_schedule_orphan(cross, true, false).found);
  REQUIRE(collect_cross_schedule_discards(cross, true, true).empty());
  auto o1 = next_cross_schedule_orphan(cross, true, true);
  auto o2 = next_cross_schedule_orphan(cross, true, true);
  REQUIRE(o1.found);
  REQUIRE(o2.found);
  REQUIRE(o1.present_is_build != o2.present_is_build);
  REQUIRE_FALSE(has_pending_cross_orphan(cross, true, true));
}

//===----------------------------------------------------------------------===//
// Empty-opposite-side terminal handling (orphan path)
//===----------------------------------------------------------------------===//

TEST_CASE("orphan path claims surviving probe batches when the build side is empty",
          "[cross_schedule]")
{
  // Empty build (0 batches), probe streamed 2 batches. next_cross_schedule_pair yields no pair.
  std::vector<partition_cross_schedule> cross{make_partition({10, 11}, {})};
  REQUIRE(next_cross_schedule_pair(cross, true, true).kind == cross_schedule_kind::done);

  // Not terminal until BOTH producers finished.
  REQUIRE_FALSE(has_pending_cross_orphan(cross, /*probe_finished=*/true, /*build_finished=*/false));
  REQUIRE_FALSE(next_cross_schedule_orphan(cross, true, false).found);

  REQUIRE(has_pending_cross_orphan(cross, true, true));
  auto o1 = next_cross_schedule_orphan(cross, true, true);
  REQUIRE(o1.found);
  REQUIRE(o1.partition == 0);
  REQUIRE_FALSE(o1.present_is_build);  // the surviving side is the probe side
  auto o2 = next_cross_schedule_orphan(cross, true, true);
  REQUIRE(o2.found);
  REQUIRE(o2.batch_id != o1.batch_id);
  REQUIRE((o1.batch_id == 10 || o1.batch_id == 11));
  REQUIRE((o2.batch_id == 10 || o2.batch_id == 11));
  // Both survivors claimed → nothing pending, and peek reports done.
  REQUIRE_FALSE(next_cross_schedule_orphan(cross, true, true).found);
  REQUIRE_FALSE(has_pending_cross_orphan(cross, true, true));
  REQUIRE(peek_cross_schedule_kind(cross, true, true) == cross_schedule_kind::done);
}

TEST_CASE("orphan path claims surviving build batches when the probe side is empty",
          "[cross_schedule]")
{
  // Empty probe, build streamed 2 batches (e.g. RIGHT-family with an empty probe side).
  std::vector<partition_cross_schedule> cross{make_partition({}, {20, 21})};
  REQUIRE(has_pending_cross_orphan(cross, true, true));
  // While pending, peek asks for a task (emit_pair) rather than declaring done.
  REQUIRE(peek_cross_schedule_kind(cross, true, true) == cross_schedule_kind::emit_pair);
  auto o = next_cross_schedule_orphan(cross, true, true);
  REQUIRE(o.found);
  REQUIRE(o.present_is_build);  // the surviving side is the build side
  REQUIRE(next_cross_schedule_orphan(cross, true, true).found);
  REQUIRE_FALSE(has_pending_cross_orphan(cross, true, true));
}

TEST_CASE("orphan path does nothing when both sides are empty", "[cross_schedule]")
{
  std::vector<partition_cross_schedule> cross{make_partition({}, {})};
  REQUIRE_FALSE(has_pending_cross_orphan(cross, true, true));
  REQUIRE_FALSE(next_cross_schedule_orphan(cross, true, true).found);
  REQUIRE(peek_cross_schedule_kind(cross, true, true) == cross_schedule_kind::done);
}

//===----------------------------------------------------------------------===//
// pairing_weighted_probe_bytes — the size estimator's denominator
//===----------------------------------------------------------------------===//

TEST_CASE("pairing-weighted probe bytes track how far through its pairings a batch is",
          "[cross_schedule][size_estimation]")
{
  // Weighting by completed pairings prevents early ratios from reading artificially low.
  std::vector<partition_cross_schedule> cross{make_partition({7}, {10, 11, 12, 13})};
  std::unordered_map<uint64_t, std::size_t> bytes{{7, 1000}};

  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 0);
  cross[0].probe_paired_count[0] = 1;
  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 250);
  cross[0].probe_paired_count[0] = 2;
  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 500);
  cross[0].probe_paired_count[0] = 4;
  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 1000);
}

TEST_CASE("pairing-weighted probe bytes sum across batches and partitions",
          "[cross_schedule][size_estimation]")
{
  std::vector<partition_cross_schedule> cross{make_partition({1, 2}, {10, 11}),
                                              make_partition({3}, {20, 21, 22, 23})};
  std::unordered_map<uint64_t, std::size_t> bytes{{1, 800}, {2, 400}, {3, 1000}};
  cross[0].probe_paired_count[0] = 2;
  cross[0].probe_paired_count[1] = 1;
  cross[1].probe_paired_count[0] = 3;

  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 1750);
}

TEST_CASE("pairing-weighted probe bytes ignore a partition with no build batch yet",
          "[cross_schedule][size_estimation]")
{
  std::vector<partition_cross_schedule> cross{make_partition({1}, {})};
  std::unordered_map<uint64_t, std::size_t> bytes{{1, 500}};

  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 0);
}

TEST_CASE("pairing-weighted probe bytes read far below the probe volume mid-sweep",
          "[cross_schedule][size_estimation]")
{
  // Why STANDARD / MIXED_JOIN withhold the fan-in estimate: next_cross_schedule_pair sweeps one
  // probe batch across every build batch before starting the next, so at the 16-pairing sample
  // gate the denominator holds 16% of one batch's bytes while the numerator may already be near
  // its final value — the ratio overstates by the same factor.
  std::vector<uint64_t> builds;
  builds.reserve(100);
  for (uint64_t i = 0; i < 100; ++i) {
    builds.push_back(10 + i);
  }
  std::vector<partition_cross_schedule> cross{make_partition({1}, builds)};
  std::unordered_map<uint64_t, std::size_t> bytes{{1, 1000}};

  cross[0].probe_paired_count[0] = 16;
  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 160);
  // The gap closes only when the sweep completes, which is the end of the join.
  cross[0].probe_paired_count[0] = 100;
  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 1000);
}

TEST_CASE("pairing-weighted probe bytes lag the probe side while later batches wait",
          "[cross_schedule][size_estimation]")
{
  // The same sweep order leaves later probe batches at zero weight, so the denominator describes
  // the opening batches rather than the probe side as a whole.
  std::vector<partition_cross_schedule> cross{make_partition({1, 2, 3}, {10, 11})};
  std::unordered_map<uint64_t, std::size_t> bytes{{1, 900}, {2, 900}, {3, 900}};
  cross[0].probe_paired_count[0] = 2;  // swept
  cross[0].probe_paired_count[1] = 1;  // mid-sweep
  cross[0].probe_paired_count[2] = 0;  // untouched

  // 900 + 450 + 0 against 2700 bytes actually queued.
  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 1350);
}

TEST_CASE("pairing-weighted probe bytes skip a batch whose size was never recorded",
          "[cross_schedule][size_estimation]")
{
  // Simulate a non-blocking size read that could not acquire the batch lock.
  std::vector<partition_cross_schedule> cross{make_partition({1, 2}, {10})};
  std::unordered_map<uint64_t, std::size_t> bytes{{1, 600}};
  cross[0].probe_paired_count[0] = 1;
  cross[0].probe_paired_count[1] = 1;

  CHECK(pairing_weighted_probe_bytes(cross, bytes) == 600);
}
