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

// The selector header is included first, in its own block, so this file checks that it compiles
// on its own (it needs only op/partition/partition_type.hpp, not the operator header).
#include "catch.hpp"
#include "op/partition/partition_execution_mode.hpp"

#include <iterator>
#include <string>
#include <vector>

using sirius::op::partition_execution_mode;
using sirius::op::partition_execution_mode_to_string;
using sirius::op::partition_mode_selection_input;
using sirius::op::PartitionType;
using sirius::op::select_partition_execution_mode;

namespace {

constexpr auto REGULAR  = partition_execution_mode::REGULAR;
constexpr auto COALESCE = partition_execution_mode::COALESCE;

/// A fully eligible hash-routed side: every rule passes, rule 8 selects COALESCE.
partition_mode_selection_input eligible()
{
  return partition_mode_selection_input{/*coalesce_enabled=*/true,
                                        /*followed_by_concat=*/true,
                                        /*any_following_concat_all=*/false,
                                        /*partition_type=*/PartitionType::HASH,
                                        /*has_partition_keys=*/true,
                                        /*num_partitions=*/4,
                                        /*broadcast=*/false};
}

struct rule_case {
  std::string name;
  partition_mode_selection_input in;
  partition_execution_mode expected;
};

template <typename F>
partition_mode_selection_input with(F&& f)
{
  auto in = eligible();
  f(in);
  return in;
}

/// Final post-resolution state of one side of a join, independent of SQL join type.
partition_mode_selection_input side(bool concat_all,
                                    bool broadcast,
                                    int n,
                                    PartitionType type      = PartitionType::HASH,
                                    bool has_keys           = true,
                                    bool followed_by_concat = true,
                                    bool enabled            = true)
{
  return partition_mode_selection_input{
    enabled, followed_by_concat, concat_all, type, has_keys, n, broadcast};
}

struct matrix_row {
  std::string name;
  partition_mode_selection_input build;
  partition_execution_mode expected_build;
  bool has_probe;
  partition_mode_selection_input probe;
  partition_execution_mode expected_probe;
};

/// Expected per-side mode for each join shape with the setting ON, encoded from the FINAL
/// concat_all / broadcast / n values each resolved case produces.
std::vector<matrix_row> per_side_matrix()
{
  return {
    {"INNER STANDARD/MIXED n>=2",
     side(false, false, 4),
     COALESCE,
     true,
     side(false, false, 4),
     COALESCE},
    {"LEFT/SEMI/ANTI n>=2 (build concat_all)",
     side(true, false, 4),
     REGULAR,
     true,
     side(false, false, 4),
     COALESCE},
    {"RIGHT/RIGHT_SEMI/RIGHT_ANTI n>=2 (probe concat_all)",
     side(false, false, 4),
     COALESCE,
     true,
     side(true, false, 4),
     REGULAR},
    {"FULL OUTER (both concat_all)",
     side(true, false, 4),
     REGULAR,
     true,
     side(true, false, 4),
     REGULAR},
    {"BUILD_PROBE hash n>=2 (forced build concat_all)",
     side(true, false, 8),
     REGULAR,
     true,
     side(false, false, 8),
     COALESCE},
    {"broadcast BUILD_PROBE (build broadcast+concat_all, probe local)",
     side(true, true, 4),
     REGULAR,
     true,
     side(false, true, 4),
     REGULAR},
    {"HJ n=1 not broadcast", side(false, false, 1), REGULAR, true, side(false, false, 1), REGULAR},
    {"HJ dynamic-filter single-partition override (n forced to 1)",
     side(true, false, 1),
     REGULAR,
     true,
     side(false, false, 1),
     REGULAR},
    {"NLJ (NONE)",
     side(false, false, 1, PartitionType::NONE, false),
     REGULAR,
     true,
     side(false, false, 1, PartitionType::NONE, false),
     REGULAR},
    {"NLJ (NONE) with multiple destinations",
     side(false, false, 4, PartitionType::NONE, false),
     REGULAR,
     true,
     side(false, false, 4, PartitionType::NONE, false),
     REGULAR},
    {"GROUP BY -> MERGE_GROUP_BY standalone (no CONCAT)",
     side(false, false, 4, PartitionType::HASH, true, /*followed_by_concat=*/false),
     REGULAR,
     false,
     {},
     REGULAR},
  };
}

}  // namespace

TEST_CASE("partition_execution_mode_to_string covers both values",
          "[operator][partition_coalesce][partition_execution_mode]")
{
  CHECK(partition_execution_mode_to_string(REGULAR) == "REGULAR");
  CHECK(partition_execution_mode_to_string(COALESCE) == "COALESCE");
  STATIC_REQUIRE(noexcept(partition_execution_mode_to_string(REGULAR)));
  const auto in = eligible();
  STATIC_REQUIRE(noexcept(select_partition_execution_mode(in)));
}

TEST_CASE("select_partition_execution_mode: each rule as first match and masked",
          "[operator][partition_coalesce][partition_execution_mode]")
{
  // clang-format off
  const std::vector<rule_case> cases = {
    // Rule 1: !coalesce_enabled (nothing earlier can mask it).
    {"r1 first: disabled",
     with([](auto& in) { in.coalesce_enabled = false; }), REGULAR},
    // Rule 2: !followed_by_concat.
    {"r2 first: no following concat",
     with([](auto& in) { in.followed_by_concat = false; }), REGULAR},
    {"r2 masked by r1",
     with([](auto& in) { in.followed_by_concat = false; in.coalesce_enabled = false; }), REGULAR},
    // Rule 3: any_following_concat_all.
    {"r3 first: following concat_all",
     with([](auto& in) { in.any_following_concat_all = true; }), REGULAR},
    {"r3 masked by r2",
     with([](auto& in) { in.any_following_concat_all = true; in.followed_by_concat = false; }),
     REGULAR},
    // Rule 4: partition_type == NONE.
    {"r4 first: NONE",
     with([](auto& in) { in.partition_type = PartitionType::NONE; }), REGULAR},
    {"r4 masked by r3",
     with([](auto& in) { in.partition_type = PartitionType::NONE; in.any_following_concat_all = true; }),
     REGULAR},
    // Rule 5: num_partitions < 2.
    {"r5 first: n=1",
     with([](auto& in) { in.num_partitions = 1; }), REGULAR},
    {"r5 first: n=0",
     with([](auto& in) { in.num_partitions = 0; }), REGULAR},
    {"r5 masked by r4",
     with([](auto& in) { in.num_partitions = 1; in.partition_type = PartitionType::NONE; }), REGULAR},
    // Rule 6: broadcast.
    {"r6 first: broadcast",
     with([](auto& in) { in.broadcast = true; }), REGULAR},
    {"r6 masked by r1",
     with([](auto& in) { in.broadcast = true; in.coalesce_enabled = false; }), REGULAR},
    {"r6 masked by r5",
     with([](auto& in) { in.broadcast = true; in.num_partitions = 1; }), REGULAR},
    // Rule 7: !has_partition_keys.
    {"r7 first: no keys",
     with([](auto& in) { in.has_partition_keys = false; }), REGULAR},
    {"r7 masked by r6",
     with([](auto& in) { in.has_partition_keys = false; in.broadcast = true; }), REGULAR},
    // Rule 8: HASH -> COALESCE.
    {"r8 first: hash eligible n=2",
     with([](auto& in) { in.num_partitions = 2; }), COALESCE},
    {"r8 first: hash eligible n=4", eligible(), COALESCE},
    {"r8 masked by r6 (hash but broadcast)",
     with([](auto& in) { in.broadcast = true; }), REGULAR},
    {"r8 masked by r7 (hash but no keys)",
     with([](auto& in) { in.has_partition_keys = false; }), REGULAR},
    // Rule 9: otherwise (RANGE/EVENLY/CUSTOM).
    {"r9 first: RANGE",
     with([](auto& in) { in.partition_type = PartitionType::RANGE; }), REGULAR},
    {"r9 first: EVENLY",
     with([](auto& in) { in.partition_type = PartitionType::EVENLY; }), REGULAR},
    {"r9 first: CUSTOM",
     with([](auto& in) { in.partition_type = PartitionType::CUSTOM; }), REGULAR},
    {"r9 masked by r7",
     with([](auto& in) { in.partition_type = PartitionType::RANGE; in.has_partition_keys = false; }),
     REGULAR},
  };
  // clang-format on

  for (const auto& c : cases) {
    INFO(c.name);
    CHECK(select_partition_execution_mode(c.in) == c.expected);
  }
}

TEST_CASE("select_partition_execution_mode: per-side matrix with setting ON",
          "[operator][partition_coalesce][partition_execution_mode]")
{
  for (const auto& row : per_side_matrix()) {
    INFO(row.name);
    CHECK(select_partition_execution_mode(row.build) == row.expected_build);
    if (row.has_probe) { CHECK(select_partition_execution_mode(row.probe) == row.expected_probe); }
  }
}

TEST_CASE("select_partition_execution_mode: setting OFF gives REGULAR for every row",
          "[operator][partition_coalesce][partition_execution_mode]")
{
  for (auto row : per_side_matrix()) {
    INFO(row.name);
    row.build.coalesce_enabled = false;
    CHECK(select_partition_execution_mode(row.build) == REGULAR);
    if (row.has_probe) {
      row.probe.coalesce_enabled = false;
      CHECK(select_partition_execution_mode(row.probe) == REGULAR);
    }
  }
  auto in             = eligible();
  in.coalesce_enabled = false;
  CHECK(select_partition_execution_mode(in) == REGULAR);
}

TEST_CASE("select_partition_execution_mode: exhaustive input space matches the rule table",
          "[operator][partition_coalesce][partition_execution_mode]")
{
  // Independent reference: COALESCE iff every REGULAR rule (1-7) is skipped and rule 8 hits.
  // Because each rule 1-7 yields the same REGULAR outcome, first-match order collapses to
  // a conjunction here; the ordered/masked behaviour is covered by the per-rule test above.
  const PartitionType types[] = {PartitionType::HASH,
                                 PartitionType::RANGE,
                                 PartitionType::EVENLY,
                                 PartitionType::CUSTOM,
                                 PartitionType::NONE};
  const int ns[]              = {-1, 0, 1, 2, 3, 64, 1 << 20};
  int coalesce_count          = 0;
  int total                   = 0;
  for (int bits = 0; bits < (1 << 5); ++bits) {
    for (auto type : types) {
      for (int n : ns) {
        partition_mode_selection_input in{/*coalesce_enabled=*/(bits & 1) != 0,
                                          /*followed_by_concat=*/(bits & 2) != 0,
                                          /*any_following_concat_all=*/(bits & 4) != 0,
                                          /*partition_type=*/type,
                                          /*has_partition_keys=*/(bits & 8) != 0,
                                          /*num_partitions=*/n,
                                          /*broadcast=*/(bits & 16) != 0};
        const bool expect_coalesce = in.coalesce_enabled && in.followed_by_concat &&
                                     !in.any_following_concat_all && n >= 2 && !in.broadcast &&
                                     in.has_partition_keys && type == PartitionType::HASH;
        const auto got = select_partition_execution_mode(in);
        INFO("bits=" << bits << " type=" << static_cast<int>(type) << " n=" << n);
        CHECK(got == (expect_coalesce ? COALESCE : REGULAR));
        // Pure: a second call on the same input gives the same answer.
        CHECK(select_partition_execution_mode(in) == got);
        coalesce_count += (got == COALESCE) ? 1 : 0;
        ++total;
      }
    }
  }
  CHECK(total == (1 << 5) * static_cast<int>(std::size(types) * std::size(ns)));
  // Only the single all-eligible bit pattern with HASH and n in {2, 3, 64, 2^20} selects COALESCE.
  CHECK(coalesce_count == 4);
}
