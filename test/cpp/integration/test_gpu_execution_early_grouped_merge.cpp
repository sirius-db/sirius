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

/**
 * @file test_gpu_execution_early_grouped_merge.cpp
 * @brief Grouped aggregates whose PARTITION starts, and merges partials, before its input is
 * complete.
 *
 * A few waiting kilobytes are enough to start early here, so every query takes that path over many
 * batches and partitions. How many batches find a merge depends on timing; the merge itself is
 * covered step by step in test_physical_partition.cpp.
 */

#include "utils/log_test_utils.hpp"
#include "utils/scoped_sirius_setting.hpp"

#include <catch.hpp>
#include <utils/gpu_execution_fixture.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace {

class EarlyMergeFixture : public sirius::test::GpuExecutionFixture {
 public:
  EarlyMergeFixture()
  {
    // 40 x 50 groups with 1000 rows each, NULL in both keys, spread over every batch. A scan batch
    // holds at least one row group, so this many rows make 17 batches.
    run_ok(
      "CREATE TABLE em AS SELECT "
      "CASE WHEN i % 41 = 0 THEN NULL ELSE (i % 40)::INTEGER END a, "
      "CASE WHEN i % 53 = 0 THEN NULL ELSE 'key ' || ((i // 40) % 50) END b, "
      "i::BIGINT v, (i % 1000)::DECIMAL(12, 2) d, (i % 97)::DOUBLE f, "
      "i::INTEGER u FROM range(2000000) t(i);");
    run_ok("CHECKPOINT;");
  }

  /// Compares @p query with the CPU, and returns how many PARTITIONs started early on the GPU.
  std::ptrdiff_t compare(std::string const& query)
  {
    sirius::test::scoped_recording_log_sink log("info");
    compare_gpu_vs_cpu(query);
    return std::ranges::count_if(log.records(), [](auto const& record) {
      return record.message.find("merged grouped partials early in ") != std::string::npos;
    });
  }

  sirius::test::scoped_sirius_setting const batches{
    *con, "scan_task_batch_size", std::uint64_t{65536}};
  // One PARTITION task per batch: a task that takes all of them leaves nothing to merge.
  sirius::test::scoped_sirius_setting const groups{
    *con, "concat_batch_bytes", std::uint64_t{65536}};
  sirius::test::scoped_sirius_setting const partitions{
    *con, "hash_partition_bytes", std::uint64_t{262144}};
  sirius::test::scoped_sirius_setting const start{
    *con, "early_grouped_merge_bytes", std::uint64_t{524288}};
};

}  // namespace

TEST_CASE_METHOD(EarlyMergeFixture,
                 "early grouped merge matches the CPU",
                 "[integration][gpu_execution][early_merge]")
{
  for (std::string const query :
       {"SELECT a, b, sum(v), count(*), count(v), min(d), max(u), sum(d) FROM em GROUP BY a, b",
        "SELECT a, b, avg(d), avg(v) FROM em GROUP BY a, b",
        "SELECT a, b, count(*) FROM em GROUP BY a, b HAVING count(*) > 957",
        // Sums past 64 bits, whose partials change their type on the way.
        "SELECT a, b, sum(v * 4611686018427) FROM em GROUP BY a, b",
        "SELECT a, b, sum(v), count(*) FROM em GROUP BY ROLLUP (a, b)",
        "SELECT a, b, round(stddev_samp(u % 100), 6) FROM em GROUP BY a, b",
        "SELECT DISTINCT a, b FROM em"}) {
    INFO(query);
    CHECK(compare(query) > 0);
  }
}

TEST_CASE_METHOD(EarlyMergeFixture,
                 "early grouped merge matches the CPU when every row is its own group",
                 "[integration][gpu_execution][early_merge]")
{
  CHECK(compare("SELECT count(*), sum(s) FROM (SELECT u, b, sum(v) s FROM em GROUP BY u, b)") > 0);
}

TEST_CASE_METHOD(EarlyMergeFixture,
                 "aggregates that cannot merge early still match the CPU",
                 "[integration][gpu_execution][early_merge]")
{
  for (std::string const query : {"SELECT a, b, count(DISTINCT u % 7) FROM em GROUP BY a, b",
                                  "SELECT a, sum(v) FROM em GROUP BY a"}) {
    INFO(query);
    CHECK(compare(query) == 0);
  }
}

TEST_CASE_METHOD(EarlyMergeFixture,
                 "an input that completes below the threshold does not merge early",
                 "[integration][gpu_execution][early_merge]")
{
  sirius::test::scoped_sirius_setting const high{
    *con, "early_grouped_merge_bytes", std::uint64_t{1} << 40};
  CHECK(compare("SELECT a, b, sum(v) FROM em GROUP BY a, b") == 0);
}
