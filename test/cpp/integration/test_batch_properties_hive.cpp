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

#include <catch.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <filesystem>
#include <string>

namespace {

class HivePartitionBoundsFixture : public sirius::test::GpuExecutionFixture {
 public:
  HivePartitionBoundsFixture()
  {
    std::filesystem::create_directories(partition_dir());
    run_ok("SET gpu_execution = false");
    run_ok("COPY (SELECT i AS id, 1::DECIMAL(18,0) AS v FROM range(1000) t(i)) TO " +
           sirius::test::sql_literal(partition_dir() + "/rows.parquet") + " (FORMAT PARQUET)");
    run_ok("SET gpu_execution = true");
    run_ok("SET enable_decimal_sum_stats_bound = false");
    run_ok("SET enable_batch_properties = true");
  }

  std::string scan() const
  {
    return "read_parquet(" + sirius::test::sql_literal(partition_dir() + "/rows.parquet") +
           ", hive_partitioning = true, hive_types = {'v': 'DECIMAL(18,0)'})";
  }

 private:
  std::string partition_dir() const { return dir_.file("v=50000000000000000"); }

  sirius::util::env_guard test_options_{"SIRIUS_ENABLE_TEST_OPTIONS", "1"};
  sirius::test::scratch_dir dir_{"batch_properties_hive"};
};

}  // namespace

TEST_CASE_METHOD(HivePartitionBoundsFixture,
                 "a SUM of a Hive partition column widens past the files' column of its name",
                 "[integration][gpu_execution][batch_properties]")
{
  // The files store v = 1 and the scan returns 5e16: a bound from their footers kept the SUM of
  // 1,000 rows in 64 bits, where it overflowed.
  compare_gpu_vs_cpu("SELECT sum(v) FROM " + scan());
  compare_gpu_vs_cpu("SELECT id % 10, sum(v) FROM " + scan() + " GROUP BY 1");
}
