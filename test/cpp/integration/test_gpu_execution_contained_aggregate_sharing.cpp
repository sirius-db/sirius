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
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <cstddef>
#include <string>

namespace {

class ContainedAggregateFixture : public sirius::test::GpuExecutionFixture {
 public:
  ContainedAggregateFixture()
  {
    sirius::test::scoped_sirius_setting cpu_only(*con, "gpu_execution", false);
    // Some keys are NULL, promotion 7 has NULL prices only, and promotions 20 to 24 do not exist.
    // Two rows of `promos` have the same key, so its join repeats sales.
    parquet("sales",
            "SELECT CASE WHEN range % 11 = 0 THEN NULL ELSE range % 25 END::INTEGER AS promo, CASE "
            "WHEN range % 13 = 0 THEN NULL ELSE range % 12 END::INTEGER AS store, (range % "
            "60)::INTEGER AS day, CASE WHEN range % 25 = 7 THEN NULL ELSE range % 997 - 300 "
            "END::DECIMAL(7,2) AS price, (range % 77)::INTEGER AS n FROM range(40000)");
    parquet("promos",
            "SELECT range::INTEGER AS p, 'c' || (range % 3) AS channel FROM range(20) UNION ALL "
            "SELECT 4, 'c1' UNION ALL SELECT NULL, 'c1'");
    parquet("stores",
            "SELECT range::INTEGER AS s, CASE WHEN range = 5 THEN NULL ELSE 'state' || (range % 4) "
            "END AS state, 'county' || (range % 6) AS county FROM range(12)");
    parquet("days", "SELECT range::INTEGER AS d, (range // 30)::INTEGER AS month FROM range(60)");
  }

  void parquet(std::string const& name, std::string const& rows)
  {
    auto const file = sirius::test::sql_literal(dir.file(name + ".parquet"));
    run_ok("COPY (" + rows + ") TO " + file + " (FORMAT parquet, ROW_GROUP_SIZE 4096);");
    run_ok("CREATE VIEW " + name + " AS FROM read_parquet(" + file + ");");
  }

  /// @p query is planned with @p scans scans and returns the CPU's rows from the GPU.
  void compare(std::string const& query, std::size_t scans)
  {
    INFO(query);
    compare_gpu_vs_cpu(query);
    sirius::test::scoped_sirius_setting gpu(*con, "gpu_execution", true);
    auto const plan = con->Query("EXPLAIN " + query)->ToString();
    INFO(plan);
    std::size_t found = 0;
    for (auto at = plan.find("READ_PARQUET"); at != std::string::npos;
         at      = plan.find("READ_PARQUET", at + 1)) {
      ++found;
    }
    CHECK(found == scans);
  }

 private:
  sirius::test::scratch_dir dir{"contained_aggregate_sharing_gpu"};
};

}  // namespace

TEST_CASE_METHOD(ContainedAggregateFixture,
                 "gpu_execution - an aggregate from the partial results of another one",
                 "[integration][gpu_execution][contained_aggregate_sharing]")
{
  std::string const sums = "sum(price) AS a, min(price) AS b, max(n) AS c, min(n) AS d";
  auto const pair        = [&](std::string const& tables,
                        std::string const& where,
                        std::string const& more_tables,
                        std::string const& more_where) {
    return "SELECT * FROM (SELECT " + sums + " FROM " + tables + " WHERE " + where +
           ") x, (SELECT " + sums + " FROM " + tables + ", " + more_tables + " WHERE " + where +
           " AND " + more_where + ") y";
  };
  // TPC-DS q61.
  compare(pair("sales, days", "day = d AND month = 1", "promos", "promo = p AND channel <> 'c0'"),
          3);
  // A restriction that keeps nothing, and common rows that are empty.
  compare(pair("sales, days", "day = d AND month = 1", "promos", "promo = p AND channel = 'c11'"),
          3);
  compare(pair("sales, days", "day = d AND month + 1 = 0", "promos", "promo = p"), 3);
  // A condition that is no equality, so that a sale meets several promotions.
  compare(pair("sales", "store > 2", "promos", "promo > p AND promo < 9"), 2);

  // TPC-DS q70. A NULL state never matches the IN.
  auto const states = [](std::string const& in, std::string const& limit) {
    std::string const rows = " FROM sales, days, stores WHERE day = d AND store = s AND month = 1";
    return "SELECT sum(price) AS total, state, county, grouping(state) + grouping(county) AS "
           "level" +
           rows + " AND state " + in +
           " (SELECT state FROM (SELECT state, rank() OVER (ORDER BY "
           "sum(price) DESC) AS ranking" +
           rows + " GROUP BY state) t WHERE ranking <= " + limit +
           ") GROUP BY ROLLUP (state, county)";
  };
  compare(states("IN", "2"), 3);
  compare(states("IN", "9"), 3);
  compare(states("IN", "0"), 3);
  // The same with a further table outside the subquery.
  compare(
    "SELECT store, sum(price), max(n) FROM sales, promos WHERE store = p AND channel = 'c1' AND "
    "store IN (SELECT store FROM sales GROUP BY store HAVING sum(price) > 480000) GROUP BY store",
    2);
  // With a NULL among the subquery's rows, NOT IN keeps nothing.
  compare(states("NOT IN", "9"), 3);
}
