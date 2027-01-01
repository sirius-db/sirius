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

#include <optional>
#include <string>

namespace {

class ScalarAggregateMergeFixture : public sirius::test::GpuExecutionFixture {
 public:
  ScalarAggregateMergeFixture()
  {
    sirius::test::scoped_sirius_setting cpu_only(*con, "gpu_execution", false);
    // `q` has NULLs, and no row has a `q` from 60 to 69. Every `price` of `q` 7 is NULL.
    parquet(
      "sales",
      "SELECT CASE WHEN range % 11 = 0 OR range % 100 BETWEEN 60 AND 69 THEN NULL ELSE range % "
      "100 END::INTEGER AS q, CASE WHEN range % 100 = 7 THEN NULL ELSE range % 370 / 10 "
      "END::DECIMAL(7,2) AS price, (range % 9100 / 100)::DECIMAL(7,2) AS coupon, (range % "
      "8)::INTEGER AS store, (range % 48)::INTEGER AS half_hour FROM range(20000)");
    parquet("stores", "SELECT range::INTEGER AS s, 'n' || (range % 3) AS name FROM range(7)");
    parquet(
      "times",
      "SELECT range::INTEGER AS t, (range // 2)::INTEGER AS h, (range % 2 * 30)::INTEGER AS m "
      "FROM range(48)");
  }

  void parquet(std::string const& name, std::string const& rows)
  {
    auto const file = sirius::test::sql_literal(dir.file(name + ".parquet"));
    run_ok("COPY (" + rows + ") TO " + file + " (FORMAT parquet, ROW_GROUP_SIZE 4096);");
    run_ok("CREATE VIEW " + name + " AS FROM read_parquet(" + file + ");");
  }

  /// @p query is planned with @p scans scans, when given, runs on the GPU and returns the CPU's
  /// rows.
  void compare(std::string const& query, std::optional<std::size_t> scans)
  {
    INFO(query);
    auto const rows = [&](bool gpu) {
      sirius::test::scoped_sirius_setting setting(*con, "gpu_execution", gpu);
      auto const result = con->Query(query);
      if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
      REQUIRE_FALSE(result->HasError());
      return collect_rows(*result);
    };
    auto const expected = rows(false);
    auto const before   = sirius::test::get_transparent_execution_stats(*con);
    auto const actual   = rows(true);
    sirius::test::require_transparent_execution_delta(
      before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
    REQUIRE(actual.size() == expected.size());
    for (std::size_t r = 0; r < actual.size(); ++r) {
      REQUIRE(actual[r].size() == expected[r].size());
      for (std::size_t c = 0; c < actual[r].size(); ++c) {
        INFO(actual[r][c] << " and on the CPU " << expected[r][c]);
        CHECK(cells_equal(actual[r][c], expected[r][c], 1e-12));
      }
    }

    if (!scans) { return; }
    sirius::test::scoped_sirius_setting gpu(*con, "gpu_execution", true);
    auto const plan = con->Query("EXPLAIN " + query)->ToString();
    INFO(plan);
    std::size_t found = 0;
    for (auto at = plan.find("READ_PARQUET"); at != std::string::npos;
         at      = plan.find("READ_PARQUET", at + 1)) {
      ++found;
    }
    CHECK(found == *scans);
  }

 private:
  sirius::test::scratch_dir dir{"scalar_aggregate_merge_gpu"};
};

}  // namespace

TEST_CASE_METHOD(ScalarAggregateMergeFixture,
                 "gpu_execution - merged scalar aggregates return the CPU's values",
                 "[integration][gpu_execution][scalar_aggregate_merge]")
{
  auto const bucket = [](std::string const& range) {
    std::string const rows = " FROM sales WHERE q BETWEEN " + range + ")";
    return "CASE WHEN (SELECT count(*)" + rows + " > 3000 THEN (SELECT avg(price)" + rows +
           " ELSE (SELECT avg(coupon)" + rows + " END";
  };
  auto const count_at = [](std::string const& when) {
    return "(SELECT count(*) AS n FROM sales, stores, times WHERE store = s AND half_hour = t AND "
           "name = 'n1' AND " +
           when + ")";
  };
  auto const values = [](std::string const& where) {
    return "(SELECT avg(price), count(price), count(DISTINCT price), count(*), sum(coupon), "
           "min(price), max(coupon) FROM sales WHERE " +
           where + ")";
  };

  // TPC-DS q9. The CASE takes both branches.
  compare("SELECT " + bucket("1 AND 20") + ", " + bucket("21 AND 59") + ", " +
            bucket("81 AND 100") + " FROM stores WHERE s = 1",
          2);
  // The other side of the cross product decides the number of rows, none here.
  compare("SELECT s, " + bucket("1 AND 20") + ", " + bucket("21 AND 40") + " FROM stores", 2);
  compare("SELECT s, " + bucket("1 AND 20") + ", " + bucket("21 AND 40") +
            " FROM stores WHERE name = 'n11'",
          2);
  // TPC-DS q88.
  compare("SELECT * FROM " + count_at("h = 8 AND m >= 30") + " a, " + count_at("h = 9 AND m < 30") +
            " b, " + count_at("h = 9 AND m >= 30") + " c",
          3);
  // TPC-DS q28, with buckets that overlap, one without rows and one with NULL prices only.
  compare("SELECT * FROM " +
            values("q BETWEEN 0 AND 30 AND (price BETWEEN 8 AND 8 + 10 OR coupon < 40)") + " a, " +
            values("q BETWEEN 20 AND 50 AND (price BETWEEN 20 AND 20 + 5 OR coupon > 60)") +
            " b, " + values("q BETWEEN 60 AND 69") + " c, " + values("q = 7") + " d",
          1);
  // A NULL is not in any range, and `<>` and IS NULL see it differently.
  compare("SELECT * FROM " + values("q <> 5") + " a, " + values("q IS NULL") + " b, " +
            values("q IN (1, 2, 3)") + " c",
          1);
  // Equal rows, no FILTER.
  compare("SELECT (SELECT sum(price) FROM sales), (SELECT max(coupon) + 1 FROM sales)", 1);
  // An item that depends on the outer row stands between two merged aggregates.
  compare(
    "SELECT t.s, u0, x, z, y FROM stores t LEFT JOIN ((SELECT sum(price) x FROM sales WHERE q = 1) "
    "a CROSS JOIN (SELECT count(*) u0 FROM stores) u CROSS JOIN (SELECT store y FROM sales WHERE "
    "store = t.s GROUP BY store) d CROSS JOIN (SELECT sum(price) z FROM sales WHERE q = 2) b) ON "
    "true WHERE u0 IN (SELECT s + 4 FROM stores)",
    std::nullopt);
  // Left as they are.
  compare("SELECT * FROM " + values("q = 1") + " a, " + values("store = 2") + " b", 2);
}
