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
#include <utils/scan_sharing_test_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace {

/**
 * @brief Country codes both sides of every query select, as TPC-H q22 does
 */
constexpr char const* country = "substring(phone, 1, 2) IN ('13', '31', '23', '29', '30', '18')";

/**
 * @brief A condition no row meets that column statistics cannot rule out
 *
 * DuckDB therefore still plans the scan rather than an empty result.
 */
constexpr char const* nobody = "phone = '20-none'";

/**
 * @brief Uncorrelated scalar aggregate subqueries over the table the outer query scans, which
 * Sirius computes from the outer query's scan
 *
 * Every column the aggregates read holds NULL values. Customers whose key is a multiple of 3 have
 * orders and the highest balances, so an average taken after the `NOT EXISTS` over `orders` would
 * be lower than the one taken before it.
 */
class ScanSharingFixture : public sirius::test::GpuExecutionFixture {
 public:
  ScanSharingFixture()
  {
    run_ok(
      "CREATE TABLE cust (k BIGINT, phone VARCHAR, bal DECIMAL(15, 2), qty INTEGER, big BIGINT, "
      "x DOUBLE, d DATE);");
    run_ok(
      "INSERT INTO cust SELECT range, (10 + range % 25) || '-555-' || range, "
      "CASE WHEN range % 11 = 0 THEN NULL WHEN range % 3 = 0 THEN 50 + ((range * 37) % 5000) / 100 "
      "ELSE ((range * 37) % 10000) / 100 - 40 END, "
      "CASE WHEN range % 13 = 0 THEN NULL ELSE (range * 7) % 500 END, "
      "CASE WHEN range % 17 = 0 THEN NULL ELSE range * 1000003 END, "
      "CASE WHEN range % 19 = 0 THEN NULL ELSE ((range * 29) % 1000) / 8 END, "
      "CASE WHEN range % 23 = 0 THEN NULL ELSE DATE '2020-01-01' + ((range * 3) % 400)::INTEGER "
      "END "
      "FROM range(3000);");
    // Several orders per customer with orders, and orders of customers that do not exist.
    run_ok("CREATE TABLE ord (o_custkey BIGINT);");
    run_ok("INSERT INTO ord SELECT (range % 1000) * 3 FROM range(2500);");
    run_ok("INSERT INTO ord SELECT 100000 + range FROM range(50);");
    run_ok("CHECKPOINT;");
  }

  /**
   * @brief Require the GPU result of @p query to equal the CPU result with the rewrite on and off,
   * and require the rewrite to fire with it on only when @p expectation is `shared`
   *
   * @param query       SQL query to run
   * @param expectation Whether the rewrite applies to @p query
   * @param approx      Result columns of type DOUBLE, compared with a tolerance
   */
  void compare_shared_and_not(std::string const& query,
                              sirius::test::scan_sharing_expectation expectation =
                                sirius::test::scan_sharing_expectation::shared,
                              std::set<std::size_t> const& approx = {})
  {
    INFO(query);
    sirius::test::compare_with_and_without_scan_sharing(
      *con, [&] { compare(query, approx); }, expectation);
  }

  /**
   * @brief Verify @p query declines scan sharing and preserves its TINYINT conversion error under
   * every combination of `enable_duckdb_fallback` and `enable_scalar_subquery_scan_sharing`.
   *
   * @param query SQL query expected to raise a TINYINT range/conversion error.
   */
  void check_tinyint_error_preserved(std::string const& query)
  {
    CAPTURE(query);
    auto const before = shares();
    for (bool const fallback_enabled : {false, true}) {
      sirius::test::scoped_sirius_setting fallback{
        *con, "enable_duckdb_fallback", fallback_enabled};
      for (bool const sharing_enabled : {false, true}) {
        CAPTURE(fallback_enabled, sharing_enabled);
        sirius::test::scoped_sirius_setting sharing{
          *con, "enable_scalar_subquery_scan_sharing", sharing_enabled};
        auto result = con->Query(query);
        REQUIRE(result->HasError());
        char const* const expected_error =
          fallback_enabled ? "Conversion Error" : "out of range for TINYINT";
        CHECK(result->GetError().find(expected_error) != std::string::npos);
        CHECK(shares() == before);
      }
    }
  }

  /**
   * @brief Run @p query on DuckDB's CPU execution
   *
   * @param query SQL query to run
   * @return The rows of the result, sorted
   */
  std::vector<std::vector<std::string>> cpu_rows(std::string const& query)
  {
    INFO(query);
    sirius::test::scoped_sirius_setting cpu{*con, "gpu_execution", false};
    auto result = con->Query(query);
    REQUIRE_FALSE(result->HasError());
    return collect_rows(*result);
  }

  std::uint64_t shares()
  {
    return sirius::test::get_transparent_execution_stats(*con).scalar_subquery_scan_shares;
  }

 private:
  void compare(std::string const& query, std::set<std::size_t> const& approx)
  {
    if (approx.empty()) {
      compare_gpu_vs_cpu(query);
    } else {
      compare_gpu_vs_cpu_approx(query, approx);
    }
  }

  sirius::test::scoped_sirius_setting scan_sharing_enabled_guard_{
    *con, "enable_scalar_subquery_scan_sharing", true};
};

/**
 * @brief The shape of TPC-H q22 over @p customers and @p orders
 *
 * @param customers Table or view of customers
 * @param orders    Table or view of orders
 * @param subquery  Added conditions of the subquery
 * @return The SQL text of the query
 */
std::string q22_shape(std::string const& customers,
                      std::string const& orders,
                      std::string const& subquery = "bal > 0.00")
{
  return "SELECT cntry, count(*) AS n, sum(bal) AS total FROM (SELECT substring(phone, 1, 2) AS "
         "cntry, bal FROM " +
         customers + " WHERE " + country + " AND bal > (SELECT avg(bal) FROM " + customers +
         " WHERE " + subquery + " AND " + country + ") AND NOT EXISTS (SELECT * FROM " + orders +
         " WHERE o_custkey = k)) AS s GROUP BY cntry";
}

}  // namespace

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing averages before the anti-join, in the shape of q22",
                 "[integration][gpu_execution][scan_sharing]")
{
  auto const query = q22_shape("cust", "ord");
  // The data tells the two orders apart: averaging only the customers without orders, those whose
  // key is not a multiple of 3, gives another answer.
  REQUIRE_FALSE(cpu_rows(query).empty());
  CHECK(cpu_rows(query) != cpu_rows(q22_shape("cust", "ord", "bal > 0.00 AND k % 3 <> 0")));
  compare_shared_and_not(query);
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing over Parquet, in the shape of q22",
                 "[integration][gpu_execution][scan_sharing]")
{
  sirius::test::scratch_dir files{"scan_sharing_parquet"};
  for (char const* table : {"cust", "ord"}) {
    auto const file = files.file_literal(std::string{table} + ".parquet");
    run_ok("COPY " + std::string{table} + " TO " + file + " (FORMAT PARQUET);");
    run_ok("CREATE VIEW pq_" + std::string{table} + " AS SELECT * FROM read_parquet(" + file +
           ");");
  }
  compare_shared_and_not(q22_shape("pq_cust", "pq_ord"));
  compare_shared_and_not("SELECT k, (SELECT sum(bal) FROM pq_cust WHERE " + std::string{country} +
                         " AND qty > 100) AS s FROM pq_cust WHERE " + country);
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing computes each aggregate kind with its own type",
                 "[integration][gpu_execution][scan_sharing]")
{
  struct kind {
    std::string aggregate;
    bool inexact;  ///< Whether the aggregate is a DOUBLE whose low bits depend on summation order
  };
  auto const [aggregate, inexact] =
    GENERATE(values<kind>({{"avg(bal)", true},
                           {"sum(bal)", false},
                           {"min(bal)", false},
                           {"max(bal)", false},
                           {"count(bal)", false},
                           {"count(*)", false},
                           {"avg(qty)", true},
                           {"sum(qty)", false},
                           {"sum(big)", false},
                           {"max(big)", false},
                           {"avg(x)", true},
                           {"sum(x)", true},
                           {"min(x)", false},
                           {"min(d)", false},
                           {"max(d)", false},
                           {"max(bal) - min(bal) + count(*)", false}}));
  CAPTURE(aggregate);
  // The value itself, so that its type and scale are compared, under an added condition, none,
  // one no row meets, and one only NULL values meet.
  for (char const* added : {"qty > 100", "", nobody, "bal IS NULL"}) {
    CAPTURE(added);
    std::string subquery = "SELECT " + aggregate + " FROM cust WHERE " + country;
    if (*added != '\0') { subquery += std::string{" AND "} + added; }
    compare_shared_and_not("SELECT k, (" + subquery + ") AS a FROM cust WHERE " + country,
                           sirius::test::scan_sharing_expectation::shared,
                           inexact ? std::set<std::size_t>{1} : std::set<std::size_t>{});
  }
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing compares the outer rows to each aggregate kind",
                 "[integration][gpu_execution][scan_sharing]")
{
  auto const [column, aggregate] = GENERATE(table<std::string, std::string>({{"bal", "avg(bal)"},
                                                                             {"bal", "sum(bal)"},
                                                                             {"bal", "max(bal)"},
                                                                             {"qty", "count(bal)"},
                                                                             {"qty", "count(*)"},
                                                                             {"qty", "avg(qty)"},
                                                                             {"x", "avg(x)"},
                                                                             {"d", "min(d)"}}));
  for (char const* added : {"bal > 0", nobody, "bal IS NULL"}) {
    auto const query = "SELECT k, " + column + " FROM cust WHERE " + country + " AND " + column +
                       " > (SELECT " + aggregate + " FROM cust WHERE " + added + " AND " + country +
                       ")";
    compare_shared_and_not(query);
  }
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing with no outer rows",
                 "[integration][gpu_execution][scan_sharing]")
{
  for (char const* aggregate : {"avg(bal)", "count(*)", "sum(qty)"}) {
    CAPTURE(aggregate);
    compare_shared_and_not(std::string{"SELECT k, (SELECT "} + aggregate + " FROM cust WHERE " +
                           nobody + " AND qty > 5) AS a FROM cust WHERE " + nobody);
    compare_shared_and_not(std::string{"SELECT k, qty FROM cust WHERE "} + nobody +
                           " AND qty > (SELECT " + aggregate + " FROM cust WHERE " + nobody +
                           " AND qty > 5)");
  }
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing without added conditions in the subquery",
                 "[integration][gpu_execution][scan_sharing]")
{
  compare_shared_and_not("SELECT k, bal FROM cust WHERE bal > (SELECT avg(bal) FROM cust)");
  compare_shared_and_not(q22_shape("cust", "ord", "true"));
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing keeps conditions on 0.0 and -0.0 apart",
                 "[integration][gpu_execution][scan_sharing]")
{
  run_ok("CREATE TABLE t (k INTEGER, x DOUBLE);");
  run_ok("INSERT INTO t SELECT range, (range % 7) - 3 FROM range(200000);");
  run_ok("CHECKPOINT;");
  auto const by_zero = [](std::string const& zero) { return "x / '" + zero + "'::DOUBLE > 0"; };
  // The two conditions select different rows, though DuckDB's expression equality calls them equal.
  REQUIRE(cpu_rows("SELECT count(*) FROM t WHERE " + by_zero("0.0")) !=
          cpu_rows("SELECT count(*) FROM t WHERE " + by_zero("-0.0")));
  auto const query = "SELECT count(*) FROM t WHERE " + by_zero("0.0") +
                     " AND k < (SELECT count(*) FROM t WHERE " + by_zero("-0.0") + ")";
  CHECK(cpu_rows(query) == std::vector<std::vector<std::string>>{{"65306"}});
  compare_shared_and_not(query, sirius::test::scan_sharing_expectation::not_shared);
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing leaves subqueries it cannot share alone",
                 "[integration][gpu_execution][scan_sharing]")
{
  auto const query = GENERATE(
    // The outer rows have a condition the subquery lacks.
    std::string{"SELECT k, bal FROM cust WHERE qty > 100 AND bal > (SELECT avg(bal) FROM cust "
                "WHERE bal > 0)"},
    // DISTINCT, and an aggregate the rewrite does not support.
    std::string{"SELECT k, bal FROM cust WHERE bal > (SELECT count(DISTINCT qty) FROM cust)"},
    std::string{"SELECT k, qty FROM cust WHERE qty > (SELECT stddev_samp(qty) FROM cust)"},
    // Correlated.
    std::string{"SELECT k, bal FROM cust c WHERE bal > (SELECT avg(bal) FROM cust e "
                "WHERE e.qty = c.qty)"});
  compare_shared_and_not(query, sirius::test::scan_sharing_expectation::not_shared);
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing never evaluates a condition that can throw on rows "
                 "the subquery excluded",
                 "[integration][gpu_execution][scan_sharing]")
{
  // The cast to TINYINT throws on the row whose `keep` is 0, which `keep = 1` excludes first in the
  // original plan. `compare_gpu_vs_cpu` also fails on a runtime fallback to the CPU.
  run_ok("CREATE TABLE p (k INTEGER, keep INTEGER, d DECIMAL(9, 2));");
  run_ok("INSERT INTO p VALUES (1, 1, 2.00), (2, 0, 200.00);");
  run_ok("CHECKPOINT;");
  std::string const subquery = "(SELECT sum(k) FROM p WHERE keep = 1 AND CAST(d AS TINYINT) > k)";
  // Two added conditions: the rewrite declines.
  compare_shared_and_not("SELECT k, " + subquery + " AS s FROM p",
                         sirius::test::scan_sharing_expectation::not_shared);
  // One added condition, since the outer rows meet `keep = 1` too: the rewrite still declines.
  compare_shared_and_not("SELECT k, " + subquery + " AS s FROM p WHERE keep = 1",
                         sirius::test::scan_sharing_expectation::not_shared);
  // The OR is one added condition, with an AND that guards the cast in the original WHERE.
  compare_shared_and_not(
    "SELECT k, (SELECT sum(k) FROM p WHERE (keep = 1 AND CAST(d AS TINYINT) > k) OR k > 100) "
    "FROM p ORDER BY k",
    sirius::test::scan_sharing_expectation::not_shared);
  // Two added conditions, neither of which can throw: the rewrite shares.
  std::string const safe_subquery = "(SELECT sum(k) FROM p WHERE keep = 1 AND d < 100)";
  compare_shared_and_not("SELECT k, " + safe_subquery + " AS s FROM p");
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing preserves errors in a paired OR condition",
                 "[integration][gpu_execution][scan_sharing]")
{
  run_ok("CREATE TABLE p (k INTEGER, keep INTEGER, d DECIMAL(9, 2))");
  run_ok("INSERT INTO p VALUES (1, 1, 200)");
  run_ok("CHECKPOINT");
  auto const query = GENERATE(
    // Swapped OR operands: subquery evaluates the cast before `keep = 1`.
    std::string{"SELECT k, (SELECT sum(k) FROM p WHERE CAST(d AS TINYINT) > k OR keep = 1) "
                "FROM p WHERE keep = 1 OR CAST(d AS TINYINT) > k"},
    // Same-order OR, but the subquery projects the throwing cast before its filter.
    std::string{"SELECT k, "
                "(SELECT sum(k) "
                " FROM (SELECT k, keep, CAST(d AS TINYINT) AS v FROM p) a "
                " WHERE keep = 1 OR v * v > k) "
                "FROM p "
                "WHERE keep = 1 OR CAST(d AS TINYINT) * CAST(d AS TINYINT) > k"},
    // No filter, but the subquery projects the throwing cast outside the aggregate's CASE branch.
    std::string{"SELECT k, "
                "(SELECT sum(CASE WHEN keep = 1 THEN 0 ELSE v END) "
                " FROM (SELECT k, keep, CAST(d AS TINYINT) AS v FROM p) a) "
                "FROM p"});
  check_tinyint_error_preserved(query);
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing preserves errors across filter order and eager "
                 "conjunction projections",
                 "[integration][gpu_execution][scan_sharing]")
{
  run_ok("CREATE TABLE p (k INTEGER, d DECIMAL(9, 2))");
  run_ok("INSERT INTO p VALUES (1, 200), (2, 50)");
  run_ok("CHECKPOINT");
  auto const query = GENERATE(
    // Swapped filter predicates: outer excludes k = 1 before the cast, while subquery evaluates
    // the cast first and throws on (1, 200).
    std::string{"SELECT k, (SELECT sum(k) FROM p WHERE CAST(d AS TINYINT) > 0 AND k % 2 = 0) "
                "FROM p WHERE k % 2 = 0 AND CAST(d AS TINYINT) > 0"},
    // Eager OR projection: inlining `v` into the first CASE WHEN lets the OR short-circuit the
    // cast on (1, 200) instead of raising the projection's conversion error.
    std::string{"SELECT k, "
                "(SELECT sum(CASE WHEN v AND k = 1 THEN 1 WHEN v THEN 2 ELSE 0 END) "
                " FROM (SELECT k, k = 1 OR CAST(d AS TINYINT) > 0 AS v "
                "       FROM p WHERE k % 2 = 1) t) "
                "FROM p WHERE k % 2 = 1"});
  check_tinyint_error_preserved(query);
}

TEST_CASE_METHOD(
  ScanSharingFixture,
  "gpu_execution scan sharing preserves errors across scan table_filters and LogicalFilter",
  "[integration][gpu_execution][scan_sharing]")
{
  // DuckDB folds `d < 0` on the outer side and pushes both predicates on `d` into
  // LogicalGet::table_filters (evaluated as an unordered filter set), while the subquery keeps
  // them in an ordered LogicalFilter that raises on CAST(201 AS TINYINT) first.
  run_ok("CREATE TABLE p (k INTEGER, d DECIMAL(9, 2) NOT NULL)");
  run_ok("INSERT INTO p VALUES (1, 201), (2, 50)");
  run_ok("CHECKPOINT");
  std::string const query =
    "SELECT k, ("
    "  SELECT sum(k) FROM p"
    "  WHERE CAST(d AS TINYINT) > 0"
    "    AND CAST(d AS INTEGER) % 2 = 0"
    ") "
    "FROM p "
    "WHERE d < 0 OR ("
    "  CAST(d AS TINYINT) > 0"
    "  AND CAST(d AS INTEGER) % 2 = 0"
    ")";
  check_tinyint_error_preserved(query);
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing declines a throwing projection on the outer side",
                 "[integration][gpu_execution][scan_sharing]")
{
  // Lifting the outer scan chain into a CTE above the join loses the join's runtime filter on `w`,
  // which would expose `CAST(d AS TINYINT)` to row (1, 1, 201).
  run_ok("CREATE TABLE p (k INTEGER, w INTEGER, d DECIMAL(9, 2))");
  run_ok("INSERT INTO p VALUES (0, 0, 201), (1, 1, 201), (2, 2, 50)");
  run_ok("CHECKPOINT");
  std::string const query =
    "SELECT k, c FROM (SELECT k, w, CAST(d AS TINYINT) c FROM p WHERE k > 0) o "
    "WHERE w = (SELECT max(w) FROM p WHERE k > 0)";
  CHECK(cpu_rows(query) == std::vector<std::vector<std::string>>{{"2", "50"}});
  compare_shared_and_not(query, sirius::test::scan_sharing_expectation::not_shared);
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing declines a paired throwing condition in the same "
                 "order",
                 "[integration][gpu_execution][scan_sharing]")
{
  // Row (1, 1, 200.00) overflows TINYINT unless `keep = 1` short-circuits the OR first.
  run_ok("CREATE TABLE p (k INTEGER, keep INTEGER, d DECIMAL(9, 2))");
  run_ok("INSERT INTO p VALUES (1, 1, 200.00), (2, 0, 50.00), (3, 1, 10.00), (4, 0, 3.00)");
  run_ok("CHECKPOINT");
  compare_shared_and_not(
    "SELECT k, (SELECT sum(k) FROM p WHERE (keep = 1 OR CAST(d AS TINYINT) > k) AND k > 1) AS s "
    "FROM p WHERE keep = 1 OR CAST(d AS TINYINT) > k ORDER BY k",
    sirius::test::scan_sharing_expectation::not_shared);
}

TEST_CASE_METHOD(
  ScanSharingFixture,
  "gpu_execution scan sharing preserves ambiguous zero constants in shared aggregate inputs",
  "[integration][gpu_execution][scan_sharing]")
{
  // Scan sharing inlines `a = 0.0` and `b = -0.0` into the aggregate arguments and attaches
  // `k > 1` as a FILTER. `extract_aggregate_expressions` must keep the two masked division inputs
  // distinct so `max(x / 0.0) = min(x / -0.0)` evaluates `+inf = -inf` (false), not `+inf = +inf`.
  run_ok("CREATE TABLE p (k INTEGER, x DOUBLE)");
  run_ok("INSERT INTO p VALUES (1, 1.0), (2, 2.0)");
  run_ok("CHECKPOINT");
  std::string const query =
    "SELECT k, ("
    "  SELECT max(x / a) = min(x / b)"
    "  FROM (SELECT k, x, CAST('0.0' AS DOUBLE) AS a, CAST('-0.0' AS DOUBLE) AS b"
    "        FROM p WHERE k >= 1 AND k > 1) s"
    ") AS eq "
    "FROM (SELECT k, x, CAST('0.0' AS DOUBLE) AS a, CAST('-0.0' AS DOUBLE) AS b"
    "      FROM p WHERE k >= 1) o "
    "ORDER BY k";
  CHECK(cpu_rows(query) == std::vector<std::vector<std::string>>{{"1", "false"}, {"2", "false"}});
  compare_shared_and_not(query, sirius::test::scan_sharing_expectation::shared);
}

TEST_CASE_METHOD(
  ScanSharingFixture,
  "gpu_execution scan sharing declines unsimplified timestamp cast over projected constant",
  "[integration][gpu_execution][scan_sharing]")
{
  // Row (2, DATE '500000-01-01') overflows TIMESTAMP if the added filter `id = 1` becomes an eager
  // aggregate FILTER mask over the unsimplified `CAST(d AS TIMESTAMP) < TIMESTAMP '1995-01-01'`.
  run_ok("CREATE TABLE p (id INTEGER, d DATE)");
  run_ok("INSERT INTO p VALUES (1, DATE '1994-01-01'), (2, DATE '500000-01-01')");
  run_ok("CHECKPOINT");
  std::string const query =
    "SELECT id, ("
    "  SELECT max(CAST(d AS TIMESTAMP) < k)"
    "  FROM (SELECT id, d, TIMESTAMP '1995-01-01 00:00:00' AS k"
    "        FROM p WHERE id >= 1 AND id = 1) s"
    ") AS ok "
    "FROM (SELECT id, d FROM p WHERE id >= 1) o "
    "ORDER BY id";
  CHECK(cpu_rows(query) == std::vector<std::vector<std::string>>{{"1", "true"}, {"2", "true"}});
  compare_shared_and_not(query, sirius::test::scan_sharing_expectation::not_shared);
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing declines filtered checked arithmetic that would "
                 "overflow on outer rows",
                 "[integration][gpu_execution][scan_sharing]")
{
  // Row (9223372036854775807) is filtered out by `x < 100` in the subquery; sharing the scan with
  // an eager aggregate FILTER mask over `x + 1` or `x * 2` would raise INT64 overflow on that row.
  run_ok("CREATE TABLE t (x BIGINT)");
  run_ok("INSERT INTO t VALUES (1), (2), (9223372036854775807)");
  run_ok("CHECKPOINT");

  std::string const add_query =
    "SELECT x, (SELECT max(x + 1) FROM t WHERE x < 100) AS m FROM t ORDER BY x";
  CHECK(cpu_rows(add_query) == std::vector<std::vector<std::string>>{
                                 {"1", "3"}, {"2", "3"}, {"9223372036854775807", "3"}});
  compare_shared_and_not(add_query, sirius::test::scan_sharing_expectation::not_shared);

  std::string const mul_query =
    "SELECT x, (SELECT max(x * 2) FROM t WHERE x < 100) AS m FROM t ORDER BY x";
  CHECK(cpu_rows(mul_query) == std::vector<std::vector<std::string>>{
                                 {"1", "4"}, {"2", "4"}, {"9223372036854775807", "4"}});
  compare_shared_and_not(mul_query, sirius::test::scan_sharing_expectation::not_shared);
}

TEST_CASE_METHOD(ScanSharingFixture,
                 "gpu_execution scan sharing preserves overflow in projected ABS under CASE",
                 "[integration][gpu_execution][scan_sharing]")
{
  run_ok("CREATE TABLE t (k INTEGER, v INTEGER)");
  run_ok("INSERT INTO t VALUES (1, 7), (2, -2147483648), (3, -3)");
  run_ok("CHECKPOINT");

  // Projected `abs(v)` evaluates eagerly before CASE and must raise INT32 overflow on row 2
  // rather than being inlined inside CASE (which would skip row 2 and return 10).
  std::string const projected =
    "SELECT k, (SELECT sum(CASE WHEN k <> 2 THEN mag ELSE 0 END) "
    "FROM (SELECT k, abs(v) AS mag FROM t) p) FROM t";
  auto const before = shares();
  for (bool const fallback_enabled : {false, true}) {
    sirius::test::scoped_sirius_setting fallback{*con, "enable_duckdb_fallback", fallback_enabled};
    for (bool const sharing_enabled : {false, true}) {
      CAPTURE(fallback_enabled, sharing_enabled);
      sirius::test::scoped_sirius_setting sharing{
        *con, "enable_scalar_subquery_scan_sharing", sharing_enabled};
      auto result = con->Query(projected);
      REQUIRE(result);
      REQUIRE(result->HasError());
      CHECK(shares() == before);
    }
  }

  // Writing `abs(v)` directly inside CASE skips row 2 and produces 10 for every row.
  std::string const inline_case =
    "SELECT k, (SELECT sum(CASE WHEN k <> 2 THEN abs(v) ELSE 0 END) FROM t) FROM t ORDER BY k";
  CHECK(cpu_rows(inline_case) ==
        std::vector<std::vector<std::string>>{{"1", "10"}, {"2", "10"}, {"3", "10"}});
  compare_shared_and_not(inline_case, sirius::test::scan_sharing_expectation::shared);
}

TEST_CASE_METHOD(
  ScanSharingFixture,
  "gpu_execution scan sharing preserves distinct signed-zero literal aggregate inputs",
  "[integration][gpu_execution][scan_sharing]")
{
  run_ok("CREATE TABLE z (k INTEGER, x INTEGER)");
  run_ok("INSERT INTO z VALUES (1, -1), (2, 0), (3, 1), (4, 2), (5, 3)");
  run_ok("CHECKPOINT");

  // `1e0 / min(0e0) = 1e0 / max('-0'::DOUBLE)` evaluates `+inf = -inf` (false); generated FILTER
  // masks on `x > 0` must not merge `+0.0` and `-0.0` into one projected CASE column.
  std::string const query =
    "SELECT k, (SELECT 1e0 / min(0e0) = 1e0 / max('-0'::DOUBLE) FROM z WHERE x > 0) "
    "FROM z ORDER BY k";
  CHECK(cpu_rows(query) ==
        std::vector<std::vector<std::string>>{
          {"1", "false"}, {"2", "false"}, {"3", "false"}, {"4", "false"}, {"5", "false"}});
  compare_shared_and_not(query, sirius::test::scan_sharing_expectation::shared);
}
