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

#include <cstdint>
#include <optional>
#include <string>

namespace {

// TPC-H q11's tables as Parquet views, where DuckDB does not share two equal joins itself. Some
// suppliers have no parts or a NULL balance, one has a NULL key, some parts have a NULL supplier,
// and nation 24 has no suppliers.
class EqualJoinSharingFixture : public sirius::test::GpuExecutionFixture {
 public:
  EqualJoinSharingFixture()
  {
    enable_guard.emplace(*con, "enable_equal_join_sharing", true);
    run_ok(
      "COPY (SELECT p AS ps_partkey, CASE WHEN (p + s) % 53 = 0 THEN NULL ELSE "
      "(p + s * 10) % 45 + 1 END AS ps_suppkey, ((p * 7 + s) % 100 + 1)::INTEGER AS "
      "ps_availqty, (((p * 31 + s * 17) % 997) / 10)::DECIMAL(15, 2) AS ps_supplycost "
      "FROM range(1, 801) t(p), range(4) u(s)) TO " +
      dir.file_literal("partsupp.parquet") + " (FORMAT parquet);");
    run_ok(
      "COPY (SELECT range AS s_suppkey, (range % 24)::INTEGER AS s_nationkey, "
      "CASE WHEN range % 7 = 0 THEN NULL ELSE (range * 3.25)::DECIMAL(15, 2) END AS s_acctbal "
      "FROM range(1, 41) UNION ALL SELECT NULL, 7, 1.00) TO " +
      dir.file_literal("supplier.parquet") + " (FORMAT parquet);");
    run_ok(
      "COPY (SELECT range::INTEGER AS n_nationkey, 'N' || range AS n_name, "
      "(range % 5)::INTEGER AS n_regionkey FROM range(25)) TO " +
      dir.file_literal("nation.parquet") + " (FORMAT parquet);");
    for (char const* table : {"partsupp", "supplier", "nation"}) {
      run_ok(std::string("CREATE VIEW ") + table + " AS SELECT * FROM read_parquet(" +
             dir.file_literal(std::string(table) + ".parquet") + ");");
    }
  }

  std::uint64_t shares()
  {
    return sirius::test::get_transparent_execution_stats(*con).equal_join_shares;
  }

  /// The GPU plan with and without the rule against the CPU. With @p shared the rule must fire
  /// when enabled; it never fires when disabled.
  void compare_shared_and_not(std::string const& query, bool shared)
  {
    INFO(query);
    auto const before = shares();
    compare_gpu_vs_cpu(query);
    auto const after = shares();
    if (shared) {
      CHECK(after > before);
    } else {
      CHECK(after == before);
    }
    sirius::test::scoped_sirius_setting off{*con, "enable_equal_join_sharing", false};
    compare_gpu_vs_cpu(query);
    CHECK(shares() == after);
  }

  sirius::test::scratch_dir dir{"equal_join_sharing"};
  std::optional<sirius::test::scoped_sirius_setting> enable_guard;
};

std::string const q11_where =
  "ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'N7'";

/// TPC-H q11 with the nation and fraction given.
std::string q11(std::string const& nation = "N7", std::string const& fraction = "0.0001")
{
  auto const where =
    "ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = '" + nation + "'";
  return "SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value "
         "FROM partsupp, supplier, nation WHERE " +
         where +
         " GROUP BY ps_partkey HAVING sum(ps_supplycost * ps_availqty) > "
         "(SELECT sum(ps_supplycost * ps_availqty) * " +
         fraction + " FROM partsupp, supplier, nation WHERE " + where + ")";
}

}  // namespace

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution TPC-H q11 computes its join once",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  compare_shared_and_not(q11(), true);
  // A threshold that keeps few parts, and one that keeps none.
  compare_shared_and_not(q11("N7", "0.02"), true);
  compare_shared_and_not(q11("N7", "2"), true);
  // No supplier is in nation 24: the shared join is empty, the threshold NULL, the result empty.
  compare_shared_and_not(q11("N24"), true);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution q11 rebuilt at execution still computes its join once",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  // A rebuild at execution plans a copy of the optimizer hook's plan again, which reads fewer
  // scans than DuckDB's own plan: read-view validation must accept it there too.
  auto const query = q11() + " ORDER BY ps_partkey";
  std::string expected;
  {
    sirius::test::scoped_sirius_setting cpu{*con, "gpu_execution", false};
    expected = con->Query(query)->ToString();
  }
  sirius::test::scoped_sirius_setting rebuild{*con, "sirius_test_inject_pin_registry_change", true};
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  auto const result = con->Query(query);
  REQUIRE_FALSE(result->HasError());
  CHECK(result->ToString() == expected);
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.equal_join_shares == before.equal_join_shares + 1);
  CHECK(after.execution_rebuilds == before.execution_rebuilds + 1);
  CHECK(after.read_view_mismatches == before.read_view_mismatches);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  CHECK(after.executions == before.executions + 1);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution equal joins under a join and a UNION ALL",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  // The second side reads fewer columns, in another order, as the projection over its CTE read.
  compare_shared_and_not(
    "SELECT x.ps_partkey, x.ps_availqty, x.ps_supplycost, y.ps_supplycost FROM "
    "(SELECT ps_partkey, ps_availqty, ps_supplycost FROM partsupp, supplier, nation WHERE " +
      q11_where +
      " LIMIT 1000000) x, (SELECT ps_supplycost, ps_partkey FROM partsupp, supplier, nation "
      "WHERE " +
      q11_where + " LIMIT 1000000) y WHERE x.ps_partkey = y.ps_partkey",
    true);
  auto const side =
    "SELECT ps_partkey, ps_availqty FROM partsupp, supplier, nation WHERE " + q11_where;
  compare_shared_and_not(side + " UNION ALL " + side, true);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution joins that differ are each computed",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  compare_shared_and_not(
    "SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value FROM partsupp, supplier, "
    "nation WHERE " +
      q11_where +
      " GROUP BY ps_partkey HAVING sum(ps_supplycost * ps_availqty) > (SELECT "
      "sum(ps_supplycost * ps_availqty) * 0.0001 FROM partsupp, supplier, nation WHERE "
      "ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'N8')",
    false);
  compare_shared_and_not(
    "SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value FROM partsupp, supplier, "
    "nation WHERE " +
      q11_where +
      " GROUP BY ps_partkey HAVING sum(ps_supplycost * ps_availqty) > (SELECT "
      "sum(ps_supplycost * ps_availqty) * 0.0001 FROM partsupp JOIN supplier ON "
      "ps_suppkey = s_suppkey LEFT JOIN nation ON s_nationkey = n_nationkey AND n_name = 'N7')",
    false);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution equal joins, one under a Top-N that filters its scan",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  // DuckDB's optional Top-N filter on one side's `partsupp` scan does not keep the joins apart.
  auto const side =
    "SELECT ps_partkey, ps_availqty, ps_supplycost FROM partsupp, supplier, nation WHERE " +
    q11_where;
  auto const top =
    "SELECT * FROM (" + side + " ORDER BY ps_supplycost, ps_partkey, ps_availqty LIMIT 5)";
  compare_shared_and_not(top + " UNION ALL " + side, true);
  compare_shared_and_not(side + " UNION ALL " + top, true);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution joins that differ only on NULL rows are each computed",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  // `x = x` drops the suppliers with a NULL balance, on one side only.
  auto const balances = [](std::string const& extra) {
    return "SELECT ps_partkey, s_acctbal FROM partsupp, supplier, nation WHERE " + q11_where +
           extra;
  };
  compare_shared_and_not(balances(" AND s_acctbal = s_acctbal") + " UNION ALL " + balances(""),
                         false);
  // `IS NOT DISTINCT FROM` pairs the parts with a NULL supplier key with the supplier whose key is
  // NULL, which `=` drops.
  auto const keys = [](std::string const& key_comparison) {
    return "SELECT ps_partkey, ps_suppkey FROM partsupp, supplier WHERE ps_suppkey " +
           key_comparison + " s_suppkey";
  };
  compare_shared_and_not(keys("=") + " UNION ALL " + keys("IS NOT DISTINCT FROM"), false);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution equal joins inside a user's materialized CTE",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  auto const side =
    "SELECT ps_partkey, ps_availqty FROM partsupp, supplier, nation WHERE " + q11_where;
  // The new CTE nests inside the definition of the user's CTE, and inside its consumer.
  compare_shared_and_not("WITH u AS MATERIALIZED (" + side + " UNION ALL " + side +
                           ") SELECT * FROM u UNION ALL SELECT * FROM u",
                         true);
  compare_shared_and_not("WITH u AS MATERIALIZED (SELECT 1 AS one) SELECT ps_partkey FROM (" +
                           side + " UNION ALL " + side + "), u",
                         true);
}
