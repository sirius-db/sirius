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
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <planner/mark_join_conversion.hpp>
#include <sirius_context.hpp>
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
  // A rebuild at execution plans the statement again through the optimizer hooks, which share the
  // join again; the plan reads fewer scans than DuckDB's own, and read-view validation must accept
  // it there too.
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
  CHECK(after.equal_join_shares == before.equal_join_shares + 2);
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
  auto const top_desc =
    "SELECT * FROM (" + side + " ORDER BY ps_supplycost DESC, ps_partkey, ps_availqty LIMIT 5)";
  compare_shared_and_not(top + " UNION ALL " + side, true);
  compare_shared_and_not(side + " UNION ALL " + top, true);
  compare_shared_and_not(top + " UNION ALL " + top_desc, true);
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

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution equal join sharing composes with partial aggregate pushdown",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  auto const side =
    "SELECT s_nationkey, ps_supplycost * ps_availqty AS v "
    "FROM partsupp, supplier WHERE ps_suppkey = s_suppkey";
  auto const query =
    "SELECT u.s_nationkey, n_name, sum(u.v) AS total FROM (" + std::string(side) + " UNION ALL " +
    side + ") u JOIN nation ON u.s_nationkey = n_nationkey GROUP BY u.s_nationkey, n_name";
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  compare_gpu_vs_cpu(query);
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.equal_join_shares > before.equal_join_shares);
  CHECK(after.partial_aggregate_pushdowns > before.partial_aggregate_pushdowns);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "sirius_optimizer_hook skips convert_mark_joins when its consumers are off",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  auto has_mark_join = [](auto const& self, duckdb::LogicalOperator const& op) -> bool {
    if (op.type == duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
        op.Cast<duckdb::LogicalComparisonJoin>().join_type == duckdb::JoinType::MARK) {
      return true;
    }
    for (auto const& child : op.children) {
      if (self(self, *child)) { return true; }
    }
    return false;
  };

  auto const runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime);
  struct global_consumers_off {
    sirius::operator_params& params;
    bool previous_sharing;
    bool previous_reuse;
    explicit global_consumers_off(sirius::operator_params& p)
      : params(p),
        previous_sharing(p.enable_equal_join_sharing),
        previous_reuse(p.enable_subquery_aggregate_reuse)
    {
      params.enable_equal_join_sharing       = false;
      params.enable_subquery_aggregate_reuse = false;
    }
    ~global_consumers_off()
    {
      params.enable_equal_join_sharing       = previous_sharing;
      params.enable_subquery_aggregate_reuse = previous_reuse;
    }
    global_consumers_off(global_consumers_off const&)            = delete;
    global_consumers_off& operator=(global_consumers_off const&) = delete;
  } guard{runtime->get_config().get_operator_params()};

  duckdb::Connection fresh(*con->context->db);
  auto const fresh_state = duckdb::get_sirius_connection_state(*fresh.context);
  REQUIRE(fresh_state);
  REQUIRE_FALSE(fresh_state->operator_overrides.has_value());

  auto const ps         = "read_parquet(" + dir.file_literal("partsupp.parquet") + ")";
  auto const s          = "read_parquet(" + dir.file_literal("supplier.parquet") + ")";
  auto const mark_query = "SELECT ps_partkey FROM " + ps +
                          " WHERE ps_availqty < 5 AND NOT EXISTS ("
                          "SELECT 1 FROM " +
                          s +
                          " WHERE s_suppkey IS NOT DISTINCT FROM ps_suppkey AND s_nationkey = 7)";
  auto extracted = fresh.ExtractPlan(mark_query);
  REQUIRE(extracted);
  REQUIRE(has_mark_join(has_mark_join, *extracted));

  CHECK_FALSE(fresh_state->operator_overrides.has_value());
  auto captured = fresh_state->take_captured_plan_if_current();
  REQUIRE(captured);
  CHECK(has_mark_join(has_mark_join, *captured));

  // Enabling either consumer alone re-enables convert_mark_joins in sirius_optimizer_hook.
  for (auto const [sharing_on, reuse_on] : {std::pair{true, false}, std::pair{false, true}}) {
    DYNAMIC_SECTION("sharing=" << sharing_on << " reuse=" << reuse_on)
    {
      sirius::test::scoped_sirius_setting sharing_cfg{
        fresh, "enable_equal_join_sharing", sharing_on};
      sirius::test::scoped_sirius_setting reuse_cfg{
        fresh, "enable_subquery_aggregate_reuse", reuse_on};
      auto single_extracted = fresh.ExtractPlan(mark_query);
      REQUIRE(single_extracted);
      auto single_captured = fresh_state->take_captured_plan_if_current();
      REQUIRE(single_captured);
      CHECK_FALSE(has_mark_join(has_mark_join, *single_captured));
    }
  }

  sirius::test::scoped_sirius_setting sharing_off{*con, "enable_equal_join_sharing", false};
  sirius::test::scoped_sirius_setting reuse_off{*con, "enable_subquery_aggregate_reuse", false};
  compare_gpu_vs_cpu(mark_query);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution q11 shares its join after the partial aggregate pushdown",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  // The pushdown runs first in the optimizer hook and finds nothing to push in q11.
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  compare_gpu_vs_cpu(q11());
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.equal_join_shares > before.equal_join_shares);
  CHECK(after.partial_aggregate_pushdowns == before.partial_aggregate_pushdowns);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution a join the partial aggregate pushdown rewrote is not shared",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  // The first side groups by the variable-width `n_name`, which `nation` adds, so the pushdown sums
  // each nation's rows of `partsupp` and `supplier` below that join. The second side is left alone.
  auto const side = [](std::string const& label, std::string const& groups) {
    return "SELECT n_nationkey, " + label +
           " AS label, sum(ps_supplycost) AS total FROM partsupp, supplier, nation WHERE "
           "ps_suppkey = s_suppkey AND s_nationkey = n_nationkey GROUP BY " +
           groups;
  };
  auto const query =
    side("n_name", "n_nationkey, n_name") + " UNION ALL " + side("NULL::VARCHAR", "n_nationkey");
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  compare_gpu_vs_cpu(query);
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.partial_aggregate_pushdowns > before.partial_aggregate_pushdowns);
  CHECK(after.equal_join_shares == before.equal_join_shares);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "sirius_optimizer_hook converts MARK joins as create_plan does when nothing is "
                 "shared",
                 "[integration][gpu_execution][equal_join_sharing]")
{
  sirius::test::scoped_sirius_setting reuse_off{*con, "enable_subquery_aggregate_reuse", false};
  // Publication makes the conversion flip a join whose outer side is small to RIGHT_SEMI.
  sirius::test::scoped_sirius_setting filter{*con, "enable_dynamic_filter", true};
  sirius::test::scoped_sirius_setting accumulation{
    *con, "enable_dynamic_filter_multi_partition", true};
  // The scalar subquery reads the EXISTS's rows: answered from it, the EXISTS would leave no MARK
  // join.
  sirius::test::scoped_sirius_setting keep_exists{*con, "enable_exists_from_aggregate", false};
  auto const query =
    "SELECT s.s_suppkey, (SELECT sum(p2.ps_availqty) FROM partsupp p2 WHERE p2.ps_suppkey = "
    "s.s_suppkey) AS total FROM supplier s WHERE s.s_nationkey = 7 AND EXISTS (SELECT 1 FROM "
    "partsupp p WHERE p.ps_suppkey = s.s_suppkey)";

  auto const state = duckdb::get_sirius_connection_state(*con->context);
  REQUIRE(state);
  // The plan the optimizer hook captures, with the conversion `create_plan` makes applied to it.
  auto const converted_plan = [&](bool sharing) {
    sirius::test::scoped_sirius_setting switch_sharing{*con, "enable_equal_join_sharing", sharing};
    REQUIRE(con->ExtractPlan(query));
    auto captured = state->take_captured_plan_if_current();
    REQUIRE(captured);
    auto const left_for_create_plan = sirius::planner::convert_mark_joins(*con->context, captured);
    CHECK(left_for_create_plan == (sharing ? 0 : 1));
    return captured->ToString();
  };
  auto const with_sharing    = converted_plan(true);
  auto const without_sharing = converted_plan(false);
  INFO(with_sharing);
  CHECK(with_sharing.find("RIGHT_SEMI") != std::string::npos);
  CHECK(with_sharing == without_sharing);
  compare_gpu_vs_cpu(query);
}

TEST_CASE_METHOD(EqualJoinSharingFixture,
                 "gpu_execution equal aggregates are computed once",
                 "[integration][gpu_execution][equal_join_sharing][equal_aggregate_sharing]")
{
  // TPC-DS q65. The groups include a NULL key.
  std::string const revenue =
    "(SELECT ps_suppkey, ps_partkey % 90 AS part, sum(ps_supplycost) AS revenue FROM partsupp, "
    "supplier WHERE ps_suppkey = s_suppkey GROUP BY ALL)";
  compare_shared_and_not(
    "SELECT n_name, sc.part, sc.revenue FROM nation, (SELECT ps_suppkey, sum(revenue) AS total, "
    "count(*) AS n FROM " +
      revenue + " sa GROUP BY ps_suppkey) sb, " + revenue +
      " sc WHERE sb.ps_suppkey = sc.ps_suppkey AND sc.revenue * n <= total AND n_nationkey = "
      "sc.ps_suppkey",
    true);

  // TPC-DS q44, with a threshold that a scalar subquery computes.
  auto const ranked = [](std::string const& order) {
    return "(SELECT * FROM (SELECT part, cost, rank() OVER (ORDER BY cost " + order +
           ", part) AS rnk FROM (SELECT ps_partkey % 97 AS part, sum(ps_availqty) AS cost FROM "
           "partsupp WHERE ps_suppkey < 30 GROUP BY 1 HAVING sum(ps_availqty) > (SELECT "
           "min(ps_availqty) * 3 FROM partsupp WHERE ps_suppkey < 30 AND ps_supplycost > 9 GROUP "
           "BY "
           "ps_suppkey ORDER BY 1 LIMIT 1)) v) w WHERE rnk < 11)";
  };
  compare_shared_and_not("SELECT a.rnk, a.part, a.cost, d.part, d.cost FROM " + ranked("ASC") +
                           " a, " + ranked("DESC") + " d WHERE a.rnk = d.rnk",
                         true);

  // Three readers, of which two compute a part of the third, and NULL keys that only
  // IS NOT DISTINCT FROM pairs.
  compare_shared_and_not(
    "SELECT a.k, a.x, b.n, b.x, b.m, c.m FROM (SELECT ps_suppkey k, sum(ps_supplycost) x FROM "
    "partsupp GROUP BY 1) a JOIN (SELECT ps_suppkey k, count(*) n, sum(ps_supplycost) x, "
    "max(ps_availqty) m FROM partsupp GROUP BY 1) b ON a.k IS NOT DISTINCT FROM b.k JOIN (SELECT "
    "max(ps_availqty) m, ps_suppkey k FROM partsupp GROUP BY 2) c ON b.k IS NOT DISTINCT FROM c.k",
    true);

  // DISTINCT on one side only: both are computed.
  compare_shared_and_not(
    "SELECT a.k, a.x, b.x FROM (SELECT ps_suppkey k, count(ps_availqty) x FROM partsupp GROUP BY "
    "1) a JOIN (SELECT ps_suppkey k, count(DISTINCT ps_availqty) x FROM partsupp GROUP BY 1) b ON "
    "a.k = b.k",
    false);

  // Readers below a UNION ALL keep their own scans.
  std::string const side = "SELECT ps_suppkey k, sum(ps_supplycost) x FROM partsupp GROUP BY 1";
  compare_shared_and_not(
    "SELECT * FROM (" + side + ") UNION ALL SELECT * FROM (" + side + ") WHERE x > 1000", false);
}
