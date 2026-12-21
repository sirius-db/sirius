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

// sirius_worker_describe describes the plan that a run of the statement lowers: the one the
// optimizer hooks rewrote and captured. The plans here are lowered and no further, so no exchange
// is connected and none of this needs NIXL or a second process.

#include <catch.hpp>
#include <duckdb.hpp>
#include <planner/distributed_plan.hpp>
#include <planner/sirius_physical_plan_generator.hpp>
#include <sirius_context.hpp>
#include <transparent/sirius_optimizer_extension.hpp>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/sirius_test_env.hpp>

#include <cstdint>
#include <string>

namespace {

duckdb::unique_ptr<duckdb::QueryResult> run_ok(duckdb::Connection& con, std::string const& sql)
{
  auto result = con.Query(sql);
  INFO(sql << ": " << (result->HasError() ? result->GetError() : std::string{}));
  REQUIRE_FALSE(result->HasError());
  return result;
}

/// The fingerprint of the plan that a run of @p sql lowers on @p con, as OnFinalizePrepare gets
/// it: DuckDB plans the statement, the optimizer hook captures its plan, and a copy of the capture
/// is lowered with its CTE reader proofs.
std::uint64_t run_plan_fingerprint(duckdb::Connection& con, std::string const& sql)
{
  run_ok(con, "BEGIN TRANSACTION READ ONLY");
  con.ExtractPlan(sql);
  auto const state = duckdb::get_sirius_connection_state(*con.context);
  auto captured    = state->take_captured_plan_if_current();
  REQUIRE(captured);
  sirius::planner::sirius_physical_plan_generator planner(*con.context);
  planner.cte_reader_proofs = state->take_captured_cte_reader_proofs_if_current();
  // Ends the lowering before the exchanges, which take the other workers.
  sirius::planner::plan_description unused;
  planner.describe_into = &unused;
  auto const plan =
    planner.create_plan(sirius::transparent::copy_logical_plan(*captured, *con.context));
  auto const fingerprint = sirius::planner::plan_fingerprint(*plan);
  run_ok(con, "ROLLBACK");
  return fingerprint;
}

}  // namespace

TEST_CASE("distributed self-joins distinguish a build side swap even with identical scans",
          "[planner][distributed][build_side_choice]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  sirius::test::scratch_dir scratch{"describe_self_join"};
  auto const file = scratch.file_literal("rows.parquet");
  auto con        = sirius::test::g_integration_env->make_connection();
  run_ok(con, "SET gpu_execution = false");
  run_ok(
    con,
    "COPY (SELECT range % 10 AS k, range AS v FROM range(100)) TO " + file + " (FORMAT PARQUET)");
  sirius::test::disabled_optimizers_guard shape{
    con, "statistics_propagation,join_order,build_side_probe_side"};
  sirius::test::scoped_sirius_setting no_dynamic_filter{con, "enable_dynamic_filter", false};
  run_ok(con, "SET sirius_exchange_worker = 0");
  run_ok(con, "SET sirius_exchange_peers = '127.0.0.1:1,127.0.0.1:2'");

  // Force the same physical shape in both cases. A filter on a moves to the build in a
  // swap, while a filter on b is already there. The original side matters for agreement.
  auto const describe = [&](std::string const& side) {
    auto const scan = "read_parquet(" + file + ", explicit_cardinality=100000000000)";
    auto const sql  = "SELECT sum(a.v - b.v) FROM " + scan + " a JOIN " + scan +
                     " b ON a.k = b.k WHERE " + side + ".v < 8";
    auto const value = run_ok(con,
                              "SELECT description FROM sirius_worker_describe(" +
                                sirius::test::sql_literal(sql) + ")")
                         ->Fetch()
                         ->GetValue(0, 0);
    return sirius::planner::decode(duckdb::StringValue::Get(value));
  };
  auto swapped    = describe("a");
  auto const kept = describe("b");
  REQUIRE(swapped.joins.size() == 1);
  REQUIRE(swapped.scans.size() == 2);
  CHECK(swapped.scans[0] == swapped.scans[1]);
  CHECK(swapped == describe("a"));
  CHECK(swapped.fingerprint != kept.fingerprint);
  swapped.fingerprint = kept.fingerprint;
  CHECK(swapped == kept);
}

TEST_CASE("sirius_worker_describe describes the plan that the statement runs",
          "[planner][distributed]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  sirius::test::scratch_dir scratch{"describe_run_plan"};
  auto con = sirius::test::g_integration_env->make_connection();
  run_ok(con, "SET gpu_execution = false");
  // A distributed plan splits Parquet files only.
  auto const table = [&](std::string const& name, std::string const& rows) {
    auto const parquet = sirius::test::sql_literal((scratch.path() / (name + ".parquet")).string());
    run_ok(con, "COPY (" + rows + ") TO " + parquet + " (FORMAT PARQUET)");
    run_ok(con, "CREATE TEMP VIEW " + name + " AS FROM read_parquet(" + parquet + ")");
  };
  table("customer",
        "SELECT range AS c_custkey, 'Customer#' || range AS c_name, 'Street ' || (range * 7) AS "
        "c_address FROM range(1, 61)");
  table("orders",
        "SELECT range AS o_orderkey, range % 80 + 1 AS o_custkey, "
        "(((range * 37) % 20000 - 5000) / 100)::DECIMAL(15, 2) AS o_totalprice FROM range(4000)");
  table("part",
        "SELECT range AS p_partkey, 'Brand#' || (range % 5) AS p_brand, 'C' || (range % 4) AS "
        "p_container FROM range(1, 201)");
  table("lineitem",
        "SELECT (range * 7) % 200 + 1 AS l_partkey, (range % 50 + 1)::DECIMAL(15, 2) AS "
        "l_quantity, ((range % 1000) * 1.5)::DECIMAL(15, 2) AS l_extendedprice FROM range(5000)");
  // Worker first: with the peers already set, SET sirius_exchange_worker would connect.
  run_ok(con, "SET sirius_exchange_worker = 0");
  run_ok(con, "SET sirius_exchange_peers = '127.0.0.1:1,127.0.0.1:2'");

  // Statements that the hooks rewrite for the GPU: the first gets its aggregate below the join
  // (the shape of TPC-H q10), the second its subquery's aggregate from the outer rows (q17).
  for (std::string const sql :
       {"SELECT c_custkey, c_name, c_address, sum(o_totalprice) AS total FROM customer, orders "
        "WHERE c_custkey = o_custkey GROUP BY c_custkey, c_name, c_address",
        "SELECT sum(l_extendedprice) / 7.0 AS avg_yearly FROM lineitem, part "
        "WHERE p_partkey = l_partkey AND p_brand = 'Brand#3' AND p_container = 'C1' AND "
        "l_quantity < (SELECT 0.2 * avg(l_quantity) FROM lineitem WHERE l_partkey = p_partkey)"}) {
    CAPTURE(sql);
    run_ok(con, "SET gpu_execution = true");
    auto const expected = run_plan_fingerprint(con, sql);
    {
      sirius::test::scoped_sirius_setting below_join{
        con, "enable_partial_aggregate_below_join", false};
      sirius::test::scoped_sirius_setting delim_reuse{con, "enable_delim_aggregate_reuse", false};
      REQUIRE(run_plan_fingerprint(con, sql) != expected);
    }

    // As a gateway calls it: with GPU execution off, so that DuckDB runs the call.
    run_ok(con, "SET gpu_execution = false");
    auto const description = run_ok(con,
                                    "SELECT description FROM sirius_worker_describe(" +
                                      sirius::test::sql_literal(sql) + ")")
                               ->Fetch()
                               ->GetValue(0, 0);
    CHECK(sirius::planner::decode(duckdb::StringValue::Get(description)).fingerprint == expected);
    // It numbered no query, and the session has its setting back.
    CHECK(duckdb::get_sirius_connection_state(*con.context)->planned_distributed_query == 0);
    CHECK_FALSE(run_ok(con, "SELECT current_setting('gpu_execution')")
                  ->Fetch()
                  ->GetValue(0, 0)
                  .GetValue<bool>());
  }

  // A statement that this connection leaves to DuckDB, here one over a HIDDEN catalog, has no
  // distributed plan. The describe says so with an empty description and no error, and the
  // statement's run is left to DuckDB by the same rule.
  run_ok(con, "ATTACH ':memory:' AS describe_hidden (HIDDEN true)");
  run_ok(con, "CREATE TABLE describe_hidden.main.t AS SELECT 7 AS i");
  auto const none =
    run_ok(con,
           "SELECT description FROM sirius_worker_describe('SELECT i FROM describe_hidden.main.t')")
      ->Fetch()
      ->GetValue(0, 0);
  REQUIRE_FALSE(none.IsNull());
  CHECK(duckdb::StringValue::Get(none).empty());
  run_ok(con, "SET gpu_execution = true");
  CHECK(run_ok(con, "SELECT i FROM describe_hidden.main.t")->Fetch()->GetValue(0, 0) ==
        duckdb::Value::INTEGER(7));
  CHECK(duckdb::get_sirius_connection_state(*con.context)->attempt_declined());
  run_ok(con, "SET gpu_execution = false");
  run_ok(con, "DETACH describe_hidden");

  // DuckDB plans a statement with a parameter that has no value only once it has the value: the
  // describe gives an ordinary error, and the session goes on.
  auto const unset =
    con.Query("SELECT description FROM sirius_worker_describe('SELECT length(?) FROM customer')");
  REQUIRE(unset->HasError());
  CHECK_THAT(unset->GetError(), Catch::Matchers::ContainsSubstring("a parameter without a value"));
  run_ok(con, "SELECT 1");
}
