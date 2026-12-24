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

#include "planner/delim_cte_rewrites.hpp"
#include "sirius_context.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/scoped_sirius_setting.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/table_filter_test_utils.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/catalog/catalog_entry/table_catalog_entry.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_cast_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <duckdb/planner/planner.hpp>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace duckdb;

namespace {

struct plan_stats {
  std::size_t exists_answered = 0;  ///< What `answer_exists_from_aggregate` returned
  std::size_t keys_carried    = 0;  ///< What `carry_subquery_keys_across_equalities` returned
  std::size_t mark_joins      = 0;
  std::size_t outer_joins     = 0;  ///< LEFT and RIGHT
  std::size_t semi_joins      = 0;  ///< SEMI and RIGHT_SEMI
  std::size_t sales_scans     = 0;
  std::string text;
};

void count_operators(LogicalOperator const& op, plan_stats& stats)
{
  if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
    switch (op.Cast<LogicalComparisonJoin>().join_type) {
      case JoinType::MARK: ++stats.mark_joins; break;
      case JoinType::LEFT:
      case JoinType::RIGHT: ++stats.outer_joins; break;
      case JoinType::SEMI:
      case JoinType::RIGHT_SEMI: ++stats.semi_joins; break;
      default: break;
    }
  }
  if (op.type == LogicalOperatorType::LOGICAL_GET) {
    auto const table = op.Cast<LogicalGet>().GetTable();
    if (table && table->name == "sales") { ++stats.sales_scans; }
  }
  for (auto const& child : op.children) {
    count_operators(*child, stats);
  }
}

struct rules {
  bool exists = false;
  bool carry  = false;
  int repeat  = 1;                                ///< Times each chosen rule is applied
  std::function<void(LogicalOperator&)> prepare;  ///< Edits the bound plan before the rules
};

/// The plan as the binder leaves it, with the chosen rules applied to it directly: what the
/// pre-optimize hook does, without DuckDB's optimizer in the way of the plan's shape.
plan_stats bound(Connection& con, std::string const& sql, rules const& apply)
{
  Parser parser(*con.context);
  parser.ParseQuery(sql);
  REQUIRE(parser.statements.size() == 1);
  plan_stats stats;
  con.context->RunFunctionInTransaction([&] {
    Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);
    if (apply.prepare) { apply.prepare(*planner.plan); }
    for (int i = 0; i < apply.repeat; ++i) {
      if (apply.exists) {
        stats.exists_answered +=
          sirius::planner::answer_exists_from_aggregate(*con.context, *planner.plan);
      }
      if (apply.carry) {
        stats.keys_carried += sirius::planner::carry_subquery_keys_across_equalities(
          *con.context, *planner.binder, *planner.plan);
      }
    }
    count_operators(*planner.plan, stats);
    stats.text = planner.plan->ToString();
    // DuckDB checks this after every optimizer pass in debug builds only: every column an
    // operator reads is one its children output.
    planner.plan->ResolveOperatorTypes();
    ColumnBindingResolver verifier(/*verify_only=*/true);
    REQUIRE_NOTHROW(verifier.VisitOperator(*planner.plan));
  });
  return stats;
}

/// The plan after DuckDB's optimizer, Sirius's hooks included.
plan_stats optimized(Connection& con, std::string const& sql)
{
  Parser parser(*con.context);
  parser.ParseQuery(sql);
  REQUIRE(parser.statements.size() == 1);
  plan_stats stats;
  con.context->RunFunctionInTransaction([&] {
    Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);
    Optimizer optimizer(*planner.binder, *con.context);
    auto plan = optimizer.Optimize(std::move(planner.plan));
    if (auto state = duckdb::get_sirius_connection_state(*con.context)) {
      state->clear_captured_plan();
    }
    count_operators(*plan, stats);
    stats.text = plan->ToString();
  });
  return stats;
}

/// A scalar aggregate subquery and an EXISTS over the same three joined tables, correlated on the
/// supplier's nation, which an equality ties to the customer's (TPC-Havoc Q05_V01's shape).
struct delim_rewrites_fixture {
  delim_rewrites_fixture()
  {
    auto cfg = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" / "data" /
               "minimal.yaml";
    db  = sirius::test::open_sirius_db(db_dir.file("delim_rewrites.db").c_str(), cfg);
    con = std::make_unique<Connection>(*db);
    for (char const* sql :
         {"CREATE TABLE nations (nk INTEGER, region VARCHAR)",
          "INSERT INTO nations SELECT range, 'R' || (range % 5) FROM range(25)",
          // More rows than a quarter of `sales`.
          "CREATE TABLE many_nations (nk INTEGER, region VARCHAR)",
          "INSERT INTO many_nations SELECT range % 25, 'R' || (range % 5) FROM range(4000)",
          "CREATE TABLE suppliers (sk INTEGER, s_nk INTEGER)",
          "INSERT INTO suppliers SELECT range, range % 25 FROM range(200)",
          "CREATE TABLE customers (ck INTEGER, c_nk INTEGER, c_wide_nk BIGINT)",
          "INSERT INTO customers SELECT range, range % 25, range % 25 FROM range(1000)",
          "CREATE TABLE sales (s_sk INTEGER, s_ck INTEGER, amount INTEGER, sale_date DATE)",
          "INSERT INTO sales SELECT range % 200, range % 1000, range % 17, "
          "DATE '1994-01-01' + (range % 730)::INTEGER FROM range(5000)"}) {
      auto result = con->Query(sql);
      INFO(sql);
      REQUIRE_FALSE(result->HasError());
    }
  }

  sirius::test::scratch_dir db_dir{"delim_rewrites"};
  std::unique_ptr<DuckDB> db;
  std::unique_ptr<Connection> con;
};

std::string rows(std::string const& tables      = "sales sa, customers c, suppliers s",
                 std::string const& tie         = "c.c_nk = s.s_nk",
                 std::string const& correlation = "s.s_nk = n.nk",
                 std::string const& more        = "")
{
  return " FROM " + tables + " WHERE sa.s_ck = c.ck AND sa.s_sk = s.sk AND " + tie + " AND " +
         correlation + more;
}

std::string const selective_outer = "nations n WHERE n.region = 'R1'";

std::string scalar_query(std::string const& subquery = "(SELECT sum(sa.amount)" + rows() + ")",
                         std::string const& outer    = selective_outer)
{
  return "SELECT n.nk, " + subquery + " AS revenue FROM " + outer;
}

std::string twin_query(std::string const& subquery  = "(SELECT sum(sa.amount)" + rows() + ")",
                       std::string const& predicate = "EXISTS (SELECT 1" + rows() + ")",
                       std::string const& outer     = selective_outer)
{
  return scalar_query(subquery, outer) + " AND " + predicate;
}

void collect_sales_scans(LogicalOperator& op, std::vector<LogicalGet*>& found)
{
  if (op.type == LogicalOperatorType::LOGICAL_GET) {
    auto& get = op.Cast<LogicalGet>();
    if (auto const table = get.GetTable(); table && table->name == "sales") {
      found.push_back(&get);
    }
  }
  for (auto& child : op.children) {
    collect_sales_scans(*child, found);
  }
}

LogicalComparisonJoin* find_mark_join(LogicalOperator& op)
{
  if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
      op.Cast<LogicalComparisonJoin>().join_type == JoinType::MARK) {
    return &op.Cast<LogicalComparisonJoin>();
  }
  for (auto& child : op.children) {
    if (auto* found = find_mark_join(*child)) { return found; }
  }
  return nullptr;
}

/// The two `sales` scans of a `twin_query` plan.
struct sales_scans {
  LogicalGet* aggregate;  ///< Under the join-back: the scalar subquery's
  LogicalGet* exists;     ///< Under the MARK join: the EXISTS's
};

sales_scans find_sales_scans(LogicalOperator& plan)
{
  auto* const mark = find_mark_join(plan);
  REQUIRE(mark != nullptr);
  std::vector<LogicalGet*> all;
  std::vector<LogicalGet*> exists;
  collect_sales_scans(plan, all);
  collect_sales_scans(*mark->children[1], exists);
  REQUIRE(all.size() == 2);
  REQUIRE(exists.size() == 1);
  return {all[0] == exists[0] ? all[1] : all[0], exists[0]};
}

/// The optional filter `s_sk IN (1, 2)`, as DuckDB adds one to prune a scan.
void add_optional_supplier_filter(LogicalGet& get)
{
  sirius::test::add_optional_in_filter(get, "s_sk", {Value::INTEGER(1), Value::INTEGER(2)});
}

}  // namespace

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - an EXISTS over an aggregate subquery's rows is answered from it",
                 "[delim_cte_rewrites][plan]")
{
  auto const before = bound(*con, twin_query(), {});
  INFO(before.text);
  REQUIRE(before.mark_joins == 1);
  REQUIRE(before.outer_joins == 1);
  REQUIRE(before.sales_scans == 2);

  auto const after = bound(*con, twin_query(), {.exists = true});
  INFO(after.text);
  CHECK(after.exists_answered == 1);
  // The EXISTS join and its side are gone; the join-back keeps only the outer rows with a group.
  CHECK(after.mark_joins == 0);
  CHECK(after.outer_joins == 0);
  CHECK(after.sales_scans == 1);
  CHECK(bound(*con, twin_query(), {.exists = true, .repeat = 2}).exists_answered == 1);

  // An outer side of two joined tables qualifies while the rows their join can produce, 625 here,
  // stay small next to the subquery (TPC-Havoc Q05_V01's nation and region).
  auto const joined_outer =
    twin_query("(SELECT sum(sa.amount)" + rows() + ")",
               "EXISTS (SELECT 1" + rows() + ")",
               "nations n, nations m WHERE n.nk = m.nk AND m.region = 'R1'");
  auto const joined = bound(*con, joined_outer, {.exists = true});
  INFO(joined.text);
  CHECK(joined.exists_answered == 1);
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - an EXISTS that may differ from the subquery's groups is kept",
                 "[delim_cte_rewrites][plan]")
{
  std::string const subquery = "(SELECT sum(sa.amount)" + rows() + ")";
  std::string const exists   = "EXISTS (SELECT 1" + rows() + ")";
  auto const [label, sql]    = GENERATE_COPY(table<std::string, std::string>({
    // A NULL key matches a NULL key in the EXISTS, and no key in the subquery's `=`.
    {"null-safe EXISTS",
        twin_query(subquery,
                "EXISTS (SELECT 1" +
                  rows("sales sa, customers c, suppliers s",
                       "c.c_nk = s.s_nk",
                       "s.s_nk IS NOT DISTINCT FROM n.nk") +
                  ")")},
    // A group the HAVING rejects still has rows for the EXISTS.
    {"HAVING",
        twin_query("(SELECT sum(sa.amount)" + rows() + " HAVING sum(sa.amount) > 10)", exists)},
    // COUNT has a value, 0, for a key without rows.
    {"COUNT", twin_query("(SELECT count(*)" + rows() + ")", exists)},
    {"a filter only the EXISTS has",
        twin_query(subquery,
                "EXISTS (SELECT 1" +
                  rows("sales sa, customers c, suppliers s",
                       "c.c_nk = s.s_nk",
                       "s.s_nk = n.nk",
                       " AND sa.amount > 5") +
                  ")")},
    {"a filter only the subquery has",
        twin_query("(SELECT sum(sa.amount)" +
                  rows("sales sa, customers c, suppliers s",
                       "c.c_nk = s.s_nk",
                       "s.s_nk = n.nk",
                       " AND sa.amount > 5") +
                  ")",
                exists)},
    {"NOT EXISTS", twin_query(subquery, "NOT " + exists)},
    {"EXISTS under OR", twin_query(subquery, "(" + exists + " OR n.nk = 3)")},
    {"another key column",
        twin_query(subquery,
                "EXISTS (SELECT 1" +
                  rows("sales sa, customers c, suppliers s", "c.c_nk = s.s_nk", "c.ck = n.nk") +
                  ")")},
    // Not provably the same rows: the two sides are compared table by table, in order.
    {"another table order",
        twin_query(subquery, "EXISTS (SELECT 1" + rows("customers c, sales sa, suppliers s") + ")")},
    // Without the EXISTS the delim CTE would hold every outer row.
    {"an outer side with no other selection", twin_query(subquery, exists, "nations n WHERE true")},
    {"a large outer side", twin_query(subquery, exists, "many_nations n WHERE n.region = 'R1'")},
    // Two small scans, 225 rows in total, whose join can produce up to 5000.
    {"an outer side whose join can multiply its rows",
        twin_query(subquery, exists, "nations n, suppliers x WHERE n.nk < x.sk")},
  }));
  CAPTURE(label, sql);
  auto const before = bound(*con, sql, {});
  auto const after  = bound(*con, sql, {.exists = true});
  INFO(after.text);
  CHECK(after.exists_answered == 0);
  CHECK(after.mark_joins == before.mark_joins);
  CHECK(after.outer_joins == before.outer_joins);
  CHECK(after.sales_scans == before.sales_scans);
}

TEST_CASE_METHOD(
  delim_rewrites_fixture,
  "delim rewrites - an EXISTS whose condition differs in an ambiguous constant is kept",
  "[delim_cte_rewrites][plan]")
{
  // The rule runs before DuckDB's optimizer folds `'-0.0'::DOUBLE` into a constant, so the
  // divisors are written as literals that bind to DOUBLE constants directly.
  auto const by_divisor = [](std::string const& divisor) {
    return rows("sales sa, customers c, suppliers s",
                "c.c_nk = s.s_nk",
                "s.s_nk = n.nk",
                " AND sa.amount / " + divisor + " > 0");
  };
  auto const twin = [&](std::string const& subquery_divisor, std::string const& exists_divisor) {
    return twin_query("(SELECT sum(sa.amount)" + by_divisor(subquery_divisor) + ")",
                      "EXISTS (SELECT 1" + by_divisor(exists_divisor) + ")");
  };

  auto const check_kept = [&](std::string const& subquery_divisor,
                              std::string const& exists_divisor) {
    auto const sql    = twin(subquery_divisor, exists_divisor);
    auto const before = bound(*con, sql, {});
    auto const after  = bound(*con, sql, {.exists = true});
    INFO(after.text);
    CHECK(after.exists_answered == 0);
    CHECK(after.mark_joins == before.mark_joins);
    CHECK(after.sales_scans == before.sales_scans);
  };

  // Control: the same unambiguous condition on both sides (`> 0` binds a directly compared 0.0).
  auto const same = bound(*con, twin("2e0", "2e0"), {.exists = true});
  INFO(same.text);
  CHECK(same.exists_answered == 1);

  // Control: identical 0.0 on both sides pairs under lockstep bit-exact comparison.
  auto const same_zero = bound(*con, twin("0e0", "0e0"), {.exists = true});
  INFO(same_zero.text);
  CHECK(same_zero.exists_answered == 1);

  // DuckDB's expression equality treats 0.0 and -0.0 as equal, yet dividing by them gives
  // infinities of opposite sign.
  check_kept("0e0", "-0e0");

  // Nested constants bind to `BoundConstantExpression` directly through user variables before the
  // optimizer runs: identical `[1.0, 2.0]::DOUBLE[]`, `[INTERVAL 1 MONTH]`, and `NULL::DOUBLE[]`
  // pair in lockstep, while `0.0` vs `-0.0` and `1 MONTH` vs `30 DAY` inside lists stay declined.
  auto const twin_with_predicates = [&](std::string const& sub_pred,
                                        std::string const& exists_pred) {
    return twin_query("(SELECT sum(sa.amount)" +
                        rows("sales sa, customers c, suppliers s",
                             "c.c_nk = s.s_nk",
                             "s.s_nk = n.nk",
                             " AND " + sub_pred) +
                        ")",
                      "EXISTS (SELECT 1" +
                        rows("sales sa, customers c, suppliers s",
                             "c.c_nk = s.s_nk",
                             "s.s_nk = n.nk",
                             " AND " + exists_pred) +
                        ")");
  };
  auto const check_nested = [&](std::string const& set_a,
                                std::string const& set_b,
                                std::string const& sub_pred,
                                std::string const& exists_pred,
                                std::size_t expected_answered) {
    REQUIRE_FALSE(con->Query("SET VARIABLE a = " + set_a)->HasError());
    REQUIRE_FALSE(con->Query("SET VARIABLE b = " + set_b)->HasError());
    auto const after = bound(*con, twin_with_predicates(sub_pred, exists_pred), {.exists = true});
    INFO(set_a << " vs " << set_b << "\n" << after.text);
    CHECK(after.exists_answered == expected_answered);
  };

  check_nested("[1.0, 2.0]::DOUBLE[]",
               "[1.0, 2.0]::DOUBLE[]",
               "list_contains(getvariable('a'), sa.amount::DOUBLE)",
               "list_contains(getvariable('b'), sa.amount::DOUBLE)",
               1);
  check_nested("[1.0, 0.0]::DOUBLE[]",
               "[1.0, '-0.0'::DOUBLE]::DOUBLE[]",
               "list_contains(getvariable('a'), sa.amount::DOUBLE)",
               "list_contains(getvariable('b'), sa.amount::DOUBLE)",
               0);
  check_nested("[INTERVAL 1 MONTH]",
               "[INTERVAL 1 MONTH]",
               "getvariable('a') IS NOT NULL",
               "getvariable('b') IS NOT NULL",
               1);
  check_nested("[INTERVAL 1 MONTH]",
               "[INTERVAL 30 DAY]",
               "getvariable('a') IS NOT NULL",
               "getvariable('b') IS NOT NULL",
               0);
  check_nested(
    "NULL::DOUBLE[]", "NULL::DOUBLE[]", "getvariable('a') IS NULL", "getvariable('b') IS NULL", 1);
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - lockstep equality keeps EXISTS across struct field case "
                 "and reordered throwing OR terms",
                 "[delim_cte_rewrites][plan]")
{
  auto const with_predicate = [](std::string const& predicate) {
    return rows("sales sa, customers c, suppliers s",
                "c.c_nk = s.s_nk",
                "s.s_nk = n.nk",
                " AND " + predicate);
  };
  auto const check_exists_kept = [&](std::string const& sql) {
    auto const after = bound(*con, sql, {.exists = true});
    INFO(after.text);
    CHECK(after.exists_answered == 0);
    CHECK(after.mark_joins == 1);
    CHECK(after.sales_scans == 2);

    auto const opt = optimized(*con, sql);
    INFO(opt.text);
    CHECK(opt.mark_joins == 1);
  };

  SECTION("constant struct field casing without float-zero crutch")
  {
    auto const sql =
      twin_query("(SELECT sum(sa.amount)" + with_predicate("contains({'A':1}::VARCHAR, 'A')") + ")",
                 "EXISTS (SELECT 1" + with_predicate("contains({'a':1}::VARCHAR, 'A')") + ")");
    check_exists_kept(sql);

    auto result = con->Query(sql);
    REQUIRE_FALSE(result->HasError());
    CHECK(result->RowCount() == 0);
  }

  SECTION("struct_pack field casing without float-zero crutch")
  {
    auto const sql = twin_query(
      "(SELECT sum(sa.amount)" + with_predicate("contains({'A':sa.amount}::VARCHAR, 'A')") + ")",
      "EXISTS (SELECT 1" + with_predicate("contains({'a':sa.amount}::VARCHAR, 'A')") + ")");
    check_exists_kept(sql);

    auto result = con->Query(sql);
    REQUIRE_FALSE(result->HasError());
    CHECK(result->RowCount() == 0);

    // Control: matching field casing answers EXISTS from the aggregate.
    auto const same_case_sql = twin_query(
      "(SELECT sum(sa.amount)" + with_predicate("contains({'A':sa.amount}::VARCHAR, 'A')") + ")",
      "EXISTS (SELECT 1" + with_predicate("contains({'A':sa.amount}::VARCHAR, 'A')") + ")");
    auto const same = bound(*con, same_case_sql, {.exists = true});
    INFO(same.text);
    CHECK(same.exists_answered == 1);
  }

  SECTION("struct_pack field casing preserved by cast to VARCHAR")
  {
    auto const pred = [](std::string const& field) {
      return "contains(CASE WHEN sa.amount + 0e0 > 0 THEN {'" + field +
             "':1}::VARCHAR ELSE '' END, 'A')";
    };
    auto const sql = twin_query("(SELECT sum(sa.amount)" + with_predicate(pred("A")) + ")",
                                "EXISTS (SELECT 1" + with_predicate(pred("a")) + ")");
    check_exists_kept(sql);

    auto result = con->Query(sql);
    REQUIRE_FALSE(result->HasError());
    CHECK(result->RowCount() == 0);
  }

  SECTION("swapped comparison with positive zero and struct_pack field casing")
  {
    auto const sql = twin_query(
      "(SELECT sum(sa.amount)" + with_predicate("strpos({'A':sa.amount}::VARCHAR, 'A') > 0e0") +
        ")",
      "EXISTS (SELECT 1" + with_predicate("0e0 < strpos({'a':sa.amount}::VARCHAR, 'A')") + ")");
    check_exists_kept(sql);

    auto result = con->Query(sql);
    REQUIRE_FALSE(result->HasError());
    CHECK(result->RowCount() == 0);
  }

  SECTION("reordered OR terms where the cast-first branch throws")
  {
    std::string const guard = "sa.s_ck + 0e0 > 127";
    std::string const cast  = "CAST(sa.s_ck AS TINYINT) > sa.amount";
    auto const sql =
      twin_query("(SELECT sum(sa.amount)" + with_predicate("(" + guard + " OR " + cast + ")") + ")",
                 "EXISTS (SELECT 1" + with_predicate("(" + cast + " OR " + guard + ")") + ")");
    check_exists_kept(sql);

    auto result = con->Query(sql);
    REQUIRE(result->HasError());
    INFO(result->GetError());
    REQUIRE(result->GetErrorType() == ExceptionType::CONVERSION);
  }

  SECTION("reordered throwing OR terms guarded by a nested floating-point NULL")
  {
    auto set_var = con->Query("SET VARIABLE z = NULL::DOUBLE[]");
    REQUIRE_FALSE(set_var->HasError());

    std::string const guard = "IF(getvariable('z') IS NULL, sa.s_ck, 0) > 127";
    std::string const cast  = "CAST(sa.s_ck AS TINYINT) > sa.amount";
    auto const sql =
      twin_query("(SELECT sum(sa.amount)" + with_predicate("(" + guard + " OR " + cast + ")") + ")",
                 "EXISTS (SELECT 1" + with_predicate("(" + cast + " OR " + guard + ")") + ")");
    check_exists_kept(sql);

    auto result = con->Query(sql);
    REQUIRE(result->HasError());
    INFO(result->GetError());
    REQUIRE(result->GetErrorType() == ExceptionType::CONVERSION);
  }
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - an EXISTS declines throwing predicates and projections",
                 "[delim_cte_rewrites][plan]")
{
  auto const with_cond = [](std::string const& cond) {
    return rows(
      "sales sa, customers c, suppliers s", "c.c_nk = s.s_nk", "s.s_nk = n.nk", " AND " + cond);
  };
  auto const twin = [&](std::string const& sub_cond, std::string const& exists_cond) {
    return twin_query("(SELECT sum(sa.amount)" + with_cond(sub_cond) + ")",
                      "EXISTS (SELECT 1" + with_cond(exists_cond) + ")");
  };

  std::string const ab = "(sa.s_sk = 1 OR CAST(sa.amount AS TINYINT) > sa.s_ck)";
  std::string const ba = "(CAST(sa.amount AS TINYINT) > sa.s_ck OR sa.s_sk = 1)";

  // Throwing predicates decline in both same and swapped operand order.
  auto const same = bound(*con, twin(ab, ab), {.exists = true});
  INFO(same.text);
  CHECK(same.exists_answered == 0);
  CHECK(same.mark_joins == 1);

  auto const before = bound(*con, twin(ab, ba), {});
  auto const after  = bound(*con, twin(ab, ba), {.exists = true});
  INFO(after.text);
  CHECK(after.exists_answered == 0);
  CHECK(after.mark_joins == before.mark_joins);
  CHECK(after.sales_scans == before.sales_scans);

  // Control: a non-throwing OR still pairs across operand order.
  auto const safe = bound(*con,
                          twin("(sa.s_sk = 1 OR sa.amount > 5)", "(sa.amount > 5 OR sa.s_sk = 1)"),
                          {.exists = true});
  INFO(safe.text);
  CHECK(safe.exists_answered == 1);

  // Separate filter predicates around a throwing cast decline in both orders.
  std::string const guard_first = "sa.s_ck % 1000 <= 100 AND CAST(sa.s_ck AS TINYINT) > sa.amount";
  std::string const cast_first  = "CAST(sa.s_ck AS TINYINT) > sa.amount AND sa.s_ck % 1000 <= 100";
  auto const same_filter_order  = bound(*con, twin(guard_first, guard_first), {.exists = true});
  INFO(same_filter_order.text);
  CHECK(same_filter_order.exists_answered == 0);

  auto const swapped_filter_sql = twin(guard_first, cast_first);
  auto const swapped_filter     = bound(*con, swapped_filter_sql, {.exists = true});
  INFO(swapped_filter.text);
  CHECK(swapped_filter.exists_answered == 0);
  auto result = con->Query(swapped_filter_sql);
  REQUIRE(result->HasError());
  INFO(result->GetError());
  REQUIRE(result->GetErrorType() == ExceptionType::CONVERSION);

  // A throwing projection inside EXISTS declines so dropping the EXISTS subtree cannot suppress
  // its conversion error.
  auto const throwing_proj_sql =
    twin_query("(SELECT sum(sa.amount)" + rows() + ")",
               "EXISTS (SELECT CAST(sa.s_ck AS TINYINT)" + rows() + ")");
  auto const throwing_proj = bound(*con, throwing_proj_sql, {.exists = true});
  INFO(throwing_proj.text);
  CHECK(throwing_proj.exists_answered == 0);
  CHECK(throwing_proj.mark_joins == 1);

  // A throwing projection only inside the aggregate subquery declines (with a non-throwing control
  // that still rewrites), exercising the aggregate-side can_throw check independently of EXISTS.
  auto const sub_only_proj = [&](std::string const& extra_col) {
    return twin_query("(SELECT sum(sa.amount)" +
                        rows("(SELECT s_sk, s_ck, amount, " + extra_col +
                             " AS v FROM sales) sa, "
                             "customers c, suppliers s") +
                        ")",
                      "EXISTS (SELECT 1" + rows() + ")");
  };
  auto const safe_sub_proj = bound(*con, sub_only_proj("s_ck"), {.exists = true});
  INFO(safe_sub_proj.text);
  CHECK(safe_sub_proj.exists_answered == 1);
  CHECK(safe_sub_proj.sales_scans == 1);

  auto const throwing_sub_proj =
    bound(*con, sub_only_proj("CAST(s_ck AS TINYINT)"), {.exists = true});
  INFO(throwing_sub_proj.text);
  CHECK(throwing_sub_proj.exists_answered == 0);
  CHECK(throwing_sub_proj.mark_joins == 1);
  CHECK(throwing_sub_proj.sales_scans == 2);

  // A throwing expression in the delim CTE's projection above EXISTS declines because removing the
  // EXISTS filter would expose it to outer rows that EXISTS rejected.
  auto const attach_throwing_body_proj = [](LogicalOperator& root) {
    auto const walk = [](auto const& self, LogicalOperator& op) -> bool {
      if (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE && op.children.size() == 2 &&
          op.children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
          op.children[0]->children.size() == 1 &&
          op.children[0]->children[0]->type == LogicalOperatorType::LOGICAL_FILTER) {
        auto& body = op.children[0]->Cast<LogicalProjection>();
        REQUIRE_FALSE(body.expressions.empty());
        body.expressions.push_back(BoundCastExpression::AddDefaultCastToType(
          body.expressions[0]->Copy(), LogicalType::TINYINT));
        return true;
      }
      for (auto& child : op.children) {
        if (self(self, *child)) { return true; }
      }
      return false;
    };
    REQUIRE(walk(walk, root));
  };
  auto const safe_body = bound(*con, twin_query(), {.exists = true});
  INFO(safe_body.text);
  CHECK(safe_body.exists_answered == 1);

  auto const throwing_body =
    bound(*con, twin_query(), {.exists = true, .prepare = attach_throwing_body_proj});
  INFO(throwing_body.text);
  CHECK(throwing_body.exists_answered == 0);
  CHECK(throwing_body.mark_joins == 1);
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - an EXISTS with date literals is still answered from the "
                 "aggregate",
                 "[delim_cte_rewrites][plan]")
{
  auto const with_date_cond = [](std::string const& cond) {
    return rows(
      "sales sa, customers c, suppliers s", "c.c_nk = s.s_nk", "s.s_nk = n.nk", " AND " + cond);
  };
  auto const date_twin = [&](std::string const& cond) {
    return twin_query("(SELECT sum(sa.amount)" + with_date_cond(cond) + ")",
                      "EXISTS (SELECT 1" + with_date_cond(cond) + ")");
  };

  // Before DuckDB's expression rewriter runs, DATE literals and TPC-Havoc Q05_V01's
  // `DATE + INTERVAL` range bind with fallible casts (`CAST('...' AS DATE)` and
  // `CAST(sale_date AS TIMESTAMP)`), which ConstantFoldingRule and ComparisonSimplificationRule
  // simplify to plain DATE comparisons so the EXISTS rewrite still applies.
  for (std::string const& cond :
       {std::string{"sa.sale_date >= DATE '1994-06-01'"},
        std::string{"sa.sale_date >= DATE '1994-01-01' AND sa.sale_date < DATE '1995-01-01'"},
        std::string{
          "sa.sale_date >= DATE '1994-01-01' AND sa.sale_date < DATE '1994-01-01' + INTERVAL '1' "
          "YEAR"}}) {
    CAPTURE(cond);
    auto const sql   = date_twin(cond);
    auto const after = bound(*con, sql, {.exists = true});
    INFO(after.text);
    CHECK(after.exists_answered == 1);
    CHECK(after.mark_joins == 0);
    CHECK(after.sales_scans == 1);

    auto const opt = optimized(*con, sql);
    INFO(opt.text);
    CHECK(opt.mark_joins == 0);
    CHECK(opt.sales_scans == 1);
  }

  // A foldable constant cast that fails at plan time or a non-invertible TIMESTAMP comparison
  // (`TIMESTAMP 'infinity'`) still declines.
  for (std::string const& cond : {std::string{"sa.sale_date >= CAST('not-a-date' AS DATE)"},
                                  std::string{"sa.sale_date < TIMESTAMP 'infinity'"}}) {
    CAPTURE(cond);
    auto const declined = bound(*con, date_twin(cond), {.exists = true});
    INFO(declined.text);
    CHECK(declined.exists_answered == 0);
    CHECK(declined.mark_joins == 1);
    CHECK(declined.sales_scans == 2);
  }

  // A CAST(sale_date AS TIMESTAMP) < k comparison against a timestamp constant supplied by a lower
  // projection is not simplified by DuckDB's pre-pushdown ExpressionRewriter, so checking
  // unflattened operator expressions must decline it rather than simplifying after flattening.
  auto const projected_ts_rows = rows(
    "(SELECT s_sk, s_ck, amount, sale_date, TIMESTAMP '1995-01-01 00:00:00' AS k"
    " FROM sales) sa, customers c, suppliers s",
    "c.c_nk = s.s_nk",
    "s.s_nk = n.nk",
    " AND CAST(sa.sale_date AS TIMESTAMP) < sa.k");
  auto const cross_proj = bound(*con,
                                twin_query("(SELECT sum(sa.amount)" + projected_ts_rows + ")",
                                           "EXISTS (SELECT 1" + projected_ts_rows + ")"),
                                {.exists = true});
  INFO(cross_proj.text);
  CHECK(cross_proj.exists_answered == 0);
  CHECK(cross_proj.mark_joins == 1);
  CHECK(cross_proj.sales_scans == 2);

  // Control: the same projected-constant shape without a throwing cast still rewrites.
  auto const projected_date_rows = rows(
    "(SELECT s_sk, s_ck, amount, sale_date, DATE '1995-01-01' AS k"
    " FROM sales) sa, customers c, suppliers s",
    "c.c_nk = s.s_nk",
    "s.s_nk = n.nk",
    " AND sa.sale_date < sa.k");
  auto const safe_proj = bound(*con,
                               twin_query("(SELECT sum(sa.amount)" + projected_date_rows + ")",
                                          "EXISTS (SELECT 1" + projected_date_rows + ")"),
                               {.exists = true});
  INFO(safe_proj.text);
  CHECK(safe_proj.exists_answered == 1);
  CHECK(safe_proj.mark_joins == 0);
  CHECK(safe_proj.sales_scans == 1);
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - an outer side without a row estimate keeps its EXISTS",
                 "[delim_cte_rewrites][plan]")
{
  std::string const subquery = "(SELECT sum(sa.amount)" + rows() + ")";
  std::string const exists   = "EXISTS (SELECT 1" + rows() + ")";

  // Control: the outer rows behind a projection, read from a table, whose row count is known.
  auto const counted =
    bound(*con,
          twin_query(subquery, exists, "(SELECT nk, region FROM nations) n WHERE n.region = 'R1'"),
          {.exists = true});
  INFO(counted.text);
  CHECK(counted.exists_answered == 1);

  // The same shape over a table function that estimates nothing. DuckDB reports such a scan as
  // one row, which would pass for the smallest of tables.
  auto const uncounted = bound(*con,
                               twin_query(subquery,
                                          exists,
                                          "(SELECT \"int\" AS nk, \"varchar\" AS region "
                                          "FROM test_all_types()) n WHERE n.region = 'R1'"),
                               {.exists = true});
  INFO(uncounted.text);
  CHECK(uncounted.exists_answered == 0);
  CHECK(uncounted.mark_joins == 1);
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - a subquery's keys reach the table an equality ties to them",
                 "[delim_cte_rewrites][plan]")
{
  auto const before = bound(*con, scalar_query(), {});
  INFO(before.text);
  REQUIRE(before.semi_joins == 1);

  auto const after = bound(*con, scalar_query(), {.carry = true});
  INFO(after.text);
  CHECK(after.keys_carried == 1);
  CHECK(after.semi_joins == 2);
  // A second pass finds both tables restricted.
  auto const twice = bound(*con, scalar_query(), {.carry = true, .repeat = 2});
  CHECK(twice.keys_carried == 1);
  CHECK(twice.semi_joins == 2);
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - keys are not carried without a plain equality on the key column",
                 "[delim_cte_rewrites][plan]")
{
  auto const [label, tie] = GENERATE(table<std::string, std::string>({
    {"an equality on other columns", "c.ck = s.sk"},
    {"an equality through a cast", "c.c_wide_nk = s.s_nk"},
    {"an equality under OR", "(c.c_nk = s.s_nk OR c.ck = s.sk)"},
    {"an inequality", "c.c_nk <= s.s_nk"},
  }));
  CAPTURE(label);
  auto const sql =
    scalar_query("(SELECT sum(sa.amount)" + rows("sales sa, customers c, suppliers s", tie) + ")");
  auto const before = bound(*con, sql, {});
  auto const after  = bound(*con, sql, {.carry = true});
  INFO(after.text);
  CHECK(after.keys_carried == 0);
  CHECK(after.semi_joins == before.semi_joins);
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - the optimizer hook applies both rules, each under its switch",
                 "[delim_cte_rewrites][plan]")
{
  bool const answer_exists = GENERATE(true, false);
  bool const carry_keys    = GENERATE(true, false);
  CAPTURE(answer_exists, carry_keys);
  sirius::test::scoped_sirius_setting exists_switch(
    *con, "enable_exists_from_aggregate", answer_exists);
  sirius::test::scoped_sirius_setting carry_switch(*con, "enable_subquery_key_carry", carry_keys);

  auto const plan = optimized(*con, twin_query());
  INFO(plan.text);
  // The subquery's tables are joined once when the EXISTS is answered from the aggregate.
  CHECK(plan.sales_scans == (answer_exists ? 1 : 2));
  CHECK(plan.outer_joins == (answer_exists ? 0 : 1));
  // The keys restrict `suppliers`, and with the carry `customers` as well; the EXISTS that is
  // kept is one more join of the semi family or a MARK join.
  auto const key_joins = carry_keys ? std::size_t{2} : std::size_t{1};
  CHECK(plan.semi_joins + plan.mark_joins == key_joins + (answer_exists ? 0 : 1));
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - both rules are on by default",
                 "[delim_cte_rewrites][plan]")
{
  auto const plan = optimized(*con, twin_query());
  INFO(plan.text);
  // The subquery's tables are joined once, the keys restrict `suppliers` and `customers`, and the
  // EXISTS is gone.
  CHECK(plan.sales_scans == 1);
  CHECK(plan.outer_joins == 0);
  CHECK(plan.semi_joins + plan.mark_joins == 2);
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - a query that stays on the CPU keeps DuckDB's plan",
                 "[delim_cte_rewrites][plan]")
{
  // Both rules on, so that only the query's destination keeps them from the plan.
  sirius::test::scoped_sirius_setting exists_switch(*con, "enable_exists_from_aggregate", true);
  sirius::test::scoped_sirius_setting carry_switch(*con, "enable_subquery_key_carry", true);

  SECTION("GPU execution is off")
  {
    sirius::test::scoped_sirius_setting cpu(*con, "gpu_execution", false);
    auto const plan = optimized(*con, twin_query());
    INFO(plan.text);
    CHECK(plan.sales_scans == 2);
  }
  SECTION("the statement returns no rows, so Sirius never runs it")
  {
    auto const plan = optimized(*con, "CREATE TABLE revenue_copy AS " + twin_query());
    INFO(plan.text);
    CHECK(plan.sales_scans == 2);
  }
}

TEST_CASE_METHOD(delim_rewrites_fixture,
                 "delim rewrites - an EXISTS is kept when the aggregate's scan has an optional "
                 "filter it lacks",
                 "[delim_cte_rewrites][plan]")
{
  // The aggregate's rows answer the EXISTS. An optional filter on the aggregate's scan may have
  // removed rows its own branch does not need but the EXISTS does.
  SECTION("only the aggregate's scan carries it")
  {
    auto const after =
      bound(*con, twin_query(), {.exists = true, .prepare = [](LogicalOperator& plan) {
                                   auto const scans = find_sales_scans(plan);
                                   add_optional_supplier_filter(*scans.aggregate);
                                   REQUIRE(sirius::test::has_optional_filter(*scans.aggregate));
                                   REQUIRE_FALSE(sirius::test::has_optional_filter(*scans.exists));
                                 }});
    INFO(after.text);
    CHECK(after.exists_answered == 0);
    CHECK(after.mark_joins == 1);
  }
  // Rows the EXISTS's own optional filter may remove are rows it does not need.
  SECTION("only the EXISTS's scan carries it")
  {
    auto const after = bound(
      *con, twin_query(), {.exists = true, .prepare = [](LogicalOperator& plan) {
                             auto const scans = find_sales_scans(plan);
                             add_optional_supplier_filter(*scans.exists);
                             REQUIRE_FALSE(sirius::test::has_optional_filter(*scans.aggregate));
                             REQUIRE(sirius::test::has_optional_filter(*scans.exists));
                           }});
    INFO(after.text);
    CHECK(after.exists_answered == 1);
  }
  SECTION("both scans carry it")
  {
    auto const after =
      bound(*con, twin_query(), {.exists = true, .prepare = [](LogicalOperator& plan) {
                                   auto const scans = find_sales_scans(plan);
                                   add_optional_supplier_filter(*scans.aggregate);
                                   add_optional_supplier_filter(*scans.exists);
                                 }});
    INFO(after.text);
    CHECK(after.exists_answered == 1);
  }
}
