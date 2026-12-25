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

// Which plans `reuse_subquery_aggregates` rewrites, on DuckDB's optimized plans as Sirius receives
// them. Answers are checked on the GPU against DuckDB in
// test/cpp/integration/test_gpu_execution_subquery_aggregate_reuse.cpp.

#include "planner/aggregate_binding.hpp"
#include "planner/mark_join_conversion.hpp"
#include "planner/sirius_plan_partial_aggregate_pushdown.hpp"
#include "planner/subquery_aggregate_reuse.hpp"
#include "planner/unsupported_optimizers.hpp"
#include "transparent/sirius_optimizer_extension.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/tpch_queries.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/catalog/catalog_entry/table_catalog_entry.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_aggregate_expression.hpp>
#include <duckdb/planner/expression/bound_case_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/logical_operator_visitor.hpp>
#include <duckdb/planner/operator/logical_aggregate.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <duckdb/planner/planner.hpp>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace duckdb;

namespace {

/// How the joins of a test query are ordered.
enum class join_order {
  OPTIMIZED,   ///< By DuckDB's join order optimizer
  AS_WRITTEN,  ///< As the query writes them, to pin the shape the rule sees
};

/// What a test does to the plan before `reuse_subquery_aggregates`.
struct plan_options {
  join_order order   = join_order::OPTIMIZED;
  bool convert_marks = true;  ///< Run `convert_mark_joins` first, as the optimizer hook does
  /// Append a copy of the outer aggregate's first expression. DuckDB deduplicates identical
  /// aggregates, so SQL cannot give two outer SUMs of the same column.
  bool duplicate_outer_sum = false;
  /// Run `push_partial_aggregates_below_joins` after the rewrite, as the optimizer hook does
  bool push_partial_aggregates = false;
};

/// A plan before and after the rewrite.
struct rewrite_outcome {
  std::string before;      ///< The plan just before the call, as text
  std::string after;       ///< The plan after the call, as text
  std::size_t reused = 0;  ///< What the rewrite returned
  std::size_t pushed = 0;  ///< The aggregates `push_partial_aggregates_below_joins` pushed
  unique_ptr<LogicalOperator> plan;                    ///< The rewritten plan, copied and resolved
  std::vector<std::string> outer_functions_before;     ///< Of the first aggregate in pre-order
  std::vector<std::string> subquery_functions_before;  ///< Of the second aggregate in pre-order
  /// The operators with a non-empty projection map between the root and the second aggregate
  std::size_t projection_maps_before = 0;
  std::vector<LogicalType> outer_types_before;
  std::vector<LogicalType> root_types_before;  ///< What the plan returns

  [[nodiscard]] bool unchanged() const { return reused == 0 && before == after; }
};

/// The name of the table @p get reads: its catalog table, or the Parquet file's stem.
std::string table_of(LogicalGet const& get)
{
  if (auto const table = get.GetTable()) { return table->name.GetIdentifierName(); }
  if (get.parameters.empty()) { return "?"; }
  return std::filesystem::path(get.parameters[0].ToString()).stem().string();
}

std::size_t scans_of(LogicalOperator& op, std::string const& table)
{
  std::size_t n =
    op.type == LogicalOperatorType::LOGICAL_GET && table_of(op.Cast<LogicalGet>()) == table ? 1 : 0;
  for (auto& child : op.children) {
    n += scans_of(*child, table);
  }
  return n;
}

std::size_t joins_of(LogicalOperator& op, JoinType type)
{
  std::size_t n = op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
                      op.Cast<LogicalComparisonJoin>().join_type == type
                    ? 1
                    : 0;
  for (auto& child : op.children) {
    n += joins_of(*child, type);
  }
  return n;
}

/// Every aggregate, in pre-order: the outer query's first.
void collect_aggregates(LogicalOperator& op, std::vector<LogicalAggregate*>& out)
{
  if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
    out.push_back(&op.Cast<LogicalAggregate>());
  }
  for (auto& child : op.children) {
    collect_aggregates(*child, out);
  }
}

/// The first aggregate in pre-order: the outer query's.
LogicalAggregate* outer_aggregate(LogicalOperator& op)
{
  if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
    return &op.Cast<LogicalAggregate>();
  }
  for (auto& child : op.children) {
    if (auto* found = outer_aggregate(*child)) { return found; }
  }
  return nullptr;
}

/// The operators with a non-empty projection map on the path from @p op down to @p target, or
/// nullopt when @p target is not below @p op.
std::optional<std::size_t> projection_maps_above(LogicalOperator& op, LogicalOperator const& target)
{
  if (&op == &target) { return 0; }
  for (idx_t child = 0; child < op.children.size(); ++child) {
    if (auto const below = projection_maps_above(*op.children[child], target)) {
      auto const map = LogicalOperatorVisitor::GetProjectionMap(op, child);
      return *below + (map && !map->empty() ? 1 : 0);
    }
  }
  return std::nullopt;
}

std::vector<std::string> function_names(LogicalAggregate const& aggregate)
{
  std::vector<std::string> names;
  for (auto const& expression : aggregate.expressions) {
    names.push_back(
      expression->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE
        ? std::string(expression->Cast<BoundAggregateExpression>().Function().GetName())
        : "?");
  }
  return names;
}

/// TPC-H Q18 with its tables, aggregates and predicates as parameters. The defaults give Q18 with
/// its HAVING threshold scaled to the fixture.
struct q18_query {
  std::string outer_aggregates  = "sum(l_quantity)";
  std::string customer          = "customer";
  std::string orders            = "orders";
  std::string outer_lineitem    = "lineitem";
  std::string subquery_lineitem = "lineitem";
  std::string subquery_key      = "l_orderkey";
  std::string subquery_where    = "";
  std::string subquery_groups   = "l_orderkey";
  std::string having            = "having sum(l_quantity) > 150";
  std::string membership        = "o_orderkey in";
  std::string outer_where       = "";
  std::string join              = "o_orderkey = l_orderkey";
  std::string groups            = "c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice";

  [[nodiscard]] std::string sql() const
  {
    return "select " + groups + ", " + outer_aggregates + " from " + customer + ", " + orders +
           ", " + outer_lineitem + " where " + membership + " (select " + subquery_key + " from " +
           subquery_lineitem + " " + subquery_where + " group by " + subquery_groups + " " +
           having + ") and c_custkey = o_custkey and " + join + outer_where + " group by " +
           groups + " order by o_totalprice desc, o_orderdate limit 100";
  }
};

struct subquery_aggregate_reuse_fixture {
  subquery_aggregate_reuse_fixture()
  {
    auto cfg = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" / "data" /
               "minimal.yaml";
    db  = sirius::test::open_sirius_db(dir.file("subquery_aggregate_reuse.db").c_str(), cfg);
    con = std::make_unique<Connection>(*db);
    auto const lineitem =
      "SELECT (i % 500)::BIGINT AS l_orderkey, (i % 37)::BIGINT AS l_partkey, (i % 11)::BIGINT AS "
      "l_suppkey, (i % 7)::INTEGER AS l_linenumber, ((i % 50) + 1)::DECIMAL(15, 2) AS l_quantity, "
      "(i * 1.5)::DECIMAL(15, 2) AS l_extendedprice, ((i % 9) / 100)::DECIMAL(15, 2) AS l_tax, "
      "DATE '1994-01-01' + (i % 700)::INTEGER AS l_shipdate FROM range(4000) t(i)";
    parquet_view("lineitem", lineitem);
    parquet_view("lineitem2", lineitem);
    // The same file with the key and another BIGINT column, or the two DECIMAL columns, swapped by
    // name: the same source, but not the same columns.
    run(
      "CREATE VIEW lineitem_keyswap AS SELECT l_partkey AS l_orderkey, l_orderkey AS l_partkey, "
      "l_quantity, l_extendedprice FROM read_parquet(" +
      dir.file_literal("lineitem.parquet") + ")");
    run(
      "CREATE VIEW lineitem_sumswap AS SELECT l_orderkey, l_extendedprice AS l_quantity, "
      "l_quantity AS l_extendedprice FROM read_parquet(" +
      dir.file_literal("lineitem.parquet") + ")");
    parquet_view("lineitem_int",
                 "SELECT (i % 500)::BIGINT AS l_orderkey, ((i % 50) + 1)::INTEGER AS l_quantity "
                 "FROM range(4000) t(i)");
    parquet_view("lineitem_null",
                 "SELECT CASE WHEN i % 13 = 5 THEN NULL ELSE (i % 500)::BIGINT END AS l_orderkey, "
                 "((i % 50) + 1)::DECIMAL(15, 2) AS l_quantity FROM range(4000) t(i)");
    parquet_view("lineitem_empty",
                 "SELECT l_orderkey, l_quantity FROM (" + std::string(lineitem) + ") WHERE false");
    parquet_view("orders",
                 "SELECT i::BIGINT AS o_orderkey, (i % 50)::BIGINT AS o_custkey, DATE '1995-01-01' "
                 "+ (i % 300)::INTEGER AS o_orderdate, (i * 3.25)::DECIMAL(15, 2) AS o_totalprice "
                 "FROM range(500) t(i)");
    parquet_view("orders_null",
                 "SELECT CASE WHEN i % 7 = 3 THEN NULL ELSE i::BIGINT END AS o_orderkey, (i % "
                 "50)::BIGINT AS o_custkey, DATE '1995-01-01' + (i % 300)::INTEGER AS o_orderdate, "
                 "(i * 3.25)::DECIMAL(15, 2) AS o_totalprice FROM range(500) t(i)");
    parquet_view("customer",
                 "SELECT i::BIGINT AS c_custkey, 'Customer#' || i AS c_name FROM range(50) t(i)");
    // So few orders that DuckDB builds the semi join on them, each of their keys three times. The
    // keys span lineitem's, so the join implies no filter on the outer lineitem alone.
    parquet_view(
      "orders_repeated",
      "SELECT ((i % 12) * 499 // 11)::BIGINT AS o_orderkey, (i % 50)::BIGINT AS o_custkey, DATE "
      "'1995-01-01' + (i % 300)::INTEGER AS o_orderdate, (i * 3.25)::DECIMAL(15, 2) AS "
      "o_totalprice FROM range(36) t(i)");
    parquet_view("part",
                 "SELECT i::BIGINT AS p_partkey, (i % 50)::INTEGER AS p_size FROM range(37) t(i)");
    // DOUBLE keys with -0.0, 0.0 and NaN.
    parquet_view("lineitem_double",
                 "SELECT CASE i % 5 WHEN 0 THEN -0.0::DOUBLE WHEN 1 THEN 0.0::DOUBLE WHEN 2 THEN "
                 "'nan'::DOUBLE ELSE (i % 40)::DOUBLE END AS l_orderkey, ((i * 7) % 50 + "
                 "1)::DECIMAL(15, 2) AS l_quantity FROM range(400) t(i)");
    parquet_view(
      "orders_double",
      "SELECT CASE i WHEN 0 THEN 0.0::DOUBLE WHEN 1 THEN -0.0::DOUBLE ELSE i::DOUBLE END "
      "AS o_orderkey, (i % 50)::BIGINT AS o_custkey FROM range(45) t(i)");
    parquet_view("nation",
                 "SELECT i::BIGINT AS n_nationkey, 'N' || i AS n_name FROM range(5) t(i)");
    // A native table has statistics, which make DuckDB pick `sum_no_overflow` for its SUMs.
    run("CREATE TABLE lineitem_native AS " + std::string(lineitem));
    run("CREATE TABLE orders_native AS FROM orders");
    run("CREATE TABLE customer_native AS FROM customer");
  }

  void run(std::string const& sql)
  {
    auto result = con->Query(sql);
    INFO(sql);
    REQUIRE_FALSE(result->HasError());
  }

  void parquet_view(std::string const& name, std::string const& select)
  {
    run("COPY (" + select + ") TO " + dir.file_literal(name + ".parquet") + " (FORMAT parquet)");
    run("CREATE VIEW " + name + " AS FROM read_parquet(" + dir.file_literal(name + ".parquet") +
        ")");
  }

  /// Parses, optimizes, copies (leaving `.types` empty as `copy_logical_plan` produces), and
  /// optionally runs `convert_mark_joins` inside a transaction before invoking
  /// `fn(context, binder, copy)`.
  template <typename Fn>
  void with_copied_plan(std::string const& sql, Fn&& fn, plan_options options = {})
  {
    auto& context                = *con->context;
    auto const original_disabled = DBConfig::GetConfig(context).options.disabled_optimizers;
    auto& disabled               = DBConfig::GetConfig(context).options.disabled_optimizers;
    disabled.insert(OptimizerType::IN_CLAUSE);
    disabled.insert(OptimizerType::COMPRESSED_MATERIALIZATION);
    disabled.insert(sirius::planner::unsupported_optimizers.begin(),
                    sirius::planner::unsupported_optimizers.end());
    if (options.order == join_order::AS_WRITTEN) {
      disabled.insert(OptimizerType::JOIN_ORDER);
      disabled.insert(OptimizerType::BUILD_SIDE_PROBE_SIDE);
    }

    con->Query("BEGIN TRANSACTION");
    try {
      Parser parser(context);
      parser.ParseQuery(sql);
      REQUIRE(!parser.statements.empty());
      Planner planner(context);
      planner.CreatePlan(std::move(parser.statements[0]));
      REQUIRE(planner.plan);
      Optimizer optimizer(*planner.binder, context);
      auto optimized = optimizer.Optimize(std::move(planner.plan));
      auto copy      = sirius::transparent::copy_logical_plan(*optimized, context);
      if (options.convert_marks) { sirius::planner::convert_mark_joins(context, copy); }
      fn(context, *planner.binder, copy);
    } catch (...) {
      con->Query("ROLLBACK");
      DBConfig::GetConfig(context).options.disabled_optimizers = original_disabled;
      throw;
    }
    con->Query("COMMIT");
    DBConfig::GetConfig(context).options.disabled_optimizers = original_disabled;
  }

  /// Optimize @p query with the optimizers Sirius disables turned off, copy the plan, convert MARK
  /// joins, rewrite it, copy the result again as plan validation does, and resolve it, all inside a
  /// transaction.
  rewrite_outcome rewrite(std::string const& query, plan_options options = {})
  {
    INFO(query);
    rewrite_outcome outcome;
    with_copied_plan(
      query,
      [&](ClientContext& context, Binder& binder, auto& plan) {
        plan->ResolveOperatorTypes();
        outcome.root_types_before =
          std::vector<LogicalType>(plan->types.begin(), plan->types.end());
        outcome.before = plan->ToString();
        std::vector<LogicalAggregate*> aggregates;
        collect_aggregates(*plan, aggregates);
        if (!aggregates.empty()) {
          if (options.duplicate_outer_sum) {
            REQUIRE(aggregates[0]->expressions.size() == 1);
            aggregates[0]->expressions.push_back(aggregates[0]->expressions[0]->Copy());
          }
          for (auto const& expression : aggregates[0]->expressions) {
            outcome.outer_types_before.push_back(expression->GetReturnType());
          }
          outcome.outer_functions_before = function_names(*aggregates[0]);
        }
        if (aggregates.size() > 1) {
          outcome.subquery_functions_before = function_names(*aggregates[1]);
          outcome.projection_maps_before = projection_maps_above(*plan, *aggregates[1]).value_or(0);
        }
        outcome.reused = sirius::planner::reuse_subquery_aggregates(context, binder, plan);
        outcome.after  = plan->ToString();
        if (options.push_partial_aggregates) {
          outcome.pushed =
            sirius::planner::push_partial_aggregates_below_joins(context, binder, plan).pushed;
        }

        // The rewritten plan serializes, and every binding it reads exists below it with its type.
        plan = sirius::transparent::copy_logical_plan(*plan, context);
        plan->ResolveOperatorTypes();
        ColumnBindingResolver verifier(true);
        verifier.VisitOperator(*plan);
        outcome.plan = std::move(plan);
      },
      options);
    return outcome;
  }

  /// Requires that the rewrite reused one subquery, leaving one scan of @p table and no semi join.
  void require_reused(rewrite_outcome const& outcome, std::string const& table = "lineitem")
  {
    INFO(outcome.before);
    REQUIRE(outcome.reused == 1);
    CHECK(scans_of(*outcome.plan, table) == 1);
    CHECK(joins_of(*outcome.plan, JoinType::SEMI) == 0);
    CHECK(joins_of(*outcome.plan, JoinType::RIGHT_SEMI) == 0);
    CHECK(std::vector<LogicalType>(outcome.plan->types.begin(), outcome.plan->types.end()) ==
          outcome.root_types_before);
  }

  void require_unchanged(rewrite_outcome const& outcome)
  {
    INFO(outcome.before);
    INFO(outcome.after);
    CHECK(outcome.reused == 0);
    CHECK(outcome.before == outcome.after);
  }

  sirius::test::scratch_dir dir{"subquery_aggregate_reuses"};
  std::unique_ptr<DuckDB> db;
  std::unique_ptr<Connection> con;
};

/// Orders with the lineitems of parts smaller than @p outer_size, kept by an IN subquery over the
/// lineitems of parts smaller than @p subquery_size. Written so that the IN join stays with orders.
std::string lineitem_with_parts(std::string const& outer_size, std::string const& subquery_size)
{
  auto const parts = [](std::string const& size) {
    return "lineitem, part where l_partkey = p_partkey and p_size < " + size;
  };
  return "select o_orderkey, sum(l_quantity) from (select * from orders where o_orderkey in "
         "(select "
         "l_orderkey from " +
         parts(subquery_size) +
         " group by l_orderkey having sum(l_quantity) > 50)) o, (select l_orderkey, l_quantity "
         "from " +
         parts(outer_size) + ") li where o_orderkey = l_orderkey group by o_orderkey";
}

}  // namespace

TEST_CASE_METHOD(
  subquery_aggregate_reuse_fixture,
  "subquery aggregate reuse: TPC-H Q18 sums the IN-subquery's sums and scans lineitem once",
  "[planner][subquery_aggregate_reuse]")
{
  auto const outcome = rewrite(sirius::test::read_tpch_query_file(18));
  require_reused(outcome);
  // The outer SUM reads the subquery's sum, carried up through the converted join.
  auto* outer = outer_aggregate(*outcome.plan);
  REQUIRE(outer);
  CHECK(outer->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: a native lineitem's sum_no_overflow is reused by a SUM "
                 "of the same type",
                 "[planner][subquery_aggregate_reuse]")
{
  // Statistics make DuckDB sum the subquery with `sum_no_overflow`; the outer SUM, over a join with
  // no maximum cardinality, keeps `sum`.
  auto const outcome = rewrite(
    q18_query{.outer_lineitem = "lineitem_native", .subquery_lineitem = "lineitem_native"}.sql());
  REQUIRE(outcome.subquery_functions_before == std::vector<std::string>{"sum_no_overflow"});
  require_reused(outcome, "lineitem_native");
  REQUIRE(outcome.outer_types_before.size() == 1);
  CHECK(outcome.outer_types_before[0] == LogicalType::DECIMAL(38, 2));
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: Q18 shapes the rule rewrites",
                 "[planner][subquery_aggregate_reuse]")
{
  SECTION("two reused sums")
  {
    require_reused(rewrite(q18_query{.outer_aggregates = "sum(l_quantity), sum(l_extendedprice)",
                                     .having           = "having sum(l_quantity) > 150 and "
                                                         "sum(l_extendedprice) > 0"}
                             .sql()));
  }
  SECTION("one subquery sum reused by two outer sums")
  {
    auto const outcome = rewrite(q18_query{}.sql(), {.duplicate_outer_sum = true});
    REQUIRE(outcome.outer_types_before.size() == 2);
    require_reused(outcome);
    // Both read the one carried subtotal.
    auto* outer = outer_aggregate(*outcome.plan);
    REQUIRE(outer);
    REQUIRE(outer->expressions.size() == 2);
    CHECK(outer->expressions[0]->Equals(*outer->expressions[1]));
  }
  SECTION("the same filter on both scans")
  {
    require_reused(rewrite(q18_query{.subquery_where = "where l_shipdate > DATE '1995-01-01'",
                                     .outer_where    = " and l_shipdate > DATE '1995-01-01'"}
                             .sql()));
  }
  SECTION("NULL keys on both sides")
  {
    require_reused(rewrite(q18_query{.orders            = "orders_null",
                                     .outer_lineitem    = "lineitem_null",
                                     .subquery_lineitem = "lineitem_null"}
                             .sql()),
                   "lineitem_null");
  }
  SECTION("a HAVING that keeps nothing")
  {
    require_reused(rewrite(q18_query{.having = "having sum(l_quantity) > 1000000"}.sql()));
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: lineitem on either side of the outer join",
                 "[planner][subquery_aggregate_reuse]")
{
  // Written order, with the IN subquery kept with orders: lineitem on the right of the outer join,
  // then on the left.
  auto const y =
    std::string("(select * from customer, orders where c_custkey = o_custkey and o_orderkey in ") +
    "(select l_orderkey from lineitem group by l_orderkey having sum(l_quantity) > 150)) y";
  auto const query = [](std::string const& from) {
    // Grouped by the customer only: DuckDB may group by either side's copy of the join key.
    return "select c_name, sum(l_quantity) from " + from +
           " where o_orderkey = l_orderkey group by c_name";
  };
  require_reused(rewrite(query(y + ", lineitem"), {.order = join_order::AS_WRITTEN}));
  require_reused(rewrite(query("lineitem, " + y), {.order = join_order::AS_WRITTEN}));
}

TEST_CASE_METHOD(
  subquery_aggregate_reuse_fixture,
  "subquery aggregate reuse: a RIGHT_SEMI join becomes an INNER join with its children in place",
  "[planner][subquery_aggregate_reuse]")
{
  // So few orders that DuckDB builds the semi join on them.
  auto const outcome = rewrite(q18_query{
    .outer_where = " and o_totalprice > 1600 and o_custkey < 3 and o_orderdate > DATE '1995-06-01'"}
                                 .sql());
  INFO(outcome.before);
  REQUIRE(outcome.before.find("RIGHT_SEMI") != std::string::npos);
  require_reused(outcome);
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse preserves evaluation before the outer join",
                 "[planner][subquery_aggregate_reuse]")
{
  run(
    "CREATE TABLE nullable_orders AS SELECT * FROM "
    "(VALUES (1::BIGINT, 10::INTEGER), (NULL, '-2147483648'::INTEGER)) AS t(o_orderkey, z)");
  run(
    "CREATE TABLE nullable_lineitem AS SELECT * FROM "
    "(VALUES (1::BIGINT, 10), (NULL, 90)) AS t(l_orderkey, l_quantity)");
  run("SET disabled_optimizers = 'join_filter_pushdown'");
  auto const query = [](std::string const& flag) {
    return "select flag, sum(l_quantity) from (select o_orderkey, " + flag +
           " as flag from nullable_orders semi join (select l_orderkey from nullable_lineitem "
           "group by l_orderkey having sum(l_quantity) > 0) q "
           "on o_orderkey is not distinct from q.l_orderkey) o "
           "join nullable_lineitem l on o_orderkey = l.l_orderkey group by flag";
  };
  plan_options const written{.order = join_order::AS_WRITTEN};
  require_reused(rewrite(query("z"), written), "nullable_lineitem");
  // The NULL row reaches ABS before the outer join can discard it.
  require_unchanged(rewrite(query("case when o_orderkey is null then abs(z) else z end"), written));
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse preserves errors in projections above the outer join",
                 "[planner][subquery_aggregate_reuse]")
{
  parquet_view("lineitem_overflow",
               "SELECT * FROM (VALUES (1::BIGINT, true, 7::INTEGER), "
               "(1, false, '-2147483648'::INTEGER), (2, false, 3)) t(k, take_v, v)");
  auto const* sql = R"SQL(
    SELECT sum(CASE WHEN l.take_v THEN abs(l.v) ELSE 0 END)
    FROM (SELECT o_orderkey FROM orders WHERE o_orderkey IN (
      SELECT k FROM lineitem_overflow GROUP BY k
      HAVING sum(CASE WHEN take_v THEN abs(v) ELSE 0 END) > 5
    )) o JOIN lineitem_overflow l ON o.o_orderkey = l.k
  )SQL";
  with_copied_plan(
    sql,
    [](ClientContext& ctx, Binder& binder, unique_ptr<LogicalOperator>& plan) {
      // With ABS still inside CASE, both aggregates skip the overflowing row and reuse fires.
      auto control = sirius::transparent::copy_logical_plan(*plan, ctx);
      REQUIRE(sirius::planner::reuse_subquery_aggregates(ctx, binder, control) == 1);

      auto* outer = outer_aggregate(*plan);
      REQUIRE(outer);
      auto& input = outer->children.at(0);
      REQUIRE(input->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
      auto& join = input->Cast<LogicalComparisonJoin>();
      REQUIRE(join.join_type == JoinType::INNER);
      REQUIRE(join.children.at(1)->type == LogicalOperatorType::LOGICAL_GET);
      CHECK(table_of(join.children[1]->Cast<LogicalGet>()) == "lineitem_overflow");

      // Hoist ABS out of CASE but keep it above the join, leaving L a bare scan.
      auto& sum = outer->expressions.at(0)->Cast<BoundAggregateExpression>();
      auto& check =
        sum.GetChildrenMutable().at(0)->Cast<BoundCaseExpression>().CaseChecksMutable().at(0);
      REQUIRE(check.then_expr->CanThrow());
      auto const table_index = binder.GenerateTableIndex();
      duckdb::vector<unique_ptr<Expression>> expressions;
      expressions.push_back(std::move(check.when_expr));
      expressions.push_back(std::move(check.then_expr));
      check.when_expr = make_uniq<BoundColumnRefExpression>(
        LogicalType::BOOLEAN, ColumnBinding(table_index, ProjectionIndex(0)));
      check.then_expr = make_uniq<BoundColumnRefExpression>(
        expressions[1]->GetReturnType(), ColumnBinding(table_index, ProjectionIndex(1)));
      auto projection = make_uniq<LogicalProjection>(table_index, std::move(expressions));
      projection->children.push_back(std::move(input));
      input = std::move(projection);

      plan->ResolveOperatorTypes();
      ColumnBindingResolver verifier(true);
      verifier.VisitOperator(*plan);
      auto const before = plan->ToString();
      INFO(before);
      CHECK(sirius::planner::reuse_subquery_aggregates(ctx, binder, plan) == 0);
      CHECK(plan->ToString() == before);
    },
    {.order = join_order::AS_WRITTEN});
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: Q18 shapes the rule leaves alone",
                 "[planner][subquery_aggregate_reuse]")
{
  SECTION("a subquery without a SUM (no HAVING)")
  {
    require_unchanged(rewrite(q18_query{.having = ""}.sql()));
  }
  SECTION("subquery groups that are not unique per key")
  {
    require_unchanged(rewrite(q18_query{.subquery_groups = "l_orderkey, l_linenumber"}.sql()));
  }
  SECTION("outer aggregates the subquery's partials do not combine into")
  {
    // Floating-point sums depend on the order of addition.
    for (auto const* aggregates : {"sum(DISTINCT l_quantity)",
                                   "sum(l_quantity) FILTER (WHERE l_tax > 0)",
                                   "sum(l_quantity::DOUBLE)",
                                   "avg(l_quantity::DOUBLE)",
                                   "sum(l_quantity::DECIMAL(19, 2))",
                                   "sum(l_quantity::HUGEINT)",
                                   "count(*) EXPORT_STATE",
                                   "sum(l_quantity), string_agg(l_orderkey::VARCHAR)"}) {
      INFO(aggregates);
      require_unchanged(rewrite(q18_query{.outer_aggregates = aggregates}.sql()));
    }
  }
  SECTION("an outer group on a lineitem column")
  {
    require_unchanged(rewrite(
      q18_query{.groups = "c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, l_linenumber"}
        .sql()));
  }
  SECTION("a filter on one scan only")
  {
    // An empty lineitem: statistics turn the join key into a filter on the outer scan only.
    require_unchanged(rewrite(
      q18_query{.outer_lineitem = "lineitem_empty", .subquery_lineitem = "lineitem_empty"}.sql()));
    require_unchanged(
      rewrite(q18_query{.outer_where = " and l_shipdate > DATE '1995-01-01'"}.sql()));
    require_unchanged(
      rewrite(q18_query{.subquery_where = "where l_shipdate > DATE '1995-01-01'"}.sql()));
  }
  SECTION("another file")
  {
    require_unchanged(rewrite(q18_query{.subquery_lineitem = "lineitem2"}.sql()));
  }
  SECTION("an outer SUM of a column the subquery does not sum")
  {
    require_unchanged(rewrite(q18_query{.having = "having sum(l_extendedprice) > 1000"}.sql()));
  }
  SECTION("an outer join on two conditions, or not on equality")
  {
    require_unchanged(
      rewrite(q18_query{.join = "o_orderkey = l_orderkey and o_custkey = l_suppkey"}.sql()));
    require_unchanged(rewrite(q18_query{.join = "o_orderkey < l_orderkey"}.sql()));
  }
  SECTION("NOT IN, and IN under OR")
  {
    require_unchanged(rewrite(q18_query{.membership = "o_orderkey not in"}.sql()));
    require_unchanged(
      rewrite(q18_query{.membership = "o_orderdate = DATE '1990-01-01' or o_orderkey in"}.sql()));
  }
  SECTION("a subquery grouped by a column other than the outer join's")
  {
    require_unchanged(
      rewrite(q18_query{.subquery_key = "l_partkey", .subquery_groups = "l_partkey"}.sql()));
  }
  SECTION("a LEFT join between the outer join and the semi join")
  {
    require_unchanged(rewrite(
      "select c_name, o_orderkey, sum(l_quantity) from (orders left join customer on c_custkey = "
      "o_custkey), lineitem where o_orderkey in (select l_orderkey from lineitem group by "
      "l_orderkey having sum(l_quantity) > 150) and o_orderkey = l_orderkey group by c_name, "
      "o_orderkey",
      {.order = join_order::AS_WRITTEN}));
  }
  SECTION("IN on an orders column other than the join's")
  {
    require_unchanged(rewrite(q18_query{.membership = "o_custkey in"}.sql()));
  }
  SECTION("a view that renames the key or the summed column over the same file")
  {
    require_unchanged(rewrite(q18_query{.outer_lineitem = "lineitem_keyswap"}.sql()));
    require_unchanged(rewrite(q18_query{.outer_lineitem = "lineitem_sumswap"}.sql()));
  }
  SECTION("a volatile outer group")
  {
    // `nextval` reads no lineitem column, yet differs per joined lineitem row.
    run("CREATE SEQUENCE subquery_aggregate_reuse_seq");
    require_unchanged(
      rewrite(q18_query{.groups = "c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, "
                                  "nextval('subquery_aggregate_reuse_seq')"}
                .sql()));
  }
  SECTION("filters whose floating-point constants differ only in the sign of zero")
  {
    // `Expression::Equals` treats -0.0 and +0.0 as equal; the division tells them apart. A native
    // table, since DuckDB pushes these expression filters into its scan but not a Parquet scan.
    require_unchanged(
      rewrite(q18_query{.outer_lineitem    = "lineitem_native",
                        .subquery_lineitem = "lineitem_native",
                        .subquery_where    = "where l_quantity::DOUBLE / -0.0::DOUBLE > 0",
                        .outer_where       = " and l_quantity::DOUBLE / 0.0::DOUBLE > 0"}
                .sql()));
  }
  SECTION("a sampled scan")
  {
    require_unchanged(rewrite(q18_query{.outer_lineitem = "lineitem tablesample 50%"}.sql()));
    require_unchanged(rewrite(q18_query{.subquery_lineitem = "lineitem tablesample 50%"}.sql()));
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: the outer and subquery inputs are the same relation "
                 "beyond a plain scan",
                 "[planner][subquery_aggregate_reuse]")
{
  SECTION("the same filter above both scans")
  {
    // DuckDB does not push an expression filter into a Parquet scan, so it stays a FILTER.
    require_reused(rewrite(q18_query{.subquery_where = "where l_quantity * 2 > 10",
                                     .outer_where    = " and l_quantity * 2 > 10"}
                             .sql()));
  }
  SECTION("the same join with part on both sides")
  {
    require_reused(rewrite(lineitem_with_parts("20", "20"), {.order = join_order::AS_WRITTEN}));
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: the outer and subquery inputs differ",
                 "[planner][subquery_aggregate_reuse]")
{
  SECTION("different filters above the scans")
  {
    require_unchanged(rewrite(q18_query{.subquery_where = "where l_quantity * 2 > 10",
                                        .outer_where    = " and l_quantity * 2 > 12"}
                                .sql()));
  }
  SECTION("joins with part under different filters")
  {
    require_unchanged(rewrite(lineitem_with_parts("20", "30"), {.order = join_order::AS_WRITTEN}));
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: a two-column key",
                 "[planner][subquery_aggregate_reuse]")
{
  auto const query = [](std::string const& subquery_groups) {
    return "select o_orderkey, sum(l_quantity) from orders, lineitem where (o_orderkey, o_custkey) "
           "in (select l_orderkey, l_suppkey from lineitem group by " +
           subquery_groups +
           " having sum(l_quantity) > 20) and o_orderkey = l_orderkey and o_custkey = l_suppkey "
           "group by o_orderkey";
  };
  require_reused(rewrite(query("l_orderkey, l_suppkey")));
  // Grouped by a third column too, the subquery's keys are not unique.
  require_unchanged(rewrite(query("l_orderkey, l_suppkey, l_linenumber")));
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: outer aggregates combined from the subquery's partials",
                 "[planner][subquery_aggregate_reuse]")
{
  SECTION("sums of INTEGER and BIGINT")
  {
    require_reused(
      rewrite(
        q18_query{.outer_lineitem = "lineitem_int", .subquery_lineitem = "lineitem_int"}.sql()),
      "lineitem_int");
    require_reused(
      rewrite(q18_query{.outer_aggregates = "sum(l_partkey)",
                        .having           = "having sum(l_quantity) > 150 and sum(l_partkey) > 0"}
                .sql()));
  }
  SECTION("COUNT and COUNT(*), projected above the outer aggregate")
  {
    auto const outcome =
      rewrite(q18_query{.outer_aggregates = "count(l_quantity), count(*), sum(l_quantity)"}.sql());
    require_reused(outcome);
    auto* outer = outer_aggregate(*outcome.plan);
    REQUIRE(outer);
    // DuckDB may fold COUNT of a column without NULLs into COUNT(*) and deduplicate them.
    CHECK(std::ranges::all_of(function_names(*outer),
                              [](std::string const& name) { return name == "sum"; }));
  }
  SECTION("COUNT(*) without groups")
  {
    require_reused(rewrite(
      "select count(*), sum(l_quantity) from orders, lineitem where o_orderkey in (select "
      "l_orderkey from lineitem group by l_orderkey having sum(l_quantity) > 150) and o_orderkey = "
      "l_orderkey"));
  }
  SECTION("MIN and MAX over cast inputs can be reused when the subquery already computes them")
  {
    auto query = q18_query{.outer_aggregates = "min(l_quantity::DOUBLE), max(l_quantity::DOUBLE)"};
    require_unchanged(rewrite(query.sql()));
    query.having =
      "having sum(l_quantity) > 150 and min(l_quantity::DOUBLE) > 0 and "
      "max(l_quantity::DOUBLE) > 0";
    require_reused(rewrite(query.sql()));
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse declines BIGINT AVG over groups of different sizes",
                 "[planner][subquery_aggregate_reuse]")
{
  run(
    "create table avg_values as select k, 7777777777777777777::bigint as v "
    "from range(1, 21) r(k), lateral range(k)");
  run("create table avg_keys as select k from range(1, 22) r(k)");
  // All 20 groups have the same average. Casting the combined sum to DOUBLE before dividing
  // would split that average into multiple distinct values.
  require_unchanged(
    rewrite("select distinct a from (select avg(l.v) a from avg_keys o join avg_values l using(k) "
            "where o.k in (select k from avg_values group by k having max(v) > 0) group by o.k)"));
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: partials the subquery lacks are appended to it",
                 "[planner][subquery_aggregate_reuse]")
{
  SECTION("a SUM of a column the subquery only takes the MAX of")
  {
    auto const outcome =
      rewrite(q18_query{.outer_aggregates = "sum(l_extendedprice)",
                        .having = "having sum(l_quantity) > 150 and max(l_extendedprice) > 0"}
                .sql());
    require_reused(outcome);
    std::vector<LogicalAggregate*> aggregates;
    collect_aggregates(*outcome.plan, aggregates);
    REQUIRE(aggregates.size() == 2);
    CHECK(function_names(*aggregates[1]) == std::vector<std::string>{"sum", "max", "sum"});
  }
  SECTION("a SUM of a non-throwing expression")
  {
    require_reused(rewrite(q18_query{
      .outer_aggregates = "sum(l_quantity), sum(case when l_quantity > 15 then l_quantity end)"}
                             .sql()));
  }
  SECTION("subquery SUMs with DISTINCT or FILTER")
  {
    require_reused(rewrite(q18_query{.having = "having sum(DISTINCT l_quantity) > 150"}.sql()));
    require_reused(rewrite(
      q18_query{.having = "having sum(l_quantity) FILTER (WHERE l_linenumber = 1) > 10"}.sql()));
  }
  SECTION("declines appending a fallible partial while reusing one the subquery already computes")
  {
    // `CAST(... AS INTEGER)` can throw on rows of T that HAVING or the outer join would discard,
    // so it must not be appended when S lacks it, whereas it can be reused when S already
    // evaluates the same partial across all of T.
    require_unchanged(
      rewrite(q18_query{.outer_aggregates = "min(CAST(l_quantity::VARCHAR AS INTEGER))"}.sql()));
    require_reused(
      rewrite(q18_query{.outer_aggregates = "min(CAST(l_quantity::VARCHAR AS INTEGER))",
                        .having           = "having sum(l_quantity) > 150 and "
                                            "min(CAST(l_quantity::VARCHAR AS INTEGER)) > 0"}
                .sql()));
  }
  SECTION("declines appending arithmetic that would overflow on a group discarded by HAVING")
  {
    run("create table overflow_values(k bigint, v hugeint)");
    run(
      "insert into overflow_values values (1, 5), (1, 6), "
      "(2, '90000000000000000000000000000000000000')");
    run("create table overflow_keys as select k from range(1, 3) r(k)");
    require_unchanged(
      rewrite("select min(l.v * 2::hugeint) from overflow_keys o join overflow_values l using(k) "
              "where o.k in (select k from overflow_values group by k having count(*) > 1 and "
              "max(v) > 0)"));
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: an outer group on the join key",
                 "[planner][subquery_aggregate_reuse]")
{
  auto const query =
    [](std::string const& orders, std::string const& lineitem, std::string const& group) {
      return "select " + group + ", sum(l_quantity) from " + orders + ", " + lineitem +
             " where o_orderkey in (select l_orderkey from " + lineitem +
             " group by l_orderkey having sum(l_quantity) > 100) and o_orderkey = l_orderkey group "
             "by " +
             group;
    };
  require_reused(rewrite(query("orders", "lineitem", "l_orderkey")));
  require_reused(rewrite(query("orders", "lineitem", "l_orderkey % 7")));
  // A DOUBLE key: -0.0 = 0.0, yet they are different groups.
  require_unchanged(rewrite(query("orders_double", "lineitem_double", "l_orderkey")));
  require_reused(rewrite(query("orders_double", "lineitem_double", "o_custkey")),
                 "lineitem_double");
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: operators between the outer aggregate and join",
                 "[planner][subquery_aggregate_reuse]")
{
  auto const kept_orders = std::string(
    "(select * from orders where o_orderkey in (select l_orderkey from lineitem group "
    "by l_orderkey having sum(l_quantity) > 150)) o");
  auto const with_customer = [&](std::string const& where) {
    return "select c_name, sum(l_quantity), count(*) from " + kept_orders +
           ", lineitem, customer where o_orderkey = l_orderkey and c_custkey = o_custkey" + where +
           " group by c_name";
  };
  SECTION("the outer join below another inner join")
  {
    require_reused(rewrite(with_customer(""), {.order = join_order::AS_WRITTEN}));
  }
  SECTION("a condition on the key and another table above the outer join")
  {
    require_reused(
      rewrite(with_customer(" and c_custkey + l_orderkey > 5"), {.order = join_order::AS_WRITTEN}));
  }
  SECTION("a projection between the outer aggregate and join")
  {
    require_reused(
      rewrite("select g, sum(q), count(*) from (select o_orderkey % 7 as g, l_quantity "
              "as q, l_orderkey + 1 as k from " +
                kept_orders + ", lineitem where o_orderkey = l_orderkey) group by g, k",
              {.order = join_order::AS_WRITTEN}));
  }
  SECTION("a cross product between the outer aggregate and join")
  {
    auto const outcome =
      rewrite("select o_orderkey, r.tag, sum(l_quantity), count(*) from (" + kept_orders +
                " join lineitem on o_orderkey = l_orderkey) cross join range(2) r(tag) "
                "group by o_orderkey, r.tag",
              {.order = join_order::AS_WRITTEN});
    INFO(outcome.before);
    REQUIRE(outcome.before.find("Cross Product") != std::string::npos);
    require_reused(outcome);
  }
  SECTION("other lineitem columns read above the outer join")
  {
    require_unchanged(rewrite(with_customer(" and c_custkey + l_linenumber > 5"),
                              {.order = join_order::AS_WRITTEN}));
    require_unchanged(rewrite(
      "select c_name, sum(l_quantity) from " + kept_orders +
        ", lineitem, customer where o_orderkey = l_orderkey and c_custkey = l_suppkey group by "
        "c_name",
      {.order = join_order::AS_WRITTEN}));
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: shapes DuckDB's join order gives",
                 "[planner][subquery_aggregate_reuse]")
{
  SECTION("a projection between the outer join and the IN join")
  {
    require_reused(rewrite(
      "select g, k, sum(q), count(*) from (select o_orderkey % 7 as g, l_quantity as q, l_orderkey "
      "+ 1 as k from (select * from orders where o_orderkey in (select l_orderkey from lineitem "
      "group by l_orderkey having sum(l_quantity) > 150)) o, lineitem where o_orderkey = "
      "l_orderkey) group by g, k"));
  }
  SECTION("the same join with part on both sides")
  {
    require_reused(rewrite(lineitem_with_parts("20", "20")));
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: a RIGHT_SEMI join over orders that repeat their keys",
                 "[planner][subquery_aggregate_reuse]")
{
  auto const outcome = rewrite(q18_query{.orders = "orders_repeated"}.sql());
  INFO(outcome.before);
  REQUIRE(outcome.before.find("RIGHT_SEMI") != std::string::npos);
  require_reused(outcome);
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: sum_no_overflow over native tables only",
                 "[planner][subquery_aggregate_reuse]")
{
  // Even with statistics on every table, DuckDB keeps `sum` for a SUM above a join, so only the
  // subquery's SUM is `sum_no_overflow`. The GPU runs this query in
  // test/cpp/integration/test_gpu_execution_subquery_aggregate_reuse.cpp.
  auto const outcome = rewrite(q18_query{.customer          = "customer_native",
                                         .orders            = "orders_native",
                                         .outer_lineitem    = "lineitem_native",
                                         .subquery_lineitem = "lineitem_native"}
                                 .sql());
  REQUIRE(outcome.outer_functions_before == std::vector<std::string>{"sum"});
  REQUIRE(outcome.subquery_functions_before == std::vector<std::string>{"sum_no_overflow"});
  require_reused(outcome, "lineitem_native");
  auto* outer = outer_aggregate(*outcome.plan);
  REQUIRE(outer);
  REQUIRE(outer->expressions.size() == 1);
  CHECK(outer->expressions[0]->GetReturnType() == outcome.outer_types_before[0]);
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: projection maps on the carry path are extended",
                 "[planner][subquery_aggregate_reuse]")
{
  // DuckDB's column lifetime analysis gives Q18's joins projection maps that drop the columns
  // nothing above reads; the carried partials must be added to them.
  auto const outcome = rewrite(q18_query{}.sql());
  INFO(outcome.before);
  REQUIRE(outcome.projection_maps_before > 0);
  require_reused(outcome);
  std::vector<LogicalAggregate*> aggregates;
  collect_aggregates(*outcome.plan, aggregates);
  REQUIRE(aggregates.size() == 2);
  CHECK(projection_maps_above(*outcome.plan, *aggregates[1]).value_or(0) > 0);
  // The outer aggregate still reads a DECIMAL sum, now of the carried partials.
  REQUIRE(outcome.outer_types_before.size() == 1);
  CHECK(aggregates[0]->expressions[0]->GetReturnType() == outcome.outer_types_before[0]);
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: partial-aggregate pushdown runs after it",
                 "[planner][subquery_aggregate_reuse]")
{
  SECTION("Q18 is reused before the pushdown sees it")
  {
    // The fixture checks every binding of the plan as the pushdown leaves it.
    require_reused(
      rewrite(sirius::test::read_tpch_query_file(18), {.push_partial_aggregates = true}));
  }
  SECTION("a sum of orders, which reuse leaves alone, is pushed below the join with customer")
  {
    auto const outcome = rewrite(
      "select c_custkey, c_name, sum(o_totalprice) from customer, orders where o_orderkey in "
      "(select l_orderkey from lineitem group by l_orderkey having sum(l_quantity) > 150) and "
      "c_custkey = o_custkey group by c_custkey, c_name",
      {.push_partial_aggregates = true});
    INFO(outcome.before);
    CHECK(outcome.reused == 0);
    CHECK(outcome.before == outcome.after);
    CHECK(outcome.pushed == 1);
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: converted semi join projects only the carried partials",
                 "[planner][subquery_aggregate_reuse]")
{
  auto find_lowest_join_above =
    [](auto const& self,
       LogicalOperator& op,
       LogicalOperator const& target) -> std::optional<std::pair<LogicalComparisonJoin*, idx_t>> {
    if (&op == &target) { return std::pair<LogicalComparisonJoin*, idx_t>{nullptr, 0}; }
    for (idx_t c = 0; c < op.children.size(); ++c) {
      auto found = self(self, *op.children[c], target);
      if (!found) { continue; }
      if (found->first) { return found; }
      if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return std::pair<LogicalComparisonJoin*, idx_t>{&op.Cast<LogicalComparisonJoin>(), c};
      }
      return found;
    }
    return std::nullopt;
  };

  for (auto const& [label, orders_table, expected_semi] :
       {std::tuple{"SEMI", "orders", "SEMI"},
        std::tuple{"RIGHT_SEMI", "orders_repeated", "RIGHT_SEMI"}}) {
    DYNAMIC_SECTION(label)
    {
      // The subquery child under the semi join outputs its join key plus the carried
      // `sum(l_quantity)`. Only that single carried partial should exit the converted INNER join.
      auto const outcome = rewrite(q18_query{.orders = orders_table,
                                             .having = "having sum(l_quantity) > 150 and "
                                                       "max(l_extendedprice) > 0"}
                                     .sql());
      INFO(outcome.before);
      REQUIRE(outcome.before.find(expected_semi) != std::string::npos);
      require_reused(outcome);

      std::vector<LogicalAggregate*> aggregates;
      collect_aggregates(*outcome.plan, aggregates);
      REQUIRE(aggregates.size() == 2);
      auto const converted =
        find_lowest_join_above(find_lowest_join_above, *outcome.plan, *aggregates[1]);
      REQUIRE((converted && converted->first != nullptr));
      auto const [join, subquery_child] = *converted;
      CHECK(join->join_type == JoinType::INNER);
      auto const map = LogicalOperatorVisitor::GetProjectionMap(*join, subquery_child);
      REQUIRE(map);
      CHECK(map->size() == 1);

      auto const subquery_bindings = join->children[subquery_child]->GetColumnBindings();
      REQUIRE(subquery_bindings.size() == 2);
      auto const join_bindings  = join->GetColumnBindings();
      std::size_t from_subquery = 0;
      for (auto const& b : subquery_bindings) {
        if (std::ranges::find(join_bindings, b) != join_bindings.end()) { ++from_subquery; }
      }
      CHECK(from_subquery == 1);

      // Even when the HAVING filter sits directly beneath the semi join with an empty projection
      // map (so the subquery key, HAVING-only `max(l_extendedprice)`, and carried
      // `sum(l_quantity)` all reach the semi join), `project_only_carried` still restricts the
      // converted INNER join to the 1 carried partial.
      auto const sql = q18_query{.orders = orders_table,
                                 .having =
                                   "having sum(l_quantity) > 150 and "
                                   "max(l_extendedprice) > 0"}
                         .sql();
      with_copied_plan(
        sql, [&](ClientContext& ctx, Binder& binder, unique_ptr<LogicalOperator>& plan) {
          std::vector<LogicalAggregate*> aggs;
          collect_aggregates(*plan, aggs);
          REQUIRE(aggs.size() == 2);
          auto const semi_before = find_lowest_join_above(find_lowest_join_above, *plan, *aggs[1]);
          REQUIRE((semi_before && semi_before->first != nullptr));
          auto const [semi_op, subq_idx] = *semi_before;
          // Bypass the single-column SELECT projection above HAVING so the HAVING filter (emitting
          // group key + 2 aggregates = 3 columns) feeds the semi join directly.
          auto& subq_root = semi_op->children[subq_idx];
          if (subq_root->type == LogicalOperatorType::LOGICAL_PROJECTION &&
              !subq_root->children.empty()) {
            auto const old_binding = subq_root->GetColumnBindings()[0];
            auto const agg_group   = ColumnBinding(aggs[1]->group_index, ProjectionIndex(0));
            for (auto& cond : semi_op->conditions) {
              for (auto* side : {&cond.LeftReference(), &cond.RightReference()}) {
                if ((*side)->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                    (*side)->Cast<BoundColumnRefExpression>().Binding() == old_binding) {
                  (*side)->Cast<BoundColumnRefExpression>().BindingMutable() = agg_group;
                }
              }
            }
            subq_root = std::move(subq_root->children[0]);
          }
          if (auto filter_map = LogicalOperatorVisitor::GetProjectionMap(*subq_root, 0)) {
            filter_map->clear();
          }
          REQUIRE(sirius::planner::reuse_subquery_aggregates(ctx, binder, plan) == 1);
          REQUIRE(semi_op->join_type == JoinType::INNER);
          auto const subq_out = semi_op->children[subq_idx]->GetColumnBindings();
          CHECK(subq_out.size() == 3);
          auto const join_map = LogicalOperatorVisitor::GetProjectionMap(*semi_op, subq_idx);
          REQUIRE(join_map);
          CHECK(join_map->size() == 1);
        });
    }
  }
}

TEST_CASE("sum_blocker distinguishes single-key and multi-key outer grouping for floating point",
          "[planner][subquery_aggregate_reuse]")
{
  using sirius::planner::sum_blocker;
  using sirius::planner::sum_grouping;

  for (auto const& exact : std::initializer_list<LogicalType>{LogicalType::TINYINT,
                                                              LogicalType::SMALLINT,
                                                              LogicalType::INTEGER,
                                                              LogicalType::BIGINT,
                                                              LogicalType::DECIMAL(9, 2),
                                                              LogicalType::DECIMAL(18, 4)}) {
    CHECK(sum_blocker(exact, sum_grouping::SINGLE_KEY_PER_GROUP) == nullptr);
    CHECK(sum_blocker(exact, sum_grouping::MULTIPLE_KEYS_PER_GROUP) == nullptr);
  }

  for (auto const& floating :
       std::initializer_list<LogicalType>{LogicalType::FLOAT, LogicalType::DOUBLE}) {
    CHECK(sum_blocker(floating, sum_grouping::SINGLE_KEY_PER_GROUP) == nullptr);
    CHECK(std::string_view(sum_blocker(floating, sum_grouping::MULTIPLE_KEYS_PER_GROUP)) ==
          "sum:floating");
  }

  for (auto const grouping :
       {sum_grouping::SINGLE_KEY_PER_GROUP, sum_grouping::MULTIPLE_KEYS_PER_GROUP}) {
    CHECK(std::string_view(sum_blocker(LogicalType::DECIMAL(19, 2), grouping)) == "sum:decimal128");
    CHECK(std::string_view(sum_blocker(LogicalType::HUGEINT, grouping)) == "sum:hugeint");
    CHECK(std::string_view(sum_blocker(LogicalType::VARCHAR, grouping)) == "sum:other");
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: intersects optional scan filters onto T",
                 "[planner][subquery_aggregate_reuse]")
{
  // Native DuckDB table so DuckDB creates sparse-OR optional scan filters on `l_quantity`.
  auto const query = q18_query{.outer_lineitem    = "lineitem_native",
                               .subquery_lineitem = "lineitem_native",
                               .subquery_where    = "where (l_quantity = 10 or l_quantity = 50)",
                               .having            = "having sum(l_quantity) > 10",
                               .outer_where       = " and (l_quantity = 10 or l_quantity = 50)"}
                       .sql();

  SECTION("preserves identical static optional filters shared by T and L")
  {
    auto const outcome = rewrite(query);
    INFO(outcome.before);
    INFO(outcome.after);
    REQUIRE(outcome.before.find("optional: ((l_quantity") != std::string::npos);
    require_reused(outcome, "lineitem_native");
    CHECK(outcome.after.find("optional: ((l_quantity") != std::string::npos);
  }

  SECTION("strips an asymmetric optional filter on T when L lacks it")
  {
    with_copied_plan(query, [&](ClientContext& ctx, Binder& binder, auto& plan) {
      // Locate L's lineitem_native scan (not beneath the subquery aggregate S) and strip its
      // optional table_filters so T carries an optional filter that L does not. Note that the
      // mandatory LogicalFilter `(l_quantity = 10 OR l_quantity = 50)` remains above both scans.
      std::vector<LogicalAggregate*> aggregates;
      collect_aggregates(*plan, aggregates);
      REQUIRE(aggregates.size() == 2);
      auto const* subquery_agg = aggregates[1];
      auto find_gets           = [](auto const& self,
                          LogicalOperator& op,
                          LogicalOperator const* skip,
                          std::vector<LogicalGet*>& out) -> void {
        if (&op == skip) { return; }
        if (op.type == LogicalOperatorType::LOGICAL_GET) {
          auto& get = op.Cast<LogicalGet>();
          if (get.GetTable() && get.GetTable()->name == "lineitem_native") { out.push_back(&get); }
        }
        for (auto& child : op.children) {
          self(self, *child, skip, out);
        }
      };
      std::vector<LogicalGet*> l_gets;
      find_gets(find_gets, *plan, subquery_agg, l_gets);
      REQUIRE(l_gets.size() == 1);
      l_gets[0]->table_filters = duckdb::TableFilterSet{};

      plan->ResolveOperatorTypes();
      auto const before = plan->ToString();
      INFO(before);
      REQUIRE(before.find("optional: ((l_quantity") != std::string::npos);

      CHECK(sirius::planner::reuse_subquery_aggregates(ctx, binder, plan) == 1);
      auto const after = plan->ToString();
      INFO(after);
      CHECK(after.find("optional: ((l_quantity") == std::string::npos);
    });
  }
}

TEST_CASE_METHOD(subquery_aggregate_reuse_fixture,
                 "subquery aggregate reuse: maintains operator types on rewrite without mutating "
                 "declined plans",
                 "[planner][subquery_aggregate_reuse]")
{
  auto count_non_empty_types = [](auto const& self, LogicalOperator const& op) -> std::size_t {
    std::size_t n = op.types.empty() ? 0 : 1;
    for (auto const& child : op.children) {
      n += self(self, *child);
    }
    return n;
  };
  auto snapshot_types = [](auto const& self,
                           LogicalOperator const& op,
                           std::vector<std::vector<LogicalType>>& out) -> void {
    out.emplace_back(op.types.begin(), op.types.end());
    for (auto const& child : op.children) {
      self(self, *child, out);
    }
  };
  auto check_all_types_match_resolved = [&](LogicalOperator& subtree_root) {
    auto check_non_empty = [](auto const& self, LogicalOperator& op) -> void {
      CHECK_FALSE(op.types.empty());
      CHECK(op.types.size() == op.GetColumnBindings().size());
      for (auto& child : op.children) {
        self(self, *child);
      }
    };
    check_non_empty(check_non_empty, subtree_root);
    std::vector<std::vector<LogicalType>> before_resolve;
    snapshot_types(snapshot_types, subtree_root, before_resolve);
    subtree_root.ResolveOperatorTypes();
    std::vector<std::vector<LogicalType>> after_resolve;
    snapshot_types(snapshot_types, subtree_root, after_resolve);
    CHECK(before_resolve == after_resolve);
  };

  SECTION("declining leaves empty types from copy_logical_plan untouched")
  {
    auto const declined_sql =
      q18_query{.outer_aggregates = "min(l_extendedprice)", .outer_where = " and l_tax > 0"}.sql();
    with_copied_plan(declined_sql, [&](ClientContext& ctx, Binder& binder, auto& copy) {
      REQUIRE(count_non_empty_types(count_non_empty_types, *copy) == 0);
      CHECK(sirius::planner::reuse_subquery_aggregates(ctx, binder, copy) == 0);
      CHECK(count_non_empty_types(count_non_empty_types, *copy) == 0);
    });
  }

  SECTION("rewriting populates types on unresolved copied plans and refreshes resolved plans")
  {
    auto const rewritten_sql = q18_query{.outer_aggregates = "count(*), sum(l_quantity)"}.sql();

    with_copied_plan(rewritten_sql, [&](ClientContext& ctx, Binder& binder, auto& copy) {
      REQUIRE(count_non_empty_types(count_non_empty_types, *copy) == 0);
      REQUIRE(sirius::planner::reuse_subquery_aggregates(ctx, binder, copy) == 1);
      // Plan shape is TopN -> SELECT Projection -> inserted top projection (above outer
      // aggregate); check the rewritten subtree from the inserted top projection downward.
      REQUIRE_FALSE(copy->children.empty());
      REQUIRE_FALSE(copy->children[0]->children.empty());
      check_all_types_match_resolved(*copy->children[0]->children[0]);
    });

    with_copied_plan(rewritten_sql, [&](ClientContext& ctx, Binder& binder, auto& copy) {
      copy->ResolveOperatorTypes();
      REQUIRE(sirius::planner::reuse_subquery_aggregates(ctx, binder, copy) == 1);
      check_all_types_match_resolved(*copy);
    });
  }
}
