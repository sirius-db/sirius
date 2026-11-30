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

#include "op/sirius_physical_operator.hpp"
#include "planner/equal_join_sharing.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/operator/logical_cteref.hpp>
#include <duckdb/planner/operator/logical_materialized_cte.hpp>
#include <duckdb/planner/planner.hpp>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace duckdb;
using T = sirius::op::SiriusPhysicalOperatorType;

namespace {

/// What `share_equal_joins` did to one query's optimized plan.
struct sharing_result {
  std::size_t removed = 0;
  std::string before;  ///< The plan before the rule, as `LogicalOperator::ToString` prints it
  std::string after;   ///< The plan after it
  std::size_t scans           = 0;
  std::size_t shared_ctes     = 0;  ///< Materialized CTEs the rule added
  std::size_t cte_reads       = 0;  ///< Reads of those CTEs
  std::size_t projected_reads = 0;  ///< Reads of those CTEs under a projection the rule added
  idx_t lowest_new_index      = DConstants::INVALID_INDEX;  ///< Over the CTEs, reads, projections
};

bool is_shared_cte(LogicalOperator const& op)
{
  return op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
         op.Cast<LogicalMaterializedCTE>().ctename.GetIdentifierName().starts_with(
           "__sirius_shared_join_");
}

/// Count, in @p op and below, what @p result records. @p shared holds the indexes of the shared
/// CTEs, which enclose their reads.
void inspect(LogicalOperator const& op, std::vector<idx_t>& shared, sharing_result& result)
{
  auto const is_shared_read = [&](LogicalOperator const& node) {
    if (node.type != LogicalOperatorType::LOGICAL_CTE_REF) { return false; }
    auto const cte = node.Cast<LogicalCTERef>().cte_index.index;
    return std::ranges::find(shared, cte) != shared.end();
  };
  auto const lowest = [&](idx_t index) {
    result.lowest_new_index = std::min(result.lowest_new_index, index);
  };
  if (op.type == LogicalOperatorType::LOGICAL_GET) { ++result.scans; }
  if (is_shared_cte(op)) {
    ++result.shared_ctes;
    auto const index = op.Cast<LogicalMaterializedCTE>().table_index.index;
    lowest(index);
    shared.push_back(index);
  }
  if (is_shared_read(op)) {
    ++result.cte_reads;
    lowest(op.Cast<LogicalCTERef>().table_index.index);
  }
  // The rule's projections are newer than its CTE; a projection the plan had above the kept
  // region now reads the CTE too, but its index is older.
  if (op.type == LogicalOperatorType::LOGICAL_PROJECTION && is_shared_read(*op.children[0]) &&
      std::ranges::any_of(shared, [&](idx_t cte) { return op.GetTableIndex()[0].index > cte; })) {
    ++result.projected_reads;
    lowest(op.GetTableIndex()[0].index);
  }
  for (auto const& child : op.children) {
    inspect(*child, shared, result);
  }
}

/// Plan and optimize @p query, then run its statement-level work inside a transaction: @p body gets
/// the context and the unresolved, optimized plan.
template <class Body>
void with_optimized_plan(Connection& con, std::string const& query, Body&& body)
{
  auto& context                = *con.context;
  auto& config                 = DBConfig::GetConfig(context).options;
  auto const original_disabled = config.disabled_optimizers;
  config.disabled_optimizers.insert(OptimizerType::IN_CLAUSE);
  config.disabled_optimizers.insert(OptimizerType::COMPRESSED_MATERIALIZATION);
  con.Query("BEGIN TRANSACTION");
  try {
    Parser parser(context);
    parser.ParseQuery(query);
    REQUIRE(!parser.statements.empty());
    Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);
    Optimizer optimizer(*planner.binder, context);
    auto plan = optimizer.Optimize(std::move(planner.plan));
    body(context, plan);
  } catch (...) {
    con.Query("ROLLBACK");
    config.disabled_optimizers = original_disabled;
    throw;
  }
  con.Query("COMMIT");
  config.disabled_optimizers = original_disabled;
}

/// TPC-H q11's tables, as Parquet views (over native tables DuckDB's common-subplan optimizer
/// already shares the joins). `partsupp_copy` reads a second file with the same rows, and the
/// `native_` tables hold the same rows natively.
struct equal_join_fixture {
  equal_join_fixture()
  {
    auto cfg = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" / "data" /
               "minimal.yaml";
    db  = sirius::test::open_sirius_db(dir.file("equal_join_sharing.db").c_str(), cfg);
    con = std::make_unique<Connection>(*db);
    for (auto const& sql : std::vector<std::string>{
           "CREATE TABLE native_partsupp (ps_partkey BIGINT, ps_suppkey BIGINT, "
           "ps_availqty INTEGER, ps_supplycost DECIMAL(15, 2))",
           "INSERT INTO native_partsupp SELECT p, (p + s * 10) % 40 + 1, (p * 7 + s) % 100 + 1, "
           "((p * 31 + s * 17) % 997) / 10 FROM range(1, 201) t(p), range(4) u(s)",
           "CREATE TABLE native_supplier (s_suppkey BIGINT, s_nationkey INTEGER, "
           "s_acctbal DECIMAL(15, 2))",
           "INSERT INTO native_supplier SELECT range, range % 25, range * 3.25 FROM range(1, 41)",
           "CREATE TABLE native_nation (n_nationkey INTEGER, n_name VARCHAR, n_regionkey INTEGER)",
           "INSERT INTO native_nation SELECT range, 'N' || range, range % 5 FROM range(25)",
           "CREATE TABLE native_region (r_regionkey INTEGER, r_name VARCHAR)",
           "INSERT INTO native_region SELECT range, 'R' || range FROM range(5)",
           "COPY native_partsupp TO " + dir.file_literal("partsupp.parquet") + " (FORMAT parquet)",
           "COPY native_partsupp TO " + dir.file_literal("partsupp_copy.parquet") +
             " (FORMAT parquet)",
           "COPY native_supplier TO " + dir.file_literal("supplier.parquet") + " (FORMAT parquet)",
           "COPY native_nation TO " + dir.file_literal("nation.parquet") + " (FORMAT parquet)",
           "COPY native_region TO " + dir.file_literal("region.parquet") + " (FORMAT parquet)",
           "CREATE VIEW partsupp AS SELECT * FROM read_parquet(" +
             dir.file_literal("partsupp.parquet") + ")",
           "CREATE VIEW partsupp_copy AS SELECT * FROM read_parquet(" +
             dir.file_literal("partsupp_copy.parquet") + ")",
           "CREATE VIEW supplier AS SELECT * FROM read_parquet(" +
             dir.file_literal("supplier.parquet") + ")",
           "CREATE VIEW nation AS SELECT * FROM read_parquet(" +
             dir.file_literal("nation.parquet") + ")",
           "CREATE VIEW region AS SELECT * FROM read_parquet(" +
             dir.file_literal("region.parquet") + ")"}) {
      INFO(sql);
      auto result = con->Query(sql);
      REQUIRE_FALSE(result->HasError());
    }
  }

  /// Apply the rule to @p query's optimized plan with the table-index floor @p floor, and check
  /// that the result still resolves.
  sharing_result share(std::string const& query, idx_t floor = 0)
  {
    INFO(query);
    sharing_result result;
    with_optimized_plan(*con, query, [&](ClientContext& context, auto& plan) {
      result.before  = plan->ToString();
      result.removed = sirius::planner::share_equal_joins(context, plan, floor);
      result.after   = plan->ToString();
      std::vector<idx_t> shared;
      inspect(*plan, shared, result);
      plan->ResolveOperatorTypes();
      ColumnBindingResolver verifier(true);
      verifier.VisitOperator(*plan);
      ColumnBindingResolver resolver;
      resolver.VisitOperator(*plan);
    });
    return result;
  }

  /// The rule left @p query's plan exactly as it was.
  void check_declined(std::string const& query)
  {
    auto const result = share(query);
    INFO(query);
    CHECK(result.removed == 0);
    CHECK(result.after == result.before);
  }

  sirius::test::scratch_dir dir{"equal_join_sharing"};
  std::unique_ptr<DuckDB> db;
  std::unique_ptr<Connection> con;
};

std::string const q11_where =
  "ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'N7'";

/// TPC-H q11's shape: a `GROUP BY` over one join, filtered by a total over another.
std::string q11_shape(std::string const& sub_from   = "partsupp, supplier, nation",
                      std::string const& sub_where  = q11_where,
                      std::string const& sub_value  = "sum(ps_supplycost * ps_availqty) * 0.0001",
                      std::string const& main_value = "sum(ps_supplycost * ps_availqty)",
                      std::string const& main_from  = "partsupp, supplier, nation")
{
  return "SELECT ps_partkey, " + main_value + " AS value FROM " + main_from + " WHERE " +
         q11_where + " GROUP BY ps_partkey HAVING " + main_value + " > (SELECT " + sub_value +
         " FROM " + sub_from + " WHERE " + sub_where + ") ORDER BY value DESC";
}

}  // namespace

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing computes TPC-H q11's join once",
                 "[planner][equal_join_sharing]")
{
  auto const result = share(q11_shape());
  CHECK(result.removed == 1);
  CHECK(result.shared_ctes == 1);
  CHECK(result.cte_reads == 2);
  // The subquery's side reads a subset of the columns, rebuilt by a projection.
  CHECK(result.projected_reads == 1);
  CHECK(result.scans == 3);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing gives the GPU plan one scan per table of q11",
                 "[planner][equal_join_sharing]")
{
  with_optimized_plan(*con, q11_shape(), [](ClientContext& context, auto& plan) {
    // The optimizer hook shares the joins before `create_plan`.
    REQUIRE(sirius::planner::share_equal_joins(context, plan, 0) == 1);
    sirius::planner::sirius_physical_plan_generator generator(context);
    auto physical = generator.create_plan(std::move(plan));
    REQUIRE(physical);
    auto const count = [](auto const& self,
                          sirius::op::sirius_physical_operator const* node,
                          T type) -> std::size_t {
      if (!node) { return 0; }
      std::size_t found = node->type == type ? 1 : 0;
      for (auto const& child : node->children) {
        found += self(self, child.get(), type);
      }
      return found;
    };
    CHECK(count(count, physical.get(), T::GPU_SCAN) == 3);
    CHECK(count(count, physical.get(), T::CTE) == 1);
    CHECK(count(count, physical.get(), T::CTE_SCAN) == 2);
  });
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing matches equalities however they are written",
                 "[planner][equal_join_sharing]")
{
  // `s_nationkey = n_nationkey` stated through `ps_suppkey`'s class on one side only: the classes
  // {ps_suppkey, s_suppkey} and {s_nationkey, n_nationkey} are the same on both.
  CHECK(share(q11_shape("partsupp, supplier, nation",
                        "n_name = 'N7' AND n_nationkey = s_nationkey AND s_suppkey = ps_suppkey"))
          .removed == 1);
  // Three equal columns joined by different pairs of equalities.
  auto const three = [](std::string const& equalities) {
    return "SELECT a.ps_partkey FROM partsupp a, partsupp_copy b, supplier WHERE " + equalities +
           " UNION ALL SELECT a.ps_partkey FROM partsupp a, partsupp_copy b, supplier WHERE "
           "a.ps_suppkey = b.ps_suppkey AND b.ps_suppkey = s_suppkey";
  };
  CHECK(share(three("a.ps_suppkey = s_suppkey AND b.ps_suppkey = a.ps_suppkey")).removed == 1);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing keeps the positions of columns read above the removed join",
                 "[planner][equal_join_sharing]")
{
  // Each side is cut off from the other by its LIMIT, and the second reads fewer columns in
  // another order. The verifying resolver in `share` checks every reference above them.
  auto const result = share(
    "SELECT x.ps_partkey, x.ps_availqty, x.ps_supplycost, y.ps_supplycost FROM "
    "(SELECT ps_partkey, ps_availqty, ps_supplycost FROM partsupp, supplier, nation WHERE " +
    q11_where +
    " LIMIT 100000) x, (SELECT ps_supplycost, ps_partkey FROM partsupp, supplier, nation "
    "WHERE " +
    q11_where + " LIMIT 100000) y WHERE x.ps_partkey = y.ps_partkey");
  CHECK(result.removed == 1);
  CHECK(result.projected_reads == 1);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing matches a column compared with itself on both sides",
                 "[planner][equal_join_sharing]")
{
  auto const side = "SELECT ps_partkey, s_acctbal FROM partsupp, supplier, nation WHERE " +
                    q11_where + " AND s_acctbal = s_acctbal";
  CHECK(share(side + " UNION ALL " + side).removed == 1);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing applies under a UNION ALL",
                 "[planner][equal_join_sharing]")
{
  auto const side =
    "SELECT ps_partkey, ps_availqty FROM partsupp, supplier, nation WHERE " + q11_where;
  CHECK(share(side + " UNION ALL " + side).removed == 1);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing keeps the second child's join when it outputs more columns",
                 "[planner][equal_join_sharing]")
{
  auto const result =
    share("SELECT max(ps_supplycost) FROM partsupp, supplier, nation WHERE " + q11_where +
          " HAVING max(ps_supplycost) > (SELECT sum(ps_supplycost * ps_availqty) * 0.0001 FROM "
          "partsupp, supplier, nation WHERE " +
          q11_where + ")");
  CHECK(result.removed == 1);
  CHECK(result.projected_reads == 1);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing takes new table indexes from at least the reserved floor",
                 "[planner][equal_join_sharing]")
{
  constexpr idx_t floor = 100000;
  auto const result     = share(q11_shape(), floor);
  REQUIRE(result.removed == 1);
  CHECK(result.lowest_new_index >= floor);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing leaves joins that differ alone",
                 "[planner][equal_join_sharing]")
{
  SECTION("another constant")
  {
    check_declined(q11_shape("partsupp, supplier, nation",
                             "ps_suppkey = s_suppkey AND s_nationkey = "
                             "n_nationkey AND n_name = 'N8'"));
  }
  SECTION("an extra join on one side")
  {
    check_declined(q11_shape("partsupp, supplier, nation, region",
                             q11_where + " AND n_regionkey = r_regionkey AND r_name = 'R2'"));
  }
  SECTION("another equality")
  {
    check_declined(
      q11_shape("partsupp, supplier, nation",
                "ps_suppkey = s_suppkey AND s_nationkey = n_regionkey AND n_name = 'N7'"));
  }
  SECTION("an outer join on one side")
  {
    check_declined(
      q11_shape("partsupp JOIN supplier ON ps_suppkey = s_suppkey LEFT JOIN nation "
                "ON s_nationkey = n_nationkey AND n_name = 'N7'",
                "TRUE"));
  }
  SECTION("another source with the same rows")
  {
    check_declined(q11_shape("partsupp_copy, supplier, nation"));
  }
  SECTION("a table read twice on each side")
  {
    auto const twice =
      "SELECT a.ps_partkey FROM partsupp a, partsupp b, supplier WHERE "
      "a.ps_partkey = b.ps_partkey AND a.ps_suppkey = s_suppkey";
    check_declined(std::string(twice) + " UNION ALL " + twice);
  }
  SECTION("a single scan on each side")
  {
    check_declined(
      "SELECT ps_partkey, sum(ps_supplycost) AS value FROM partsupp GROUP BY ps_partkey HAVING "
      "sum(ps_supplycost) > (SELECT sum(ps_supplycost) * 0.0001 FROM partsupp)");
  }
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing leaves joins whose rows it cannot compare alone",
                 "[planner][equal_join_sharing]")
{
  SECTION("neither side outputs every column of the other")
  {
    check_declined(q11_shape(
      "partsupp, supplier, nation", q11_where, "sum(s_acctbal) * 0.0001", "sum(ps_supplycost)"));
  }
  SECTION("a column compared with itself on one side only")
  {
    // `x = x` rejects the rows where `x` is NULL. It is no link between two columns, so it must
    // not vanish from the comparison as an equality class of one column would.
    auto const side = [](std::string const& extra) {
      return "SELECT ps_partkey, s_acctbal FROM partsupp, supplier, nation WHERE " + q11_where +
             extra;
    };
    check_declined(side(" AND s_acctbal = s_acctbal") + " UNION ALL " + side(""));
    check_declined(side("") + " UNION ALL " + side(" AND s_acctbal = s_acctbal"));
  }
  SECTION("a NULL-matching comparison against an equality on the same key")
  {
    // `IS NOT DISTINCT FROM` pairs NULL keys, which `=` drops: it is no equality-class link.
    auto const side = [](std::string const& key_comparison) {
      return "SELECT ps_partkey FROM partsupp, supplier, nation WHERE ps_suppkey " +
             key_comparison + " s_suppkey AND s_nationkey = n_nationkey AND n_name = 'N7'";
    };
    check_declined(side("=") + " UNION ALL " + side("IS NOT DISTINCT FROM"));
  }
  SECTION("a volatile predicate on both sides")
  {
    auto const side =
      "SELECT ps_partkey FROM partsupp, supplier, nation WHERE ps_suppkey = s_suppkey AND "
      "s_nationkey = n_nationkey AND n_nationkey + random() < 100";
    check_declined(std::string(side) + " UNION ALL " + side);
  }
  SECTION("a sampled scan on both sides")
  {
    auto const side =
      "SELECT ps_partkey FROM native_partsupp TABLESAMPLE 50% (system, 7), native_supplier "
      "WHERE ps_suppkey = s_suppkey";
    check_declined(std::string(side) + " UNION ALL " + side);
  }
  SECTION("native tables, whose joins DuckDB already shares")
  {
    check_declined(q11_shape("native_partsupp, native_supplier, native_nation",
                             q11_where,
                             "sum(ps_supplycost * ps_availqty) * 0.0001",
                             "sum(ps_supplycost * ps_availqty)",
                             "native_partsupp, native_supplier, native_nation"));
  }
  SECTION("joins that read a correlated subquery's outer rows")
  {
    check_declined(
      "SELECT n_name, (SELECT sum(ps_supplycost) FROM partsupp, supplier WHERE "
      "ps_suppkey = s_suppkey AND s_nationkey = n_nationkey) AS a, (SELECT sum(ps_availqty) "
      "FROM partsupp, supplier WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey) AS b "
      "FROM nation");
  }
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing tells a floating-point zero from its negation",
                 "[planner][equal_join_sharing]")
{
  // `-0.0` and `0.0` compare equal as values, but `atan2` and division see the sign: these sides
  // keep different rows.
  auto const side = [](std::string const& zero) {
    return "SELECT ps_partkey FROM partsupp, supplier, nation WHERE " + q11_where + " AND atan2(" +
           zero + ", -ps_availqty) < 0";
  };
  SECTION("in a predicate")
  {
    check_declined(side("'-0.0'::DOUBLE") + " UNION ALL " + side("CAST(0 AS DOUBLE)"));
    check_declined(side("CAST(0 AS DOUBLE)") + " UNION ALL " + side("'-0.0'::DOUBLE"));
  }
  SECTION("in an output column computed below the join")
  {
    auto const output = [](std::string const& zero) {
      return "SELECT ps_partkey, v FROM (SELECT ps_partkey, ps_suppkey, 1 / (" + zero +
             " * ps_availqty) AS v FROM partsupp) p, supplier, nation WHERE " + q11_where;
    };
    check_declined(output("'-0.0'::DOUBLE") + " UNION ALL " + output("CAST(0 AS DOUBLE)"));
  }
  SECTION("but matches other floating-point constants, and a zero that is only compared")
  {
    // `< 0` compares with a DOUBLE zero, whose sign a comparison ignores.
    CHECK(share(side("0.5::DOUBLE") + " UNION ALL " + side("0.5::DOUBLE")).removed == 1);
  }
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing ignores an optional scan filter on one side",
                 "[planner][equal_join_sharing]")
{
  // DuckDB pushes the Top-N's dynamic filter through the join into the scan of `partsupp`, on that
  // side only. Such a filter is a hint that keeps every row the plan needs.
  auto const side =
    "SELECT ps_partkey, ps_availqty, ps_supplycost FROM partsupp, supplier, "
    "nation WHERE " +
    q11_where;
  for (auto const& query :
       {"SELECT * FROM (" + side + " ORDER BY ps_supplycost LIMIT 5) UNION ALL " + side,
        side + " UNION ALL SELECT * FROM (" + side + " ORDER BY ps_supplycost LIMIT 5)"}) {
    auto const result = share(query);
    INFO(result.before);
    REQUIRE(result.before.find("optional") != std::string::npos);
    CHECK(result.removed == 1);
  }
}
