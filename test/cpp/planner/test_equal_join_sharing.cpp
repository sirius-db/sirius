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
#include "planner/mark_join_conversion.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_flat_tree.hpp"
#include "planner/sirius_plan_partial_aggregate_pushdown.hpp"
#include "transparent/sirius_optimizer_extension.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/filter/table_filter_functions.hpp>
#include <duckdb/planner/operator/logical_cteref.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_materialized_cte.hpp>
#include <duckdb/planner/planner.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace duckdb;
using T = sirius::op::SiriusPhysicalOperatorType;

namespace {

/// What a sharing rule did to one query's optimized plan.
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
           "__sirius_shared_");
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
/// the context, binder, and the unresolved, optimized plan.
template <class Body>
void with_optimized_plan(Connection& con, std::string const& query, Body&& body)
{
  struct plan_scope {
    Connection& con;
    DBConfigOptions& config;
    set<OptimizerType> original_disabled;
    bool committed = false;

    plan_scope(Connection& c, DBConfigOptions& cfg)
      : con(c), config(cfg), original_disabled(cfg.disabled_optimizers)
    {
      config.disabled_optimizers.insert(OptimizerType::IN_CLAUSE);
      config.disabled_optimizers.insert(OptimizerType::COMPRESSED_MATERIALIZATION);
      con.Query("BEGIN TRANSACTION");
    }
    ~plan_scope()
    {
      if (!committed) { (void)con.Query("ROLLBACK"); }
      config.disabled_optimizers = original_disabled;
    }
    plan_scope(plan_scope const&)            = delete;
    plan_scope& operator=(plan_scope const&) = delete;

    void commit()
    {
      committed = true;
      con.Query("COMMIT");
    }
  };

  auto& context = *con.context;
  plan_scope scope{con, DBConfig::GetConfig(context).options};
  Parser parser(context);
  parser.ParseQuery(query);
  REQUIRE(!parser.statements.empty());
  Planner planner(context);
  planner.CreatePlan(std::move(parser.statements[0]));
  REQUIRE(planner.plan);
  Optimizer optimizer(*planner.binder, context);
  auto plan = optimizer.Optimize(std::move(planner.plan));
  body(context, *planner.binder, plan);
  scope.commit();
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

  /// Apply @p rule to @p query's optimized plan and check that the result still resolves.
  sharing_result share(
    std::string const& query,
    decltype(&sirius::planner::share_equal_joins) rule = sirius::planner::share_equal_joins)
  {
    INFO(query);
    sharing_result result;
    with_optimized_plan(*con, query, [&](ClientContext& context, Binder& binder, auto& plan) {
      result.before  = plan->ToString();
      result.removed = rule(context, binder, plan);
      result.after   = plan->ToString();
      std::vector<idx_t> shared;
      inspect(*plan, shared, result);
      auto check_types_populated = [](auto const& self, LogicalOperator& op) -> void {
        CHECK_FALSE(op.types.empty());
        CHECK(op.types.size() == op.GetColumnBindings().size());
        for (auto& child : op.children) {
          self(self, *child);
        }
      };
      check_types_populated(check_types_populated, *plan);
      auto const types_snapshot = plan->types;
      plan->ResolveOperatorTypes();
      CHECK(plan->types == types_snapshot);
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

  sharing_result share_aggregates(std::string const& query)
  {
    return share(query, sirius::planner::share_equal_aggregates);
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
  with_optimized_plan(*con, q11_shape(), [](ClientContext& context, Binder& binder, auto& plan) {
    // The optimizer hook shares the joins before `create_plan`.
    REQUIRE(sirius::planner::share_equal_joins(context, binder, plan) == 1);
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
  // Three equal columns joined by different pairs of equalities, with `ps_partkey` also equated so
  // the self-join of `partsupp` and `partsupp_copy` stays non-expanding.
  auto const three = [](std::string const& equalities) {
    return "SELECT a.ps_partkey FROM partsupp a, partsupp_copy b, supplier WHERE " + equalities +
           " AND a.ps_partkey = b.ps_partkey UNION ALL SELECT a.ps_partkey FROM partsupp a, "
           "partsupp_copy b, supplier WHERE a.ps_suppkey = b.ps_suppkey AND b.ps_suppkey = "
           "s_suppkey AND a.ps_partkey = b.ps_partkey";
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
                 "equal join sharing takes new table indexes from the binder without collisions",
                 "[planner][equal_join_sharing]")
{
  auto const ps   = "read_parquet(" + dir.file_literal("partsupp.parquet") + ")";
  auto const s    = "read_parquet(" + dir.file_literal("supplier.parquet") + ")";
  auto const n    = "read_parquet(" + dir.file_literal("nation.parquet") + ")";
  auto const side = "SELECT s_nationkey, ps_supplycost * ps_availqty AS v FROM " + ps + ", " + s +
                    " WHERE ps_suppkey = s_suppkey";
  auto const query = "SELECT u.s_nationkey, n_name, sum(u.v) AS total FROM (" + side +
                     " UNION ALL " + side + ") u JOIN " + n +
                     " ON u.s_nationkey = n_nationkey GROUP BY u.s_nationkey, n_name";

  with_optimized_plan(*con, query, [](ClientContext& context, Binder& binder, auto& plan) {
    auto collect_indices =
      [](auto const& self, LogicalOperator const& op, std::vector<idx_t>& out) -> void {
      for (auto const idx : op.GetTableIndex()) {
        out.push_back(idx.index);
      }
      for (auto const& child : op.children) {
        self(self, *child, out);
      }
    };
    std::vector<idx_t> before_indices;
    collect_indices(collect_indices, *plan, before_indices);
    REQUIRE(!before_indices.empty());
    auto const max_before = std::ranges::max(before_indices);

    auto const pre = binder.GenerateTableIndex();
    auto copy      = sirius::transparent::copy_logical_plan(*plan, context);
    sharing_result shared_info;
    shared_info.removed = sirius::planner::share_equal_joins(context, binder, copy);
    REQUIRE(shared_info.removed == 1);
    std::vector<idx_t> shared_ctes;
    inspect(*copy, shared_ctes, shared_info);
    CHECK(shared_info.lowest_new_index > max_before);
    CHECK(shared_info.lowest_new_index > pre.index);

    auto const pushed = sirius::planner::push_partial_aggregates_below_joins(context, binder, copy);
    REQUIRE(pushed.pushed == 1);

    std::vector<idx_t> after_indices;
    collect_indices(collect_indices, *copy, after_indices);
    auto sorted = after_indices;
    std::ranges::sort(sorted);
    CHECK(std::ranges::adjacent_find(sorted) == sorted.end());
    CHECK(binder.GenerateTableIndex().index > sorted.back());
    CHECK(sorted.back() > max_before);
  });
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
                 "equal join sharing declines expanding joins and missing cardinality estimates",
                 "[planner][equal_join_sharing]")
{
  SECTION("an unkeyed many-to-many join")
  {
    auto const side =
      "SELECT a.ps_partkey FROM partsupp a, partsupp_copy b, supplier "
      "WHERE a.ps_suppkey = b.ps_suppkey AND b.ps_suppkey = s_suppkey";
    check_declined(std::string(side) + " UNION ALL " + side);
  }
  SECTION("a multi-row cross product")
  {
    auto const side = "SELECT ps_partkey, r_name FROM partsupp CROSS JOIN region";
    check_declined(std::string(side) + " UNION ALL " + side);
  }
  SECTION("missing cardinality estimate on the join root or a leaf scan")
  {
    with_optimized_plan(*con, q11_shape(), [](ClientContext& context, Binder& binder, auto& plan) {
      auto copy_missing_join = sirius::transparent::copy_logical_plan(*plan, context);
      auto clear_joins       = [](auto const& self, LogicalOperator& op) -> void {
        if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
            op.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
          op.has_estimated_cardinality = false;
        }
        for (auto& child : op.children) {
          self(self, *child);
        }
      };
      clear_joins(clear_joins, *copy_missing_join);
      auto const before_join = copy_missing_join->ToString();
      CHECK(sirius::planner::share_equal_joins(context, binder, copy_missing_join) == 0);
      CHECK(copy_missing_join->ToString() == before_join);

      auto copy_missing_scan = sirius::transparent::copy_logical_plan(*plan, context);
      auto clear_scans       = [](auto const& self, LogicalOperator& op) -> void {
        if (op.type == LogicalOperatorType::LOGICAL_GET) { op.has_estimated_cardinality = false; }
        for (auto& child : op.children) {
          self(self, *child);
        }
      };
      clear_scans(clear_scans, *copy_missing_scan);
      auto const before_scan = copy_missing_scan->ToString();
      CHECK(sirius::planner::share_equal_joins(context, binder, copy_missing_scan) == 0);
      CHECK(copy_missing_scan->ToString() == before_scan);
    });
  }
  SECTION("allows a non-expanding cross product with a one-row scan")
  {
    REQUIRE_FALSE(con
                    ->Query("COPY (SELECT 42 AS k) TO " + dir.file_literal("one_row.parquet") +
                            " (FORMAT parquet)")
                    ->HasError());
    auto const one  = "read_parquet(" + dir.file_literal("one_row.parquet") + ")";
    auto const side = "SELECT ps_partkey, k FROM partsupp CROSS JOIN " + one;
    CHECK(share(side + " UNION ALL " + side).removed == 1);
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

    auto const sampled_union =
      "SELECT ps_partkey FROM native_partsupp TABLESAMPLE 50% (system, 7) UNION ALL "
      "SELECT ps_partkey FROM native_partsupp TABLESAMPLE 50% (system, 7)";
    with_optimized_plan(*con, sampled_union, [](ClientContext& context, Binder&, auto& plan) {
      std::vector<LogicalGet const*> gets;
      auto collect = [&](auto const& self, LogicalOperator const& op) -> void {
        if (op.type == LogicalOperatorType::LOGICAL_GET) { gets.push_back(&op.Cast<LogicalGet>()); }
        for (auto const& child : op.children) {
          self(self, *child);
        }
      };
      collect(collect, *plan);
      REQUIRE(gets.size() == 2);
      REQUIRE(gets[0]->extra_info.sample_options != nullptr);
      REQUIRE(gets[1]->extra_info.sample_options != nullptr);
      CHECK_FALSE(sirius::planner::flat::same_source(context, *gets[0], *gets[1]));
    });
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
  // `-0.0` and `0.0` compare equal as values, but `atan2` sees the sign: these sides keep different
  // rows. Nothing here can throw, which would keep the joins apart by itself.
  auto const side = [](std::string const& zero) {
    return "SELECT ps_partkey FROM partsupp, supplier, nation WHERE " + q11_where + " AND atan2(" +
           zero + ", -ps_supplycost) < 0";
  };
  SECTION("in a predicate")
  {
    check_declined(side("'-0.0'::DOUBLE") + " UNION ALL " + side("CAST(0 AS DOUBLE)"));
    check_declined(side("CAST(0 AS DOUBLE)") + " UNION ALL " + side("'-0.0'::DOUBLE"));
  }
  SECTION("but matches other floating-point constants, and a zero that is only compared")
  {
    // `< 0` compares with a DOUBLE zero, whose sign a comparison ignores.
    CHECK(share(side("0.5::DOUBLE") + " UNION ALL " + side("0.5::DOUBLE")).removed == 1);
  }
  SECTION("inside an optional filter wrapper")
  {
    auto make_optional = [](double zero) {
      auto in_expr =
        make_uniq<BoundOperatorExpression>(ExpressionType::COMPARE_IN, LogicalType::BOOLEAN);
      in_expr->GetChildrenMutable().push_back(
        make_uniq<BoundReferenceExpression>(LogicalType::DOUBLE, 0));
      in_expr->GetChildrenMutable().push_back(
        make_uniq<BoundConstantExpression>(Value::DOUBLE(zero)));
      return CreateOptionalFilterExpression(std::move(in_expr), LogicalType::DOUBLE);
    };
    auto const neg_zero = make_optional(-0.0);
    auto const pos_zero = make_optional(0.0);
    REQUIRE(neg_zero->Equals(*pos_zero));
    CHECK_FALSE(sirius::planner::flat::same_expression(*neg_zero, *pos_zero));
  }
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing leaves unresolved operator types untouched when declining and "
                 "populates types on rewritten nodes",
                 "[planner][equal_join_sharing]")
{
  auto count_non_empty_types = [](auto const& self, LogicalOperator const& op) -> std::size_t {
    std::size_t n = op.types.empty() ? 0 : 1;
    for (auto const& child : op.children) {
      n += self(self, *child);
    }
    return n;
  };

  auto const declined_query =
    q11_shape("partsupp, supplier, nation",
              "ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'N8'");
  with_optimized_plan(
    *con, declined_query, [&](ClientContext& context, Binder& binder, auto& plan) {
      // `copy_logical_plan` deserializes operators with empty `.types`.
      auto copy = sirius::transparent::copy_logical_plan(*plan, context);
      REQUIRE(count_non_empty_types(count_non_empty_types, *copy) == 0);
      CHECK(sirius::planner::share_equal_joins(context, binder, copy) == 0);
      CHECK(count_non_empty_types(count_non_empty_types, *copy) == 0);
    });

  with_optimized_plan(*con, q11_shape(), [&](ClientContext& context, Binder& binder, auto& plan) {
    auto copy = sirius::transparent::copy_logical_plan(*plan, context);
    REQUIRE(count_non_empty_types(count_non_empty_types, *copy) == 0);
    REQUIRE(sirius::planner::share_equal_joins(context, binder, copy) == 1);
    auto check_rewritten_types = [](auto const& self, LogicalOperator& op) -> void {
      if (is_shared_cte(op) || op.type == LogicalOperatorType::LOGICAL_CTE_REF ||
          (op.type == LogicalOperatorType::LOGICAL_PROJECTION && !op.children.empty() &&
           op.children[0]->type == LogicalOperatorType::LOGICAL_CTE_REF)) {
        CHECK_FALSE(op.types.empty());
        CHECK(op.types.size() == op.GetColumnBindings().size());
      }
      for (auto& child : op.children) {
        self(self, *child);
      }
    };
    check_rewritten_types(check_rewritten_types, *copy);
  });
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing intersects optional scan filters on the shared definition",
                 "[planner][equal_join_sharing]")
{
  auto const side =
    "SELECT ps_partkey, ps_availqty, ps_supplycost FROM partsupp, supplier, "
    "nation WHERE " +
    q11_where;

  SECTION("strips an asymmetric Top-N dynamic filter from either side")
  {
    for (auto const& query :
         {"SELECT * FROM (" + side + " ORDER BY ps_supplycost LIMIT 5) UNION ALL " + side,
          side + " UNION ALL SELECT * FROM (" + side + " ORDER BY ps_supplycost LIMIT 5)"}) {
      auto const result = share(query);
      INFO(result.before);
      INFO(result.after);
      REQUIRE(result.before.find("optional") != std::string::npos);
      CHECK(result.removed == 1);
      CHECK(result.after.find("optional") == std::string::npos);
    }
  }

  SECTION("strips distinct Top-N dynamic filters when both sides have Top-N")
  {
    auto const query = "SELECT * FROM (" + side +
                       " ORDER BY ps_supplycost ASC LIMIT 5) UNION ALL "
                       "SELECT * FROM (" +
                       side + " ORDER BY ps_supplycost DESC LIMIT 5)";
    auto const result = share(query);
    INFO(result.before);
    INFO(result.after);
    REQUIRE(result.before.find("optional") != std::string::npos);
    CHECK(result.removed == 1);
    CHECK(result.after.find("optional") == std::string::npos);
  }

  SECTION("preserves identical static optional filters shared by both sides")
  {
    auto const sparse_or_side = side + " AND (ps_availqty = 10 OR ps_availqty = 50)";
    auto const result         = share(sparse_or_side + " UNION ALL " + sparse_or_side);
    INFO(result.before);
    INFO(result.after);
    REQUIRE(result.before.find("optional") != std::string::npos);
    CHECK(result.removed == 1);
    CHECK(result.after.find("optional") != std::string::npos);
  }

  SECTION("strips asymmetric optional terms inside a conjunction while keeping shared terms")
  {
    auto const mixed_side =
      side + " AND ps_availqty > 0 AND (ps_availqty = 10 OR ps_availqty = 50)";
    auto const query =
      "SELECT * FROM (" + mixed_side + " ORDER BY ps_availqty LIMIT 5) UNION ALL " + mixed_side;
    auto const result = share(query);
    INFO(result.before);
    INFO(result.after);
    REQUIRE(result.before.find("Dynamic Filter") != std::string::npos);
    CHECK(result.removed == 1);
    CHECK(result.after.find("Dynamic Filter") == std::string::npos);
    CHECK(result.after.find("optional") != std::string::npos);
  }
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing runs after partial aggregate pushdown, as the optimizer hook "
                 "orders them",
                 "[planner][equal_join_sharing]")
{
  // What `sirius_optimizer_hook` does to a copy of the optimized plan, with or without the
  // pushdown before the sharing.
  struct passes {
    std::size_t pushed  = 0;
    std::size_t removed = 0;
  };
  auto const run = [&](std::string const& query, bool push) {
    INFO(query);
    passes result;
    with_optimized_plan(*con, query, [&](ClientContext& context, Binder& binder, auto& plan) {
      auto copy = sirius::transparent::copy_logical_plan(*plan, context);
      if (push) {
        result.pushed =
          sirius::planner::push_partial_aggregates_below_joins(context, binder, copy).pushed;
      }
      sirius::planner::convert_mark_joins(context, copy);
      result.removed = sirius::planner::share_equal_joins(context, binder, copy);
    });
    return result;
  };

  SECTION("q11: the pushdown leaves its joins alone and the sharing still applies")
  {
    auto const result = run(q11_shape(), true);
    CHECK(result.pushed == 0);
    CHECK(result.removed == 1);
  }
  SECTION("a join the pushdown rewrote is not shared")
  {
    // The first side groups by the variable-width `n_name`, which `nation` adds, so the pushdown
    // sums each nation's rows of `partsupp` and `supplier` below that join. The second side groups
    // by a fixed-width key only and is left alone.
    auto const side = [](std::string const& label, std::string const& groups) {
      return "SELECT n_nationkey, " + label +
             " AS label, sum(ps_supplycost) AS total FROM partsupp, supplier, nation WHERE "
             "ps_suppkey = s_suppkey AND s_nationkey = n_nationkey GROUP BY " +
             groups;
    };
    auto const query =
      side("n_name", "n_nationkey, n_name") + " UNION ALL " + side("NULL::VARCHAR", "n_nationkey");
    auto const pushed_first = run(query, true);
    CHECK(pushed_first.pushed == 1);
    CHECK(pushed_first.removed == 0);
    // Control: without the pushdown both joins are the same and are shared.
    CHECK(run(query, false).removed == 1);
  }
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal join sharing leaves joins with an expression that can throw alone",
                 "[planner][equal_join_sharing]")
{
  // Both sides compute a column of `nation` below their joins. DuckDB keeps a cast that can throw
  // (most names are not numbers) there, so the regions hold it.
  auto const both_sides = [](std::string const& value) {
    auto const side =
      "SELECT ps_partkey, v FROM partsupp, supplier, (SELECT n_nationkey, n_name, " + value +
      " AS v FROM nation) n WHERE " + q11_where;
    return side + " UNION ALL " + side;
  };
  SECTION("a cast that can throw") { check_declined(both_sides("CAST(n_name AS INTEGER)")); }
  SECTION("but shares the same joins with a cast that cannot throw")
  {
    CHECK(share(both_sides("TRY_CAST(n_name AS INTEGER)")).removed == 1);
  }
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal aggregate sharing computes a GROUP BY that a query writes twice once",
                 "[planner][equal_join_sharing][equal_aggregate_sharing]")
{
  // The shape of TPC-DS q65: one reader aggregates the shared rows again.
  std::string const revenue =
    "(SELECT ps_suppkey, ps_partkey, sum(ps_supplycost) AS revenue FROM partsupp, supplier WHERE "
    "ps_suppkey = s_suppkey GROUP BY ps_suppkey, ps_partkey)";
  auto const q65 = share_aggregates(
    "SELECT o.s_acctbal, sc.revenue FROM supplier o, (SELECT ps_suppkey, avg(revenue) AS ave "
    "FROM " +
    revenue + " sa GROUP BY ps_suppkey) sb, " + revenue +
    " sc WHERE sb.ps_suppkey = sc.ps_suppkey AND sc.revenue <= 0.9 * sb.ave AND o.s_suppkey = "
    "sc.ps_suppkey");
  CHECK(q65.removed == 1);
  CHECK(q65.shared_ctes == 1);
  CHECK(q65.cte_reads == 2);
  CHECK(q65.scans == 3);

  // The shape of TPC-DS q44: each half filters its GROUP BY by a scalar subquery, and both are
  // written twice.
  auto const ranked = [](std::string const& order) {
    return "(SELECT * FROM (SELECT part, rank() OVER (ORDER BY cost " + order +
           ") AS rnk FROM (SELECT ps_partkey AS part, avg(ps_availqty) AS cost FROM partsupp WHERE "
           "ps_suppkey = 4 GROUP BY ps_partkey HAVING avg(ps_availqty) > 0.9 * (SELECT "
           "avg(ps_availqty) FROM partsupp WHERE ps_suppkey = 4 AND ps_supplycost > 9 GROUP BY "
           "ps_suppkey)) v) w WHERE rnk < 11)";
  };
  auto const q44 = share_aggregates("SELECT a.rnk, a.part, d.part FROM " + ranked("ASC") + " a, " +
                                    ranked("DESC") + " d WHERE a.rnk = d.rnk");
  INFO(q44.after);
  CHECK(q44.removed == 2);
  CHECK(q44.shared_ctes == 2);
  CHECK(q44.cte_reads == 4);
  CHECK(q44.scans == 2);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal aggregate sharing feeds any number of readers from the fullest aggregate",
                 "[planner][equal_join_sharing][equal_aggregate_sharing]")
{
  // Three readers under nested joins. They write their groups in another order, and two of them
  // compute a part of what the third does.
  auto const result = share_aggregates(
    "SELECT * FROM (SELECT ps_suppkey k, ps_partkey p, sum(ps_supplycost) x FROM partsupp GROUP BY "
    "ps_suppkey, ps_partkey) a JOIN (SELECT ps_partkey p, ps_suppkey k, count(*) n, "
    "sum(ps_supplycost) x, max(ps_availqty) m FROM partsupp GROUP BY ps_partkey, ps_suppkey) b ON "
    "a.k = b.k AND a.p = b.p JOIN (SELECT ps_suppkey k, max(ps_availqty) m, ps_partkey p FROM "
    "partsupp GROUP BY ps_suppkey, ps_partkey) c ON b.k = c.k AND b.p = c.p");
  INFO(result.after);
  CHECK(result.removed == 2);
  CHECK(result.shared_ctes == 1);
  CHECK(result.cte_reads == 3);
  CHECK(result.scans == 1);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal aggregate sharing gives the GPU plan one scan",
                 "[planner][equal_join_sharing][equal_aggregate_sharing]")
{
  std::string const side = "(SELECT ps_suppkey k, sum(ps_supplycost) x FROM partsupp GROUP BY 1)";
  with_optimized_plan(
    *con,
    "SELECT a.k FROM " + side + " a JOIN " + side + " b ON a.x = b.x + 1",
    [](ClientContext& context, Binder& binder, auto& plan) {
      REQUIRE(sirius::planner::share_equal_aggregates(context, binder, plan) == 1);
      sirius::planner::sirius_physical_plan_generator generator(context);
      auto const physical = generator.create_plan(std::move(plan));
      REQUIRE(physical);
      auto const count = [](auto const& self,
                            sirius::op::sirius_physical_operator const& node,
                            T type) -> std::size_t {
        std::size_t found = node.type == type ? 1 : 0;
        for (auto const& child : node.children) {
          found += self(self, *child, type);
        }
        return found;
      };
      CHECK(count(count, *physical, T::GPU_SCAN) == 1);
      CHECK(count(count, *physical, T::CTE_SCAN) == 2);
    });
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal aggregate sharing leaves readers that need few rows, or are below a UNION",
                 "[planner][equal_join_sharing][equal_aggregate_sharing]")
{
  std::string const by_part =
    "(SELECT ps_partkey k, sum(ps_supplycost) x FROM partsupp GROUP BY 1)";
  auto const joined = [&](std::string const& a, std::string const& b) {
    return "SELECT * FROM (SELECT k, x FROM " + by_part + " JOIN nation ON k = n_nationkey " + a +
           ") a JOIN (SELECT k, x FROM " + by_part + " JOIN nation ON k = n_nationkey " + b +
           ") b ON a.x = b.x";
  };
  // 25 nations keep 25 of 200 parts. The keys of each join would skip most of its scan.
  CHECK(share_aggregates(joined("", "")).removed == 0);
  CHECK(share_aggregates(joined("WHERE n_name = 'N3'", "WHERE n_name = 'N5'")).removed == 0);
  // Without the joins, each reader needs every row.
  std::string const all =
    "SELECT a.k, b.x FROM " + by_part + " a JOIN " + by_part + " b ON a.k = b.k";
  CHECK(share_aggregates(all).removed == 1);
  CHECK(
    share_aggregates(all + " UNION ALL SELECT ps_partkey, ps_supplycost FROM partsupp").removed ==
    0);
}

TEST_CASE_METHOD(equal_join_fixture,
                 "equal aggregate sharing leaves aggregates that may differ",
                 "[planner][equal_join_sharing][equal_aggregate_sharing]")
{
  auto const [label, a, b] = GENERATE(table<std::string, std::string, std::string>({
    {"another condition",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp WHERE ps_partkey < 9 GROUP BY 1",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp WHERE ps_partkey < 8 GROUP BY 1"},
    {"another file with the same rows",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp GROUP BY 1",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp_copy GROUP BY 1"},
    {"another group",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp GROUP BY 1",
     "ps_partkey k, sum(ps_availqty) x FROM partsupp GROUP BY 1"},
    {"one more group",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp GROUP BY 1",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp GROUP BY 1, ps_partkey"},
    {"each computes what the other does not",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp GROUP BY 1",
     "ps_suppkey k, max(ps_availqty) x FROM partsupp GROUP BY 1"},
    {"another FILTER",
     "ps_suppkey k, sum(ps_availqty) FILTER (WHERE ps_partkey < 9) x FROM partsupp GROUP BY 1",
     "ps_suppkey k, sum(ps_availqty) FILTER (WHERE ps_partkey < 8) x FROM partsupp GROUP BY 1"},
    {"grouping sets",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp GROUP BY ROLLUP (1, ps_partkey)",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp GROUP BY ROLLUP (1, ps_partkey)"},
    {"a self-join",
     "p.ps_suppkey k, count(*) x FROM partsupp p, partsupp q WHERE p.ps_partkey = q.ps_partkey "
     "GROUP BY 1",
     "p.ps_suppkey k, count(*) x FROM partsupp p, partsupp q WHERE p.ps_partkey = q.ps_partkey "
     "GROUP BY 1"},
    {"an outer join",
     "s_suppkey k, count(ps_partkey) x FROM supplier LEFT JOIN partsupp ON ps_suppkey = s_suppkey "
     "GROUP BY 1",
     "s_suppkey k, count(ps_partkey) x FROM supplier LEFT JOIN partsupp ON ps_suppkey = s_suppkey "
     "GROUP BY 1"},
    {"a random condition",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp WHERE random() < 0.5 GROUP BY 1",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp WHERE random() < 0.5 GROUP BY 1"},
    {"a sample",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp TABLESAMPLE 50% GROUP BY 1",
     "ps_suppkey k, sum(ps_availqty) x FROM partsupp TABLESAMPLE 50% GROUP BY 1"},
  }));
  INFO(label);
  auto const result = share_aggregates("SELECT a.k, a.x, b.x FROM (SELECT " + a +
                                       ") a JOIN (SELECT " + b + ") b ON a.k = b.k + 1");
  CHECK(result.removed == 0);
  CHECK(result.after == result.before);
}

TEST_CASE("run_optimizer_passes copies once on success and replays healthy earlier steps on throw",
          "[planner][equal_join_sharing]")
{
  using step = sirius::transparent::optimizer_pass_step<std::string>;

  SECTION("single copy on non-throwing path and skips disabled steps")
  {
    std::size_t copies = 0;
    std::size_t s1     = 99;
    std::size_t s2     = 99;
    std::size_t s3     = 99;
    std::vector<std::string> warnings;
    std::array<step, 4> const steps{{
      {"a",
       true,
       nullptr,
       [](std::string& p) -> std::size_t {
         p += "a";
         return 0;
       }},
      {"b",
       false,
       &s1,
       [](std::string& p) -> std::size_t {
         p += "b";
         return 5;
       }},
      {"c",
       true,
       &s2,
       [](std::string& p) -> std::size_t {
         p += "c";
         return 2;
       }},
      {"d",
       true,
       &s3,
       [](std::string& p) -> std::size_t {
         p += "d";
         return 3;
       }},
    }};
    auto const out = sirius::transparent::run_optimizer_passes<std::string>(
      steps,
      [&] {
        ++copies;
        return std::string{"0:"};
      },
      [&](char const* name, std::exception const&) { warnings.emplace_back(name); });
    CHECK(copies == 1);
    CHECK(out == "0:acd");
    CHECK(s1 == 0);
    CHECK(s2 == 2);
    CHECK(s3 == 3);
    CHECK(warnings.empty());
  }

  SECTION("resets copy and replays only non-failed earlier steps when a step throws")
  {
    std::size_t copies = 0;
    std::size_t s1     = 0;
    std::size_t s2     = 99;
    std::size_t s3     = 0;
    std::vector<std::string> warnings;
    std::array<step, 4> const steps{{
      {"a",
       true,
       nullptr,
       [](std::string& p) -> std::size_t {
         p += "a,";
         return 0;
       }},
      {"b",
       true,
       &s1,
       [](std::string& p) -> std::size_t {
         p += "b,";
         return 4;
       }},
      {"c",
       true,
       &s2,
       [](std::string& p) -> std::size_t {
         p += "PARTIAL";
         throw std::runtime_error("boom");
         return 7;
       }},
      {"d",
       true,
       &s3,
       [](std::string& p) -> std::size_t {
         p += "d,";
         return 1;
       }},
    }};
    auto const out = sirius::transparent::run_optimizer_passes<std::string>(
      steps,
      [&] {
        ++copies;
        return std::string{"0:"};
      },
      [&](char const* name, std::exception const&) { warnings.emplace_back(name); });
    CHECK(copies == 2);
    CHECK(out == "0:a,b,d,");
    CHECK(s1 == 4);
    CHECK(s2 == 0);
    CHECK(s3 == 1);
    CHECK(warnings == std::vector<std::string>{"c"});
  }

  SECTION("isolates a secondary throw during replay")
  {
    std::size_t copies = 0;
    std::size_t a_runs = 0;
    std::size_t s1     = 99;
    std::size_t s2     = 99;
    std::vector<std::string> warnings;
    std::array<step, 3> const steps{{
      {"a",
       true,
       &s1,
       [&](std::string& p) -> std::size_t {
         if (++a_runs > 1) { throw std::runtime_error("replay boom"); }
         p += "a";
         return 2;
       }},
      {"b",
       true,
       nullptr,
       [](std::string& p) -> std::size_t {
         p += "b";
         return 0;
       }},
      {"c",
       true,
       &s2,
       [](std::string& p) -> std::size_t {
         p += "PARTIAL";
         throw std::runtime_error("first boom");
         return 3;
       }},
    }};
    auto const out = sirius::transparent::run_optimizer_passes<std::string>(
      steps,
      [&] {
        ++copies;
        return std::string{"0:"};
      },
      [&](char const* name, std::exception const&) { warnings.emplace_back(name); });
    CHECK(copies == 3);
    CHECK(out == "0:b");
    CHECK(s1 == 0);
    CHECK(s2 == 0);
    CHECK(warnings == std::vector<std::string>{"c", "a"});
  }
}
