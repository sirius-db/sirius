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

/**
 * @file test_set_operation_lowering.cpp
 * @brief Tests `plan_except_intersect` and the set-operation fork in `create_plan`.
 *
 * These tests find the set operation in an optimized logical plan and call
 * `create_plan(LogicalSetOperation&)` on it through `set_operation_planner`, past the generator's
 * dispatch switch unless a test asks for it.
 */

#include "expression/ast/node.hpp"
#include "expression/join_condition.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_replicate.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "op/sirius_physical_union.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius/exception.hpp"
#include "utils/pipeline_conversion_test_utils.hpp"
#include "utils/scoped_sirius_setting.hpp"
#include "utils/scoped_temp_directory.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/transparent_execution_test_utils.hpp"

#include <catch.hpp>
#include <duckdb/catalog/catalog_entry/table_catalog_entry.hpp>
#include <duckdb/function/table/table_scan.hpp>
#include <duckdb/planner/operator/logical_set_operation.hpp>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <variant>
#include <vector>

namespace {

using sirius::op::sirius_physical_hash_join;
using sirius::op::sirius_physical_operator;
using sirius::op::SiriusPhysicalOperatorType;

//! Exposes the protected `create_plan` overloads, including `create_plan(LogicalSetOperation&)`.
struct set_operation_planner : sirius::planner::sirius_physical_plan_generator {
  using sirius_physical_plan_generator::create_plan;
  using sirius_physical_plan_generator::sirius_physical_plan_generator;
};

//! Holds a transaction open while planning.
class planning_scope {
 public:
  explicit planning_scope(duckdb::Connection& con) : _con(con)
  {
    sirius::test::query(_con, "BEGIN TRANSACTION");
  }

  ~planning_scope()
  {
    auto const rolled_back = _con.Query("ROLLBACK");
    // CHECK (not REQUIRE): destructors must not throw; a failed rollback still fails the test.
    CHECK_FALSE(rolled_back->HasError());
  }

  planning_scope(planning_scope const&)            = delete;
  planning_scope& operator=(planning_scope const&) = delete;

 private:
  duckdb::Connection& _con;
};

duckdb::LogicalSetOperation* find_set_operation(duckdb::LogicalOperator& op)
{
  switch (op.type) {
    case duckdb::LogicalOperatorType::LOGICAL_UNION:
    case duckdb::LogicalOperatorType::LOGICAL_EXCEPT:
    case duckdb::LogicalOperatorType::LOGICAL_INTERSECT:
      return &op.Cast<duckdb::LogicalSetOperation>();
    default: break;
  }
  for (auto& child : op.children) {
    if (auto* found = find_set_operation(*child)) { return found; }
  }
  return nullptr;
}

//! Plans the first set operation in @p query's optimized logical plan, under the optimizer mask
//! the extension publishes at load; throws what the builder throws. With @p through_dispatch,
//! enters through the generator's dispatch switch instead.
duckdb::unique_ptr<sirius_physical_operator> plan_set_operation(duckdb::Connection& con,
                                                                std::string const& query,
                                                                bool through_dispatch = false)
{
  auto& context = *con.context;
  planning_scope const scope(con);
  auto plan = sirius::test::extract_logical_plan_sirius_order(context, query).logical_plan;

  auto* set_operation = find_set_operation(*plan);
  REQUIRE(set_operation != nullptr);
  set_operation_planner generator(context);
  if (through_dispatch) {
    return generator.create_plan(static_cast<duckdb::LogicalOperator&>(*set_operation));
  }
  return generator.create_plan(*set_operation);
}

//! Requires @p node to be a constant holding exactly @p expected.
template <typename T>
void require_constant(sirius::ast::node const& node, T expected)
{
  REQUIRE(node.holds<sirius::ast::constant>());
  auto const* payload = std::get_if<T>(&node.get<sirius::ast::constant>().payload);
  REQUIRE(payload != nullptr);
  CHECK(*payload == expected);
}

//! Requires @p node to be a reference to column @p column.
void require_reference_to(sirius::ast::node const& node, std::uint32_t column)
{
  REQUIRE(node.holds<sirius::ast::reference>());
  CHECK(node.get<sirius::ast::reference>().column_index == column);
}

//! The operators an ALL form lowers to, top down.
struct replicate_plan {
  sirius::op::sirius_physical_replicate& replicate;
  sirius::op::sirius_physical_projection& count_projection;
  sirius::op::sirius_physical_grouped_aggregate& aggregate;
  sirius::op::sirius_physical_union& union_op;
};

//! Requires @p plan to be `REPLICATE -> PROJECTION -> HASH_GROUP_BY -> UNION` over @p types with
//! @p tag_count tag columns, where input @p i is tagged `tags[i]`.
replicate_plan require_replicate_plan(sirius_physical_operator& plan,
                                      duckdb::vector<sirius::logical_type> const& types,
                                      std::vector<std::vector<std::int8_t>> const& tags)
{
  auto const width     = types.size();
  auto const tag_count = tags.front().size();
  auto const tinyint   = sirius::logical_type::make(sirius::type_id::TINYINT);
  auto const bigint    = sirius::logical_type::make(sirius::type_id::BIGINT);

  REQUIRE(plan.type == SiriusPhysicalOperatorType::REPLICATE);
  auto& replicate = plan.Cast<sirius::op::sirius_physical_replicate>();
  CHECK(replicate.types == types);
  CHECK(replicate.output_limits().max_rows == std::numeric_limits<cudf::size_type>::max());
  REQUIRE(replicate.children.size() == 1);

  REQUIRE(replicate.children[0]->type == SiriusPhysicalOperatorType::PROJECTION);
  auto& count_projection = replicate.children[0]->Cast<sirius::op::sirius_physical_projection>();
  auto count_types       = types;
  count_types.push_back(bigint);
  CHECK(count_projection.types == count_types);
  REQUIRE(count_projection.select_list.size() == width + 1);
  for (std::size_t i = 0; i < width; ++i) {
    REQUIRE(count_projection.select_list[i]->holds<sirius::ast::reference>());
    CHECK(count_projection.select_list[i]->get<sirius::ast::reference>().column_index == i);
  }
  REQUIRE(count_projection.children.size() == 1);

  REQUIRE(count_projection.children[0]->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
  auto& aggregate =
    count_projection.children[0]->Cast<sirius::op::sirius_physical_grouped_aggregate>();
  auto summed_types = types;
  summed_types.insert(summed_types.end(), tag_count, bigint);
  CHECK(aggregate.types == summed_types);
  std::vector<int> group_idx(width);
  std::iota(group_idx.begin(), group_idx.end(), 0);
  CHECK(aggregate.group_idx == group_idx);
  std::vector<int> sum_idx(tag_count);
  std::iota(sum_idx.begin(), sum_idx.end(), static_cast<int>(width));
  CHECK(aggregate.cudf_aggregate_idx == sum_idx);
  CHECK(aggregate.cudf_aggregates ==
        std::vector<cudf::aggregation::Kind>(tag_count, cudf::aggregation::Kind::SUM));
  REQUIRE(aggregate.children.size() == 1);

  REQUIRE(aggregate.children[0]->type == SiriusPhysicalOperatorType::UNION);
  auto& union_op    = aggregate.children[0]->Cast<sirius::op::sirius_physical_union>();
  auto tagged_types = types;
  tagged_types.insert(tagged_types.end(), tag_count, tinyint);
  CHECK(union_op.types == tagged_types);
  REQUIRE(union_op.children.size() == 2);
  for (std::size_t input = 0; input < 2; ++input) {
    auto& tagged = *union_op.children[input];
    CHECK(tagged.types == tagged_types);
    REQUIRE(tagged.type == SiriusPhysicalOperatorType::PROJECTION);
    auto const& select_list = tagged.Cast<sirius::op::sirius_physical_projection>().select_list;
    REQUIRE(select_list.size() == width + tag_count);
    for (std::size_t tag = 0; tag < tag_count; ++tag) {
      auto const& expression = *select_list[width + tag];
      require_constant(expression, tags[input][tag]);
    }
  }
  return {replicate, count_projection, aggregate, union_op};
}

//! Requires @p input to be a full-row deduplication, and returns what it deduplicates.
sirius_physical_operator& require_full_row_dedup(sirius_physical_operator& input,
                                                 duckdb::vector<sirius::logical_type> const& types)
{
  REQUIRE(input.type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
  auto& dedup = input.Cast<sirius::op::sirius_physical_grouped_aggregate>();
  CHECK(dedup.types == types);
  std::vector<int> key_columns(types.size());
  std::iota(key_columns.begin(), key_columns.end(), 0);
  CHECK(dedup.group_idx == key_columns);
  CHECK(dedup.cudf_aggregates.empty());
  CHECK(dedup.cudf_aggregate_idx.empty());
  CHECK(dedup.aggregate_slots.empty());
  CHECK(dedup.local_types == types);
  REQUIRE(dedup.children.size() == 1);
  return *dedup.children[0];
}

//! Requires a @p join_type join with the declared output and input types and nothing above it.
sirius_physical_hash_join& require_set_operation_join(
  sirius_physical_operator& plan,
  duckdb::JoinType join_type,
  duckdb::vector<sirius::logical_type> const& types)
{
  REQUIRE(plan.type == SiriusPhysicalOperatorType::HASH_JOIN);
  auto& join = plan.Cast<sirius_physical_hash_join>();
  CHECK(join.join_type == join_type);
  REQUIRE(join.children.size() == 2);
  CHECK(join.types == types);
  CHECK(join.children[0]->types == types);
  CHECK(join.children[1]->types == types);
  return join;
}

//! `require_set_operation_join` with a full-row deduplication on both inputs.
sirius_physical_hash_join& require_distinct_set_operation_plan(
  sirius_physical_operator& plan,
  duckdb::JoinType join_type,
  duckdb::vector<sirius::logical_type> const& types)
{
  auto& join = require_set_operation_join(plan, join_type, types);
  require_full_row_dedup(*join.children[0], types);
  require_full_row_dedup(*join.children[1], types);
  return join;
}

//! Requires @p condition to be `column IS NOT DISTINCT FROM column` over references of @p type.
void require_null_safe_column_key(sirius::join_condition const& condition,
                                  uint32_t column,
                                  sirius::logical_type const& type)
{
  CHECK(condition.comparison == sirius::comparison_type::not_distinct_from);
  for (auto const* side : {condition.left.get(), condition.right.get()}) {
    REQUIRE(side != nullptr);
    REQUIRE(side->is_reference());
    CHECK(side->as_reference().column_index == column);
    CHECK(side->return_type() == type);
  }
}

bool subtree_contains(sirius_physical_operator const& root, SiriusPhysicalOperatorType type)
{
  if (root.type == type) { return true; }
  for (auto const& child : root.children) {
    if (subtree_contains(*child, type)) { return true; }
  }
  return false;
}

//! Name of the catalog table read by the first table scan under @p root.
std::string scanned_table(sirius_physical_operator& root)
{
  if (root.type == SiriusPhysicalOperatorType::TABLE_SCAN) {
    auto const& scan = root.Cast<sirius::op::sirius_physical_table_scan>();
    auto const* bind = dynamic_cast<duckdb::TableScanBindData const*>(scan.bind_data.get());
    REQUIRE(bind != nullptr);
    return bind->table.name.GetIdentifierName();
  }
  for (auto& child : root.children) {
    if (subtree_contains(*child, SiriusPhysicalOperatorType::TABLE_SCAN)) {
      return scanned_table(*child);
    }
  }
  FAIL("no table scan under the operator");
  return {};
}

class set_operation_lowering_fixture {
 public:
  set_operation_lowering_fixture()
  {
    auto const config = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" /
                        "data" / "minimal.yaml";
    db  = sirius::test::open_sirius_db(db_dir.path.c_str(), config);
    con = std::make_unique<duckdb::Connection>(*db);

    sirius::test::query(*con, "CREATE TABLE ia (k INTEGER, v VARCHAR)");
    sirius::test::query(*con, "CREATE TABLE ib (k INTEGER, v VARCHAR)");
    sirius::test::query(*con, "CREATE TABLE iwide (k BIGINT)");
    sirius::test::query(*con, "CREATE TABLE icollated (s VARCHAR COLLATE NOCASE)");
    sirius::test::query(*con, "CREATE TABLE iduration (i INTERVAL)");
    sirius::test::query(*con, "CREATE TABLE ilist (l INTEGER[])");
    sirius::test::query(*con, "CREATE TABLE iarray (i INTEGER[2], d DOUBLE[1])");
    sirius::test::query(*con, "INSERT INTO ia VALUES (1, 'a'), (2, 'b'), (3, 'c'), (NULL, 'n')");
    sirius::test::query(*con, "INSERT INTO ib VALUES (3, 'c'), (4, 'd'), (NULL, 'n')");
    sirius::test::query(*con, "INSERT INTO iwide VALUES (100), (200)");
    sirius::test::query(*con, "INSERT INTO icollated VALUES ('a'), ('A')");
    sirius::test::query(*con, "INSERT INTO iduration VALUES (INTERVAL 1 MONTH), (INTERVAL 30 DAY)");
    sirius::test::query(*con, "INSERT INTO ilist VALUES ([1, 2]), ([3])");
    sirius::test::query(*con, "INSERT INTO iarray VALUES ([1, 2], [-0.0]), ([3, 4], [0.0])");
  }

  duckdb::unique_ptr<sirius_physical_operator> lower(std::string const& query)
  {
    return plan_set_operation(*con, query);
  }

  sirius::test::scoped_temp_directory db_dir;
  std::unique_ptr<duckdb::DuckDB> db;
  std::unique_ptr<duckdb::Connection> con;
};

using Catch::Matchers::ContainsSubstring;

}  // namespace

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - the fork leaves UNION ALL on the union operator",
                 "[planner][set_operation][isolated_context]")
{
  auto const plan = lower("SELECT k FROM ia UNION ALL SELECT k FROM ib");
  CHECK(plan->type == SiriusPhysicalOperatorType::UNION);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form plans both inputs at the common super-type",
                 "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::BIGINT});
  auto const plan  = lower("SELECT k FROM ia INTERSECT ALL SELECT k FROM iwide");
  require_replicate_plan(*plan, types, {{1, 0}, {0, 1}});
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - INTERSECT ALL lowers to two tag sums and min copies",
                 "[planner][set_operation][isolated_context]")
{
  auto const types =
    sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER, duckdb::LogicalType::VARCHAR});
  auto const plan  = lower("SELECT k, v FROM ia INTERSECT ALL SELECT k, v FROM ib");
  auto const chain = require_replicate_plan(*plan, types, {{1, 0}, {0, 1}});

  // copies = CASE WHEN m < n THEN m ELSE n END over the sums at columns 2 and 3.
  auto const& copies = *chain.count_projection.select_list[2];
  REQUIRE(copies.holds<sirius::ast::case_expr>());
  auto const& case_expr = copies.get<sirius::ast::case_expr>();
  REQUIRE(case_expr.cases.size() == 1);
  REQUIRE(case_expr.cases[0].when_->holds<sirius::ast::comparison>());
  auto const& when = case_expr.cases[0].when_->get<sirius::ast::comparison>();
  CHECK(when.op == sirius::comparison_type::lt);
  require_reference_to(*when.left, 2);
  require_reference_to(*when.right, 3);
  require_reference_to(*case_expr.cases[0].then_, 2);
  require_reference_to(*case_expr.else_, 3);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form caps REPLICATE batches at concat_batch_bytes",
                 "[planner][set_operation][isolated_context]")
{
  sirius::test::scoped_sirius_setting const bytes{
    *con, "concat_batch_bytes", std::uint64_t{123456}};
  auto const plan = lower("SELECT k FROM ia INTERSECT ALL SELECT k FROM ib");
  REQUIRE(plan->type == SiriusPhysicalOperatorType::REPLICATE);
  CHECK(plan->Cast<sirius::op::sirius_physical_replicate>().output_limits().max_bytes == 123456);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - concat_batch_bytes = 0 leaves REPLICATE without a byte cap",
                 "[planner][set_operation][isolated_context]")
{
  sirius::test::scoped_sirius_setting const bytes{*con, "concat_batch_bytes", std::uint64_t{0}};
  auto const plan = lower("SELECT k FROM ia EXCEPT ALL SELECT k FROM ib");
  REQUIRE(plan->type == SiriusPhysicalOperatorType::REPLICATE);
  CHECK(plan->Cast<sirius::op::sirius_physical_replicate>().output_limits().max_bytes ==
        std::numeric_limits<std::size_t>::max());
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - the dispatch switch sends both forms to the builder",
                 "[planner][set_operation][isolated_context]")
{
  for (std::string const keyword : {"EXCEPT", "INTERSECT"}) {
    auto const distinct =
      plan_set_operation(*con, "SELECT k FROM ia " + keyword + " SELECT k FROM ib", true);
    auto const join_type = keyword == "EXCEPT" ? duckdb::JoinType::ANTI : duckdb::JoinType::SEMI;
    require_distinct_set_operation_plan(
      *distinct, join_type, sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER}));
    auto const plan =
      plan_set_operation(*con, "SELECT k FROM ia " + keyword + " ALL SELECT k FROM ib", true);
    CHECK(plan->type == SiriusPhysicalOperatorType::REPLICATE);
  }
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form on a floating-point key is refused",
                 "[planner][set_operation][isolated_context]")
{
  // DuckDB names REAL as FLOAT.
  for (std::string const type : {"FLOAT", "DOUBLE"}) {
    auto const query =
      "SELECT k::" + type + " FROM ia INTERSECT ALL SELECT k::" + type + " FROM ib";
    REQUIRE_THROWS_WITH(
      lower(query),
      ContainsSubstring("INTERSECT ALL on column 0 (" + type + "): floating-point keys"));
  }
  REQUIRE_THROWS_WITH(lower("SELECT v, k::DOUBLE FROM ia EXCEPT ALL SELECT v, k::DOUBLE FROM ib"),
                      ContainsSubstring("EXCEPT ALL on column 1 (DOUBLE): floating-point keys"));
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form keeps the shared nested-key refusal",
                 "[planner][set_operation][isolated_context]")
{
  REQUIRE_THROWS_WITH(lower("SELECT l FROM ilist INTERSECT ALL SELECT l FROM ilist"),
                      ContainsSubstring("nested column operation on column 'column 0'"));
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form on an ARRAY key is refused",
                 "[planner][set_operation][isolated_context]")
{
  REQUIRE_THROWS_WITH(lower("SELECT d FROM iarray EXCEPT ALL SELECT d FROM iarray"),
                      ContainsSubstring("EXCEPT ALL on column 0 (DOUBLE[1]): ARRAY keys"));
  REQUIRE_THROWS_WITH(lower("SELECT i FROM iarray INTERSECT ALL SELECT i FROM iarray"),
                      ContainsSubstring("INTERSECT ALL on column 0 (INTEGER[2]): ARRAY keys"));
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form preserves an aggregate's HUGEINT type",
                 "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::HUGEINT});
  SECTION("EXCEPT ALL")
  {
    auto const plan = lower("SELECT sum(k) FROM ia EXCEPT ALL SELECT sum(k) FROM ib");
    require_replicate_plan(*plan, types, {{1}, {-1}});
  }
  SECTION("INTERSECT ALL")
  {
    auto const plan = lower("SELECT sum(k) FROM ia INTERSECT ALL SELECT sum(k) FROM ib");
    require_replicate_plan(*plan, types, {{1, 0}, {0, 1}});
  }
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form preserves HUGEINT across aggregate and cast inputs",
                 "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::HUGEINT});
  SECTION("aggregate input first")
  {
    auto const plan = lower("SELECT sum(k) FROM ia INTERSECT ALL SELECT k::HUGEINT FROM ib");
    require_replicate_plan(*plan, types, {{1, 0}, {0, 1}});
  }
  SECTION("aggregate input second")
  {
    auto const plan = lower("SELECT k::HUGEINT FROM ia EXCEPT ALL SELECT sum(k) FROM ib");
    require_replicate_plan(*plan, types, {{1}, {-1}});
  }
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form whose CTE input differs from its body is accepted",
                 "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER});
  // Both definitions are wider than the body; "v, k" also puts a VARCHAR at its column 0.
  for (std::string const definition : {"k, v", "v, k"}) {
    INFO(definition);
    auto const plan =
      lower("SELECT k FROM ia INTERSECT ALL (WITH m AS MATERIALIZED (SELECT " + definition +
            " FROM ib) SELECT m1.k FROM m m1 JOIN m m2 ON m1.v = m2.v)");
    auto const chain = require_replicate_plan(*plan, types, {{1, 0}, {0, 1}});
    REQUIRE(chain.union_op.children[1]->children.size() == 1);
    CHECK(chain.union_op.children[1]->children[0]->type == SiriusPhysicalOperatorType::CTE);
  }
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form whose CTE input matches its body is accepted",
                 "[planner][set_operation][isolated_context]")
{
  auto const types =
    sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER, duckdb::LogicalType::VARCHAR});
  auto const plan = lower(
    "SELECT k, v FROM ia "
    "INTERSECT ALL "
    "(WITH m AS MATERIALIZED (SELECT k, v FROM ib) SELECT k, v FROM m)");
  auto const chain = require_replicate_plan(*plan, types, {{1, 0}, {0, 1}});
  REQUIRE(chain.union_op.children[1]->children.size() == 1);
  CHECK(chain.union_op.children[1]->children[0]->type == SiriusPhysicalOperatorType::CTE);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - an ALL form on a key DuckDB collates or normalizes is refused",
                 "[planner][set_operation][isolated_context]")
{
  SECTION("a VARCHAR column with a collation")
  {
    REQUIRE_THROWS_WITH(lower("SELECT s FROM icollated INTERSECT ALL SELECT s FROM icollated"),
                        ContainsSubstring("INTERSECT ALL on column 0"));
  }
  SECTION("a plain VARCHAR column under a default collation")
  {
    sirius::test::scoped_sirius_setting const nocase{*con, "default_collation", "nocase"};
    REQUIRE_THROWS_WITH(lower("SELECT v FROM ia INTERSECT ALL SELECT v FROM ib"),
                        ContainsSubstring("INTERSECT ALL on column 0"));
  }
  SECTION("an INTERVAL column")
  {
    REQUIRE_THROWS_WITH(lower("SELECT i FROM iduration INTERSECT ALL SELECT i FROM iduration"),
                        ContainsSubstring("INTERSECT ALL on column 0 (INTERVAL): keys DuckDB "
                                          "compares through a collation or normalization"));
  }
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - EXCEPT ALL lowers to one signed tag sum and clamped copies",
                 "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER});
  auto const plan  = lower("SELECT k FROM ia EXCEPT ALL SELECT k FROM ib");
  auto const chain = require_replicate_plan(*plan, types, {{1}, {-1}});

  // copies = CASE WHEN s > 0 THEN s ELSE 0 END over the sum at column 1.
  auto const& copies = *chain.count_projection.select_list[1];
  REQUIRE(copies.holds<sirius::ast::case_expr>());
  auto const& case_expr = copies.get<sirius::ast::case_expr>();
  REQUIRE(case_expr.cases.size() == 1);
  REQUIRE(case_expr.cases[0].when_->holds<sirius::ast::comparison>());
  auto const& when = case_expr.cases[0].when_->get<sirius::ast::comparison>();
  CHECK(when.op == sirius::comparison_type::gt);
  require_reference_to(*when.left, 1);
  require_constant(*when.right, std::int64_t{0});
  require_reference_to(*case_expr.cases[0].then_, 1);
  require_constant(*case_expr.else_, std::int64_t{0});
}

TEST_CASE_METHOD(
  set_operation_lowering_fixture,
  "set_operation - INTERSECT lowers to a null-safe SEMI hash join over deduplicated inputs",
  "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER});
  auto const plan  = lower("SELECT k FROM ia INTERSECT SELECT k FROM ib");
  auto& join       = require_distinct_set_operation_plan(*plan, duckdb::JoinType::SEMI, types);
  REQUIRE(join.conditions.size() == 1);
  require_null_safe_column_key(join.conditions[0], 0, types[0]);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - INTERSECT keys every column in column order",
                 "[planner][set_operation][isolated_context]")
{
  auto const types =
    sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER, duckdb::LogicalType::VARCHAR});
  auto const plan = lower("SELECT k, v FROM ia INTERSECT SELECT k, v FROM ib");
  auto& join      = require_distinct_set_operation_plan(*plan, duckdb::JoinType::SEMI, types);
  REQUIRE(join.conditions.size() == 2);
  require_null_safe_column_key(join.conditions[0], 0, types[0]);
  require_null_safe_column_key(join.conditions[1], 1, types[1]);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - INTERSECT plans both inputs at the common super-type",
                 "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::BIGINT});
  auto const plan  = lower("SELECT k FROM ia INTERSECT SELECT k FROM iwide");
  auto& join       = require_distinct_set_operation_plan(*plan, duckdb::JoinType::SEMI, types);
  REQUIRE(join.conditions.size() == 1);
  require_null_safe_column_key(join.conditions[0], 0, types[0]);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - a distinct form uses its CTE input's consumer schema",
                 "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER});
  for (std::string const keyword : {"EXCEPT", "INTERSECT"}) {
    INFO(keyword);
    // The CTE materializes two columns but its consumer emits just k.
    auto const plan      = lower("SELECT k FROM ia " + keyword +
                            " (WITH m AS MATERIALIZED (SELECT k, v FROM ib) "
                                 "SELECT m1.k FROM m m1 JOIN m m2 ON m1.v = m2.v)");
    auto const join_type = keyword == "EXCEPT" ? duckdb::JoinType::ANTI : duckdb::JoinType::SEMI;
    auto& join           = require_distinct_set_operation_plan(*plan, join_type, types);
    CHECK(join.children[1]->children[0]->type == SiriusPhysicalOperatorType::CTE);
  }
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - a CTE input whose definition matches its body is accepted",
                 "[planner][set_operation][isolated_context]")
{
  auto const types =
    sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER, duckdb::LogicalType::VARCHAR});
  auto const plan = lower(
    "SELECT k, v FROM ia "
    "INTERSECT "
    "(WITH m AS MATERIALIZED (SELECT k, v FROM ib) SELECT k, v FROM m)");
  auto& join = require_distinct_set_operation_plan(*plan, duckdb::JoinType::SEMI, types);
  CHECK(join.children[1]->children[0]->type == SiriusPhysicalOperatorType::CTE);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - right-only logical child collation is refused",
                 "[planner][set_operation][setop_child_collation][isolated_context]")
{
  std::string const keyword = GENERATE("EXCEPT", "INTERSECT");
  bool const setop_all      = GENERATE(false, true);
  INFO(keyword << (setop_all ? " ALL" : " distinct"));
  planning_scope const scope(*con);
  auto plan = sirius::test::extract_logical_plan_sirius_order(
                *con->context, "SELECT v FROM ia " + keyword + " ALL SELECT s FROM icollated")
                .logical_plan;
  auto* set_operation = find_set_operation(*plan);
  REQUIRE(set_operation != nullptr);
  REQUIRE(set_operation->types.size() == 1);
  REQUIRE(set_operation->children.size() == 2);
  REQUIRE(set_operation->children[0]->types.size() == 1);
  REQUIRE(set_operation->children[1]->types.size() == 1);
  REQUIRE(duckdb::StringType::GetCollation(set_operation->types[0]).empty());
  REQUIRE(duckdb::StringType::GetCollation(set_operation->children[0]->types[0]).empty());
  REQUIRE(duckdb::StringType::GetCollation(set_operation->children[1]->types[0]) == "NOCASE");
  set_operation->setop_all = setop_all;

  set_operation_planner generator(*con->context);
  REQUIRE_THROWS_WITH(
    generator.create_plan(*set_operation),
    ContainsSubstring("keys DuckDB compares through a collation or normalization"));
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - INTERSECT on a key DuckDB collates is refused",
                 "[planner][set_operation][isolated_context]")
{
  SECTION("a VARCHAR column with a collation")
  {
    REQUIRE_THROWS_WITH(lower("SELECT s FROM icollated INTERSECT SELECT s FROM icollated"),
                        ContainsSubstring("INTERSECT on column 0"));
  }
  SECTION("a plain VARCHAR column under a default collation")
  {
    sirius::test::scoped_sirius_setting const nocase{*con, "default_collation", "nocase"};
    REQUIRE_THROWS_WITH(lower("SELECT v FROM ia INTERSECT SELECT v FROM ib"),
                        ContainsSubstring("INTERSECT on column 0"));
  }
  SECTION("an INTERVAL column")
  {
    REQUIRE_THROWS_WITH(lower("SELECT i FROM iduration INTERSECT SELECT i FROM iduration"),
                        ContainsSubstring("INTERSECT on column 0"));
  }
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - INTERSECT on a nested key is refused",
                 "[planner][set_operation][isolated_context]")
{
  REQUIRE_THROWS_WITH(lower("SELECT l FROM ilist INTERSECT SELECT l FROM ilist"),
                      ContainsSubstring("nested column operation on column 'column 0'"));
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - distinct forms preserve aggregate HUGEINT keys",
                 "[planner][set_operation][isolated_context]")
{
  auto const types     = sirius::from_duckdb_vec({duckdb::LogicalType::HUGEINT});
  auto const intersect = lower("SELECT sum(k) FROM ia INTERSECT SELECT sum(k) FROM ib");
  require_set_operation_join(*intersect, duckdb::JoinType::SEMI, types);
  auto const except = lower("SELECT sum(k) FROM ia EXCEPT SELECT sum(k) FROM ib");
  require_set_operation_join(*except, duckdb::JoinType::ANTI, types);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - a distinct input is not deduplicated again",
                 "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER});
  for (std::string const distinct : {"SELECT DISTINCT k FROM ia", "SELECT k FROM ia GROUP BY k"}) {
    INFO(distinct);
    auto const plan = lower(distinct + " INTERSECT SELECT k FROM ib");
    auto& join      = require_set_operation_join(*plan, duckdb::JoinType::SEMI, types);
    CHECK_FALSE(subtree_contains(require_full_row_dedup(*join.children[0], types),
                                 SiriusPhysicalOperatorType::HASH_GROUP_BY));
    require_full_row_dedup(*join.children[1], types);
  }
}

TEST_CASE_METHOD(
  set_operation_lowering_fixture,
  "set_operation - EXCEPT lowers to a null-safe ANTI hash join over deduplicated inputs",
  "[planner][set_operation][isolated_context]")
{
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER});
  auto const plan  = lower("SELECT k FROM ia EXCEPT SELECT k FROM ib");
  auto& join       = require_distinct_set_operation_plan(*plan, duckdb::JoinType::ANTI, types);
  REQUIRE(join.conditions.size() == 1);
  require_null_safe_column_key(join.conditions[0], 0, types[0]);
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - EXCEPT keeps its left input on the probe side",
                 "[planner][set_operation][isolated_context]")
{
  // Input 0 stays on the probe side whatever the inputs' estimated sizes.
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER});
  {
    auto const plan = lower("SELECT k FROM ia EXCEPT SELECT k FROM ib WHERE k > 2");
    auto& join      = require_distinct_set_operation_plan(*plan, duckdb::JoinType::ANTI, types);
    CHECK(scanned_table(*join.children[0]) == "ia");
    CHECK(scanned_table(*join.children[1]) == "ib");
  }
  {
    auto const plan = lower("SELECT k FROM ib WHERE k > 2 EXCEPT SELECT k FROM ia");
    auto& join      = require_distinct_set_operation_plan(*plan, duckdb::JoinType::ANTI, types);
    CHECK(scanned_table(*join.children[0]) == "ib");
    CHECK(scanned_table(*join.children[1]) == "ia");
  }
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - EXCEPT keeps a statically empty right input as the build side",
                 "[planner][set_operation][isolated_context]")
{
  // DuckDB folds an empty INTERSECT input away but keeps the EXCEPT node.
  auto const types = sirius::from_duckdb_vec({duckdb::LogicalType::INTEGER});
  auto const plan  = lower("SELECT k FROM ia EXCEPT SELECT k FROM ib WHERE false");
  auto& join       = require_distinct_set_operation_plan(*plan, duckdb::JoinType::ANTI, types);
  CHECK(subtree_contains(*join.children[1], SiriusPhysicalOperatorType::EMPTY_RESULT));
  CHECK(scanned_table(*join.children[0]) == "ia");
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - shared hash join settings reach both planner paths",
                 "[planner][set_operation][hash_join_options][isolated_context]")
{
  bool const runtime_distinct = GENERATE(false, true);
  sirius::test::scoped_sirius_setting const distinct_setting{
    *con, "enable_runtime_distinct_build_probe", runtime_distinct};
  sirius::test::scoped_sirius_setting const budget_setting{
    *con, "max_build_probe_resident_bytes", std::uint64_t{65536}};
  sirius::test::scoped_sirius_setting const mark_setting{
    *con, "mark_join_build_switch_ratio", std::uint64_t{2}};
  for (auto const* sql : {"SELECT ia.k FROM ia JOIN ib ON ia.k = ib.k",
                          "SELECT k FROM ia EXCEPT SELECT k FROM ib",
                          "SELECT k FROM ia INTERSECT SELECT k FROM ib"}) {
    INFO(sql);
    planning_scope const scope(*con);
    auto logical = sirius::test::extract_logical_plan_sirius_order(*con->context, sql).logical_plan;
    set_operation_planner generator(*con->context);
    auto physical  = generator.create_plan(std::move(logical));
    auto find_join = [](auto&& self, sirius_physical_operator& node) -> sirius_physical_hash_join* {
      if (node.type == SiriusPhysicalOperatorType::HASH_JOIN) {
        return &node.Cast<sirius_physical_hash_join>();
      }
      for (auto& child : node.children) {
        if (auto* join = self(self, *child)) { return join; }
      }
      return nullptr;
    };
    auto* join = find_join(find_join, *physical);
    REQUIRE(join != nullptr);
    CHECK(join->runtime_distinct_build_probe == runtime_distinct);
    CHECK(join->max_build_probe_resident_bytes == 65536);
    CHECK(join->mark_join_build_switch_ratio == 2.0);
  }
}

TEST_CASE_METHOD(set_operation_lowering_fixture,
                 "set_operation - Sirius refusals preserve earlier scan decline provenance",
                 "[planner][set_operation][sirius_planner_refusal][isolated_context]")
{
  bool const prior_decline = GENERATE(false, true);
  planning_scope const scope(*con);
  auto logical = sirius::test::extract_logical_plan_sirius_order(
                   *con->context, "SELECT k FROM ia UNION ALL SELECT k FROM ib")
                   .logical_plan;
  auto* set_operation = find_set_operation(*logical);
  REQUIRE(set_operation != nullptr);
  set_operation->allow_out_of_order = false;
  set_operation_planner generator(*con->context);
  auto const reason       = sirius::op::scan::verdict_reason::native_type_nested;
  auto const reason_index = static_cast<std::size_t>(reason);
  auto const before       = sirius::test::get_transparent_execution_stats(*con);
  if (prior_decline) {
    generator.contract_provenance.first_pre_decline = {reason, "earlier scan refusal"};
    CHECK_THROWS_WITH(generator.create_plan(std::move(logical)),
                      ContainsSubstring("earlier scan refusal"));
  } else {
    CHECK_THROWS_AS(generator.create_plan(std::move(logical)), sirius::not_implemented_exception);
  }
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.semantic_declines[reason_index] ==
        before.semantic_declines[reason_index] + (prior_decline ? 1 : 0));
}
