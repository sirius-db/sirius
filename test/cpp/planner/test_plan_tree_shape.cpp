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
 * @file test_plan_tree_shape.cpp
 * @brief Invariants of the physical plan tree after `create_plan` runs
 *        `insert_gpu_pipeline_operators` + `set_parent_ops`: scan leaves are replaced by
 *        GPU_SCAN, joins/aggregates/sorts carry their CONCAT/PARTITION/MERGE wrap chains, and
 *        every operator's `_parent_op` matches its position in the final tree.
 */

#include "core_functions/aggregate/distributive_functions.hpp"
#include "expression/aggregate_id.hpp"
#include "expression/ast/aggregate.hpp"
#include "utils/test_physical_operator.hpp"

#include <duckdb/main/settings.hpp>
// Reaching a join operator through these headers instantiates `vector<join_condition>`'s
// destructor, which needs the AST node definition.
#include "expression/ast/node.hpp"
#include "expression/ast/reference.hpp"
#include "expression/join_condition.hpp"
#include "helper/type_conversions.hpp"
#include "op/dynamic_filter/dynamic_filter_publish_plan.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/scan/sirius_physical_dynamic_filter.hpp"
#include "op/sirius_physical_column_data_scan.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_cte.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_limit.hpp"
#include "op/sirius_physical_nested_loop_join.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_sort_key_sample.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "op/sirius_physical_window.hpp"
#include "pipeline/sirius_pipeline_converter.hpp"  // IWYU pragma: keep
#include "planner/delim_cte_proof.hpp"
#include "planner/gpu_admission.hpp"
#include "planner/mark_join_conversion.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "utils/log_test_utils.hpp"
#include "utils/pipeline_conversion_test_utils.hpp"
#include "utils/scoped_sirius_setting.hpp"
#include "utils/sirius_test_env.hpp"

#include <cudf/types.hpp>

#include <catch.hpp>
#include <duckdb/catalog/catalog.hpp>
#include <duckdb/common/vector_operations/unary_executor.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/function/aggregate/distributive_functions.hpp>
#include <duckdb/function/create_sort_key.hpp>
#include <duckdb/function/scalar/generic_functions.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/optimizer/cte_filter_pusher.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parsed_data/create_aggregate_function_info.hpp>
#include <duckdb/parser/parsed_data/create_scalar_function_info.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_aggregate_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_function_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <duckdb/planner/operator/logical_cteref.hpp>
#include <duckdb/planner/operator/logical_dummy_scan.hpp>
#include <duckdb/planner/operator/logical_expression_get.hpp>
#include <duckdb/planner/operator/logical_filter.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_materialized_cte.hpp>
#include <duckdb/planner/operator/logical_order.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <duckdb/planner/operator/logical_set_operation.hpp>
#include <duckdb/planner/planner.hpp>
#include <duckdb/transaction/meta_transaction.hpp>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

using namespace duckdb;

using sirius::op::sirius_physical_operator;
using sirius::op::SiriusPhysicalOperatorType;

namespace {

/// RAII on-disk DuckDB path: the GPU-native seq_scan ingestible refuses non-single-file
/// block managers, so these tests need an on-disk database rather than :memory:.
class scoped_temp_db_path {
 public:
  scoped_temp_db_path()
  {
    char tmpl[] = "/tmp/sirius_plan_tree_shape_XXXXXX";
    int fd      = ::mkstemp(tmpl);
    REQUIRE(fd >= 0);
    ::close(fd);
    ::unlink(tmpl);
    _path = tmpl;
  }

  ~scoped_temp_db_path()
  {
    if (!_path.empty()) {
      std::remove(_path.c_str());
      std::remove((_path + ".wal").c_str());
    }
  }

  scoped_temp_db_path(const scoped_temp_db_path&)            = delete;
  scoped_temp_db_path& operator=(const scoped_temp_db_path&) = delete;

  const std::string& path() const { return _path; }

 private:
  std::string _path;
};

/// Generate a Sirius physical plan from a SQL query string. Throws on any failure (after
/// rolling back and restoring the optimizer settings) so a planner regression fails the
/// test instead of silently skipping it. `also_disabled` adds case-specific optimizer exclusions.
/// As in production, the generator gets the CTE reader proofs that Sirius's optimizer hooks
/// captured with the plan, unless `with_cte_reader_proofs` is false. `inspect_logical`, when set,
/// sees the optimized logical plan the generator receives. `before_planning`, when set, runs on the
/// generator and that plan just before planning starts.
duckdb::unique_ptr<sirius_physical_operator> generate_sirius_plan(
  Connection& con,
  const std::string& query,
  const std::vector<OptimizerType>& also_disabled                      = {},
  bool pre_resolve                                                     = true,
  std::string* logical_plan_text                                       = nullptr,
  bool with_cte_reader_proofs                                          = true,
  std::function<void(LogicalOperator const&)> const& inspect_logical   = {},
  std::function<void(sirius::planner::sirius_physical_plan_generator&,
                     duckdb::LogicalOperator&)> const& before_planning = {})
{
  auto& context = *con.context;

  auto original_disabled = DBConfig::GetConfig(context).options.disabled_optimizers;
  auto& disabled         = DBConfig::GetConfig(context).options.disabled_optimizers;
  // STATISTICS_PROPAGATION is disabled only for this shape-sensitive suite: on these toy tables it
  // changes plans asserted below (the SIP and shared-CTE cases lose their dynamic-filter wiring).
  disabled.insert(OptimizerType::IN_CLAUSE);
  disabled.insert(OptimizerType::COMPRESSED_MATERIALIZATION);
  disabled.insert(OptimizerType::STATISTICS_PROPAGATION);
  for (auto const optimizer : also_disabled) {
    disabled.insert(optimizer);
  }

  con.Query("BEGIN TRANSACTION");

  duckdb::unique_ptr<sirius_physical_operator> result;
  try {
    Parser parser(context);
    parser.ParseQuery(query);
    REQUIRE(!parser.statements.empty());

    Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);

    auto plan = std::move(planner.plan);

    if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(context)) {
      Optimizer optimizer(*planner.binder, context);
      plan = optimizer.Optimize(std::move(plan));
    }
    std::shared_ptr<sirius::planner::delim_cte_proofs const> cte_reader_proofs;
    if (auto state = duckdb::get_sirius_connection_state(context)) {
      cte_reader_proofs = state->take_captured_cte_reader_proofs_if_current();
      state->clear_captured_plan();
    }

    // Production hands the generator an unresolved plan; the MARK-join conversion needs that.
    if (pre_resolve) {
      plan->ResolveOperatorTypes();

      ColumnBindingResolver resolver;
      duckdb::ColumnBindingResolver verifier(true);
      verifier.VisitOperator(*plan);
      resolver.VisitOperator(*plan);
    }

    if (logical_plan_text) { *logical_plan_text = plan->ToString(); }
    if (inspect_logical) { inspect_logical(*plan); }
    sirius::planner::sirius_physical_plan_generator gen(context);
    if (with_cte_reader_proofs) { gen.cte_reader_proofs = std::move(cte_reader_proofs); }
    if (before_planning) { before_planning(gen, *plan); }
    result = gen.create_plan(std::move(plan));
  } catch (...) {
    con.Query("ROLLBACK");
    DBConfig::GetConfig(context).options.disabled_optimizers = original_disabled;
    throw;
  }

  con.Query("COMMIT");
  DBConfig::GetConfig(context).options.disabled_optimizers = original_disabled;
  return result;
}

/// Visit every operator in the tree.
template <typename Fn>
void for_each_operator(sirius_physical_operator* root, const Fn& fn)
{
  if (!root) { return; }
  fn(root);
  for (auto& child : root->children) {
    for_each_operator(child.get(), fn);
  }
}

std::vector<sirius_physical_operator*> collect(sirius_physical_operator* root,
                                               SiriusPhysicalOperatorType type)
{
  std::vector<sirius_physical_operator*> out;
  for_each_operator(root, [&](sirius_physical_operator* op) {
    if (op->type == type) { out.push_back(op); }
  });
  return out;
}

sirius_physical_operator* find_first(sirius_physical_operator* root,
                                     SiriusPhysicalOperatorType type)
{
  auto all = collect(root, type);
  return all.empty() ? nullptr : all.front();
}

bool contains(sirius_physical_operator* root, const sirius_physical_operator* target)
{
  bool found = false;
  for_each_operator(root, [&](sirius_physical_operator* op) {
    if (op == target) { found = true; }
  });
  return found;
}

/// Render the tree for failure diagnostics.
void tree_to_string(sirius_physical_operator* root, int depth, std::ostringstream& out)
{
  if (!root) { return; }
  out << std::string(static_cast<size_t>(depth) * 2, ' ')
      << sirius::op::SiriusPhysicalOperatorToString(root->type) << "\n";
  for (auto& child : root->children) {
    tree_to_string(child.get(), depth + 1, out);
  }
}

std::string tree_to_string(sirius_physical_operator* root)
{
  std::ostringstream out;
  tree_to_string(root, 0, out);
  return out.str();
}

duckdb::unique_ptr<duckdb::Expression> untranslatable_table_filter_expression()
{
  auto expression = duckdb::make_uniq<duckdb::BoundFunctionExpression>(
    duckdb::BoundScalarFunction(duckdb::ScalarFunction("sirius_unmapped_filter",
                                                       {duckdb::LogicalType::BIGINT},
                                                       duckdb::LogicalType::BOOLEAN,
                                                       nullptr)),
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>{},
    nullptr);
  expression->GetChildrenMutable().push_back(
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BIGINT, 0));
  return expression;
}

/// Every operator's `_parent_op` must equal its position in the final tree. A CTE's consumer
/// child (`children[1]`) inherits the CTE's parent because that child produces the CTE's output.
void require_parent_links(sirius_physical_operator* op, sirius_physical_operator* expected_parent)
{
  REQUIRE(op != nullptr);
  INFO("operator " << sirius::op::SiriusPhysicalOperatorToString(op->type));
  CHECK(op->get_parent_op() == expected_parent);
  if (op->type == SiriusPhysicalOperatorType::CTE) {
    REQUIRE(op->children.size() == 2);
    require_parent_links(op->children[0].get(), op);
    require_parent_links(op->children[1].get(), expected_parent);
    return;
  }
  for (auto& child : op->children) {
    require_parent_links(child.get(), op);
  }
}

/// Assert `op` is a CONCAT -> PARTITION join-child wrap with the given build role, both
/// pointing at `join` as their downstream consumer. Returns the PARTITION's child (the
/// original wrapped subtree root).
sirius_physical_operator* require_join_child_wrap(sirius_physical_operator* op,
                                                  sirius_physical_operator* join,
                                                  bool is_build)
{
  REQUIRE(op != nullptr);
  REQUIRE(op->type == SiriusPhysicalOperatorType::CONCAT);
  CHECK(join->children[is_build ? 1 : 0].get() == op);
  CHECK(join->input_port_for(*op) == (is_build ? "build" : "default"));

  REQUIRE(op->children.size() == 1);
  auto* partition = op->children[0].get();
  REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
  CHECK(partition->Cast<sirius::op::sirius_physical_partition>().exchange() != nullptr);

  REQUIRE(partition->children.size() == 1);
  return partition->children[0].get();
}

/// The chain every DISTINCT shape without a carried column shares: one HASH_GROUP_BY with an empty
/// aggregate list, wrapped as insert_gpu_pipeline_operators wraps a GROUP BY. Returns the
/// HASH_GROUP_BY so each caller can assert its own key layout.
sirius::op::sirius_physical_grouped_aggregate* require_distinct_wrap_chain(
  sirius_physical_operator* plan)
{
  auto* merge = find_first(plan, SiriusPhysicalOperatorType::MERGE_GROUP_BY);
  REQUIRE(merge != nullptr);
  REQUIRE(merge->children.size() == 1);

  auto* partition = merge->children[0].get();
  REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
  CHECK(partition->Cast<sirius::op::sirius_physical_partition>().exchange() != nullptr);
  REQUIRE(partition->children.size() == 1);

  auto* hgb = partition->children[0].get();
  REQUIRE(hgb->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
  auto& aggregate = hgb->Cast<sirius::op::sirius_physical_grouped_aggregate>();
  CHECK(aggregate.aggregate_slots.empty());
  CHECK(aggregate.cudf_aggregates.empty());
  CHECK(aggregate.cudf_aggregate_idx.empty());
  CHECK_FALSE(aggregate.has_avg);
  CHECK_FALSE(aggregate.has_count_distinct);
  CHECK(aggregate.grouping_sets.empty());
  return &aggregate;
}

class dynamic_filter_switch_guard {
 public:
  dynamic_filter_switch_guard(Connection& con, bool enabled)
    : _state(con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state"))
  {
    REQUIRE(_state != nullptr);
    auto& params                 = _state->get_config().get_operator_params();
    _original                    = params.enable_dynamic_filter;
    params.enable_dynamic_filter = enabled;
  }

  ~dynamic_filter_switch_guard()
  {
    _state->get_config().get_operator_params().enable_dynamic_filter = _original;
  }

  dynamic_filter_switch_guard(const dynamic_filter_switch_guard&)            = delete;
  dynamic_filter_switch_guard& operator=(const dynamic_filter_switch_guard&) = delete;

 private:
  duckdb::shared_ptr<duckdb::SiriusContext> _state;
  bool _original = true;
};

/// Sets `admission_bytes_per_gpu` in the engine configuration for a scope.
class admission_target_guard {
 public:
  admission_target_guard(Connection& con, uint64_t bytes_per_gpu)
    : _state(con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state"))
  {
    REQUIRE(_state != nullptr);
    auto& params                   = _state->get_config().get_operator_params();
    _original                      = params.admission_bytes_per_gpu;
    params.admission_bytes_per_gpu = bytes_per_gpu;
  }

  ~admission_target_guard()
  {
    _state->get_config().get_operator_params().admission_bytes_per_gpu = _original;
  }

  admission_target_guard(const admission_target_guard&)            = delete;
  admission_target_guard& operator=(const admission_target_guard&) = delete;

  /// The engine's operator parameters with the target set.
  [[nodiscard]] sirius::operator_params params() const
  {
    return _state->get_config().get_operator_params();
  }

 private:
  duckdb::shared_ptr<duckdb::SiriusContext> _state;
  uint64_t _original = 0;
};

struct plan_tree_shape_fixture {
  plan_tree_shape_fixture()
  {
    auto cfg = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" / "data" /
               "minimal.yaml";
    db  = sirius::test::open_sirius_db(_db_path.path().c_str(), cfg);
    con = std::make_unique<Connection>(*db);

    // big_left is larger so the optimizer keeps small_right as the build side.
    con->Query("CREATE TABLE big_left (id INTEGER, val INTEGER)");
    con->Query(
      "INSERT INTO big_left VALUES (0,0),(1,3),(2,6),(3,9),(4,12),(5,15),(6,18),(7,21),(8,24),"
      "(9,27),(10,30),(11,33),(12,36),(13,39),(14,42),(15,45),(16,48),(17,51),(18,54),(19,57)");
    con->Query("CREATE TABLE small_right (rid INTEGER, other INTEGER)");
    con->Query("INSERT INTO small_right VALUES (0, 0), (1, 1)");
    con->Query("CREATE TABLE decimal_values (amount DECIMAL(15,2))");
    con->Query("INSERT INTO decimal_values VALUES (1.00), (2.50), (3.75)");

    // Complete a left-deep join whose outer probe key comes from the inner build side.
    con->Query("CREATE TABLE small_c (ckey INTEGER, cother INTEGER)");
    con->Query("INSERT INTO small_c VALUES (0, 0), (1, 1)");

    // parts/items carry TPC-H q17's shape: a correlated aggregate over the fact side of a
    // filtered join, with 20 items per part. The filter on the outer rows keeps DuckDB's delim
    // CTE in the plan.
    con->Query("CREATE TABLE parts (pk INTEGER, pname VARCHAR)");
    con->Query("INSERT INTO parts SELECT range, concat('p', range % 3) FROM range(500)");
    con->Query("CREATE TABLE items (fk INTEGER, qty INTEGER)");
    con->Query("INSERT INTO items SELECT range % 500, range * 7 % 23 FROM range(10000)");
  }

  // Declared before db/con so the backing file outlives the database.
  scoped_temp_db_path _db_path;
  std::unique_ptr<DuckDB> db;
  std::unique_ptr<Connection> con;
};

}  // namespace

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - admission sizes a scan from the hint the generator stamps",
                 "[plan_tree_shape][gpu_admission][isolated_context]")
{
  constexpr uint64_t rows = 20000;
  // `name` is 12 bytes and `note` 400: neither is the 32 bytes assumed for a string column.
  REQUIRE_FALSE(
    con->Query("CREATE TABLE admission_wide (id BIGINT, name VARCHAR, flag INTEGER, note VARCHAR)")
      ->HasError());
  REQUIRE_FALSE(con
                  ->Query("INSERT INTO admission_wide SELECT range, repeat('n', 12), range % 7, "
                          "repeat('x', 400) FROM range(20000)")
                  ->HasError());

  // The fixture has one GPU, where the generator collects hints only when DEBUG logging is on.
  sirius::test::scoped_recording_log_sink debug_log("debug");
  admission_target_guard target(*con, 4ULL << 20);

  // The output is not in the table's column order, and `note` is read only for the filter.
  auto plan = generate_sirius_plan(
    *con, "SELECT name, id FROM admission_wide WHERE note = '" + std::string(400, 'x') + "'");
  INFO(tree_to_string(plan.get()));
  auto gpu_scans = collect(plan.get(), SiriusPhysicalOperatorType::GPU_SCAN);
  REQUIRE(gpu_scans.size() == 1);
  auto* scan = dynamic_cast<sirius::op::scan::sirius_gpu_scan_operator*>(gpu_scans.front());
  REQUIRE(scan != nullptr);

  auto const hint = scan->admission_hint();
  CHECK(hint.unfiltered_rows == std::optional<uint64_t>{rows});
  // Each output column has the width of its own table column: the string's 12 bytes and an
  // offset, and nothing for the BIGINT.
  REQUIRE(scan->types.size() == 2);
  REQUIRE(hint.column_widths.size() == 2);
  for (std::size_t i = 0; i < scan->types.size(); ++i) {
    if (scan->types[i].is_varchar()) {
      CHECK(hint.column_widths[i] == std::optional<uint64_t>{12 + 4});
    } else {
      CHECK_FALSE(hint.column_widths[i].has_value());
    }
  }
  REQUIRE(hint.filter_only_columns.size() == 1);
  CHECK(hint.filter_only_columns[0].type.is_varchar());
  CHECK(hint.filter_only_columns[0].width == std::optional<uint64_t>{400 + 4});

  // With the hint: 20000 rows of 8 + 16 + 404 bytes, 8.2 MiB, which is three GPUs at 4 MiB each.
  const std::vector<int> candidates{0, 1, 2, 3};
  auto const params = target.params();
  CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, params) == std::vector<int>{0, 1, 2});
  // Without it: the planner's filtered rows of 8 + 32 bytes, under 1 MiB, which is one GPU.
  scan->set_admission_hint({});
  CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, params) == std::vector<int>{0});
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - scan leaves are replaced by GPU_SCAN",
                 "[plan_tree_shape][isolated_context]")
{
  auto plan = generate_sirius_plan(*con, "SELECT val FROM big_left WHERE id > 5");
  INFO(tree_to_string(plan.get()));

  CHECK(collect(plan.get(), SiriusPhysicalOperatorType::TABLE_SCAN).empty());

  auto gpu_scans = collect(plan.get(), SiriusPhysicalOperatorType::GPU_SCAN);
  REQUIRE(!gpu_scans.empty());
  for (auto* scan : gpu_scans) {
    CHECK(scan->children.empty());
    CHECK(scan->declared_output_schema_is_runtime_schema());
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - a scan without a complete native carrier schema is rejected",
                 "[plan_tree_shape][isolated_context]")
{
  auto create = con->Query("CREATE TABLE mixed_schema (wide BIGINT, narrow DECIMAL(4,2))");
  REQUIRE(create);
  REQUIRE_FALSE(create->HasError());

  REQUIRE_THROWS_WITH(
    generate_sirius_plan(*con, "SELECT wide, narrow FROM mixed_schema"),
    Catch::Matchers::ContainsSubstring("GPU scan output column 1 (DECIMAL(4,2)) has no native cuDF "
                                       "carrier"));
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - materialized sources are replaced by GPU_VALUES",
                 "[plan_tree_shape][isolated_context]")
{
  auto require_gpu_values_source = [&](const std::string& query) {
    auto plan = generate_sirius_plan(*con, query);
    INFO(tree_to_string(plan.get()));

    auto gpu_values = collect(plan.get(), SiriusPhysicalOperatorType::GPU_VALUES);
    REQUIRE(gpu_values.size() == 1);
    CHECK(gpu_values.front()->children.empty());
  };

  // VALUES -> COLUMN_DATA_SCAN holding a materialized collection.
  require_gpu_values_source("VALUES (1), (2)");
  // No-table SELECT -> DUMMY_SCAN.
  require_gpu_values_source("SELECT 40 + 2");
  // Provably-empty scan -> EMPTY_RESULT.
  require_gpu_values_source("SELECT val FROM big_left WHERE 1 = 0");
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - join children are wrapped CONCAT -> PARTITION with roles",
                 "[plan_tree_shape][isolated_context]")
{
  auto plan =
    generate_sirius_plan(*con, "SELECT * FROM big_left l JOIN small_right r ON l.id = r.rid");
  INFO(tree_to_string(plan.get()));

  auto* hj = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
  REQUIRE(hj != nullptr);
  REQUIRE(hj->children.size() == 2);

  auto* probe_subtree = require_join_child_wrap(hj->children[0].get(), hj, /*is_build=*/false);
  auto* build_subtree = require_join_child_wrap(hj->children[1].get(), hj, /*is_build=*/true);

  // Each wrapped subtree bottoms out in the table's GPU_SCAN leaf.
  CHECK(find_first(probe_subtree, SiriusPhysicalOperatorType::GPU_SCAN) != nullptr);
  CHECK(find_first(build_subtree, SiriusPhysicalOperatorType::GPU_SCAN) != nullptr);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - SIP places a membership endpoint on a nested join's RHS "
                 "input",
                 "[plan_tree_shape][isolated_context]")
{
  // Preserve the left-deep shape and input sides. The outer probe key comes from the nested RHS,
  // so only SIP can place a target there.
  const std::string query =
    "SELECT * FROM big_left l JOIN small_right r ON l.id = r.rid "
    "JOIN small_c c ON r.other = c.ckey";
  const std::vector<OptimizerType> keep_shape{OptimizerType::JOIN_ORDER,
                                              OptimizerType::BUILD_SIDE_PROBE_SIDE,
                                              OptimizerType::OUTER_JOIN_SIMPLIFICATION};

  auto require_nested_join = [](sirius_physical_operator* plan) {
    auto joins = collect(plan, SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(joins.size() == 2);
    REQUIRE(joins[0]->children.size() == 2);
    REQUIRE(contains(joins[0]->children[0].get(), joins[1]));
    return joins[1];
  };

  auto require_rhs_endpoint = [&](const std::string& endpoint_query, JoinType expected_join_type) {
    auto plan = generate_sirius_plan(*con, endpoint_query, keep_shape);
    INFO(tree_to_string(plan.get()));

    auto* nested = require_nested_join(plan.get());
    auto joins   = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    auto const& targets =
      joins[0]->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan().probe_targets();
    REQUIRE(targets.size() == 1);
    CHECK(targets[0].route_class == sirius::op::dynamic_filter_route_class::scan);
    CHECK(targets[0].accepts_zone_map_filters);
    CHECK(std::none_of(targets.begin(), targets.end(), [](auto const& target) {
      return target.route_class == sirius::op::dynamic_filter_route_class::direct;
    }));

    REQUIRE(nested->Cast<sirius::op::sirius_physical_hash_join>().join_type == expected_join_type);

    auto* build_subtree =
      require_join_child_wrap(nested->children[1].get(), nested, /*is_build=*/true);
    REQUIRE(build_subtree != nullptr);
    REQUIRE(build_subtree->type == SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(build_subtree->children.size() == 1);
    CHECK(build_subtree->children[0]->type == SiriusPhysicalOperatorType::GPU_SCAN);

    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  };

  SECTION("filter on, unfiltered build: no endpoint wires anywhere")
  {
    // An unfiltered base-table build supplies no filter, opaque-build or semi-join evidence, and
    // any kind would arm discovery for both routes -- with none, no route wires.
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con, query, keep_shape);
    INFO(tree_to_string(plan.get()));

    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).empty());

    auto* inner = require_nested_join(plan.get());
    auto* build_subtree =
      require_join_child_wrap(inner->children[1].get(), inner, /*is_build=*/true);
    REQUIRE(build_subtree != nullptr);
    CHECK(build_subtree->type == SiriusPhysicalOperatorType::GPU_SCAN);

    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("filter off: no endpoint anywhere; the build wrap holds the bare scan")
  {
    dynamic_filter_switch_guard switch_off(*con, /*enabled=*/false);
    auto plan = generate_sirius_plan(*con, query, keep_shape);
    INFO(tree_to_string(plan.get()));

    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).empty());

    auto* inner = require_nested_join(plan.get());
    auto* build_subtree =
      require_join_child_wrap(inner->children[1].get(), inner, /*is_build=*/true);
    REQUIRE(build_subtree != nullptr);
    CHECK(build_subtree->type == SiriusPhysicalOperatorType::GPU_SCAN);

    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("filter on: equality semantics allow descent into a LEFT join's build input")
  {
    // The producing join's build filter (pushed into the small_c scan) supplies the required
    // evidence; holding back join reordering preserves the LEFT join.
    const std::string left_query =
      "SELECT * FROM big_left l LEFT JOIN small_right r ON l.id = r.rid "
      "JOIN small_c c ON r.other = c.ckey WHERE c.cother >= 0";

    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    require_rhs_endpoint(left_query, JoinType::LEFT);
  }

  SECTION("filter on: RIGHT and equality-safe OUTER joins admit build-input descent")
  {
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    require_rhs_endpoint(
      "SELECT * FROM big_left l RIGHT JOIN small_right r ON l.id = r.rid "
      "JOIN small_c c ON r.other = c.ckey WHERE c.cother >= 0",
      JoinType::RIGHT);
    require_rhs_endpoint(
      "SELECT * FROM big_left l FULL OUTER JOIN small_right r ON l.id = r.rid "
      "JOIN small_c c ON r.other = c.ckey WHERE c.cother >= 0",
      JoinType::OUTER);
  }

  SECTION("filter on: null-equal semantics block OUTER build-input descent")
  {
    // Pruning can turn an OUTER match into a NULL-padded row, which a null-equal producer could
    // accept. The build filter supplies evidence, leaving key admission as the blocking rule.
    const std::string null_equal_query =
      "SELECT * FROM big_left l FULL OUTER JOIN small_right r ON l.id = r.rid "
      "JOIN small_c c ON r.other IS NOT DISTINCT FROM c.ckey WHERE c.cother >= 0";

    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con, null_equal_query, keep_shape);
    INFO(tree_to_string(plan.get()));

    auto* nested = require_nested_join(plan.get());
    REQUIRE(nested->Cast<sirius::op::sirius_physical_hash_join>().join_type == JoinType::OUTER);
    auto* build_subtree =
      require_join_child_wrap(nested->children[1].get(), nested, /*is_build=*/true);
    REQUIRE(build_subtree != nullptr);
    CHECK(build_subtree->type == SiriusPhysicalOperatorType::GPU_SCAN);

    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("filter on: null-equal semantics block OUTER probe-input descent")
  {
    const std::string null_equal_query =
      "SELECT * FROM big_left l FULL OUTER JOIN small_right r ON l.id = r.rid "
      "JOIN small_c c ON l.id IS NOT DISTINCT FROM c.ckey WHERE c.cother >= 0";

    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con, null_equal_query, keep_shape);
    INFO(tree_to_string(plan.get()));

    auto* nested = require_nested_join(plan.get());
    REQUIRE(nested->Cast<sirius::op::sirius_physical_hash_join>().join_type == JoinType::OUTER);
    auto* probe_subtree =
      require_join_child_wrap(nested->children[0].get(), nested, /*is_build=*/false);
    REQUIRE(probe_subtree != nullptr);
    CHECK(probe_subtree->type == SiriusPhysicalOperatorType::GPU_SCAN);

    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("filter on: an aggregate-result key stops the descent at the group-by")
  {
    // The build filter arms discovery, but aggregate results cannot trace through HASH_GROUP_BY,
    // so the endpoint stays above the wrapped group-by chain and consumes merged rather than
    // partitioned batches.
    const std::string aggregate_key_query =
      "SELECT * FROM (SELECT rid, min(other) AS m FROM small_right GROUP BY rid) g "
      "JOIN small_c c ON g.m = c.ckey WHERE c.cother >= 0";

    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con, aggregate_key_query, keep_shape);
    INFO(tree_to_string(plan.get()));

    REQUIRE(find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY) != nullptr);

    auto endpoints = collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(endpoints.size() == 1);
    auto* endpoint = endpoints.front();

    // The endpoint must remain above the partitioned group-by chain.
    REQUIRE(endpoint->children.size() == 1);
    CHECK(endpoint->children[0]->type != SiriusPhysicalOperatorType::PARTITION);
    CHECK(endpoint->children[0]->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY);

    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("filter on, filtered build: the trace through the build block binds the scan route")
  {
    // Build-filter evidence lets the trace cross the inner build block and bind the small_right
    // scan. A scan binding takes precedence over a direct endpoint for the same key.
    const std::string filtered_build_query =
      "SELECT * FROM big_left l JOIN small_right r ON l.id = r.rid "
      "JOIN small_c c ON r.other = c.ckey WHERE c.cother >= 0";

    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con, filtered_build_query, keep_shape);
    INFO(tree_to_string(plan.get()));

    auto joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(joins.size() == 2);
    REQUIRE(joins[0]->children.size() == 2);
    REQUIRE(contains(joins[0]->children[0].get(), joins[1]));
    auto const& outer = joins[0]->Cast<sirius::op::sirius_physical_hash_join>();

    auto const& targets = outer.dynamic_filter_plan().probe_targets();
    REQUIRE(targets.size() == 1);
    CHECK(targets[0].route_class == sirius::op::dynamic_filter_route_class::scan);
    CHECK(targets[0].accepts_zone_map_filters);
    CHECK(std::none_of(targets.begin(), targets.end(), [](auto const& target) {
      return target.route_class == sirius::op::dynamic_filter_route_class::direct;
    }));

    auto* inner = joins[1];
    auto* build_subtree =
      require_join_child_wrap(inner->children[1].get(), inner, /*is_build=*/true);
    REQUIRE(build_subtree != nullptr);
    REQUIRE(build_subtree->type == SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(build_subtree->children.size() == 1);
    CHECK(build_subtree->children[0]->type == SiriusPhysicalOperatorType::GPU_SCAN);

    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  auto unbound_expected_targets = [&] {
    auto state = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(state != nullptr);
    return state->get_dynamic_filter_stats().snapshot().expected_targets_unbound;
  };
  auto require_single_scan_target = [](sirius_physical_operator* join) {
    auto const& targets =
      join->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan().probe_targets();
    REQUIRE(targets.size() == 1);
    CHECK(targets[0].route_class == sirius::op::dynamic_filter_route_class::scan);
  };

  SECTION("filter on, filtered outer build: the inner join publishes too")
  {
    // The outer join filters small_right, the inner join's unfiltered build side. That expected
    // filter is the inner join's evidence, so it filters big_left in turn.
    const std::string filtered_build_query =
      "SELECT * FROM big_left l JOIN small_right r ON l.id = r.rid "
      "JOIN small_c c ON r.other = c.ckey WHERE c.cother >= 0";

    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto const unbound_before = unbound_expected_targets();
    auto plan                 = generate_sirius_plan(*con, filtered_build_query, keep_shape);
    INFO(tree_to_string(plan.get()));

    auto* inner = require_nested_join(plan.get());
    require_single_scan_target(inner);
    // Only the join that depends on the expected filter is told to check that it arrived.
    auto joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    for (auto* join : joins) {
      auto const& keys =
        join->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan().admitted_keys();
      REQUIRE_FALSE(keys.empty());
      // The inner join's build is checked against small_right's row count; the outer's is not.
      CHECK((keys[0].expected_reduced_scan_rows != 0) == (join == inner));
    }
    auto* probe_subtree =
      require_join_child_wrap(inner->children[0].get(), inner, /*is_build=*/false);
    REQUIRE(probe_subtree->type == SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    CHECK(probe_subtree->children[0]->type == SiriusPhysicalOperatorType::GPU_SCAN);
    CHECK(unbound_expected_targets() == unbound_before);
  }

  SECTION("filter on, a prediction no join confirms is counted")
  {
    // Stand in for a join above that predicts a filter on small_right and then binds none: the
    // join below wires on that prediction alone, and planning reports the scan as unconfirmed.
    auto expect_filter_on_every_scan = [](sirius::planner::sirius_physical_plan_generator& gen,
                                          duckdb::LogicalOperator& plan) {
      std::function<void(duckdb::LogicalOperator&)> visit = [&](duckdb::LogicalOperator& op) {
        if (op.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
          gen.expected_filter_targets.push_back(&op.Cast<duckdb::LogicalGet>());
        }
        for (auto& child : op.children) {
          visit(*child);
        }
      };
      visit(plan);
    };
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto const unbound_before = unbound_expected_targets();
    auto plan                 = generate_sirius_plan(*con,
                                     "SELECT * FROM big_left l JOIN small_right r ON l.id = r.rid",
                                     keep_shape,
                                     /*pre_resolve=*/true,
                                     /*logical_plan_text=*/nullptr,
                                     /*with_cte_reader_proofs=*/true,
                                     /*inspect_logical=*/{},
                                     expect_filter_on_every_scan);
    INFO(tree_to_string(plan.get()));

    auto joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(joins.size() == 1);
    require_single_scan_target(joins[0]);
    CHECK(unbound_expected_targets() == unbound_before + 1);
  }

  SECTION("filter on, three joins: every level publishes")
  {
    con->Query("CREATE TABLE small_d (dkey INTEGER, dother INTEGER)");
    con->Query("INSERT INTO small_d VALUES (0, 0), (1, 1)");
    const std::string chain_query =
      "SELECT * FROM big_left l JOIN small_right r ON l.id = r.rid "
      "JOIN small_c c ON r.other = c.ckey JOIN small_d d ON c.cother = d.dkey "
      "WHERE d.dother >= 0";

    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto const unbound_before = unbound_expected_targets();
    auto plan                 = generate_sirius_plan(*con, chain_query, keep_shape);
    INFO(tree_to_string(plan.get()));

    auto joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(joins.size() == 3);
    for (auto* join : joins) {
      require_single_scan_target(join);
    }
    CHECK(unbound_expected_targets() == unbound_before);
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - scan-route discovery wires the probe scan's DYNAMIC_FILTER",
                 "[plan_tree_shape][isolated_context]")
{
  const std::vector<OptimizerType> keep_shape{OptimizerType::JOIN_ORDER,
                                              OptimizerType::BUILD_SIDE_PROBE_SIDE};

  SECTION("filtered build: the probe scan is wrapped in a DYNAMIC_FILTER")
  {
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con,
                                     "SELECT * FROM big_left l JOIN "
                                     "(SELECT * FROM small_right WHERE other % 2 = 0) r "
                                     "ON l.id = r.rid",
                                     keep_shape);
    INFO(tree_to_string(plan.get()));

    auto endpoints = collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(endpoints.size() == 1);
    REQUIRE(endpoints.front()->children.size() == 1);
    CHECK(endpoints.front()->children[0]->type == SiriusPhysicalOperatorType::GPU_SCAN);

    // The endpoint is on the probe side (children[0]).
    auto* hj = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(hj != nullptr);
    CHECK(contains(hj->children[0].get(), endpoints.front()));

    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("unfiltered build: no DYNAMIC_FILTER anywhere")
  {
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(
      *con, "SELECT * FROM big_left l JOIN small_right r ON l.id = r.rid", keep_shape);
    INFO(tree_to_string(plan.get()));

    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).empty());
  }

  SECTION("unfiltered aggregate build: no DYNAMIC_FILTER anywhere")
  {
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con,
                                     "SELECT * FROM big_left l JOIN "
                                     "(SELECT rid, count(*) c FROM small_right GROUP BY rid) r "
                                     "ON l.id = r.rid",
                                     keep_shape);
    INFO(tree_to_string(plan.get()));

    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).empty());
    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("filtered aggregate build: filter evidence still wires the scan route")
  {
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con,
                                     "SELECT * FROM big_left l JOIN "
                                     "(SELECT rid, count(*) c FROM small_right "
                                     " WHERE other % 2 = 0 GROUP BY rid) r "
                                     "ON l.id = r.rid",
                                     keep_shape);
    INFO(tree_to_string(plan.get()));

    auto* outer = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(outer != nullptr);
    auto const& targets =
      outer->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan().probe_targets();
    REQUIRE(targets.size() == 1);
    CHECK(targets.front().route_class == sirius::op::dynamic_filter_route_class::scan);

    auto endpoints = collect(outer->children[0].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(endpoints.size() == 1);
    REQUIRE(endpoints.front()->children.size() == 1);
    CHECK(endpoints.front()->children[0]->type == SiriusPhysicalOperatorType::GPU_SCAN);
    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("unfiltered join-output build: no outer dynamic filter is wired")
  {
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con,
                                     "SELECT * FROM big_left l JOIN "
                                     "(SELECT r.rid FROM small_right r JOIN small_c c "
                                     " ON r.other = c.ckey) j "
                                     "ON l.id = j.rid",
                                     keep_shape);
    INFO(tree_to_string(plan.get()));

    auto* outer = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(outer != nullptr);
    CHECK_FALSE(
      outer->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan().enabled());
    CHECK(collect(outer->children[0].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).empty());
    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("filtered join-output build: filter evidence still wires the outer scan route")
  {
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con,
                                     "SELECT * FROM big_left l JOIN "
                                     "(SELECT r.rid FROM small_right r JOIN small_c c "
                                     " ON r.other = c.ckey WHERE c.cother % 2 = 0) j "
                                     "ON l.id = j.rid",
                                     keep_shape);
    INFO(tree_to_string(plan.get()));

    auto* outer = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(outer != nullptr);
    auto const& targets =
      outer->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan().probe_targets();
    REQUIRE(targets.size() == 1);
    CHECK(targets.front().route_class == sirius::op::dynamic_filter_route_class::scan);

    auto endpoints = collect(outer->children[0].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(endpoints.size() == 1);
    REQUIRE(endpoints.front()->children.size() == 1);
    CHECK(endpoints.front()->children[0]->type == SiriusPhysicalOperatorType::GPU_SCAN);
    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("semi- or anti-join-output build: join evidence wires the outer scan route")
  {
    // No table here carries a filter; the build is reduced only by the SEMI or ANTI join.
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto const join_keyword = GENERATE(std::string("SEMI"), std::string("ANTI"));
    CAPTURE(join_keyword);
    auto plan = generate_sirius_plan(*con,
                                     "SELECT * FROM big_left l JOIN "
                                     "(SELECT r.rid FROM small_right r " +
                                       join_keyword +
                                       " JOIN small_c c "
                                       " ON r.other = c.ckey) j "
                                       "ON l.id = j.rid",
                                     keep_shape);
    INFO(tree_to_string(plan.get()));

    auto* outer = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(outer != nullptr);
    auto const& targets =
      outer->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan().probe_targets();
    REQUIRE(targets.size() == 1);
    CHECK(targets.front().route_class == sirius::op::dynamic_filter_route_class::scan);

    auto endpoints = collect(outer->children[0].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(endpoints.size() == 1);
    REQUIRE(endpoints.front()->children.size() == 1);
    CHECK(endpoints.front()->children[0]->type == SiriusPhysicalOperatorType::GPU_SCAN);
    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION(
    "a LIMIT between the join and the scan: the endpoint stays above the LIMIT, the scan "
    "stays bare")
  {
    // Filtering below LIMIT could change its rows, so the scan trace stops and the join-edge
    // endpoint wraps it.
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con,
                                     "SELECT * FROM (SELECT * FROM big_left LIMIT 15) l JOIN "
                                     "(SELECT * FROM small_right WHERE other % 2 = 0) r "
                                     "ON l.id = r.rid",
                                     keep_shape);
    INFO(tree_to_string(plan.get()));

    auto endpoints = collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(endpoints.size() == 1);
    REQUIRE(endpoints.front()->children.size() == 1);
    CHECK(endpoints.front()->children[0]->type ==
          SiriusPhysicalOperatorType::UNORDERED_STREAMING_LIMIT);

    auto* scan = find_first(endpoints.front(), SiriusPhysicalOperatorType::GPU_SCAN);
    REQUIRE(scan != nullptr);
    REQUIRE(scan->get_parent_op() != nullptr);
    CHECK(scan->get_parent_op()->type != SiriusPhysicalOperatorType::DYNAMIC_FILTER);
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - an opaque build arms the scan route",
                 "[plan_tree_shape][isolated_context]")
{
  // IsFiltering cannot inspect the CTE definition through its childless CTE_SCAN build, so
  // opaque-build evidence arms discovery.
  const std::string cte_query =
    "WITH r AS MATERIALIZED (SELECT rid FROM small_right WHERE other % 2 = 0) "
    "SELECT * FROM big_left l JOIN r ON l.id = r.rid";
  const std::vector<OptimizerType> keep_shape{OptimizerType::JOIN_ORDER,
                                              OptimizerType::BUILD_SIDE_PROBE_SIDE};

  SECTION("materialized-CTE build, filter on: the scan route wraps the probe scan")
  {
    dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
    auto plan = generate_sirius_plan(*con, cte_query, keep_shape);
    INFO(tree_to_string(plan.get()));

    auto endpoints = collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(endpoints.size() == 1);
    REQUIRE(endpoints.front()->children.size() == 1);
    CHECK(endpoints.front()->children[0]->type == SiriusPhysicalOperatorType::GPU_SCAN);

    auto* hj = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(hj != nullptr);
    REQUIRE(hj->children.size() == 2);
    auto* probe_subtree = require_join_child_wrap(hj->children[0].get(), hj, /*is_build=*/false);
    CHECK(contains(probe_subtree, endpoints.front()));

    auto const& targets =
      hj->Cast<sirius::op::sirius_physical_hash_join>().dynamic_filter_plan().probe_targets();
    REQUIRE(targets.size() == 1);
    CHECK(targets[0].route_class == sirius::op::dynamic_filter_route_class::scan);
    CHECK(targets[0].accepts_zone_map_filters);

    require_parent_links(plan.get(), /*expected_parent=*/nullptr);
  }

  SECTION("materialized-CTE build, filter off: no DYNAMIC_FILTER anywhere")
  {
    dynamic_filter_switch_guard switch_off(*con, /*enabled=*/false);
    auto plan = generate_sirius_plan(*con, cte_query, keep_shape);
    INFO(tree_to_string(plan.get()));

    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).empty());
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - native CTE deduplication preserves build-filter evidence",
                 "[plan_tree_shape][isolated_context][dynamic_filter][cte_dedup]")
{
  bool const enable_filter = GENERATE(false, true);
  // A per-connection SET: plans read the connection's operator-options snapshot, so writing the
  // shared config (dynamic_filter_switch_guard) no longer turns the filter off.
  sirius::test::scoped_sirius_setting filter_switch(*con, "enable_dynamic_filter", enable_filter);
  auto plan = generate_sirius_plan(
    *con,
    "SELECT i.qty FROM items i JOIN parts p ON p.pk = i.fk WHERE p.pname = 'p1' "
    "AND i.qty < (SELECT 2 * AVG(i2.qty) FROM items i2 WHERE i2.fk = p.pk)");
  INFO(tree_to_string(plan.get()));

  REQUIRE(find_first(plan.get(), SiriusPhysicalOperatorType::CTE) != nullptr);

  auto skip_projections = [](sirius_physical_operator* op) {
    while (op->type == SiriusPhysicalOperatorType::PROJECTION) {
      REQUIRE(op->children.size() == 1);
      op = op->children[0].get();
    }
    return op;
  };
  std::size_t dedup_builds = 0;
  for (auto* node : collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN)) {
    auto& join = node->Cast<sirius::op::sirius_physical_hash_join>();
    REQUIRE(join.children.size() == 2);
    auto* build =
      skip_projections(require_join_child_wrap(join.children[1].get(), &join, /*is_build=*/true));
    if (build->type != SiriusPhysicalOperatorType::MERGE_GROUP_BY) { continue; }
    REQUIRE(build->children.size() == 1);
    auto* partition = build->children[0].get();
    if (partition->type != SiriusPhysicalOperatorType::PARTITION) { continue; }
    REQUIRE(partition->children.size() == 1);
    auto* aggregate = partition->children[0].get();
    REQUIRE(aggregate->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
    auto& group_by = aggregate->Cast<sirius::op::sirius_physical_grouped_aggregate>();
    if (!group_by.cudf_aggregates.empty()) { continue; }
    REQUIRE(aggregate->children.size() == 1);
    if (skip_projections(aggregate->children[0].get())->type !=
        SiriusPhysicalOperatorType::CTE_SCAN) {
      continue;
    }

    ++dedup_builds;
    auto const& targets = join.dynamic_filter_plan().probe_targets();
    if (enable_filter) {
      REQUIRE_FALSE(targets.empty());
      CHECK(std::any_of(targets.begin(), targets.end(), [](auto const& target) {
        return target.route_class == sirius::op::dynamic_filter_route_class::scan;
      }));
      CHECK(find_first(join.children[0].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER) !=
            nullptr);
    } else {
      CHECK(targets.empty());
    }
  }
  REQUIRE(dedup_builds > 0);
  require_parent_links(plan.get(), /*expected_parent=*/nullptr);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - an IN subquery under a delim CTE plans as a SEMI join",
                 "[plan_tree_shape][isolated_context][dynamic_filter][mark_conversion]")
{
  // TPC-H Q20 shape: an IN predicate inside the body of a correlated subquery's delim CTE.
  std::string logical_plan;
  auto plan = generate_sirius_plan(
    *con,
    "SELECT p.pk FROM parts p WHERE p.pk IN ("
    "  SELECT i.fk FROM items i WHERE i.fk IN (SELECT pk FROM parts WHERE pname = 'p1') "
    "  AND i.qty > (SELECT 0.5 * AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk))",
    /*also_disabled=*/{},
    /*pre_resolve=*/false,
    &logical_plan);
  INFO(logical_plan);
  INFO(tree_to_string(plan.get()));

  REQUIRE(find_first(plan.get(), SiriusPhysicalOperatorType::CTE) != nullptr);
  auto joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
  REQUIRE_FALSE(joins.empty());
  for (auto* node : joins) {
    CHECK(node->Cast<sirius::op::sirius_physical_hash_join>().join_type != duckdb::JoinType::MARK);
  }
  require_parent_links(plan.get(), /*expected_parent=*/nullptr);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - a NOT EXISTS subquery under a delim CTE plans as an ANTI join",
                 "[plan_tree_shape][isolated_context][dynamic_filter][mark_conversion]")
{
  // A NOT EXISTS predicate (null-safe keys) inside the body of a correlated subquery's delim CTE.
  std::string logical_plan;
  auto plan = generate_sirius_plan(
    *con,
    "SELECT p.pk FROM parts p WHERE p.pk IN ("
    "  SELECT i.fk FROM items i WHERE NOT EXISTS (SELECT 1 FROM parts q WHERE q.pk = i.fk "
    "  AND q.pname = 'p1') "
    "  AND i.qty > (SELECT 0.5 * AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk))",
    /*also_disabled=*/{},
    /*pre_resolve=*/false,
    &logical_plan);
  INFO(logical_plan);
  INFO(tree_to_string(plan.get()));

  REQUIRE(find_first(plan.get(), SiriusPhysicalOperatorType::CTE) != nullptr);
  auto const joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
  REQUIRE_FALSE(joins.empty());
  bool has_anti = false;
  for (auto* node : joins) {
    auto const type = node->Cast<sirius::op::sirius_physical_hash_join>().join_type;
    CHECK(type != duckdb::JoinType::MARK);
    has_anti = has_anti || type == duckdb::JoinType::ANTI || type == duckdb::JoinType::RIGHT_ANTI;
  }
  CHECK(has_anti);
  require_parent_links(plan.get(), /*expected_parent=*/nullptr);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - an EXISTS under a delim CTE builds on its small outer side",
                 "[plan_tree_shape][isolated_context][dynamic_filter][mark_conversion]")
{
  bool const enable_filter = GENERATE(true, false);
  INFO("dynamic filters: " << enable_filter);
  sirius::test::scoped_sirius_setting filter_switch(*con, "enable_dynamic_filter", enable_filter);
  sirius::test::scoped_sirius_setting accumulation(
    *con, "enable_dynamic_filter_multi_partition", true);
  // The scalar subquery reads the EXISTS's rows, so the EXISTS would be answered from it and
  // there would be no join left to orient.
  sirius::test::scoped_sirius_setting keep_exists(*con, "enable_exists_from_aggregate", false);
  // TPC-Havoc Q05_V01 shape: the correlated scalar subquery makes a delim CTE of the outer rows,
  // and the EXISTS sits in that CTE's body. Its outer side is the filtered `parts` (a third of 500
  // rows) and its subquery reads all 10000 `items`.
  std::string logical_plan;
  auto plan = generate_sirius_plan(
    *con,
    "SELECT p.pk, (SELECT sum(i2.qty) FROM items i2 WHERE i2.fk = p.pk) FROM parts p "
    "WHERE p.pname = 'p1' AND EXISTS (SELECT 1 FROM items i WHERE i.fk = p.pk)",
    /*also_disabled=*/{},
    /*pre_resolve=*/false,
    &logical_plan);
  INFO(logical_plan);
  INFO(tree_to_string(plan.get()));

  // The EXISTS join is the only join in the CTE's body.
  auto* cte = find_first(plan.get(), SiriusPhysicalOperatorType::CTE);
  REQUIRE(cte != nullptr);
  REQUIRE(cte->children.size() == 2);
  auto const body_joins = collect(cte->children[0].get(), SiriusPhysicalOperatorType::HASH_JOIN);
  REQUIRE(body_joins.size() == 1);
  auto* exists_join = &body_joins.front()->Cast<sirius::op::sirius_physical_hash_join>();
  REQUIRE(exists_join->children.size() == 2);
  if (!enable_filter) {
    // Publication is the flip's only gain, so without it the join keeps DuckDB's orientation.
    CHECK(exists_join->join_type == duckdb::JoinType::SEMI);
    CHECK(exists_join->dynamic_filter_plan().probe_targets().empty());
  } else {
    CHECK(exists_join->join_type == duckdb::JoinType::RIGHT_SEMI);
    // The outer rows build and publish before the subquery is read: their keys reach its scan.
    auto* build_root =
      require_join_child_wrap(exists_join->children[1].get(), exists_join, /*is_build=*/true);
    CHECK(build_root->type == SiriusPhysicalOperatorType::BUILD_FILTER);
    auto const& targets = exists_join->dynamic_filter_plan().probe_targets();
    REQUIRE_FALSE(targets.empty());
    CHECK(std::all_of(targets.begin(), targets.end(), [](auto const& target) {
      return target.route_class == sirius::op::dynamic_filter_route_class::scan;
    }));
    CHECK(find_first(exists_join->children[0].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER) !=
          nullptr);
  }
  require_parent_links(plan.get(), /*expected_parent=*/nullptr);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - a join above a proven delim CTE filters the scans in its body",
                 "[plan_tree_shape][isolated_context][dynamic_filter][cte_body]")
{
  dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
  auto const with_proofs = GENERATE(true, false);
  INFO("with proofs: " << with_proofs);
  // TPC-H Q20 shape: the outer `parts` join sits above the CTE node that holds the correlated
  // subquery's outer rows.
  std::string logical_plan;
  auto plan = generate_sirius_plan(
    *con,
    "SELECT p.pk FROM parts p WHERE p.pname = 'p1' AND p.pk IN ("
    "  SELECT i.fk FROM items i WHERE i.fk IN (SELECT pk FROM parts WHERE pname = 'p2') "
    "  AND i.qty > (SELECT 0.5 * AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk))",
    /*also_disabled=*/{},
    /*pre_resolve=*/false,
    &logical_plan,
    with_proofs);
  INFO(logical_plan);
  INFO(tree_to_string(plan.get()));

  sirius_physical_operator* delim_cte = nullptr;
  for (auto* node : collect(plan.get(), SiriusPhysicalOperatorType::CTE)) {
    auto const& cte = node->Cast<sirius::op::sirius_physical_cte>();
    if (cte.ctename.starts_with("__duckdb_delim_") &&
        !cte.ctename.starts_with("__duckdb_delim_dedup_")) {
      delim_cte = node;
    }
  }
  REQUIRE(delim_cte != nullptr);
  REQUIRE(delim_cte->children.size() == 2);
  // A scan target's channel is the one its GPU scan consumes.
  std::unordered_map<sirius::op::sirius_dynamic_filter_set const*, sirius_physical_operator*>
    body_scans;
  for (auto* scan : collect(delim_cte->children[0].get(), SiriusPhysicalOperatorType::GPU_SCAN)) {
    auto const& consumer = scan->Cast<sirius::op::scan::sirius_gpu_scan_operator>().consumer();
    if (consumer) { body_scans.emplace(consumer->channel().get(), scan); }
  }

  std::size_t body_targets_from_above = 0;
  for (auto* node : collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN)) {
    auto& join = node->Cast<sirius::op::sirius_physical_hash_join>();
    REQUIRE(join.children.size() == 2);
    bool const above   = contains(join.children[0].get(), delim_cte);
    bool const in_rest = contains(delim_cte->children[1].get(), node);
    for (auto const& target : join.dynamic_filter_plan().probe_targets()) {
      auto const body_scan = body_scans.find(target.filter_set.get());
      if (body_scan == body_scans.end()) { continue; }
      // A join inside the CTE's rest, such as the join-back, never reaches into the body.
      CHECK_FALSE(in_rest);
      if (!above) { continue; }  // a join inside the body filters its own scans as usual
      ++body_targets_from_above;
      CHECK(target.route_class == sirius::op::dynamic_filter_route_class::scan);
      REQUIRE_FALSE(target.key_bindings.empty());
      for (auto const& binding : target.key_bindings) {
        REQUIRE(binding.channel_push_ordinal < body_scan->second->types.size());
        CHECK(body_scan->second->types[binding.channel_push_ordinal].id() ==
              sirius::type_id::INTEGER);
      }
    }
  }
  CHECK(body_targets_from_above == (with_proofs ? 1 : 0));
  require_parent_links(plan.get(), /*expected_parent=*/nullptr);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - MARK joins DuckDB keeps are not converted under a delim CTE",
                 "[plan_tree_shape][isolated_context][mark_conversion]")
{
  // Each query has a MARK join whose mark is not a bare filter: it is projected, sits inside an
  // OR, or is negated over keys that are not null-safe (NOT IN, <> ALL).
  auto const sql =
    GENERATE(std::string("SELECT p.pk, p.pk IN (SELECT i.fk FROM items i WHERE i.qty > "
                         "(SELECT AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk)) FROM parts p"),
             std::string("SELECT p.pk FROM parts p WHERE p.pk NOT IN (SELECT i.fk FROM items i "
                         "WHERE i.qty > (SELECT AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk))"),
             std::string("SELECT p.pk FROM parts p WHERE p.pk <> ALL (SELECT i.fk FROM items i "
                         "WHERE i.qty > (SELECT AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk))"),
             std::string("SELECT p.pk FROM parts p WHERE p.pname = 'p1' OR p.pk IN (SELECT i.fk "
                         "FROM items i WHERE i.qty > "
                         "(SELECT AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk))"));
  INFO(sql);
  auto plan = generate_sirius_plan(*con, sql, /*also_disabled=*/{}, /*pre_resolve=*/false);
  INFO(tree_to_string(plan.get()));

  auto const joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
  CHECK(std::any_of(joins.begin(), joins.end(), [](auto* node) {
    return node->template Cast<sirius::op::sirius_physical_hash_join>().join_type ==
           duckdb::JoinType::MARK;
  }));
}

namespace {

// One constant row of @p width INTEGER columns, bound to @p table.
duckdb::unique_ptr<duckdb::LogicalOperator> constant_row(duckdb::TableIndex table,
                                                         std::size_t width,
                                                         duckdb::TableIndex dummy)
{
  duckdb::vector<duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>> rows(1);
  duckdb::vector<duckdb::LogicalType> types;
  for (std::size_t i = 0; i < width; ++i) {
    rows[0].push_back(
      duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::INTEGER(1)));
    types.push_back(duckdb::LogicalType::INTEGER);
  }
  auto get =
    duckdb::make_uniq<duckdb::LogicalExpressionGet>(table, std::move(types), std::move(rows));
  get->children.push_back(duckdb::make_uniq<duckdb::LogicalDummyScan>(dummy));
  return get;
}

duckdb::TableIndex const kLeftRow{1};
duckdb::TableIndex const kRightRow{2};
duckdb::TableIndex const kMark{3};

// A join condition between column @p left_column of the left row and the right row's only column.
duckdb::JoinCondition row_condition(std::size_t left_column,
                                    duckdb::ExpressionType comparison,
                                    duckdb::LogicalType const& key_type)
{
  return duckdb::JoinCondition(
    duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
      key_type, duckdb::ColumnBinding(kLeftRow, duckdb::ProjectionIndex(left_column))),
    duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
      key_type, duckdb::ColumnBinding(kRightRow, duckdb::ProjectionIndex(0))),
    comparison);
}

// FILTER(mark), or FILTER(NOT mark), over a MARK join of a two-column row against a one-column
// row: the conversion's candidate in its smallest form, with bindings unresolved as the pass
// expects. The filter's output is the join's: the two left columns, then the mark.
duckdb::unique_ptr<duckdb::LogicalFilter> make_mark_filter(
  duckdb::LogicalComparisonJoin*& join,
  duckdb::ExpressionType comparison   = duckdb::ExpressionType::COMPARE_EQUAL,
  duckdb::LogicalType const& key_type = duckdb::LogicalType::INTEGER,
  bool negate_mark                    = false)
{
  auto mark_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(duckdb::JoinType::MARK);
  mark_join->mark_index = kMark;
  mark_join->children.push_back(constant_row(kLeftRow, 2, duckdb::TableIndex{4}));
  mark_join->children.push_back(constant_row(kRightRow, 1, duckdb::TableIndex{5}));
  mark_join->conditions.push_back(row_condition(0, comparison, key_type));
  join = mark_join.get();
  duckdb::unique_ptr<duckdb::Expression> predicate =
    duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
      duckdb::LogicalType::BOOLEAN, duckdb::ColumnBinding(kMark, duckdb::ProjectionIndex(0)));
  if (negate_mark) {
    auto negation = duckdb::make_uniq<duckdb::BoundOperatorExpression>(
      duckdb::ExpressionType::OPERATOR_NOT, duckdb::LogicalType::BOOLEAN);
    negation->GetChildrenMutable().push_back(std::move(predicate));
    predicate = std::move(negation);
  }
  auto filter = duckdb::make_uniq<duckdb::LogicalFilter>(std::move(predicate));
  filter->children.push_back(std::move(mark_join));
  return filter;
}

// A projection of the left row's first column over @p child: a consumer that addresses its input
// by binding.
duckdb::unique_ptr<duckdb::LogicalOperator> project_left(
  duckdb::unique_ptr<duckdb::LogicalOperator> child)
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> select_list;
  select_list.push_back(duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
    duckdb::LogicalType::INTEGER, duckdb::ColumnBinding(kLeftRow, duckdb::ProjectionIndex(0))));
  auto projection =
    duckdb::make_uniq<duckdb::LogicalProjection>(duckdb::TableIndex{6}, std::move(select_list));
  projection->children.push_back(std::move(child));
  return projection;
}

}  // namespace

// Converting drops the mark, the last column of the filter's output. That is safe only when nothing
// between the filter and the next projection reads its input by position, and when the filter's
// projection map neither keeps the mark nor reorders columns into a projection of its own.
TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "mark conversion - a positional consumer of the mark filter keeps the join MARK",
                 "[plan_tree_shape][isolated_context][mark_conversion]")
{
  auto const shape = GENERATE(as<std::string>{},
                              "projection above",
                              "identity projection map",
                              "ORDER BY between filter and projection",
                              "projection map keeps the mark",
                              "projection map reorders the columns",
                              "filter at the plan root");
  INFO(shape);
  duckdb::LogicalComparisonJoin* join = nullptr;
  auto filter                         = make_mark_filter(join);
  bool expect_converted               = false;
  duckdb::unique_ptr<duckdb::LogicalOperator> plan;
  if (shape == "projection above") {
    expect_converted = true;
    plan             = project_left(std::move(filter));
  } else if (shape == "identity projection map") {
    expect_converted       = true;
    filter->projection_map = {duckdb::ProjectionIndex(0), duckdb::ProjectionIndex(1)};
    plan                   = project_left(std::move(filter));
  } else if (shape == "ORDER BY between filter and projection") {
    auto order =
      duckdb::make_uniq<duckdb::LogicalOrder>(duckdb::vector<duckdb::BoundOrderByNode>{});
    order->children.push_back(std::move(filter));
    plan = project_left(std::move(order));
  } else if (shape == "projection map keeps the mark") {
    filter->projection_map = {duckdb::ProjectionIndex(0), duckdb::ProjectionIndex(2)};
    plan                   = project_left(std::move(filter));
  } else if (shape == "projection map reorders the columns") {
    filter->projection_map = {duckdb::ProjectionIndex(1), duckdb::ProjectionIndex(0)};
    plan                   = project_left(std::move(filter));
  } else {
    plan = std::move(filter);
  }

  std::size_t const expected_conversions = expect_converted ? 1 : 0;
  CHECK(sirius::planner::convert_mark_joins(*con->context, plan) == expected_conversions);
  CHECK(join->join_type == (expect_converted ? duckdb::JoinType::SEMI : duckdb::JoinType::MARK));
}

// DuckDB picks build sides while the join is still MARK, so a converted join builds on its
// subquery unless the pass flips it. The flip needs a small outer side with a filter under it,
// plain hash keys that early publication takes, and the settings a right-family join publishes
// with. Each "no flip" shape drops one of those.
TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "mark conversion - a converted join builds on a small filtered outer side",
                 "[plan_tree_shape][isolated_context][dynamic_filter][mark_conversion]")
{
  auto const shape = GENERATE(as<std::string>{},
                              "SEMI",
                              "ANTI",
                              "outer side not small enough",
                              "outer side without a filter",
                              "outer side reads a CTE",
                              "VARCHAR key",
                              "residual condition",
                              "plain and null-safe keys",
                              "dynamic filters off",
                              "Bloom accumulation off");
  INFO(shape);
  bool const anti  = shape == "ANTI";
  bool const flips = shape == "SEMI" || anti;
  sirius::test::scoped_sirius_setting filters(
    *con, "enable_dynamic_filter", shape != "dynamic filters off");
  sirius::test::scoped_sirius_setting accumulation(
    *con, "enable_dynamic_filter_multi_partition", shape != "Bloom accumulation off");

  duckdb::LogicalComparisonJoin* join = nullptr;
  auto const comparison               = anti ? duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM
                                             : duckdb::ExpressionType::COMPARE_EQUAL;
  auto filter                         = make_mark_filter(
    join,
    comparison,
    shape == "VARCHAR key" ? duckdb::LogicalType::VARCHAR : duckdb::LogicalType::INTEGER,
    /*negate_mark=*/anti);
  if (shape == "residual condition") {
    join->conditions.push_back(
      row_condition(1, duckdb::ExpressionType::COMPARE_GREATERTHAN, duckdb::LogicalType::INTEGER));
  } else if (shape == "plain and null-safe keys") {
    join->conditions.push_back(row_condition(
      1, duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM, duckdb::LogicalType::INTEGER));
  }

  // A filter over @p child with a row estimate. A constant row reports its own row count and
  // ignores an estimate, so each estimated side sits under a filter.
  auto const filtered = [](duckdb::unique_ptr<duckdb::LogicalOperator> child, duckdb::idx_t rows) {
    auto result = duckdb::make_uniq<duckdb::LogicalFilter>(
      duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BOOLEAN(true)));
    result->children.push_back(std::move(child));
    result->has_estimated_cardinality = true;
    result->estimated_cardinality     = rows;
    return result;
  };

  // The outer side: a filter (build evidence) over the left row or over a CTE read, estimated at
  // 10 rows, or the bare one-row constant. The subquery is estimated at 1000 rows.
  auto outer = std::move(join->children[0]);
  if (shape == "outer side reads a CTE") {
    outer = duckdb::make_uniq<duckdb::LogicalCTERef>(
      kLeftRow,
      duckdb::TableIndex{7},
      duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                          duckdb::LogicalType::INTEGER},
      duckdb::vector<duckdb::Identifier>{"a", "b"});
  }
  if (shape != "outer side without a filter") { outer = filtered(std::move(outer), 10); }
  auto* const outer_side = outer.get();
  join->children[0]      = std::move(outer);
  join->children[1] =
    filtered(std::move(join->children[1]), shape == "outer side not small enough" ? 29 : 1000);
  // A reordering map on the outer side: the flip must move it to the side the join now emits.
  join->left_projection_map = {duckdb::ProjectionIndex(1), duckdb::ProjectionIndex(0)};

  auto expected_bindings = join->GetColumnBindings();
  expected_bindings.pop_back();  // the mark
  auto plan = project_left(std::move(filter));

  CHECK(sirius::planner::convert_mark_joins(*con->context, plan) == 1);
  CHECK(join->GetColumnBindings() == expected_bindings);
  if (!flips) {
    CHECK(join->join_type == duckdb::JoinType::SEMI);
    CHECK(join->children[0].get() == outer_side);
    return;
  }
  CHECK(join->join_type == (anti ? duckdb::JoinType::RIGHT_ANTI : duckdb::JoinType::RIGHT_SEMI));
  CHECK(join->children[1].get() == outer_side);
  REQUIRE(join->conditions.size() == 1);
  auto const& condition = join->conditions[0];
  CHECK(condition.GetComparisonType() == comparison);
  CHECK(condition.GetLHS().Cast<duckdb::BoundColumnRefExpression>().Binding().table_index ==
        kRightRow);
  CHECK(condition.GetRHS().Cast<duckdb::BoundColumnRefExpression>().Binding().table_index ==
        kLeftRow);
  CHECK(join->left_projection_map.empty());
  CHECK(join->right_projection_map.size() == 2);
}

namespace {

/// The plan as the binder leaves it, before DuckDB's optimizer (and before its hooks), so it still
/// carries DuckDB's own `filter_dependency` on native-table delim CTEs.
duckdb::unique_ptr<duckdb::LogicalOperator> bind_unoptimized(Connection& con,
                                                             std::string const& sql)
{
  duckdb::Parser parser(*con.context);
  parser.ParseQuery(sql);
  REQUIRE(parser.statements.size() == 1);
  duckdb::unique_ptr<duckdb::LogicalOperator> plan;
  con.context->RunFunctionInTransaction([&] {
    duckdb::Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    plan = std::move(planner.plan);
  });
  REQUIRE(plan);
  return plan;
}

/// The proofs, collected inside a transaction as in the pre-optimize hook (resolving a scan's
/// connector reads the catalog).
sirius::planner::delim_cte_proofs collect_proofs(Connection& con, duckdb::LogicalOperator& plan)
{
  sirius::planner::delim_cte_proofs proofs;
  con.context->RunFunctionInTransaction(
    [&] { proofs = sirius::planner::collect_delim_cte_proofs(*con.context, plan); });
  return proofs;
}

/// Removes a file when the test leaves scope, including on a failed REQUIRE.
struct scoped_file_removal {
  std::string path;
  ~scoped_file_removal() { std::remove(path.c_str()); }
};

/// Delim CTEs (`__duckdb_delim_N`, not the dedup CTEs) in the plan, with DuckDB's own proof.
void collect_delim_ctes(duckdb::LogicalOperator& op,
                        std::vector<duckdb::LogicalMaterializedCTE*>& found)
{
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) {
    auto& cte = op.Cast<duckdb::LogicalMaterializedCTE>();
    if (cte.ctename.StartsWith("__duckdb_delim_") &&
        !cte.ctename.StartsWith("__duckdb_delim_dedup_")) {
      found.push_back(&cte);
    }
  }
  for (auto& child : op.children) {
    collect_delim_ctes(*child, found);
  }
}

/// Gives each delim CTE (or each dedup CTE) the name DuckDB's rewrite would give a CTE with another
/// table index, leaving the plan otherwise unchanged.
void rename_off_table_index(duckdb::LogicalOperator& op, bool dedup)
{
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) {
    auto& cte           = op.Cast<duckdb::LogicalMaterializedCTE>();
    bool const is_dedup = cte.ctename.StartsWith("__duckdb_delim_dedup_");
    if (cte.ctename.StartsWith("__duckdb_delim_") && is_dedup == dedup) {
      std::string const prefix = dedup ? "__duckdb_delim_dedup_" : "__duckdb_delim_";
      cte.ctename = duckdb::Identifier(prefix + std::to_string(cte.table_index.index + 1000));
    }
  }
  for (auto& child : op.children) {
    rename_off_table_index(*child, dedup);
  }
}

std::size_t count_role(sirius::planner::delim_cte_proofs const& proofs,
                       sirius::op::cte_reader_role role)
{
  return static_cast<std::size_t>(
    std::count_if(proofs.reader_roles.begin(), proofs.reader_roles.end(), [&](auto const& entry) {
      return entry.second == role;
    }));
}

// DuckDB's own test shapes for its pushes into delim CTEs (test/sql/subquery/lateral/
// lateral_domain_filter.test and lateral_domain_join_filter_semantics.test): a filter outside a
// view whose subquery holds a recursive CTE, and a user CTE whose keys restrict a delim CTE's outer
// rows.
constexpr char const* kJoinedWalkQuery = "SELECT count(*) FROM joined_walk WHERE id = 3";
constexpr char const* kSelectedPersonQuery =
  "WITH o AS MATERIALIZED (SELECT * FROM person WHERE selected) "
  "SELECT count(*), sum(q.m) FROM o JOIN (SELECT p.id, p.tag, "
  "(SELECT max(x.grp) FROM person x WHERE x.id <= p.id + 1 AND x.tag = p.tag) AS m "
  "FROM person p) q ON o.id = q.id AND o.tag = q.tag";

// User CTEs named like the ones DuckDB's rewrite generates. Their subqueries are not partitioned
// by a correlation domain, so filtering a CTE body would change results. In the first, the CTE's
// second read aggregates over every row; the second imitates the rewrite's dedup CTE and
// join-back as closely as SQL can (a user's GROUP BY keeps a projection above its aggregate, which
// the rewrite's DISTINCT lacks).
std::vector<std::string> named_like_delim_cte_queries()
{
  return {
    "SELECT count(*), sum(s.n), min(s.n), max(s.n) FROM ("
    "WITH __duckdb_delim_9 AS MATERIALIZED (SELECT b, x FROM t1) "
    "SELECT d.b, c.n FROM __duckdb_delim_9 d "
    "JOIN (SELECT (x::BIGINT % 2) AS k, count(*) AS n FROM __duckdb_delim_9 GROUP BY 1) c "
    "ON (d.x::BIGINT % 2) = c.k) s "
    "JOIN (SELECT b FROM t3 WHERE g < 2) f ON s.b = f.b",
    "WITH __duckdb_delim_9 AS MATERIALIZED (SELECT b, x FROM t1), "
    "__duckdb_delim_dedup_10 AS MATERIALIZED (SELECT x FROM __duckdb_delim_9 GROUP BY x) "
    "SELECT d.b, c.n FROM __duckdb_delim_9 d "
    "JOIN (SELECT count(*) AS n FROM __duckdb_delim_dedup_10) c ON d.x = c.n"};
}

void create_domain_filter_tables(Connection& con)
{
  for (auto const* sql :
       {"CREATE TABLE vertices AS SELECT i::INTEGER AS id FROM range(100) t(i)",
        "CREATE VIEW joined_walk AS SELECT input.id, expanded.depth FROM vertices input "
        "CROSS JOIN LATERAL (WITH RECURSIVE walk(depth) AS (SELECT 0 + input.id * 0 UNION ALL "
        "SELECT depth + 1 FROM walk WHERE depth < 7) SELECT depth FROM walk) expanded "
        "JOIN vertices target ON target.id = expanded.depth + 1",
        "CREATE TABLE person(id BIGINT, tag VARCHAR, selected BOOLEAN, grp BIGINT)",
        "INSERT INTO person SELECT i, (i % 2)::VARCHAR, i IN (3, 17, 51), i % 7 FROM range(1000) "
        "t(i)"}) {
    INFO(sql);
    REQUIRE_FALSE(con.Query(sql)->HasError());
  }
}

// Native-table queries with delim CTEs. Each filters its outer rows: without that, DuckDB computes
// an equality-correlated subquery for every key and keeps no delim CTE.
std::vector<std::string> native_delim_cte_queries()
{
  return {// INNER join-back: a scalar subquery under a NULL-rejecting comparison.
          "SELECT i.fk FROM items i WHERE i.qty < 20 AND i.qty > "
          "(SELECT 0.5 * AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk)",
          // LEFT join-back: a scalar subquery in the select list.
          "SELECT i.fk, (SELECT AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk) FROM items i "
          "WHERE i.qty < 20",
          // EXISTS and NOT EXISTS correlated on more than an equality.
          "SELECT p.pk FROM parts p WHERE EXISTS "
          "(SELECT 1 FROM items i WHERE i.fk = p.pk AND i.qty > p.pk % 23)",
          "SELECT p.pk FROM parts p WHERE NOT EXISTS "
          "(SELECT 1 FROM items i WHERE i.fk = p.pk AND i.qty > p.pk % 23)",
          // A delim CTE inside an IN subquery (TPC-H Q20 shape).
          "SELECT p.pk FROM parts p WHERE p.pk IN (SELECT i.fk FROM items i WHERE i.fk IN "
          "(SELECT pk FROM parts WHERE pname = 'p2') AND i.qty > "
          "(SELECT 0.5 * AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk))",
          kJoinedWalkQuery,
          kSelectedPersonQuery};
}

}  // namespace

// DuckDB clears `filter_dependency` before Sirius's pre-optimize hook runs, so the hook re-derives
// it. On native tables, the binder's output still carries DuckDB's own value: the two must agree,
// so a DuckDB change to the rule fails here.
TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "delim CTE proof - on native tables it matches DuckDB's own filter dependency",
                 "[plan_tree_shape][isolated_context][delim_cte_proof]")
{
  create_domain_filter_tables(*con);
  auto const sql = GENERATE(from_range(native_delim_cte_queries()));
  INFO(sql);
  auto plan = bind_unoptimized(*con, sql);
  std::vector<duckdb::LogicalMaterializedCTE*> ctes;
  collect_delim_ctes(*plan, ctes);
  REQUIRE_FALSE(ctes.empty());

  auto const proofs         = collect_proofs(*con, *plan);
  std::size_t duckdb_proved = 0;
  for (auto* cte : ctes) {
    if (!cte->filter_dependency) { continue; }
    ++duckdb_proved;
    CHECK(proofs.role_of(cte->filter_dependency->row_scan.index) ==
          sirius::op::cte_reader_role::outer_row);
    CHECK(proofs.role_of(cte->filter_dependency->domain_scan.index) ==
          sirius::op::cte_reader_role::key);
  }
  REQUIRE(duckdb_proved > 0);
  // Nothing is proven where DuckDB proves nothing.
  CHECK(count_role(proofs, sirius::op::cte_reader_role::outer_row) == duckdb_proved);
  CHECK(count_role(proofs, sirius::op::cte_reader_role::key) == duckdb_proved);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "delim CTE proof - Parquet scans are proven although DuckDB records nothing",
                 "[plan_tree_shape][isolated_context][delim_cte_proof]")
{
  scoped_file_removal const parquet{_db_path.path() + ".items.parquet"};
  REQUIRE_FALSE(con->Query("COPY items TO '" + parquet.path + "' (FORMAT parquet)")->HasError());
  auto plan = bind_unoptimized(*con,
                               "SELECT i.fk FROM read_parquet('" + parquet.path +
                                 "') i WHERE i.qty < 20 AND i.qty > "
                                 "(SELECT 0.5 * AVG(i2.qty) FROM read_parquet('" +
                                 parquet.path + "') i2 WHERE i2.fk = i.fk)");
  std::vector<duckdb::LogicalMaterializedCTE*> ctes;
  collect_delim_ctes(*plan, ctes);
  REQUIRE_FALSE(ctes.empty());
  for (auto* cte : ctes) {
    CHECK_FALSE(cte->filter_dependency);
  }

  auto const proofs = collect_proofs(*con, *plan);
  CHECK(count_role(proofs, sirius::op::cte_reader_role::outer_row) == ctes.size());
  CHECK(count_role(proofs, sirius::op::cte_reader_role::key) == ctes.size());

  // DuckDB's pushers get the same proof, for the same reads.
  std::size_t restored = 0;
  con->context->RunFunctionInTransaction(
    [&] { restored = sirius::planner::restore_cte_filter_dependencies(*con->context, *plan); });
  CHECK(restored == ctes.size());
  for (auto* cte : ctes) {
    REQUIRE(cte->filter_dependency);
    CHECK(proofs.role_of(cte->filter_dependency->row_scan.index) ==
          sirius::op::cte_reader_role::outer_row);
    CHECK(proofs.role_of(cte->filter_dependency->domain_scan.index) ==
          sirius::op::cte_reader_role::key);
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "delim CTE proof - user CTEs named like DuckDB's delim CTEs are not proven",
                 "[plan_tree_shape][isolated_context][delim_cte_proof]")
{
  REQUIRE_FALSE(con
                  ->Query("CREATE TABLE t1 AS SELECT (i % 1000)::INTEGER AS b, i::INTEGER AS x "
                          "FROM range(20000) t(i)")
                  ->HasError());
  REQUIRE_FALSE(
    con
      ->Query(
        "CREATE TABLE t3 AS SELECT i::INTEGER AS b, (i % 4)::INTEGER AS g FROM range(10) t(i)")
      ->HasError());
  auto const sql = GENERATE(from_range(named_like_delim_cte_queries()));
  INFO(sql);
  auto plan = bind_unoptimized(*con, sql);
  std::vector<duckdb::LogicalMaterializedCTE*> ctes;
  collect_delim_ctes(*plan, ctes);
  REQUIRE_FALSE(ctes.empty());

  CHECK(collect_proofs(*con, *plan).reader_roles.empty());
  std::size_t restored = 0;
  con->context->RunFunctionInTransaction(
    [&] { restored = sirius::planner::restore_cte_filter_dependencies(*con->context, *plan); });
  CHECK(restored == 0);
}

// SQL cannot rebuild the rewrite's exact shape, so the queries above would be rejected on shape
// alone. Here only a name changes, and the plan DuckDB generated loses its proof.
TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "delim CTE proof - a delim CTE named off its own table index is not proven",
                 "[plan_tree_shape][isolated_context][delim_cte_proof]")
{
  create_domain_filter_tables(*con);
  bool const rename_dedup = GENERATE(false, true);
  INFO((rename_dedup ? "dedup CTE renamed" : "delim CTE renamed"));
  auto plan = bind_unoptimized(*con, native_delim_cte_queries().front());
  REQUIRE_FALSE(collect_proofs(*con, *plan).reader_roles.empty());

  rename_off_table_index(*plan, rename_dedup);
  CHECK(collect_proofs(*con, *plan).reader_roles.empty());
  std::size_t restored = 0;
  con->context->RunFunctionInTransaction(
    [&] { restored = sirius::planner::restore_cte_filter_dependencies(*con->context, *plan); });
  CHECK(restored == 0);
}

// What Sirius gives back must be exactly what DuckDB had before it cleared it.
TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "delim CTE proof - DuckDB gets back exactly its own filter dependency",
                 "[plan_tree_shape][isolated_context][delim_cte_proof]")
{
  create_domain_filter_tables(*con);
  auto const sql = GENERATE(from_range(native_delim_cte_queries()));
  INFO(sql);
  auto plan = bind_unoptimized(*con, sql);
  std::vector<duckdb::LogicalMaterializedCTE*> ctes;
  collect_delim_ctes(*plan, ctes);
  REQUIRE_FALSE(ctes.empty());
  std::vector<std::optional<std::pair<duckdb::idx_t, duckdb::idx_t>>> duckdb_dependencies;
  std::size_t duckdb_proved = 0;
  for (auto* cte : ctes) {
    if (cte->filter_dependency) {
      duckdb_dependencies.emplace_back(std::pair{cte->filter_dependency->row_scan.index,
                                                 cte->filter_dependency->domain_scan.index});
      ++duckdb_proved;
    } else {
      duckdb_dependencies.emplace_back(std::nullopt);
    }
  }
  REQUIRE(duckdb_proved > 0);

  duckdb::CTEFilterPusher::ClearDependencies(*plan);
  std::size_t restored = 0;
  con->context->RunFunctionInTransaction(
    [&] { restored = sirius::planner::restore_cte_filter_dependencies(*con->context, *plan); });
  CHECK(restored == duckdb_proved);
  for (std::size_t i = 0; i < ctes.size(); ++i) {
    auto const& dependency = ctes[i]->filter_dependency;
    if (!duckdb_dependencies[i]) {
      CHECK_FALSE(dependency);
      continue;
    }
    REQUIRE(dependency);
    CHECK(dependency->row_scan.index == duckdb_dependencies[i]->first);
    CHECK(dependency->domain_scan.index == duckdb_dependencies[i]->second);
  }
}

// DuckDB's own expectations for its pushes, which loading Sirius used to defeat.
TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "delim CTE proof - DuckDB's pushes into delim CTEs survive loading Sirius",
                 "[plan_tree_shape][isolated_context][delim_cte_proof]")
{
  create_domain_filter_tables(*con);
  auto const gpu_execution = GENERATE(true, false);
  INFO("gpu_execution: " << gpu_execution);
  sirius::test::scoped_sirius_setting gpu(*con, "gpu_execution", gpu_execution);
  auto const explain = [&](std::string const& sql) {
    auto result = con->Query("EXPLAIN " + sql);
    REQUIRE_FALSE(result->HasError());
    return result->Collection().GetValue(1, 0).ToString();
  };

  // CTEFilterPusher: the predicate reaches the CTE's producer, not just its outer-row read.
  CHECK_THAT(explain(kJoinedWalkQuery), Catch::Matchers::ContainsSubstring("Filters: id = 3"));
  // CTEJoinFilterPusher: the delim CTE's outer rows are semi-joined with the keys of `o`.
  CHECK_THAT(explain(kSelectedPersonQuery), Catch::Matchers::ContainsSubstring("Join Type: SEMI"));

  auto const count = con->Query(kJoinedWalkQuery);
  REQUIRE_FALSE(count->HasError());
  CHECK(count->Collection().GetValue(0, 0).GetValue<int64_t>() == 8);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "delim CTE proof - a subquery DuckDB cannot restrict is not proven",
                 "[plan_tree_shape][isolated_context][delim_cte_proof]")
{
  auto const sql = GENERATE(
    // A volatile expression in the subquery.
    std::string("SELECT p.pk FROM parts p WHERE p.pk IN (SELECT i.fk FROM items i WHERE i.qty > "
                "(SELECT 0.5 * AVG(i2.qty) + random() * 0 FROM items i2 WHERE i2.fk = i.fk))"),
    // A table function that is neither a native table nor a Parquet scan.
    std::string("SELECT i.fk FROM items i WHERE i.qty < 20 AND i.qty > "
                "(SELECT 0.5 * AVG(i2.qty) FROM items i2, range(3) r WHERE i2.fk = i.fk)"),
    // A SINGLE join-back (a scalar subquery that may return several rows): dropping an outer row
    // can drop the "more than one row" error, so the outer row is not the only thing it keeps.
    std::string("SELECT i.fk, (SELECT i2.qty FROM items i2 WHERE i2.fk = i.fk AND i2.qty > i.qty) "
                "FROM items i WHERE i.qty < 20"));
  INFO(sql);
  auto plan = bind_unoptimized(*con, sql);
  std::vector<duckdb::LogicalMaterializedCTE*> ctes;
  collect_delim_ctes(*plan, ctes);
  REQUIRE_FALSE(ctes.empty());
  for (auto* cte : ctes) {
    CHECK_FALSE(cte->filter_dependency);
  }

  auto const proofs = collect_proofs(*con, *plan);
  CHECK(proofs.reader_roles.empty());
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "delim CTE proof - the optimizer hooks' proofs mark the delim CTE's two reads",
                 "[plan_tree_shape][isolated_context][delim_cte_proof]")
{
  auto const with_proofs = GENERATE(true, false);
  INFO("with proofs: " << with_proofs);
  auto plan = generate_sirius_plan(
    *con,
    "SELECT p.pk FROM parts p WHERE p.pname = 'p1' AND p.pk IN ("
    "  SELECT i.fk FROM items i WHERE i.fk IN (SELECT pk FROM parts WHERE pname = 'p2') "
    "  AND i.qty > (SELECT 0.5 * AVG(i2.qty) FROM items i2 WHERE i2.fk = i.fk))",
    /*also_disabled=*/{},
    /*pre_resolve=*/false,
    /*logical_plan_text=*/nullptr,
    with_proofs);
  INFO(tree_to_string(plan.get()));

  std::size_t delim_ctes = 0;
  for (auto* node : collect(plan.get(), SiriusPhysicalOperatorType::CTE)) {
    auto& cte = node->Cast<sirius::op::sirius_physical_cte>();
    if (!cte.ctename.starts_with("__duckdb_delim_") ||
        cte.ctename.starts_with("__duckdb_delim_dedup_")) {
      continue;
    }
    ++delim_ctes;
    REQUIRE(cte.children.size() == 2);
    std::vector<sirius::op::cte_reader_role> roles;
    for (auto* scan : collect(cte.children[1].get(), SiriusPhysicalOperatorType::CTE_SCAN)) {
      auto const& reader = scan->Cast<sirius::op::sirius_physical_column_data_scan>();
      if (reader.cte_index == cte.table_index) { roles.push_back(reader.reader_role); }
    }
    REQUIRE(roles.size() == 2);
    auto const count = [&](sirius::op::cte_reader_role role) {
      return std::count(roles.begin(), roles.end(), role);
    };
    if (with_proofs) {
      CHECK(count(sirius::op::cte_reader_role::outer_row) == 1);
      CHECK(count(sirius::op::cte_reader_role::key) == 1);
    } else {
      CHECK(count(sirius::op::cte_reader_role::unknown) == 2);
    }
  }
  REQUIRE(delim_ctes > 0);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - shared CTE filtering stays within one consumer",
                 "[plan_tree_shape][isolated_context][dynamic_filter][cte_dedup]")
{
  dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
  auto plan = generate_sirius_plan(
    *con,
    "WITH shared AS MATERIALIZED (SELECT id, val FROM big_left), "
    "domain AS MATERIALIZED (SELECT rid FROM small_right WHERE other = 0) "
    "SELECT s.id, s.val FROM shared s JOIN (SELECT rid FROM domain GROUP BY rid) d "
    "ON s.id = d.rid UNION ALL SELECT id, val FROM shared WHERE val > 3");
  INFO(tree_to_string(plan.get()));
  auto ctes = collect(plan.get(), SiriusPhysicalOperatorType::CTE);
  REQUIRE(ctes.size() == 2);
  for (auto* cte : ctes) {
    REQUIRE(cte->children.size() == 2);
    CHECK(collect(cte->children[0].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).empty());
    CHECK(find_first(cte->children[0].get(), SiriusPhysicalOperatorType::GPU_SCAN) != nullptr);
  }

  auto joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
  REQUIRE(joins.size() == 1);
  auto& join = joins.front()->Cast<sirius::op::sirius_physical_hash_join>();
  REQUIRE(join.children.size() == 2);
  auto skip_projections = [](sirius_physical_operator* op) {
    while (op->type == SiriusPhysicalOperatorType::PROJECTION) {
      REQUIRE(op->children.size() == 1);
      op = op->children[0].get();
    }
    return op;
  };

  auto* probe =
    skip_projections(require_join_child_wrap(join.children[0].get(), &join, /*is_build=*/false));
  REQUIRE(probe->type == SiriusPhysicalOperatorType::DYNAMIC_FILTER);
  REQUIRE(probe->children.size() == 1);
  REQUIRE(skip_projections(probe->children[0].get())->type == SiriusPhysicalOperatorType::CTE_SCAN);
  auto* build =
    skip_projections(require_join_child_wrap(join.children[1].get(), &join, /*is_build=*/true));
  REQUIRE(build->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY);
  REQUIRE(build->children.size() == 1);
  auto* aggregate = build->children[0].get();
  if (aggregate->type == SiriusPhysicalOperatorType::PARTITION) {
    REQUIRE(aggregate->children.size() == 1);
    aggregate = aggregate->children[0].get();
  }
  REQUIRE(aggregate->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
  CHECK(aggregate->Cast<sirius::op::sirius_physical_grouped_aggregate>().cudf_aggregates.empty());
  REQUIRE(aggregate->children.size() == 1);
  REQUIRE(skip_projections(aggregate->children[0].get())->type ==
          SiriusPhysicalOperatorType::CTE_SCAN);
  auto const& targets = join.dynamic_filter_plan().probe_targets();
  REQUIRE(targets.size() == 1);
  CHECK(targets[0].route_class == sirius::op::dynamic_filter_route_class::direct);
  CHECK_FALSE(targets[0].accepts_zone_map_filters);
  REQUIRE(targets[0].filter_set != nullptr);
  REQUIRE(targets[0].key_bindings.size() == 1);
  CHECK(collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).size() == 1);
  require_parent_links(plan.get(), /*expected_parent=*/nullptr);

  // Closing this consumer must close the channel advertised by its producing join.
  REQUIRE(targets[0].filter_set->accepting_filters());
  probe->Cast<sirius::op::scan::sirius_physical_dynamic_filter>().on_finalize_operator();
  CHECK_FALSE(targets[0].filter_set->accepting_filters());
}

TEST_CASE_METHOD(
  plan_tree_shape_fixture,
  "plan tree shape - null-safe right-family filters preserve NULLs and require early publication",
  "[plan_tree_shape][isolated_context][dynamic_filter][right_family][join_key_nullability]")
{
  std::string const join_type    = GENERATE("SEMI", "ANTI");
  std::string const key_type     = GENERATE("INTEGER", "BIGINT");
  bool const enable_accumulation = GENERATE(false, true);
  bool const probe_not_null      = GENERATE(false, true);
  CAPTURE(join_type, key_type, enable_accumulation, probe_not_null);
  REQUIRE_FALSE(
    con->Query("CREATE TABLE right_probe(k " + key_type + (probe_not_null ? " NOT NULL" : "") + ")")
      ->HasError());
  REQUIRE_FALSE(con->Query("INSERT INTO right_probe SELECT range FROM range(20)")->HasError());
  REQUIRE_FALSE(
    con->Query("CREATE TABLE right_build(k " + key_type + ", keep INTEGER)")->HasError());
  REQUIRE_FALSE(con->Query("INSERT INTO right_build VALUES (0,0), (1,1), (NULL,0)")->HasError());

  dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
  sirius::test::scoped_sirius_setting accumulation(
    *con, "enable_dynamic_filter_multi_partition", enable_accumulation);
  auto plan = generate_sirius_plan(*con,
                                   "SELECT r.k FROM right_build r " + join_type +
                                     " JOIN right_probe l ON r.k IS NOT DISTINCT FROM l.k "
                                     "WHERE r.keep = 0");
  INFO(tree_to_string(plan.get()));

  auto joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
  REQUIRE(joins.size() == 1);
  auto& join = joins.front()->Cast<sirius::op::sirius_physical_hash_join>();
  REQUIRE(join.join_type == (join_type == "SEMI" ? JoinType::RIGHT_SEMI : JoinType::RIGHT_ANTI));
  REQUIRE(join.conditions.size() == 1);
  CHECK(
    join.conditions[0].comparison ==
    (probe_not_null ? sirius::comparison_type::equal : sirius::comparison_type::not_distinct_from));
  auto const& targets = join.dynamic_filter_plan().probe_targets();
  REQUIRE(join.children.size() == 2);
  auto* build_root = require_join_child_wrap(join.children[1].get(), &join, /*is_build=*/true);
  if (enable_accumulation) {
    REQUIRE(join.dynamic_filter_plan().admitted_keys().size() == 1);
    CHECK(join.dynamic_filter_plan().admitted_keys()[0].preserve_nulls == !probe_not_null);
    REQUIRE(targets.size() == 1);
    CHECK(targets[0].route_class == sirius::op::dynamic_filter_route_class::scan);
    CHECK(find_first(join.children[0].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER) !=
          nullptr);
    CHECK(find_first(join.children[1].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER) ==
          nullptr);
    REQUIRE(build_root->type == SiriusPhysicalOperatorType::BUILD_FILTER);
    REQUIRE(build_root->children.size() == 1);
    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::BUILD_FILTER).size() == 1);
  } else {
    CHECK(targets.empty());
    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).empty());
    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::BUILD_FILTER).empty());
  }
  require_parent_links(plan.get(), /*expected_parent=*/nullptr);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - early build publication stays separate from merge fusion",
                 "[plan_tree_shape][isolated_context][dynamic_filter][right_family][pipeline]")
{
  dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
  sirius::test::scoped_sirius_setting accumulation(
    *con, "enable_dynamic_filter_multi_partition", true);
  sirius::test::scoped_sirius_setting fusion(*con, "fuse_merge_pipelines", true);
  sirius::test::with_conversion_result(
    *con,
    "SELECT r.rid FROM (SELECT rid FROM small_right WHERE other = 0 GROUP BY rid) r "
    "SEMI JOIN big_left l ON r.rid = l.id",
    [](auto const& result) {
      sirius::pipeline::sirius_pipeline const* publication_pipeline = nullptr;
      for (auto const& pipeline : result.scheduled_pipelines) {
        auto const* source = pipeline->get_source().get();
        if (source && source->type == SiriusPhysicalOperatorType::BUILD_FILTER) {
          REQUIRE(publication_pipeline == nullptr);
          publication_pipeline = pipeline.get();
        }
      }
      REQUIRE(publication_pipeline != nullptr);
      auto const operators = publication_pipeline->get_operators();
      REQUIRE(operators.size() == 1);
      auto const* publisher = &operators[0].get();
      CHECK(publication_pipeline->get_sink().get() == publisher);
      REQUIRE(publisher->children.size() == 1);
      auto* merge =
        find_first(publisher->children[0].get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY);
      REQUIRE(merge != nullptr);
      if (publisher->children[0].get() == merge) {
        CHECK_FALSE(
          merge->Cast<sirius::op::sirius_physical_grouped_aggregate_merge>().fuse_into_parent());
      }

      std::size_t input_count = 0;
      for (auto const& wiring : result.repository_wirings) {
        if (wiring.dest_pipeline.get() != publication_pipeline) { continue; }
        ++input_count;
        CHECK(wiring.barrier_type == sirius::op::MemoryBarrierType::FULL);
        REQUIRE(wiring.source_pipeline);
        CHECK(wiring.source_pipeline.get() != publication_pipeline);
        CHECK(wiring.source_pipeline->get_sink().get() == publisher->children[0].get());
      }
      REQUIRE(input_count == 1);
    });
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - early CTE build filtering preserves materialization boundaries",
                 "[plan_tree_shape][isolated_context][dynamic_filter][right_family][cte_dedup]")
{
  std::string const join_type = GENERATE("SEMI", "ANTI");
  bool const deduplicate      = GENERATE(false, true);
  CAPTURE(join_type, deduplicate);
  dynamic_filter_switch_guard switch_on(*con, /*enabled=*/true);
  sirius::test::scoped_sirius_setting accumulation(
    *con, "enable_dynamic_filter_multi_partition", true);
  auto const grouping = deduplicate ? " GROUP BY rid" : "";
  auto plan =
    generate_sirius_plan(*con,
                         "WITH shared AS MATERIALIZED (SELECT rid FROM small_right) "
                         "SELECT r.rid FROM (SELECT rid FROM shared" +
                           std::string(grouping) + ") r " + join_type +
                           " JOIN big_left l ON r.rid = l.id UNION ALL SELECT rid FROM shared");
  INFO(tree_to_string(plan.get()));
  auto ctes = collect(plan.get(), SiriusPhysicalOperatorType::CTE);
  REQUIRE(ctes.size() == 1);
  REQUIRE(ctes[0]->children.size() == 2);
  CHECK(collect(ctes[0]->children[0].get(), SiriusPhysicalOperatorType::DYNAMIC_FILTER).empty());
  CHECK(collect(ctes[0]->children[0].get(), SiriusPhysicalOperatorType::BUILD_FILTER).empty());

  auto joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
  REQUIRE(joins.size() == 1);
  auto& join = joins[0]->Cast<sirius::op::sirius_physical_hash_join>();
  REQUIRE(join.join_type == (join_type == "SEMI" ? JoinType::RIGHT_SEMI : JoinType::RIGHT_ANTI));
  REQUIRE(join.children.size() == 2);
  REQUIRE(join.dynamic_filter_plan().probe_targets().size() == 1);
  CHECK(join.dynamic_filter_plan().probe_targets()[0].route_class ==
        sirius::op::dynamic_filter_route_class::scan);
  auto* stage = require_join_child_wrap(join.children[1].get(), &join, /*is_build=*/true);
  REQUIRE(stage->type == SiriusPhysicalOperatorType::BUILD_FILTER);
  REQUIRE(stage->children.size() == 1);
  CHECK(collect(plan.get(), SiriusPhysicalOperatorType::BUILD_FILTER).size() == 1);

  auto skip_projections = [](sirius_physical_operator* op) {
    while (op->type == SiriusPhysicalOperatorType::PROJECTION) {
      REQUIRE(op->children.size() == 1);
      op = op->children[0].get();
    }
    return op;
  };
  auto* input = skip_projections(stage->children[0].get());
  if (deduplicate) {
    REQUIRE(input->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(input->children.size() == 1);
    input = input->children[0].get();
    if (input->type == SiriusPhysicalOperatorType::PARTITION) {
      REQUIRE(input->children.size() == 1);
      input = input->children[0].get();
    }
    REQUIRE(input->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
    CHECK(input->Cast<sirius::op::sirius_physical_grouped_aggregate>().cudf_aggregates.empty());
    REQUIRE(input->children.size() == 1);
    input = skip_projections(input->children[0].get());
  }
  REQUIRE(input->type == SiriusPhysicalOperatorType::CTE_SCAN);
  CHECK(collect(plan.get(), SiriusPhysicalOperatorType::CTE_SCAN).size() == 2);
  require_parent_links(plan.get(), /*expected_parent=*/nullptr);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - aggregates wrap to MERGE (-> PARTITION) -> original",
                 "[plan_tree_shape][isolated_context]")
{
  SECTION("grouped aggregate gains a MERGE_GROUP_BY -> PARTITION fanout")
  {
    auto plan = generate_sirius_plan(*con, "SELECT val, count(*) FROM big_left GROUP BY val");
    INFO(tree_to_string(plan.get()));

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(merge != nullptr);
    REQUIRE(merge->children.size() == 1);

    auto* partition = merge->children[0].get();
    REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
    CHECK(partition->Cast<sirius::op::sirius_physical_partition>().exchange() != nullptr);

    REQUIRE(partition->children.size() == 1);
    CHECK(partition->children[0]->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
  }

  SECTION("COUNT(DISTINCT) records LIST locally and BIGINT after merge")
  {
    auto plan = generate_sirius_plan(*con,
                                     "SELECT val, count(DISTINCT id) FROM big_left GROUP BY val",
                                     {OptimizerType::DISTINCT_AGGREGATE_REWRITE});
    INFO(tree_to_string(plan.get()));

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(merge != nullptr);
    REQUIRE(merge->get_types().size() == 2);
    CHECK(merge->get_types()[1].id() == sirius::type_id::BIGINT);
    REQUIRE(merge->children.size() == 1);

    auto* partition = merge->children[0].get();
    REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
    REQUIRE(partition->get_types().size() == 2);
    CHECK(partition->get_types()[1].id() == sirius::type_id::LIST);
    REQUIRE(partition->children.size() == 1);

    auto* local = partition->children[0].get();
    REQUIRE(local->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
    REQUIRE(local->get_types().size() == 2);
    CHECK(local->get_types()[1].id() == sirius::type_id::LIST);
  }

  SECTION("a wide integer SUM accepts INT64 or DECIMAL128 partials until the merge")
  {
    // The statistics cannot prove the BIGINT sum fits INT64, so the SUM is wide.
    REQUIRE_FALSE(con->Query("CREATE TABLE wide_sum (k INTEGER, x BIGINT)")->HasError());
    REQUIRE_FALSE(
      con->Query("INSERT INTO wide_sum VALUES (1, 4000000000000000000), (1, 4000000000000000000)")
        ->HasError());
    auto plan = generate_sirius_plan(*con, "SELECT k, sum(x) FROM wide_sum GROUP BY k");
    INFO(tree_to_string(plan.get()));

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(merge != nullptr);
    CHECK(merge->get_alternate_physical_types().empty());
    auto* partition = merge->children[0].get();
    REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
    auto* local = partition->children[0].get();
    REQUIRE(local->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);

    auto const int64      = cudf::data_type{cudf::type_id::INT64};
    auto const decimal128 = cudf::data_type{cudf::type_id::DECIMAL128, 0};
    // HUGEINT's native carrier is DECIMAL128, so INT64 is the alternate.
    for (auto const* op : {local, partition}) {
      REQUIRE(op->get_types().size() == 2);
      CHECK(op->get_types()[1].id() == sirius::type_id::HUGEINT);
      CHECK(op->is_alternate_physical_type(1, int64));
      CHECK_FALSE(op->is_alternate_physical_type(1, decimal128));
      CHECK_FALSE(op->is_alternate_physical_type(0, int64));
    }
  }

  SECTION("a wide integer SUM beside a FIRST keeps its alternate ahead of the carried block")
  {
    REQUIRE_FALSE(
      con->Query("CREATE TABLE wide_sum_first (k INTEGER, x BIGINT, y INTEGER)")->HasError());
    REQUIRE_FALSE(con
                    ->Query("INSERT INTO wide_sum_first VALUES (1, 4000000000000000000, 7), "
                            "(1, 4000000000000000000, 8)")
                    ->HasError());
    auto const int64 = cudf::data_type{cudf::type_id::INT64};
    // The partial layout is [k, sum, y] whether the FIRST follows the SUM or precedes it.
    for (auto const* query : {"SELECT k, sum(x), first(y) FROM wide_sum_first GROUP BY k",
                              "SELECT k, first(y), sum(x) FROM wide_sum_first GROUP BY k"}) {
      auto plan = generate_sirius_plan(*con, query);
      INFO(query << "\n" << tree_to_string(plan.get()));

      auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY);
      REQUIRE(merge != nullptr);
      auto* partition = merge->children[0].get();
      REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
      auto* local = partition->children[0].get();
      REQUIRE(local->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
      for (auto const* op : {local, partition}) {
        REQUIRE(op->get_types().size() == 3);
        CHECK(op->is_alternate_physical_type(1, int64));
        CHECK_FALSE(op->is_alternate_physical_type(2, int64));
      }
    }
  }

  SECTION("a decimal SUM has no alternate partial carrier")
  {
    auto plan =
      generate_sirius_plan(*con, "SELECT amount, sum(amount) FROM decimal_values GROUP BY amount");
    INFO(tree_to_string(plan.get()));

    auto* local = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY);
    REQUIRE(local != nullptr);
    CHECK(local->get_alternate_physical_types().empty());
    auto* partition = find_first(plan.get(), SiriusPhysicalOperatorType::PARTITION);
    REQUIRE(partition != nullptr);
    CHECK(partition->get_alternate_physical_types().empty());
  }

  SECTION("ungrouped aggregate gains MERGE_AGGREGATE with no PARTITION")
  {
    auto plan = generate_sirius_plan(*con, "SELECT sum(val) FROM big_left");
    INFO(tree_to_string(plan.get()));

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_AGGREGATE);
    REQUIRE(merge != nullptr);
    REQUIRE(merge->children.size() == 1);
    CHECK(merge->children[0]->type == SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE);
  }

  SECTION("AVG records its two-column local accumulator schema below MERGE_AGGREGATE")
  {
    // AVG(INTEGER) accumulates in 128 bits (a wide integer sum), so its local sum is
    // DECIMAL(38, 0) and its count BIGINT.
    auto plan = generate_sirius_plan(
      *con, "SELECT avg(val) FROM big_left", {OptimizerType::AGGREGATE_FUNCTION_REWRITER});
    INFO(tree_to_string(plan.get()));

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_AGGREGATE);
    REQUIRE(merge != nullptr);
    REQUIRE(merge->get_types().size() == 1);
    REQUIRE(merge->children.size() == 1);

    auto* local = merge->children[0].get();
    REQUIRE(local->type == SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE);
    duckdb::vector<sirius::logical_type> const expected_local_types{
      sirius::logical_type::make_decimal(38, 0),
      sirius::logical_type::make(sirius::type_id::BIGINT)};
    CHECK(local->get_types() == expected_local_types);
  }

  SECTION("AVG widens its DECIMAL local sum carrier to DECIMAL(38, scale) below MERGE_AGGREGATE")
  {
    auto plan = generate_sirius_plan(
      *con, "SELECT avg(amount) FROM decimal_values", {OptimizerType::AGGREGATE_FUNCTION_REWRITER});
    INFO(tree_to_string(plan.get()));

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_AGGREGATE);
    REQUIRE(merge != nullptr);
    REQUIRE(merge->get_types().size() == 1);
    REQUIRE(merge->children.size() == 1);

    auto* local = merge->children[0].get();
    REQUIRE(local->type == SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE);
    REQUIRE(local->get_types().size() == 2);
    CHECK(local->get_types()[0] == sirius::logical_type::make_decimal(38, 2));
    CHECK(local->get_types()[1].id() == sirius::type_id::BIGINT);
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - DISTINCT lowers to a zero-aggregate grouped aggregate",
                 "[plan_tree_shape][isolated_context]")
{
  SECTION("plain DISTINCT keys the whole row in order and needs no projection")
  {
    auto plan = generate_sirius_plan(*con, "SELECT DISTINCT id, val FROM big_left");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_distinct_wrap_chain(plan.get());
    CHECK(aggregate->group_idx == std::vector<int>{0, 1});
    CHECK(aggregate->get_output_grouping_indices() == std::vector<int>{0, 1});

    // Every distinct target is a bare reference at its own output index, so the builder emits no
    // reorder projection.
    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::PROJECTION).empty());
  }

  SECTION("plain DISTINCT with ORDER BY still lowers to the GPU")
  {
    // LogicalDistinct::order_by is populated only for DISTINCT ON under an ORDER BY. This query
    // reaches the builder with order_by == nullptr and its ORDER BY becomes a separate
    // LOGICAL_ORDER above the distinct, so the DISTINCT ON + ORDER BY guard must not fire.
    auto plan = generate_sirius_plan(*con, "SELECT DISTINCT id, val FROM big_left ORDER BY id");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_distinct_wrap_chain(plan.get());
    CHECK(aggregate->group_idx == std::vector<int>{0, 1});
    CHECK(find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_SORT) != nullptr);
  }

  SECTION("an all-key DISTINCT ON under an ORDER BY lowers to the GPU")
  {
    // Nothing is carried, so the order only sorts the result above the distinct.
    auto plan =
      generate_sirius_plan(*con, "SELECT DISTINCT ON (id, val) id, val FROM big_left ORDER BY val");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_distinct_wrap_chain(plan.get());
    CHECK(aggregate->group_idx == std::vector<int>{0, 1});
    CHECK(find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_SORT) != nullptr);
  }

  SECTION("DISTINCT ON keys the targets in target order and reorders above the merge")
  {
    // The targets are (val, id) but the output columns are (id, val), so group position 0 reads
    // child column 1 and the builder's trailing push_projection restores the order.
    auto plan = generate_sirius_plan(*con, "SELECT DISTINCT ON (val, id) id, val FROM big_left");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_distinct_wrap_chain(plan.get());
    CHECK(aggregate->group_idx == std::vector<int>{1, 0});

    auto projections = collect(plan.get(), SiriusPhysicalOperatorType::PROJECTION);
    REQUIRE(projections.size() == 1);
    REQUIRE(projections[0]->children.size() == 1);
    CHECK(projections[0]->children[0]->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY);

    auto const& select_list =
      projections[0]->Cast<sirius::op::sirius_physical_projection>().select_list;
    REQUIRE(select_list.size() == 2);
    REQUIRE(select_list[0]->holds<sirius::ast::reference>());
    REQUIRE(select_list[1]->holds<sirius::ast::reference>());
    CHECK(select_list[0]->get<sirius::ast::reference>().column_index == 1);
    CHECK(select_list[1]->get<sirius::ast::reference>().column_index == 0);
  }

  SECTION(
    "DISTINCT ON with a key that is not an output column keeps the binder's prune "
    "projection")
  {
    // `val` is not in the select list, so the binder appends it to the projection under the
    // distinct and prunes it again above. Both columns are still distinct targets, so the builder
    // emits no projection of its own.
    auto plan = generate_sirius_plan(*con, "SELECT DISTINCT ON (id, val) id FROM big_left");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_distinct_wrap_chain(plan.get());
    CHECK(aggregate->group_idx == std::vector<int>{0, 1});

    auto projections = collect(plan.get(), SiriusPhysicalOperatorType::PROJECTION);
    REQUIRE(projections.size() == 1);
    CHECK(projections[0]->get_types().size() == 1);
    REQUIRE(projections[0]->children.size() == 1);
    CHECK(projections[0]->children[0]->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY);
  }

  SECTION("DISTINCT over an aggregate keeps sum()'s HUGEINT")
  {
    auto plan =
      generate_sirius_plan(*con, "SELECT DISTINCT val, sum(id) FROM big_left GROUP BY val");
    INFO(tree_to_string(plan.get()));

    duckdb::vector<sirius::logical_type> const planned{
      sirius::logical_type::make(sirius::type_id::INTEGER),
      sirius::logical_type::make(sirius::type_id::HUGEINT)};
    auto* aggregate = require_distinct_wrap_chain(plan.get());
    CHECK(aggregate->get_types() == planned);
    CHECK(aggregate->group_idx == std::vector<int>{0, 1});
    CHECK(find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY)->get_types() ==
          planned);
  }

  SECTION("DISTINCT ON reordering over an aggregate types the projection from the child")
  {
    auto plan = generate_sirius_plan(
      *con,
      "SELECT DISTINCT ON (s, k) k, s FROM (SELECT val AS k, sum(id) AS s FROM big_left GROUP BY "
      "val)");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_distinct_wrap_chain(plan.get());
    CHECK(aggregate->group_idx == std::vector<int>{1, 0});

    REQUIRE(plan->type == SiriusPhysicalOperatorType::PROJECTION);
    REQUIRE(plan->children.size() == 1);
    CHECK(plan->children[0]->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    CHECK(plan->get_types() == duckdb::vector<sirius::logical_type>{
                                 sirius::logical_type::make(sirius::type_id::INTEGER),
                                 sirius::logical_type::make(sirius::type_id::HUGEINT)});
  }

  SECTION("DISTINCT over nested materialized CTEs checks the body's schema")
  {
    // `d` is read twice and joined on `other`, so its definition keeps both columns and is wider
    // than the one-column body the DISTINCT reads.
    auto plan = generate_sirius_plan(
      *con,
      "SELECT DISTINCT * FROM (WITH c AS MATERIALIZED (SELECT id FROM big_left), "
      "d AS MATERIALIZED (SELECT rid, other FROM small_right) "
      "SELECT d1.rid FROM d d1 JOIN d d2 ON d1.other = d2.other JOIN c ON c.id = d1.rid) s");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_distinct_wrap_chain(plan.get());
    REQUIRE(aggregate->children.size() == 1);
    auto* outer = aggregate->children[0].get();
    REQUIRE(outer->type == SiriusPhysicalOperatorType::CTE);
    auto* inner = outer->children[1].get();
    REQUIRE(inner->type == SiriusPhysicalOperatorType::CTE);
    CHECK(inner->children[0]->get_types().size() == 2);
    CHECK(inner->get_types().size() == 1);
    CHECK(outer->get_types().size() == 1);
  }
}

// Each distinct set operation deduplicates its own rows, so the DISTINCT the binder puts over it
// must add no HASH_GROUP_BY. Any DISTINCT that can still remove rows keeps its own.
TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - DISTINCT over a deduplicating set operation plans no aggregate",
                 "[plan_tree_shape][isolated_context]")
{
  auto const group_by_count = [&](std::string const& query) {
    auto plan = generate_sirius_plan(*con, query);
    UNSCOPED_INFO(query << '\n' << tree_to_string(plan.get()));
    return collect(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY).size();
  };

  SECTION("distinct EXCEPT and INTERSECT deduplicate once")
  {
    for (std::string const keyword : {"EXCEPT", "INTERSECT"}) {
      std::string const setop =
        "SELECT id, val FROM big_left " + keyword + " SELECT rid, other FROM small_right";
      CHECK(group_by_count(setop) == 1);
      CHECK(group_by_count(setop + " ORDER BY 1") == 1);
      // The reordering projection sits above the DISTINCT, not between it and the set operation.
      CHECK(group_by_count("SELECT val, id FROM (" + setop + ")") == 1);
    }
  }

  SECTION("nested set operations deduplicate once each")
  {
    CHECK(group_by_count("(SELECT id FROM big_left EXCEPT SELECT rid FROM small_right) "
                         "INTERSECT SELECT id FROM big_left") == 2);
  }

  SECTION("UNION keeps its single DISTINCT")
  {
    // The binder plans UNION as UNION ALL under the DISTINCT, so that DISTINCT is the only dedup.
    CHECK(group_by_count("SELECT id FROM big_left UNION SELECT rid FROM small_right") == 1);
  }

  SECTION("a DISTINCT on fewer columns than the set operation still deduplicates")
  {
    CHECK(group_by_count("SELECT DISTINCT id FROM (SELECT id, val FROM big_left EXCEPT "
                         "SELECT rid, other FROM small_right)") == 2);
  }

  SECTION("a DISTINCT over an ALL form still deduplicates")
  {
    // One HASH_GROUP_BY counts the ALL form's rows per key; the DISTINCT adds the second.
    CHECK(group_by_count("SELECT DISTINCT * FROM (SELECT id FROM big_left EXCEPT ALL "
                         "SELECT rid FROM small_right)") == 2);
  }
}

TEST_CASE_METHOD(
  plan_tree_shape_fixture,
  "plan tree shape - carried DISTINCT columns lower to an all-FIRST grouped aggregate",
  "[plan_tree_shape][isolated_context][distinct]")
{
  // The chain the carried shapes share: one HASH_GROUP_BY whose aggregate list is all FIRST and
  // emits no cuDF aggregation, with the merge inheriting the FIRST flag. `first_inputs` is each
  // slot's child column in slot order.
  auto require_all_first_chain = [](sirius_physical_operator* plan,
                                    std::vector<int> const& first_inputs) {
    auto* merge = find_first(plan, SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(merge != nullptr);
    auto& merge_op = merge->Cast<sirius::op::sirius_physical_grouped_aggregate_merge>();
    CHECK(merge_op.has_first());
    CHECK(merge_op.cudf_aggregates.empty());
    CHECK(merge_op.partials_are_output());
    REQUIRE(merge->children.size() == 1);

    auto* partition = merge->children[0].get();
    REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
    CHECK(partition->Cast<sirius::op::sirius_physical_partition>().exchange() != nullptr);
    REQUIRE(partition->children.size() == 1);

    auto* hgb = partition->children[0].get();
    REQUIRE(hgb->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
    auto& aggregate = hgb->Cast<sirius::op::sirius_physical_grouped_aggregate>();
    CHECK(aggregate.cudf_aggregates.empty());
    CHECK(aggregate.cudf_aggregate_idx.empty());
    CHECK_FALSE(aggregate.has_avg);
    CHECK_FALSE(aggregate.has_count_distinct);
    CHECK(aggregate.has_first());
    // DISTINCT builds no grouping set and a plain GROUP BY builds one.
    CHECK(aggregate.grouping_sets.size() <= 1);
    CHECK(aggregate.get_types().size() == aggregate.group_idx.size() + first_inputs.size());

    std::vector<int> actual_inputs;
    for (auto const& slot : aggregate.aggregate_slots) {
      auto const* first = std::get_if<sirius::op::first_slot>(&slot);
      REQUIRE(first != nullptr);
      CHECK(first->carried_idx == actual_inputs.size());
      actual_inputs.push_back(first->input_idx);
    }
    CHECK(actual_inputs == first_inputs);
    CHECK(sirius::op::make_carried_block_layout(aggregate.aggregate_slots).source_columns ==
          first_inputs);
    return &aggregate;
  };

  // The projection the builder leaves above the merge, if any: the one whose child is the merge.
  auto projections_over_merge = [](sirius_physical_operator* plan) {
    std::vector<sirius_physical_operator*> out;
    for (auto* projection : collect(plan, SiriusPhysicalOperatorType::PROJECTION)) {
      if (projection->children.size() == 1 &&
          projection->children[0]->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY) {
        out.push_back(projection);
      }
    }
    return out;
  };

  SECTION("DISTINCT ON carries a column after its key and needs no projection")
  {
    auto plan = generate_sirius_plan(*con, "SELECT DISTINCT ON (id) id, val FROM big_left");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_all_first_chain(plan.get(), {1});
    CHECK(aggregate->group_idx == std::vector<int>{0});
    // The select list the builder writes is [#0, #1] over an operator already in that order, so
    // push_projection drops it.
    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::PROJECTION).empty());
  }

  SECTION("DISTINCT ON ordered by its key carries an unordered FIRST")
  {
    // An ORDER BY term that is a distinct target is dropped, as DuckDB's own builder drops it.
    auto plan =
      generate_sirius_plan(*con, "SELECT DISTINCT ON (id) id, val FROM big_left ORDER BY id");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_all_first_chain(plan.get(), {1});
    CHECK(aggregate->group_idx == std::vector<int>{0});
    CHECK(find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_SORT) != nullptr);
  }

  SECTION("plain DISTINCT ordered by a column outside the select list carries that column")
  {
    // `val` is added to the select list after the targets were synthesized from it, so the node is
    // two columns wide with one target, and `val` is carried.
    auto plan = generate_sirius_plan(*con, "SELECT DISTINCT id FROM big_left ORDER BY val");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_all_first_chain(plan.get(), {1});
    CHECK(aggregate->group_idx == std::vector<int>{0});
    CHECK(find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_SORT) != nullptr);
  }

  SECTION("an expression DISTINCT ON target carries both of its own columns")
  {
    // `id + val` is appended to the select list, so the one target is a bare reference to child
    // column 2 and `id` and `val` are carried. The builder's [#1, #2, #0] folds with the binder's
    // two-column prune projection into one projection over the merge.
    auto plan = generate_sirius_plan(*con, "SELECT DISTINCT ON (id + val) id, val FROM big_left");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_all_first_chain(plan.get(), {0, 1});
    CHECK(aggregate->group_idx == std::vector<int>{2});
    CHECK(aggregate->get_types().size() == 3);

    auto projections = projections_over_merge(plan.get());
    REQUIRE(projections.size() == 1);
    auto const& select_list =
      projections[0]->Cast<sirius::op::sirius_physical_projection>().select_list;
    REQUIRE(select_list.size() == 2);
    REQUIRE(select_list[0]->holds<sirius::ast::reference>());
    REQUIRE(select_list[1]->holds<sirius::ast::reference>());
    CHECK(select_list[0]->get<sirius::ast::reference>().column_index == 1);
    CHECK(select_list[1]->get<sirius::ast::reference>().column_index == 2);
  }

  SECTION("a carried column over an aggregate keeps its HUGEINT type")
  {
    // Both the aggregate and its carried FIRST retain sum()'s HUGEINT type.
    auto plan = generate_sirius_plan(
      *con,
      "SELECT DISTINCT ON (k) k, s FROM (SELECT val AS k, sum(id) AS s FROM big_left GROUP BY "
      "val)");
    INFO(tree_to_string(plan.get()));

    duckdb::vector<sirius::logical_type> const planned{
      sirius::logical_type::make(sirius::type_id::INTEGER),
      sirius::logical_type::make(sirius::type_id::HUGEINT)};
    auto* aggregate = require_all_first_chain(plan.get(), {1});
    CHECK(aggregate->group_idx == std::vector<int>{0});
    CHECK(aggregate->get_types() == planned);
    CHECK(find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY)->get_types() ==
          planned);
    CHECK(projections_over_merge(plan.get()).empty());
  }

  SECTION("a FIRST beside another aggregate carries its column after the partials")
  {
    auto plan =
      generate_sirius_plan(*con, "SELECT id, first(val), sum(val) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));

    auto* hgb = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY);
    REQUIRE(hgb != nullptr);
    auto const& aggregate = hgb->Cast<sirius::op::sirius_physical_grouped_aggregate>();
    CHECK(aggregate.has_first());
    CHECK(aggregate.cudf_aggregates ==
          std::vector<cudf::aggregation::Kind>{cudf::aggregation::Kind::SUM});
    REQUIRE(aggregate.aggregate_slots.size() == 2);
    auto const* first = std::get_if<sirius::op::first_slot>(&aggregate.aggregate_slots[0]);
    REQUIRE(first != nullptr);
    CHECK(first->input_idx == 1);
    CHECK(first->carried_idx == 0);
    auto const* sum = std::get_if<sirius::op::plain_slot>(&aggregate.aggregate_slots[1]);
    REQUIRE(sum != nullptr);
    CHECK(sum->partial_idx == 0);
    CHECK(sirius::op::make_carried_block_layout(aggregate.aggregate_slots).source_columns ==
          std::vector<int>{1});
    // The local and PARTITION schemas are the partial layout, not the declared one.
    CHECK(hgb->get_types() == aggregate.local_types);
    auto* partition = find_first(plan.get(), SiriusPhysicalOperatorType::PARTITION);
    REQUIRE(partition != nullptr);
    CHECK(partition->get_types() == aggregate.local_types);

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(merge != nullptr);
    CHECK_FALSE(
      merge->Cast<sirius::op::sirius_physical_grouped_aggregate_merge>().partials_are_output());
  }

  SECTION("a FIRST after a plain aggregate leaves the partials in output order")
  {
    auto plan =
      generate_sirius_plan(*con, "SELECT id, sum(val), first(val) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(merge != nullptr);
    CHECK(merge->Cast<sirius::op::sirius_physical_grouped_aggregate_merge>().partials_are_output());
  }

  SECTION("a FIRST after AVG's two partials is carried after both")
  {
    auto plan =
      generate_sirius_plan(*con, "SELECT id, avg(val), first(val) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));

    auto* hgb = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY);
    REQUIRE(hgb != nullptr);
    auto const& aggregate = hgb->Cast<sirius::op::sirius_physical_grouped_aggregate>();
    CHECK(aggregate.cudf_aggregates.size() == 2);
    REQUIRE(aggregate.aggregate_slots.size() == 2);
    auto const* avg = std::get_if<sirius::op::avg_slot>(&aggregate.aggregate_slots[0]);
    REQUIRE(avg != nullptr);
    CHECK(avg->sum_idx == 0);
    auto const* first = std::get_if<sirius::op::first_slot>(&aggregate.aggregate_slots[1]);
    REQUIRE(first != nullptr);
    CHECK(first->carried_idx == 0);
  }

  SECTION("a FIRST of a group key builds")
  {
    // The hoist gives the FIRST's argument its own child column, so the key is carried as a copy.
    auto plan = generate_sirius_plan(*con, "SELECT id, first(id) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_all_first_chain(plan.get(), {1});
    CHECK(aggregate->group_idx == std::vector<int>{0});
  }

  SECTION("a GROUP BY whose only aggregates are FIRST takes the same route")
  {
    // An all-FIRST GROUP BY builds the same operator.
    auto plan = generate_sirius_plan(*con, "SELECT id, first(val) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));

    auto* aggregate = require_all_first_chain(plan.get(), {1});
    CHECK(aggregate->group_idx == std::vector<int>{0});
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - FIRST beside a supported aggregate FILTER runs on the GPU",
                 "[plan_tree_shape][isolated_context]")
{
  auto plan = generate_sirius_plan(
    *con, "SELECT id, first(val), sum(val) FILTER (WHERE val > 0) FROM big_left GROUP BY id");
  auto* local = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY);
  REQUIRE(local != nullptr);
  CHECK(local->Cast<sirius::op::sirius_physical_grouped_aggregate>().has_first());
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - unsupported DISTINCT shapes are rejected at plan time",
                 "[plan_tree_shape][isolated_context][distinct][row_selector]")
{
  // The builder's own guards throw duckdb::NotImplementedException specifically: SiriusContext
  // reports that type as an unsupported shape and logs the message, where a plain std::exception
  // would still fall back but be reported as a plan failure.
  auto require_rejected = [&](std::string const& query,
                              std::string const& message_fragment,
                              std::vector<OptimizerType> const& also_disabled = {}) {
    INFO(query);
    try {
      generate_sirius_plan(*con, query, also_disabled);
    } catch (NotImplementedException const& e) {
      REQUIRE_THAT(std::string(e.what()), Catch::Matchers::ContainsSubstring(message_fragment));
      return;
    } catch (std::exception const& e) {
      FAIL("expected a NotImplementedException containing: " << message_fragment
                                                             << ", got: " << e.what());
    }
    FAIL("expected a NotImplementedException containing: " << message_fragment);
  };

  // The shared reject_nested_column_operation() throws std::runtime_error, so this one asserts the
  // message only.
  auto require_rejected_any = [&](std::string const& query, std::string const& message_fragment) {
    INFO(query);
    try {
      generate_sirius_plan(*con, query);
    } catch (std::exception const& e) {
      REQUIRE_THAT(std::string(e.what()), Catch::Matchers::ContainsSubstring(message_fragment));
      return;
    }
    FAIL("expected an exception containing: " << message_fragment);
  };

  SECTION("a collated distinct target is not a plain reference to any output column")
  {
    // Binder::BindModifiers pushes the default collation over every distinct target, so a VARCHAR
    // key under a non-binary default_collation arrives as a call rather than as a bare reference:
    // the only route ordinary SQL has into the not-a-bare-reference arm. The integration suite's
    // collation case runs the same shape but can only watch the fallback counter, which every guard
    // moves, so this is where that arm's message is pinned.
    //
    // default_collation is GLOBAL_DEFAULT-scoped, but Catch2 rebuilds the fixture -- and with it
    // the DuckDB instance -- for every leaf section, so the setting dies with this section.
    auto collate = con->Query("SET default_collation = 'nocase'");
    REQUIRE(collate);
    REQUIRE_FALSE(collate->HasError());

    require_rejected("SELECT DISTINCT pname FROM parts",
                     "no distinct target is a plain reference to output column 0");
  }

  SECTION("the not-a-bare-reference message names the offending target")
  {
    // Target 0 reads child column 1 and target 1 is the collated call, so the uncovered output
    // column 0 shares an index with a target that is a plain reference.
    auto collate = con->Query("SET default_collation = 'nocase'");
    REQUIRE(collate);
    REQUIRE_FALSE(collate->HasError());

    require_rejected("SELECT DISTINCT ON (pk, pname) 1 AS c, pk, pname FROM parts",
                     "output column 0 (falling back to CPU); target 1 is");
  }

  SECTION("a nested distinct key is rejected before the child is planned")
  {
    auto create = con->Query("CREATE TABLE nested_keys (id INTEGER, s STRUCT(x INTEGER))");
    REQUIRE(create);
    REQUIRE_FALSE(create->HasError());

    // The check runs before create_plan(*op.children[0]), so the message names the column rather
    // than the scan failing first.
    require_rejected_any("SELECT DISTINCT * FROM nested_keys", "is unsupported in DISTINCT");
  }

  SECTION("an all-FIRST list over several grouping sets is refused")
  {
    // The set expansion copies no carried columns.
    require_rejected("SELECT id, first(val) FROM big_left GROUP BY ROLLUP (id)",
                     "grouped FIRST is not supported over several grouping sets");
  }

  SECTION("an all-FIRST list beside a grouping function is refused")
  {
    // The set expansion copies no carried columns.
    require_rejected(
      "SELECT id, first(val), GROUPING(id) FROM big_left GROUP BY GROUPING SETS ((id))",
      "grouped FIRST is not supported over several grouping sets");
  }

  SECTION("a FIRST beside another aggregate over several grouping sets is refused")
  {
    require_rejected("SELECT id, first(val), sum(val) FROM big_left GROUP BY ROLLUP (id)",
                     "grouped FIRST is not supported over several grouping sets");
  }

  SECTION("an exported ordered or FILTERed FIRST state is refused")
  {
    // DuckDB rewrites neither an ordered first nor an ordered last to arg_min_null / arg_max_null
    // when the state is exported.
    require_rejected("SELECT id, first(val ORDER BY val) EXPORT_STATE FROM big_left GROUP BY id",
                     "first() with an ORDER BY or FILTER and EXPORT_STATE");
    require_rejected(
      "SELECT id, first(val) FILTER (val > 0) EXPORT_STATE FROM big_left GROUP BY id",
      "first() with an ORDER BY or FILTER and EXPORT_STATE");
    require_rejected("SELECT id, last(val ORDER BY val) EXPORT_STATE FROM big_left GROUP BY id",
                     "An ORDER BY on an aggregate other than first()");
  }

  // DuckDB keeps the ORDER BY of an aggregate not marked order-insensitive, such as avg.
  SECTION("an ORDER BY that can change a non-FIRST aggregate's result is refused")
  {
    auto const* query =
      GENERATE("SELECT id, avg(val::DOUBLE ORDER BY val DESC) FROM big_left GROUP BY id",
               "SELECT avg(val::DOUBLE ORDER BY id) FROM big_left",
               "SELECT id, stddev_samp(val ORDER BY val DESC) FROM big_left GROUP BY id",
               "SELECT id, sum(val::DOUBLE ORDER BY val DESC) FROM big_left GROUP BY id");
    require_rejected(query, "An ORDER BY on an aggregate other than first()");
  }

  SECTION("an ORDER BY that cannot change a non-FIRST aggregate's result is dropped")
  {
    auto const* query =
      GENERATE("SELECT id, avg(val ORDER BY val DESC) FROM big_left GROUP BY id",
               "SELECT avg(val ORDER BY id) FROM big_left",
               "SELECT id, avg(val::DECIMAL(10, 2) ORDER BY val DESC) FROM big_left GROUP BY id",
               "SELECT id, avg(val::DOUBLE ORDER BY id) FROM big_left GROUP BY id");
    INFO(query);
    REQUIRE_NOTHROW(generate_sirius_plan(*con, query));
  }

  SECTION("a DISTINCT ON ORDER BY key over NOCASE, lower() or upper() is refused")
  {
    // DuckDB projects an explicit lower() or upper() key below the Distinct.
    auto const* query =
      GENERATE("SELECT DISTINCT ON (pk) pk, pname FROM parts ORDER BY pk, pname COLLATE NOCASE",
               "SELECT DISTINCT ON (pk) pk, pname FROM parts ORDER BY pk, lower(pname)",
               "SELECT DISTINCT ON (pk) pk, pname FROM parts ORDER BY pk, upper(pname) DESC");
    require_rejected(query, "DISTINCT ON with a NOCASE-collated, lower() or upper() ORDER BY key");
  }

  SECTION("an ordered FIRST over a NOCASE, lower() or upper() key is refused")
  {
    auto const* query =
      GENERATE("SELECT pk, first(pk ORDER BY pname COLLATE NOCASE) FROM parts GROUP BY pk",
               "SELECT pk, last(pk ORDER BY lower(pname)) FROM parts GROUP BY pk",
               "SELECT pk, first(pk ORDER BY upper(pname)) FROM parts GROUP BY pk",
               "SELECT pk, first(pk ORDER BY pname COLLATE NOCASE), max(lower(pname)) FROM parts "
               "GROUP BY pk",
               "SELECT pk, arg_min(pk, lower(pname)) FROM parts GROUP BY pk",
               "SELECT pk, min(pname COLLATE NOCASE) FROM parts GROUP BY pk");
    require_rejected(query, "NOCASE-collated, lower() or upper() ORDER BY key");
  }

  // An overload registered under create_sort_key joins the built-in's catalog set, and DuckDB's
  // rewrite then binds it for an INTEGER key. Decoded as the built-in, it would keep the smallest
  // `val` where the overload ranks by -val.
  SECTION("an ordered FIRST over a registered create_sort_key overload is refused")
  {
    con->context->RunFunctionInTransaction([&]() {
      ScalarFunction negated_key(
        "create_sort_key",
        {LogicalType::INTEGER, LogicalType::VARCHAR},
        LogicalType::BIGINT,
        [](DataChunk& args, ExpressionState&, Vector& result) {
          UnaryExecutor::Execute<int32_t, int64_t>(
            args.data[0], result, args.size(), [](int32_t x) { return -int64_t{x}; });
        });
      CreateScalarFunctionInfo info(negated_key);
      info.on_conflict = OnCreateConflict::ALTER_ON_CONFLICT;
      Catalog::GetSystemCatalog(*con->context).CreateFunction(*con->context, info);
    });
    require_rejected("SELECT id, first(val ORDER BY val) FROM big_left GROUP BY id",
                     "Unsupported expression in aggregate (falling back to CPU): create_sort_key");
  }

  // An unordered any_value decodes to a FILTERed first, so it takes first's refusals.
  SECTION("an unordered any_value is refused where a FILTERed FIRST is")
  {
    require_rejected("SELECT any_value(val) FROM big_left",
                     "first() with a FILTER clause and no GROUP BY");
    require_rejected("SELECT id, any_value(val) FROM big_left GROUP BY ROLLUP (id)",
                     "grouped FIRST is not supported over several grouping sets");
  }

  // Testing a volatile value for NULL would evaluate it twice, so the decode leaves it alone, and
  // no translation exists for any_value. error() translates, so only the decode refuses this.
  SECTION("an any_value over a volatile value is not decoded")
  {
    require_rejected(
      "SELECT id % 2 AS g, any_value(CASE WHEN val < id THEN error('val below id') ELSE val END) "
      "FROM big_left GROUP BY id % 2",
      "Unsupported expression in aggregate (falling back to CPU): any_value(");
  }

  // Another schema's arg_min, any_value or create_sort_key can carry the built-in's signatures,
  // so only the catalog entry each was bound from tells it apart. Decoded as the built-in, it would
  // skip its own callbacks.
  SECTION("selector functions from another schema are not decoded")
  {
    REQUIRE_FALSE(con->Query("CREATE SCHEMA custom")->HasError());
    con->context->RunFunctionInTransaction([&]() {
      auto& catalog = Catalog::GetCatalog(*con->context, Identifier::InvalidCatalog());
      // Outside a statement, a catalog write must mark its database modified, and only the system
      // catalog takes the internal entries a function info defaults to.
      MetaTransaction::Get(*con->context).ModifyDatabase(catalog.GetAttached(), {});
      // GetFunctions() leaves a set unnamed, and the entry takes the set's name.
      for (auto [name, functions] : {std::pair{"arg_min", ArgMinFun::GetFunctions()},
                                     std::pair{"any_value", AnyValueFun::GetFunctions()}}) {
        functions.name = Identifier(name);
        CreateAggregateFunctionInfo info(std::move(functions));
        info.SetQualification(Identifier::InvalidCatalog(), Identifier("custom"));
        info.internal = false;
        catalog.CreateFunction(*con->context, info);
      }
      ScalarFunctionSet sort_key(Identifier("create_sort_key"));
      sort_key.AddFunction(CreateSortKeyFun::GetFunction());
      CreateScalarFunctionInfo info(std::move(sort_key));
      info.SetQualification(Identifier::InvalidCatalog(), Identifier("custom"));
      info.internal = false;
      catalog.CreateFunction(*con->context, info);
    });
    // A FIRST refusal names arg_min() too, so the fragments start at the translator's message.
    require_rejected("SELECT id % 2 AS g, custom.arg_min(val, id) FROM big_left GROUP BY id % 2",
                     "Unsupported expression in aggregate (falling back to CPU): arg_min(");
    require_rejected("SELECT id % 2 AS g, custom.any_value(val) FROM big_left GROUP BY id % 2",
                     "Unsupported expression in aggregate (falling back to CPU): any_value(");
    // Undecoded, the key stays an ORDER BY the GPU cannot translate.
    require_rejected(
      "SELECT id % 2 AS g, arg_min(val, custom.create_sort_key(id, 'ASC NULLS LAST')) "
      "FROM big_left GROUP BY id % 2",
      "Unsupported expression in aggregate (falling back to CPU): create_sort_key");
  }

  // A collated min takes its arg_min implementation from an unqualified lookup, which an arg_min
  // in the default database's main schema shadows. Decoded, the query reaches the NOCASE refusal.
  // Refused as not DuckDB's, it stays an arg_min the GPU cannot translate.
  SECTION("a collated min whose arg_min is shadowed on the search path is not decoded")
  {
    auto const* query = "SELECT pk, min(pname COLLATE NOCASE) FROM parts GROUP BY pk";
    require_rejected(query, "NOCASE-collated, lower() or upper() ORDER BY key");
    con->context->RunFunctionInTransaction([&]() {
      auto functions = ArgMinFun::GetFunctions();
      functions.name = Identifier("arg_min");
      CreateAggregateFunctionInfo info(std::move(functions));
      info.SetQualification(Identifier::InvalidCatalog(), Identifier("main"));
      info.internal = false;
      auto& catalog = Catalog::GetCatalog(*con->context, Identifier::InvalidCatalog());
      MetaTransaction::Get(*con->context).ModifyDatabase(catalog.GetAttached(), {});
      catalog.CreateFunction(*con->context, info);
    });
    require_rejected(query, "Unsupported expression in aggregate (falling back to CPU): arg_min(");
  }

  SECTION("an ungrouped ordered FIRST is refused")
  {
    // The ungrouped operator takes the first row of each batch, which no ORDER BY steers.
    require_rejected("SELECT first(val ORDER BY val) FROM big_left",
                     "first() with an ORDER BY clause");
  }

  SECTION("an ordered FIRST over several grouping sets is refused")
  {
    require_rejected("SELECT id, first(val ORDER BY val) FROM big_left GROUP BY ROLLUP (id)",
                     "grouped FIRST is not supported over several grouping sets");
  }

  SECTION("a nested aggregate ORDER BY key is refused")
  {
    auto create = con->Query("CREATE TABLE nested_order (id INTEGER, s STRUCT(x INTEGER))");
    REQUIRE(create);
    REQUIRE_FALSE(create->HasError());
    require_rejected_any("SELECT id, first(id ORDER BY s) FROM nested_order GROUP BY id",
                         "is unsupported in an aggregate ORDER BY");
  }

  SECTION("a sort key DuckDB moved below the aggregate falls back when another aggregate reads it")
  {
    // The shared create_sort_key is also max()'s input, so it cannot become the FIRSTs' key
    // columns.
    require_rejected(
      "SELECT id, first(val ORDER BY val), first(id ORDER BY val), "
      "max(create_sort_key(val, 'ASC NULLS LAST')) FROM big_left GROUP BY id",
      "create_sort_key");
  }

  SECTION("an ungrouped ordered LAST is refused")
  {
    require_rejected("SELECT last(val ORDER BY val) FROM big_left",
                     "first() with an ORDER BY clause");
  }

  SECTION("an unordered LAST still falls back")
  {
    require_rejected("SELECT id, last(val) FROM big_left GROUP BY id", "last");
  }

  SECTION("an ungrouped FIRST with a FILTER is refused")
  {
    // The ungrouped operator has no carried block to hold the FILTER mask.
    require_rejected("SELECT first(val) FILTER (WHERE val > 3) FROM big_left",
                     "first() with a FILTER clause and no GROUP BY");
  }

  SECTION("an ungrouped arg_min is refused as an ordered FIRST")
  {
    require_rejected("SELECT arg_min(val, id) FROM big_left", "first() with an ORDER BY clause");
  }

  SECTION("an arg_min over a grouping set is refused as a FIRST")
  {
    require_rejected("SELECT id, arg_max(val, id) FROM big_left GROUP BY ROLLUP (id)",
                     "grouped FIRST is not supported over several grouping sets");
  }

  // Ungrouped, a decoded selector is refused as an ordered first(), so the two messages tell a
  // decoded aggregate from one left alone.
  SECTION("a volatile arg_min is not decoded")
  {
    // The eligibility mask would evaluate random() a second time.
    auto const* query = GENERATE("SELECT arg_min(random(), id) FROM big_left",
                                 "SELECT arg_max(val, random()) FROM big_left");
    require_rejected(query, "Unsupported expression in aggregate");
  }

  // The eligibility mask would test the STRUCT for NULL, which cuDF's AST cannot do.
  SECTION("a NULL-skipping selector over a nested value is not decoded")
  {
    auto const* query = GENERATE(
      "SELECT id % 2 AS g, arg_max({'v': val}, id) FROM big_left GROUP BY id % 2",
      "SELECT id % 2 AS g, any_value({'v': val} ORDER BY id) FROM big_left GROUP BY id % 2");
    require_rejected(query, "Unsupported expression in aggregate");
  }

  SECTION("a NULL-keeping selector over a nested value still decodes")
  {
    auto plan = generate_sirius_plan(
      *con, "SELECT id % 2 AS g, arg_max_null({'v': val}, id) FROM big_left GROUP BY id % 2");
    REQUIRE(find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY) != nullptr);
  }

  SECTION("a volatile value the eligibility mask does not read still decodes")
  {
    require_rejected("SELECT first(random() ORDER BY id) FROM big_left",
                     "first() with an ORDER BY clause and no GROUP BY");
  }

  // The decode leaves an unordered any_value over a nested value alone, and nothing translates
  // any_value. The STRUCT literal translates, so the refusal names the aggregate.
  SECTION("an unordered any_value over a nested value is not decoded")
  {
    require_rejected("SELECT id % 2 AS g, any_value({'v': val}) FROM big_left GROUP BY id % 2",
                     "any_value(");
  }

  SECTION("an exported row selector state is not decoded")
  {
    auto const* query =
      GENERATE("SELECT id, arg_min(val, id) EXPORT_STATE FROM big_left GROUP BY id",
               "SELECT id, arg_max_null(val, id) EXPORT_STATE FROM big_left GROUP BY id",
               "SELECT id, any_value(val) EXPORT_STATE FROM big_left GROUP BY id");
    require_rejected(query, "Unsupported expression in aggregate");
  }

  SECTION("the N-row arg_min is not decoded")
  {
    REQUIRE_THROWS(
      generate_sirius_plan(*con, "SELECT id, arg_min(val, id, 2) FROM big_left GROUP BY id"));
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - an ordered FIRST carries its ORDER BY keys",
                 "[plan_tree_shape][isolated_context][distinct][row_selector]")
{
  using sirius::op::order_key;
  constexpr auto ascending  = cudf::order::ASCENDING;
  constexpr auto descending = cudf::order::DESCENDING;
  // DuckDB sorts NULLs last by default, and cuDF's frame reverses a descending key's null order.
  constexpr auto nulls_last_ascending  = cudf::null_order::AFTER;
  constexpr auto nulls_last_descending = cudf::null_order::BEFORE;

  // The local aggregate's FIRST slots, the merge above it, and the carried block they share.
  struct ordered_chain {
    sirius::op::sirius_physical_grouped_aggregate const* local;
    sirius::op::carried_block_layout block;
    std::vector<sirius::op::first_slot> firsts;
  };
  auto require_ordered_chain = [](sirius_physical_operator* plan) {
    auto* merge = find_first(plan, SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(merge != nullptr);
    auto const& merge_op = merge->Cast<sirius::op::sirius_physical_grouped_aggregate_merge>();
    auto* hgb            = find_first(plan, SiriusPhysicalOperatorType::HASH_GROUP_BY);
    REQUIRE(hgb != nullptr);
    auto const& local = hgb->Cast<sirius::op::sirius_physical_grouped_aggregate>();
    ordered_chain chain{&local, sirius::op::make_carried_block_layout(local.aggregate_slots), {}};
    for (auto const& slot : local.aggregate_slots) {
      if (auto const* first = std::get_if<sirius::op::first_slot>(&slot)) {
        chain.firsts.push_back(*first);
      }
    }
    CHECK(merge_op.partial_layout().num_carried() == chain.block.source_columns.size());
    // Order keys or masks after the FIRST columns must be dropped by the merge.
    CHECK(merge_op.partials_are_output() ==
          (chain.block.source_columns.size() == chain.firsts.size()));
    CHECK(hgb->get_types() == local.local_types);
    CHECK(local.local_types.size() == local.partial_layout().num_columns());
    return chain;
  };

  SECTION("the GROUP BY form is decoded from arg_min_null")
  {
    // Columns: id 0, val 1, both the FIRST's value and its ORDER BY key.
    auto plan = generate_sirius_plan(
      *con, "SELECT id, first(val ORDER BY val DESC) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    CHECK(chain.local->cudf_aggregates.empty());
    REQUIRE(chain.firsts.size() == 1);
    CHECK(chain.firsts[0].input_idx == 1);
    CHECK(
      chain.firsts[0].order ==
      std::vector<order_key>{
        {.input_idx = 1, .column_order = descending, .null_precedence = nulls_last_descending}});
    CHECK(chain.block.source_columns == std::vector<int>{1});
    CHECK(chain.block.selectors[0].order.key_positions == std::vector<cudf::size_type>{0});
  }

  SECTION("equal volatile FIRST values get a column each")
  {
    // Two calls to a volatile expression can differ, so they must not share a column. error() is a
    // volatile function the GPU translates.
    auto plan = generate_sirius_plan(
      *con,
      "SELECT id % 2 AS g, "
      "first(CASE WHEN val < id THEN error('val below id') ELSE val END ORDER BY id), "
      "first(CASE WHEN val < id THEN error('val below id') ELSE val END ORDER BY id DESC) "
      "FROM big_left GROUP BY id % 2");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    CHECK(chain.firsts[0].input_idx != chain.firsts[1].input_idx);
    // The key id still shares, so only the value's volatility keeps the values apart.
    REQUIRE(chain.firsts[0].order.size() == 1);
    REQUIRE(chain.firsts[1].order.size() == 1);
    CHECK(chain.firsts[0].order[0].input_idx == chain.firsts[1].order[0].input_idx);
  }

  SECTION("with both aggregate rewriters off the ORDER BY arrives on the FIRST")
  {
    auto plan = generate_sirius_plan(
      *con,
      "SELECT id, first(val ORDER BY val DESC) FROM big_left GROUP BY id",
      {OptimizerType::EXPRESSION_REWRITER, OptimizerType::AGGREGATE_FUNCTION_REWRITER});
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 1);
    CHECK(
      chain.firsts[0].order ==
      std::vector<order_key>{
        {.input_idx = 1, .column_order = descending, .null_precedence = nulls_last_descending}});
  }

  SECTION("with both aggregate rewriters off an ordered any_value keeps its ORDER BY")
  {
    // DuckDB's rewrite to arg_min over a sort key does not run, so the decode reads any_value.
    auto plan = generate_sirius_plan(
      *con,
      "SELECT id % 2 AS g, any_value(val ORDER BY id DESC) FROM big_left GROUP BY id % 2",
      {OptimizerType::EXPRESSION_REWRITER, OptimizerType::AGGREGATE_FUNCTION_REWRITER});
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 1);
    REQUIRE(chain.firsts[0].order.size() == 1);
    CHECK(chain.firsts[0].order[0].column_order == descending);
    CHECK(chain.firsts[0].order[0].null_precedence == nulls_last_descending);
    // The mask is `val IS NOT NULL`, so the decode must not drop it.
    CHECK(chain.firsts[0].eligibility.has_value());
  }

  SECTION("with both aggregate rewriters off a FIRST ordered by its group key is unordered")
  {
    // Only the aggregate hoist's own Simplify removes the key here. Without it the list loses the
    // shortcut.
    auto plan = generate_sirius_plan(
      *con,
      "SELECT id, first(val ORDER BY id) FROM big_left GROUP BY id",
      {OptimizerType::EXPRESSION_REWRITER, OptimizerType::AGGREGATE_FUNCTION_REWRITER});
    INFO(tree_to_string(plan.get()));
    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(merge != nullptr);
    CHECK(merge->Cast<sirius::op::sirius_physical_grouped_aggregate_merge>().partials_are_output());
    auto* hgb = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY);
    REQUIRE(hgb != nullptr);
    auto const block = sirius::op::make_carried_block_layout(
      hgb->Cast<sirius::op::sirius_physical_grouped_aggregate>().aggregate_slots);
    REQUIRE(block.selectors.size() == 1);
    CHECK(block.selectors[0].any_row());
  }

  SECTION("with both aggregate rewriters off FIRSTs sharing an ORDER BY project its key once")
  {
    // Columns: id 0, val 1, the first FIRST's value and the shared key, the second FIRST's value 2.
    auto plan = generate_sirius_plan(
      *con,
      "SELECT id, first(val ORDER BY val), first(id ORDER BY val) FROM big_left GROUP BY id",
      {OptimizerType::EXPRESSION_REWRITER, OptimizerType::AGGREGATE_FUNCTION_REWRITER});
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    CHECK(chain.firsts[0].order == chain.firsts[1].order);
    CHECK(chain.block.source_columns == std::vector<int>{1, 2});
    CHECK(chain.block.selectors[0].order.key_positions == std::vector<cudf::size_type>{0});
  }

  SECTION("a user-written arg_min_null over create_sort_key is decoded")
  {
    // Columns: id 0, val 1, both the value and the key. DESC NULLS FIRST maps to cuDF's AFTER.
    auto plan =
      generate_sirius_plan(*con,
                           "SELECT id, arg_min_null(val, create_sort_key(val, 'DESC NULLS "
                           "FIRST')) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 1);
    CHECK(
      chain.firsts[0].order ==
      std::vector<order_key>{
        {.input_idx = 1, .column_order = descending, .null_precedence = cudf::null_order::AFTER}});
    CHECK_FALSE(chain.firsts[0].eligibility.has_value());
  }

  SECTION("an ordered LAST is a FIRST under the reversed direction and NULL placement")
  {
    auto const require_last = [&](std::string const& modifiers,
                                  cudf::order column_order,
                                  cudf::null_order null_precedence) {
      auto const query =
        "SELECT id, last(val ORDER BY val " + modifiers + ") FROM big_left GROUP BY id";
      INFO(query);
      auto plan = generate_sirius_plan(*con, query);
      INFO(tree_to_string(plan.get()));
      auto const chain = require_ordered_chain(plan.get());
      REQUIRE(chain.firsts.size() == 1);
      CHECK(chain.firsts[0].order ==
            std::vector<order_key>{
              {.input_idx = 1, .column_order = column_order, .null_precedence = null_precedence}});
    };
    // ASC NULLS LAST becomes DESC NULLS FIRST, and so on. cuDF's AFTER is DuckDB's NULLS FIRST
    // under DESC.
    require_last("", descending, cudf::null_order::AFTER);
    require_last("DESC", ascending, cudf::null_order::BEFORE);
    require_last("NULLS FIRST", descending, nulls_last_descending);
    require_last("DESC NULLS FIRST", ascending, nulls_last_ascending);
  }

  SECTION("LASTs sharing an ORDER BY get the key DuckDB moved below the aggregate")
  {
    bool key_below_aggregate = false;
    auto const inspect       = [&](LogicalOperator const& root) {
      auto const* node = &root;
      while (node->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
             !node->children.empty()) {
        node = node->children[0].get();
      }
      REQUIRE(node->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
      REQUIRE(node->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION);
      for (auto const& expression : node->children[0]->expressions) {
        if (expression->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
            expression->Cast<BoundFunctionExpression>().Function().GetName().GetIdentifierName() ==
              "create_sort_key") {
          key_below_aggregate = true;
        }
      }
      for (auto const& expression : node->expressions) {
        auto const& aggregate = expression->Cast<BoundAggregateExpression>();
        CHECK(aggregate.Function().GetName().GetIdentifierName() == "arg_max_null");
        CHECK(aggregate.GetChildren()[1]->GetExpressionClass() == ExpressionClass::BOUND_REF);
      }
    };
    auto plan = generate_sirius_plan(
      *con,
      "SELECT id, last(val ORDER BY val), last(id ORDER BY val) FROM big_left GROUP BY id",
      {},
      true,
      nullptr,
      true,
      inspect);
    CHECK(key_below_aggregate);
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    CHECK(chain.firsts[0].order == chain.firsts[1].order);
    CHECK(
      chain.firsts[0].order ==
      std::vector<order_key>{
        {.input_idx = 1, .column_order = descending, .null_precedence = cudf::null_order::AFTER}});
  }

  SECTION("a LAST and a FIRST under the reversed order share one row")
  {
    auto plan =
      generate_sirius_plan(*con,
                           "SELECT id, last(val ORDER BY val), first(id ORDER BY val DESC "
                           "NULLS FIRST) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    CHECK(chain.firsts[0].order == chain.firsts[1].order);
  }

  // The LASTs' shared sort key is inlined over `val`, which the FIRST's own key already projects.
  SECTION("LASTs sharing an ORDER BY and a FIRST under the reversed order share one row")
  {
    auto const require_one_order = [&](std::string const& query) {
      INFO(query);
      auto plan = generate_sirius_plan(*con, query);
      INFO(tree_to_string(plan.get()));
      auto const chain = require_ordered_chain(plan.get());
      REQUIRE(chain.firsts.size() == 3);
      CHECK(chain.firsts[0].order == chain.firsts[1].order);
      CHECK(chain.firsts[0].order == chain.firsts[2].order);
    };
    require_one_order(
      "SELECT id, last(val ORDER BY val), last(id ORDER BY val), first(id ORDER BY val DESC NULLS "
      "FIRST) FROM big_left GROUP BY id");
    require_one_order(
      "SELECT id, first(val ORDER BY val), first(id ORDER BY val), last(id ORDER BY val DESC NULLS "
      "FIRST) FROM big_left GROUP BY id");
  }

  SECTION("an ordered FIRST or LAST with DISTINCT is decoded without it")
  {
    // DuckDB passes DISTINCT through its rewrite, which the GPU refuses on anything but COUNT.
    auto const require_decoded = [&](std::string const& query, cudf::null_order null_precedence) {
      INFO(query);
      auto plan = generate_sirius_plan(*con, query);
      INFO(tree_to_string(plan.get()));
      auto const chain = require_ordered_chain(plan.get());
      REQUIRE(chain.firsts.size() == 1);
      CHECK(chain.firsts[0].order ==
            std::vector<order_key>{
              {.input_idx = 1, .column_order = descending, .null_precedence = null_precedence}});
    };
    require_decoded("SELECT id, first(DISTINCT val ORDER BY val DESC) FROM big_left GROUP BY id",
                    nulls_last_descending);
    require_decoded("SELECT id, last(DISTINCT val ORDER BY val) FROM big_left GROUP BY id",
                    cudf::null_order::AFTER);
  }

  SECTION("an ordered FIRST beside a SUM carries its key after the FIRST")
  {
    // Columns: g 0, the FIRST's value val 1, its key id 2, the SUM's input 3.
    auto plan = generate_sirius_plan(
      *con, "SELECT id % 2 AS g, first(val ORDER BY id), sum(val) FROM big_left GROUP BY id % 2");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    CHECK(chain.local->cudf_aggregates ==
          std::vector<cudf::aggregation::Kind>{cudf::aggregation::Kind::SUM});
    CHECK(chain.block.source_columns == std::vector<int>{1, 2});
    CHECK(chain.block.selectors[0].order.key_positions == std::vector<cudf::size_type>{1});
    CHECK(chain.block.selectors[0].order.column_order == std::vector<cudf::order>{ascending});
    CHECK(chain.block.selectors[0].order.null_precedence ==
          std::vector<cudf::null_order>{nulls_last_ascending});
  }

  SECTION("FIRSTs sharing an ORDER BY get the key DuckDB moved below the aggregate")
  {
    // The common-subexpression pass projects the one create_sort_key both rewrites share, so the
    // planner must inline it. The logical check fails if DuckDB stops producing that shape.
    bool key_below_aggregate = false;
    auto const inspect       = [&](LogicalOperator const& root) {
      auto const* node = &root;
      while (node->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
             !node->children.empty()) {
        node = node->children[0].get();
      }
      REQUIRE(node->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
      REQUIRE(node->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION);
      for (auto const& expression : node->children[0]->expressions) {
        if (expression->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
            expression->Cast<BoundFunctionExpression>().Function().GetName().GetIdentifierName() ==
              "create_sort_key") {
          key_below_aggregate = true;
        }
      }
      for (auto const& expression : node->expressions) {
        auto const& aggregate = expression->Cast<BoundAggregateExpression>();
        CHECK(aggregate.Function().GetName().GetIdentifierName() == "arg_min_null");
        CHECK(aggregate.GetChildren()[1]->GetExpressionClass() == ExpressionClass::BOUND_REF);
      }
    };
    auto plan = generate_sirius_plan(
      *con,
      "SELECT id, first(val ORDER BY val), first(id ORDER BY val) FROM big_left GROUP BY id",
      {},
      true,
      nullptr,
      true,
      inspect);
    CHECK(key_below_aggregate);
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    CHECK(chain.firsts[0].order.size() == 1);
    CHECK(chain.firsts[0].order == chain.firsts[1].order);
    CHECK(chain.firsts[0].order[0].column_order == ascending);
    CHECK(chain.block.selectors[0].order.key_positions == std::vector<cudf::size_type>{0});
  }

  SECTION("FIRSTs sharing a two-key ORDER BY keep both keys")
  {
    auto plan =
      generate_sirius_plan(*con,
                           "SELECT id % 2 AS g, first(val ORDER BY val, id DESC), "
                           "first(id ORDER BY val, id DESC) FROM big_left GROUP BY id % 2");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    REQUIRE(chain.firsts[0].order.size() == 2);
    CHECK(chain.firsts[0].order == chain.firsts[1].order);
    CHECK(chain.firsts[0].order[0].column_order == ascending);
    CHECK(chain.firsts[0].order[1].column_order == descending);
    CHECK(chain.firsts[0].order[1].null_precedence == nulls_last_descending);
    // Each key is also one of the two FIRSTs' values, so the selector ranks those positions.
    CHECK(chain.block.source_columns == std::vector<int>{1, 2});
    CHECK(chain.block.selectors[0].order.key_positions == std::vector<cudf::size_type>{0, 1});
  }

  SECTION("an unordered FIRST rides the ordered FIRST's row")
  {
    // Columns: id 0, val 1, the ordered FIRST's value and its key, the unordered FIRST's value 2.
    auto plan = generate_sirius_plan(
      *con, "SELECT id, first(val ORDER BY val), first(id) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    CHECK(chain.firsts[1].order.empty());
    CHECK(chain.block.source_columns == std::vector<int>{1, 2});
    CHECK(chain.block.selectors[0].order.key_positions == std::vector<cudf::size_type>{0});
  }

  SECTION("a GROUP BY FIRST ordered by its key is unordered")
  {
    // The optimizer drops an ORDER BY term that is a group key before it rewrites the FIRST.
    auto plan =
      generate_sirius_plan(*con, "SELECT id, first(val ORDER BY id) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    REQUIRE(merge != nullptr);
    CHECK(merge->Cast<sirius::op::sirius_physical_grouped_aggregate_merge>().partials_are_output());
    auto* hgb = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY);
    REQUIRE(hgb != nullptr);
    auto const block = sirius::op::make_carried_block_layout(
      hgb->Cast<sirius::op::sirius_physical_grouped_aggregate>().aggregate_slots);
    REQUIRE(block.selectors.size() == 1);
    CHECK(block.selectors[0].any_row());
  }

  SECTION("DISTINCT ON orders its carried column")
  {
    // `ORDER BY id, val` simplifies to `val`: a key term is constant within its group.
    auto const* query = GENERATE("SELECT DISTINCT ON (id) id, val FROM big_left ORDER BY val",
                                 "SELECT DISTINCT ON (id) id, val FROM big_left ORDER BY id, val");
    CAPTURE(query);
    auto plan = generate_sirius_plan(*con, query);
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    CHECK(chain.local->group_idx == std::vector<int>{0});
    REQUIRE(chain.firsts.size() == 1);
    CHECK(chain.firsts[0].input_idx == 1);
    CHECK(chain.firsts[0].order ==
          std::vector<order_key>{
            {.input_idx = 1, .column_order = ascending, .null_precedence = nulls_last_ascending}});
    // The key is the carried column itself, so the selector ranks that position.
    CHECK(chain.block.source_columns == std::vector<int>{1});
    REQUIRE(chain.block.selectors.size() == 1);
    CHECK(chain.block.selectors[0].order.key_positions == std::vector<cudf::size_type>{0});
  }

  SECTION("DISTINCT ON carries a hidden ORDER BY key as its own FIRST")
  {
    // Columns: id 0, val 1, then the hidden key val % 7 at 2. The sort above reads the key, so it
    // is a FIRST beside val and the selector ranks the two carried columns, appending nothing.
    auto plan = generate_sirius_plan(
      *con, "SELECT DISTINCT ON (id) id, val FROM big_left ORDER BY val % 7, val DESC");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    REQUIRE(chain.block.selectors.size() == 1);
    CHECK(chain.block.source_columns == std::vector<int>{1, 2});
    CHECK(chain.block.selectors[0].order.key_positions == std::vector<cudf::size_type>{1, 0});
    CHECK(chain.block.selectors[0].order.column_order ==
          std::vector<cudf::order>{ascending, descending});
  }

  SECTION("FIRSTs under different ORDER BYs get one selector each")
  {
    // Columns: id 0, val 1, the first value and the shared key, the second value 2. The first
    // selector ranks its own value, and the second gathers its own copy of the key.
    auto plan = generate_sirius_plan(
      *con,
      "SELECT id, first(val ORDER BY val), first(id ORDER BY val DESC) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    CHECK(chain.block.source_columns == std::vector<int>{1, 2, 1});
    REQUIRE(chain.block.selectors.size() == 2);
    CHECK(chain.block.selectors[0].positions == std::vector<cudf::size_type>{0});
    CHECK(chain.block.selectors[0].order.key_positions == std::vector<cudf::size_type>{0});
    CHECK(chain.block.selectors[1].positions == std::vector<cudf::size_type>{1, 2});
    CHECK(chain.block.selectors[1].order.key_positions == std::vector<cudf::size_type>{2});
  }

  SECTION("a FIRST and a LAST over one ORDER BY get one selector each")
  {
    auto plan = generate_sirius_plan(
      *con, "SELECT id, first(val ORDER BY val), last(val ORDER BY val) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    CHECK(chain.firsts[0].order != chain.firsts[1].order);
    CHECK(chain.block.selectors.size() == 2);
  }

  SECTION("an unordered FIRST before an ordered one still rides its row")
  {
    // Columns: id 0, the unordered value 1, val 2, the ordered value and its key.
    auto plan = generate_sirius_plan(
      *con, "SELECT id, first(id), first(val ORDER BY val) FROM big_left GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    CHECK(chain.block.source_columns == std::vector<int>{1, 2});
    REQUIRE(chain.block.selectors.size() == 1);
    CHECK(chain.block.selectors[0].positions == std::vector<cudf::size_type>{0, 1});
  }

  SECTION("FIRSTs sharing an ORDER BY and a FILTER share one mask and one selector")
  {
    auto plan = generate_sirius_plan(*con,
                                     "SELECT id, first(val ORDER BY val) FILTER (WHERE val > 3), "
                                     "first(id ORDER BY val) FILTER (WHERE val > 3) FROM big_left "
                                     "GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 2);
    REQUIRE(chain.firsts[0].eligibility.has_value());
    CHECK(chain.firsts[0].eligibility == chain.firsts[1].eligibility);
    REQUIRE(chain.block.selectors.size() == 1);
    CHECK(chain.block.selectors[0].eligibility_position.has_value());
    // The two values and the mask. The key is the first value.
    CHECK(chain.block.source_columns.size() == 3);
  }

  SECTION("an unordered FIRST with a FILTER does not ride a selector without one")
  {
    auto plan = generate_sirius_plan(
      *con,
      "SELECT id, first(val ORDER BY val), first(id) FILTER (WHERE val > 3) FROM big_left "
      "GROUP BY id");
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.block.selectors.size() == 2);
    CHECK_FALSE(chain.block.selectors[0].eligibility_position.has_value());
    CHECK(chain.block.selectors[1].eligibility_position.has_value());
    CHECK(chain.block.selectors[1].order.empty());
  }

  SECTION("each arg_min and arg_max spelling is a FIRST under t with t non-NULL")
  {
    // Columns: g 0, the value 1, t 2, the mask 3.
    auto const [name, reverse] = GENERATE(table<std::string, bool>({{"arg_min", false},
                                                                    {"argmin", false},
                                                                    {"min_by", false},
                                                                    {"arg_max", true},
                                                                    {"argmax", true},
                                                                    {"max_by", true},
                                                                    {"arg_min_null", false},
                                                                    {"arg_max_null", true}}));
    auto const query = "SELECT id % 2 AS g, " + name + "(val, id) FROM big_left GROUP BY id % 2";
    INFO(query);
    auto plan = generate_sirius_plan(*con, query);
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 1);
    // ASC NULLS LAST, reversed to DESC NULLS FIRST, which cuDF spells AFTER either way.
    CHECK(chain.firsts[0].order ==
          std::vector<order_key>{{.input_idx       = 2,
                                  .column_order    = reverse ? descending : ascending,
                                  .null_precedence = cudf::null_order::AFTER}});
    CHECK(chain.firsts[0].eligibility == std::optional<cudf::size_type>{3});
  }

  SECTION("mode is a count, then a FIRST under the count descending")
  {
    // DuckDB plans mode(val) as count_star() per (g, val), then arg_max(val, count).
    auto plan =
      generate_sirius_plan(*con, "SELECT id % 2 AS g, mode(val) FROM big_left GROUP BY id % 2");
    INFO(tree_to_string(plan.get()));
    CHECK(collect(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY).size() == 2);
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 1);
    REQUIRE(chain.firsts[0].order.size() == 1);
    CHECK(chain.firsts[0].order[0].column_order == descending);
    CHECK(chain.firsts[0].eligibility.has_value());
  }

  SECTION("an arg_min_null with its own ORDER BY breaks ties on it, unreversed")
  {
    // Columns: g 0, val 1, both the value and the sort key's term, the own key id 2.
    auto const [name, t_order] = GENERATE(table<std::string, cudf::order>(
      {{"arg_min_null", cudf::order::ASCENDING}, {"arg_max_null", cudf::order::DESCENDING}}));
    auto const query           = "SELECT id % 2 AS g, " + name +
                       "(val, create_sort_key(val, 'ASC NULLS LAST') ORDER BY id) FROM big_left "
                       "GROUP BY id % 2";
    INFO(query);
    auto plan = generate_sirius_plan(*con, query);
    INFO(tree_to_string(plan.get()));
    auto const chain = require_ordered_chain(plan.get());
    REQUIRE(chain.firsts.size() == 1);
    CHECK(chain.firsts[0].order ==
          std::vector<order_key>{
            {.input_idx = 1, .column_order = t_order, .null_precedence = cudf::null_order::AFTER},
            {.input_idx = 2, .column_order = ascending, .null_precedence = nulls_last_ascending}});
    CHECK_FALSE(chain.firsts[0].eligibility.has_value());
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - an unordered any_value is an eligible FIRST with no order",
                 "[plan_tree_shape][isolated_context][row_selector]")
{
  // Two MINs would take each value from its own row. The mask is val IS NOT NULL AND val > 3.
  auto plan = generate_sirius_plan(
    *con,
    "SELECT id % 2 AS g, any_value(val) FILTER (WHERE val > 3) FROM big_left GROUP BY id % 2");
  INFO(tree_to_string(plan.get()));
  auto* hgb = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY);
  REQUIRE(hgb != nullptr);
  auto const& local = hgb->Cast<sirius::op::sirius_physical_grouped_aggregate>();
  CHECK(local.cudf_aggregates.empty());
  auto const block = sirius::op::make_carried_block_layout(local.aggregate_slots);
  REQUIRE(block.selectors.size() == 1);
  CHECK(block.selectors[0].order.empty());
  CHECK(block.selectors[0].eligibility_position.has_value());
}

TEST_CASE_METHOD(
  plan_tree_shape_fixture,
  "plan tree shape - a collated unordered any_value is an eligible FIRST with no order",
  "[plan_tree_shape][isolated_context][row_selector]")
{
  // The collation changes nothing: any_value never compares its input.
  auto plan =
    generate_sirius_plan(*con, "SELECT pk, any_value(pname COLLATE NOCASE) FROM parts GROUP BY pk");
  INFO(tree_to_string(plan.get()));
  auto* hgb = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_GROUP_BY);
  REQUIRE(hgb != nullptr);
  auto const& local = hgb->Cast<sirius::op::sirius_physical_grouped_aggregate>();
  CHECK(local.cudf_aggregates.empty());
  auto const block = sirius::op::make_carried_block_layout(local.aggregate_slots);
  REQUIRE(block.selectors.size() == 1);
  CHECK(block.selectors[0].order.empty());
  CHECK(block.selectors[0].eligibility_position.has_value());
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - order-by and top-n wrap to their merge chains",
                 "[plan_tree_shape][isolated_context]")
{
  SECTION(
    "order-by becomes MERGE_SORT -> SORT_PARTITION -> SORT_SAMPLE -> SORT_KEY_SAMPLE -> "
    "ORDER_BY")
  {
    auto plan = generate_sirius_plan(*con, "SELECT * FROM big_left ORDER BY val");
    INFO(tree_to_string(plan.get()));

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_SORT);
    REQUIRE(merge != nullptr);
    REQUIRE(merge->children.size() == 1);
    auto* sort_partition = merge->children[0].get();
    REQUIRE(sort_partition->type == SiriusPhysicalOperatorType::SORT_PARTITION);
    REQUIRE(sort_partition->children.size() == 1);
    auto* sort_sample = sort_partition->children[0].get();
    REQUIRE(sort_sample->type == SiriusPhysicalOperatorType::SORT_SAMPLE);
    CHECK(sort_sample->Cast<sirius::op::sirius_physical_sort_sample>().split_equal_keys() ==
          sirius::op::split_equal_keys::yes);
    REQUIRE(sort_sample->children.size() == 1);
    auto* key_sample = sort_sample->children[0].get();
    REQUIRE(key_sample->type == SiriusPhysicalOperatorType::SORT_KEY_SAMPLE);
    REQUIRE(key_sample->children.size() == 1);
    REQUIRE(key_sample->children[0]->type == SiriusPhysicalOperatorType::ORDER_BY);
    // The key rows are kept where the sample operator reads them.
    CHECK(key_sample->Cast<sirius::op::sirius_physical_sort_key_sample>().key_sample() ==
          sort_sample->Cast<sirius::op::sirius_physical_sort_sample>().key_sample());
    // SORT_KEY_SAMPLE ends the sorting pipeline and ORDER_BY runs inside it.
    CHECK(key_sample->is_sink());
    CHECK(key_sample->is_source());
    CHECK_FALSE(key_sample->children[0]->is_sink());
    CHECK_FALSE(key_sample->children[0]->is_source());
  }

  SECTION("top-n becomes MERGE_TOP_N -> TOP_N")
  {
    auto plan = generate_sirius_plan(*con, "SELECT * FROM big_left ORDER BY val LIMIT 3");
    INFO(tree_to_string(plan.get()));

    auto* merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_TOP_N);
    REQUIRE(merge != nullptr);
    REQUIRE(merge->children.size() == 1);
    CHECK(merge->children[0]->type == SiriusPhysicalOperatorType::TOP_N);
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - join input partitions get their ingress barrier at planning",
                 "[plan_tree_shape][isolated_context]")
{
  using sirius::op::MemoryBarrierType;
  auto const barriers = [](sirius_physical_operator* join) {
    auto& probe = join->children[0]->children[0]->Cast<sirius::op::sirius_physical_partition>();
    auto& build = join->children[1]->children[0]->Cast<sirius::op::sirius_physical_partition>();
    return std::make_pair(probe.input_barrier(), build.input_barrier());
  };
  const std::vector<OptimizerType> keep_shape{OptimizerType::JOIN_ORDER,
                                              OptimizerType::BUILD_SIDE_PROBE_SIDE};

  SECTION("INNER join: the probe streams and the build arrives whole")
  {
    auto plan =
      generate_sirius_plan(*con, "SELECT * FROM big_left l JOIN small_right r ON l.id = r.rid");
    INFO(tree_to_string(plan.get()));
    auto* join = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(join != nullptr);
    REQUIRE(join->Cast<sirius::op::sirius_physical_hash_join>().join_type == JoinType::INNER);
    auto const [probe, build] = barriers(join);
    CHECK(probe == MemoryBarrierType::PARTIAL);
    CHECK(build == MemoryBarrierType::FULL);
  }

  SECTION("RIGHT join on equalities: the probe streams and the build arrives whole")
  {
    // stream_right_joins is on by default: the build side sizes the partitions.
    auto plan = generate_sirius_plan(
      *con, "SELECT * FROM big_left l RIGHT JOIN small_right r ON l.id = r.rid", keep_shape);
    INFO(tree_to_string(plan.get()));
    auto* join = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(join != nullptr);
    REQUIRE(join->Cast<sirius::op::sirius_physical_hash_join>().is_right_family());
    auto const [probe, build] = barriers(join);
    CHECK(probe == MemoryBarrierType::PARTIAL);
    CHECK(build == MemoryBarrierType::FULL);
  }

  SECTION("RIGHT join whose probe carries a LIST column does not stream")
  {
    // Its emit task could have to make the probe's NULL columns before any probe batch arrives,
    // from types that do not hold a LIST column's element type.
    scoped_file_removal const parquet{_db_path.path() + ".nested_left.parquet"};
    REQUIRE_FALSE(con
                    ->Query("COPY (SELECT id, [id] AS tags FROM big_left) TO '" + parquet.path +
                            "' (FORMAT parquet)")
                    ->HasError());
    auto plan = generate_sirius_plan(*con,
                                     "SELECT * FROM read_parquet('" + parquet.path +
                                       "') l RIGHT JOIN small_right r ON l.id = r.rid",
                                     keep_shape);
    INFO(tree_to_string(plan.get()));
    auto* join = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(join != nullptr);
    auto const& hash_join = join->Cast<sirius::op::sirius_physical_hash_join>();
    REQUIRE(hash_join.is_right_family());
    CHECK_FALSE(hash_join.right_may_stream());
  }

  SECTION(
    "RIGHT join on equalities with stream_right_joins off: the probe drives partition sizing "
    "and arrives whole")
  {
    sirius::test::scoped_sirius_setting const probe_driven(*con, "stream_right_joins", false);
    auto plan = generate_sirius_plan(
      *con, "SELECT * FROM big_left l RIGHT JOIN small_right r ON l.id = r.rid", keep_shape);
    INFO(tree_to_string(plan.get()));
    auto* join = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(join != nullptr);
    auto const& hash_join = join->Cast<sirius::op::sirius_physical_hash_join>();
    REQUIRE(hash_join.is_right_family());
    CHECK_FALSE(hash_join.right_may_stream());
    auto const [probe, build] = barriers(join);
    CHECK(probe == MemoryBarrierType::FULL);
    CHECK(build == MemoryBarrierType::FULL);
  }

  SECTION(
    "RIGHT join with a non-equality condition: the probe drives partition sizing and "
    "arrives whole")
  {
    auto plan = generate_sirius_plan(
      *con,
      "SELECT * FROM big_left l RIGHT JOIN small_right r ON l.id = r.rid AND l.val < r.other",
      keep_shape);
    INFO(tree_to_string(plan.get()));
    auto* join = find_first(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
    REQUIRE(join != nullptr);
    auto const& hash_join = join->Cast<sirius::op::sirius_physical_hash_join>();
    REQUIRE(hash_join.is_right_family());
    REQUIRE(hash_join.is_mixed_join());
    auto const [probe, build] = barriers(join);
    CHECK(probe == MemoryBarrierType::FULL);
    CHECK(build == MemoryBarrierType::FULL);
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - set_parent_ops links every operator",
                 "[plan_tree_shape][isolated_context]")
{
  const std::string queries[] = {
    "SELECT * FROM big_left l JOIN small_right r ON l.id = r.rid",
    "SELECT val, count(*) FROM big_left GROUP BY val ORDER BY val",
  };

  for (const auto& query : queries) {
    DYNAMIC_SECTION("query: " << query)
    {
      auto plan = generate_sirius_plan(*con, query);
      INFO(tree_to_string(plan.get()));

      // Root has no parent; every other operator's parent is its tree position.
      require_parent_links(plan.get(), /*expected_parent=*/nullptr);

      // The sink contract PARTITION's build_pipelines relies on: its tree child terminates
      // the deeper meta-pipeline as sink.
      for (auto* partition : collect(plan.get(), SiriusPhysicalOperatorType::PARTITION)) {
        REQUIRE(partition->children.size() == 1);
        CHECK(partition->children[0]->is_sink());
      }
    }
  }
}

TEST_CASE("set_parent_ops accepts a GPU scan without an ingestible",
          "[plan_tree_shape][set_parent_ops]")
{
  duckdb::vector<sirius::logical_type> types;
  sirius::op::scan::sirius_gpu_scan_operator scan(
    std::move(types), /*estimated_cardinality=*/0, /*ingestible=*/nullptr, /*contract_id=*/1);

  CHECK_NOTHROW(
    sirius::planner::sirius_physical_plan_generator::set_parent_ops(scan, /*parent=*/nullptr));
  CHECK(scan.get_parent_op() == nullptr);
}

TEST_CASE("require_planned_schema accepts only the declared type", "[plan_tree_shape]")
{
  using generator    = sirius::planner::sirius_physical_plan_generator;
  auto const bigint  = sirius::from_duckdb(LogicalType::BIGINT);
  auto const hugeint = sirius::from_duckdb(LogicalType::HUGEINT);
  auto const integer = sirius::from_duckdb(LogicalType::INTEGER);
  auto require       = [](sirius::logical_type const& planned, LogicalType const& declared) {
    generator::require_planned_schema(std::span{&planned, 1}, {declared}, "probe");
  };
  CHECK_NOTHROW(require(hugeint, LogicalType::HUGEINT));
  CHECK_THROWS_AS(require(bigint, LogicalType::HUGEINT), sirius::not_implemented_exception);
  CHECK_NOTHROW(require(bigint, LogicalType::BIGINT));
  CHECK_THROWS_WITH(require(hugeint, LogicalType::BIGINT),
                    Catch::Matchers::ContainsSubstring("probe: the planned input has"));
  CHECK_THROWS_AS(require(integer, LogicalType::BIGINT), sirius::not_implemented_exception);
  CHECK_THROWS_WITH(generator::require_planned_schema(std::span{&bigint, 1}, {}, "probe"),
                    Catch::Matchers::ContainsSubstring("has 1 column but the node declares 0"));
}

//===----------------------------------------------------------------------===//
// Wrap-time physical-sidecar copies (compressed materialization)
//===----------------------------------------------------------------------===//
// These cases drive `insert_gpu_pipeline_operators` over hand-built sirius trees whose leaves
// are PROJECTION operators with manually installed sidecars (a TABLE_SCAN leaf would make
// wrap_table_scan_source throw on the unknown scan function) and assert the wrap-time sidecar
// copies: join children onto CONCAT and PARTITION, HASH_GROUP_BY onto PARTITION and
// GROUPED_AGGREGATE_MERGE.

namespace {

constexpr cudf::data_type kInt8{cudf::type_id::INT8};
constexpr cudf::data_type kInt32{cudf::type_id::INT32};
constexpr cudf::data_type kInt64{cudf::type_id::INT64};

sirius::logical_type wrap_integer_type()
{
  return sirius::logical_type::make(sirius::type_id::INTEGER);
}

duckdb::vector<sirius::logical_type> wrap_integer_types(std::size_t count)
{
  duckdb::vector<sirius::logical_type> types;
  for (std::size_t i = 0; i < count; i++) {
    types.push_back(wrap_integer_type());
  }
  return types;
}

std::unique_ptr<sirius::ast::node> wrap_reference(uint32_t column_index)
{
  return std::make_unique<sirius::ast::node>(
    sirius::ast::reference{column_index, wrap_integer_type()});
}

// A childless pure-reference PROJECTION leaf over @p column_count INTEGER columns, carrying
// @p physical as its sidecar (empty for native).
duckdb::unique_ptr<sirius_physical_operator> make_projection_leaf(
  std::size_t column_count, std::vector<cudf::data_type> physical = {})
{
  duckdb::vector<std::unique_ptr<sirius::ast::node>> select_list;
  for (std::size_t i = 0; i < column_count; i++) {
    select_list.push_back(wrap_reference(static_cast<uint32_t>(i)));
  }
  auto projection = duckdb::make_uniq<sirius::op::sirius_physical_projection>(
    wrap_integer_types(column_count), std::move(select_list), /*estimated_cardinality=*/1);
  projection->set_physical_types(std::move(physical));
  return projection;
}

// An INNER hash join on column 0 of both sides with a 4-column INTEGER output.
duckdb::unique_ptr<sirius_physical_operator> make_wrap_hash_join(
  duckdb::unique_ptr<sirius_physical_operator> left,
  duckdb::unique_ptr<sirius_physical_operator> right,
  duckdb::JoinType join_type = duckdb::JoinType::INNER)
{
  duckdb::LogicalDummyScan stub(duckdb::TableIndex(0));
  stub.types = {duckdb::LogicalType::INTEGER,
                duckdb::LogicalType::INTEGER,
                duckdb::LogicalType::INTEGER,
                duckdb::LogicalType::INTEGER};
  duckdb::vector<sirius::join_condition> conditions;
  sirius::join_condition condition;
  condition.left  = wrap_reference(0);
  condition.right = wrap_reference(0);
  conditions.push_back(std::move(condition));
  return duckdb::make_uniq<sirius::op::sirius_physical_hash_join>(
    stub,
    std::move(left),
    std::move(right),
    std::move(conditions),
    join_type,
    /*left_projection_map=*/duckdb::vector<std::size_t>{},
    /*right_projection_map=*/duckdb::vector<std::size_t>{},
    /*delim_types=*/duckdb::vector<sirius::logical_type>{},
    /*estimated_cardinality=*/1);
}

// A HASH_GROUP_BY grouping on column 0 with SUM(column 1): output [INTEGER key, BIGINT sum].
duckdb::unique_ptr<sirius::op::sirius_physical_grouped_aggregate> make_wrap_grouped_aggregate(
  duckdb::unique_ptr<sirius_physical_operator> child)
{
  duckdb::vector<sirius::logical_type> output_types;
  output_types.push_back(wrap_integer_type());
  output_types.push_back(sirius::logical_type::make(sirius::type_id::BIGINT));
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups;
  groups.push_back(wrap_reference(0));
  std::vector<std::unique_ptr<sirius::ast::node>> sum_arguments;
  sum_arguments.push_back(wrap_reference(1));
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions;
  expressions.push_back(std::make_unique<sirius::ast::node>(
    sirius::ast::aggregate{sirius::aggregate_id::sum,
                           std::move(sum_arguments),
                           sirius::logical_type::make(sirius::type_id::BIGINT),
                           /*distinct=*/false,
                           /*order=*/{}}));
  auto aggregate =
    duckdb::make_uniq<sirius::op::sirius_physical_grouped_aggregate>(std::move(output_types),
                                                                     std::move(expressions),
                                                                     std::move(groups),
                                                                     /*estimated_cardinality=*/1);
  aggregate->children.push_back(std::move(child));
  return aggregate;
}

// Assert `op` is the CONCAT -> PARTITION join-child wrap and both wrappers carry @p expected
// (empty = sidecar-free). Returns the original wrapped child.
sirius_physical_operator* require_wrap_sidecars(sirius_physical_operator* op,
                                                std::vector<cudf::data_type> const& expected)
{
  REQUIRE(op != nullptr);
  REQUIRE(op->type == SiriusPhysicalOperatorType::CONCAT);
  CHECK(op->get_physical_types() == expected);
  REQUIRE(op->children.size() == 1);
  auto* partition = op->children[0].get();
  REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
  CHECK(partition->get_physical_types() == expected);
  REQUIRE(partition->children.size() == 1);
  return partition->children[0].get();
}

}  // namespace

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - join-child wrap copies the physical sidecar onto CONCAT and "
                 "PARTITION",
                 "[plan_tree_shape][compressed_schema]")
{
  sirius::planner::sirius_physical_plan_generator gen(*con->context);

  SECTION("narrow children stamp both wrappers on both sides")
  {
    std::vector<cudf::data_type> const probe_sidecar{kInt32, kInt8};
    std::vector<cudf::data_type> const build_sidecar{kInt32, kInt8};
    auto plan = make_wrap_hash_join(make_projection_leaf(2, probe_sidecar),
                                    make_projection_leaf(2, build_sidecar));

    gen.insert_gpu_pipeline_operators(plan);

    REQUIRE(plan->type == SiriusPhysicalOperatorType::HASH_JOIN);
    auto* probe_child = require_wrap_sidecars(plan->children[0].get(), probe_sidecar);
    CHECK(probe_child->type == SiriusPhysicalOperatorType::PROJECTION);
    CHECK(probe_child->get_physical_types() == probe_sidecar);
    auto* build_child = require_wrap_sidecars(plan->children[1].get(), build_sidecar);
    CHECK(build_child->type == SiriusPhysicalOperatorType::PROJECTION);
    CHECK(build_child->get_physical_types() == build_sidecar);
  }

  SECTION("a native child leaves the wrappers sidecar-free")
  {
    auto plan = make_wrap_hash_join(make_projection_leaf(2), make_projection_leaf(2));

    gen.insert_gpu_pipeline_operators(plan);

    require_wrap_sidecars(plan->children[0].get(), {});
    require_wrap_sidecars(plan->children[1].get(), {});
  }
}

// A join that records matches (LEFT, ANTI, RIGHT, FULL OUTER, and a RIGHT ANTI that keeps no build)
// takes both sides of a partition in batches. Every other join still gets the side its rows are
// decided against as one batch.
TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - hash-join wrap folds a side only for a join that records no "
                 "matches",
                 "[plan_tree_shape]")
{
  struct expectation {
    duckdb::JoinType join_type;
    bool kept_build;
    bool fold_build;
    bool fold_probe;
  };
  for (auto const& e : {expectation{duckdb::JoinType::INNER, false, false, false},
                        expectation{duckdb::JoinType::LEFT, false, false, false},
                        expectation{duckdb::JoinType::ANTI, false, false, false},
                        expectation{duckdb::JoinType::RIGHT, false, false, false},
                        expectation{duckdb::JoinType::OUTER, false, false, false},
                        expectation{duckdb::JoinType::RIGHT_ANTI, false, false, false},
                        expectation{duckdb::JoinType::RIGHT_ANTI, true, true, false},
                        expectation{duckdb::JoinType::SEMI, false, true, false},
                        expectation{duckdb::JoinType::SINGLE, false, true, false},
                        expectation{duckdb::JoinType::RIGHT_SEMI, false, false, true},
                        expectation{duckdb::JoinType::RIGHT_SEMI, true, true, false}}) {
    DYNAMIC_SECTION(duckdb::JoinTypeToString(e.join_type)
                    << (e.kept_build ? " that keeps its build" : ""))
    {
      sirius::planner::sirius_physical_plan_generator gen(*con->context);
      auto plan =
        make_wrap_hash_join(make_projection_leaf(2), make_projection_leaf(2), e.join_type);
      plan->Cast<sirius::op::sirius_physical_hash_join>().set_kept_build_streaming(e.kept_build);

      gen.insert_gpu_pipeline_operators(plan);

      REQUIRE(plan->type == SiriusPhysicalOperatorType::HASH_JOIN);
      require_wrap_sidecars(plan->children[0].get(), {});
      require_wrap_sidecars(plan->children[1].get(), {});
      CHECK(plan->children[0]->Cast<sirius::op::sirius_physical_concat>().concat_all() ==
            e.fold_probe);
      CHECK(plan->children[1]->Cast<sirius::op::sirius_physical_concat>().concat_all() ==
            e.fold_build);
    }
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - aggregate wrap copies the group-key sidecar",
                 "[plan_tree_shape][compressed_schema]")
{
  sirius::planner::sirius_physical_plan_generator gen(*con->context);

  SECTION("a group-key sidecar lands on PARTITION and GROUPED_AGGREGATE_MERGE")
  {
    std::vector<cudf::data_type> const aggregate_sidecar{kInt8, kInt64};
    duckdb::unique_ptr<sirius_physical_operator> plan =
      make_wrap_grouped_aggregate(make_projection_leaf(2, {kInt8, kInt32}));
    plan->set_physical_types(aggregate_sidecar);

    gen.insert_gpu_pipeline_operators(plan);

    REQUIRE(plan->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    CHECK(plan->get_physical_types() == aggregate_sidecar);
    REQUIRE(plan->children.size() == 1);
    auto* partition = plan->children[0].get();
    REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
    CHECK(partition->get_physical_types() == aggregate_sidecar);
    REQUIRE(partition->children.size() == 1);
    CHECK(partition->children[0]->type == SiriusPhysicalOperatorType::HASH_GROUP_BY);
    CHECK(partition->children[0]->get_physical_types() == aggregate_sidecar);
  }

  SECTION("a sidecar-free aggregate leaves both wrappers sidecar-free")
  {
    duckdb::unique_ptr<sirius_physical_operator> plan =
      make_wrap_grouped_aggregate(make_projection_leaf(2));

    gen.insert_gpu_pipeline_operators(plan);

    REQUIRE(plan->type == SiriusPhysicalOperatorType::MERGE_GROUP_BY);
    CHECK(!plan->has_physical_overrides());
    auto* partition = plan->children[0].get();
    REQUIRE(partition->type == SiriusPhysicalOperatorType::PARTITION);
    CHECK(!partition->has_physical_overrides());
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - nested-loop-join wrappers stay sidecar-free",
                 "[plan_tree_shape][compressed_schema]")
{
  // NLJ is a propagation native boundary: its children arrive fully restored, so the wrap has
  // nothing to copy.
  sirius::planner::sirius_physical_plan_generator gen(*con->context);

  duckdb::LogicalDummyScan stub(duckdb::TableIndex(0));
  stub.types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER};
  duckdb::unique_ptr<sirius_physical_operator> plan =
    duckdb::make_uniq<sirius::op::sirius_physical_nested_loop_join>(
      stub,
      make_projection_leaf(1),
      make_projection_leaf(1),
      duckdb::vector<sirius::join_condition>{},
      duckdb::JoinType::INNER,
      /*estimated_cardinality=*/1);

  gen.insert_gpu_pipeline_operators(plan);

  REQUIRE(plan->type == SiriusPhysicalOperatorType::NESTED_LOOP_JOIN);
  require_wrap_sidecars(plan->children[0].get(), {});
  require_wrap_sidecars(plan->children[1].get(), {});
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - nested-loop-join wrap folds the side rows are decided against",
                 "[plan_tree_shape]")
{
  struct expectation {
    duckdb::JoinType join_type;
    bool fold_build;
    bool fold_probe;
  };
  for (auto const& e : {expectation{duckdb::JoinType::INNER, false, false},
                        expectation{duckdb::JoinType::LEFT, true, false},
                        expectation{duckdb::JoinType::SEMI, true, false},
                        expectation{duckdb::JoinType::ANTI, true, false},
                        expectation{duckdb::JoinType::MARK, true, false},
                        expectation{duckdb::JoinType::RIGHT, false, true},
                        expectation{duckdb::JoinType::OUTER, true, true}}) {
    DYNAMIC_SECTION(duckdb::JoinTypeToString(e.join_type))
    {
      sirius::planner::sirius_physical_plan_generator gen(*con->context);

      duckdb::LogicalDummyScan stub(duckdb::TableIndex(0));
      stub.types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER};
      duckdb::unique_ptr<sirius_physical_operator> plan =
        duckdb::make_uniq<sirius::op::sirius_physical_nested_loop_join>(
          stub,
          make_projection_leaf(1),
          make_projection_leaf(1),
          duckdb::vector<sirius::join_condition>{},
          e.join_type,
          /*estimated_cardinality=*/1);

      gen.insert_gpu_pipeline_operators(plan);

      REQUIRE(plan->type == SiriusPhysicalOperatorType::NESTED_LOOP_JOIN);
      require_join_child_wrap(plan->children[0].get(), plan.get(), /*is_build=*/false);
      require_join_child_wrap(plan->children[1].get(), plan.get(), /*is_build=*/true);
      CHECK(plan->children[0]->Cast<sirius::op::sirius_physical_concat>().concat_all() ==
            e.fold_probe);
      CHECK(plan->children[1]->Cast<sirius::op::sirius_physical_concat>().concat_all() ==
            e.fold_build);
      CHECK(plan->input_barrier_for(*plan->children[0]) == sirius::op::MemoryBarrierType::PARTIAL);
      CHECK(plan->input_barrier_for(*plan->children[1]) == sirius::op::MemoryBarrierType::PARTIAL);
    }
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan generation rejects an untranslatable pushed-down table filter",
                 "[plan_tree_shape][table_filter][isolated_context]")
{
  auto begin = con->Query("BEGIN TRANSACTION");
  REQUIRE(begin);
  REQUIRE_FALSE(begin->HasError());
  auto logical = con->ExtractPlan("SELECT id FROM big_left");
  REQUIRE(logical);
  auto* scan = logical.get();
  while (scan->type != duckdb::LogicalOperatorType::LOGICAL_GET) {
    REQUIRE(scan->children.size() == 1);
    scan = scan->children.front().get();
  }
  auto& get = scan->Cast<duckdb::LogicalGet>();
  REQUIRE(get.function.GetName() == "seq_scan");
  get.table_filters.SetFilterByColumnIndex(
    duckdb::ProjectionIndex(0),
    duckdb::make_uniq<duckdb::ExpressionFilter>(untranslatable_table_filter_expression()));

  sirius::planner::sirius_physical_plan_generator generator(*con->context);
  CHECK_THROWS_WITH(
    generator.create_plan(std::move(logical)),
    Catch::Matchers::ContainsSubstring("Unsupported filter predicate on column 'id'"));
  auto rollback = con->Query("ROLLBACK");
  REQUIRE(rollback);
  REQUIRE_FALSE(rollback->HasError());
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - admission scan walk agrees on a plain join",
                 "[plan_tree_shape][gpu_admission][isolated_context]")
{
  // GPU admission sizes a query from its scans' estimated_cardinality. Cross-check
  // planner::collect_gpu_scans against this suite's independently written for_each_operator:
  // the two descend the tree separately and must agree. Guards against a descent that
  // double-counts.
  auto plan =
    generate_sirius_plan(*con, "SELECT b.val FROM big_left b, small_right s WHERE b.id = s.rid");
  INFO(tree_to_string(plan.get()));

  auto const expected = collect(plan.get(), SiriusPhysicalOperatorType::GPU_SCAN);
  REQUIRE(expected.size() == 2);

  std::vector<const sirius_physical_operator*> found;
  sirius::planner::collect_gpu_scans(*plan, found);
  CHECK(found.size() == expected.size());
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - UNION arm sinks declare the union's schema, not the arm's",
                 "[plan_tree_shape][union][union_all][isolated_context]")
{
  // CTE results and UNION arm sinks use the consumer schema, even when materialization
  // stores a different number of columns.
  auto require_sinks_match_union = [&](const std::string& query) {
    auto plan = generate_sirius_plan(*con, query);
    INFO(tree_to_string(plan.get()));

    auto* union_op = find_first(plan.get(), SiriusPhysicalOperatorType::UNION);
    REQUIRE(union_op != nullptr);
    REQUIRE(union_op->children.size() == 2);

    auto* cte = find_first(plan.get(), SiriusPhysicalOperatorType::CTE);
    REQUIRE(cte != nullptr);
    REQUIRE(cte->children.size() == 2);
    REQUIRE(cte->children[0]->types.size() != union_op->types.size());
    CHECK(cte->types == cte->children[1]->types);
    CHECK(cte->types == union_op->types);
    CHECK_FALSE(cte->declared_output_schema_is_runtime_schema());

    for (auto& child : union_op->children) {
      REQUIRE(child->type == SiriusPhysicalOperatorType::PASSTHROUGH_SINK);
      CHECK(child->types == union_op->types);
    }
  };

  // Definition wider than the arity: the self-join on `other` keeps it from being pruned to `rid`.
  require_sinks_match_union(
    "SELECT id FROM big_left UNION ALL "
    "(WITH m AS MATERIALIZED (SELECT rid, other FROM small_right) "
    " SELECT m1.rid FROM m m1 JOIN m m2 ON m1.other = m2.other)");

  // Definition narrower: the body widens with a computed column the materialization never held.
  require_sinks_match_union(
    "SELECT id, id * 2 FROM big_left UNION ALL "
    "(WITH m AS MATERIALIZED (SELECT rid FROM small_right) SELECT rid, rid * 2 FROM m)");

  // The CTE as arm 0, so `op.types` is routed through the CTE's own body resolution.
  require_sinks_match_union(
    "(WITH m AS MATERIALIZED (SELECT rid FROM small_right) SELECT rid, rid * 2 FROM m) "
    "UNION ALL SELECT id, id * 2 FROM big_left");
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - distinct UNION deduplicates directly over the native UNION",
                 "[plan_tree_shape][union][isolated_context]")
{
  auto plan =
    generate_sirius_plan(*con, "SELECT id FROM big_left UNION SELECT rid FROM small_right");
  INFO(tree_to_string(plan.get()));

  auto* aggregate = require_distinct_wrap_chain(plan.get());
  CHECK(aggregate->group_idx == std::vector<int>{0});
  // DuckDB v2 plans an identity projection between the DISTINCT and the union, but
  // create_plan(LogicalProjection&) elides it, so nothing sits between the dedup and the union.
  REQUIRE(aggregate->children.size() == 1);
  auto* union_op = aggregate->children[0].get();
  REQUIRE(union_op->type == SiriusPhysicalOperatorType::UNION);
  REQUIRE(union_op->children.size() == 2);
  for (auto& arm : union_op->children) {
    CHECK(arm->type == SiriusPhysicalOperatorType::PASSTHROUGH_SINK);
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - a non-recursive WITH RECURSIVE UNION dedups over the union",
                 "[plan_tree_shape][union][isolated_context]")
{
  auto plan = generate_sirius_plan(
    *con,
    "WITH RECURSIVE c AS (SELECT id FROM big_left UNION SELECT rid FROM small_right) "
    "SELECT * FROM c");
  INFO(tree_to_string(plan.get()));

  auto* aggregate = require_distinct_wrap_chain(plan.get());
  CHECK(aggregate->group_idx == std::vector<int>{0});
  REQUIRE(aggregate->children.size() == 1);
  CHECK(aggregate->children[0]->type == SiriusPhysicalOperatorType::UNION);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - a UNION arm planning another type than the union declares is "
                 "rejected",
                 "[plan_tree_shape][union][isolated_context]")
{
  // An aggregate arm plans the union's declared HUGEINT.
  REQUIRE_NOTHROW(generate_sirius_plan(
    *con, "SELECT sum(id) FROM big_left UNION ALL SELECT sum(rid) FROM small_right"));

  // No SQL yields any other mismatch, so declare a type both INTEGER arms disagree with.
  auto begin = con->Query("BEGIN TRANSACTION");
  REQUIRE(begin);
  REQUIRE_FALSE(begin->HasError());
  auto logical = con->ExtractPlan("SELECT id FROM big_left UNION ALL SELECT rid FROM small_right");
  REQUIRE(logical);
  logical->ResolveOperatorTypes();
  ColumnBindingResolver resolver;
  resolver.VisitOperator(*logical);
  auto* set_operation = logical.get();
  while (set_operation->type != duckdb::LogicalOperatorType::LOGICAL_UNION) {
    REQUIRE(set_operation->children.size() == 1);
    set_operation = set_operation->children.front().get();
  }
  REQUIRE(set_operation->types.size() == 1);
  REQUIRE(set_operation->types[0] == duckdb::LogicalType::INTEGER);
  set_operation->types[0] = duckdb::LogicalType::DOUBLE;

  // The public entry point re-resolves types, which would undo the edit; plan the union itself.
  struct probe_generator : sirius::planner::sirius_physical_plan_generator {
    using sirius_physical_plan_generator::create_plan;
    using sirius_physical_plan_generator::sirius_physical_plan_generator;
  } generator(*con->context);
  CHECK_THROWS_WITH(generator.create_plan(set_operation->Cast<duckdb::LogicalSetOperation>()),
                    Catch::Matchers::ContainsSubstring("UNION arm 0: the planned input has") &&
                      Catch::Matchers::ContainsSubstring("for column 0 but the node declares"));
  auto rollback = con->Query("ROLLBACK");
  REQUIRE(rollback);
  REQUIRE_FALSE(rollback->HasError());
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - a correlated count(*) plans a condition-less LEFT nested loop "
                 "join and a SINGLE hash join",
                 "[plan_tree_shape][isolated_context]")
{
  // DuckDB flattens a correlated scalar count(*) into a SINGLE join over a LEFT join with no
  // conditions, the latter gluing a one-row `count(*) = 0` default onto every row.
  auto plan = generate_sirius_plan(*con,
                                   "SELECT val FROM big_left l WHERE (SELECT count(*) FROM "
                                   "small_right r WHERE r.rid = l.id AND r.other > 0) > 0");
  INFO(tree_to_string(plan.get()));

  bool found_cross_left = false;
  for (auto* op : collect(plan.get(), SiriusPhysicalOperatorType::NESTED_LOOP_JOIN)) {
    auto& nlj = op->Cast<sirius::op::sirius_physical_nested_loop_join>();
    if (nlj.conditions.empty() && nlj.join_type == duckdb::JoinType::LEFT) {
      found_cross_left = true;
    }
  }
  CHECK(found_cross_left);

  bool found_single = false;
  for (auto* op : collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN)) {
    if (op->Cast<sirius::op::sirius_physical_hash_join>().join_type == duckdb::JoinType::SINGLE) {
      found_single = true;
    }
  }
  CHECK(found_single);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - null-safe RF stops only at a NULL-generating join side",
                 "[plan_tree_shape][isolated_context][dynamic_filter][null_safe_rf]")
{
  std::string const nested_join = GENERATE("INNER", "LEFT", "RIGHT", "FULL OUTER");
  bool const key_from_left      = GENERATE(false, true);
  CAPTURE(nested_join, key_from_left);
  REQUIRE_FALSE(con->Query("CREATE TABLE rf_a(id INTEGER, k INTEGER)")->HasError());
  REQUIRE_FALSE(con->Query("INSERT INTO rf_a VALUES (1,7),(2,NULL)")->HasError());
  REQUIRE_FALSE(con->Query("CREATE TABLE rf_b(id INTEGER, k INTEGER)")->HasError());
  REQUIRE_FALSE(con->Query("INSERT INTO rf_b VALUES (1,7),(3,NULL)")->HasError());
  REQUIRE_FALSE(con->Query("CREATE TABLE rf_keys(k INTEGER, keep INTEGER)")->HasError());
  REQUIRE_FALSE(con->Query("INSERT INTO rf_keys VALUES (NULL,1),(10,1),(7,0)")->HasError());
  dynamic_filter_switch_guard switch_on(*con, true);
  auto plan =
    generate_sirius_plan(*con,
                         "SELECT p.k FROM (SELECT " + std::string(key_from_left ? "a.k" : "b.k") +
                           " AS k FROM rf_a a " + nested_join +
                           " JOIN rf_b b ON a.id=b.id) p "
                           "INNER JOIN (SELECT k FROM rf_keys WHERE keep=1) c "
                           "ON p.k IS NOT DISTINCT FROM c.k",
                         {OptimizerType::JOIN_ORDER, OptimizerType::BUILD_SIDE_PROBE_SIDE});
  INFO(tree_to_string(plan.get()));
  auto joins = collect(plan.get(), SiriusPhysicalOperatorType::HASH_JOIN);
  REQUIRE(joins.size() == 2);
  auto& producer = joins.front()->Cast<sirius::op::sirius_physical_hash_join>();
  REQUIRE(producer.conditions.size() == 1);
  REQUIRE(producer.conditions[0].comparison == sirius::comparison_type::not_distinct_from);
  auto const& keys = producer.dynamic_filter_plan().admitted_keys();
  REQUIRE(keys.size() == 1);
  CHECK(keys[0].preserve_nulls);
  auto const& targets = producer.dynamic_filter_plan().probe_targets();
  REQUIRE(targets.size() == 1);
  bool const generates_nulls = nested_join == "FULL OUTER" ||
                               (nested_join == "LEFT" && !key_from_left) ||
                               (nested_join == "RIGHT" && key_from_left);
  CHECK(targets[0].route_class == (generates_nulls ? sirius::op::dynamic_filter_route_class::direct
                                                   : sirius::op::dynamic_filter_route_class::scan));
  if (generates_nulls) {
    CHECK_FALSE(targets[0].accepts_zone_map_filters);
    auto* probe = require_join_child_wrap(producer.children[0].get(), &producer, false);
    while (probe->type == SiriusPhysicalOperatorType::PROJECTION) {
      REQUIRE(probe->children.size() == 1);
      probe = probe->children[0].get();
    }
    REQUIRE(probe->type == SiriusPhysicalOperatorType::DYNAMIC_FILTER);
    REQUIRE(probe->children.size() == 1);
    CHECK(probe->children[0]->type == SiriusPhysicalOperatorType::HASH_JOIN);
  }
  require_parent_links(plan.get(), nullptr);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "limit has a full barrier before positional claims",
                 "[plan_tree_shape][ordering][isolated_context]")
{
  auto plan = generate_sirius_plan(
    *con, "SELECT * FROM big_left ORDER BY id LIMIT 7 OFFSET 2", {duckdb::OptimizerType::TOP_N});
  auto* limit = find_first(plan.get(), SiriusPhysicalOperatorType::STREAMING_LIMIT);
  REQUIRE(limit);
  auto const& spec = limit->Cast<sirius::op::sirius_physical_streaming_limit>().spec;
  CHECK(spec.limit == 7);
  CHECK(spec.offset == 2);
  REQUIRE(limit->children.size() == 1);
  auto* boundary = limit->children[0].get();
  REQUIRE(boundary->type == SiriusPhysicalOperatorType::PASSTHROUGH_SINK);
  REQUIRE(boundary->is_sink());
  REQUIRE(limit->is_source());
  REQUIRE(limit->input_barrier_for(*boundary) == sirius::op::MemoryBarrierType::FULL);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "inline LIMIT preserves an omitted offset and explicit zero",
                 "[plan_tree_shape][ordering][isolated_context]")
{
  auto const explicit_zero = GENERATE(false, true);
  auto plan                = generate_sirius_plan(
    *con,
    explicit_zero ? "SELECT * FROM big_left LIMIT 7 OFFSET 0" : "SELECT * FROM big_left LIMIT 7");
  auto* limit = find_first(plan.get(), SiriusPhysicalOperatorType::UNORDERED_STREAMING_LIMIT);
  REQUIRE(limit);
  auto const& spec = limit->Cast<sirius::op::sirius_physical_unordered_streaming_limit>().spec;
  CHECK(spec.limit == 7);
  CHECK(spec.offset == (explicit_zero ? std::optional<std::size_t>{0} : std::nullopt));
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "proven unordered limit stays inline after child expansion",
                 "[plan_tree_shape][ordering][isolated_context]")
{
  for (auto const* sql : {"SELECT * FROM big_left LIMIT 7 OFFSET 2",
                          "SELECT id + 1 FROM big_left WHERE id % 2 = 0 LIMIT 7",
                          "SELECT id, count(*) FROM big_left GROUP BY id LIMIT 7"}) {
    auto plan = generate_sirius_plan(*con, sql);
    INFO(tree_to_string(plan.get()));
    auto* limit = find_first(plan.get(), SiriusPhysicalOperatorType::UNORDERED_STREAMING_LIMIT);
    REQUIRE(limit);
    REQUIRE(limit->children.size() == 1);
    CHECK_FALSE(limit->is_source());
    CHECK(limit->children[0]->type != SiriusPhysicalOperatorType::PASSTHROUGH_SINK);
    CHECK(limit->output_order() == sirius::OrderPreservationType::NO_ORDER);
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "limit separates a replicate task's output batches before claiming rows",
                 "[plan_tree_shape][ordering][isolated_context]")
{
  for (auto const& projection : {std::string("id"), std::string("id + 1")}) {
    auto plan = generate_sirius_plan(
      *con,
      "SELECT " + projection +
        " FROM (SELECT id FROM big_left EXCEPT ALL SELECT rid FROM small_right) t LIMIT 7");
    INFO(tree_to_string(plan.get()));
    REQUIRE(find_first(plan.get(), SiriusPhysicalOperatorType::REPLICATE));
    REQUIRE_FALSE(find_first(plan.get(), SiriusPhysicalOperatorType::UNORDERED_STREAMING_LIMIT));
    auto* limit = find_first(plan.get(), SiriusPhysicalOperatorType::STREAMING_LIMIT);
    REQUIRE(limit);
    REQUIRE(limit->children.size() == 1);
    auto* boundary = limit->children.front().get();
    REQUIRE(boundary->type == SiriusPhysicalOperatorType::PASSTHROUGH_SINK);
    CHECK(limit->input_barrier_for(*boundary) == sirius::op::MemoryBarrierType::FULL);
  }
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - a framed window reads a sort cut on its partition keys",
                 "[plan_tree_shape][isolated_context]")
{
  auto plan =
    generate_sirius_plan(*con,
                         "SELECT id, sum(val) OVER (PARTITION BY id % 3 ORDER BY val DESC "
                         "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING) FROM big_left",
                         {OptimizerType::WINDOW_SELF_JOIN});
  INFO(tree_to_string(plan.get()));

  auto* window_op = find_first(plan.get(), SiriusPhysicalOperatorType::WINDOW);
  REQUIRE(window_op != nullptr);
  auto& window = window_op->Cast<sirius::op::sirius_physical_window>();
  CHECK(window.input_exchange() == sirius::op::window_exchange::sorted_full_key);
  REQUIRE(window.partition_columns().size() == 1);
  auto const partition_slot = static_cast<duckdb::idx_t>(window.partition_columns()[0]);
  REQUIRE(window.order().columns.size() == 1);
  auto const order_slot = static_cast<duckdb::idx_t>(window.order().columns[0]);

  REQUIRE(window.children.size() == 1);
  auto* slicer = window.children[0].get();
  REQUIRE(slicer->type == SiriusPhysicalOperatorType::WINDOW_GHOST_SLICE);
  CHECK(slicer->is_sink());
  CHECK_FALSE(window.is_sink());
  CHECK(window.input_barrier_for(*slicer) == sirius::op::MemoryBarrierType::FULL);
  REQUIRE(slicer->children.size() == 1);
  auto* index_op = slicer->children[0].get();
  REQUIRE(index_op->type == SiriusPhysicalOperatorType::WINDOW_INDEX);
  CHECK(index_op->is_sink());
  CHECK(slicer->input_barrier_for(*index_op) == sirius::op::MemoryBarrierType::FULL);
  auto* merge = index_op->children[0].get();
  REQUIRE(merge->type == SiriusPhysicalOperatorType::MERGE_SORT);
  CHECK_FALSE(merge->is_sink());
  auto* partition = merge->children[0].get();
  REQUIRE(partition->type == SiriusPhysicalOperatorType::SORT_PARTITION);
  auto& sample = partition->children[0]->Cast<sirius::op::sirius_physical_sort_sample>();
  CHECK(sample.boundary_key_count() == 2);
  CHECK(sample.split_equal_keys() == sirius::op::split_equal_keys::yes);
  REQUIRE(sample.children[0]->type == SiriusPhysicalOperatorType::SORT_KEY_SAMPLE);
  auto& local_sort = sample.children[0]->children[0]->Cast<sirius::op::sirius_physical_order>();
  REQUIRE(local_sort.orders.size() == 2);
  auto slot_of = [](duckdb::BoundOrderByNode const& node) {
    return node.expression->Cast<duckdb::BoundReferenceExpression>().Index();
  };
  CHECK(slot_of(local_sort.orders[0]) == partition_slot);
  CHECK(local_sort.orders[0].type == duckdb::OrderType::ASCENDING);
  CHECK(local_sort.orders[0].null_order == duckdb::OrderByNullType::NULLS_FIRST);
  CHECK(slot_of(local_sort.orders[1]) == order_slot);
  CHECK(local_sort.orders[1].type == duckdb::OrderType::DESCENDING);
  CHECK(local_sort.orders[1].null_order == duckdb::OrderByNullType::NULLS_LAST);
  CHECK(local_sort.children[0]->type == SiriusPhysicalOperatorType::PROJECTION);
}

TEST_CASE_METHOD(plan_tree_shape_fixture,
                 "plan tree shape - a framed window and an outer order-by each choose their split",
                 "[plan_tree_shape][isolated_context]")
{
  auto plan =
    generate_sirius_plan(*con,
                         "SELECT id, sum(val) OVER (PARTITION BY id % 3 ORDER BY val "
                         "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING) AS s FROM big_left "
                         "ORDER BY id % 3, val",
                         {OptimizerType::WINDOW_SELF_JOIN});
  INFO(tree_to_string(plan.get()));

  auto sample_of =
    [](sirius::op::sirius_physical_operator* merge) -> sirius::op::sirius_physical_sort_sample& {
    REQUIRE(merge != nullptr);
    REQUIRE(merge->type == SiriusPhysicalOperatorType::MERGE_SORT);
    auto* partition = merge->children[0].get();
    REQUIRE(partition->type == SiriusPhysicalOperatorType::SORT_PARTITION);
    return partition->children[0]->Cast<sirius::op::sirius_physical_sort_sample>();
  };

  // The outer ORDER BY ends its own merge pipeline without WINDOW_INDEX.
  auto* outer_merge = find_first(plan.get(), SiriusPhysicalOperatorType::MERGE_SORT);
  REQUIRE(outer_merge != nullptr);
  CHECK(outer_merge->is_sink());
  auto& outer = sample_of(outer_merge);
  CHECK(outer.split_equal_keys() == sirius::op::split_equal_keys::yes);
  CHECK(outer.boundary_key_count() == outer.orders.size());

  // The sort under the window feeds WINDOW_GHOST_SLICE above the fused MERGE_SORT -> WINDOW_INDEX
  // pipeline and cuts on the full window key.
  auto* window_op = find_first(plan.get(), SiriusPhysicalOperatorType::WINDOW);
  REQUIRE(window_op != nullptr);
  REQUIRE(window_op->children.size() == 1);
  REQUIRE(window_op->children[0]->type == SiriusPhysicalOperatorType::WINDOW_GHOST_SLICE);
  REQUIRE(window_op->children[0]->children[0]->type == SiriusPhysicalOperatorType::WINDOW_INDEX);
  auto* inner_merge = window_op->children[0]->children[0]->children[0].get();
  CHECK_FALSE(inner_merge->is_sink());
  auto& inner = sample_of(inner_merge);
  CHECK(&inner != &outer);
  CHECK(inner.split_equal_keys() == sirius::op::split_equal_keys::yes);
  CHECK(inner.boundary_key_count() == 2);
}
