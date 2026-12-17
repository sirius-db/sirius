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
 * @file test_plan_snapshot.cpp
 * @brief `plan_walk` visits every operator of a plan exactly once, its routing-only
 *        classification matches what pipeline conversion schedules, and `plan_snapshot` mirrors
 *        the walk and outlives the plan.
 */

#include "op/plan_snapshot.hpp"
#include "op/plan_walk.hpp"
#include "op/sirius_physical_cte.hpp"
#include "op/sirius_physical_dense_count_join.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_replicate.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "pipeline/sirius_pipeline_converter.hpp"
#include "sirius/exception.hpp"
#include "sirius_engine.hpp"
#include "utils/test_physical_operator.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/pipeline_conversion_test_utils.hpp>
#include <utils/sirius_test_env.hpp>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace fs = std::filesystem;
using sirius::op::plan_snapshot;
using sirius::op::plan_walk;
using sirius::op::sirius_physical_operator;
using sirius::op::SiriusPhysicalOperatorType;

namespace {

struct walk_visit {
  sirius_physical_operator const* op;
  std::size_t depth;
};

std::vector<walk_visit> walk(sirius_physical_operator const& root)
{
  std::vector<walk_visit> visits;
  plan_walk::pre_order(root, [&](sirius_physical_operator const& op, std::size_t depth) {
    visits.push_back({&op, depth});
  });
  return visits;
}

struct snapshot_visit {
  plan_snapshot::node const* node;
  std::size_t depth;
};

std::vector<snapshot_visit> flatten(plan_snapshot const& snapshot)
{
  std::vector<snapshot_visit> result;
  auto const go = [&](auto&& self, plan_snapshot::node const& n, std::size_t depth) -> void {
    result.push_back({&n, depth});
    for (auto const& child : n.children()) {
      self(self, child, depth + 1);
    }
  };
  go(go, snapshot.root(), 0);
  return result;
}

//! The snapshot is the walk, node for node, with plan-time fields copied and the role derived
//! from `is_routing_only`.
void require_mirrors_walk(plan_snapshot const& snapshot, std::vector<walk_visit> const& visits)
{
  auto const nodes = flatten(snapshot);
  REQUIRE(nodes.size() == visits.size());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    auto const& n  = *nodes[i].node;
    auto const& op = *visits[i].op;
    INFO("node " << i << ": " << op.get_name());
    CHECK(nodes[i].depth == visits[i].depth);
    CHECK(n.type() == op.type);
    CHECK(n.name() == op.get_name());
    CHECK(n.estimated_cardinality() == op.estimated_cardinality);
    CHECK(n.is_routing_only() == plan_walk::is_routing_only(op));
    CHECK(n.children().size() == plan_walk::owned_children(op).size());
  }
}

duckdb::vector<sirius::logical_type> int_types()
{
  duckdb::vector<sirius::logical_type> types;
  types.push_back(sirius::logical_type::make(sirius::type_id::INTEGER));
  return types;
}

duckdb::unique_ptr<sirius_physical_operator> make_op(SiriusPhysicalOperatorType type,
                                                     std::size_t estimated_cardinality = 1)
{
  return duckdb::make_uniq<sirius::op::test_physical_operator>(
    type, int_types(), estimated_cardinality);
}

//! FILTER -> CTE -> { PROJECTION -> TABLE_SCAN, HASH_JOIN -> { CTE_SCAN, <null>, CTE_SCAN } }
duckdb::unique_ptr<sirius_physical_operator> make_cte_plan()
{
  auto definition = make_op(SiriusPhysicalOperatorType::PROJECTION, 7);
  definition->children.push_back(make_op(SiriusPhysicalOperatorType::TABLE_SCAN, 100));

  auto consumer = make_op(SiriusPhysicalOperatorType::HASH_JOIN, 20);
  consumer->children.push_back(make_op(SiriusPhysicalOperatorType::CTE_SCAN, 7));
  consumer->children.emplace_back();
  consumer->children.push_back(make_op(SiriusPhysicalOperatorType::CTE_SCAN, 7));

  auto cte = make_op(SiriusPhysicalOperatorType::CTE, 20);
  cte->children.push_back(std::move(definition));
  cte->children.push_back(std::move(consumer));

  auto root = make_op(SiriusPhysicalOperatorType::FILTER, 10);
  root->children.push_back(std::move(cte));
  return root;
}

fs::path integration_data_dir()
{
#ifdef SIRIUS_PROJECT_ROOT
  return fs::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data";
#else
  return fs::path(__FILE__).parent_path().parent_path() / "integration/data";
#endif
}

duckdb::Connection tpch_connection()
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto con = sirius::test::g_integration_env->make_connection();

  auto db_path = integration_data_dir() / "duckdb/integration.duckdb";
  REQUIRE(fs::exists(db_path));
  auto r = con.Query("ATTACH IF NOT EXISTS '" + db_path.string() + "' AS tpch (READ_ONLY);");
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());
  r = con.Query("USE tpch;");
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());
  return con;
}

std::unordered_set<sirius_physical_operator const*> scheduled_operators(
  std::vector<std::shared_ptr<sirius::pipeline::sirius_pipeline>> const& pipelines)
{
  std::unordered_set<sirius_physical_operator const*> scheduled;
  for (auto const& pipeline : pipelines) {
    if (auto source = pipeline->get_source()) { scheduled.insert(source.get()); }
    for (auto const& op : pipeline->get_operators()) {
      scheduled.insert(&op.get());
    }
    if (auto sink = pipeline->get_sink()) { scheduled.insert(sink.get()); }
  }
  return scheduled;
}

//! Plans @p query and checks the walk and snapshot before conversion, after the bare converter
//! (unless @p bare_converter is false), and under the engine's RESULT_COLLECTOR. Returns the
//! engine-path snapshot, read after the plan has been destroyed.
plan_snapshot require_walk_invariants(duckdb::Connection& con,
                                      std::string const& query,
                                      bool bare_converter = true)
{
  if (bare_converter) {
    sirius::test::with_converted_plan(
      con,
      query,
      [&](sirius_physical_operator const& root) {
        auto const visits = walk(root);
        std::unordered_set<sirius_physical_operator const*> seen;
        for (auto const& v : visits) {
          INFO(v.op->get_name());
          CHECK(seen.insert(v.op).second);
        }

        auto const snapshot = plan_snapshot::capture(root);
        require_mirrors_walk(snapshot, visits);
        for (auto const& n : flatten(snapshot)) {
          INFO(n.node->name());
          CHECK_FALSE(n.node->operator_id().has_value());
        }
      },
      // Without a RESULT_COLLECTOR the converter skips the root pipeline, so only containment
      // and numbering hold here; the engine path below checks full coverage.
      [&](sirius_physical_operator const& root,
          sirius::pipeline::pipeline_conversion_result& result) {
        std::unordered_set<sirius_physical_operator const*> walked;
        for (auto const& v : walk(root)) {
          walked.insert(v.op);
        }
        auto const scheduled = scheduled_operators(result.scheduled_pipelines);

        INFO(sirius::pipeline::dump_pipeline_schedule_raw(result));
        for (auto const* op : scheduled) {
          INFO("scheduled " << op->get_name());
          CHECK(walked.contains(op));
        }
        for (auto const* op : walked) {
          INFO("walked " << op->get_name());
          if (plan_walk::is_routing_only(*op)) { CHECK_FALSE(scheduled.contains(op)); }
          CHECK(op->has_operator_id() == scheduled.contains(op));
        }
      });
  }

  std::optional<plan_snapshot> converted;
  sirius::test::with_initialized_engine(con, query, [&](sirius::sirius_engine& engine) {
    REQUIRE(engine.sirius_physical_plan);
    auto const& collector = *engine.sirius_physical_plan;
    REQUIRE(collector.type == SiriusPhysicalOperatorType::RESULT_COLLECTOR);
    auto const& root = plan_walk::plan_root(collector);
    CHECK(&root == &collector.Cast<sirius::op::sirius_physical_result_collector>().plan);
    CHECK_THROWS_AS(plan_snapshot::capture(collector), sirius::internal_exception);
    CHECK_THROWS_AS(walk(collector), sirius::internal_exception);

    auto const visits = walk(root);
    auto scheduled    = scheduled_operators(engine.new_scheduled);
    CHECK(scheduled.erase(engine.sirius_physical_plan.get()) == 1);

    for (auto const* op : scheduled) {
      INFO("scheduled " << op->get_name());
      CHECK(std::ranges::any_of(visits, [&](walk_visit const& v) { return v.op == op; }));
    }
    for (auto const& v : visits) {
      INFO("walked " << v.op->get_name());
      CHECK(plan_walk::is_routing_only(*v.op) == !scheduled.contains(v.op));
      CHECK(v.op->has_operator_id() == scheduled.contains(v.op));
    }

    auto snapshot = plan_snapshot::capture(root);
    require_mirrors_walk(snapshot, visits);
    for (auto const& n : flatten(snapshot)) {
      INFO(n.node->name());
      CHECK(n.node->operator_id().has_value() == !n.node->is_routing_only());
    }
    converted.emplace(std::move(snapshot));
  });
  REQUIRE(converted.has_value());
  return *std::move(converted);
}

//! Whether the engine plan for @p query keeps a DuckDB delim CTE.
bool has_delim_cte(duckdb::Connection& con, std::string const& query)
{
  bool found = false;
  sirius::test::with_initialized_engine(con, query, [&](sirius::sirius_engine& engine) {
    REQUIRE(engine.sirius_physical_plan);
    plan_walk::pre_order(
      plan_walk::plan_root(*engine.sirius_physical_plan),
      [&](sirius_physical_operator const& op, std::size_t) {
        if (op.type != SiriusPhysicalOperatorType::CTE) { return; }
        auto const& name = op.Cast<sirius::op::sirius_physical_cte>().ctename;
        if (name.starts_with("__duckdb_delim_") && !name.starts_with("__duckdb_delim_dedup_")) {
          found = true;
        }
      });
  });
  return found;
}

std::size_t count_routing_only(plan_snapshot const& snapshot)
{
  auto const nodes = flatten(snapshot);
  return static_cast<std::size_t>(std::ranges::count_if(
    nodes, [](snapshot_visit const& n) { return n.node->is_routing_only(); }));
}

}  // namespace

TEST_CASE("plan_walk follows owned children in pre-order", "[planner][explain]")
{
  auto const root = make_cte_plan();
  auto const& cte = *root->children[0];
  auto const& hj  = *cte.children[1];

  auto const owned = plan_walk::owned_children(hj);
  REQUIRE(owned.size() == 2);
  CHECK(&owned[0].get() == hj.children[0].get());
  CHECK(&owned[1].get() == hj.children[2].get());

  auto const visits = walk(*root);
  std::vector<std::pair<SiriusPhysicalOperatorType, std::size_t>> order;
  for (auto const& v : visits) {
    order.emplace_back(v.op->type, v.depth);
  }
  using T             = SiriusPhysicalOperatorType;
  auto const expected = std::vector<std::pair<T, std::size_t>>{{T::FILTER, 0},
                                                               {T::CTE, 1},
                                                               {T::PROJECTION, 2},
                                                               {T::TABLE_SCAN, 3},
                                                               {T::HASH_JOIN, 2},
                                                               {T::CTE_SCAN, 3},
                                                               {T::CTE_SCAN, 3}};
  CHECK(order == expected);

  for (auto const& v : visits) {
    CHECK(plan_walk::is_routing_only(*v.op) == (v.op->type == T::CTE_SCAN));
  }
}

TEST_CASE("plan_snapshot copies the plan and outlives it", "[planner][explain]")
{
  auto root = make_cte_plan();

  SECTION("an unnumbered plan has no operator ids")
  {
    auto const snapshot = plan_snapshot::capture(*root);
    require_mirrors_walk(snapshot, walk(*root));
    for (auto const& n : flatten(snapshot)) {
      CHECK_FALSE(n.node->operator_id().has_value());
    }
  }

  SECTION("operator ids are copied for executed nodes only")
  {
    std::size_t next_id = 0;
    plan_walk::pre_order(*root, [&](sirius_physical_operator const& op, std::size_t) {
      if (!plan_walk::is_routing_only(op)) {
        const_cast<sirius_physical_operator&>(op).operator_id = next_id++;
      }
    });

    auto const snapshot = plan_snapshot::capture(*root);
    auto const visits   = walk(*root);
    auto const nodes    = flatten(snapshot);
    REQUIRE(nodes.size() == visits.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      auto const& n = *nodes[i].node;
      if (auto const* e = std::get_if<plan_snapshot::executed>(&n.role())) {
        CHECK(e->operator_id == std::optional<std::size_t>{visits[i].op->operator_id});
        CHECK(n.operator_id() == e->operator_id);
      } else {
        CHECK(std::holds_alternative<plan_snapshot::routing_only>(n.role()));
        CHECK_FALSE(n.operator_id().has_value());
      }
    }
  }

  SECTION("the snapshot stays readable after the plan is destroyed")
  {
    auto snapshot = plan_snapshot::capture(*root);
    root.reset();

    auto const copy  = snapshot;
    auto const nodes = flatten(copy);
    REQUIRE(nodes.size() == 7);
    CHECK(copy.root().type() == SiriusPhysicalOperatorType::FILTER);
    CHECK(copy.root().name() ==
          sirius::op::SiriusPhysicalOperatorToString(SiriusPhysicalOperatorType::FILTER));
    CHECK(copy.root().estimated_cardinality() == 10);
    CHECK(count_routing_only(copy) == 2);
  }
}

TEST_CASE("plan_snapshot owns REPLICATE output limits", "[planner][explain]")
{
  auto const max_bytes = GENERATE(std::size_t{4096}, std::numeric_limits<std::size_t>::max());
  auto root            = make_op(SiriusPhysicalOperatorType::PROJECTION);
  root->children.push_back(duckdb::make_uniq<sirius::op::sirius_physical_replicate>(
    int_types(), sirius::op::gpu_replicate_impl::limits{123, max_bytes}, 1));

  auto const snapshot = plan_snapshot::capture(*root);
  root.reset();

  CHECK(std::holds_alternative<std::monostate>(snapshot.root().params()));
  REQUIRE(snapshot.root().children().size() == 1);
  auto const* params =
    std::get_if<plan_snapshot::replicate_params>(&snapshot.root().children().front().params());
  REQUIRE(params != nullptr);
  CHECK(params->max_rows == 123);
  CHECK(params->max_bytes == max_bytes);
}

TEST_CASE("plan_walk rejects a RESULT_COLLECTOR root", "[planner][explain]")
{
  auto const collector = make_op(SiriusPhysicalOperatorType::RESULT_COLLECTOR);
  CHECK_THROWS_AS(walk(*collector), sirius::internal_exception);
  CHECK_THROWS_AS(plan_snapshot::capture(*collector), sirius::internal_exception);

  // The resolver's RESULT_COLLECTOR case needs a real collector; the integration test covers it.
  auto const root = make_cte_plan();
  CHECK(&plan_walk::plan_root(*root) == root.get());
}

TEST_CASE("plan_walk covers every scheduled operator of real plans",
          "[planner][explain][integration]")
{
  auto con = tpch_connection();

  SECTION("materialized CTE read twice")
  {
    auto const snapshot = require_walk_invariants(
      con,
      "WITH c AS MATERIALIZED (SELECT n_regionkey AS r, count(*) AS n FROM nation "
      "GROUP BY n_regionkey) "
      "SELECT a.r, b.n FROM c a JOIN c b ON a.r = b.r");
    CHECK(count_routing_only(snapshot) >= 2);
  }

  SECTION("materialized CTE defined over another materialized CTE read twice")
  {
    auto const snapshot = require_walk_invariants(
      con,
      "WITH a AS MATERIALIZED (SELECT n_regionkey AS r, n_nationkey AS k FROM nation), "
      "b AS MATERIALIZED (SELECT x.r, count(*) AS n FROM a x JOIN a y ON x.r = y.r "
      "GROUP BY x.r) "
      "SELECT p.r, q.n FROM b p JOIN b q ON p.r = q.r");
    CHECK(count_routing_only(snapshot) >= 4);
  }

  SECTION("CTE_SCAN directly under the root")
  {
    // The bare converter has no RESULT_COLLECTOR to consume a CTE_SCAN at the top of the plan.
    auto const snapshot = require_walk_invariants(
      con,
      "WITH c AS MATERIALIZED (SELECT r_regionkey FROM region) SELECT * FROM c",
      /*bare_converter=*/false);
    auto const& root = snapshot.root();
    CHECK(root.type() == SiriusPhysicalOperatorType::CTE);
    REQUIRE(root.children().size() == 2);
    auto const& consumer = root.children()[1];
    CHECK(consumer.type() == SiriusPhysicalOperatorType::CTE_SCAN);
    CHECK(consumer.is_routing_only());
  }

  SECTION("materialized CTE defined as a bare scan of another materialized CTE")
  {
    auto const snapshot = require_walk_invariants(
      con,
      "WITH a AS MATERIALIZED (SELECT n_regionkey AS r, n_nationkey AS k FROM nation), "
      "b AS MATERIALIZED (SELECT * FROM a) "
      "SELECT x.r, y.k FROM b x JOIN b y ON x.r = y.r");
    CHECK(count_routing_only(snapshot) >= 3);
    auto const nodes = flatten(snapshot);
    CHECK(std::ranges::any_of(nodes, [](snapshot_visit const& v) {
      auto const& children = v.node->children();
      return v.node->type() == SiriusPhysicalOperatorType::CTE && !children.empty() &&
             children[0].type() == SiriusPhysicalOperatorType::CTE_SCAN &&
             children[0].is_routing_only();
    }));
  }

  SECTION("correlated subquery through a delim CTE")
  {
    // TPC-H q20's shape: filtering the outer rows keeps DuckDB's delim CTE in the plan.
    auto const query =
      "SELECT p.p_partkey FROM part p WHERE p.p_brand = 'Brand#13' AND p.p_partkey IN ("
      "SELECT l.l_partkey FROM lineitem l WHERE l.l_partkey IN "
      "(SELECT p_partkey FROM part WHERE p_brand = 'Brand#23') "
      "AND l.l_quantity > (SELECT 0.5 * avg(l2.l_quantity) FROM lineitem l2 "
      "WHERE l2.l_partkey = l.l_partkey))";
    REQUIRE(has_delim_cte(con, query));
    require_walk_invariants(con, query);
  }

  SECTION("multipart Parquet COPY keeps its export sink")
  {
    auto const target = fs::temp_directory_path() / "sirius_plan_snapshot_copy";
    sirius::test::with_initialized_engine(
      con,
      "COPY (SELECT n_nationkey, n_name FROM nation) TO " +
        sirius::test::sql_literal(target.string()) + " (FORMAT PARQUET, PER_THREAD_OUTPUT true)",
      [&](sirius::sirius_engine& engine) {
        REQUIRE(engine.sirius_physical_plan);
        auto const& sink = *engine.sirius_physical_plan;
        REQUIRE(sink.type == SiriusPhysicalOperatorType::COPY_TO_FILE);
        REQUIRE(&plan_walk::plan_root(sink) == &sink);

        auto const snapshot = plan_snapshot::capture(plan_walk::plan_root(sink));
        require_mirrors_walk(snapshot, walk(sink));
        CHECK(snapshot.root().type() == SiriusPhysicalOperatorType::COPY_TO_FILE);
        CHECK(snapshot.root().operator_id().has_value());
      });
  }

  SECTION("UNION ALL")
  {
    require_walk_invariants(con,
                            "SELECT n_nationkey AS k FROM nation UNION ALL "
                            "SELECT r_regionkey AS k FROM region");
  }

  SECTION("ORDER BY") { require_walk_invariants(con, "SELECT n_name FROM nation ORDER BY n_name"); }

  SECTION("GROUP BY")
  {
    require_walk_invariants(con,
                            "SELECT l_returnflag, sum(l_quantity) FROM lineitem "
                            "GROUP BY l_returnflag");
  }

  SECTION("window")
  {
    require_walk_invariants(
      con, "SELECT n_nationkey, sum(n_nationkey) OVER (PARTITION BY n_regionkey) FROM nation");
  }

  for (int q = 1; q <= 22; ++q) {
    DYNAMIC_SECTION("tpch q" << q)
    {
      auto const snapshot = require_walk_invariants(con, sirius::test::read_tpch_query_file(q));
      CHECK(flatten(snapshot).size() > count_routing_only(snapshot));
    }
  }
}

TEST_CASE("plan_snapshot owns DENSE_COUNT_JOIN display parameters", "[planner][explain]")
{
  auto const counted_value = GENERATE(
    std::optional<std::size_t>{}, std::optional<std::size_t>{0}, std::optional<std::size_t>{7});
  auto const max_bytes = (std::uint64_t{1} << 40) + 123;
  auto root            = make_op(SiriusPhysicalOperatorType::PROJECTION);
  auto types           = int_types();
  types.push_back(sirius::logical_type::make(sirius::type_id::BIGINT));
  auto join = duckdb::make_uniq<sirius::op::sirius_physical_dense_count_join>(
    std::move(types), 42, 3, 5, counted_value, max_bytes);
  CHECK(join->params_to_string() == " (preserved_key=3, counted_key=5" +
                                      (counted_value
                                         ? ", count_col=" + std::to_string(*counted_value)
                                         : std::string(", count_star")) +
                                      ", max_bins_bytes=" + std::to_string(max_bytes) + ")");
  root->children.push_back(std::move(join));
  auto snapshot = plan_snapshot::capture(*root);
  root.reset();
  auto const copy = snapshot;
  CHECK(std::holds_alternative<std::monostate>(copy.root().params()));
  REQUIRE(copy.root().children().size() == 1);
  auto const& child = copy.root().children().front();
  CHECK(child.type() == SiriusPhysicalOperatorType::DENSE_COUNT_JOIN);
  auto const* params = std::get_if<plan_snapshot::dense_count_join_params>(&child.params());
  REQUIRE(params != nullptr);
  CHECK(params->preserved_key_idx == 3);
  CHECK(params->counted_key_idx == 5);
  CHECK(params->counted_value_idx == counted_value);
  CHECK(params->max_bins_bytes == max_bytes);
}
