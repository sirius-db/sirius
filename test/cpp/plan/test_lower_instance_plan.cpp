// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// An instance plan built with the C++ plan wrapper, lowered to a streaming fragment and run on
// the ranks of one process over the loopback fabric.

#include "exchange/loopback_workers.hpp"
#include "exec/streaming_fragment.hpp"
#include "expression/ast/node.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_nested_loop_join.hpp"
#include "op/sirius_physical_operator.hpp"
#include "plan/lower_instance_plan.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/query_result.hpp>
#include <sirius/plan/plan.hpp>
#include <utils/pipeline_conversion_test_utils.hpp>
#include <utils/sirius_test_env.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using sirius::plan::instance_bindings;
using sirius::plan::lower_instance_plan;
using sirius::test::exchange_utils::loopback_workers;

namespace {

/// Key to count, as a `(VARCHAR, BIGINT)` result holds them. A key in two rows fails the test.
std::map<std::string, std::int64_t> counts(duckdb::QueryResult& result)
{
  std::map<std::string, std::int64_t> rows;
  for (auto& chunk : result.Collection().Chunks()) {
    for (duckdb::idx_t row = 0; row < chunk.size(); ++row) {
      auto const key = chunk.GetValue(0, row).ToString();
      INFO("key " << key);
      REQUIRE(rows.emplace(key, std::stoll(chunk.GetValue(1, row).ToString())).second);
    }
  }
  return rows;
}

std::int64_t total(const std::map<std::string, std::int64_t>& rows)
{
  std::int64_t sum = 0;
  for (auto const& [key, count] : rows) {
    sum += count;
  }
  return sum;
}

/// S1 of a two-phase count by `l_returnflag` over @p splits of lineitem: worker 0 of `leaves`,
/// hashed through exchange 3 to the one worker of `merges`.
sirius::Plan leaf_stage(std::vector<sirius::ScanSplit> splits)
{
  using namespace sirius;
  Field fields[] = {{"l_returnflag", DataType::string, true}};
  auto scan =
    PlanNode::scan_parquet_splits("lineitem", splits, Schema::create(fields).value()).value();
  std::size_t keys[] = {0};
  Measure count[]    = {{AggregateFunction::count_star, 0, "cnt"}};
  auto partial       = scan.aggregate(AggregatePhase::partial, keys, count).value();
  auto merges        = WorkerSet::create("merges", 1).value();
  auto sink          = partial.exchange_sink(3, Exchange::hash({0}, merges)).value();
  return Plan::create_instance(WorkerSet::create("leaves", 1).value().at(0), sink).value();
}

/// Builds @p stages, in dependency order, as one fragment of the rank of @p bindings under a
/// query number of its own, and gives @p check the operators as the lowering made them. An
/// exchange source is built by its fragment, which declares it.
void build_stages(duckdb::Connection& con,
                  instance_bindings& bindings,
                  std::span<const sirius_plan* const> stages,
                  const std::function<void(sirius::op::sirius_physical_operator&)>& check = {})
{
  ++bindings.query;
  auto spec      = sirius::plan::lower_worker_plans(stages, bindings).spec;
  spec.operators = [operators = std::move(spec.operators), &check](duckdb::ClientContext& context) {
    auto body = operators(context);
    if (check) { check(*body); }
    return body;
  };
  sirius::exec::streaming_fragment fragment(*con.context, std::move(spec));
  con.BeginTransaction();
  struct rollback {
    duckdb::Connection& con;
    ~rollback() { con.Rollback(); }
  } const at_end{con};
  fragment.build();
}

}  // namespace

TEST_CASE("an instance plan lowers to exchange edges and refuses what it cannot run",
          "[plan][lower_plan]")
{
  using namespace sirius;
  auto const s1 = leaf_stage(
    {{"/data/a.parquet", 0, 100}, {"/data/b.parquet", 50, 10}, {"/data/a.parquet", 100, 8}});
  instance_bindings bindings;
  bindings.worker_ranks["merges"] = {2};
  bindings.query                  = 9;
  auto const leaf                 = lower_instance_plan(*s1.c_plan(), bindings);
  CHECK(leaf.spec.operators);
  CHECK_FALSE(leaf.spec.plan_source);
  REQUIRE(leaf.spec.exchange_output.has_value());
  CHECK(leaf.spec.exchange_output->exchange_id == 3);
  CHECK(leaf.spec.exchange_output->routing.routing == op::exchange_spec::mode::hash);
  CHECK(leaf.spec.exchange_output->routing.key_columns == std::vector<int>{0});
  CHECK(leaf.spec.exchange_output->routing.targets == std::vector<exchange::worker_t>{2});
  CHECK(leaf.spec.inputs.empty());
  REQUIRE(leaf.spec.edges.has_value());
  CHECK(leaf.spec.edges->query == 9);

  // S2: the states of 4 leaves, merged, gathered to the root.
  Field state[]      = {{"l_returnflag", DataType::string, true}, {"cnt", DataType::int64, false}};
  auto leaves        = WorkerSet::create("leaves", 4).value();
  auto merges        = WorkerSet::create("merges", 1).value();
  auto root          = WorkerSet::create("root", 1).value();
  std::size_t keys[] = {0};
  Measure merged[]   = {{AggregateFunction::count_star, 1, "cnt"}};
  auto final_sink =
    PlanNode::exchange_source(3, Schema::create(state).value(), Exchange::hash({0}, merges), leaves)
      .value()
      .aggregate(AggregatePhase::final, keys, merged)
      .value()
      .exchange_sink(5, Exchange::gather(root))
      .value();
  auto const s2                 = Plan::create_instance(merges.at(0), final_sink).value();
  bindings.worker_ranks["root"] = {1};
  auto const merge              = lower_instance_plan(*s2.c_plan(), bindings);
  REQUIRE(merge.spec.inputs.contains(3));
  auto const& input = merge.spec.inputs.at(3);
  CHECK(input.names == std::vector<std::string>{"l_returnflag", "cnt"});
  REQUIRE(input.exchange.has_value());
  CHECK(input.exchange->exchange_id == 3);
  CHECK(input.exchange->sender_count == 4);
  REQUIRE(merge.spec.exchange_output.has_value());
  CHECK(merge.spec.exchange_output->routing.routing == op::exchange_spec::mode::gather);
  CHECK(merge.spec.exchange_output->routing.target == 1);

  // Refusals: a target set without a rank per worker, a plan that is not an instance, and a
  // node the lowering does not know, by name.
  bindings.worker_ranks["root"] = {1, 2};
  CHECK_THROWS_WITH(lower_instance_plan(*s2.c_plan(), bindings), ContainsSubstring("'root'"));
  bindings.worker_ranks.erase("root");
  CHECK_THROWS_AS(lower_instance_plan(*s2.c_plan(), bindings), sirius::invalid_input_exception);
  CHECK_THROWS_WITH(lower_instance_plan(*Plan::from_root(final_sink).value().c_plan(), bindings),
                    ContainsSubstring("not an instance plan"));
  auto const whole_file =
    Plan::create_instance(root.at(0),
                          PlanNode::scan_parquet("/data/a.parquet", Schema::create(state).value())
                            .value()
                            .output("result")
                            .value())
      .value();
  CHECK_THROWS_AS(lower_instance_plan(*whole_file.c_plan(), bindings),
                  sirius::not_implemented_exception);
  CHECK_THROWS_WITH(lower_instance_plan(*whole_file.c_plan(), bindings),
                    ContainsSubstring("ParquetScan"));

  // A final aggregate reads its input by position: the keys, then one state per measure.
  Field reversed[] = {{"cnt", DataType::int64, false}, {"l_returnflag", DataType::string, true}};
  std::size_t late_key[] = {1};
  Measure first_state[]  = {{AggregateFunction::count_star, 0, "cnt"}};
  auto const unordered =
    Plan::create_instance(
      merges.at(0),
      PlanNode::exchange_source(
        3, Schema::create(reversed).value(), Exchange::hash({1}, merges), leaves)
        .value()
        .aggregate(AggregatePhase::final, late_key, first_state)
        .value()
        .exchange_sink(5, Exchange::gather(root))
        .value())
      .value();
  bindings.worker_ranks["root"] = {1};
  CHECK_THROWS_WITH(lower_instance_plan(*unordered.c_plan(), bindings),
                    ContainsSubstring("keys are not its first input columns"));

  // A min, a max and a count of a column are one state each, as a count of rows is: theirs
  // follow the keys in measure order.
  Field extremes[]           = {{"l_returnflag", DataType::string, true},
                                {"least", DataType::float64, true},
                                {"most", DataType::float64, true},
                                {"late", DataType::int64, false}};
  Measure in_order[]         = {{AggregateFunction::min, 1, "least"},
                                {AggregateFunction::max, 2, "most"},
                                {AggregateFunction::count, 3, "late"}};
  Measure swapped[]          = {{AggregateFunction::max, 2, "most"},
                                {AggregateFunction::min, 1, "least"},
                                {AggregateFunction::count, 3, "late"}};
  auto const merged_extremes = [&](std::span<const Measure> measures) {
    return Plan::create_instance(
             merges.at(0),
             PlanNode::exchange_source(
               3, Schema::create(extremes).value(), Exchange::hash({0}, merges), leaves)
               .value()
               .aggregate(AggregatePhase::final, keys, measures)
               .value()
               .exchange_sink(5, Exchange::gather(root))
               .value())
      .value();
  };
  CHECK_NOTHROW(lower_instance_plan(*merged_extremes(in_order).c_plan(), bindings));
  CHECK_THROWS_WITH(lower_instance_plan(*merged_extremes(swapped).c_plan(), bindings),
                    ContainsSubstring("states do not follow its keys in order"));

  // An exchange source counts the ranks that ended its stream, so the 4 senders of S2 need 4
  // ranks. Bindings without the sender set are not checked.
  bindings.worker_ranks["root"]   = {1};
  bindings.worker_ranks["leaves"] = {0, 1, 2, 2};
  CHECK_THROWS_WITH(lower_instance_plan(*s2.c_plan(), bindings), ContainsSubstring("'leaves'"));
  bindings.worker_ranks["leaves"] = {0, 1, 2, 3};
  CHECK_NOTHROW(lower_instance_plan(*s2.c_plan(), bindings));
}

TEST_CASE("a lowered leaf stage sends the partial counts of its splits through its exchange",
          "[plan][lower_plan]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  duckdb::Connection con(sirius::test::g_integration_env->make_connection());
  // 5 row groups.
  auto const path = (std::filesystem::path(SIRIUS_PROJECT_ROOT) /
                     "test/cpp/integration/data/parquet/lineitem.parquet")
                      .string();
  auto const size = static_cast<std::uint64_t>(std::filesystem::file_size(path));
  auto const half = size / 2;

  // DuckDB's own answer, on the CPU.
  duckdb::Connection reference(sirius::test::g_integration_env->make_connection());
  REQUIRE_FALSE(reference.Query("SET gpu_execution = false")->HasError());
  auto expected = reference.Query("SELECT l_returnflag, count(*) FROM read_parquet('" + path +
                                  "') GROUP BY l_returnflag");
  REQUIRE_FALSE(expected->HasError());
  auto const whole = counts(*expected);
  REQUIRE(whole.size() > 1);

  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto& gpu = *sirius_ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);

  /// Runs S1 over @p splits on rank 0 and returns what reaches rank 1 through exchange 3.
  auto const run = [&](std::vector<sirius::ScanSplit> splits, std::uint64_t query) {
    loopback_workers ranks(2, gpu);
    std::map<std::string, std::int64_t> rows;
    con.BeginTransaction();
    {
      sirius::exec::fragment_spec receive;
      receive.plan_source = sirius::test::sql_plan_source("SELECT * FROM sirius_stream_source(0)");
      receive.inputs[0].names    = {"l_returnflag", "cnt"};
      receive.inputs[0].types    = sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
        duckdb::LogicalType::VARCHAR, duckdb::LogicalType::BIGINT});
      receive.inputs[0].exchange = sirius::exec::exchange_input{3, 1};
      receive.edges              = sirius::exec::exchange_edges{ranks.all[1].service, query};
      sirius::exec::streaming_fragment receiver(*con.context, std::move(receive));

      instance_bindings bindings;
      bindings.worker_ranks["merges"] = {1};
      bindings.service                = ranks.all[0].service;
      bindings.query                  = query;
      auto const s1                   = leaf_stage(std::move(splits));
      sirius::exec::streaming_fragment sender(*con.context,
                                              lower_instance_plan(*s1.c_plan(), bindings).spec);

      // The receiver is built first, so its source is attached before the first batch arrives.
      receiver.build();
      sender.build();
      // The stage runs the operators its plan names: no merge half on the sender.
      auto const body = lower_instance_plan(*leaf_stage({{path, 0, half}}).c_plan(), bindings)
                          .spec.operators(*con.context);
      using T = sirius::op::SiriusPhysicalOperatorType;
      CHECK(body->type == T::HASH_GROUP_BY);
      REQUIRE(body->children.size() == 1);
      CHECK(body->children[0]->type == T::GPU_SCAN);
      CHECK(body->children[0]->children.empty());
      sender.run();
      auto received = std::async(std::launch::async, [&] { receiver.run(); });
      if (received.wait_for(std::chrono::minutes{1}) != std::future_status::ready) {
        ranks.all[1].service->abort(query, "the test's receiver waited a minute for the leaf");
      }
      received.get();
      auto result = receiver.take_result();
      REQUIRE_FALSE(result->HasError());
      rows = counts(*result);
    }
    con.Rollback();
    return rows;
  };

  // Two splits that cover the file: every row is counted once.
  CHECK(run({{path, 0, half}, {path, half, size - half}}, 11) == whole);
  // One split: only the row groups that start in it.
  auto const first = run({{path, 0, half}}, 12);
  CHECK(total(first) > 0);
  CHECK(total(first) < total(whole));
  auto const second = run({{path, half, size - half}}, 13);
  CHECK(total(first) + total(second) == total(whole));
}

TEST_CASE("a lowered left outer join is a LEFT join whose first input probes", "[plan][lower_plan]")
{
  using namespace sirius;
  using T = sirius::op::SiriusPhysicalOperatorType;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  duckdb::Connection con(sirius::test::g_integration_env->make_connection());
  auto const data =
    (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet").string();
  ScanSplit customer_splits[] = {{data + "/customer.parquet", 0, 100}};
  ScanSplit order_splits[]    = {{data + "/orders.parquet", 0, 100}};
  Field customer_fields[]     = {{"c_custkey", DataType::int64, true}};
  Field order_fields[]        = {{"o_custkey", DataType::int64, true},
                                 {"o_orderkey", DataType::int64, true}};
  auto const customer         = PlanNode::scan_parquet_splits(
                          "customer", customer_splits, Schema::create(customer_fields).value())
                          .value();
  auto const orders =
    PlanNode::scan_parquet_splits("orders", order_splits, Schema::create(order_fields).value())
      .value();
  std::size_t key[] = {0};
  auto const plan =
    Plan::create_instance(
      WorkerSet::create("all", 1).value().at(0),
      customer.hash_join(orders, JoinType::left, key, key).value().output("result").value())
      .value();

  con.BeginTransaction();
  {
    auto const body =
      lower_instance_plan(*plan.c_plan(), instance_bindings{}).spec.operators(*con.context);
    REQUIRE(body->type == T::HASH_JOIN);
    auto const& join = body->Cast<sirius::op::sirius_physical_hash_join>();
    CHECK(join.join_type == duckdb::JoinType::LEFT);
    // The probe's column, then the build's two.
    CHECK(join.types.size() == 3);
    CHECK_FALSE(join.publishes_dynamic_filters());
    // Under the planner's CONCAT and PARTITION: customer probes and orders builds.
    REQUIRE(join.children.size() == 2);
    for (auto const& side : join.children) {
      REQUIRE(side->type == T::CONCAT);
      REQUIRE(side->children[0]->type == T::PARTITION);
      REQUIRE(side->children[0]->children[0]->type == T::GPU_SCAN);
    }
    CHECK(join.children[0]->children[0]->children[0]->types.size() == 1);
    CHECK(join.children[1]->children[0]->children[0]->types.size() == 2);
  }
  con.Rollback();
}

TEST_CASE("a lowered right semi join is a RIGHT_SEMI join that keeps its build rows",
          "[plan][lower_plan]")
{
  using namespace sirius;
  using T = sirius::op::SiriusPhysicalOperatorType;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  duckdb::Connection con(sirius::test::g_integration_env->make_connection());
  auto const data =
    (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet").string();
  ScanSplit order_splits[]    = {{data + "/orders.parquet", 0, 100}};
  ScanSplit customer_splits[] = {{data + "/customer.parquet", 0, 100}};
  Field order_fields[]        = {{"o_custkey", DataType::int64, true}};
  Field customer_fields[]     = {{"c_custkey", DataType::int64, true},
                                 {"c_name", DataType::string, true}};
  auto const orders =
    PlanNode::scan_parquet_splits("orders", order_splits, Schema::create(order_fields).value())
      .value();
  auto const customer = PlanNode::scan_parquet_splits(
                          "customer", customer_splits, Schema::create(customer_fields).value())
                          .value();
  std::size_t key[] = {0};
  auto const plan =
    Plan::create_instance(
      WorkerSet::create("all", 1).value().at(0),
      orders.hash_join(customer, JoinType::right_semi, key, key).value().output("result").value())
      .value();

  con.BeginTransaction();
  {
    auto const body =
      lower_instance_plan(*plan.c_plan(), instance_bindings{}).spec.operators(*con.context);
    REQUIRE(body->type == T::HASH_JOIN);
    auto const& join = body->Cast<sirius::op::sirius_physical_hash_join>();
    CHECK(join.join_type == duckdb::JoinType::RIGHT_SEMI);
    // Its build rows stay and its probe rows stream through them.
    CHECK(join.kept_build_streaming());
    // The build's two columns.
    CHECK(join.types.size() == 2);
    CHECK_FALSE(join.publishes_dynamic_filters());
    // Under the planner's CONCAT and PARTITION: orders probes and customer builds.
    REQUIRE(join.children.size() == 2);
    for (auto const& side : join.children) {
      REQUIRE(side->type == T::CONCAT);
      REQUIRE(side->children[0]->type == T::PARTITION);
      REQUIRE(side->children[0]->children[0]->type == T::GPU_SCAN);
    }
    CHECK(join.children[0]->children[0]->children[0]->types.size() == 1);
    CHECK(join.children[1]->children[0]->children[0]->types.size() == 2);
  }
  con.Rollback();
}

TEST_CASE("a lowered right anti join is a RIGHT_ANTI join that keeps its build rows",
          "[plan][lower_plan]")
{
  using namespace sirius;
  using T = sirius::op::SiriusPhysicalOperatorType;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  duckdb::Connection con(sirius::test::g_integration_env->make_connection());
  auto const data =
    (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet").string();
  ScanSplit order_splits[]    = {{data + "/orders.parquet", 0, 100}};
  ScanSplit customer_splits[] = {{data + "/customer.parquet", 0, 100}};
  Field order_fields[]        = {{"o_custkey", DataType::int64, true}};
  Field customer_fields[]     = {{"c_custkey", DataType::int64, true},
                                 {"c_phone", DataType::string, true}};
  auto const orders =
    PlanNode::scan_parquet_splits("orders", order_splits, Schema::create(order_fields).value())
      .value();
  auto const customer = PlanNode::scan_parquet_splits(
                          "customer", customer_splits, Schema::create(customer_fields).value())
                          .value();
  std::size_t key[] = {0};
  auto const plan =
    Plan::create_instance(
      WorkerSet::create("all", 1).value().at(0),
      orders.hash_join(customer, JoinType::right_anti, key, key).value().output("result").value())
      .value();

  con.BeginTransaction();
  {
    auto const body =
      lower_instance_plan(*plan.c_plan(), instance_bindings{}).spec.operators(*con.context);
    REQUIRE(body->type == T::HASH_JOIN);
    auto const& join = body->Cast<sirius::op::sirius_physical_hash_join>();
    CHECK(join.join_type == duckdb::JoinType::RIGHT_ANTI);
    // Its build rows stay and its probe rows stream through them.
    CHECK(join.kept_build_streaming());
    // The build's two columns.
    CHECK(join.types.size() == 2);
    CHECK_FALSE(join.publishes_dynamic_filters());
    // Under the planner's CONCAT and PARTITION: orders probes and customer builds.
    REQUIRE(join.children.size() == 2);
    for (auto const& side : join.children) {
      REQUIRE(side->type == T::CONCAT);
      REQUIRE(side->children[0]->type == T::PARTITION);
      REQUIRE(side->children[0]->children[0]->type == T::GPU_SCAN);
    }
    CHECK(join.children[0]->children[0]->children[0]->types.size() == 1);
    CHECK(join.children[1]->children[0]->children[0]->types.size() == 2);
  }
  con.Rollback();
}

TEST_CASE("a lowered right outer join is a RIGHT join whose first input probes",
          "[plan][lower_plan]")
{
  using namespace sirius;
  using T = sirius::op::SiriusPhysicalOperatorType;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  duckdb::Connection con(sirius::test::g_integration_env->make_connection());
  auto const data =
    (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet").string();
  ScanSplit order_splits[]    = {{data + "/orders.parquet", 0, 100}};
  ScanSplit customer_splits[] = {{data + "/customer.parquet", 0, 100}};
  Field order_fields[]        = {{"o_custkey", DataType::int64, true},
                                 {"o_orderkey", DataType::int64, true}};
  Field customer_fields[]     = {{"c_custkey", DataType::int64, true}};
  auto const orders =
    PlanNode::scan_parquet_splits("orders", order_splits, Schema::create(order_fields).value())
      .value();
  auto const customer = PlanNode::scan_parquet_splits(
                          "customer", customer_splits, Schema::create(customer_fields).value())
                          .value();
  std::size_t key[] = {0};
  auto const plan =
    Plan::create_instance(
      WorkerSet::create("all", 1).value().at(0),
      orders.hash_join(customer, JoinType::right, key, key).value().output("result").value())
      .value();

  con.BeginTransaction();
  {
    auto const body =
      lower_instance_plan(*plan.c_plan(), instance_bindings{}).spec.operators(*con.context);
    REQUIRE(body->type == T::HASH_JOIN);
    auto const& join = body->Cast<sirius::op::sirius_physical_hash_join>();
    CHECK(join.join_type == duckdb::JoinType::RIGHT);
    // Only a join that returns the build's columns alone keeps its build rows.
    CHECK_FALSE(join.kept_build_streaming());
    // The probe's two columns, then the build's.
    CHECK(join.types.size() == 3);
    CHECK_FALSE(join.publishes_dynamic_filters());
    // Under the planner's CONCAT and PARTITION: orders probes and customer builds.
    REQUIRE(join.children.size() == 2);
    for (auto const& side : join.children) {
      REQUIRE(side->type == T::CONCAT);
      REQUIRE(side->children[0]->type == T::PARTITION);
      REQUIRE(side->children[0]->children[0]->type == T::GPU_SCAN);
    }
    CHECK(join.children[0]->children[0]->children[0]->types.size() == 2);
    CHECK(join.children[1]->children[0]->children[0]->types.size() == 1);
  }
  con.Rollback();
}

TEST_CASE("a lowered null-aware left anti join is a MARK join under a FILTER and a PROJECTION",
          "[plan][lower_plan]")
{
  using namespace sirius;
  using T = sirius::op::SiriusPhysicalOperatorType;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  duckdb::Connection con(sirius::test::g_integration_env->make_connection());
  auto const data =
    (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet").string();
  ScanSplit customer_splits[] = {{data + "/customer.parquet", 0, 100}};
  ScanSplit order_splits[]    = {{data + "/orders.parquet", 0, 100}};
  Field customer_fields[]     = {{"c_custkey", DataType::int64, true},
                                 {"c_name", DataType::string, true}};
  Field order_fields[]        = {{"o_custkey", DataType::int64, true}};
  auto const customer         = PlanNode::scan_parquet_splits(
                          "customer", customer_splits, Schema::create(customer_fields).value())
                          .value();
  auto const orders =
    PlanNode::scan_parquet_splits("orders", order_splits, Schema::create(order_fields).value())
      .value();
  std::size_t key[] = {0};
  auto const plan =
    Plan::create_instance(WorkerSet::create("all", 1).value().at(0),
                          customer.hash_join(orders, JoinType::null_aware_left_anti, key, key)
                            .value()
                            .output("result")
                            .value())
      .value();

  con.BeginTransaction();
  {
    auto const body =
      lower_instance_plan(*plan.c_plan(), instance_bindings{}).spec.operators(*con.context);
    // The probe's two columns, without the mark.
    REQUIRE(body->type == T::PROJECTION);
    CHECK(body->types.size() == 2);
    // The rows whose mark is false: a NOT of the join's last column.
    REQUIRE(body->children[0]->type == T::FILTER);
    auto const& filter  = body->children[0]->Cast<sirius::op::sirius_physical_filter>();
    auto const* negated = std::get_if<sirius::ast::unary_op>(&filter.expression->v);
    REQUIRE(negated != nullptr);
    CHECK(negated->op == sirius::ast::unary_op::kind::op_not);
    auto const* mark = std::get_if<sirius::ast::reference>(&negated->child->v);
    REQUIRE(mark != nullptr);
    CHECK(mark->column_index == 2);
    REQUIRE(filter.children[0]->type == T::HASH_JOIN);
    auto const& join = filter.children[0]->Cast<sirius::op::sirius_physical_hash_join>();
    CHECK(join.join_type == duckdb::JoinType::MARK);
    // Not a correlated MARK: its NULL rule is the join's, not a group's.
    CHECK(join.delim_types.empty());
    REQUIRE(join.types.size() == 3);
    CHECK(join.types[2].id() == sirius::type_id::BOOLEAN);
    CHECK_FALSE(join.publishes_dynamic_filters());
    // Under the planner's CONCAT and PARTITION: customer probes and orders builds.
    REQUIRE(join.children.size() == 2);
    for (auto const& side : join.children) {
      REQUIRE(side->type == T::CONCAT);
      REQUIRE(side->children[0]->type == T::PARTITION);
      REQUIRE(side->children[0]->children[0]->type == T::GPU_SCAN);
    }
    CHECK(join.children[0]->children[0]->children[0]->types.size() == 2);
    CHECK(join.children[1]->children[0]->children[0]->types.size() == 1);
  }
  con.Rollback();
}

TEST_CASE("a lowered nested-loop join is a cross product, under a FILTER where it has a condition",
          "[plan][lower_plan]")
{
  using namespace sirius;
  using T = sirius::op::SiriusPhysicalOperatorType;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  duckdb::Connection con(sirius::test::g_integration_env->make_connection());
  auto const data =
    (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet").string();
  ScanSplit customer_splits[] = {{data + "/customer.parquet", 0, 100}};
  ScanSplit order_splits[]    = {{data + "/orders.parquet", 0, 100}};
  Field customer_fields[]     = {{"c_custkey", DataType::int64, true},
                                 {"c_name", DataType::string, true}};
  Field order_fields[]        = {{"o_custkey", DataType::int64, true}};
  auto const customer         = PlanNode::scan_parquet_splits(
                          "customer", customer_splits, Schema::create(customer_fields).value())
                          .value();
  auto const orders =
    PlanNode::scan_parquet_splits("orders", order_splits, Schema::create(order_fields).value())
      .value();
  auto const one   = WorkerSet::create("all", 1).value();
  auto const pairs = customer.nested_loop_join(orders).value();
  auto const all   = Plan::create_instance(one.at(0), pairs.output("result").value()).value();
  auto const above =
    Plan::create_instance(
      one.at(0),
      pairs
        .filter(
          pairs.column(0).value().compare(Comparison::greater, pairs.column(2).value()).value())
        .value()
        .output("result")
        .value())
      .value();

  con.BeginTransaction();
  {
    // Without a condition there is no FILTER: the join is the planner's cross product.
    auto const body =
      lower_instance_plan(*all.c_plan(), instance_bindings{}).spec.operators(*con.context);
    REQUIRE(body->type == T::NESTED_LOOP_JOIN);
    auto const& join = body->Cast<sirius::op::sirius_physical_nested_loop_join>();
    CHECK(join.join_type == duckdb::JoinType::INNER);
    CHECK(join.conditions.empty());
    // The probe's two columns, then the build's one.
    CHECK(join.types.size() == 3);
    // Under the planner's CONCAT and PARTITION: customer probes and orders builds.
    REQUIRE(join.children.size() == 2);
    for (auto const& side : join.children) {
      REQUIRE(side->type == T::CONCAT);
      REQUIRE(side->children[0]->type == T::PARTITION);
      REQUIRE(side->children[0]->children[0]->type == T::GPU_SCAN);
    }
    CHECK(join.children[0]->children[0]->children[0]->types.size() == 2);
    CHECK(join.children[1]->children[0]->children[0]->types.size() == 1);

    // The condition is the filter node above the join: a FILTER over the pairs' columns.
    auto const kept =
      lower_instance_plan(*above.c_plan(), instance_bindings{}).spec.operators(*con.context);
    REQUIRE(kept->type == T::FILTER);
    auto const& filter   = kept->Cast<sirius::op::sirius_physical_filter>();
    auto const* compared = std::get_if<sirius::ast::comparison>(&filter.expression->v);
    REQUIRE(compared != nullptr);
    CHECK(compared->op == sirius::comparison_type::gt);
    auto const* left  = std::get_if<sirius::ast::reference>(&compared->left->v);
    auto const* right = std::get_if<sirius::ast::reference>(&compared->right->v);
    REQUIRE(left != nullptr);
    REQUIRE(right != nullptr);
    CHECK(left->column_index == 0);
    CHECK(right->column_index == 2);
    REQUIRE(filter.children[0]->type == T::NESTED_LOOP_JOIN);
    CHECK(
      filter.children[0]->Cast<sirius::op::sirius_physical_nested_loop_join>().conditions.empty());
  }
  con.Rollback();
}

TEST_CASE("a lowered runtime filter needs its scan under the probe input of its join",
          "[plan][lower_plan]")
{
  using namespace sirius;
  using T = sirius::op::SiriusPhysicalOperatorType;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  duckdb::Connection con(sirius::test::g_integration_env->make_connection());
  auto const data =
    (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet").string();
  ScanSplit line_splits[]  = {{data + "/lineitem.parquet", 0, 100}};
  ScanSplit order_splits[] = {{data + "/orders.parquet", 0, 100}};
  Field line_fields[]      = {{"l_orderkey", DataType::int64, true},
                              {"l_shipmode", DataType::string, true},
                              {"l_discount", DataType::float64, true}};
  Field order_fields[]     = {{"o_orderkey", DataType::int64, true},
                              {"o_clerk", DataType::string, true},
                              {"o_totalprice", DataType::float64, true}};
  auto const lines         = [&](std::span<const RuntimeFilter> filters) {
    return PlanNode::scan_parquet_splits(
             "lineitem", line_splits, Schema::create(line_fields).value(), filters)
      .value();
  };
  auto const orders = [&](std::span<const RuntimeFilter> filters) {
    return PlanNode::scan_parquet_splits(
             "orders", order_splits, Schema::create(order_fields).value(), filters)
      .value();
  };
  auto const one   = WorkerSet::create("all", 1).value();
  auto const root  = WorkerSet::create("root", 1).value();
  auto const whole = [&](const PlanNode& body) {
    return Plan::create_instance(one.at(0), body.output("result").value()).value();
  };
  instance_bindings bindings;
  bindings.worker_ranks = {{"all", {0}}, {"root", {0}}};
  // The operators are built, and a filter refused, when the fragment is.
  auto const build = [&](const sirius::plan::lowered_instance& lowered) {
    return lowered.spec.operators(*con.context);
  };
  auto const refused = [&](const Plan& plan, const std::string& message) {
    auto const lowered = lower_instance_plan(*plan.c_plan(), bindings);
    CHECK_THROWS_AS(build(lowered), sirius::invalid_input_exception);
    CHECK_THROWS_WITH(build(lowered), ContainsSubstring(message));
  };
  std::size_t key[]        = {0};
  std::size_t text_key[]   = {1};
  std::size_t number_key[] = {2};
  // The scan end of a filter states that it waits for the build input; the join end states none.
  RuntimeFilter on_key[]    = {{7, 0, FilterWait::build}};
  RuntimeFilter on_text[]   = {{7, 1, FilterWait::build}};
  RuntimeFilter on_number[] = {{7, 2, FilterWait::build}};
  RuntimeFilter never[]     = {{7, 0, FilterWait::never}};
  RuntimeFilter built[]     = {{7, 0}};

  con.BeginTransaction();
  // The scan under the join's probe input applies the filter the join builds.
  auto const body = build(lower_instance_plan(
    *whole(lines(on_key)
             .hash_join(orders({}), JoinType::left_semi, key, key, {.filters = built})
             .value())
       .c_plan(),
    bindings));
  REQUIRE(body->type == T::HASH_JOIN);
  CHECK(body->Cast<sirius::op::sirius_physical_hash_join>().publishes_dynamic_filters());
  CHECK(body->children[0]->children[0]->children[0]->type == T::DYNAMIC_FILTER);
  // The scan makes no task before the join's build input is complete, and sends the task
  // creator on to that input meanwhile.
  auto& scan = *body->children[0]->children[0]->children[0]->children[0];
  REQUIRE(scan.type == T::GPU_SCAN);
  auto const waiting = scan.get_next_task_hint();
  REQUIRE(waiting.has_value());
  CHECK(waiting->hint == sirius::op::TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(waiting->producer == body->children[1].get());
  CHECK(scan.get_next_task_input_data() == nullptr);
  body->children[1]->finalize_operator();
  auto const ready = scan.get_next_task_hint();
  REQUIRE(ready.has_value());
  CHECK(ready->hint == sirius::op::TaskCreationHint::READY);
  // A scan that states FilterWait::never is under the endpoint as well and waits for nothing:
  // it is the engine's scan, ready before the join's build input is complete.
  auto const eager = build(lower_instance_plan(
    *whole(lines(never)
             .hash_join(orders({}), JoinType::left_semi, key, key, {.filters = built})
             .value())
       .c_plan(),
    bindings));
  REQUIRE(eager->type == T::HASH_JOIN);
  CHECK(eager->Cast<sirius::op::sirius_physical_hash_join>().publishes_dynamic_filters());
  REQUIRE(eager->children[0]->children[0]->children[0]->type == T::DYNAMIC_FILTER);
  auto& eager_scan = *eager->children[0]->children[0]->children[0]->children[0];
  REQUIRE(eager_scan.type == T::GPU_SCAN);
  auto const at_once = eager_scan.get_next_task_hint();
  REQUIRE(at_once.has_value());
  CHECK(at_once->hint == sirius::op::TaskCreationHint::READY);
  // A join without a filter publishes none, and its scan has no endpoint.
  auto const plain = build(lower_instance_plan(
    *whole(lines({}).hash_join(orders({}), JoinType::inner, key, key).value()).c_plan(), bindings));
  CHECK_FALSE(plain->Cast<sirius::op::sirius_physical_hash_join>().publishes_dynamic_filters());
  CHECK(plain->children[0]->children[0]->children[0]->type == T::GPU_SCAN);

  // No join builds the filter the scan applies.
  refused(whole(lines(on_key)), "a scan applies runtime filter 7");
  refused(whole(lines(on_key).hash_join(orders({}), JoinType::inner, key, key).value()),
          "a scan applies runtime filter 7");
  // The join builds a filter that no scan applies, or one under its build input.
  refused(
    whole(lines({}).hash_join(orders({}), JoinType::inner, key, key, {.filters = built}).value()),
    "a hash join builds runtime filter 7");
  refused(
    whole(
      lines({}).hash_join(orders(on_key), JoinType::inner, key, key, {.filters = built}).value()),
    "a hash join builds runtime filter 7");
  // A Float64 key has no filter, and a filter is applied to a column of its key's type.
  refused(
    whole(lines(on_number)
            .hash_join(orders({}), JoinType::inner, number_key, number_key, {.filters = built})
            .value()),
    "Int64, Int32, Date32 and String keys");
  refused(
    whole(
      lines(on_text).hash_join(orders({}), JoinType::inner, key, key, {.filters = built}).value()),
    "a scan column whose type is not that of key 'o_orderkey'");
  CHECK_NOTHROW(build(lower_instance_plan(
    *whole(lines(on_text)
             .hash_join(orders({}), JoinType::inner, text_key, text_key, {.filters = built})
             .value())
       .c_plan(),
    bindings)));

  con.Rollback();

  // S1 sends the lines its scan filters to S2, whose join probes with them. An exchange source
  // is built by its fragment, which declares it.
  auto const sender = [&](std::span<const RuntimeFilter> filters, const WorkerSet& to) {
    return Plan::create_instance(one.at(0),
                                 lines(filters).exchange_sink(1, Exchange::gather(to)).value())
      .value();
  };
  auto const receiver = [&](std::span<const RuntimeFilter> filters, std::uint32_t exchange) {
    return Plan::create_instance(
             root.at(0),
             PlanNode::exchange_source(exchange, lines({}).schema(), Exchange::gather(root), one)
               .value()
               .hash_join(orders({}), JoinType::left_semi, key, key, {.filters = filters})
               .value()
               .output("result")
               .value())
      .value();
  };
  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  loopback_workers ranks(
    2, *sirius_ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0));
  bindings.service = ranks.all[0].service;
  bindings.query   = 21;
  /// Builds the two stages as one fragment of rank 0, whose operators @p check sees.
  auto const build_both =
    [&](const Plan& s1,
        const Plan& s2,
        const std::function<void(sirius::op::sirius_physical_operator&)>& check = {}) {
      const sirius_plan* stages[] = {s1.c_plan(), s2.c_plan()};
      build_stages(con, bindings, stages, check);
    };
  // An id names a filter of one stage: the join of S2 builds no filter for the scan of S1.
  CHECK_THROWS_WITH(build_both(sender(on_key, root), receiver(built, 1)),
                    ContainsSubstring("a scan applies runtime filter 7"));
  // The bindings were declared before the ranks: their service must not outlive its fabric.
  bindings.service.reset();
}
