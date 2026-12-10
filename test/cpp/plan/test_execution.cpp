// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// The plans of TPC-H queries 6 and 1 handed to an execution in the orders a host can get them
// in, and run as one fragment on the one rank of a loopback exchange; the same plans run as a
// fragment each, and a plan that arrives after the others were fused; what an execution
// refuses; and where it ends on the exchange. The rows are compared with DuckDB's on the CPU.

#include "exchange/loopback_workers.hpp"
#include "plan/execution.hpp"
#include "plan/prepare.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"
#include "tpch_plan_queries.hpp"

#include <catch.hpp>
#include <catch2/catch_approx.hpp>
#include <duckdb.hpp>
#include <sirius/plan/plan.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <future>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using sirius::exec::group_membership;
using sirius::plan::execution;
using sirius::plan::execution_bindings;
using sirius::plan::run_unit;
using sirius::test::exchange_utils::loopback_workers;
using sirius::test::exchange_utils::next_group_id;
using namespace std::chrono_literals;

namespace {

using namespace sirius::test::tpch_plans;  // NOLINT

/// The GPU space of the engine of @p con, which the ranks of a loopback exchange share.
cucascade::memory::memory_space& gpu_of(duckdb::Connection& con)
{
  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  return *sirius_ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
}

/// The bindings of rank @p rank of @p ranks for execution @p id. Rank @p to gets every
/// partition of @p edges.
execution_bindings bindings_of(loopback_workers& ranks,
                               std::string id,
                               const std::vector<std::uint32_t>& edges,
                               sirius::exchange::worker_t rank = 0,
                               sirius::exchange::worker_t to   = 0)
{
  execution_bindings bindings;
  for (auto edge : edges) {
    bindings.edge_ranks[edge] = {to};
  }
  bindings.service      = ranks.all[rank].service;
  bindings.execution_id = std::move(id);
  return bindings;
}

/// The exchange's number for the execution of @p plans under @p bindings.
std::uint64_t query_of(const std::vector<sirius::Plan>& plans, const execution_bindings& bindings)
{
  std::vector<const sirius_plan*> handles;
  for (const auto& plan : plans) {
    handles.push_back(plan.c_plan());
  }
  auto result = sirius::plan::prepare(handles, bindings);
  REQUIRE(std::holds_alternative<sirius::plan::prepared>(result));
  return std::get<sirius::plan::prepared>(result).spec.edges.value().query;
}

/// Waits for @p run. Should it still wait after two minutes, aborts execution @p query, so a
/// lost row or end fails the test instead of hanging it.
void wait_within_two_minutes(execution& run,
                             sirius::exchange::exchange_service& service,
                             std::uint64_t query)
{
  auto waited = std::async(std::launch::async, [&] { run.wait(); });
  if (waited.wait_for(std::chrono::minutes{2}) != std::future_status::ready) {
    service.abort(query, "the test's execution waited two minutes for its own plans");
  }
  waited.get();
}

/// A query group of its own for an execution. Its deadline ends a run that would hang.
group_membership own_group() { return group_membership{next_group_id(), {1, 2min}}; }

template <class Predicate>
bool await(Predicate done)
{
  auto const end = std::chrono::steady_clock::now() + 10s;
  while (!done() && std::chrono::steady_clock::now() < end) {
    std::this_thread::sleep_for(1ms);
  }
  return done();
}

/// The one rank of a loopback exchange in the test engine.
struct one_rank {
  one_rank()
    : con(engine_connection()),
      runtime(con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state")),
      ranks(1, gpu_of(con))
  {
  }

  [[nodiscard]] sirius::exchange::exchange_service& service() { return *ranks.all[0].service; }

  /// The group of an execution has ended, and execution @p query has ended on the exchange.
  void check_ended(std::uint64_t query)
  {
    CHECK(service().has_retired(query));
    CHECK(runtime->query_groups().live_groups() == 0);
    CHECK(runtime->admission_counts().active_queries == 0);
  }

  duckdb::Connection con;
  duckdb::shared_ptr<duckdb::SiriusContext> runtime;
  loopback_workers ranks;
};

/// Adds @p plans to an execution in the order @p order, on the one rank of a loopback
/// exchange, which gets every partition of @p edges, and returns the rows of the result. The
/// execution alone holds the plans when it completes. With @p group the execution's fragments
/// join it, and the execution has ended on the exchange when the wait is over.
std::vector<std::vector<duckdb::Value>> run_execution(
  std::vector<sirius::Plan> plans,
  const std::vector<std::size_t>& order,
  const std::vector<std::uint32_t>& edges,
  const std::string& id,
  std::optional<group_membership> group = std::nullopt,
  run_unit unit                         = run_unit::fused)
{
  one_rank rank;
  auto bindings    = bindings_of(rank.ranks, id, edges);
  bindings.group   = group;
  auto const query = query_of(plans, bindings);

  std::vector<std::vector<duckdb::Value>> rows;
  rank.con.BeginTransaction();
  {
    execution run(*rank.con.context, bindings, unit);
    for (auto index : order) {
      auto const refused = run.add(*plans[index].c_plan());
      if (refused) { FAIL(refused->node << ": " << refused->reason); }
    }
    plans.clear();
    auto const refused = run.complete();
    if (refused) { FAIL(refused->node << ": " << refused->reason); }
    wait_within_two_minutes(run, rank.service(), query);
    if (group) { rank.check_ended(query); }
    rows = rows_of(*run.take_result());
  }
  rank.con.Rollback();
  return rows;
}

sirius::Plan sending(const sirius::PlanNode& rows, const sirius::Port& port)
{
  return sirius::Plan::from_root(rows.exchange_sink(port).value()).value();
}

/// The one partition of the edge of @p port, whose rows have @p schema.
sirius::PlanNode reading(const sirius::Schema& schema, const sirius::Port& port)
{
  return sirius::PlanNode::exchange_source(schema, port, 0).value();
}

/// The plans of query 1 on one process: the scan with the partial aggregates, hashed on the
/// keys to the final aggregates, gathered to the sort that has the result.
std::vector<sirius::Plan> q1_plans()
{
  using namespace sirius;
  Port hashed{1, PartitionScheme::hash, HashFunction::murmur3, {0, 1}, 1, 1};
  auto const partial = q1_partial({share_of(tpch().lineitem(), 0, 1)});
  auto states        = hashed;
  states.states      = q1_states();
  auto const finals  = q1_final(reading(partial.schema(), states));
  std::vector<Plan> plans;
  plans.push_back(sending(partial, hashed));
  plans.push_back(sending(finals, Port{2}));
  plans.push_back(
    Plan::from_root(q1_sorted(reading(finals.schema(), Port{2})).output("result").value()).value());
  return plans;
}

/// The plans of query 6 on one process: the scan with the partial sum, which @p splits state,
/// gathered to the final sum that has the result.
std::vector<sirius::Plan> q6_plans(std::vector<sirius::ScanSplit> splits)
{
  using namespace sirius;
  auto const partial = q6_partial(std::move(splits));
  Port states{1};
  states.states = q6_states();
  std::vector<Plan> plans;
  plans.push_back(sending(partial, Port{1}));
  plans.push_back(
    Plan::from_root(q6_final(reading(partial.schema(), states)).output("result").value()).value());
  return plans;
}

/// The Int64 column @p column of the file @p path of @p table.
sirius::PlanNode keys_of(const char* table, const std::string& path, const char* column)
{
  using namespace sirius;
  Field columns[] = {{column, DataType::int64, true}};
  std::vector<ScanSplit> splits{share_of(path, 0, 1)};
  return PlanNode::scan_parquet_splits(table, splits, Schema::create(columns).value()).value();
}

}  // namespace

TEST_CASE("TPC-H query 6 as an execution given its reader first returns DuckDB's row",
          "[plan][execution]")
{
  auto const rows =
    run_execution(q6_plans({share_of(tpch().lineitem(), 0, 1)}), {1, 0}, {1}, "q6 reader first");
  REQUIRE(rows.size() == 1);
  CHECK(rows[0][0].GetValue<double>() == Catch::Approx(q6_expected()).epsilon(1e-9));
}

TEST_CASE("TPC-H query 1 as an execution returns DuckDB's rows in whatever order its plans come",
          "[plan][execution]")
{
  auto const expected = q1_expected();
  REQUIRE(expected.size() == 4);
  check_rows(run_execution(q1_plans(), {0, 1, 2}, {1, 2}, "q1 senders first"), expected);
  check_rows(run_execution(q1_plans(), {2, 1, 0}, {1, 2}, "q1 reversed"), expected);
  check_rows(run_execution(q1_plans(), {1, 2, 0}, {1, 2}, "q1 shuffled"), expected);
}

TEST_CASE("an execution returns the node the engine cannot run from complete()",
          "[plan][execution]")
{
  using namespace sirius;
  auto con = engine_connection();
  // The engine builds a join from its right input, and this one leaves the side open.
  auto const lines  = keys_of("lineitem", tpch().lineitem(), "l_orderkey");
  auto const orders = keys_of("orders", tpch().orders(), "o_orderkey");
  std::size_t key[] = {0};
  auto const joined =
    Plan::from_root(lines.hash_join(orders, JoinType::inner, JoinBuildSide::auto_, key, key)
                      .value()
                      .output("result")
                      .value())
      .value();

  con.BeginTransaction();
  {
    execution run(*con.context, execution_bindings{});
    run.add(*joined.c_plan());
    auto const refused = run.complete();
    REQUIRE(refused.has_value());
    CHECK(refused->node == "HashJoin");
    CHECK_FALSE(refused->reason.empty());
    // The execution takes no further plan and cannot run.
    CHECK_THROWS_AS(run.add(*joined.c_plan()), sirius::invalid_input_exception);
    CHECK_THROWS_AS((void)run.complete(), sirius::invalid_input_exception);
    CHECK_THROWS_AS(run.wait(), sirius::invalid_input_exception);
    CHECK_THROWS_AS(run.take_result(), sirius::invalid_input_exception);
  }
  con.Rollback();
}

TEST_CASE("an execution refuses a plan after complete() and a run before it", "[plan][execution]")
{
  using namespace sirius;
  auto con = engine_connection();
  // The fragments of a run per plan are the members of a query group.
  CHECK_THROWS_WITH(execution(*con.context, execution_bindings{}, run_unit::per_plan),
                    ContainsSubstring("needs a query group"));
  // One plan without a port: the bindings name no rank and no exchange.
  auto const whole =
    Plan::from_root(
      q6_final(q6_partial({share_of(tpch().lineitem(), 0, 1)})).output("result").value())
      .value();
  con.BeginTransaction();
  {
    execution run(*con.context, execution_bindings{});
    CHECK_THROWS_AS(run.wait(), sirius::invalid_input_exception);
    CHECK_THROWS_AS(run.take_result(), sirius::invalid_input_exception);
    // Without a plan the execution stays open.
    CHECK_THROWS_AS((void)run.complete(), sirius::invalid_input_exception);
    run.add(*whole.c_plan());
    CHECK_FALSE(run.complete().has_value());
    // A late plan runs in the query group of the bindings, which state none.
    CHECK_THROWS_WITH(run.add(*whole.c_plan()), ContainsSubstring("needs a query group"));
    CHECK_THROWS_AS((void)run.complete(), sirius::invalid_input_exception);
    CHECK_THROWS_AS(run.take_result(), sirius::invalid_input_exception);
    run.wait();
    auto const rows = rows_of(*run.take_result());
    REQUIRE(rows.size() == 1);
    CHECK(rows[0][0].GetValue<double>() == Catch::Approx(q6_expected()).epsilon(1e-9));
    CHECK_THROWS_AS(run.take_result(), sirius::invalid_input_exception);
  }
  {
    // What the caller got wrong is thrown, not returned: two plans with a result.
    execution run(*con.context, execution_bindings{});
    run.add(*whole.c_plan());
    run.add(*whole.c_plan());
    CHECK_THROWS_AS((void)run.complete(), sirius::invalid_input_exception);
    CHECK_THROWS_WITH(run.add(*whole.c_plan()), ContainsSubstring("takes no further plan"));
    CHECK_THROWS_AS(run.wait(), sirius::invalid_input_exception);
  }
  con.Rollback();
}

TEST_CASE("an execution refuses a sink and a source of one edge that state different contracts",
          "[plan][execution]")
{
  using namespace sirius;
  auto con = engine_connection();
  loopback_workers ranks(1, gpu_of(con));
  auto const partial = q6_partial({share_of(tpch().lineitem(), 0, 1)});
  // The sink states one sender, and the source waits for two.
  Port two_senders{1, PartitionScheme::single, std::nullopt, {}, 1, 2};
  two_senders.states = q6_states();
  auto const sender  = sending(partial, Port{1});
  auto const reader =
    Plan::from_root(q6_final(reading(partial.schema(), two_senders)).output("result").value())
      .value();

  con.BeginTransaction();
  {
    execution run(*con.context, bindings_of(ranks, "two contracts", {1}));
    run.add(*reader.c_plan());
    run.add(*sender.c_plan());
    CHECK_THROWS_WITH((void)run.complete(),
                      ContainsSubstring("edge 1") && ContainsSubstring("1 senders") &&
                        ContainsSubstring("source 2"));
    CHECK_THROWS_AS(run.wait(), sirius::invalid_input_exception);
  }
  con.Rollback();
}

TEST_CASE("an execution does not compare the ends of an edge that another process holds",
          "[plan][execution]")
{
  using namespace sirius;
  auto con = engine_connection();
  loopback_workers ranks(2, gpu_of(con));
  auto const partial = q6_partial({share_of(tpch().lineitem(), 0, 1)});
  // Rank 0 holds the sink and rank 1 the source, which states another contract: no process
  // holds both ends, so neither execution can tell.
  Port two_senders{1, PartitionScheme::single, std::nullopt, {}, 1, 2};
  two_senders.states = q6_states();
  auto const sender  = sending(partial, Port{1});
  auto const reader =
    Plan::from_root(q6_final(reading(partial.schema(), two_senders)).output("result").value())
      .value();

  con.BeginTransaction();
  {
    execution sends(*con.context, bindings_of(ranks, "two processes", {1}, 0, 1));
    sends.add(*sender.c_plan());
    CHECK_FALSE(sends.complete().has_value());
  }
  {
    execution reads(*con.context, bindings_of(ranks, "two processes", {}, 1));
    reads.add(*reader.c_plan());
    CHECK_FALSE(reads.complete().has_value());
  }
  con.Rollback();
}

TEST_CASE("an execution ends on the exchange when its run is over", "[plan][execution]")
{
  auto con = engine_connection();
  loopback_workers ranks(1, gpu_of(con));
  auto& service = *ranks.all[0].service;

  con.BeginTransaction();
  {
    auto plans          = q6_plans({share_of(tpch().lineitem(), 0, 1)});
    auto const bindings = bindings_of(ranks, "ends after its run", {1});
    auto const query    = query_of(plans, bindings);
    execution run(*con.context, bindings);
    for (const auto& plan : plans) {
      run.add(*plan.c_plan());
    }
    REQUIRE_FALSE(run.complete().has_value());
    CHECK_FALSE(service.has_retired(query));
    wait_within_two_minutes(run, service, query);
    CHECK(service.has_retired(query));
    // The run is over and the execution has ended: a second wait() runs and ends nothing.
    CHECK_THROWS_AS(run.wait(), sirius::invalid_input_exception);
    CHECK(service.has_retired(query));
    CHECK(rows_of(*run.take_result()).size() == 1);
  }
  {
    // A run that fails ends the execution too: the scan's file is not there.
    auto plans          = q6_plans({{"/no/such/lineitem.parquet", 0, 100}});
    auto const bindings = bindings_of(ranks, "ends after a failed run", {1});
    auto const query    = query_of(plans, bindings);
    execution run(*con.context, bindings);
    for (const auto& plan : plans) {
      run.add(*plan.c_plan());
    }
    REQUIRE_FALSE(run.complete().has_value());
    CHECK_THROWS(wait_within_two_minutes(run, service, query));
    CHECK(service.has_retired(query));
  }
  con.Rollback();
}

TEST_CASE("an execution that is destroyed before its run ends on the exchange", "[plan][execution]")
{
  auto con = engine_connection();
  loopback_workers ranks(1, gpu_of(con));
  auto& service       = *ranks.all[0].service;
  auto plans          = q6_plans({share_of(tpch().lineitem(), 0, 1)});
  auto const bindings = bindings_of(ranks, "ends when destroyed", {1});
  auto const query    = query_of(plans, bindings);

  con.BeginTransaction();
  {
    // Held plans are not ports: an execution that never completed has nothing to end.
    execution open(*con.context, bindings);
    open.add(*plans[0].c_plan());
  }
  CHECK_FALSE(service.has_retired(query));
  {
    execution run(*con.context, bindings);
    for (const auto& plan : plans) {
      run.add(*plan.c_plan());
    }
    REQUIRE_FALSE(run.complete().has_value());
    CHECK_FALSE(service.has_retired(query));
  }
  CHECK(service.has_retired(query));
  con.Rollback();
}

TEST_CASE("the query group of an execution's bindings ends the execution on the exchange",
          "[plan][execution][query_group]")
{
  auto con     = engine_connection();
  auto runtime = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  loopback_workers ranks(1, gpu_of(con));
  auto& service = *ranks.all[0].service;
  auto plans    = q6_plans({share_of(tpch().lineitem(), 0, 1)});
  auto bindings = bindings_of(ranks, "ended by its group", {1});
  // Whatever number of members the host states, the execution's one fragment is the group. The
  // deadline ends a run that would hang.
  bindings.group = group_membership{next_group_id(), {4, 2min}};

  con.BeginTransaction();
  {
    auto const query = query_of(plans, bindings);
    execution run(*con.context, bindings);
    for (const auto& plan : plans) {
      run.add(*plan.c_plan());
    }
    REQUIRE_FALSE(run.complete().has_value());
    CHECK_FALSE(service.has_retired(query));
    wait_within_two_minutes(run, service, query);
    CHECK(service.has_retired(query));
    CHECK(runtime->query_groups().live_groups() == 0);
    CHECK(runtime->admission_counts().active_queries == 0);
    auto const rows = rows_of(*run.take_result());
    REQUIRE(rows.size() == 1);
    CHECK(rows[0][0].GetValue<double>() == Catch::Approx(q6_expected()).epsilon(1e-9));
  }
  {
    // The id of the group ended with it, so it refuses the fragment of another execution. No
    // group ends that execution on the exchange: the execution does.
    bindings.execution_id = "refused by its group";
    auto const query      = query_of(plans, bindings);
    execution run(*con.context, bindings);
    for (const auto& plan : plans) {
      run.add(*plan.c_plan());
    }
    REQUIRE_FALSE(run.complete().has_value());
    CHECK_THROWS_WITH(run.wait(), ContainsSubstring("has ended"));
    CHECK(service.has_retired(query));
  }
  {
    // Destroyed before its run, the fragment never joined its group.
    bindings.execution_id = "never joined its group";
    bindings.group        = group_membership{next_group_id(), {1, 2min}};
    auto const query      = query_of(plans, bindings);
    {
      execution run(*con.context, bindings);
      for (const auto& plan : plans) {
        run.add(*plan.c_plan());
      }
      REQUIRE_FALSE(run.complete().has_value());
      CHECK_FALSE(service.has_retired(query));
    }
    CHECK(service.has_retired(query));
    CHECK(runtime->query_groups().live_groups() == 0);
  }
  con.Rollback();
}

TEST_CASE("an execution that runs each plan as a fragment returns the rows of the fused run",
          "[plan][execution][query_group]")
{
  auto const fused = run_execution(q1_plans(), {2, 1, 0}, {1, 2}, "q1 fused", own_group());
  check_rows(fused, q1_expected());

  // Every fragment is started before its sender: each waits for rows under the group's permit.
  check_rows(run_execution(
               q1_plans(), {2, 1, 0}, {1, 2}, "q1 readers first", own_group(), run_unit::per_plan),
             fused);

  // Every fragment is started before its reader: its rows wait on the exchange.
  check_rows(run_execution(
               q1_plans(), {0, 1, 2}, {1, 2}, "q1 senders first", own_group(), run_unit::per_plan),
             fused);
}

TEST_CASE("a plan added after complete() runs as a fragment in the group of the fused one",
          "[plan][execution][query_group]")
{
  auto const expected = q1_expected();
  for (bool const during_wait : {false, true}) {
    INFO("the late plan is added " << (during_wait ? "during" : "before") << " wait()");
    one_rank rank;
    auto const plans = q1_plans();
    auto bindings    = bindings_of(rank.ranks, during_wait ? "late, waiting" : "late", {1, 2});
    bindings.group   = own_group();
    auto const query = query_of(plans, bindings);
    std::vector<std::vector<duckdb::Value>> rows;
    rank.con.BeginTransaction();
    {
      execution run(*rank.con.context, bindings);
      run.add(*plans[2].c_plan());
      run.add(*plans[1].c_plan());
      REQUIRE_FALSE(run.complete().has_value());
      // The scan, which the fused fragment of the other two plans reads from.
      const sirius_plan& late = *plans[0].c_plan();
      if (during_wait) {
        auto waited = std::async(std::launch::async,
                                 [&] { wait_within_two_minutes(run, rank.service(), query); });
        CHECK(await([&] { return rank.runtime->admission_counts().active_queries == 1; }));
        CHECK_FALSE(run.add(late).has_value());
        waited.get();
      } else {
        CHECK_FALSE(run.add(late).has_value());
        wait_within_two_minutes(run, rank.service(), query);
      }
      rank.check_ended(query);
      rows = rows_of(*run.take_result());
      CHECK_THROWS_WITH(run.add(late), ContainsSubstring("after the execution ended"));
    }
    rank.con.Rollback();
    check_rows(rows, expected);
  }
}

TEST_CASE("a failure of one plan of an execution stops the others, and wait() reports it",
          "[plan][execution][query_group]")
{
  auto const missing =
    (std::filesystem::path(tpch().directory) / "execution_no_such_file.parquet").string();
  {
    one_rank rank;
    // The reader waits for the scan, whose file does not exist.
    auto const plans = q6_plans({{missing, 0, 1024}});
    auto bindings    = bindings_of(rank.ranks, "one plan fails", {1});
    bindings.group   = own_group();
    auto const query = query_of(plans, bindings);
    rank.con.BeginTransaction();
    {
      execution run(*rank.con.context, bindings, run_unit::per_plan);
      CHECK_FALSE(run.add(*plans[1].c_plan()).has_value());
      CHECK_FALSE(run.add(*plans[0].c_plan()).has_value());
      CHECK_FALSE(run.complete().has_value());
      CHECK_THROWS_WITH(wait_within_two_minutes(run, rank.service(), query),
                        ContainsSubstring("execution_no_such_file"));
      rank.check_ended(query);
      CHECK_THROWS_AS(run.take_result(), sirius::invalid_input_exception);
    }
    rank.con.Rollback();
  }
  // The engine admits the next execution.
  auto const rows = run_execution(q6_plans({share_of(tpch().lineitem(), 0, 1)}),
                                  {1, 0},
                                  {1},
                                  "after a failure",
                                  own_group(),
                                  run_unit::per_plan);
  REQUIRE(rows.size() == 1);
  CHECK(rows[0][0].GetValue<double>() == Catch::Approx(q6_expected()).epsilon(1e-9));
}

TEST_CASE("a plan that fails when it is added stops the others, and wait() reports it",
          "[plan][execution][query_group]")
{
  one_rank rank;
  auto const plans = q6_plans({share_of(tpch().lineitem(), 0, 1)});
  auto bindings    = bindings_of(rank.ranks, "fails when added", {1});
  bindings.group   = own_group();
  auto const query = query_of(plans, bindings);
  rank.con.BeginTransaction();
  {
    execution run(*rank.con.context, bindings, run_unit::per_plan);
    CHECK_FALSE(run.add(*plans[1].c_plan()).has_value());
    CHECK_THROWS_WITH(run.add(*plans[1].c_plan()),
                      ContainsSubstring("a second plan with a result"));
    CHECK_FALSE(run.complete().has_value());
    CHECK_THROWS_WITH(wait_within_two_minutes(run, rank.service(), query),
                      ContainsSubstring("a second plan with a result"));
    rank.check_ended(query);
  }
  {
    // A plan whose port states another contract than a plan added before it.
    bindings.execution_id = "another contract when added";
    bindings.group        = own_group();
    sirius::Port two_senders{1, sirius::PartitionScheme::single, std::nullopt, {}, 1, 2};
    execution run(*rank.con.context, bindings, run_unit::per_plan);
    CHECK_FALSE(run.add(*plans[1].c_plan()).has_value());
    auto const sender = sending(q6_partial({share_of(tpch().lineitem(), 0, 1)}), two_senders);
    CHECK_THROWS_WITH(run.add(*sender.c_plan()),
                      ContainsSubstring("edge 1") && ContainsSubstring("senders"));
    CHECK_FALSE(run.complete().has_value());
    CHECK_THROWS_WITH(wait_within_two_minutes(run, rank.service(), query_of(plans, bindings)),
                      ContainsSubstring("edge 1"));
  }
  {
    // A second plan that sends on an edge: each is prepared alone, so the execution sees it.
    bindings.execution_id = "two senders when added";
    bindings.group        = own_group();
    execution run(*rank.con.context, bindings, run_unit::per_plan);
    CHECK_FALSE(run.add(*plans[1].c_plan()).has_value());
    CHECK_FALSE(run.add(*plans[0].c_plan()).has_value());
    CHECK_THROWS_WITH(run.add(*plans[0].c_plan()), ContainsSubstring("two plans send on edge 1"));
  }
  rank.con.Rollback();
  CHECK(rank.runtime->query_groups().live_groups() == 0);
  CHECK(rank.runtime->admission_counts().active_queries == 0);
}

TEST_CASE("a runtime filter whose other end is in another plan is unsupported in a run per plan",
          "[plan][execution][query_group]")
{
  using namespace sirius;
  // The join's plan builds filter 1 from the part keys it reads on edge 1, for the scan of
  // lineitem in the plan that sends on edge 2.
  auto const parts = keys_of("part", tpch().part(), "p_partkey");
  auto const lines = keys_of("lineitem", tpch().lineitem(), "l_partkey")
                       .runtime_filter_source(1, 0, FilterWait::build)
                       .value();
  std::size_t key[] = {0};
  std::vector<Plan> plans;
  plans.push_back(sending(parts, Port{1}));
  plans.push_back(sending(lines, Port{2}));
  plans.push_back(
    Plan::from_root(reading(lines.schema(), Port{2})
                      .hash_join(reading(parts.schema(), Port{1}).runtime_filter_sink(1, 0).value(),
                                 JoinType::inner,
                                 JoinBuildSide::right,
                                 key,
                                 key)
                      .value()
                      .output("result")
                      .value())
      .value());

  one_rank rank;
  auto bindings    = bindings_of(rank.ranks, "filter, fused", {1, 2});
  bindings.group   = own_group();
  auto const query = query_of(plans, bindings);
  rank.con.BeginTransaction();
  {
    // Fused, the filter's two ends are in one fragment.
    execution run(*rank.con.context, bindings);
    for (const auto& plan : plans) {
      run.add(*plan.c_plan());
    }
    CHECK_FALSE(run.complete().has_value());
  }
  CHECK(rank.service().has_retired(query));
  {
    bindings.execution_id = "filter, per plan";
    bindings.group        = own_group();
    auto const alone      = query_of(plans, bindings);
    execution run(*rank.con.context, bindings, run_unit::per_plan);
    CHECK_FALSE(run.add(*plans[0].c_plan()).has_value());
    auto const refused = run.add(*plans[1].c_plan());
    REQUIRE(refused.has_value());
    CHECK(refused->node == "RuntimeFilterSource");
    CHECK_THAT(refused->reason, ContainsSubstring("is not in this fragment"));
    // The execution cannot succeed without the plan: the fragment that runs stops, and wait()
    // says why.
    CHECK_FALSE(run.complete().has_value());
    CHECK_THROWS_WITH(wait_within_two_minutes(run, rank.service(), alone),
                      ContainsSubstring("RuntimeFilterSource"));
    rank.check_ended(alone);
  }
  rank.con.Rollback();
}

TEST_CASE("an execution whose host ended it normally waits without a failure",
          "[plan][execution][query_group]")
{
  one_rank rank;
  auto const plans = q1_plans();
  auto bindings    = bindings_of(rank.ranks, "ended normally", {1, 2});
  bindings.group   = own_group();
  auto const query = query_of(plans, bindings);
  rank.con.BeginTransaction();
  {
    execution run(*rank.con.context, bindings);
    run.add(*plans[2].c_plan());
    run.add(*plans[1].c_plan());
    REQUIRE_FALSE(run.complete().has_value());
    rank.runtime->query_groups().cancel(
      bindings.group->id,
      std::make_exception_ptr(sirius::invalid_input_exception("QUERY_FINISHED")),
      true);
    // The group refuses the plan, which is no failure of an execution that had what it needed.
    CHECK_THROWS_WITH(run.add(*plans[0].c_plan()), ContainsSubstring("has ended"));
    CHECK_NOTHROW(wait_within_two_minutes(run, rank.service(), query));
    CHECK_THROWS_AS(run.take_result(), sirius::invalid_input_exception);
    // No fragment joined the group, so the execution ended itself on the exchange.
    CHECK(rank.service().has_retired(query));
  }
  rank.con.Rollback();
  CHECK(rank.runtime->query_groups().live_groups() == 0);
  CHECK(rank.runtime->admission_counts().active_queries == 0);
}
