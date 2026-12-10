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

// Plans whose ends are exchange operators, each run by an engine as one worker of a process: a plan
// with an EXCHANGE_SINK at its root, and a plan whose only source is an EXCHANGE_SOURCE without a
// child. distribute_plan() makes neither: there every sink is the child of its source.

#include "exchange/exchange_service.hpp"
#include "exchange/loopback_fabric.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius_context.hpp"
#include "sirius_engine.hpp"
#include "sirius_interface.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/main/query_result.hpp>
#include <utils/pipeline_conversion_test_utils.hpp>
#include <utils/sirius_test_env.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using sirius::exchange::distributed_query_id;
using sirius::exchange::exchange_service;
using sirius::exchange::make_stream_id;
using sirius::exchange::query_of;
using sirius::exchange::stream_id;
using sirius::op::exchange_spec;
using sirius::op::sirius_physical_exchange_sink;
using sirius::op::sirius_physical_exchange_source;
using sirius::test::exchange_utils::frame_ring;
using sirius::test::exchange_utils::loopback_hub;
using sirius::test::exchange_utils::worker_t;

constexpr std::size_t KiB = std::size_t{1} << 10;

/// Workers in one process, each with an exchange service over the loopback fabric.
struct workers {
  struct one {
    std::unique_ptr<frame_ring> send;
    std::unique_ptr<frame_ring> recv;
    std::unique_ptr<sirius::exchange::fabric> fab;
    std::shared_ptr<exchange_service> service;
  };
  loopback_hub hub;
  std::vector<one> all;

  workers(worker_t world, cucascade::memory::memory_space& gpu) : hub(world), all(world)
  {
    for (worker_t r = 0; r < world; ++r) {
      auto& o   = all[r];
      o.send    = std::make_unique<frame_ring>(4, 64 * KiB);
      o.recv    = std::make_unique<frame_ring>(8, 64 * KiB);
      o.fab     = hub.attach(r, *o.send, *o.recv);
      o.service = std::make_shared<exchange_service>(*o.fab, *o.send, *o.recv, gpu, nullptr);
    }
  }
  ~workers()
  {
    for (auto& o : all) {
      o.service.reset();
    }
  }
};

std::vector<std::string> sorted_rows(duckdb::QueryResult& result)
{
  std::vector<std::string> rows;
  for (auto& chunk : result.Collection().Chunks()) {
    for (duckdb::idx_t row = 0; row < chunk.size(); ++row) {
      std::string line;
      for (duckdb::idx_t column = 0; column < chunk.ColumnCount(); ++column) {
        line += chunk.GetValue(column, row).ToString() + "|";
      }
      rows.push_back(std::move(line));
    }
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

/// Aborts @p query on @p service unless destroyed within a minute, so a plan that waits for a row
/// or an end that was lost fails instead of hanging the test.
struct abort_after_a_minute {
  std::promise<void> done;
  std::future<void> watch;

  abort_after_a_minute(std::shared_ptr<exchange_service> service, distributed_query_id query)
    : watch(std::async(
        std::launch::async, [service = std::move(service), query, finished = done.get_future()] {
          if (finished.wait_for(std::chrono::minutes{1}) != std::future_status::ready) {
            service->abort(query, "the test's plan waited a minute for its senders");
          }
        }))
  {
  }
  ~abort_after_a_minute() { done.set_value(); }
};

/// One engine, and `lineitem`: about 150,000 rows of (l_orderkey BIGINT, l_linenumber BIGINT,
/// l_extendedprice DECIMAL(15,2)) read from Parquet.
struct fixture {
  std::unique_ptr<duckdb::Connection> con;
  std::string lineitem;

  fixture()
  {
    REQUIRE(sirius::test::g_integration_env != nullptr);
    if (!sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->resume();
    }
    con = std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
    auto const parquet = std::filesystem::path(SIRIUS_PROJECT_ROOT) /
                         "test/cpp/integration/data/parquet/lineitem.parquet";
    REQUIRE(std::filesystem::exists(parquet));
    lineitem = "(SELECT l_orderkey, l_linenumber, l_extendedprice FROM read_parquet('" +
               parquet.string() + "') WHERE l_orderkey % 4 = 0)";
  }

  [[nodiscard]] static duckdb::vector<duckdb::LogicalType> lineitem_types()
  {
    return {duckdb::LogicalType::BIGINT,
            duckdb::LogicalType::BIGINT,
            duckdb::LogicalType::DECIMAL(15, 2)};
  }

  [[nodiscard]] duckdb::SiriusContext& sirius() const
  {
    return *con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  }

  [[nodiscard]] cucascade::memory::memory_space& gpu() const
  {
    return *sirius().get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  }

  /// What @p sql returns in one process, for the plans' answer to equal.
  [[nodiscard]] std::vector<std::string> answer(std::string const& sql) const
  {
    auto result = con->Query(sql);
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->RowCount() > 0);
    return sorted_rows(*result);
  }

  /// Runs the plan of @p sql under an EXCHANGE_SINK of @p spec on @p stream, the plan's root.
  void send(std::string const& sql,
            std::shared_ptr<exchange_service> const& service,
            stream_id stream,
            exchange_spec spec) const
  {
    auto& context = *con->context;
    duckdb::SiriusContext::StandaloneQueryScope window(sirius(), context, "exchange_plan_ends");
    auto bound = sirius::test::sql_plan_source(sql)(context);
    sirius::planner::sirius_physical_plan_generator generator(context);
    // The sink sends cuDF batches; no DuckDB host exporter reads this plan.
    generator.contract_provenance.host_export_available = false;
    auto subtree = generator.create_plan(std::move(bound.plan));
    auto sink    = duckdb::make_uniq<sirius_physical_exchange_sink>(
      subtree->types, subtree->estimated_cardinality, service, stream, std::move(spec));
    if (subtree->has_physical_overrides()) {
      sink->set_physical_types(subtree->get_physical_types());
    }
    sink->children.push_back(std::move(subtree));
    auto const* root = sink.get();

    sirius::sirius_engine engine(context, window.query_id());
    engine.initialize(std::move(sink));
    // execute() returns when a query-terminal pipeline ends; without one it would not return.
    REQUIRE(std::ranges::any_of(engine.sirius_pipelines, [&](auto const& pipeline) {
      return pipeline->get_sink().get() == root && pipeline->is_query_terminal();
    }));
    engine.execute();
    REQUIRE(service->wait_sent(query_of(stream), std::chrono::minutes{1}));
    std::move(window).finish();
  }

  /// Runs a plan whose only source is an EXCHANGE_SOURCE of @p stream without a child, and
  /// returns the rows it read from @p sender_count workers.
  [[nodiscard]] std::vector<std::string> receive(std::shared_ptr<exchange_service> const& service,
                                                 stream_id stream,
                                                 std::size_t sender_count) const
  {
    auto& context = *con->context;
    duckdb::SiriusContext::StandaloneQueryScope window(sirius(), context, "exchange_plan_ends");
    auto const types = lineitem_types();
    auto source      = sirius_physical_exchange_source::with_sender_count(
      sirius::from_duckdb_vec(types), 0, service, stream, sender_count, false);
    source->set_query_lifecycle(sirius().get_query_lifecycle_registry());
    source->set_memory_space(gpu());

    auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
      duckdb::StatementType::SELECT_STATEMENT);
    prepared->types = types;
    for (std::size_t i = 0; i < types.size(); ++i) {
      prepared->names.emplace_back("col_" + std::to_string(i));
    }
    auto plan = duckdb::make_shared_ptr<sirius::sirius_prepared_statement_data>(
      std::move(prepared),
      duckdb::unique_ptr<sirius::op::sirius_physical_operator>(source.release()));

    sirius::sirius_engine engine(context, window.query_id());
    engine.initialize(
      duckdb::make_uniq_base<sirius::op::sirius_physical_result_collector,
                             sirius::op::sirius_physical_materialized_collector>(*plan, context));
    {
      abort_after_a_minute const guard(service, query_of(stream));
      engine.execute();
    }
    auto result = engine.get_result();
    std::move(window).finish();
    REQUIRE_FALSE(result->HasError());
    return sorted_rows(*result);
  }

  /// Runs @p body in a transaction, as planning needs, and rolls it back.
  template <typename Body>
  void in_transaction(Body&& body)
  {
    con->BeginTransaction();
    try {
      body();
    } catch (...) {
      con->Rollback();
      throw;
    }
    con->Rollback();
  }
};

}  // namespace

TEST_CASE_METHOD(fixture,
                 "a plan that ends in an exchange sink feeds a plan that starts at an exchange "
                 "source",
                 "[exchange][plan_ends]")
{
  auto const sql      = "SELECT * FROM " + lineitem;
  auto const expected = answer(sql);
  workers c(2, gpu());
  auto const stream = make_stream_id(/*query=*/3, 1);
  exchange_spec to_worker_1;
  to_worker_1.routing = exchange_spec::mode::gather;
  to_worker_1.target  = 1;
  in_transaction([&] {
    send(sql, c.all[0].service, stream, to_worker_1);
    // The stream ended before this plan's query starts: only the start of the query schedules
    // its source.
    CHECK(receive(c.all[1].service, stream, /*sender_count=*/1) == expected);
  });
}
