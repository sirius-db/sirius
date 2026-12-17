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

#include "exchange/exchange_service.hpp"
#include "exchange/loopback_fabric.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "sirius_context.hpp"
#include "sirius_engine.hpp"
#include "sirius_interface.hpp"
#include "utils/sirius_test_env.hpp"

#include <catch.hpp>
#include <duckdb/main/prepared_statement_data.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;
using sirius::exchange::make_stream_id;
using sirius::exchange::stream_id;
using sirius::op::exchange_spec;
using sirius::test::exchange_utils::frame_ring;
using sirius::test::exchange_utils::loopback_hub;
using plan = duckdb::unique_ptr<sirius::op::sirius_physical_operator>;

struct exchange_plans {
  duckdb::Connection con         = sirius::test::g_integration_env->make_connection();
  duckdb::ClientContext& context = *con.context;
  duckdb::SiriusContext& runtime =
    *context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  cucascade::memory::memory_space& gpu =
    *runtime.get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  loopback_hub hub{1};
  frame_ring send{4, 64 << 10};
  frame_ring recv{8, 64 << 10};
  std::unique_ptr<sirius::exchange::fabric> fabric = hub.attach(0, send, recv);
  std::shared_ptr<sirius::exchange::exchange_service> service =
    std::make_shared<sirius::exchange::exchange_service>(*fabric, send, recv, gpu, nullptr);
  duckdb::vector<duckdb::LogicalType> types{duckdb::LogicalType::INTEGER};

  plan values(bool empty)
  {
    REQUIRE_FALSE(con.Query("SET gpu_execution = false")->HasError());
    auto rows = con.Query(empty ? "SELECT 1 WHERE false" : "VALUES (13), (-7), (13)");
    REQUIRE_FALSE(rows->HasError());
    auto const count = rows->RowCount();
    return duckdb::make_uniq<sirius::op::sirius_physical_gpu_values>(
      sirius::from_duckdb_vec(types),
      count,
      duckdb::optionally_owned_ptr<duckdb::ColumnDataCollection>(rows->TakeCollection()));
  }

  plan sink(stream_id stream, plan input)
  {
    auto out = duckdb::make_uniq<sirius::op::sirius_physical_exchange_sink>(
      input->types, 0, service, stream, exchange_spec{.routing = exchange_spec::mode::gather});
    out->children.push_back(std::move(input));
    return out;
  }

  plan source(stream_id stream, bool emit_empty_batch = true)
  {
    auto in = duckdb::make_uniq<sirius::op::sirius_physical_exchange_source>(
      sirius::from_duckdb_vec(types),
      0,
      service,
      stream,
      std::set<sirius::exchange::worker_t>{0},
      false);
    in->set_query_lifecycle(runtime.get_query_lifecycle_registry());
    if (emit_empty_batch) { in->set_memory_space(gpu); }
    return in;
  }

  // Each plan has its own execution window. Bound a lost kickoff or completion signal
  // without leaving a background execution accessing the window after test teardown.
  template <typename Check>
  void run(plan root, Check check)
  {
    duckdb::SiriusContext::StandaloneQueryScope window(runtime, context, "exchange_plan_ends");
    {
      sirius::sirius_engine engine(context, window.query_id());
      engine.initialize(std::move(root));
      {
        std::jthread watchdog([&window](std::stop_token stop) {
          std::mutex mutex;
          std::unique_lock lock(mutex);
          std::condition_variable_any changed;
          changed.wait_for(lock, stop, 30s, [] { return false; });
          if (!stop.stop_requested()) {
            window.report_failure(
              std::make_exception_ptr(std::runtime_error("exchange plan timed out")));
          }
        });
        engine.execute();
      }
      check(engine);
    }
    std::move(window).finish();
  }

  void publish(plan root, std::size_t expected_tasks)
  {
    run(std::move(root), [&](sirius::sirius_engine& engine) {
      auto const pipeline = engine.sirius_physical_plan->get_pipeline();
      REQUIRE(pipeline);
      CHECK(pipeline->is_query_terminal());
      CHECK(pipeline->is_pipeline_finished());
      CHECK(pipeline->get_tasks_completed() == expected_tasks);
    });
  }

  std::vector<std::int32_t> collect(plan input,
                                    std::optional<std::size_t> paired_tasks = std::nullopt)
  {
    auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
      duckdb::StatementType::SELECT_STATEMENT);
    prepared->types = types;
    prepared->names.emplace_back("v");
    sirius::sirius_prepared_statement_data statement(std::move(prepared), std::move(input));
    auto collector =
      duckdb::make_uniq<sirius::op::sirius_physical_materialized_collector>(statement, context);
    std::vector<std::int32_t> rows;
    run(std::move(collector), [&](sirius::sirius_engine& engine) {
      auto& receiver = *statement.sirius_physical_plan;
      REQUIRE(receiver.get_pipeline());
      CHECK(receiver.get_pipeline()->get_tasks_completed() == 1);
      if (paired_tasks.has_value()) {
        REQUIRE(receiver.children.size() == 1);
        auto const producer = receiver.children.front()->get_pipeline();
        REQUIRE(producer);
        CHECK_FALSE(producer->is_query_terminal());
        CHECK(producer->is_pipeline_finished());
        CHECK(producer->get_tasks_completed() == *paired_tasks);
        auto const consumers = producer->get_output_consumers();
        REQUIRE(consumers.size() == 1);
        CHECK(consumers.front() == &receiver);
      }
      auto result = engine.get_result();
      REQUIRE_FALSE(result->HasError());
      for (duckdb::idx_t i = 0; i < result->RowCount(); ++i) {
        rows.push_back(result->Collection().GetValue(0, i).GetValue<std::int32_t>());
      }
    });
    std::sort(rows.begin(), rows.end());
    return rows;
  }
};

TEST_CASE_METHOD(exchange_plans,
                 "independent exchange plans consume an already closed stream",
                 "[integration][exchange][plan_ends]")
{
  auto const empty = GENERATE(false, true);
  CAPTURE(empty);
  auto const first  = make_stream_id(1, 1);
  auto const second = make_stream_id(1, 2);
  // Self-delivery is synchronous. Data and EOS precede even the next source's attachment.
  publish(sink(first, values(empty)), 1);
  auto const expected = empty ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{-7, 13, 13};
  SECTION("a result collector reads the first stream")
  {
    CHECK(collect(source(first)) == expected);
  }
  SECTION("a middle plan starts and ends at an exchange")
  {
    // Without a synthetic empty batch the EOS-only middle plan must finalize its
    // sink and signal completion from the task creator, with no GPU task epilogue.
    publish(sink(second, source(first, /*emit_empty_batch=*/false)), empty ? 0 : 1);
    CHECK(collect(source(second)) == expected);
  }
}

TEST_CASE_METHOD(exchange_plans,
                 "a paired exchange feeds the consumer in the same plan",
                 "[integration][exchange][plan_ends]")
{
  auto const stream = make_stream_id(1, 2);
  auto receiver     = source(stream);
  SECTION("a GPU task publishes rows")
  {
    receiver->children.push_back(sink(stream, values(false)));
    CHECK(collect(std::move(receiver), 1) == std::vector<std::int32_t>{-7, 13, 13});
  }
  SECTION("a producer with no GPU task still wakes its downstream consumer")
  {
    auto const upstream = make_stream_id(1, 1);
    service->close(upstream, 0);
    receiver->children.push_back(sink(stream, source(upstream, /*emit_empty_batch=*/false)));
    CHECK(collect(std::move(receiver), 0).empty());
  }
}

}  // namespace
