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
#include "exchange/inbound.hpp"
#include "exchange/loopback_fabric.hpp"
#include "exchange/protocol.hpp"
#include "exchange/service_test_utils.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "op/sirius_physical_streaming_source.hpp"
#include "sirius_context.hpp"
#include "sirius_engine.hpp"
#include "sirius_interface.hpp"
#include "utils/sirius_test_env.hpp"

#include <catch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <duckdb/main/prepared_statement_data.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;
using sirius::exchange::make_stream_id;
using sirius::exchange::stream_id;
using sirius::exchange::worker_t;
using sirius::op::exchange_spec;
using sirius::test::exchange_utils::frame_ring;
using sirius::test::exchange_utils::loopback_hub;
using sirius::test::exchange_utils::what_of;
using plan = duckdb::unique_ptr<sirius::op::sirius_physical_operator>;

void check_error(char const* origin, std::exception_ptr actual, std::exception_ptr expected)
{
  INFO(origin << " got: " << (actual ? what_of(actual) : "success")
              << ", expected: " << (expected ? what_of(expected) : "success"));
  CHECK(actual == expected);
}

struct gated_collector : sirius::op::sirius_physical_materialized_collector {
  using sirius_physical_materialized_collector::sirius_physical_materialized_collector;
  std::function<void()> before_collect;

  void sink(sirius::op::operator_data const& input, ::cuda::stream_ref stream) override
  {
    if (before_collect) { before_collect(); }
    sirius_physical_materialized_collector::sink(input, stream);
  }
};

struct rejecting_receiver : sirius::exchange::inbound {
  std::exception_ptr rejection =
    std::make_exception_ptr(std::runtime_error("injected exchange close failure"));
  std::exception_ptr aborted;
  int batches = 0;
  int ends    = 0;
  int errors  = 0;

  void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override
  {
    ++batches;
  }
  void on_end(worker_t) override
  {
    ++ends;
    std::rethrow_exception(rejection);
  }
  void on_error(std::exception_ptr error) override
  {
    ++errors;
    aborted = error;
  }
};

struct exchange_plans {
  explicit exchange_plans(worker_t workers = 1) : hub(workers) {}

  duckdb::Connection con         = sirius::test::g_integration_env->make_connection();
  duckdb::ClientContext& context = *con.context;
  duckdb::SiriusContext& runtime =
    *context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  cucascade::memory::memory_space& gpu =
    *runtime.get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  loopback_hub hub;
  frame_ring send{4, 64 << 10};
  frame_ring recv{8, 64 << 10};
  std::unique_ptr<sirius::exchange::fabric> fabric = hub.attach(0, send, recv);
  std::shared_ptr<sirius::exchange::exchange_service> service =
    std::make_shared<sirius::exchange::exchange_service>(*fabric, send, recv, gpu, nullptr);
  duckdb::vector<duckdb::LogicalType> types{duckdb::LogicalType::INTEGER};
  std::atomic<bool> execute_returned{false};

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

  plan sink(stream_id stream, plan input, exchange_spec::mode routing = exchange_spec::mode::gather)
  {
    auto out = duckdb::make_uniq<sirius::op::sirius_physical_exchange_sink>(
      input->types, 0, service, stream, exchange_spec{.routing = routing});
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
  void run(plan root, Check check, std::exception_ptr expected_error = {})
  {
    duckdb::SiriusContext::StandaloneQueryScope window(runtime, context, "exchange_plan_ends");
    auto completion = runtime.window_completion(window.query_id());
    REQUIRE(completion);
    CHECK_FALSE(completion->is_completed());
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
        execute_returned = false;
        std::exception_ptr error;
        try {
          engine.execute();
        } catch (...) {
          if (!expected_error) { throw; }
          error = std::current_exception();
        }
        execute_returned = true;
        check_error("execute", error, expected_error);
      }
      CHECK(completion->is_completed());
      CHECK(completion->has_error() == static_cast<bool>(expected_error));
      check_error("window", completion->terminal_error(), expected_error);
      check(engine);
    }
    auto retired = std::move(window).finish();
    CHECK(retired.failure().has_value() == static_cast<bool>(expected_error));
  }

  void publish(plan root, std::size_t expected_tasks)
  {
    run(std::move(root), [&](sirius::sirius_engine& engine) {
      auto const pipeline = engine.sirius_physical_plan->get_pipeline();
      REQUIRE(pipeline);
      CHECK(pipeline->is_query_terminal());
      CHECK(pipeline->is_pipeline_finished());
      CHECK(pipeline->get_tasks_completed() == expected_tasks);
      // A late error cannot replace the outcome already observed by execute().
      auto completion = runtime.window_completion(engine.query_id());
      REQUIRE(completion);
      completion->report_error("late sender failure");
      CHECK_FALSE(completion->has_error());
      CHECK_FALSE(completion->terminal_error());
    });
  }

  std::vector<std::int32_t> collect(plan input,
                                    std::optional<std::size_t> paired_tasks = std::nullopt)
  {
    auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
      duckdb::StatementType::SELECT_STATEMENT);
    prepared->types = types;
    prepared->names.emplace_back("v");
    auto statement = duckdb::make_shared_ptr<sirius::sirius_prepared_statement_data>(
      std::move(prepared), std::move(input));
    auto collector = duckdb::make_uniq<gated_collector>(statement, context);
    std::atomic<bool> outcome_pending{false};
    std::atomic<bool> waiter_blocked{false};
    if (paired_tasks.has_value()) {
      REQUIRE(statement->sirius_physical_plan->children.size() == 1);
      collector->before_collect = [&] {
        auto producer = statement->sirius_physical_plan->children.front()->get_pipeline();
        if (!producer) { throw std::runtime_error("paired exchange producer has no pipeline"); }
        auto const id   = producer->get_query_id();
        auto& lifecycle = runtime.get_query_lifecycle_registry();
        // Hold this collector task until only its own work lease remains. A producer
        // can set pipeline_finished before its completion epilogue has run.
        auto const deadline = std::chrono::steady_clock::now() + 10s;
        while (!producer->is_pipeline_finished() || lifecycle.activity(id).work != 1) {
          if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("paired exchange producer did not drain");
          }
          std::this_thread::sleep_for(1ms);
        }
        auto completion = runtime.window_completion(id);
        outcome_pending = completion && !completion->is_completed();
        waiter_blocked  = !execute_returned.load();
      };
    }
    std::vector<std::int32_t> rows;
    run(std::move(collector), [&](sirius::sirius_engine& engine) {
      auto& receiver = *statement->sirius_physical_plan;
      REQUIRE(receiver.get_pipeline());
      CHECK(receiver.get_pipeline()->get_tasks_completed() == 1);
      if (paired_tasks.has_value()) {
        CHECK(outcome_pending.load());
        CHECK(waiter_blocked.load());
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
                 "a standalone exchange sink propagates a synchronous close failure",
                 "[integration][exchange][plan_ends]")
{
  auto const output = make_stream_id(2, 1);
  auto receiver     = std::make_shared<rejecting_receiver>();
  service->attach(output, receiver);
  auto check_rejection = [&](plan input, std::size_t expected_tasks) {
    // A pre-closed stream can fail startup before the sink is bound to its pipeline.
    auto* head = input.get();
    run(
      sink(output, std::move(input)),
      [&](sirius::sirius_engine&) {
        auto pipeline = head->get_pipeline();
        REQUIRE(pipeline);
        CHECK(pipeline->get_tasks_created() == expected_tasks);
        CHECK(pipeline->get_tasks_completed() == expected_tasks);
        CHECK_FALSE(pipeline->is_pipeline_finished());
        check_error("finalize", pipeline->finalize_error(), receiver->rejection);
      },
      receiver->rejection);
    CHECK(receiver->batches == expected_tasks);
  };

  SECTION("the last GPU task closes the sink") { check_rejection(values(false), 1); }
  SECTION("the task creator observes exchange EOS without creating a task")
  {
    // Isolate the upstream stream from the output's query-wide abort.
    auto const upstream = make_stream_id(1, 1);
    service->close(upstream, 0);
    check_rejection(source(upstream, /*emit_empty_batch=*/false), 0);
  }
  SECTION("an empty streaming source reaches EOS during pipeline binding")
  {
    auto input = duckdb::make_uniq<sirius::op::sirius_physical_streaming_source>(
      sirius::from_duckdb_vec(types),
      0,
      std::make_shared<cucascade::shared_data_repository>(),
      std::set<sirius::exec::sender_id_t>{0});
    input->close_input(0);
    check_rejection(std::move(input), 0);
  }
  CHECK(receiver->ends == 1);
  CHECK(receiver->errors == 1);
  REQUIRE(receiver->aborted);
  CHECK_THROWS_WITH(std::rethrow_exception(receiver->aborted),
                    Catch::Matchers::ContainsSubstring("injected exchange close failure"));
}

TEST_CASE("a broadcast sender attempts every close and reports its first failure",
          "[integration][exchange][plan_ends]")
{
  using namespace sirius::exchange;
  exchange_plans plans(2);
  frame_ring send{4, 64 << 10};
  frame_ring recv{8, 64 << 10};
  auto peer         = plans.hub.attach(1, send, recv);
  auto const output = make_stream_id(2, 1);
  auto broadcast    = [&] {
    return plans.sink(output, plans.values(true), exchange_spec::mode::broadcast);
  };

  SECTION("a non-standard local error does not skip the peer's close")
  {
    struct rejection {};
    auto receiver       = std::make_shared<rejecting_receiver>();
    receiver->rejection = std::make_exception_ptr(rejection{});
    plans.service->attach(output, receiver);
    plans.run(broadcast(), [](auto&) {}, receiver->rejection);
    CHECK(receiver->errors == 1);

    // Stop flushes queued notifications. An abort alone does not prove close was attempted.
    plans.service->shutdown();
    std::vector<fabric_notification> notes;
    peer->poll(notes);
    std::vector<protocol::notification> messages;
    for (auto const& note : notes) {
      messages.push_back(protocol::decode(note.body));
    }
    CHECK(std::count(
            messages.begin(),
            messages.end(),
            protocol::notification{protocol::end{stream_key_of(output, 0, 1), 0, {2, {}}}}) == 1);
    auto const abort = protocol::notification{
      protocol::abort{execution_of(query_of(output)), 0, 0, 0, "unknown error"}};
    CHECK(std::count(messages.begin(), messages.end(), abort) == 1);
  }

  SECTION("a second close failure cannot replace the local rejection")
  {
    struct fail_transport : rejecting_receiver {
      explicit fail_transport(fabric& peer) : peer(peer) {}
      fabric& peer;
      // Both transport failure and query abort can call on_error.
      std::counting_semaphore<2> failed{0};

      void on_end(worker_t from) override
      {
        // Self-delivery runs on the sender thread. Make the transport thread fail
        // before the sender advances to worker 1, whose close will then throw.
        peer.notify(0, protocol::encode(error_message{"peer failed"}));
        if (!failed.try_acquire_for(5s)) { throw std::runtime_error("peer failure timed out"); }
        rejecting_receiver::on_end(from);
      }
      void on_error(std::exception_ptr) override { failed.release(); }
    };
    auto receiver = std::make_shared<fail_transport>(*peer);
    plans.service->attach(output, receiver);
    plans.run(broadcast(), [](auto&) {}, receiver->rejection);
    CHECK_THROWS_WITH(plans.service->close(make_stream_id(3, 1), 1),
                      Catch::Matchers::ContainsSubstring("peer failed"));
  }
}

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
