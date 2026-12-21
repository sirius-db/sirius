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

// A plan built in one statement and run in another (a prepared statement's validated plan), and
// a failed window's abort reaching the other workers.

#include "exchange/all_gather.hpp"
#include "exchange/distributed_session.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/loopback_fabric.hpp"
#include "op/sirius_physical_streaming_sink.hpp"
#include "op/sirius_physical_streaming_source.hpp"
#include "planner/distributed_plan.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius_context.hpp"
#include "sirius_engine.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/sirius_test_env.hpp>

#include <chrono>
#include <condition_variable>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using window = duckdb::SiriusContext::StandaloneQueryScope;

TEST_CASE("a distributed query planned in an earlier statement", "[exchange][query_windows]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto con = sirius::test::g_integration_env->make_connection();
  auto ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto const planned = ctx->next_distributed_query(*con.context);
  // The next statement starts: what the last one planned is no longer pending.
  REQUIRE_FALSE(con.Query("SELECT 42")->HasError());

  SECTION("is not adopted by the next statement's window")
  {
    window w(*ctx, *con.context, "next_statement");
    CHECK(ctx->distributed_query_of(w.query_id()) == 0);
  }

  SECTION("is adopted by the window that reuses its plan")
  {
    sirius::query_id_t id{};
    {
      window w(*ctx, *con.context, "reuse");
      id = w.query_id();
      ctx->adopt_distributed_query(*con.context, planned);
      CHECK(ctx->distributed_query_of(id) == planned);
    }
    CHECK(ctx->distributed_query_of(id) == 0);
  }
}

TEST_CASE("a failed distributed window aborts its query on the other workers",
          "[exchange][query_windows]")
{
  using namespace sirius::test::exchange_utils;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto con = sirius::test::g_integration_env->make_connection();
  auto ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto& gpu = *ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);

  // This process is worker 0 of a loopback exchange; the test plays worker 1.
  loopback_hub hub(2);
  std::vector<std::unique_ptr<frame_ring>> rings;
  std::vector<std::unique_ptr<fabric>> fabrics;
  std::vector<std::shared_ptr<sirius::exchange::exchange_service>> services;
  for (worker_t r = 0; r < 2; ++r) {
    rings.push_back(std::make_unique<frame_ring>(4, 64 << 10));
    rings.push_back(std::make_unique<frame_ring>(8, 64 << 10));
    fabrics.push_back(hub.attach(r, *rings[2 * r], *rings[2 * r + 1]));
    services.push_back(std::make_shared<sirius::exchange::exchange_service>(
      *fabrics.back(), *rings[2 * r], *rings[2 * r + 1], gpu, nullptr));
  }
  ctx->set_exchange_service_for_testing(services[0]);

  auto const query = ctx->next_distributed_query(*con.context);
  {
    window w(*ctx, *con.context, "fails");
    ctx->abort_distributed_query(w.query_id(),
                                 std::make_exception_ptr(std::runtime_error("worker 0 failed")));
  }
  // Worker 1 waits on worker 0 in this query's all-gather; the abort ends the wait at once.
  auto const started = std::chrono::steady_clock::now();
  CHECK_THROWS_WITH(sirius::exchange::all_gather(*services[1],
                                                 sirius::exchange::make_stream_id(query, 1),
                                                 nullptr,
                                                 gpu,
                                                 ::cuda::stream_ref{cudaStream_t{}},
                                                 std::chrono::seconds{60}),
                    Catch::Matchers::ContainsSubstring("worker 0 failed"));
  CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds{30});

  // A gateway's cancel of the query that worker 0 runs, on a second connection, ends the wait
  // that worker 1 is in.
  auto const cancelled = ctx->next_distributed_query(*con.context);
  {
    window w(*ctx, *con.context, "cancelled");
    auto control       = sirius::test::g_integration_env->make_connection();
    auto cancel        = std::async(std::launch::async, [&] {
      std::this_thread::sleep_for(std::chrono::milliseconds{200});
      auto result = control.Query("SELECT cancelled FROM sirius_worker_cancel(" +
                                  std::to_string(cancelled) + ")");
      auto chunk  = result->HasError() ? nullptr : result->Fetch();
      return chunk && chunk->size() == 1 && chunk->GetValue(0, 0).GetValue<bool>();
    });
    auto const waiting = std::chrono::steady_clock::now();
    CHECK_THROWS_WITH(sirius::exchange::all_gather(*services[1],
                                                   sirius::exchange::make_stream_id(cancelled, 1),
                                                   nullptr,
                                                   gpu,
                                                   ::cuda::stream_ref{cudaStream_t{}},
                                                   std::chrono::seconds{60}),
                      Catch::Matchers::ContainsSubstring("cancelled by the gateway"));
    CHECK(std::chrono::steady_clock::now() - waiting < std::chrono::seconds{30});
    CHECK(cancel.get());
    CHECK(con.context->IsInterrupted());
  }

  ctx->set_exchange_service_for_testing(nullptr);
  services.clear();
}

TEST_CASE("an interrupted scan-less distributed window aborts its query on the other workers",
          "[exchange][query_windows]")
{
  using namespace sirius::test::exchange_utils;
  using namespace std::chrono_literals;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto con = sirius::test::g_integration_env->make_connection();
  auto ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto& gpu = *ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);

  loopback_hub hub(2);
  std::vector<std::unique_ptr<frame_ring>> rings;
  std::vector<std::unique_ptr<fabric>> fabrics;
  std::vector<std::shared_ptr<sirius::exchange::exchange_service>> services;
  for (worker_t r = 0; r < 2; ++r) {
    rings.push_back(std::make_unique<frame_ring>(4, 64 << 10));
    rings.push_back(std::make_unique<frame_ring>(8, 64 << 10));
    fabrics.push_back(hub.attach(r, *rings[2 * r], *rings[2 * r + 1]));
    services.push_back(std::make_shared<sirius::exchange::exchange_service>(
      *fabrics.back(), *rings[2 * r], *rings[2 * r + 1], gpu, nullptr));
  }
  struct exchange_guard {
    duckdb::SiriusContext* ctx;
    ~exchange_guard() { ctx->set_exchange_service_for_testing(nullptr); }
  } reset_exchange{ctx.get()};
  ctx->set_exchange_service_for_testing(services[0]);

  struct interrupt_guard {
    duckdb::ClientContext& context;
    ~interrupt_guard() { context.ClearInterrupt(); }
  } clear_interrupt{*con.context};

  auto const query = ctx->next_distributed_query(*con.context);
  std::optional<sirius::query_id_t> query_id;
  std::promise<sirius::query_id_t> opened;
  auto opened_id = opened.get_future();
  auto worker0 =
    std::async(std::launch::async,
               [ctx = ctx.get(), &context = *con.context, captured = std::move(opened)]() mutable {
                 auto local_opened = std::move(captured);
                 window w(*ctx, context, "interrupted_distributed");
                 local_opened.set_value(w.query_id());
                 std::exception_ptr error;
                 {
                   duckdb::vector<sirius::logical_type> schema{
                     sirius::logical_type::make(sirius::type_id::INTEGER)};
                   auto source = duckdb::make_uniq<sirius::op::sirius_physical_streaming_source>(
                     schema,
                     0,
                     std::make_shared<cucascade::shared_data_repository>(),
                     std::set<sirius::exec::sender_id_t>{0});
                   auto sink = duckdb::make_uniq<sirius::op::sirius_physical_streaming_sink>(
                     schema, 0, std::make_shared<cucascade::shared_data_repository>());
                   sink->children.push_back(std::move(source));
                   sirius::sirius_engine engine(context, w.query_id(), "interrupted_distributed");
                   engine.initialize(std::move(sink));
                   try {
                     engine.execute();
                   } catch (...) {
                     error = std::current_exception();
                   }
                 }
                 auto retired = std::move(w).finish();
                 return std::pair{error, retired.failure().has_value()};
               });
  struct worker_guard {
    duckdb::ClientContext& context;
    duckdb::SiriusContext* runtime;
    std::optional<sirius::query_id_t>& query_id;
    std::future<std::pair<std::exception_ptr, bool>>& worker;
    ~worker_guard()
    {
      if (!worker.valid()) { return; }
      context.Interrupt();
      if (worker.wait_for(5s) != std::future_status::ready && query_id.has_value()) {
        if (auto completion = runtime->window_completion(*query_id)) {
          completion->report_error(
            std::make_exception_ptr(std::runtime_error("test exited before worker0 finished")));
        }
      }
    }
  } stop_worker0{*con.context, ctx.get(), query_id, worker0};

  if (opened_id.wait_for(30s) == std::future_status::ready) {
    try {
      query_id = opened_id.get();
    } catch (std::future_error const&) {
    }
  }
  bool running = false;
  if (query_id.has_value()) {
    auto& repositories  = ctx->get_data_repository_registry();
    auto const deadline = std::chrono::steady_clock::now() + 30s;
    while (!(running = repositories.get_spill_order(*query_id) != nullptr) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    std::this_thread::sleep_for(100ms);
  }
  CHECK(running);
  // Worker 1 is already attached and waiting on worker 0 before the interrupt arrives.
  sirius::exchange::pending_all_gather peer_gather(
    *services[1], sirius::exchange::make_stream_id(query, 1), nullptr, {}, 10s);
  CHECK_FALSE(peer_gather.complete());

  con.context->Interrupt();
  auto const status = worker0.wait_for(5s);
  if (status != std::future_status::ready && query_id.has_value()) {
    if (auto completion = ctx->window_completion(*query_id)) {
      completion->report_error(
        std::make_exception_ptr(std::runtime_error("interrupt did not stop query in time")));
    }
  }
  REQUIRE(status == std::future_status::ready);
  auto [error, failed] = worker0.get();
  REQUIRE(error);
  CHECK_THROWS_AS(std::rethrow_exception(error), duckdb::InterruptException);
  CHECK(failed);

  // The abort from worker 0's interrupt wakes the already-waiting peer rather than timing out.
  REQUIRE(peer_gather.wait(5s));
  REQUIRE(peer_gather.error());
  CHECK_THROWS_WITH(std::rethrow_exception(peer_gather.error()),
                    Catch::Matchers::ContainsSubstring("Interrupted"));
}

namespace {

/// Counts the ends a stream's senders sent; waits for the first.
struct counting_inbound : sirius::exchange::inbound {
  std::mutex mutex;
  std::condition_variable ended;
  int ends = 0;
  void on_batch(sirius::exchange::worker_t,
                std::uint64_t,
                std::shared_ptr<cucascade::data_batch>) override
  {
  }
  void on_end(sirius::exchange::worker_t) override
  {
    std::lock_guard lock{mutex};
    ++ends;
    ended.notify_all();
  }
  void on_error(std::exception_ptr) override {}
  bool wait_end()
  {
    std::unique_lock lock{mutex};
    return ended.wait_for(lock, std::chrono::seconds{30}, [this] { return ends > 0; });
  }
  int count()
  {
    std::lock_guard lock{mutex};
    return ends;
  }
};

}  // namespace

TEST_CASE("numbers a gateway skips retire on this worker; a prepared query's number does not",
          "[exchange][query_windows]")
{
  using namespace sirius::test::exchange_utils;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto con = sirius::test::g_integration_env->make_connection();
  auto ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto& gpu = *ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);

  // Skipped before the exchange connects: retired once it does.
  auto const base           = ctx->next_distributed_query(*con.context);
  auto const before_connect = base + 2;
  auto const prepared       = ctx->next_distributed_query(*con.context, base + 3);

  loopback_hub hub(2);
  std::vector<std::unique_ptr<frame_ring>> rings;
  std::vector<std::unique_ptr<fabric>> fabrics;
  std::vector<std::shared_ptr<sirius::exchange::exchange_service>> services;
  for (worker_t r = 0; r < 2; ++r) {
    rings.push_back(std::make_unique<frame_ring>(4, 64 << 10));
    rings.push_back(std::make_unique<frame_ring>(8, 64 << 10));
    fabrics.push_back(hub.attach(r, *rings[2 * r], *rings[2 * r + 1]));
    services.push_back(std::make_shared<sirius::exchange::exchange_service>(
      *fabrics.back(), *rings[2 * r], *rings[2 * r + 1], gpu, nullptr));
  }
  ctx->set_exchange_service_for_testing(services[0]);

  // The prepared statement runs later; the statements in between skip numbers here.
  REQUIRE_FALSE(con.Query("SELECT 42")->HasError());
  auto const skipped = prepared + 4;
  auto const later   = ctx->next_distributed_query(*con.context, prepared + 10);

  // Worker 1 ends a stream of each; worker 0 attaches late, after they have all landed.
  for (auto query : {before_connect, skipped, prepared, later}) {
    services[1]->close(sirius::exchange::make_stream_id(query, 1), 0);
  }
  auto const last_landed = std::make_shared<counting_inbound>();
  services[0]->attach(sirius::exchange::make_stream_id(later, 1), last_landed);
  REQUIRE(last_landed->wait_end());
  auto const count_ends = [&](std::uint64_t query) {
    auto const receiver = std::make_shared<counting_inbound>();
    services[0]->attach(sirius::exchange::make_stream_id(query, 1), receiver);
    return receiver->count();
  };
  CHECK(count_ends(before_connect) == 0);
  CHECK(count_ends(skipped) == 0);
  CHECK(count_ends(prepared) == 1);

  // A plan rebuilt within the statement that numbered it gets a clear error.
  CHECK_THROWS_WITH(ctx->next_distributed_query(*con.context, later),
                    Catch::Matchers::ContainsSubstring("retry the statement"));

  ctx->set_exchange_service_for_testing(nullptr);
  services.clear();
}

namespace {

class physical_planner : public sirius::planner::sirius_physical_plan_generator {
 public:
  using sirius_physical_plan_generator::sirius_physical_plan_generator;

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan(
    duckdb::unique_ptr<duckdb::LogicalOperator> logical)
  {
    logical->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*logical);
    return create_plan(*logical);
  }
};

}  // namespace

TEST_CASE("a worker plans a query from the description it was given for the query's number",
          "[exchange][query_windows]")
{
  using namespace sirius::test::exchange_utils;
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  sirius::test::scratch_dir scratch{"worker_use_plan"};
  auto const scan_of = [&](std::string const& name, int rows = 1000) {
    auto const file = sirius::test::sql_literal((scratch.path() / (name + ".parquet")).string());
    {
      sirius::test::scoped_sirius_disable disable_sirius;
      duckdb::DuckDB db(nullptr);
      duckdb::Connection gen(db);
      REQUIRE_FALSE(gen
                      .Query("COPY (SELECT range AS k FROM range(" + std::to_string(rows) +
                             ")) TO " + file + " (FORMAT PARQUET)")
                      ->HasError());
    }
    return "SELECT k FROM read_parquet(" + file + ")";
  };
  auto const sql = scan_of("t");
  auto con       = sirius::test::g_integration_env->make_connection();
  auto ctx       = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto& gpu = *ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);

  // This process is worker 0 of a loopback exchange; nobody plans as worker 1.
  loopback_hub hub(2);
  std::vector<std::unique_ptr<frame_ring>> rings;
  std::vector<std::unique_ptr<fabric>> fabrics;
  std::vector<std::shared_ptr<sirius::exchange::exchange_service>> services;
  for (worker_t r = 0; r < 2; ++r) {
    rings.push_back(std::make_unique<frame_ring>(4, 64 << 10));
    rings.push_back(std::make_unique<frame_ring>(8, 64 << 10));
    fabrics.push_back(hub.attach(r, *rings[2 * r], *rings[2 * r + 1]));
    services.push_back(std::make_shared<sirius::exchange::exchange_service>(
      *fabrics.back(), *rings[2 * r], *rings[2 * r + 1], gpu, nullptr));
  }
  ctx->set_exchange_service_for_testing(services[0]);
  REQUIRE_FALSE(con.Query("SET gpu_execution = false")->HasError());
  REQUIRE_FALSE(con.Query("SET sirius_exchange_worker = 0")->HasError());
  REQUIRE_FALSE(con.Query("SET sirius_exchange_peers = '127.0.0.1:1,127.0.0.1:2'")->HasError());

  // As a gateway does: worker 0's description of a statement, as hex for the statement that
  // gives it to a worker under the number of the query to come.
  auto const described = [&](std::string const& statement) {
    auto result = con.Query("SELECT hex(description) FROM sirius_worker_describe(" +
                            sirius::test::sql_literal(statement) + ")");
    REQUIRE_FALSE(result->HasError());
    auto chunk = result->Fetch();
    REQUIRE(chunk);
    REQUIRE(chunk->size() == 1);
    return chunk->GetValue(0, 0).ToString();
  };
  auto const query = ctx->next_distributed_query(*con.context) + 1;
  auto const use   = [&](std::string const& description) {
    REQUIRE_FALSE(con
                    .Query("CALL sirius_worker_use_plan(" + std::to_string(query) + ", from_hex('" +
                           description + "'))")
                    ->HasError());
    REQUIRE_FALSE(
      con.Query("SET sirius_distributed_query_id = " + std::to_string(query))->HasError());
  };
  // Lowers the statement on this connection; returns its plan, or null and what lowering threw.
  auto const lowered = [&](std::string& error) {
    REQUIRE_FALSE(con.Query("BEGIN TRANSACTION READ ONLY")->HasError());
    physical_planner planner(*con.context);
    auto plan = planner.plan(con.ExtractPlan(sql));
    try {
      planner.insert_gpu_pipeline_operators(plan);
    } catch (std::exception const& e) {
      error = e.what();
      plan.reset();
    }
    REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
    return plan;
  };
  std::string error;

  SECTION("the plan is built from the description, once worker 1 has compared it too")
  {
    auto const description = described(sql);
    REQUIRE_FALSE(description.empty());
    use(description);
    // Worker 1 was given the description as well. Each compares what it built with the other's
    // before it runs.
    std::string bytes;
    for (std::size_t i = 0; i + 1 < description.size(); i += 2) {
      bytes.push_back(static_cast<char>(std::stoi(description.substr(i, 2), nullptr, 16)));
    }
    auto peer       = std::async(std::launch::async, [&, given = sirius::planner::decode(bytes)] {
      sirius::planner::require_same_description(given, *services[1], gpu, query);
    });
    auto const plan = lowered(error);
    peer.get();
    REQUIRE(error.empty());
    REQUIRE(plan);
    // One scan, gathered to worker 0.
    REQUIRE(plan->type == sirius::op::SiriusPhysicalOperatorType::EXCHANGE_SOURCE);
    CHECK(plan->children.at(0)->type == sirius::op::SiriusPhysicalOperatorType::EXCHANGE_SINK);
    // Taken under the query's number, which is not planned again without it.
    CHECK_THROWS_WITH(ctx->distributed()->take_plan(query),
                      Catch::Matchers::ContainsSubstring("does not plan the query alone"));
  }

  SECTION("a description of a scan of other files is refused, and the other workers are told")
  {
    use(described(scan_of("other")));
    CHECK(lowered(error) == nullptr);
    CHECK_THAT(error,
               Catch::Matchers::ContainsSubstring(
                 "lists other files for a scan than the plan's description"));
    // Worker 1 follows the description and waits for worker 0; the abort ends the wait.
    auto const started = std::chrono::steady_clock::now();
    CHECK_THROWS_WITH(sirius::exchange::all_gather(*services[1],
                                                   sirius::exchange::make_stream_id(query, 1),
                                                   nullptr,
                                                   gpu,
                                                   ::cuda::stream_ref{cudaStream_t{}},
                                                   std::chrono::seconds{60}),
                      Catch::Matchers::ContainsSubstring("than the plan's description"));
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds{30});
  }

  SECTION("a file of the description's name and another size is refused, and the others are told")
  {
    auto const description = described(sql);
    // The same path now holds another file, as on a worker with its own copy of the table.
    // Before: this worker cut that file at the described file's offsets, with no error.
    scan_of("t", 5000);
    use(description);
    CHECK(lowered(error) == nullptr);
    CHECK_THAT(error, Catch::Matchers::ContainsSubstring("bytes on this worker and"));
    auto const started = std::chrono::steady_clock::now();
    CHECK_THROWS_WITH(sirius::exchange::all_gather(*services[1],
                                                   sirius::exchange::make_stream_id(query, 1),
                                                   nullptr,
                                                   gpu,
                                                   ::cuda::stream_ref{cudaStream_t{}},
                                                   std::chrono::seconds{60}),
                      Catch::Matchers::ContainsSubstring("bytes in the plan's description"));
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds{30});
  }

  SECTION("a statement that fails while it holds the number tells the other workers")
  {
    REQUIRE_FALSE(
      con.Query("SET sirius_distributed_query_id = " + std::to_string(query))->HasError());
    // A bind error on this worker only: its query is never numbered here. Before: worker 1
    // waited for worker 0's rows until the gateway's statement timeout.
    REQUIRE(con.Query("SELECT k FROM no_such_table")->HasError());
    auto const started = std::chrono::steady_clock::now();
    CHECK_THROWS_WITH(sirius::exchange::all_gather(*services[1],
                                                   sirius::exchange::make_stream_id(query, 1),
                                                   nullptr,
                                                   gpu,
                                                   ::cuda::stream_ref{cudaStream_t{}},
                                                   std::chrono::seconds{60}),
                      Catch::Matchers::ContainsSubstring("no_such_table"));
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds{30});
  }

  REQUIRE_FALSE(con.Query("RESET sirius_distributed_query_id")->HasError());
  ctx->set_exchange_service_for_testing(nullptr);
  services.clear();
}
