/*
 * Copyright 2025, Sirius Contributors.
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

#include "../operator/operator_test_utils.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/loopback_fabric.hpp"
#include "exec/cancel_token.hpp"
#include "exec/shared_interrupt.hpp"
#include "exec/stream_plan_bindings.hpp"
#include "exec/streaming_fragment.hpp"
#include "helper/logical_type.hpp"
#include "helper/type_conversions.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "op/sirius_physical_streaming_sink.hpp"
#include "op/sirius_physical_streaming_source.hpp"
#include "pipeline/gpu_pipeline_executor.hpp"
#include "pipeline/task_scheduler.hpp"
#include "planner/gpu_admission.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "sirius_engine.hpp"

#include <cudf/unary.hpp>

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <cucascade/utils/cleanup_utils.hpp>
#include <data/data_batch_utils.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/client_context_state.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/main/query_result.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_set_operation.hpp>
#include <duckdb/planner/planner.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/host_allocation_fault.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/pipeline_conversion_test_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using Catch::Matchers::ContainsSubstring;

namespace fs = std::filesystem;

using namespace sirius::exec;

namespace {

//! A leaf source that produces real batches without depending on duckdb-native table ingestion:
//! the GPU_VALUES path is self-contained, so the test isolates the streaming seam rather than
//! the scan setup.
constexpr const char* kLeafQuery = "SELECT a FROM (VALUES (1), (2), (3), (4), (5)) t(a)";
constexpr std::size_t kLeafRows  = 5;

fs::path lineitem_parquet_path()
{
#ifdef SIRIUS_PROJECT_ROOT
  return fs::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet/lineitem.parquet";
#else
  return fs::path(__FILE__).parent_path().parent_path() /
         "integration/data/parquet/lineitem.parquet";
#endif
}

fs::path integration_db_path()
{
#ifdef SIRIUS_PROJECT_ROOT
  return fs::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/duckdb/integration.duckdb";
#else
  return fs::path(__FILE__).parent_path().parent_path() /
         "integration/data/duckdb/integration.duckdb";
#endif
}

struct fragment_fixture {
  fragment_fixture()
  {
    REQUIRE(sirius::test::g_integration_env != nullptr);
    if (!sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->resume();
    }
    con = std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());

    auto db_path = integration_db_path();
    REQUIRE(fs::exists(db_path));
    auto result =
      con->Query("ATTACH IF NOT EXISTS '" + db_path.string() + "' AS tpch (READ_ONLY);");
    REQUIRE(result);
    REQUIRE_FALSE(result->HasError());
    result = con->Query("USE tpch;");
    REQUIRE(result);
    REQUIRE_FALSE(result->HasError());

    // OnConnectionOpened already registered this connection's catalog, and registered_state's
    // Insert never overwrites a key, so a test must read that one rather than insert its own.
    catalog = catalog_for(*con->context);
  }

  std::unique_ptr<duckdb::Connection> con;
  duckdb::shared_ptr<stream_bind_catalog> catalog;
};

//! The execution window a FRAG-CONTROL engine must sit inside. RAII matters here: a `REQUIRE`
//! that fails inside a hand-bracketed window would leave the slot held and self-deadlock in the
//! test's `Rollback`, so the scope's destructor backstop is what lets a failing assertion fail.
//! streaming_fragment tests must not open one of these around build() or run(): run() opens
//! its own window, and build() takes shared planning access on the same connection.
using query_window = duckdb::SiriusContext::StandaloneQueryScope;

void execute_sql(duckdb::Connection& con, const std::string& statement)
{
  auto result = con.Query(statement);
  if (result->HasError()) result->ThrowError();
}

//! Every INTEGER value sitting in an output stream, draining it. Row counts alone would not
//! catch a hop that corrupted, dropped or duplicated values.
std::vector<std::int32_t> drain_values(streaming_fragment& fragment, stream_id_t id)
{
  std::vector<std::int32_t> values;
  while (auto batch = fragment.pull(id)) {
    auto view = sirius::get_cudf_table_view(**batch);
    auto col  = sirius::test::operator_utils::copy_column_to_host<std::int32_t>(view.column(0));
    values.insert(values.end(), col.begin(), col.end());
  }
  std::sort(values.begin(), values.end());
  return values;
}

//! Total rows sitting in an output stream, draining it.
std::size_t drain_row_count(streaming_fragment& fragment, stream_id_t id)
{
  std::size_t rows = 0;
  while (auto batch = fragment.pull(id)) {
    rows += static_cast<std::size_t>(sirius::get_cudf_table_view(**batch).num_rows());
  }
  return rows;
}

//! region → SUM(amount) from a gather stream of VARCHAR + HUGEINT (DECIMAL128 with scale 0).
std::map<std::string, std::int64_t> drain_groups(streaming_fragment& fragment, stream_id_t id)
{
  std::map<std::string, std::int64_t> groups;
  while (auto batch = fragment.pull(id)) {
    auto view = sirius::get_cudf_table_view(**batch);
    REQUIRE(view.num_columns() == 2);
    REQUIRE(view.column(1).type() == cudf::data_type{cudf::type_id::DECIMAL128, 0});
    auto regions = sirius::test::operator_utils::copy_column_to_host<std::string>(view.column(0));
    auto amounts = sirius::test::operator_utils::copy_column_to_host<__int128_t>(view.column(1));
    REQUIRE(regions.size() == amounts.size());
    for (std::size_t i = 0; i < regions.size(); ++i) {
      groups[regions[i]] += static_cast<std::int64_t>(amounts[i]);
    }
  }
  return groups;
}

//! The first comparison join in `op`'s subtree, or nullptr.
duckdb::LogicalOperator* find_comparison_join(duckdb::LogicalOperator& op)
{
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN) { return &op; }
  for (auto& child : op.children) {
    if (auto* join = find_comparison_join(*child)) { return join; }
  }
  return nullptr;
}

//! Every input stream scanned in `op`'s subtree.
std::set<stream_id_t> scanned_streams(duckdb::LogicalOperator& op)
{
  std::set<stream_id_t> streams;
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
    auto& get = op.Cast<duckdb::LogicalGet>();
    if (get.bind_data) {
      streams.insert(get.bind_data->Cast<sirius::exec::stream_source_bind_data>().stream_id);
    }
  }
  for (auto& child : op.children) {
    streams.merge(scanned_streams(*child));
  }
  return streams;
}

void merge_disjoint_groups(std::map<std::string, std::int64_t>& dst,
                           std::map<std::string, std::int64_t> src)
{
  for (auto& [region, amount] : src) {
    // Hash partitioning sends each key to one destination; a split would mean the
    // sink hashed the same region onto both roots.
    INFO("region=" << region);
    REQUIRE(dst.count(region) == 0);
    dst[region] = amount;
  }
}

}  // namespace

// ============================================================================
// FRAG-1: a leaf fragment runs to completion and parks its output
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-1: a leaf fragment runs and its output survives the window cleanup",
                 "[integration][streaming_fragment]")
{
  fragment_spec spec;
  spec.plan_source = sirius::test::sql_plan_source(kLeafQuery);
  spec.outputs     = {0};

  con->BeginTransaction();
  try {
    auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(runtime);
    auto& registry = runtime->get_query_lifecycle_registry();
    auto before    = registry.completed_count();
    std::shared_ptr<sirius::pipeline::completion_handler> completion;
    struct reset_hook {
      duckdb::SiriusContext& runtime;
      ~reset_hook() { runtime.window_repository_hook_for_testing = {}; }
    } reset{*runtime};
    runtime->window_repository_hook_for_testing = [&](auto id) {
      completion = runtime->window_completion(id);
    };
    {
      streaming_fragment abandoned(*con->context, spec);
      abandoned.build();
    }
    CHECK_FALSE(completion);
    CHECK(registry.completed_count() == before);

    streaming_fragment fragment(*con->context, std::move(spec));
    fragment.build();
    fragment.run();
    REQUIRE(completion);
    CHECK(completion->execution_owner == std::this_thread::get_id());
    CHECK(registry.completed_count() == before + 1);
    CHECK(registry.size() == 0);
    CHECK(runtime->admission_counts().active_queries == 0);

    REQUIRE(fragment.output_batch_count(0) > 0);
    REQUIRE(fragment.output_row_count(0) == kLeafRows);
    REQUIRE(drain_row_count(fragment, 0) == kLeafRows);
    REQUIRE(fragment.output_row_count(0) == 0);

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-2: two fragments chained by stream id produce the single-fragment answer
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-2: a two-fragment chain matches the equivalent single query",
                 "[integration][streaming_fragment]")
{
  auto expected = con->Query(std::string("SELECT count(*) FROM (") + kLeafQuery + ") t");
  REQUIRE_FALSE(expected->HasError());
  auto const expected_rows = expected->Collection().GetValue(0, 0).GetValue<std::int64_t>();

  con->BeginTransaction();
  try {
    fragment_spec sender_spec;
    sender_spec.plan_source = sirius::test::sql_plan_source(kLeafQuery);
    sender_spec.outputs     = {0};
    streaming_fragment sender(*con->context, std::move(sender_spec));

    fragment_spec receiver_spec;
    receiver_spec.plan_source =
      sirius::test::sql_plan_source("SELECT a FROM sirius_stream_source(0)");
    receiver_spec.inputs[0] = stream_input_spec{
      {"a"},
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      {0}};
    receiver_spec.outputs = {1};
    streaming_fragment receiver(*con->context, std::move(receiver_spec));

    sender.build();
    sender.run();

    receiver.build();
    // The binding lives only for build(); a later fragment may declare the same id.
    REQUIRE_FALSE(catalog->contains(0));
    auto const relayed_batches = receiver.relay_from(sender, 0, 0, 0);
    REQUIRE(relayed_batches > 0);

    receiver.run();

    auto const received = drain_values(receiver, 1);
    REQUIRE(received.size() == static_cast<std::size_t>(expected_rows));
    REQUIRE(received == std::vector<std::int32_t>{1, 2, 3, 4, 5});

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-3: malformed specs are rejected at construction
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-3: a malformed fragment spec is rejected",
                 "[integration][streaming_fragment]")
{
  auto source = sirius::test::sql_plan_source(kLeafQuery);

  SECTION("partitioning on a result fragment")
  {
    fragment_spec spec;
    spec.plan_source  = source;
    spec.partitioning = sirius::op::partition_spec{{0}};
    REQUIRE_THROWS_AS(streaming_fragment(*con->context, std::move(spec)),
                      sirius::invalid_input_exception);
  }

  SECTION("fan-out without a partition spec")
  {
    // Two destinations without partitioning would silently broadcast; refuse instead.
    fragment_spec spec;
    spec.plan_source = source;
    spec.outputs     = {0, 1};
    REQUIRE_THROWS_AS(streaming_fragment(*con->context, std::move(spec)),
                      sirius::invalid_input_exception);
  }

  SECTION("duplicate output id")
  {
    fragment_spec spec;
    spec.plan_source  = source;
    spec.outputs      = {0, 0};
    spec.partitioning = sirius::op::partition_spec{{0}};
    REQUIRE_THROWS_AS(streaming_fragment(*con->context, std::move(spec)),
                      sirius::invalid_input_exception);
  }

  SECTION("a declared input the plan never reads")
  {
    fragment_spec spec;
    spec.plan_source = source;  // reads a VALUES list, not the stream
    spec.inputs[7]   = stream_input_spec{
        {"a"},
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
        {0}};
    spec.outputs = {0};

    con->BeginTransaction();
    streaming_fragment fragment(*con->context, std::move(spec));
    REQUIRE_THROWS_AS(fragment.build(), sirius::invalid_input_exception);
    REQUIRE_FALSE(catalog->contains(7));
    con->Rollback();
  }
}

// ============================================================================
// FRAG-CONTROL: RESULT_COLLECTOR-rooted plan on the direct engine path.
// Isolates harness failures from sink failures (pair with SINKROOT-4).
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-CONTROL: which queries actually materialize rows on the direct path",
                 "[integration][streaming_fragment_control]")
{
  auto row_count_of = [&](const std::string& query) -> std::size_t {
    std::size_t rows = 0;
    auto sirius_ctx  = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(sirius_ctx != nullptr);
    query_window window(*sirius_ctx, *con->context, "frag_control");
    // execute() routes through task_creator::prepare_for_query, which requires
    // register_query to have already run for the engine's exact query id — that only
    // happens for the window's own id during AdmittedQuery::open, so the engine must be
    // built on window.query_id() rather than with_initialized_engine's default synthesized one.
    sirius::test::with_initialized_engine(
      *con,
      query,
      [&](sirius::sirius_engine& engine) {
        REQUIRE(engine.has_result_collector());
        engine.execute();
        auto result = engine.get_result();
        REQUIRE(result != nullptr);
        REQUIRE_FALSE(result->HasError());
        rows = result->RowCount();
      },
      window.query_id());
    std::move(window).finish();
    return rows;
  };

  SECTION("VALUES leaf")
  {
    INFO("kLeafQuery = " << kLeafQuery);
    REQUIRE(row_count_of(kLeafQuery) == kLeafRows);
  }

  SECTION("table scan") { REQUIRE(row_count_of("SELECT n_regionkey FROM nation") == 25); }

  SECTION("filtered table scan")
  {
    REQUIRE(row_count_of("SELECT n_nationkey FROM nation WHERE n_regionkey = 1") == 5);
  }
}

TEST_CASE_METHOD(fragment_fixture,
                 "Shared windows keep ordinary SQL pipeline ranks with equal scheduling inputs",
                 "[integration][shared_fragment][window_priority]")
{
  auto runtime = sirius::test::get_registered_sirius_context(*con);
  auto run     = [&](query_window& window, std::optional<window_order>& order) {
    std::vector<std::uint32_t> ranks;
    sirius::test::with_initialized_engine(
      *con,
      "SELECT n_regionkey, count(*) FROM nation GROUP BY n_regionkey",
      [&](sirius::sirius_engine& engine) {
        // execute() moves the schedule into its query and stamps the live pipelines.
        auto const scheduled = engine.new_scheduled;
        REQUIRE(scheduled.size() > 1);
        engine.execute();
        auto result = engine.get_result();
        REQUIRE(result);
        REQUIRE_FALSE(result->HasError());
        CHECK(result->RowCount() == 5);
        for (auto const& pipe : scheduled) {
          auto const priority = pipe->get_priority();
          auto const rank     = static_cast<std::uint32_t>(priority.window_pipeline);
          CHECK(pipe->get_query_id() == window.query_id());
          if (!order) order = priority.order;
          CHECK(priority.order == *order);
          CHECK(priority.order.execution_rank == 0);
          CHECK(priority.window_pipeline ==
                (sirius::query_priority_bits(window.query_id()) | rank));
          ranks.push_back(rank);
        }
      },
      window.query_id());
    REQUIRE_FALSE(std::move(window).finish().failure());
    return ranks;
  };

  query_window ordinary(*runtime, *con->context, "ordinary");
  std::optional<window_order> ordinary_order{{sirius::value_of(ordinary.query_id()), 0}};
  auto const baseline = run(ordinary, ordinary_order);
  std::optional<window_order> shared_order;
  constexpr query_admission::attempt_key key{71, 72, 73};
  auto owner = runtime->acquire_shared_admission({key});
  for (int i = 0; i < 2; ++i) {
    query_window member(*runtime,
                        *con->context,
                        "member",
                        query_admission::access::query,
                        std::nullopt,
                        owner.bind(key));
    CHECK(runtime->admission_counts().active_queries == 1);
    auto const id    = member.query_id();
    auto const ranks = run(member, shared_order);
    REQUIRE(shared_order);
    CHECK(ordinary_order->admission_order < shared_order->admission_order);
    CHECK(shared_order->admission_order < sirius::value_of(id));
    CHECK(ranks == baseline);
  }
  owner.finish();
}

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-CONTROL: execute installs the query's spill order",
                 "[integration][streaming_fragment_control]")
{
  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx != nullptr);
  auto& registry = sirius_ctx->get_data_repository_registry();
  query_window window(*sirius_ctx, *con->context, "frag_spill_order");
  sirius::test::with_initialized_engine(
    *con,
    "SELECT n_regionkey, count(*) FROM nation GROUP BY n_regionkey",
    [&](sirius::sirius_engine& engine) {
      // The order reads the scheduler priorities, which prepare_for_query sets during execute.
      CHECK(registry.get_spill_order(window.query_id()) == nullptr);
      engine.execute();
      CHECK(registry.get_spill_order(window.query_id()) != nullptr);
    },
    window.query_id());
  std::move(window).finish();
}

// ============================================================================
// FRAG-CONTROL: a cancel token stops a query that has no ClientContext
// ============================================================================

namespace {

using admission    = duckdb::SiriusContext::AdmittedQuery;
using active_query = duckdb::SiriusContext::ActiveQuery;
using query_access = sirius::exec::query_admission::access;
using steady_clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

//! A plan whose input stream is never closed, so it runs until something stops it.
duckdb::unique_ptr<sirius::op::sirius_physical_operator> open_stream_plan()
{
  duckdb::vector<sirius::logical_type> schema{sirius::logical_type::make(sirius::type_id::INTEGER)};
  auto source = duckdb::make_uniq<sirius::op::sirius_physical_streaming_source>(
    schema, 0, std::make_shared<cucascade::shared_data_repository>(), std::set<sender_id_t>{0});
  auto sink = duckdb::make_uniq<sirius::op::sirius_physical_streaming_sink>(
    schema, 0, std::make_shared<cucascade::shared_data_repository>());
  sink->children.push_back(std::move(source));
  return sink;
}

//! A plan whose input stream is already closed, so it finishes immediately if admitted.
duckdb::unique_ptr<sirius::op::sirius_physical_operator> closed_stream_plan()
{
  duckdb::vector<sirius::logical_type> schema{sirius::logical_type::make(sirius::type_id::INTEGER)};
  auto source = duckdb::make_uniq<sirius::op::sirius_physical_streaming_source>(
    schema, 0, std::make_shared<cucascade::shared_data_repository>(), std::set<sender_id_t>{0});
  source->close_input(0);
  auto sink = duckdb::make_uniq<sirius::op::sirius_physical_streaming_sink>(
    schema, 0, std::make_shared<cucascade::shared_data_repository>());
  sink->children.push_back(std::move(source));
  return sink;
}

struct connectionless_outcome {
  std::exception_ptr error;  //!< What execute() threw.
  bool failed = false;       //!< Whether retirement recorded a failure.
  std::string failure_detail;
};

//! The test adapter: runs @p plan through the window and engine entry points that take no
//! ClientContext, so @p token is the only thing that can interrupt it. @p on_open sees the
//! query id once the window is open. Admission errors propagate.
connectionless_outcome run_without_connection(
  duckdb::SiriusContext& runtime,
  sirius::exec::cancel_token const& token,
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan,
  std::function<void(sirius::query_id_t)> const& on_open = {})
{
  auto active = admission::acquire(runtime, token.interrupt_predicate()).open("frag_token");
  if (on_open) { on_open(active.query_id()); }
  connectionless_outcome outcome;
  {
    auto options =
      std::make_shared<const sirius::operator_params>(runtime.get_config().get_operator_params());
    sirius::sirius_engine engine(active, {options});
    engine.initialize(std::move(plan));
    try {
      engine.execute();
    } catch (...) {
      outcome.error = std::current_exception();
    }
  }
  auto retired   = std::move(active).finish();
  outcome.failed = retired.failure().has_value();
  if (retired.failure()) { outcome.failure_detail = retired.failure()->detail; }
  return outcome;
}

//! Waits until the query's spill order is installed (after the startup interrupt check), so a
//! subsequent cancellation can only be observed by the owner loop.
bool wait_until_owner_loop(duckdb::SiriusContext& runtime,
                           std::future<sirius::query_id_t>& opened_id,
                           std::optional<sirius::query_id_t>& query_id)
{
  if (opened_id.wait_for(30s) == std::future_status::ready) {
    try {
      query_id = opened_id.get();
    } catch (std::future_error const&) {
      // Early failure before on_open is surfaced by the worker future.
    }
  }
  if (!query_id.has_value()) { return false; }
  auto& repositories  = runtime.get_data_repository_registry();
  auto const deadline = steady_clock::now() + 30s;
  bool running        = false;
  while (!(running = repositories.get_spill_order(*query_id) != nullptr) &&
         steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  // The query has nothing to do but wait for input; give the owner loop a few polls.
  std::this_thread::sleep_for(100ms);
  return running;
}

//! Independent cleanup backstop if cancellation stalls: inject an error into the window's
//! completion handler so the async worker exits before ~future() joins it.
void abort_if_timed_out(duckdb::SiriusContext& runtime,
                        std::optional<sirius::query_id_t> query_id,
                        std::future_status status)
{
  if (status != std::future_status::ready && query_id.has_value()) {
    if (auto completion = runtime.window_completion(*query_id)) {
      completion->report_error(
        std::make_exception_ptr(std::runtime_error("cancellation did not stop query in time")));
    }
  }
}

//! Opens windows until the admission limit is reached, so the next acquire queues.
std::vector<active_query> hold_every_permit(duckdb::SiriusContext& runtime)
{
  std::vector<active_query> holders;
  auto const limit = runtime.get_config().max_concurrent_queries();
  for (int i = 0; i < limit; ++i) {
    holders.push_back(admission::acquire(runtime).open("frag_token_holder"));
  }
  return holders;
}

void wait_until_queued(duckdb::SiriusContext& runtime, std::size_t count = 1)
{
  auto const deadline = steady_clock::now() + 30s;
  while (runtime.admission_counts().queued_queries < count && steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
}

void finish_all(std::vector<active_query>& holders)
{
  for (auto& holder : holders) {
    std::move(holder).finish();
  }
  holders.clear();
}

}  // namespace

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-CONTROL: a cancel token stops a query without a connection in admission",
                 "[integration][streaming_fragment_control]")
{
  auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime != nullptr);
  REQUIRE(runtime->admission_counts().active_queries == 0);
  auto holders     = hold_every_permit(*runtime);
  auto const limit = holders.size();

  sirius::exec::cancel_token token;
  std::atomic<bool> opened{false};
  auto waiter = std::async(std::launch::async, [&] {
    return run_without_connection(
      *runtime, token, closed_stream_plan(), [&](sirius::query_id_t) { opened = true; });
  });
  wait_until_queued(*runtime);
  CHECK(runtime->admission_counts().queued_queries == 1);
  token.cancel();
  // The waiter ends while every permit is still held: it never takes one.
  CHECK(waiter.wait_for(5s) == std::future_status::ready);
  CHECK(runtime->admission_counts().active_queries == limit);
  finish_all(holders);
  CHECK_THROWS_AS(waiter.get(), duckdb::InterruptException);
  CHECK_FALSE(opened);
  CHECK(runtime->admission_counts().queued_queries == 0);
  CHECK(runtime->admission_counts().active_queries == 0);

  // A token that is never raised changes nothing: the next query is admitted and opens.
  sirius::exec::cancel_token unused;
  auto next = admission::acquire(*runtime, unused.interrupt_predicate()).open("frag_token_next");
  std::move(next).finish();
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-CONTROL: a cancel token stops a query without a connection while it runs",
                 "[integration][streaming_fragment_control]")
{
  auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime != nullptr);
  REQUIRE(runtime->admission_counts().active_queries == 0);

  sirius::exec::cancel_token token;
  std::promise<sirius::query_id_t> opened;
  auto opened_id = opened.get_future();
  auto run =
    std::async(std::launch::async, [runtime, &token, captured = std::move(opened)]() mutable {
      // Move into a local so an early throw breaks the promise on stack unwind rather than
      // waiting for the async shared state to be destroyed.
      auto local_opened = std::move(captured);
      return run_without_connection(
        *runtime, token, open_stream_plan(), [&](sirius::query_id_t id) {
          local_opened.set_value(id);
        });
    });
  std::optional<sirius::query_id_t> query_id;
  bool const running = wait_until_owner_loop(*runtime, opened_id, query_id);
  CHECK(run.wait_for(0s) == std::future_status::timeout);
  token.cancel();
  CHECK(running);
  auto const status = run.wait_for(5s);
  abort_if_timed_out(*runtime, query_id, status);
  REQUIRE(status == std::future_status::ready);
  auto outcome = run.get();
  REQUIRE(outcome.error);
  CHECK_THROWS_AS(std::rethrow_exception(outcome.error), duckdb::InterruptException);
  CHECK(outcome.failed);
  REQUIRE(query_id.has_value());
  CHECK_FALSE(runtime->window_completion(*query_id));
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-CONTROL: a DuckDB window also sees its cancel token",
                 "[integration][streaming_fragment_control]")
{
  auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime != nullptr);
  REQUIRE(runtime->admission_counts().active_queries == 0);

  SECTION("while it waits for admission")
  {
    auto holders = hold_every_permit(*runtime);
    sirius::exec::cancel_token token;
    auto waiter = std::async(std::launch::async, [&] {
      query_window window(*runtime, *con->context, "frag_token_queued", query_access::query, token);
    });
    wait_until_queued(*runtime);
    CHECK(runtime->admission_counts().queued_queries == 1);
    token.cancel();
    CHECK(waiter.wait_for(5s) == std::future_status::ready);
    finish_all(holders);
    CHECK_THROWS_AS(waiter.get(), duckdb::InterruptException);
    CHECK_FALSE(con->context->IsInterrupted());
  }

  SECTION("after it opens")
  {
    sirius::exec::cancel_token token;
    query_window window(*runtime, *con->context, "frag_token_open", query_access::query, token);
    auto completion = runtime->window_completion(window.query_id());
    REQUIRE(completion);
    REQUIRE(completion->interrupted);
    CHECK_FALSE(completion->interrupted());
    con->context->Interrupt();
    CHECK(completion->interrupted());
    con->context->ClearInterrupt();
    CHECK_FALSE(completion->interrupted());
    token.cancel();
    CHECK(completion->interrupted());
    std::move(window).finish();
  }
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE("FRAG-CONTROL: cancel_token copies share state and predicates outlive tokens",
          "[streaming_fragment_control]")
{
  std::function<bool()> raised_after_drop;
  {
    sirius::exec::cancel_token first;
    auto second       = first;
    raised_after_drop = first.interrupt_predicate();
    CHECK_FALSE(first.cancelled());
    CHECK_FALSE(second.cancelled());
    CHECK_FALSE(raised_after_drop());
    second.cancel();
    second.cancel();
    CHECK(first.cancelled());
    CHECK(second.cancelled());
    CHECK(raised_after_drop());
  }
  CHECK(raised_after_drop());

  std::function<bool()> unraised_after_drop;
  {
    sirius::exec::cancel_token token;
    unraised_after_drop = token.interrupt_predicate();
    CHECK_FALSE(unraised_after_drop());
  }
  CHECK_FALSE(unraised_after_drop());
}

TEST_CASE_METHOD(
  fragment_fixture,
  "FRAG-CONTROL: a scan-less query without a token observes connection interrupt and first "
  "terminal outcome",
  "[integration][streaming_fragment_control]")
{
  auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime != nullptr);
  REQUIRE(runtime->admission_counts().active_queries == 0);

  SECTION("connection interrupt while running")
  {
    struct interrupt_guard {
      duckdb::ClientContext& ctx;
      ~interrupt_guard() { ctx.ClearInterrupt(); }
    } clear_on_exit{*con->context};

    std::promise<sirius::query_id_t> opened;
    auto opened_id = opened.get_future();
    auto run       = std::async(
      std::launch::async, [runtime, &ctx = *con->context, p = std::move(opened)]() mutable {
        auto local_opened = std::move(p);
        query_window window(*runtime, ctx, "frag_no_token_interrupt");
        local_opened.set_value(window.query_id());
        connectionless_outcome outcome;
        {
          sirius::sirius_engine engine(ctx, window.query_id(), "frag_no_token_interrupt");
          engine.initialize(open_stream_plan());
          try {
            engine.execute();
          } catch (...) {
            outcome.error = std::current_exception();
          }
        }
        auto retired   = std::move(window).finish();
        outcome.failed = retired.failure().has_value();
        return outcome;
      });
    std::optional<sirius::query_id_t> query_id;
    bool const running = wait_until_owner_loop(*runtime, opened_id, query_id);
    CHECK(run.wait_for(0s) == std::future_status::timeout);
    con->context->Interrupt();
    CHECK(running);
    auto const status = run.wait_for(5s);
    abort_if_timed_out(*runtime, query_id, status);
    REQUIRE(status == std::future_status::ready);
    auto outcome = run.get();
    REQUIRE(outcome.error);
    CHECK_THROWS_AS(std::rethrow_exception(outcome.error), duckdb::InterruptException);
    CHECK(outcome.failed);
    REQUIRE(query_id.has_value());
    CHECK_FALSE(runtime->window_completion(*query_id));
  }

  SECTION("first terminal outcome wins over a concurrent interrupt in the owner loop")
  {
    bool const win_with_error = GENERATE(false, true);
    std::atomic<bool> trigger{false};
    std::atomic<sirius::pipeline::completion_handler*> handler{nullptr};
    std::promise<sirius::query_id_t> opened;
    auto opened_id = opened.get_future();
    auto run       = std::async(
      std::launch::async,
      [runtime, &trigger, &handler, win_with_error, p = std::move(opened)]() mutable {
        auto local_opened = std::move(p);
        auto active       = admission::acquire(*runtime, [&trigger, &handler, win_with_error] {
                        if (!trigger.load(std::memory_order_acquire)) { return false; }
                        if (auto* completion = handler.load(std::memory_order_acquire)) {
                          if (win_with_error) {
                            completion->report_error(
                              std::make_exception_ptr(std::runtime_error("first scanless error")));
                          } else {
                            completion->mark_completed();
                          }
                        }
                        return true;
                      }).open("frag_no_token_race");
        handler.store(runtime->window_completion(active.query_id()).get(),
                      std::memory_order_release);
        local_opened.set_value(active.query_id());
        connectionless_outcome outcome;
        {
          auto options = std::make_shared<const sirius::operator_params>(
            runtime->get_config().get_operator_params());
          sirius::sirius_engine engine(active, {options});
          engine.initialize(open_stream_plan());
          try {
            engine.execute();
          } catch (...) {
            outcome.error = std::current_exception();
          }
        }
        auto retired   = std::move(active).finish();
        outcome.failed = retired.failure().has_value();
        if (retired.failure()) { outcome.failure_detail = retired.failure()->detail; }
        return outcome;
      });
    std::optional<sirius::query_id_t> query_id;
    bool const running = wait_until_owner_loop(*runtime, opened_id, query_id);
    CHECK(run.wait_for(0s) == std::future_status::timeout);
    trigger.store(true, std::memory_order_release);
    CHECK(running);
    auto const status = run.wait_for(5s);
    abort_if_timed_out(*runtime, query_id, status);
    REQUIRE(status == std::future_status::ready);
    auto outcome = run.get();
    if (win_with_error) {
      REQUIRE(outcome.error);
      CHECK_THROWS_WITH(std::rethrow_exception(outcome.error),
                        ContainsSubstring("first scanless error"));
      CHECK(outcome.failed);
      CHECK(outcome.failure_detail == "first scanless error");
    } else {
      CHECK_FALSE(outcome.error);
      CHECK_FALSE(outcome.failed);
    }
    REQUIRE(query_id.has_value());
    CHECK_FALSE(runtime->window_completion(*query_id));
  }
  CHECK(runtime->admission_counts().active_queries == 0);
}

namespace {

fragment_spec values_leaf()
{
  fragment_spec spec;
  spec.plan_source = sirius::test::sql_plan_source(kLeafQuery);
  spec.outputs     = {0};
  return spec;
}

fragment_spec stream_passthrough()
{
  fragment_spec spec;
  spec.plan_source = sirius::test::sql_plan_source("SELECT a FROM sirius_stream_source(0)");
  spec.inputs[0] =
    stream_input_spec{{"a"}, {sirius::logical_type::make(sirius::type_id::INTEGER)}, {0}};
  spec.outputs = {1};
  return spec;
}

std::exception_ptr failure_of(auto call)
{
  try {
    call();
  } catch (...) {
    return std::current_exception();
  }
  return {};
}

void check_idle(duckdb::SiriusContext& runtime, duckdb::ClientContext& context)
{
  CHECK_FALSE(context.transaction.HasActiveTransaction());
  CHECK(context.transaction.IsAutoCommit());
  CHECK(runtime.get_query_lifecycle_registry().size() == 0);
  CHECK(runtime.admission_counts().active_queries == 0);
  CHECK(runtime.admission_counts().queued_queries == 0);
  CHECK(runtime.get_scan_manager().num_active_queries() == 0);
}

void check_reuse(duckdb::SiriusContext& runtime,
                 duckdb::ClientContext& context,
                 streaming_fragment& next)
{
  check_idle(runtime, context);
  CAPTURE(context.IsInterrupted());
  REQUIRE_NOTHROW(next.start());
  REQUIRE_NOTHROW(next.wait());
  CHECK(drain_values(next, 0) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
  check_idle(runtime, context);
}

}  // namespace

TEST_CASE_METHOD(fragment_fixture,
                 "Fragment outputs survive failure to allocate the plan control block",
                 "[.][integration][fragment_plan_adoption]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  // The helper matches the return address of operator new in sirius_engine::initialize.
  // See streaming-fragments.md for the isolated invocation.
  REQUIRE(fault::available());
  REQUIRE(std::getenv("SIRIUS_HOST_FAULT_SHELL_RANGE") != nullptr);
  auto& ctx    = *con->context;
  auto runtime = ctx.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime->get_config().max_concurrent_queries() == 1);
  auto& registry = runtime->get_query_lifecycle_registry();

  // Check ownership before exercising the fragment's error path. If adoption discarded
  // the plan, even trying to poison the session's borrowed sink would be unsafe.
  ctx.RunFunctionInTransaction([&] {
    auto plan = closed_stream_plan();
    query_window window(*runtime, ctx, "plan adoption");
    sirius::sirius_engine engine(ctx, window.query_id());
    fault inject(fault::filter_shell_scope, 1);
    auto error = failure_of([&] { engine.initialize(std::move(plan)); });
    static_cast<void>(inject.stop());
    REQUIRE(inject.fired());
    REQUIRE(error);
    REQUIRE_THROWS_AS(std::rethrow_exception(error), std::bad_alloc);
    REQUIRE(plan);
    CHECK_FALSE(engine.sirius_owned_plan);
  });
  check_idle(*runtime, ctx);

  for (bool async : {false, true}) {
    CAPTURE(async);
    std::optional<fault> inject;
    bool fired  = false;
    auto disarm = [&] {
      fired = inject && inject->fired();
      inject.reset();
    };
    int callbacks = 0;
    std::exception_ptr notified;
    bool cleaned_up = false;
    streaming_fragment fragment(ctx, stream_passthrough());
    streaming_fragment next(ctx, values_leaf());
    con->BeginTransaction();
    fragment.build();
    fragment.close_input(0, 0);
    next.build();
    if (async) { con->Commit(); }

    auto const before = registry.completed_count();
    std::exception_ptr error;
    {
      // Fault injection is thread-local. Arm and disarm it on the execution owner.
      absl::Cleanup reset = [&] { runtime->window_repository_hook_for_testing = {}; };
      runtime->window_repository_hook_for_testing = [&](auto) {
        inject.emplace(fault::filter_shell_scope, 1);
      };
      if (async) {
        fragment.start([&](std::exception_ptr cause) {
          disarm();
          ++callbacks;
          notified   = cause;
          cleaned_up = !ctx.transaction.HasActiveTransaction() &&
                       registry.completed_count() == before + 1 && registry.size() == 0 &&
                       runtime->admission_counts().active_queries == 0;
        });
        error = failure_of([&] { fragment.wait(); });
        CHECK(callbacks == 1);
        CHECK(cleaned_up);
        CHECK(notified == error);
      } else {
        auto& caller_transaction = ctx.transaction.ActiveTransaction();
        error                    = failure_of([&] { fragment.run(); });
        disarm();
        REQUIRE(ctx.transaction.HasActiveTransaction());
        CHECK(&ctx.transaction.ActiveTransaction() == &caller_transaction);
        con->Rollback();
      }
    }
    REQUIRE(fired);
    REQUIRE(error);
    CHECK_THROWS_AS(std::rethrow_exception(error), std::bad_alloc);
    CHECK(registry.completed_count() == before + 1);
    CHECK_FALSE(fragment.drained(1));
    CHECK(failure_of([&] { fragment.pull(1); }) == error);
    CHECK(runtime->get_runtime_health() == duckdb::SiriusContext::runtime_health::OK);
    check_reuse(*runtime, ctx, next);
    CHECK(registry.completed_count() == before + 2);
    CHECK(next.drained(0));
  }
}

TEST_CASE_METHOD(fragment_fixture,
                 "Fragment submission rejects open inputs and a caller-owned transaction",
                 "[integration][streaming_fragment][fragment_async]")
{
  auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  std::atomic<int> notifications{0};
  auto notify = [&](std::exception_ptr) { ++notifications; };
  streaming_fragment fragment(*con->context, stream_passthrough());
  REQUIRE_THROWS_WITH(fragment.start(notify), ContainsSubstring("start() requires build()"));
  con->BeginTransaction();
  fragment.build();
  auto& transaction = con->context->transaction.ActiveTransaction();
  con->Interrupt();
  REQUIRE_THROWS_WITH(fragment.start(notify), ContainsSubstring("still open"));
  CHECK(con->context->IsInterrupted());
  fragment.close_input(0, 0);
  REQUIRE_THROWS_WITH(fragment.start(notify), ContainsSubstring("transaction"));
  CHECK(con->context->IsInterrupted());
  REQUIRE(con->context->transaction.HasActiveTransaction());
  CHECK(&con->context->transaction.ActiveTransaction() == &transaction);
  con->Commit();
  check_idle(*runtime, *con->context);
  REQUIRE_THROWS(fragment.wait());
  CHECK(notifications == 0);
  fragment.start(notify);
  fragment.wait();
  CHECK_THROWS(fragment.wait());
  CHECK_THROWS(fragment.start(notify));
  CHECK(notifications == 1);
  CHECK(fragment.drained(1));
  check_idle(*runtime, *con->context);
}

TEST_CASE_METHOD(fragment_fixture,
                 "Fragment submission returns while queued and notifies once after cleanup",
                 "[integration][streaming_fragment][fragment_async]")
{
  auto runtime   = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto& registry = runtime->get_query_lifecycle_registry();
  cancel_token token;
  std::atomic<int> notifications{0};
  std::exception_ptr notified;
  bool transaction_open = true;
  auto notify           = [&](std::exception_ptr error) {
    notified         = error;
    transaction_open = con->context->transaction.HasActiveTransaction();
    ++notifications;
    if (!error) {
      // Late signals cannot change this success or cancel the next execution.
      token.cancel();
      con->Interrupt();
    }
    throw std::runtime_error("observer failure");
  };
  auto leaf = std::make_unique<streaming_fragment>(*con->context, values_leaf());
  streaming_fragment next(*con->context, values_leaf());
  enum class action { stale, release, cancel, interrupt, destroy };
  auto const mode =
    GENERATE(action::stale, action::release, action::cancel, action::interrupt, action::destroy);
  bool const explicit_commit = GENERATE(false, true);
  CAPTURE(mode, explicit_commit, runtime->get_config().max_concurrent_queries());
  // No new build transaction between runs: it would reset a stale connection interrupt.
  auto build = [&] {
    leaf->build();
    if (mode != action::stale) { next.build(); }
  };
  if (explicit_commit) {
    con->BeginTransaction();
    build();
    con->Commit();
  } else {
    con->context->RunFunctionInTransaction(build);
  }
  auto before = registry.completed_count();
  if (mode == action::stale) {
    runtime->get_scan_manager().bump_pin_registry_epoch_for_testing();
    leaf->start(notify);
    REQUIRE_THROWS_WITH(leaf->wait(), ContainsSubstring("pinned or unpinned"));
    REQUIRE_THROWS_WITH(leaf->pull(0), ContainsSubstring("pinned or unpinned"));
    REQUIRE(notified);
    CHECK_THROWS_WITH(std::rethrow_exception(notified), ContainsSubstring("pinned or unpinned"));
    CHECK(registry.completed_count() == before + 1);
    con->context->RunFunctionInTransaction([&] { next.build(); });
  } else {
    auto holders      = hold_every_permit(*runtime);
    auto submitted    = std::async(std::launch::async, [&] { leaf->start(notify, token); });
    auto const status = submitted.wait_for(5s);
    if (status != std::future_status::ready) { finish_all(holders); }
    REQUIRE(status == std::future_status::ready);
    submitted.get();
    wait_until_queued(*runtime);
    CHECK(runtime->admission_counts().queued_queries == 1);
    CHECK(notifications == 0);
    auto const held = holders.size();
    if (mode == action::release) {
      finish_all(holders);
      leaf->wait();
      CHECK(token.cancelled());
      CHECK_FALSE(notified);
      CHECK(drain_values(*leaf, 0) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
      CHECK(registry.completed_count() == before + held + 1);
    } else {
      bool const drop = mode == action::destroy;
      if (mode == action::cancel) { token.cancel(); }
      if (mode == action::interrupt) { con->Interrupt(); }
      auto waiter        = std::async(std::launch::async, [&] {
        if (drop) {
          leaf.reset();
        } else {
          leaf->wait();
        }
      });
      auto const stopped = waiter.wait_for(5s);
      finish_all(holders);
      CHECK(stopped == std::future_status::ready);
      if (drop) {
        waiter.get();
      } else {
        auto error = failure_of([&] { waiter.get(); });
        CAPTURE(notifications.load(), transaction_open);
        REQUIRE(error);
        CHECK(error == notified);
        CHECK(error == failure_of([&] { leaf->pull(0); }));
        CHECK_THROWS_AS(std::rethrow_exception(error), duckdb::InterruptException);
      }
      REQUIRE(notified);
      CHECK_THROWS_AS(std::rethrow_exception(notified), duckdb::InterruptException);
      CHECK(registry.completed_count() == before + held);
    }
  }
  CHECK(notifications == 1);
  CHECK_FALSE(transaction_open);
  check_reuse(*runtime, *con->context, next);
}

TEST_CASE_METHOD(fragment_fixture,
                 "Fragment destruction and connection interrupts only stop their own execution",
                 "[integration][streaming_fragment][fragment_async][fragment_stop_isolation]")
{
  enum class action { drop_independent, drop_shared, cancel_shared, interrupt_first };
  auto const mode = GENERATE(
    action::drop_independent, action::drop_shared, action::cancel_shared, action::interrupt_first);
  bool const drop        = mode == action::drop_independent || mode == action::drop_shared;
  bool const cancel_both = mode == action::cancel_shared;
  CAPTURE(mode);
  fragment_fixture other;
  auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime.get() ==
          other.con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state").get());
  REQUIRE(con->context.get() != other.con->context.get());
  cancel_token host;
  auto peer_token = mode == action::drop_independent ? cancel_token{} : host;
  std::exception_ptr first_notice, second_notice, first_error, second_error;
  int first_calls = 0, second_calls = 0;
  auto first = std::make_unique<streaming_fragment>(*con->context, values_leaf());
  streaming_fragment second(*other.con->context, values_leaf());
  streaming_fragment next(*con->context, values_leaf());
  con->context->RunFunctionInTransaction([&] {
    first->build();
    next.build();
  });
  other.con->context->RunFunctionInTransaction([&] { second.build(); });

  auto& registry    = runtime->get_query_lifecycle_registry();
  auto const before = registry.completed_count();
  auto holders      = hold_every_permit(*runtime);
  auto const held   = holders.size();
  first->start(
    [&](std::exception_ptr error) {
      ++first_calls;
      first_notice = error;
    },
    host);
  second.start(
    [&](std::exception_ptr error) {
      ++second_calls;
      second_notice = error;
    },
    peer_token);
  wait_until_queued(*runtime, 2);
  auto const queued = runtime->admission_counts().queued_queries;
  if (queued != 2) { finish_all(holders); }
  REQUIRE(queued == 2);

  if (cancel_both) { host.cancel(); }
  if (mode == action::interrupt_first) { con->Interrupt(); }
  auto stopped         = std::async(std::launch::async, [&] {
    if (drop) {
      first.reset();
    } else {
      first_error = failure_of([&] { first->wait(); });
    }
    if (cancel_both) {
      second_error = failure_of([&] { second.wait(); });
    }
  });
  auto const ready     = stopped.wait_for(5s);
  auto const remaining = runtime->admission_counts().queued_queries;
  finish_all(holders);
  stopped.get();
  if (!cancel_both) {
    second_error = failure_of([&] { second.wait(); });
  }

  CHECK(ready == std::future_status::ready);
  CHECK(remaining == (cancel_both ? 0 : 1));
  CHECK(host.cancelled() == cancel_both);
  CHECK(peer_token.cancelled() == cancel_both);
  CHECK(first_calls == 1);
  CHECK(second_calls == 1);
  REQUIRE(first_notice);
  CHECK_THROWS_AS(std::rethrow_exception(first_notice), duckdb::InterruptException);
  if (!drop) { CHECK(first_error == first_notice); }
  CHECK(second_error == second_notice);
  CHECK(registry.completed_count() == before + held + (cancel_both ? 0 : 1));
  check_idle(*runtime, *other.con->context);
  if (cancel_both) {
    REQUIRE(second_error);
    CHECK_THROWS_AS(std::rethrow_exception(second_error), duckdb::InterruptException);
  } else {
    REQUIRE_FALSE(second_error);
    CHECK(drain_values(second, 0) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
  }
  check_reuse(*runtime, *con->context, next);
}

TEST_CASE_METHOD(fragment_fixture,
                 "Fragment cancellation and failures at the worker transaction boundary",
                 "[integration][streaming_fragment][fragment_async]")
{
  enum class action { interrupt_begin, cancelled_token, fail_begin, fail_commit };
  auto const mode = GENERATE(
    action::interrupt_begin, action::cancelled_token, action::fail_begin, action::fail_commit);
  CAPTURE(mode);
  struct transaction_probe final : duckdb::ClientContextState {
    explicit transaction_probe(action mode) : mode(mode) {}
    action mode;
    std::promise<void> entered, release;
    std::thread::id began_on, ended_on;
    int begins = 0, commits = 0, rollbacks = 0;

    void TransactionBegin(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      ++begins;
      began_on = std::this_thread::get_id();
      if (mode == action::fail_begin) { throw std::runtime_error("original begin error"); }
      if (mode == action::interrupt_begin) {
        entered.set_value();
        if (release.get_future().wait_for(15s) != std::future_status::ready) {
          throw std::runtime_error("transaction gate timed out");
        }
      }
    }

    void TransactionCommit(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      ++commits;
      ended_on = std::this_thread::get_id();
      if (mode == action::fail_commit) { throw std::runtime_error("original commit error"); }
    }

    void TransactionRollback(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      ++rollbacks;
      ended_on = std::this_thread::get_id();
      if (mode == action::fail_begin) { throw std::runtime_error("secondary rollback error"); }
    }
  };

  auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto probe   = duckdb::make_shared_ptr<transaction_probe>(mode);
  cancel_token token;
  std::exception_ptr notified;
  std::thread::id notified_on;
  int notifications     = 0;
  bool transaction_open = true;
  streaming_fragment first(*con->context, values_leaf());
  streaming_fragment next(*con->context, values_leaf());
  con->BeginTransaction();
  first.build();
  next.build();
  con->Commit();
  con->context->registered_state->Insert("fragment_transaction_probe", probe);
  auto& registry    = runtime->get_query_lifecycle_registry();
  auto const before = registry.completed_count();
  if (mode == action::cancelled_token) { token.cancel(); }
  first.start(
    [&](std::exception_ptr error) {
      ++notifications;
      notified         = error;
      notified_on      = std::this_thread::get_id();
      transaction_open = con->context->transaction.HasActiveTransaction();
      throw std::runtime_error("observer failure");
    },
    token);
  if (mode == action::interrupt_begin) {
    // start() has returned but BeginTransaction() cannot return and enter admission yet.
    auto const blocked = probe->entered.get_future().wait_for(5s);
    con->Interrupt();
    probe->release.set_value();
    CHECK(blocked == std::future_status::ready);
  }
  auto error = failure_of([&] { first.wait(); });
  con->context->registered_state->Remove("fragment_transaction_probe");
  bool const committed = mode == action::fail_commit;
  CHECK(probe->begins == 1);
  CHECK(probe->commits == (committed ? 1 : 0));
  CHECK(probe->rollbacks == (committed ? 0 : 1));
  CHECK(probe->began_on == notified_on);
  CHECK(probe->ended_on == notified_on);
  CHECK(notified_on != std::this_thread::get_id());
  CHECK(notifications == 1);
  CHECK_FALSE(transaction_open);
  CHECK(registry.completed_count() == before + (committed ? 1 : 0));
  REQUIRE(error);
  CHECK(error == notified);
  CHECK(error == failure_of([&] { first.pull(0); }));
  if (mode == action::fail_begin) {
    CHECK_THROWS_WITH(std::rethrow_exception(error), ContainsSubstring("original begin error"));
  } else if (committed) {
    CHECK_THROWS_WITH(std::rethrow_exception(error), ContainsSubstring("original commit error"));
  } else {
    CHECK_THROWS_AS(std::rethrow_exception(error), duckdb::InterruptException);
  }
  check_reuse(*runtime, *con->context, next);
}

TEST_CASE_METHOD(fragment_fixture,
                 "Fragment clean EOS waits for a successful transaction outcome",
                 "[integration][streaming_fragment][fragment_async][fragment_eos]")
{
  struct commit_gate final : duckdb::ClientContextState {
    std::promise<void> entered, release;
    bool fail = false;

    void TransactionCommit(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      entered.set_value();
      if (release.get_future().wait_for(15s) != std::future_status::ready) {
        throw std::runtime_error("commit gate timed out");
      }
      if (fail) { throw std::runtime_error("original commit failure"); }
    }
  };

  bool const empty       = GENERATE(false, true);
  bool const fail_commit = GENERATE(false, true);
  CAPTURE(empty, fail_commit);
  auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto gate    = duckdb::make_shared_ptr<commit_gate>();
  gate->fail   = fail_commit;
  std::atomic<int> notifications{0};
  std::exception_ptr notified;
  streaming_fragment fragment(*con->context, empty ? stream_passthrough() : values_leaf());
  streaming_fragment next(*con->context, values_leaf());
  stream_id_t const output = empty ? 1 : 0;
  CHECK_THROWS_WITH(fragment.drained(output), ContainsSubstring("requires build()"));
  con->context->RunFunctionInTransaction([&] {
    fragment.build();
    next.build();
  });
  if (empty) { fragment.close_input(0, 0); }
  CHECK_FALSE(fragment.drained(output));
  CHECK_THROWS_WITH(fragment.drained(42), ContainsSubstring("no output stream"));
  con->context->registered_state->Insert("fragment_commit_gate", gate);
  fragment.start([&](std::exception_ptr error) {
    notified = error;
    ++notifications;
  });
  // The sink has closed and the window has retired, but the commit hook can still fail.
  auto const entered      = gate->entered.get_future().wait_for(5s);
  auto const early_eos    = fragment.drained(output);
  auto const early_pull   = failure_of([&] { fragment.pull(output); });
  auto const early_notice = notifications.load();
  gate->release.set_value();
  auto error = failure_of([&] { fragment.wait(); });
  con->context->registered_state->Remove("fragment_commit_gate");

  REQUIRE(entered == std::future_status::ready);
  CHECK_FALSE(early_eos);
  REQUIRE(early_pull);
  CHECK_THROWS_WITH(std::rethrow_exception(early_pull), ContainsSubstring("requires run()"));
  CHECK(early_notice == 0);
  CHECK(notifications == 1);
  CHECK(error == notified);
  CHECK_THROWS_WITH(fragment.drained(42), ContainsSubstring("no output stream"));
  if (fail_commit) {
    REQUIRE(error);
    CHECK_THROWS_WITH(std::rethrow_exception(error), ContainsSubstring("original commit failure"));
    CHECK_FALSE(fragment.drained(output));
    CHECK(error == failure_of([&] { fragment.pull(output); }));
  } else {
    REQUIRE_FALSE(error);
    CHECK(fragment.drained(output) == empty);
    if (!empty) {
      CHECK(drain_values(fragment, output) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
    }
    CHECK_FALSE(fragment.pull(output));
    CHECK(fragment.drained(output));
  }
  check_reuse(*runtime, *con->context, next);
}

TEST_CASE_METHOD(fragment_fixture,
                 "Fragment wait covers an in-flight Parquet read and owner retirement",
                 "[integration][streaming_fragment][fragment_async]")
{
  auto runtime  = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto counters = runtime->physical_counters();
  enum class action {
    proceed,
    cancel_preparation,
    drop_decode,
    interrupt_decode,
    interrupt_after_commit,
    fail_then_cancel
  };
  auto mode = GENERATE(action::proceed,
                       action::cancel_preparation,
                       action::drop_decode,
                       action::interrupt_decode,
                       action::interrupt_after_commit,
                       action::fail_then_cancel);
  CAPTURE(mode);
  bool hold_footer = mode == action::cancel_preparation;
  std::promise<void> entered, release;
  auto gate = release.get_future().share();
  std::atomic<bool> first{true};
  std::atomic<int> notifications{0};
  std::shared_ptr<sirius::pipeline::completion_handler> completion;
  std::thread::id notified_on;
  bool retired = false;
  std::exception_ptr notified_error;
  struct reset_hooks {
    duckdb::SiriusContext& runtime;
    ~reset_hooks()
    {
      runtime.window_repository_hook_for_testing             = {};
      runtime.physical_counters()->parquet_phase_for_testing = {};
    }
  } reset{*runtime};
  fragment_spec spec;
  spec.plan_source = sirius::test::sql_plan_source("SELECT l_orderkey FROM read_parquet('" +
                                                   lineitem_parquet_path().string() + "')");
  spec.outputs     = {0};
  auto fragment    = std::make_unique<streaming_fragment>(*con->context, std::move(spec));
  streaming_fragment next(*con->context, values_leaf());
  auto build = [&] {
    fragment->build();
    next.build();
  };
  if (mode == action::interrupt_after_commit) {
    con->BeginTransaction();
    build();
    con->Commit();
  } else {
    con->context->RunFunctionInTransaction(build);
  }
  runtime->window_repository_hook_for_testing = [&](auto id) {
    completion = runtime->window_completion(id);
  };
  counters->parquet_phase_for_testing = [&](auto const&, bool footer) {
    if (footer == hold_footer && first.exchange(false)) {
      entered.set_value();
      if (gate.wait_for(15s) != std::future_status::ready) {
        throw std::runtime_error("Parquet gate timed out");
      }
    }
  };
  cancel_token token;
  auto submitted      = std::async(std::launch::async, [&] {
    fragment->start(
      [&](std::exception_ptr error) {
        notified_on    = std::this_thread::get_id();
        notified_error = error;
        retired        = !con->context->transaction.HasActiveTransaction() &&
                  runtime->get_query_lifecycle_registry().size() == 0 &&
                  runtime->admission_counts().active_queries == 0 &&
                  runtime->get_scan_manager().num_active_queries() == 0;
        ++notifications;
      },
      token);
  });
  auto const returned = submitted.wait_for(5s);
  auto const blocked  = entered.get_future().wait_for(5s);
  if (returned != std::future_status::ready || blocked != std::future_status::ready) {
    release.set_value();
    submitted.get();
    fragment->wait();
    FAIL("start must return while the Parquet scan is blocked");
  }
  submitted.get();
  bool const drop = mode == action::drop_decode;
  auto waiter     = std::async(std::launch::async, [&] {
    if (drop) {
      fragment.reset();
    } else {
      fragment->wait();
    }
  });
  bool cancel     = mode != action::proceed;
  if (cancel && completion) {
    if (mode == action::fail_then_cancel) {
      completion->report_error(std::make_exception_ptr(std::runtime_error("original scan error")));
    }
    if (mode == action::interrupt_decode || mode == action::interrupt_after_commit) {
      con->Interrupt();
    } else if (!drop) {
      token.cancel();
    }
    CHECK(completion->wait_for_error_for_testing(5s));
  }
  CHECK(notifications == 0);
  CHECK(waiter.wait_for(20ms) == std::future_status::timeout);
  release.set_value();
  if (cancel) {
    auto error = failure_of([&] { waiter.get(); });
    if (drop) {
      CHECK_FALSE(error);
      CHECK_FALSE(token.cancelled());
      error = notified_error;
    } else {
      CHECK(error == notified_error);
      CHECK(error == failure_of([&] { fragment->pull(0); }));
    }
    REQUIRE(error);
    if (mode == action::fail_then_cancel) {
      CHECK_THROWS_WITH(std::rethrow_exception(error), ContainsSubstring("original scan error"));
    } else {
      // The preparation gate and the execution owner can each observe the interrupt first.
      try {
        std::rethrow_exception(error);
      } catch (sirius::query_interrupted const&) {
      } catch (duckdb::InterruptException const&) {
      }
    }
  } else {
    waiter.get();
    CHECK_FALSE(notified_error);
    CHECK(drain_row_count(*fragment, 0) > 0);
  }
  REQUIRE(completion);
  CHECK(notifications == 1);
  CHECK(retired);
  CHECK(notified_on == completion->execution_owner);
  CHECK(notified_on != std::this_thread::get_id());
  runtime->window_repository_hook_for_testing = {};
  counters->parquet_phase_for_testing         = {};
  check_reuse(*runtime, *con->context, next);
}

// ============================================================================
// FRAG-4: parquet GPU scan across a fragment boundary (real batch counts).
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-4: a parquet scan crosses a fragment boundary",
                 "[integration][streaming_fragment]")
{
  auto const parquet = lineitem_parquet_path();
  REQUIRE(fs::exists(parquet));

  // Filter on l_quantity so row-group pruning does not collapse the scan. Still one batch
  // per file; FRAG-5 covers multi-batch streams.
  auto const leaf =
    "SELECT l_orderkey FROM read_parquet('" + parquet.string() + "') WHERE l_quantity < 2";

  auto expected = con->Query("SELECT count(*) FROM (" + leaf + ") t");
  REQUIRE_FALSE(expected->HasError());
  auto const expected_rows =
    static_cast<std::size_t>(expected->Collection().GetValue(0, 0).GetValue<std::int64_t>());
  REQUIRE(expected_rows > 0);

  con->BeginTransaction();
  try {
    fragment_spec sender_spec;
    sender_spec.plan_source = sirius::test::sql_plan_source(leaf);
    sender_spec.outputs     = {0};
    streaming_fragment sender(*con->context, std::move(sender_spec));

    fragment_spec receiver_spec;
    receiver_spec.plan_source =
      sirius::test::sql_plan_source("SELECT l_orderkey FROM sirius_stream_source(0)");
    receiver_spec.inputs[0] = stream_input_spec{
      {"l_orderkey"},
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT}),
      {0}};
    receiver_spec.outputs = {1};
    streaming_fragment receiver(*con->context, std::move(receiver_spec));

    sender.build();
    sender.run();

    receiver.build();
    auto const relayed_batches = receiver.relay_from(sender, 0, 0, 0);
    REQUIRE(relayed_batches > 0);

    receiver.run();
    REQUIRE(drain_row_count(receiver, 1) == expected_rows);

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-4b: an export-only Parquet drift cannot publish a GPU stream",
                 "[integration][streaming_fragment]")
{
  sirius::test::scratch_dir directory("fragment_export_drift");
  auto write = [&](std::string const& sql) {
    auto result = con->Query(sql);
    if (result->HasError()) INFO(result->GetError());
    REQUIRE_FALSE(result->HasError());
  };
  write("SET gpu_execution=false");
  write("COPY (SELECT 0::INTEGER keep, 1::INTEGER x) TO " + directory.file_literal("a.parquet") +
        " (FORMAT PARQUET)");
  write("COPY (SELECT 1::INTEGER keep, 2.5::DOUBLE x) TO " + directory.file_literal("b.parquet") +
        " (FORMAT PARQUET)");
  write("SET gpu_execution=true");
  auto query =
    "SELECT x FROM read_parquet(" + directory.file_literal("*.parquet") + ") WHERE keep=1";
  con->BeginTransaction();
  try {
    fragment_spec spec;
    spec.plan_source = sirius::test::sql_plan_source(query);
    spec.outputs     = {0};
    streaming_fragment sender(*con->context, std::move(spec));
    sender.build();
    REQUIRE(sender.sink_types().size() == 1);
    REQUIRE(sender.sink_types()[0].id() == sirius::type_id::INTEGER);
    REQUIRE_THROWS(sender.run());
    // The only retained file carries DOUBLE. It must fail qualification before
    // the reader or sink can publish a mismatched payload: a receiver relaying
    // from the failed sender gets the failure, never a batch.
    fragment_spec receiver_spec;
    receiver_spec.plan_source =
      sirius::test::sql_plan_source("SELECT x FROM sirius_stream_source(0)");
    receiver_spec.inputs[0] = stream_input_spec{
      {"x"},
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      {0}};
    receiver_spec.outputs = {1};
    streaming_fragment receiver(*con->context, std::move(receiver_spec));
    receiver.build();
    REQUIRE_THROWS(receiver.relay_from(sender, 0, 0, 0));
    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-5: multi-batch drain. FRAG-2/4 hop one batch; two senders fill the queue here.
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-5: a multi-batch stream drains completely",
                 "[integration][streaming_fragment]")
{
  constexpr const char* kFirstHalf  = "SELECT a FROM (VALUES (1), (2), (3)) t(a)";
  constexpr const char* kSecondHalf = "SELECT a FROM (VALUES (4), (5), (6)) t(a)";

  con->BeginTransaction();
  try {
    auto make_sender = [&](const char* query) {
      fragment_spec spec;
      spec.plan_source = sirius::test::sql_plan_source(query);
      spec.outputs     = {0};
      return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
    };

    auto first  = make_sender(kFirstHalf);
    auto second = make_sender(kSecondHalf);

    fragment_spec receiver_spec;
    receiver_spec.plan_source =
      sirius::test::sql_plan_source("SELECT a FROM sirius_stream_source(0)");
    receiver_spec.inputs[0] = stream_input_spec{
      {"a"},
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      {0, 1}};
    receiver_spec.outputs = {1};
    streaming_fragment receiver(*con->context, std::move(receiver_spec));

    for (auto* sender : {first.get(), second.get()}) {
      sender->build();
      sender->run();
    }

    receiver.build();
    std::size_t relayed_batches = 0;
    relayed_batches += receiver.relay_from(*first, 0, 0, 0);
    relayed_batches += receiver.relay_from(*second, 0, 0, 1);
    // Multi-batch premise: if only one batch arrives this degrades to FRAG-2.
    REQUIRE(relayed_batches > 1);

    receiver.run();
    REQUIRE(drain_values(receiver, 1) == std::vector<std::int32_t>{1, 2, 3, 4, 5, 6});

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-6: empty outputs are a RESULT_COLLECTOR terminal on the same streaming_fragment.
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-6: a result fragment materializes rows through take_result()",
                 "[integration][streaming_fragment]")
{
  fragment_spec spec;
  spec.plan_source = sirius::test::sql_plan_source(kLeafQuery);

  con->BeginTransaction();
  try {
    streaming_fragment fragment(*con->context, std::move(spec));
    fragment.build();
    fragment.run();

    auto result = fragment.take_result();
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->RowCount() == kLeafRows);
    REQUIRE(result->GetNames() == duckdb::vector<duckdb::Identifier>{duckdb::Identifier("col_0")});
    REQUIRE(result->GetTypes() ==
            duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
    std::vector<std::int32_t> values;
    for (duckdb::idx_t row = 0; row < result->RowCount(); ++row) {
      values.push_back(result->Collection().GetValue(0, row).GetValue<std::int32_t>());
    }
    std::sort(values.begin(), values.end());
    REQUIRE(values == std::vector<std::int32_t>{1, 2, 3, 4, 5});

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

TEST_CASE_METHOD(fragment_fixture,
                 "a bare distinct set-operation fragment owns its multiplicity",
                 "[integration][streaming_fragment][set_operation][setop_distinct_fragment]")
{
  std::string keyword;
  SECTION("EXCEPT") { keyword = "EXCEPT"; }
  SECTION("INTERSECT") { keyword = "INTERSECT"; }

  std::string const left =
    "SELECT k FROM (VALUES (1), (1), (2), (2), (NULL::INTEGER), (NULL::INTEGER)) l(k)";
  std::string const right = "SELECT k FROM (VALUES (1), (NULL::INTEGER)) r(k)";
  auto sorted_rows        = [](duckdb::QueryResult& result) {
    REQUIRE(result.ColumnCount() == 1);
    std::vector<std::string> rows;
    for (duckdb::idx_t row = 0; row < result.RowCount(); ++row) {
      rows.push_back(result.Collection().GetValue(0, row).ToString());
    }
    std::sort(rows.begin(), rows.end());
    return rows;
  };
  std::vector<std::string> expected;
  duckdb::vector<duckdb::LogicalType> expected_types;
  {
    sirius::test::scoped_sirius_setting cpu_execution{*con, "gpu_execution", false};
    auto cpu = con->Query(left + " " + keyword + " " + right);
    REQUIRE(cpu != nullptr);
    REQUIRE_FALSE(cpu->HasError());
    expected       = sorted_rows(*cpu);
    expected_types = cpu->GetTypes();
    REQUIRE(expected.size() == (keyword == "EXCEPT" ? 1 : 2));
    REQUIRE(expected_types == duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  }

  fragment_spec spec;
  spec.plan_source = [all_sql = left + " " + keyword + " ALL " + right](auto& context) {
    duckdb::Parser parser(context);
    parser.ParseQuery(all_sql);
    duckdb::Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    std::size_t set_operations                                  = 0;
    std::function<void(duckdb::LogicalOperator&)> make_distinct = [&](auto& node) {
      if (node.type == duckdb::LogicalOperatorType::LOGICAL_EXCEPT ||
          node.type == duckdb::LogicalOperatorType::LOGICAL_INTERSECT) {
        node.template Cast<duckdb::LogicalSetOperation>().setop_all = false;
        ++set_operations;
      }
      for (auto& child : node.children) {
        make_distinct(*child);
      }
    };
    make_distinct(*planner.plan);
    REQUIRE(set_operations == 1);

    auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
      duckdb::StatementType::SELECT_STATEMENT);
    prepared->names = planner.names;
    prepared->types = planner.types;
    duckdb::Optimizer optimizer(*planner.binder, context);
    auto plan = optimizer.Optimize(std::move(planner.plan));
    plan->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver verifier(true);
    verifier.VisitOperator(*plan);
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*plan);
    std::function<void(duckdb::LogicalOperator&)> require_no_wrapper = [&](auto& node) {
      REQUIRE(node.type != duckdb::LogicalOperatorType::LOGICAL_DISTINCT);
      for (auto& child : node.children) {
        require_no_wrapper(*child);
      }
    };
    require_no_wrapper(*plan);
    return bound_plan{std::move(plan), std::move(prepared)};
  };

  con->BeginTransaction();
  try {
    {
      streaming_fragment fragment(*con->context, std::move(spec));
      fragment.build();
      fragment.run();
      auto result = fragment.take_result();
      REQUIRE(result != nullptr);
      REQUIRE_FALSE(result->HasError());
      CHECK(result->GetTypes() == expected_types);
      CHECK(result->RowCount() == expected.size());
      CHECK(sorted_rows(*result) == expected);
    }
    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "a bare set-operation fragment refuses right-only native collation",
                 "[integration][streaming_fragment][set_operation][setop_child_collation]")
{
  std::string keyword;
  SECTION("EXCEPT") { keyword = "EXCEPT"; }
  SECTION("INTERSECT") { keyword = "INTERSECT"; }

  run_ok("CREATE TABLE coll_l (s VARCHAR);");
  run_ok("CREATE TABLE coll_r (s VARCHAR COLLATE nocase);");
  run_ok("INSERT INTO coll_l VALUES ('A'), ('B');");
  run_ok("INSERT INTO coll_r VALUES ('a');");
  run_ok("CHECKPOINT;");
  std::string const left  = "SELECT s FROM coll_l";
  std::string const right = "SELECT s FROM coll_r";
  {
    sirius::test::scoped_sirius_setting cpu_execution{*con, "gpu_execution", false};
    auto cpu = con->Query(left + " " + keyword + " " + right);
    REQUIRE(cpu != nullptr);
    REQUIRE_FALSE(cpu->HasError());
    REQUIRE(cpu->GetTypes() == duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::VARCHAR});
    REQUIRE(sirius::test::collect_rows(*cpu) ==
            std::vector<std::vector<std::string>>{{keyword == "EXCEPT" ? "B" : "A"}});
  }

  fragment_spec spec;
  spec.plan_source = [all_sql = left + " " + keyword + " ALL " + right](auto& context) {
    duckdb::Parser parser(context);
    parser.ParseQuery(all_sql);
    duckdb::Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    std::function<void(duckdb::LogicalOperator&)> make_distinct = [&](auto& node) {
      if (node.type == duckdb::LogicalOperatorType::LOGICAL_EXCEPT ||
          node.type == duckdb::LogicalOperatorType::LOGICAL_INTERSECT) {
        node.template Cast<duckdb::LogicalSetOperation>().setop_all = false;
      }
      for (auto& child : node.children) {
        make_distinct(*child);
      }
    };
    make_distinct(*planner.plan);

    auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
      duckdb::StatementType::SELECT_STATEMENT);
    prepared->names = planner.names;
    prepared->types = planner.types;
    duckdb::Optimizer optimizer(*planner.binder, context);
    auto plan = optimizer.Optimize(std::move(planner.plan));
    plan->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver verifier(true);
    verifier.VisitOperator(*plan);
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*plan);
    std::size_t set_operations                                            = 0;
    std::function<void(duckdb::LogicalOperator&)> require_right_collation = [&](auto& node) {
      REQUIRE(node.type != duckdb::LogicalOperatorType::LOGICAL_DISTINCT);
      if (node.type == duckdb::LogicalOperatorType::LOGICAL_EXCEPT ||
          node.type == duckdb::LogicalOperatorType::LOGICAL_INTERSECT) {
        ++set_operations;
        REQUIRE_FALSE(node.template Cast<duckdb::LogicalSetOperation>().setop_all);
        REQUIRE(node.types.size() == 1);
        REQUIRE(node.children.size() == 2);
        REQUIRE(node.children[0]->types.size() == 1);
        REQUIRE(node.children[1]->types.size() == 1);
        REQUIRE(duckdb::StringType::GetCollation(node.types[0]).empty());
        REQUIRE(duckdb::StringType::GetCollation(node.children[0]->types[0]).empty());
        REQUIRE(duckdb::StringType::GetCollation(node.children[1]->types[0]) == "nocase");
      }
      for (auto& child : node.children) {
        require_right_collation(*child);
      }
    };
    require_right_collation(*plan);
    REQUIRE(set_operations == 1);
    return bound_plan{std::move(plan), std::move(prepared)};
  };

  con->BeginTransaction();
  try {
    {
      streaming_fragment fragment(*con->context, std::move(spec));
      REQUIRE_THROWS_WITH(
        fragment.build(),
        ContainsSubstring("keys DuckDB compares through a collation or normalization"));
    }
    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-7: relay_from rejects a bad relay before any batch moves
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-7: relay_from checks its preconditions before moving data",
                 "[integration][streaming_fragment]")
{
  auto const integer_type =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});

  auto make_fragment = [&](duckdb::ClientContext& context,
                           const std::string& query,
                           std::vector<stream_id_t> outputs) {
    fragment_spec spec;
    spec.plan_source = sirius::test::sql_plan_source(query);
    spec.outputs     = std::move(outputs);
    return std::make_unique<streaming_fragment>(context, std::move(spec));
  };
  auto make_receiver = [&](stream_input_spec input) {
    fragment_spec spec;
    // SELECT *: a stream read cannot project a subset of its declared columns.
    spec.plan_source = sirius::test::sql_plan_source("SELECT * FROM sirius_stream_source(0)");
    spec.inputs[0]   = std::move(input);
    spec.outputs     = {1};
    return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
  };

  con->BeginTransaction();
  try {
    auto sender = make_fragment(*con->context, kLeafQuery, {0});
    sender->build();
    sender->run();

    // Each section throws and must leave the receiver's input open: the valid relay at the end
    // still delivers every row.
    auto require_receiver_still_open = [&](streaming_fragment& receiver) {
      REQUIRE(receiver.relay_from(*sender, 0, 0, 0) > 0);
      receiver.run();
      REQUIRE(drain_values(receiver, 1) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
    };

    SECTION("source was never built")
    {
      auto unbuilt  = make_fragment(*con->context, kLeafQuery, {0});
      auto receiver = make_receiver({{"a"}, integer_type, {0}});
      receiver->build();
      REQUIRE_THROWS_AS(receiver->relay_from(*unbuilt, 0, 0, 0), sirius::invalid_input_exception);
      require_receiver_still_open(*receiver);
    }

    SECTION("source's run() failed")
    {
      // A pin change between build() and run() fails the run without depending on I/O timing.
      auto failed = make_fragment(*con->context, kLeafQuery, {0});
      failed->build();
      con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state")
        ->get_scan_manager()
        .bump_pin_registry_epoch_for_testing();
      REQUIRE_THROWS(failed->run());

      auto receiver = make_receiver({{"a"}, integer_type, {0}});
      receiver->build();
      REQUIRE_THROWS_WITH(receiver->relay_from(*failed, 0, 0, 0),
                          ContainsSubstring("source fragment's run() failed"));
      require_receiver_still_open(*receiver);
    }

    SECTION("source is a result fragment")
    {
      auto result = make_fragment(*con->context, kLeafQuery, {});
      result->build();
      result->run();
      auto receiver = make_receiver({{"a"}, integer_type, {0}});
      receiver->build();
      REQUIRE_THROWS_AS(receiver->relay_from(*result, 0, 0, 0), sirius::invalid_input_exception);
      require_receiver_still_open(*receiver);
    }

    SECTION("source is on another ClientContext")
    {
      auto other_con =
        std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
      other_con->BeginTransaction();
      auto foreign = make_fragment(*other_con->context, kLeafQuery, {0});
      foreign->build();
      foreign->run();
      other_con->Rollback();

      auto receiver = make_receiver({{"a"}, integer_type, {0}});
      receiver->build();
      REQUIRE_THROWS_AS(receiver->relay_from(*foreign, 0, 0, 0), sirius::invalid_input_exception);
      require_receiver_still_open(*receiver);
    }

    SECTION("input stream was never declared")
    {
      auto receiver = make_receiver({{"a"}, integer_type, {0}});
      receiver->build();
      REQUIRE_THROWS_AS(receiver->relay_from(*sender, 0, 9, 0), sirius::invalid_input_exception);
      require_receiver_still_open(*receiver);
    }

    SECTION("sender is not in the expected set")
    {
      auto receiver = make_receiver({{"a"}, integer_type, {0}});
      receiver->build();
      REQUIRE_THROWS_AS(receiver->relay_from(*sender, 0, 0, 5), sirius::invalid_input_exception);
      require_receiver_still_open(*receiver);
    }

    SECTION("column count differs from the declared input")
    {
      auto receiver = make_receiver({{"a", "b"},
                                     sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
                                       duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER}),
                                     {0}});
      receiver->build();
      REQUIRE_THROWS_AS(receiver->relay_from(*sender, 0, 0, 0), sirius::invalid_input_exception);
    }

    SECTION("column type differs from the declared input")
    {
      auto receiver = make_receiver(
        {{"a"},
         sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT}),
         {0}});
      receiver->build();
      REQUIRE_THROWS_AS(receiver->relay_from(*sender, 0, 0, 0), sirius::invalid_input_exception);
    }

    SECTION("target has already run")
    {
      auto receiver = make_receiver({{"a"}, integer_type, {0}});
      receiver->build();
      receiver->close_input(0, 0);
      receiver->run();
      REQUIRE_THROWS_AS(receiver->relay_from(*sender, 0, 0, 0), sirius::invalid_input_exception);
    }

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-8: failure paths and single-use calls
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-8: failed and out-of-order calls throw and release the window",
                 "[integration][streaming_fragment]")
{
  auto make_fragment = [&](const std::string& query, std::vector<stream_id_t> outputs) {
    fragment_spec spec;
    spec.plan_source = sirius::test::sql_plan_source(query);
    spec.outputs     = std::move(outputs);
    return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
  };
  // A later fragment on the connection builds and runs, so the window was released.
  auto require_window_free = [&] {
    auto next = make_fragment(kLeafQuery, {0});
    next->build();
    next->run();
    REQUIRE(drain_values(*next, 0) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
  };

  con->BeginTransaction();
  try {
    SECTION("run() twice")
    {
      auto fragment = make_fragment(kLeafQuery, {0});
      fragment->build();
      fragment->run();
      REQUIRE_THROWS_AS(fragment->run(), sirius::invalid_input_exception);
    }

    SECTION("pull() before run()")
    {
      auto fragment = make_fragment(kLeafQuery, {0});
      fragment->build();
      REQUIRE_THROWS_AS(fragment->pull(0), sirius::invalid_input_exception);
      fragment->run();
    }

    SECTION("take_result() on a streaming fragment")
    {
      auto fragment = make_fragment(kLeafQuery, {0});
      fragment->build();
      fragment->run();
      REQUIRE_THROWS_AS(fragment->take_result(), sirius::invalid_input_exception);
    }

    SECTION("take_result() twice, and output_batch_count() on a result fragment")
    {
      auto fragment = make_fragment(kLeafQuery, {});
      fragment->build();
      fragment->run();
      REQUIRE_THROWS_AS(fragment->output_batch_count(0), sirius::invalid_input_exception);
      REQUIRE(fragment->take_result() != nullptr);
      REQUIRE_THROWS_AS(fragment->take_result(), sirius::invalid_input_exception);
    }

    SECTION("prepared types that do not match the plan")
    {
      fragment_spec spec;
      spec.plan_source =
        [leaf = sirius::test::sql_plan_source(kLeafQuery)](duckdb::ClientContext& context) {
          auto bound     = leaf(context);
          bound.prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
            duckdb::StatementType::SELECT_STATEMENT);
          bound.prepared->names = {"a", "b"};
          bound.prepared->types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::VARCHAR};
          return bound;
        };
      streaming_fragment fragment(*con->context, std::move(spec));
      REQUIRE_THROWS_AS(fragment.build(), sirius::invalid_input_exception);
      // A failed build() is single-shot, rather than failing later on a half-registered session.
      REQUIRE_THROWS_WITH(fragment.build(), ContainsSubstring("cannot be retried"));
      require_window_free();
    }

    SECTION("a HUGEINT prepared column over a BIGINT plan column")
    {
      fragment_spec spec;
      spec.plan_source =
        [leaf = sirius::test::sql_plan_source("SELECT a::BIGINT FROM (VALUES (-7), (2)) t(a)")](
          duckdb::ClientContext& context) {
          auto bound     = leaf(context);
          bound.prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
            duckdb::StatementType::SELECT_STATEMENT);
          bound.prepared->names = {duckdb::Identifier("a")};
          bound.prepared->types = {duckdb::LogicalType::HUGEINT};
          return bound;
        };
      // The planner keeps SUM's HUGEINT, so a BIGINT plan column under it is a real mismatch.
      streaming_fragment fragment(*con->context, std::move(spec));
      REQUIRE_THROWS_AS(fragment.build(), sirius::invalid_input_exception);
      require_window_free();
    }

    SECTION("a SUM result keeps DuckDB's HUGEINT type")
    {
      auto fragment = make_fragment("SELECT sum(a::BIGINT) AS s FROM (VALUES (-7), (2)) t(a)", {});
      fragment->build();
      fragment->run();
      auto result = fragment->take_result();
      REQUIRE(result->GetTypes() ==
              duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::HUGEINT});
      REQUIRE(result->RowCount() == 1);
      // A sign-dropping widen would turn -5 into a value no int64 holds.
      REQUIRE(result->Collection().GetValue(0, 0).GetValue<std::int64_t>() == -5);
    }

    SECTION("a failed run() poisons outputs, refuses a retry, and frees the window")
    {
      // A pin change between build() and run() fails the run without depending on I/O timing:
      // the scan cache may already hold a small file, so deleting it is not a reliable failure.
      auto fragment = make_fragment(kLeafQuery, {0});
      fragment->build();
      con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state")
        ->get_scan_manager()
        .bump_pin_registry_epoch_for_testing();

      std::string cause;
      try {
        fragment->run();
      } catch (std::exception const& e) {
        cause = e.what();
      }
      REQUIRE_FALSE(cause.empty());
      // The poisoned output surfaces the run's cause, not an empty or finished stream.
      REQUIRE_THROWS_WITH(fragment->pull(0), cause);
      REQUIRE_FALSE(fragment->drained(0));
      REQUIRE_THROWS_WITH(fragment->run(), ContainsSubstring("previous run() failed"));
      require_window_free();
    }

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-9: a hash-partitioned sink routes each key to one destination from every sender
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-9: hash-partitioned senders agree on each key's destination",
                 "[integration][streaming_fragment]")
{
  // Both senders emit the same INTEGER keys, so a key split across destinations means the
  // senders hashed it differently.
  std::string values = "SELECT a FROM (VALUES ";
  for (int k = 1; k <= 20; ++k) {
    values += (k > 1 ? ", (" : "(") + std::to_string(k) + ")";
  }
  values += ") t(a)";

  con->BeginTransaction();
  try {
    auto make_sender = [&] {
      fragment_spec spec;
      spec.plan_source  = sirius::test::sql_plan_source(values);
      spec.outputs      = {0, 1};
      spec.partitioning = sirius::op::partition_spec{{0}};
      return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
    };
    auto first  = make_sender();
    auto second = make_sender();
    for (auto* sender : {first.get(), second.get()}) {
      sender->build();
      sender->run();
    }

    std::vector<std::vector<std::int32_t>> per_destination;
    for (stream_id_t destination : {0, 1}) {
      fragment_spec spec;
      spec.plan_source = sirius::test::sql_plan_source("SELECT * FROM sirius_stream_source(0)");
      spec.inputs[0]   = stream_input_spec{
          {"a"},
        sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
          {0, 1}};
      spec.outputs = {1};
      streaming_fragment receiver(*con->context, std::move(spec));
      receiver.build();
      receiver.relay_from(*first, destination, 0, 0);
      receiver.relay_from(*second, destination, 0, 1);
      receiver.run();
      per_destination.push_back(drain_values(receiver, 1));
    }

    std::vector<std::int32_t> all;
    for (const auto& received : per_destination) {
      REQUIRE_FALSE(received.empty());
      // Sorted, so each key's two copies are adjacent.
      REQUIRE(received.size() % 2 == 0);
      for (std::size_t i = 0; i < received.size(); i += 2) {
        REQUIRE(received[i] == received[i + 1]);
      }
      all.insert(all.end(), received.begin(), received.end());
    }
    std::sort(all.begin(), all.end());
    std::vector<std::int32_t> expected;
    for (int k = 1; k <= 20; ++k) {
      expected.push_back(k);
      expected.push_back(k);
    }
    REQUIRE(all == expected);

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-9b: senders planned with different integer widths agree on each key's destination
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-9b: INTEGER, BIGINT and HUGEINT senders route each key to the same "
                 "destination",
                 "[integration][streaming_fragment]")
{
  // cuDF hashes raw bytes, so without the per-type key cast the senders would split matching
  // keys across destinations. The HUGEINT sender partitions on a SUM output.
  std::string keys;
  for (int k = 1; k <= 20; ++k) {
    keys += (k > 1 ? ", (" : "(") + std::to_string(k) + ")";
  }

  con->BeginTransaction();
  try {
    auto make_sender = [&](const std::string& query) {
      fragment_spec spec;
      spec.plan_source  = sirius::test::sql_plan_source(query);
      spec.outputs      = {0, 1};
      spec.partitioning = sirius::op::partition_spec{{0}};
      auto sender       = std::make_unique<streaming_fragment>(*con->context, std::move(spec));
      sender->build();
      sender->run();
      return sender;
    };
    auto narrow = make_sender("SELECT a FROM (VALUES " + keys + ") t(a)");
    auto wide   = make_sender("SELECT a::BIGINT AS a FROM (VALUES " + keys + ") t(a)");
    auto summed =
      make_sender("SELECT sum(a::BIGINT) AS a FROM (VALUES " + keys + ") t(a) GROUP BY a");
    REQUIRE(narrow->sink_types()[0].id() == sirius::type_id::INTEGER);
    REQUIRE(wide->sink_types()[0].id() == sirius::type_id::BIGINT);
    REQUIRE(summed->sink_types()[0].id() == sirius::type_id::HUGEINT);

    auto drain_keys = [](streaming_fragment& sender, stream_id_t destination) {
      std::vector<std::int64_t> values;
      while (auto batch = sender.pull(destination)) {
        auto wide = cudf::cast(sirius::get_cudf_table_view(**batch).column(0),
                               cudf::data_type{cudf::type_id::INT64});
        auto host = sirius::test::operator_utils::copy_column_to_host<std::int64_t>(*wide);
        values.insert(values.end(), host.begin(), host.end());
      }
      std::sort(values.begin(), values.end());
      return values;
    };

    std::size_t routed = 0;
    for (stream_id_t destination : {0, 1}) {
      auto const from_narrow = drain_keys(*narrow, destination);
      auto const from_wide   = drain_keys(*wide, destination);
      auto const from_summed = drain_keys(*summed, destination);
      // Both destinations get keys, so matching sets are not just "everything went to one".
      REQUIRE_FALSE(from_narrow.empty());
      REQUIRE(from_narrow == from_wide);
      REQUIRE(from_narrow == from_summed);
      routed += from_narrow.size();
    }
    REQUIRE(routed == 20);

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-10: build() holds no query window, so fragments build up front and run in any order
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-10: fragments built up front run in any order",
                 "[integration][streaming_fragment]")
{
  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx != nullptr);

  con->BeginTransaction();
  try {
    auto make_sender = [&](const char* query) {
      fragment_spec spec;
      spec.plan_source = sirius::test::sql_plan_source(query);
      spec.outputs     = {0};
      return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
    };
    auto first  = make_sender("SELECT a FROM (VALUES (1), (2), (3)) t(a)");
    auto second = make_sender("SELECT a FROM (VALUES (4), (5), (6)) t(a)");

    fragment_spec receiver_spec;
    receiver_spec.plan_source =
      sirius::test::sql_plan_source("SELECT a FROM sirius_stream_source(0)");
    receiver_spec.inputs[0] = stream_input_spec{
      {"a"},
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      {0, 1}};
    receiver_spec.outputs = {1};
    streaming_fragment receiver(*con->context, std::move(receiver_spec));

    receiver.build();
    first->build();
    second->build();
    REQUIRE_FALSE(sirius_ctx->is_query_lifecycle_active());

    second->run();
    first->run();
    receiver.relay_from(*first, 0, 0, 0);
    receiver.relay_from(*second, 0, 0, 1);
    receiver.run();
    REQUIRE(drain_values(receiver, 1) == std::vector<std::int32_t>{1, 2, 3, 4, 5, 6});

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-11: other queries between a fragment's build() and run() leave its plan intact
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-11: another fragment and a transparent query between build and run",
                 "[integration][streaming_fragment]")
{
  auto const parquet = lineitem_parquet_path();
  REQUIRE(fs::exists(parquet));
  auto const scan =
    "SELECT l_orderkey FROM read_parquet('" + parquet.string() + "') WHERE l_quantity < 2";
  auto expected = con->Query("SELECT count(*) FROM (" + scan + ") t");
  REQUIRE_FALSE(expected->HasError());
  auto const expected_rows =
    static_cast<std::size_t>(expected->Collection().GetValue(0, 0).GetValue<std::int64_t>());
  REQUIRE(expected_rows > 0);

  con->BeginTransaction();
  try {
    auto make_scan = [&] {
      fragment_spec spec;
      spec.plan_source = sirius::test::sql_plan_source(scan);
      spec.outputs     = {0};
      return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
    };
    auto later = make_scan();
    later->build();

    // A full window in between: its cleanup resets the scan manager and task creator state.
    auto between = make_scan();
    between->build();
    between->run();
    REQUIRE(drain_row_count(*between, 0) == expected_rows);
    auto transparent = con->Query("SELECT count(*) FROM nation");
    REQUIRE_FALSE(transparent->HasError());

    later->run();
    REQUIRE(drain_row_count(*later, 0) == expected_rows);

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-12: a stale plan, an open input, and a window already held on this connection
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-12: run() rejects a stale plan and open inputs, build() a held window",
                 "[integration][streaming_fragment]")
{
  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx != nullptr);
  auto make_leaf = [&] {
    fragment_spec spec;
    spec.plan_source = sirius::test::sql_plan_source(kLeafQuery);
    spec.outputs     = {0};
    return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
  };

  con->BeginTransaction();
  try {
    SECTION("a pin change between build() and run() fails the run")
    {
      auto stale = make_leaf();
      stale->build();
      sirius_ctx->get_scan_manager().bump_pin_registry_epoch_for_testing();
      REQUIRE_THROWS_WITH(stale->run(), ContainsSubstring("pinned or unpinned"));
      REQUIRE_THROWS_WITH(stale->pull(0), ContainsSubstring("pinned or unpinned"));
      REQUIRE_THROWS_WITH(stale->run(), ContainsSubstring("previous run() failed"));

      auto next = make_leaf();
      next->build();
      next->run();
      REQUIRE(drain_values(*next, 0) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
    }

    SECTION("run() with an input still open throws and leaves the fragment runnable")
    {
      auto sender = make_leaf();
      sender->build();
      sender->run();

      fragment_spec spec;
      spec.plan_source = sirius::test::sql_plan_source("SELECT a FROM sirius_stream_source(0)");
      spec.inputs[0]   = stream_input_spec{
          {"a"},
        sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
          {0, 1}};
      spec.outputs = {1};
      streaming_fragment receiver(*con->context, std::move(spec));
      receiver.build();
      receiver.relay_from(*sender, 0, 0, 0);

      REQUIRE_THROWS_WITH(receiver.run(), ContainsSubstring("still open"));
      receiver.close_input(0, 1);
      receiver.run();
      REQUIRE(drain_values(receiver, 1) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
    }

    SECTION("build() inside a window already held on this connection throws")
    {
      auto fragment = make_leaf();
      {
        query_window window(*sirius_ctx, *con->context, "frag12_outer");
        REQUIRE_THROWS_WITH(fragment->build(),
                            ContainsSubstring("Nested Sirius execution windows"));
      }
      REQUIRE_THROWS_WITH(fragment->build(), ContainsSubstring("cannot be retried"));
    }

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-13: runs on two connections from two threads
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-13: fragments on two connections run from two threads",
                 "[integration][streaming_fragment]")
{
  auto other_con =
    std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());

  con->BeginTransaction();
  other_con->BeginTransaction();
  try {
    auto make_leaf = [&](duckdb::Connection& connection, const char* query) {
      fragment_spec spec;
      spec.plan_source = sirius::test::sql_plan_source(query);
      spec.outputs     = {0};
      return std::make_unique<streaming_fragment>(*connection.context, std::move(spec));
    };
    auto first  = make_leaf(*con, "SELECT a FROM (VALUES (1), (2), (3)) t(a)");
    auto second = make_leaf(*other_con, "SELECT a FROM (VALUES (4), (5), (6)) t(a)");
    first->build();
    second->build();

    std::exception_ptr first_error;
    std::exception_ptr second_error;
    std::thread first_run([&] {
      try {
        first->run();
      } catch (...) {
        first_error = std::current_exception();
      }
    });
    std::thread second_run([&] {
      try {
        second->run();
      } catch (...) {
        second_error = std::current_exception();
      }
    });
    first_run.join();
    second_run.join();
    if (first_error) { std::rethrow_exception(first_error); }
    if (second_error) { std::rethrow_exception(second_error); }

    REQUIRE(drain_values(*first, 0) == std::vector<std::int32_t>{1, 2, 3});
    REQUIRE(drain_values(*second, 0) == std::vector<std::int32_t>{4, 5, 6});

    other_con->Rollback();
    con->Rollback();
  } catch (...) {
    other_con->Rollback();
    con->Rollback();
    throw;
  }
}

namespace {
std::unique_ptr<duckdb::DuckDB> open_fragment_db(unsigned slots = 1)
{
  sirius::test::scratch_dir scratch{"shared_fragments"};
  auto const config = scratch.path() / "fragment_slots.yaml";
  std::ofstream(config) << R"(sirius:
  max_concurrent_queries: )"
                        << slots << R"(
  topology: {num_gpus: 1}
  space:
    gpu: [{device_id: 0, memory_capacity: 2Gi}]
    host: [{numa_id: 0, memory_capacity: 4Gi}]
)";
  return sirius::test::open_sirius_db(nullptr, config);
}
}  // namespace

TEST_CASE("A late shared window inherits its admission before an independent SQL window",
          "[isolated_context][shared_fragment][window_priority]")
{
  auto db = open_fragment_db(2);
  duckdb::Connection a(*db), b(*db);
  auto runtime = sirius::test::get_registered_sirius_context(a);
  auto run     = [&](duckdb::Connection& con, query_window& window) {
    queue_priority key;
    sirius::test::with_initialized_engine(
      con,
      kLeafQuery,
      [&](sirius::sirius_engine& engine) {
        auto const scheduled = engine.new_scheduled;
        REQUIRE_FALSE(scheduled.empty());
        engine.execute();
        auto result = engine.get_result();
        REQUIRE(result);
        REQUIRE_FALSE(result->HasError());
        CHECK(result->RowCount() == kLeafRows);
        key = scheduled.front()->get_priority();
        CHECK(key.order.execution_rank == 0);
        CHECK(scheduled.front()->get_query_id() == window.query_id());
      },
      window.query_id());
    return key;
  };

  constexpr query_admission::attempt_key id{42, 43, 44};
  auto owner  = runtime->acquire_shared_admission({id});
  auto handle = owner.bind(id);
  query_window early(*runtime, *a.context, "A1", query_access::query, std::nullopt, handle);
  auto const a1 = run(a, early);
  REQUIRE_FALSE(std::move(early).finish().failure());

  // A owns its slot across the gap. B opens before A2 and keeps its own permit throughout.
  query_window ordinary(*runtime, *b.context, "B");
  auto const other = run(b, ordinary);
  query_window late(*runtime, *a.context, "A2", query_access::query, std::nullopt, handle);
  REQUIRE(sirius::value_of(ordinary.query_id()) < sirius::value_of(late.query_id()));
  REQUIRE(runtime->admission_counts().active_queries == 2);
  owner.finish();
  auto const a2 = run(a, late);
  CHECK(a1.order == a2.order);
  CHECK(a1 < a2);
  CHECK(a2 < other);
  CHECK(other.order.admission_order == sirius::value_of(ordinary.query_id()));
  REQUIRE_FALSE(std::move(late).finish().failure());
  CHECK(runtime->admission_counts().active_queries == 1);
  REQUIRE_FALSE(std::move(ordinary).finish().failure());
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE("Repository spill reverses window scheduling order across shared admissions",
          "[isolated_context][shared_fragment][window_priority][spill_window_order]")
{
  using Tier = cucascade::memory::Tier;
  enum class scenario { crossed, subscribed, siblings };
  auto const mode       = GENERATE(scenario::crossed, scenario::subscribed, scenario::siblings);
  auto const siblings   = mode == scenario::siblings;
  auto const subscribed = mode == scenario::subscribed;

  auto db = open_fragment_db(siblings ? 1 : 2);
  duckdb::Connection a(*db), b(*db);
  auto runtime = sirius::test::get_registered_sirius_context(a);
  constexpr query_admission::attempt_key key{42, 43, 44};
  auto owner = runtime->acquire_shared_admission({key});
  std::optional<duckdb::SiriusContext::SharedAdmission> first_binding;
  if (siblings) first_binding.emplace(owner.bind(key));

  // A owns the earlier permit, but opens its window after B. With one permit both are A's.
  query_window first(
    *runtime, *b.context, "first", query_access::query, std::nullopt, first_binding);
  query_window late(
    *runtime, *a.context, "late", query_access::query, std::nullopt, owner.bind(key));
  REQUIRE(first.query_id() < late.query_id());
  REQUIRE(runtime->admission_counts().active_queries == (siblings ? 1 : 2));
  owner.finish();

  auto* gpu = runtime->get_memory_manager().get_memory_space(Tier::GPU, 0);
  REQUIRE(gpu);
  auto put = [&](query_window& window) {
    auto batch = sirius::test::operator_utils::make_numeric_batch<std::int32_t>(
      *gpu, std::vector<std::int32_t>(1024, 42), cudf::type_id::INT32);
    auto repo = std::make_unique<cucascade::shared_data_repository>();
    repo->add_data_batch(batch);
    runtime->get_data_repository_manager(window.query_id())
      ->add_new_repository(0, "out", std::move(repo));
    return batch;
  };
  auto first_batch = put(first);
  auto late_batch  = put(late);
  auto const bytes = first_batch->to_read_only().get_data()->get_size_in_bytes();
  REQUIRE(bytes > 0);
  REQUIRE(late_batch->to_read_only().get_data()->get_size_in_bytes() == bytes);

  // One batch is sufficient. Skip subscribed inputs even on the preferred victim.
  if (subscribed) first_batch->subscribe();
  auto& executor   = runtime->get_downgrade_executor(gpu->get_id());
  auto const freed = executor.request_free_memory_and_wait(bytes);
  if (subscribed) first_batch->unsubscribe();
  CHECK(freed == bytes);
  bool const spill_first = mode == scenario::crossed;
  CHECK(first_batch->to_read_only().get_current_tier() == (spill_first ? Tier::HOST : Tier::GPU));
  CHECK(late_batch->to_read_only().get_current_tier() == (spill_first ? Tier::GPU : Tier::HOST));

  auto consume = [&](query_window& window, const auto& batch) {
    auto& repo = runtime->get_data_repository_manager(window.query_id())->get_repository(0, "out");
    CHECK(repo->pop_data_batch_by_id(batch->get_batch_id()) == batch);
    CHECK_FALSE(std::move(window).finish().failure());
  };
  consume(late, late_batch);
  consume(first, first_batch);
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE("Shared planning rejects nested admission before it can wait on its own slot",
          "[isolated_context][streaming_fragment][shared_fragment][shared_planning]")
{
  auto db = open_fragment_db();
  duckdb::Connection con(*db);
  auto runtime = sirius::test::get_registered_sirius_context(con);
  auto& ctx    = *con.context;
  execute_sql(con, "CREATE TABLE vectors(id INTEGER, vec FLOAT[3])");
  const auto knn = sirius::test::sql_plan_source(
    "SELECT id FROM sirius_knn_search('vectors', 'vec', [1,2,3]::FLOAT[3], k => 1)");
  fragment_spec control;
  control.plan_source = knn;
  streaming_fragment ordinary(ctx, std::move(control));
  REQUIRE_THROWS_WITH(ctx.RunFunctionInTransaction([&] { ordinary.build(); }),
                      ContainsSubstring("must be pinned"));

  constexpr query_admission::attempt_key key{11, 12, 13};
  auto owner  = runtime->acquire_shared_admission({key});
  auto reject = [&](logical_plan_source source) {
    fragment_spec spec;
    spec.admission   = owner.bind(key);
    spec.plan_source = std::move(source);
    streaming_fragment fragment(ctx, std::move(spec));
    auto build = std::async(std::launch::async,
                            [&] { ctx.RunFunctionInTransaction([&] { fragment.build(); }); });
    // Interrupt a regressed binder instead of hanging the suite. Only rejection counts.
    auto const ready = build.wait_for(3s) == std::future_status::ready;
    if (!ready) con.Interrupt();
    CHECK_THROWS_WITH(build.get(),
                      ContainsSubstring("nested admission during shared fragment planning"));
    CHECK(ready);
    auto const c = runtime->admission_counts();
    CHECK(c.active_queries == 1);
    CHECK(c.planners == 0);
    CHECK(c.maintenance_waiters == 0);
    CHECK(c.queued_queries == 0);
    CHECK_FALSE(c.maintenance_active);
  };
  // This table function requests maintenance from inside DuckDB's bind callback.
  reject(knn);
  reject([&](auto& context) -> bound_plan {
    query_window nested(*runtime, context, "nested");
    return {};
  });
  reject([&](auto& context) -> bound_plan {
    duckdb::SiriusContext::SlotGuard nested(*runtime, context, query_access::planning);
    return {};
  });
  reject([&](auto& context) -> bound_plan {
    auto nested = runtime->acquire_pinned_update_guard(context);
    return {};
  });
  reject([&](auto&) -> bound_plan {
    auto const end = steady_clock::now() + 1s;
    auto nested    = admission::acquire(*runtime, [=] { return steady_clock::now() >= end; });
    return {};
  });
  reject([&](auto&) -> bound_plan {
    auto nested = runtime->acquire_shared_admission({{11, 12, 14}, {}, steady_clock::now() + 1s});
    return {};
  });

  // A rejected recursive build must leave the outer stream binding intact.
  auto outer        = stream_passthrough();
  outer.admission   = owner.bind(key);
  outer.plan_source = [source = std::move(outer.plan_source)](auto& context) {
    auto catalog  = catalog_for(context);
    auto original = catalog->get(0).repository;
    streaming_fragment nested(context, stream_passthrough());
    REQUIRE_THROWS_AS(nested.build(), duckdb::InvalidInputException);
    CHECK(catalog->get(0).repository == original);
    return source(context);
  };
  streaming_fragment receiver(ctx, std::move(outer));
  ctx.RunFunctionInTransaction([&] { receiver.build(); });
  CHECK_FALSE(catalog_for(ctx)->contains(0));
  owner.finish();
  ctx.ClearInterrupt();
  {
    duckdb::SiriusContext::SlotGuard maintenance(*runtime, ctx, query_access::maintenance);
    CHECK(runtime->admission_counts().maintenance_active);
  }
  streaming_fragment next(ctx, values_leaf());
  ctx.RunFunctionInTransaction([&] { next.build(); });
  check_reuse(*runtime, ctx, next);
}

TEST_CASE("Rejected builds on a different thread preserve the outer connection's stream",
          "[isolated_context][streaming_fragment][shared_fragment][shared_planning]")
{
  auto db = open_fragment_db();
  duckdb::Connection con(*db);
  auto runtime = sirius::test::get_registered_sirius_context(con);
  auto& ctx    = *con.context;
  constexpr query_admission::attempt_key key{21, 22, 23};
  auto owner = runtime->acquire_shared_admission({key});
  {
    auto const shared = GENERATE(true, false);
    CAPTURE(shared);
    auto outer        = stream_passthrough();
    outer.admission   = owner.bind(key);
    outer.plan_source = [&, source = std::move(outer.plan_source)](auto& context) {
      auto catalog  = catalog_for(context);
      auto original = catalog->get(0).repository;
      bool called   = false;
      // Hand the connection over exclusively until get() returns.
      auto nested = std::async(std::launch::async, [&] {
        auto spec = stream_passthrough();
        if (shared) spec.admission = owner.bind(key);
        spec.plan_source = [&](auto&) -> bound_plan {
          called = true;
          return {};
        };
        streaming_fragment other(context, std::move(spec));
        other.build();
      });
      CHECK_THROWS_WITH(nested.get(),
                        ContainsSubstring("nested admission during shared fragment planning"));
      CHECK_FALSE(called);
      REQUIRE(catalog->contains(0));
      CHECK(catalog->get(0).repository == original);
      return source(context);
    };
    streaming_fragment receiver(ctx, std::move(outer));
    ctx.RunFunctionInTransaction([&] { receiver.build(); });
    CHECK_FALSE(catalog_for(ctx)->contains(0));
    CHECK(runtime->admission_counts().planners == 0);
  }
  owner.finish();
  check_idle(*runtime, ctx);
}

TEST_CASE("Local fragment builds observe cancellation during physical planning",
          "[isolated_context][streaming_fragment][shared_fragment][shared_planning]")
{
  auto db = open_fragment_db();
  duckdb::Connection con(*db);
  auto runtime  = sirius::test::get_registered_sirius_context(con);
  auto& ctx     = *con.context;
  auto counters = runtime->physical_counters();
  enum class signal { independent, shared, cancel, unavailable };
  for (auto mode : {signal::independent, signal::shared, signal::cancel, signal::unavailable}) {
    CAPTURE(static_cast<int>(mode));
    constexpr query_admission::attempt_key key{24, 25, 26};
    auto spec = values_leaf();
    std::optional<query_admission::shared_owner> owner;
    if (mode != signal::independent) {
      owner.emplace(runtime->acquire_shared_admission({key}));
      spec.admission = owner->bind(key);
    }
    bool reached                         = false;
    absl::Cleanup reset                  = [&] { counters->after_lowering_for_testing = {}; };
    counters->after_lowering_for_testing = [&] {
      reached = true;
      if (mode == signal::cancel)
        owner->cancel();
      else if (mode == signal::unavailable)
        runtime->mark_runtime_unavailable();
      else
        con.Interrupt();
    };
    streaming_fragment fragment(ctx, std::move(spec));
    auto build = [&] { ctx.RunFunctionInTransaction([&] { fragment.build(); }); };
    if (mode == signal::unavailable)
      CHECK_THROWS_AS(build(), duckdb::SiriusRuntimeUnavailableException);
    else
      CHECK_THROWS_AS(build(), duckdb::InterruptException);
    CHECK(reached);
    CHECK_THROWS_AS(fragment.sink_types(), sirius::invalid_input_exception);
    counters->after_lowering_for_testing = {};
    if (owner) owner->finish();
    CHECK(runtime->admission_counts().planners == 0);
    check_idle(*runtime, ctx);
    if (mode == signal::unavailable) break;
    ctx.ClearInterrupt();
    streaming_fragment next(ctx, values_leaf());
    ctx.RunFunctionInTransaction([&] { next.build(); });
    check_reuse(*runtime, ctx, next);
  }
}

TEST_CASE("Shared cancellation during lowering leaves distributed query numbering untouched",
          "[isolated_context][streaming_fragment][shared_fragment][shared_planning]")
{
  using namespace sirius::test::exchange_utils;
  auto db = open_fragment_db();
  duckdb::Connection con(*db);
  auto& ctx    = *con.context;
  auto runtime = sirius::test::get_registered_sirius_context(con);
  auto& gpu    = *runtime->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  loopback_hub hub(2);
  frame_ring send(4, 64 << 10), recv(8, 64 << 10);
  frame_ring peer_send(4, 64 << 10), peer_recv(8, 64 << 10);
  auto local = hub.attach(0, send, recv);
  auto peer  = hub.attach(1, peer_send, peer_recv);
  sirius::exchange::exchange_service other(*peer, peer_send, peer_recv, gpu, nullptr);
  auto service =
    std::make_shared<sirius::exchange::exchange_service>(*local, send, recv, gpu, nullptr);
  // A regression must fail promptly instead of waiting for the peer's plan.
  // Only the connection's interrupt type and an unspent number count as success.
  service->abort(1, "unexpected distributed plan after cancellation");
  runtime->set_exchange_service_for_testing(service);
  auto counters       = runtime->physical_counters();
  absl::Cleanup reset = [&] {
    counters->after_lowering_for_testing = {};
    runtime->set_exchange_service_for_testing(nullptr);
  };
  duckdb::session_operator_params(ctx).exchange_peers = {"127.0.0.1:1", "127.0.0.1:2"};
  constexpr query_admission::attempt_key key{27, 28, 29};
  auto owner                           = runtime->acquire_shared_admission({key});
  auto spec                            = values_leaf();
  spec.admission                       = owner.bind(key);
  bool reached                         = false;
  counters->after_lowering_for_testing = [&] {
    reached = true;
    owner.cancel();
  };
  streaming_fragment fragment(ctx, std::move(spec));
  CHECK_THROWS_AS(ctx.RunFunctionInTransaction([&] { fragment.build(); }),
                  duckdb::InterruptException);
  CHECK(reached);
  CHECK(duckdb::get_sirius_connection_state(ctx)->planned_distributed_query == 0);
  CHECK(runtime->next_distributed_query(ctx) == 1);
  owner.finish();
  check_idle(*runtime, ctx);
}

TEST_CASE("Shared planning rechecks health and interruption before physical lowering",
          "[isolated_context][streaming_fragment][shared_fragment][shared_planning]")
{
  auto db = open_fragment_db();
  duckdb::Connection con(*db);
  auto runtime                         = sirius::test::get_registered_sirius_context(con);
  auto& ctx                            = *con.context;
  auto counters                        = runtime->physical_counters();
  unsigned lowered                     = 0;
  absl::Cleanup reset                  = [&] { counters->after_lowering_for_testing = {}; };
  counters->after_lowering_for_testing = [&] { ++lowered; };

  enum class signal { connection, cancel, stop, deadline, unavailable };
  // Keep the irreversible failure last. Every other case must allow reuse.
  for (auto mode :
       {signal::connection, signal::cancel, signal::stop, signal::deadline, signal::unavailable}) {
    CAPTURE(static_cast<int>(mode));
    constexpr query_admission::attempt_key key{14, 15, 16};
    std::stop_source stop;
    auto const deadline =
      mode == signal::deadline ? steady_clock::now() + 200ms : steady_clock::time_point::max();
    auto owner       = runtime->acquire_shared_admission({key, stop.get_token(), deadline});
    auto spec        = values_leaf();
    spec.admission   = owner.bind(key);
    bool called      = false;
    spec.plan_source = [&, source = std::move(spec.plan_source)](auto& context) {
      auto bound = source(context);
      called     = true;
      switch (mode) {
        case signal::connection: con.Interrupt(); break;
        case signal::cancel: owner.cancel(); break;
        case signal::stop: stop.request_stop(); break;
        case signal::deadline: std::this_thread::sleep_until(deadline); break;
        case signal::unavailable: runtime->mark_runtime_unavailable(); break;
      }
      return bound;
    };
    streaming_fragment fragment(ctx, std::move(spec));
    auto const before = lowered;
    auto build        = [&] { ctx.RunFunctionInTransaction([&] { fragment.build(); }); };
    if (mode == signal::unavailable) {
      CHECK_THROWS_AS(build(), duckdb::SiriusRuntimeUnavailableException);
    } else {
      CHECK_THROWS_AS(build(), duckdb::InterruptException);
    }
    CHECK(called);
    CHECK(lowered == before);
    CHECK_THROWS_AS(fragment.sink_types(), sirius::invalid_input_exception);
    owner.finish();
    CHECK(runtime->admission_counts().planners == 0);
    check_idle(*runtime, ctx);
    if (mode == signal::unavailable) break;

    streaming_fragment next(ctx, values_leaf());
    ctx.RunFunctionInTransaction([&] { next.build(); });
    CHECK(lowered > before);
    check_reuse(*runtime, ctx, next);
  }
}

TEST_CASE("Shared publication rechecks the member even when the owner remains live",
          "[isolated_context][shared_fragment][dynamic_deadline]")
{
  auto db = open_fragment_db();
  duckdb::Connection con(*db);
  auto runtime   = sirius::test::get_registered_sirius_context(con);
  auto& registry = runtime->get_query_lifecycle_registry();
  auto& ctx      = *con.context;
  constexpr query_admission::attempt_key key{81, 5, 1};
  for (bool expire : {false, true}) {
    CAPTURE(expire);
    auto bound = runtime->make_shared_deadline(steady_clock::time_point::max());
    auto owner =
      runtime->acquire_shared_admission({key, {}, steady_clock::time_point::max(), bound});
    auto handle = owner.bind(key);
    auto before = registry.completed_count();
    cancel_token member;
    bool reached        = false;
    absl::Cleanup reset = [&] { runtime->before_shared_publication_for_testing = {}; };
    runtime->before_shared_publication_for_testing = [&] {
      reached = true;
      member.cancel();
      if (expire) bound->tighten(steady_clock::now());
    };
    try {
      query_window window(*runtime, ctx, "cancelled member", query_access::query, member, handle);
      FAIL("cancelled member opened a window");
    } catch (const shared_interrupt& error) {
      CHECK(error.reason == query_admission::shared_stop::cancelled);
      CHECK(error.site == shared_interrupt::stage::execution);
    }
    REQUIRE(reached);
    CHECK(registry.completed_count() == before);
    CHECK(registry.size() == 0);
    std::move(reset).Invoke();
    if (!expire) {
      REQUIRE_FALSE(handle.interrupted());
      query_window peer(*runtime, ctx, "live member", query_access::query, {}, handle);
      (void)std::move(peer).finish();
      CHECK(registry.completed_count() == before + 1);
    }
    owner.finish();
    check_idle(*runtime, ctx);
  }
}

TEST_CASE("Pre-admission planning parks a worker until its own credential arrives",
          "[isolated_context][streaming_fragment][shared_fragment][ffi_planning_retry]")
{
  auto db = open_fragment_db();
  duckdb::Connection con(*db), admin(*db);
  auto runtime   = sirius::test::get_registered_sirius_context(con);
  auto& registry = runtime->get_query_lifecycle_registry();
  auto before    = registry.completed_count();
  std::promise<void> parked;
  std::promise<query_admission::shared_handle> deliver;
  auto grant = deliver.get_future();
  std::unique_ptr<streaming_fragment> fragment;
  unsigned binds = 0;
  auto build     = [&] {
    fragment = streaming_fragment::prepare_parked(
      *con.context,
      std::nullopt,
      [&] {
        ++binds;
        CHECK(runtime->admission_counts().planners == 1);
        return values_leaf();
      },
      [] {},
      [&](std::stop_token) {
        parked.set_value();
        if (grant.wait_for(10s) != std::future_status::ready)
          throw std::runtime_error("credential watchdog");
        return grant.get();
      });
  };
  {
    duckdb::SiriusContext::SlotGuard maintenance(
      *runtime, *admin.context, query_access::maintenance);
    REQUIRE_THROWS_AS(build(), query_admission::maintenance_pending);
    CHECK(binds == 0);
  }
  con.context->RunFunctionInTransaction(build);
  REQUIRE(binds == 1);
  REQUIRE_THROWS(fragment->run());
  fragment->start();
  REQUIRE(parked.get_future().wait_for(5s) == std::future_status::ready);
  CHECK(registry.size() == 0);
  CHECK(runtime->admission_counts().active_queries == 0);
  CHECK(runtime->admission_counts().planners == 0);
  constexpr query_admission::attempt_key key{9, 8, 7};
  auto owner = runtime->acquire_shared_admission({key});
  deliver.set_value(owner.bind(key));
  fragment->wait();
  CHECK(drain_values(*fragment, 0) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
  CHECK(registry.completed_count() == before + 1);
  owner.finish();
  check_idle(*runtime, *con.context);
}

TEST_CASE("Shared fragments build and execute behind pending maintenance at one slot",
          "[isolated_context][streaming_fragment][shared_fragment]")
{
  auto db = open_fragment_db();
  duckdb::Connection a(*db), b(*db), admin(*db);
  auto runtime   = sirius::test::get_registered_sirius_context(a);
  auto& registry = runtime->get_query_lifecycle_registry();
  REQUIRE(runtime->get_config().max_concurrent_queries() == 1);
  auto const completed = runtime->admission_counts().completed_queries;
  std::future<query_admission::counts> maintenance;
  constexpr query_admission::attempt_key key{1, 2, 3};
  auto owner = runtime->acquire_shared_admission({key, {}, steady_clock::now() + 30s});

  // Pause the first fragment after its repository exists. Only the second can make
  // progress until the host releases the gate. Catch regressions with a bounded wait.
  std::promise<sirius::query_id_t> opened;
  auto first_id = opened.get_future();
  std::promise<void> release;
  auto gate = release.get_future();
  std::optional<sirius::query_id_t> second_id;
  std::atomic<unsigned> windows{};
  bool overlapped                             = false;
  runtime->window_repository_hook_for_testing = [&](auto id) {
    if (++windows == 1) {
      opened.set_value(id);
      if (gate.wait_for(20s) != std::future_status::ready)
        throw std::runtime_error("first fragment gate timed out");
    } else {
      second_id  = id;
      auto c     = runtime->admission_counts();
      overlapped = registry.size() == 2 && c.active_queries == 1 && c.maintenance_waiters == 1 &&
                   !c.maintenance_active;
    }
  };
  absl::Cleanup reset = [&] { runtime->window_repository_hook_for_testing = {}; };
  auto spec           = values_leaf();
  spec.admission      = owner.bind(key);
  streaming_fragment first(*a.context, std::move(spec));
  a.context->RunFunctionInTransaction([&] { first.build(); });
  first.start();
  {
    absl::Cleanup unblock = [&] { release.set_value(); };
    REQUIRE(first_id.wait_for(5s) == std::future_status::ready);
    auto const id  = first_id.get();
    maintenance    = std::async(std::launch::async, [&] {
      duckdb::SiriusContext::SlotGuard guard(*runtime, *admin.context, query_access::maintenance);
      return runtime->admission_counts();
    });
    auto const end = steady_clock::now() + 5s;
    while (!runtime->admission_counts().maintenance_waiters && steady_clock::now() < end)
      std::this_thread::yield();
    REQUIRE(runtime->admission_counts().maintenance_waiters == 1);

    fragment_spec peer;
    peer.admission   = owner.bind(key);
    peer.outputs     = {0};
    peer.plan_source = [&](auto& ctx) {
      auto c = runtime->admission_counts();
      CHECK(c.active_queries == 1);
      CHECK(c.planners == 1);
      CHECK(c.maintenance_waiters == 1);
      auto plan = sirius::test::extract_logical_plan_sirius_order(
        ctx, "SELECT a FROM (VALUES (91), (92), (92)) t(a)");
      return bound_plan{std::move(plan.logical_plan), nullptr};
    };
    streaming_fragment second(*b.context, std::move(peer));
    b.context->RunFunctionInTransaction([&] { second.build(); });
    second.start();
    second.wait();
    REQUIRE(overlapped);
    REQUIRE(second_id);
    CHECK(*second_id != id);
    CHECK_FALSE(runtime->window_completion(*second_id));
    CHECK(runtime->window_completion(id));
    CHECK(drain_values(second, 0) == std::vector<std::int32_t>{91, 92, 92});
    owner.finish();
    CHECK(runtime->admission_counts().active_queries == 1);
    CHECK(maintenance.wait_for(0s) == std::future_status::timeout);
  }
  first.wait();
  auto exclusive = maintenance.get();
  CHECK(exclusive.maintenance_active);
  CHECK(exclusive.active_queries == 0);
  CHECK(exclusive.planners == 0);
  CHECK(exclusive.completed_queries == completed + 1);
  CHECK(windows == 2);
  CHECK(drain_values(first, 0) == std::vector<std::int32_t>{1, 2, 3, 4, 5});
  std::move(reset).Invoke();
  streaming_fragment next(*a.context, values_leaf());
  a.context->RunFunctionInTransaction([&] { next.build(); });
  check_reuse(*runtime, *a.context, next);
}

TEST_CASE_METHOD(fragment_fixture,
                 "Expired shared credentials cannot plan or open another fragment",
                 "[integration][streaming_fragment][shared_fragment]")
{
  auto runtime = sirius::test::get_registered_sirius_context(*con);
  constexpr query_admission::attempt_key key{4, 5, 6};
  auto owner     = runtime->acquire_shared_admission({key});
  auto handle    = owner.bind(key);
  auto spec      = values_leaf();
  spec.admission = handle;
  streaming_fragment built(*con->context, std::move(spec));
  con->context->RunFunctionInTransaction([&] { built.build(); });
  {
    query_window live(*runtime, *con->context, "shared", query_access::query, std::nullopt, handle);
    owner.cancel();
    CHECK(runtime->window_completion(live.query_id())->interrupted());
    CHECK(runtime->admission_counts().active_queries == 1);
  }
  bool called = false;
  fragment_spec late;
  late.admission   = handle;
  late.plan_source = [&](auto&) {
    called = true;
    return bound_plan{};
  };
  streaming_fragment rejected(*con->context, std::move(late));
  REQUIRE_THROWS_AS(con->context->RunFunctionInTransaction([&] { rejected.build(); }),
                    duckdb::InterruptException);
  CHECK_FALSE(called);
  std::atomic<int> calls{};
  built.start([&](auto error) {
    if (error) ++calls;
  });
  REQUIRE_THROWS_AS(built.wait(), duckdb::InterruptException);
  CHECK(calls == 1);
  check_idle(*runtime, *con->context);
}

TEST_CASE_METHOD(fragment_fixture,
                 "Shared planning rejects a guarded writer and an open failure returns its lease",
                 "[integration][streaming_fragment][shared_fragment]")
{
  auto runtime = sirius::test::get_registered_sirius_context(*con);
  auto& ctx    = *con->context;
  auto state   = duckdb::get_sirius_connection_state(ctx);
  REQUIRE(state);
  constexpr query_admission::attempt_key key{7, 8, 9};
  auto owner  = runtime->acquire_shared_admission({key});
  auto handle = owner.bind(key);
  {
    state->set_pinned_update_guard(runtime->acquire_pinned_update_guard(ctx));
    absl::Cleanup release = [&] { state->set_pinned_update_guard({}); };
    CHECK_THROWS_AS(duckdb::SiriusContext::SharedPlanningScope(*runtime, ctx, handle),
                    duckdb::InvalidInputException);
    CHECK(runtime->admission_counts().writers == 1);
    CHECK(runtime->admission_counts().planners == 0);
  }
  {
    absl::Cleanup reset = [&] { runtime->window_repository_hook_for_testing = {}; };
    runtime->window_repository_hook_for_testing = [](auto) {
      throw std::runtime_error("injected open failure");
    };
    CHECK_THROWS_AS(
      query_window(*runtime, ctx, "failure", query_access::query, std::nullopt, handle),
      duckdb::SiriusBeginWindowFailureException);
  }
  CHECK_FALSE(state->execution_window_active);
  CHECK(runtime->get_query_lifecycle_registry().size() == 0);
  CHECK(runtime->admission_counts().active_queries == 1);
  owner.finish();
  check_idle(*runtime, ctx);
}

TEST_CASE("Sharing requires thread-based reservations even at one logical slot",
          "[isolated_context][shared_fragment]")
{
  sirius::test::scratch_dir scratch{"shared_reservations"};
  auto const config = scratch.path() / "per_stream.yaml";
  std::ofstream(config) << R"(sirius:
  max_concurrent_queries: 1
  topology: {num_gpus: 1}
  space:
    gpu: [{device_id: 0, memory_capacity: 2Gi, per_stream_reservation: true}]
    host: [{numa_id: 0, memory_capacity: 4Gi}]
)";
  auto db = sirius::test::open_sirius_db(nullptr, config);
  duckdb::Connection con(*db);
  auto runtime = sirius::test::get_registered_sirius_context(con);
  CHECK_THROWS_WITH(runtime->acquire_shared_admission({{1, 2, 3}}),
                    ContainsSubstring("per_stream_reservation: false"));
  CHECK(runtime->admission_counts().active_queries == 0);
  auto independent = admission::acquire(*runtime);
  CHECK(runtime->admission_counts().active_queries == 1);
}

TEST_CASE("FRAG-19: build on a second connection while a fragment runs with spare capacity",
          "[isolated_context][streaming_fragment]")
{
  using namespace std::chrono_literals;
  sirius::test::scratch_dir scratch{"fragment_planning"};
  auto const config = scratch.path() / "two_queries.yaml";
  std::ofstream(config) << R"(sirius:
  max_concurrent_queries: 2
  topology: {num_gpus: 1}
  space:
    gpu: [{device_id: 0, memory_capacity: 2Gi}]
    host: [{numa_id: 0, memory_capacity: 4Gi}]
)";
  auto db = sirius::test::open_sirius_db((scratch.path() / "fragment.db").c_str(), config);
  duckdb::Connection a(*db), b(*db);
  auto runtime = sirius::test::get_registered_sirius_context(a);
  REQUIRE(runtime.get() == sirius::test::get_registered_sirius_context(b).get());
  REQUIRE(runtime->get_config().max_concurrent_queries() == 2);
  REQUIRE(catalog_for(*a.context).get() != catalog_for(*b.context).get());
  execute_sql(a, "CREATE TABLE keys AS SELECT range::INTEGER AS i FROM range(1000)");
  execute_sql(a, "CHECKPOINT");
  execute_sql(a, "SET sirius_test_sync_native_checkpoint=true");

  // Stage distinct inputs on their own connections before either receiver starts.
  auto stage = [](duckdb::Connection& con, const char* query) {
    fragment_spec spec;
    spec.plan_source = sirius::test::sql_plan_source(query);
    spec.outputs     = {0};
    auto sender      = std::make_unique<streaming_fragment>(*con.context, std::move(spec));
    con.BeginTransaction();
    sender->build();
    sender->run();
    con.Commit();
    return sender;
  };
  auto left     = stage(a, "SELECT a FROM (VALUES (11), (12), (12), (13)) t(a)");
  auto right    = stage(b, "SELECT a FROM (VALUES (91), (92), (93)) t(a)");
  auto receiver = [&](duckdb::Connection& con, streaming_fragment& sender, const char* query) {
    fragment_spec spec;
    spec.inputs[0]   = stream_input_spec{{"a"}, sender.sink_types(), {0}};
    spec.outputs     = {1};
    spec.plan_source = [&, query](duckdb::ClientContext& ctx) {
      execute_sql(
        con,
        "CREATE OR REPLACE VIEW main.sirius_stream_0 AS SELECT * FROM sirius_stream_source(0)");
      // Unlike sql_plan_source, don't temporarily rewrite the DB-wide optimizer mask.
      auto plan = sirius::test::extract_logical_plan_sirius_order(ctx, query);
      return bound_plan{std::move(plan.logical_plan), nullptr};
    };
    return std::make_unique<streaming_fragment>(*con.context, std::move(spec));
  };
  auto first  = receiver(a, *left, "SELECT s.a FROM sirius_stream_0 s JOIN keys k ON s.a=k.i");
  auto second = receiver(b, *right, "SELECT a FROM sirius_stream_0");
  a.BeginTransaction();
  first->build();
  a.Commit();
  first->relay_from(*left, 0, 0, 0);

  // Hold A at its native scan until B has built and committed on its own connection.
  std::promise<void> prepared, release;
  auto ready  = prepared.get_future();
  auto resume = release.get_future();
  query_admission::counts lowering;
  auto counters = runtime->physical_counters();
  cucascade::utils::on_scope_exit reset{[&]() noexcept {
    runtime->native_checkpoint_hook_for_testing = {};
    counters->after_lowering_for_testing        = {};
  }};
  counters->after_lowering_for_testing        = [&] { lowering = runtime->admission_counts(); };
  runtime->native_checkpoint_hook_for_testing = [&](auto& ctx, auto phase, auto) {
    if (&ctx != a.context.get() || phase != "native_prepared") return;
    prepared.set_value();
    // Unwind A immediately if B requests exclusive access, so the regression cannot deadlock.
    auto const deadline = std::chrono::steady_clock::now() + 30s;
    while (resume.wait_for(1ms) != std::future_status::ready) {
      if (runtime->admission_counts().maintenance_waiters)
        throw std::runtime_error("fragment build queued for maintenance during execution");
      if (std::chrono::steady_clock::now() >= deadline)
        throw std::runtime_error("fragment planning rendezvous timed out");
    }
  };
  a.BeginTransaction();
  auto running = std::async(std::launch::async, [&] { first->run(); });
  {
    cucascade::utils::on_scope_exit unblock{[&]() noexcept { release.set_value(); }};
    auto const deadline = std::chrono::steady_clock::now() + 20s;
    while (ready.wait_for(1ms) != std::future_status::ready) {
      if (running.wait_for(0ms) == std::future_status::ready) {
        REQUIRE_NOTHROW(running.get());
        FAIL("first fragment finished without reaching native_prepared");
      }
      if (std::chrono::steady_clock::now() >= deadline)
        FAIL("timed out waiting for native_prepared");
    }
    auto const before = runtime->admission_counts();
    REQUIRE(before.active_queries == 1);
    REQUIRE(before.queued_queries == 0);
    REQUIRE(before.writers == 0);
    REQUIRE(before.maintenance_waiters == 0);
    b.BeginTransaction();
    second->build();
    b.Commit();
    auto const after = runtime->admission_counts();
    CHECK(lowering.active_queries == 1);
    CHECK(lowering.planners == 1);
    CHECK(lowering.maintenance_waiters == 0);
    CHECK_FALSE(lowering.maintenance_active);
    CHECK(after.active_queries == 1);
    CHECK(after.planners == 0);
    CHECK(after.completed_queries == before.completed_queries);
  }
  running.get();
  a.Commit();

  // Run B separately: neither receiver should see the other connection's stream 0.
  second->relay_from(*right, 0, 0, 0);
  b.BeginTransaction();
  second->run();
  b.Commit();
  CHECK(drain_values(*first, 1) == std::vector<std::int32_t>{11, 12, 12, 13});
  CHECK(drain_values(*second, 1) == std::vector<std::int32_t>{91, 92, 93});
  CHECK(runtime->get_query_lifecycle_registry().size() == 0);
  CHECK(runtime->admission_counts().active_queries == 0);
  CHECK(catalog_for(*a.context)->declared_streams().empty());
  CHECK(catalog_for(*b.context)->declared_streams().empty());
}

TEST_CASE("FRAG-20: unpin waits for fragment planning and invalidates the built plan",
          "[isolated_context][streaming_fragment][pin_registry_epoch]")
{
  using namespace std::chrono_literals;
  sirius::test::scratch_dir scratch{"fragment_unpin"};
  auto db = sirius::test::open_sirius_db((scratch.path() / "fragment.db").c_str(),
                                         sirius::test::integration_config_path());
  duckdb::Connection con(*db), unpinner(*db);
  auto runtime = sirius::test::get_registered_sirius_context(con);
  auto& scans  = runtime->get_scan_manager();
  execute_sql(con, "CREATE TABLE keys AS SELECT range::INTEGER AS i FROM range(1000)");
  execute_sql(con, "CHECKPOINT");
  execute_sql(con, "CALL pin_table(format='duckdb', name='keys', tier='gpu')");
  execute_sql(unpinner, "SET gpu_execution=false");
  // Even unpinning an absent name advances the epoch. Verify the entry itself too.
  auto pinned = [&] {
    bool found = false;
    scans.visit_pinned_entries([&](auto name, const auto&) {
      found = name == "keys";
      return !found;
    });
    return found;
  };
  REQUIRE(pinned());
  auto const pinned_epoch = scans.pin_registry_epoch();

  fragment_spec spec;
  spec.plan_source = sirius::test::sql_plan_source("SELECT i FROM keys WHERE i < 4");
  spec.outputs     = {0};
  streaming_fragment stale(*con.context, spec);
  con.BeginTransaction();
  {
    auto counters = runtime->physical_counters();
    query_admission::counts waiting;
    cucascade::utils::on_scope_exit reset{
      [&]() noexcept { counters->after_lowering_for_testing = {}; }};
    std::future<void> unpin;
    counters->after_lowering_for_testing = [&] {
      // Observe the waiter inside create_plan(), but join only after build releases its permit.
      unpin =
        std::async(std::launch::async, [&] { execute_sql(unpinner, "CALL unpin_table('keys')"); });
      auto const deadline = std::chrono::steady_clock::now() + 10s;
      do {
        waiting = runtime->admission_counts();
      } while (!waiting.maintenance_waiters && unpin.wait_for(1ms) != std::future_status::ready &&
               std::chrono::steady_clock::now() < deadline);
    };
    stale.build();
    REQUIRE(unpin.valid());
    if (unpin.wait_for(10s) != std::future_status::ready) unpinner.Interrupt();
    unpin.get();
    CHECK(waiting.planners == 1);
    CHECK(waiting.active_queries == 0);
    CHECK(waiting.writers == 0);
    CHECK(waiting.maintenance_waiters == 1);
    CHECK_FALSE(waiting.maintenance_active);
  }
  REQUIRE_FALSE(pinned());
  REQUIRE(scans.pin_registry_epoch() > pinned_epoch);
  REQUIRE_THROWS_WITH(stale.run(), ContainsSubstring("pinned or unpinned"));
  streaming_fragment fresh(*con.context, std::move(spec));
  fresh.build();
  fresh.run();
  con.Commit();
  CHECK(drain_values(fresh, 0) == std::vector<std::int32_t>{0, 1, 2, 3});
}

TEST_CASE_METHOD(fragment_fixture,
                 "runtime retirement retains resources until the query window closes",
                 "[integration][query_retirement]")
{
  using retirement = duckdb::SiriusContext::query_retirement_mode;
  auto mode        = retirement::completed;
  SECTION("successful completion") { mode = retirement::completed; }
  SECTION("cancellation") { mode = retirement::cancelled; }

  auto runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime);
  query_window window(*runtime, *con->context, "retirement_ownership");
  auto const query_id         = window.query_id();
  auto& lifecycle             = runtime->get_query_lifecycle_registry();
  auto resource               = std::make_shared<int>(42);
  std::weak_ptr<int> retained = resource;
  lifecycle.retain_resources(query_id, std::move(resource));

  runtime->retire_query_work(query_id, mode);
  CHECK_FALSE(lifecycle.accepts_work(query_id));
  CHECK(lifecycle.activity(query_id).work == 0);
  CHECK_FALSE(retained.expired());
  CHECK(runtime->get_data_repository_manager(query_id) != nullptr);

  // Engine destruction and the execution window can both retire the same query.
  REQUIRE_NOTHROW(runtime->retire_query_work(query_id, retirement::cancelled));
  CHECK_FALSE(retained.expired());
  std::move(window).finish();
  CHECK(retained.expired());
  CHECK(runtime->get_data_repository_manager(query_id) == nullptr);
  REQUIRE_NOTHROW(runtime->retire_query_work(query_id, retirement::cancelled));
  CHECK(runtime->get_runtime_health() == duckdb::SiriusContext::runtime_health::OK);
}

// ============================================================================
// FRAG-14: two-shard GROUP BY (partial SUM → hash N=2 → merge SUM) in one process via
// relay_from and sender-set EOS.
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-14: two-shard GROUP BY via hash sink and sender-set EOS",
                 "[integration][streaming_fragment]")
{
  sirius::test::scratch_dir sales("frag14_sales");
  auto const sales_0 = sales.file("sales_0.parquet");
  auto const sales_1 = sales.file("sales_1.parquet");

  {
    auto off = con->Query("SET gpu_execution = false");
    REQUIRE(off);
    REQUIRE_FALSE(off->HasError());

    auto write = [&](const std::string& path, const char* values_sql) {
      auto copied = con->Query(std::string("COPY (SELECT * FROM (VALUES ") + values_sql +
                               ") t(region, amount)) TO " + sirius::test::sql_literal(path) +
                               " (FORMAT PARQUET)");
      REQUIRE(copied);
      REQUIRE_FALSE(copied->HasError());
    };
    // Distinct keys so the 2-way hash populates both destinations; the hash is deterministic.
    write(sales_0,
          "('east'::VARCHAR, 10::BIGINT), ('west'::VARCHAR, 20::BIGINT), "
          "('east'::VARCHAR, 5::BIGINT), ('north'::VARCHAR, 3::BIGINT), "
          "('south'::VARCHAR, 8::BIGINT)");
    write(sales_1,
          "('west'::VARCHAR, 7::BIGINT), ('east'::VARCHAR, 3::BIGINT), "
          "('north'::VARCHAR, 11::BIGINT), ('south'::VARCHAR, 1::BIGINT), "
          "('midwest'::VARCHAR, 4::BIGINT)");
  }

  auto expected_result = con->Query(
    "SELECT region, CAST(SUM(amount) AS BIGINT) FROM ("
    "SELECT * FROM read_parquet(" +
    sirius::test::sql_literal(sales_0) + ") UNION ALL SELECT * FROM read_parquet(" +
    sirius::test::sql_literal(sales_1) + ")) t GROUP BY region");
  REQUIRE(expected_result);
  REQUIRE_FALSE(expected_result->HasError());
  std::map<std::string, std::int64_t> expected;
  for (std::size_t i = 0; i < expected_result->RowCount(); ++i) {
    expected[expected_result->Collection().GetValue(0, i).ToString()] =
      expected_result->Collection().GetValue(1, i).GetValue<std::int64_t>();
  }
  REQUIRE(expected == (std::map<std::string, std::int64_t>{
                        {"east", 18}, {"west", 27}, {"north", 14}, {"south", 9}, {"midwest", 4}}));

  con->BeginTransaction();
  try {
    auto make_leaf = [&](const std::string& path) {
      fragment_spec spec;
      spec.plan_source =
        sirius::test::sql_plan_source("SELECT region, SUM(amount) FROM read_parquet(" +
                                      sirius::test::sql_literal(path) + ") GROUP BY region");
      spec.outputs      = {0, 1};
      spec.partitioning = sirius::op::partition_spec{{0}};
      return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
    };

    auto leaf0 = make_leaf(sales_0);
    auto leaf1 = make_leaf(sales_1);

    for (auto* leaf : {leaf0.get(), leaf1.get()}) {
      leaf->build();
      leaf->run();
    }

    REQUIRE(leaf0->sink_types().size() == 2);
    REQUIRE(leaf0->sink_types()[0].id() == sirius::type_id::VARCHAR);
    REQUIRE(leaf0->sink_types()[1].id() == sirius::type_id::HUGEINT);
    REQUIRE(leaf1->sink_types() == leaf0->sink_types());

    // Stream names match the root SQL (`SUM(amount)`); types come from the leaf sink
    // so the hop cannot silently widen/narrow.
    duckdb::vector<sirius::logical_type> hop_types = leaf0->sink_types();

    std::map<std::string, std::int64_t> got;
    for (stream_id_t dest : {stream_id_t{0}, stream_id_t{1}}) {
      fragment_spec root_spec;
      root_spec.plan_source = sirius::test::sql_plan_source(
        "SELECT region, SUM(amount) FROM sirius_stream_source(0) GROUP BY region");
      root_spec.inputs[0] = stream_input_spec{{"region", "amount"}, hop_types, {0, 1}};
      root_spec.outputs   = {1};
      streaming_fragment root(*con->context, std::move(root_spec));

      root.build();
      root.relay_from(*leaf0, dest, 0, 0);
      root.relay_from(*leaf1, dest, 0, 1);
      root.run();

      auto part = drain_groups(root, 1);
      INFO("dest=" << dest << " groups=" << part.size());
      REQUIRE_FALSE(part.empty());
      merge_disjoint_groups(got, std::move(part));
    }

    REQUIRE(got == expected);

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-15: a declared input row count is what the optimizer plans the stream scan with
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-15: a declared input row count reaches the optimizer",
                 "[integration][streaming_fragment]")
{
  auto plan_sql = sirius::test::sql_plan_source("SELECT a FROM sirius_stream_source(0)");
  duckdb::idx_t planned_rows = 0;

  fragment_spec spec;
  spec.plan_source = [&](duckdb::ClientContext& context) {
    auto bound   = plan_sql(context);
    planned_rows = bound.plan->EstimateCardinality(context);
    return bound;
  };
  spec.inputs[0] = stream_input_spec{
    {"a"},
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    {0},
    1'000'000};
  spec.outputs = {1};

  con->BeginTransaction();
  try {
    streaming_fragment fragment(*con->context, std::move(spec));
    fragment.build();
    REQUIRE(planned_rows == 1'000'000);

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-16: the declared row counts pick the join's build side
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-16: the stream declared smaller is the join's build side",
                 "[integration][streaming_fragment]")
{
  auto const int_types =
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER});
  // Both orders, so the build side follows the declared counts rather than the SQL's join order.
  for (auto [left_rows, right_rows, expected_build] :
       {std::tuple<std::uint64_t, std::uint64_t, stream_id_t>{10, 1'000'000, 0},
        std::tuple<std::uint64_t, std::uint64_t, stream_id_t>{1'000'000, 10, 1}}) {
    auto plan_sql = sirius::test::sql_plan_source(
      "SELECT l.k FROM sirius_stream_source(0) l JOIN sirius_stream_source(1) r ON l.k = r.k");
    std::set<stream_id_t> build_streams;

    fragment_spec spec;
    spec.plan_source = [&](duckdb::ClientContext& context) {
      auto bound = plan_sql(context);
      // DuckDB builds the hash table on the comparison join's right child.
      if (auto* join = find_comparison_join(*bound.plan)) {
        build_streams = scanned_streams(*join->children[1]);
      }
      return bound;
    };
    spec.inputs[0] = stream_input_spec{{"k"}, int_types, {0}, left_rows};
    spec.inputs[1] = stream_input_spec{{"k"}, int_types, {0}, right_rows};
    spec.outputs   = {2};

    con->BeginTransaction();
    try {
      streaming_fragment fragment(*con->context, std::move(spec));
      fragment.build();
      INFO("left_rows=" << left_rows << " right_rows=" << right_rows);
      REQUIRE(build_streams == std::set<stream_id_t>{expected_build});

      con->Rollback();
    } catch (...) {
      con->Rollback();
      throw;
    }
  }
}

// ============================================================================
// FRAG-17: GPU admission sizes a fragment from its streams as well as its scans
// ============================================================================

TEST_CASE_METHOD(fragment_fixture,
                 "FRAG-17: admission sizes a large stream joined to a small scanned table",
                 "[integration][streaming_fragment][gpu_admission]")
{
  using sirius::op::SiriusPhysicalOperatorType;
  auto const types = sirius::from_duckdb_vec(
    duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER, duckdb::LogicalType::BIGINT});
  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx);
  // The stream is 12 bytes a row; `nation` has 25 rows.
  auto params                    = sirius_ctx->get_config().get_operator_params();
  params.admission_bytes_per_gpu = 4ULL << 20;
  const std::vector<int> candidates{0, 1, 2, 3};
  auto plan_sql = sirius::test::sql_plan_source(
    "SELECT s.v, n.n_regionkey FROM sirius_stream_source(0) s JOIN nation n "
    "ON s.k = n.n_nationkey");

  // Mirrors streaming_fragment::build(): declare the stream, bind, lower.
  auto plan_with = [&](std::optional<std::uint64_t> declared_rows,
                       duckdb::vector<sirius::logical_type> const& stream_types) {
    catalog->declare(0,
                     stream_input_binding{{"k", "v"},
                                          stream_types,
                                          std::make_shared<cucascade::shared_data_repository>(),
                                          {0},
                                          nullptr,
                                          declared_rows});
    auto bound = plan_sql(*con->context);
    sirius::planner::sirius_physical_plan_generator generator(*con->context);
    generator.contract_provenance.host_export_available = false;
    auto plan = generator.create_plan(std::move(bound.plan));
    catalog->erase(0);
    return plan;
  };
  // Requires exactly one stream and one scan, so neither input is counted twice.
  auto stream_of = [](sirius::op::sirius_physical_operator& plan) {
    std::vector<const sirius::op::sirius_physical_operator*> inputs;
    sirius::planner::collect_admission_inputs(plan, inputs);
    REQUIRE(inputs.size() == 2);
    auto const is_stream = [](auto const* input) {
      return input->type == SiriusPhysicalOperatorType::STREAMING_SOURCE;
    };
    REQUIRE(std::ranges::count_if(inputs, is_stream) == 1);
    REQUIRE(std::ranges::count_if(inputs, [](auto const* input) {
              return input->type == SiriusPhysicalOperatorType::GPU_SCAN;
            }) == 1);
    auto const* found = *std::ranges::find_if(inputs, is_stream);
    return const_cast<sirius::op::sirius_physical_streaming_source*>(  // NOLINT
      &found->Cast<sirius::op::sirius_physical_streaming_source>());
  };

  con->BeginTransaction();
  try {
    // An open stream: no sender has closed it, so its declared count is all admission has. No
    // fragment is admitted in this state (run() needs closed inputs); this is the fallback.
    {
      // 11.4 MiB of stream at 4 MiB per GPU; the scan is under a kilobyte.
      auto plan    = plan_with(1'000'000, types);
      auto* stream = stream_of(*plan);
      CHECK(stream->declared_rows() == std::optional<std::uint64_t>{1'000'000});
      CHECK_FALSE(stream->closed_input_bytes().has_value());
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, params) ==
            std::vector<int>{0, 1, 2});
      auto off                    = params;
      off.admission_bytes_per_gpu = 0;
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, off) == candidates);
    }
    {
      auto plan = plan_with(1'000, types);
      CHECK(stream_of(*plan)->declared_rows() == std::optional<std::uint64_t>{1'000});
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, params) == std::vector<int>{0});
    }
    {
      // An undeclared stream plans as one row, which must not size the query from the scan.
      auto plan    = plan_with(std::nullopt, types);
      auto* stream = stream_of(*plan);
      CHECK_FALSE(stream->declared_rows().has_value());
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, params) == candidates);
      // Closed with nothing in it, the stream is empty, not unknown: the scan sizes the query.
      stream->close_input(0);
      CHECK(stream->closed_input_bytes() == std::optional<std::uint64_t>{0});
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, params) == std::vector<int>{0});
    }

    // A closed stream, which is what a fragment is admitted with: sized from the batches it
    // holds, whatever was declared. The batches are real ones, the `customer` rows a sender
    // fragment produced, and the stream is declared with that sender's column types.
    fragment_spec sender_spec;
    sender_spec.plan_source =
      sirius::test::sql_plan_source("SELECT c_nationkey, c_custkey FROM customer");
    sender_spec.outputs = {1};
    streaming_fragment sender(*con->context, std::move(sender_spec));
    sender.build();
    sender.run();
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    std::uint64_t held = 0;
    while (auto batch = sender.pull(1)) {
      held += sirius::get_batch_rows_and_bytes(**batch).bytes;
      batches.push_back(std::move(*batch));
    }
    // Many times the scan's few hundred bytes, so the stream decides the counts below.
    REQUIRE(held >= 16 * 1024);
    auto fill = [&](sirius::op::sirius_physical_streaming_source& stream) {
      for (auto const& batch : batches) {
        REQUIRE(stream.push(batch));
      }
    };
    // Half of `held` per GPU needs three GPUs for `held` plus the scan; twice `held` needs one.
    auto half_per_gpu                      = params;
    half_per_gpu.admission_bytes_per_gpu   = held / 2;
    auto double_per_gpu                    = params;
    double_per_gpu.admission_bytes_per_gpu = 2 * held;
    {
      // Undeclared. Open, that leaves the query unsized even with every batch queued, since
      // more could arrive; closed, the queued bytes are the size.
      auto plan    = plan_with(std::nullopt, sender.sink_types());
      auto* stream = stream_of(*plan);
      fill(*stream);
      CHECK_FALSE(stream->closed_input_bytes().has_value());
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, half_per_gpu) == candidates);
      stream->close_input(0);
      CHECK(stream->closed_input_bytes() == std::optional<std::uint64_t>{held});
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, half_per_gpu) ==
            std::vector<int>{0, 1, 2});
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, double_per_gpu) ==
            std::vector<int>{0});
    }
    {
      // Declared as one row, as a caller steering the join's build side might: open, that
      // admits one GPU; closed, the real size admits three.
      auto plan    = plan_with(1, sender.sink_types());
      auto* stream = stream_of(*plan);
      fill(*stream);
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, half_per_gpu) ==
            std::vector<int>{0});
      stream->close_input(0);
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, half_per_gpu) ==
            std::vector<int>{0, 1, 2});
    }
    {
      // Declared far too high: open, every GPU; closed, the one the real size needs.
      auto plan    = plan_with(std::uint64_t{1} << 40, sender.sink_types());
      auto* stream = stream_of(*plan);
      fill(*stream);
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, double_per_gpu) == candidates);
      stream->close_input(0);
      CHECK(sirius::planner::admitted_gpu_ids(*plan, candidates, double_per_gpu) ==
            std::vector<int>{0});
    }
    con->Rollback();
  } catch (...) {
    catalog->erase(0);
    con->Rollback();
    throw;
  }
}

// ============================================================================
// FRAG-18: a fragment admitted to fewer GPUs than hold its input reads all of it
// ============================================================================

TEST_CASE("FRAG-18: a stream-only fragment cut to one GPU reads batches held on two",
          "[integration][streaming_fragment][gpu_admission][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  // The `[integration][multi_gpu]` tags make the `shared_env_listener` in `unittest.cpp` activate
  // this environment; resuming it again here would replace its live SiriusContext.
  auto* env = sirius::test::acquire_integration_env_for(2);
  REQUIRE(env != nullptr);
  REQUIRE(env->is_active());
  auto con    = std::make_unique<duckdb::Connection>(env->make_connection());
  auto run_ok = [&](std::string const& sql) {
    auto result = con->Query(sql);
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO("query error: " << result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    return result;
  };
  auto const db_path = integration_db_path();
  REQUIRE(fs::exists(db_path));
  run_ok("ATTACH IF NOT EXISTS '" + db_path.string() + "' AS tpch (READ_ONLY);");
  run_ok("USE tpch;");

  std::string expected_count;
  std::string expected_sum_k;
  std::string expected_sum_v;
  {
    sirius::test::scoped_sirius_setting cpu_execution{*con, "gpu_execution", false};
    auto cpu = run_ok("SELECT count(*), sum(l_orderkey), sum(l_partkey) FROM lineitem");
    REQUIRE(cpu->RowCount() == 1);
    expected_count = cpu->Collection().GetValue(0, 0).ToString();
    expected_sum_k = cpu->Collection().GetValue(1, 0).ToString();
    expected_sum_v = cpu->Collection().GetValue(2, 0).ToString();
  }

  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx);
  auto tasks_per_gpu = [&] {
    std::map<int, std::size_t> executed;
    sirius_ctx->get_task_scheduler().visit_executors(
      [&](int device_id, sirius::pipeline::gpu_pipeline_executor const& executor) {
        executed[device_id] = executor.get_metrics().tasks_executed;
      });
    return executed;
  };

  // 1 MiB scan batches cut `lineitem` into several, which the sender's two GPUs share.
  sirius::test::scoped_sirius_setting scan_batch{
    *con, "scan_task_batch_size", std::uint64_t{1} << 20};
  // Set once the sender has run: it must keep both GPUs.
  std::optional<sirius::test::scoped_sirius_setting> admission;

  con->BeginTransaction();
  try {
    fragment_spec sender_spec;
    sender_spec.plan_source =
      sirius::test::sql_plan_source("SELECT l_orderkey, l_partkey FROM lineitem");
    sender_spec.outputs = {0};
    streaming_fragment sender(*con->context, std::move(sender_spec));
    sender.build();
    auto const before_sender = tasks_per_gpu();
    sender.run();
    auto const after_sender = tasks_per_gpu();
    // The case under test needs the sender's output on both GPUs: each must have run some of
    // its scan tasks, whose batches stay on the GPU that decoded them.
    REQUIRE(after_sender.size() == 2);
    for (auto const& [device, executed] : after_sender) {
      INFO("gpu=" << device << " sender tasks before=" << before_sender.at(device)
                  << " after=" << executed);
      REQUIRE(executed > before_sender.at(device));
    }

    // No row count is declared: admission sizes the receiver from the batches its closed stream
    // holds, and at a terabyte per GPU that is one GPU, the first. The query reads both stream
    // columns, in their declared order: a stream read takes no projection.
    fragment_spec receiver_spec;
    receiver_spec.plan_source =
      sirius::test::sql_plan_source("SELECT count(*), sum(k), sum(v) FROM sirius_stream_source(0)");
    receiver_spec.inputs[0] = stream_input_spec{{"k", "v"}, sender.sink_types(), {0}};
    streaming_fragment receiver(*con->context, std::move(receiver_spec));
    admission.emplace(*con, "admission_bytes_per_gpu", std::uint64_t{1} << 40);
    receiver.build();
    REQUIRE(receiver.relay_from(sender, 0, 0, 0) >= 2);

    auto const before = tasks_per_gpu();
    receiver.run();
    auto const after        = tasks_per_gpu();
    auto const admitted_gpu = after.begin()->first;
    for (auto const& [device, executed] : after) {
      INFO("gpu=" << device << " receiver tasks before=" << before.at(device)
                  << " after=" << executed);
      if (device == admitted_gpu) {
        CHECK(executed > before.at(device));
      } else {
        // The GPU admission left out ran nothing, though it holds part of the input.
        CHECK(executed == before.at(device));
      }
    }

    auto result = receiver.take_result();
    REQUIRE(result != nullptr);
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->RowCount() == 1);
    CHECK(result->Collection().GetValue(0, 0).ToString() == expected_count);
    CHECK(result->Collection().GetValue(1, 0).ToString() == expected_sum_k);
    CHECK(result->Collection().GetValue(2, 0).ToString() == expected_sum_v);

    con->Rollback();
  } catch (...) {
    con->Rollback();
    throw;
  }
}
