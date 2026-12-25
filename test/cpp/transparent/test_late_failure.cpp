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

#include "catch.hpp"
#include "cuda/gpu_completion.hpp"
#include "helper/database_bound_collection.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "pipeline/completion_handler.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "scan_manager/preparation_coordinator.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"
#include "sirius_engine.hpp"
#include "sirius_interface.hpp"
#include "transparent/replay_admission.hpp"
#include "utils/duckdb_table_identity.hpp"
#include "utils/gpu_execution_fixture.hpp"
#include "utils/isolated_checkpoint_test.hpp"
#include "utils/log_test_utils.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/pipeline_conversion_test_utils.hpp"
#include "utils/transparent_execution_test_utils.hpp"

#include <cucascade/io/io_errors.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/transaction/meta_transaction.hpp>

#include <array>
#include <barrier>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>

using namespace sirius::transparent;

TEST_CASE("late failure keeps the terminal winner across racing reporters",
          "[transparent][late_failure][preparation_cleanup]")
{
  bool const cleanup_reporter = GENERATE(false, true);
  CAPTURE(cleanup_reporter);
  for (int attempt = 0; attempt < 32; ++attempt) {
    sirius::pipeline::completion_handler completion;
    auto future = completion.get_awaitable();
    std::barrier start(3);
    auto report = [&](late_failure_cause cause, const char* message, bool cleanup) {
      start.arrive_and_wait();
      auto error = std::make_exception_ptr(classified_execution_error(cause, message));
      if (cleanup)
        completion.report_preparation_cleanup_error(error);
      else
        completion.report_error(error);
    };
    std::jthread first(report, late_failure_cause::physical_input, "physical", false);
    std::jthread second(report, late_failure_cause::oom_exhausted, "oom", cleanup_reporter);
    start.arrive_and_wait();
    std::exception_ptr terminal_error;
    try {
      future.get();
      FAIL("expected terminal error");
    } catch (classified_execution_error const& error) {
      terminal_error = std::current_exception();
      auto failure   = completion.failure();
      CHECK(failure.cause == error.cause);
      CHECK(failure.detail == error.what());
    }
    first.join();
    second.join();
    if (cleanup_reporter) {
      try {
        completion.throw_if_preparation_cleanup_failed();
        FAIL("cleanup latch was lost");
      } catch (classified_execution_error const&) {
        CHECK(std::current_exception() == terminal_error);
      }
    }
    auto winner = completion.failure();
    completion.report_error("later reporter");
    CHECK(completion.failure().cause == winner.cause);
    CHECK(completion.failure().detail == winner.detail);
  }
}

TEST_CASE("replay admission checks transactions cancellation and nonrollbackable state",
          "[transparent][late_failure]")
{
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto& ctx = *con.context;
  CHECK(admit_cpu_replay(ctx, true, 1, false, false).refused_by ==
        late_failure_condition::transaction_invalid);
  REQUIRE_FALSE(con.Query("BEGIN TRANSACTION")->HasError());
  auto transaction = ctx.transaction.ActiveTransaction().global_transaction_id;
  CHECK(admit_cpu_replay(ctx, true, transaction, false, false).admitted);
  CHECK(admit_cpu_replay(ctx, false, transaction, false, false).admitted);
  CHECK(admit_cpu_replay(ctx, false, transaction, false, true).refused_by ==
        late_failure_condition::not_read_only);
  CHECK(admit_cpu_replay(ctx, true, transaction ^ 1, false, false).refused_by ==
        late_failure_condition::transaction_invalid);
  ctx.Interrupt();
  CHECK(admit_cpu_replay(ctx, true, transaction, false, false).refused_by ==
        late_failure_condition::cancelled);
  ctx.ClearInterrupt();
  CHECK(admit_cpu_replay(ctx, true, transaction, true, false).refused_by ==
        late_failure_condition::non_rollbackable);
  ctx.transaction.ActiveTransaction().transaction_validity.Invalidate(
    "test transaction invalidation");
  CHECK(admit_cpu_replay(ctx, true, transaction, false, false).refused_by ==
        late_failure_condition::transaction_invalid);
  CHECK(admit_cpu_replay(ctx, true, std::nullopt, false, false).admitted);
  con.Query("ROLLBACK");
  REQUIRE_FALSE(con.Query("CREATE SEQUENCE late_seq")->HasError());
  auto bound = con.Prepare("SELECT nextval('late_seq')");
  REQUIRE_FALSE(bound->HasError());
  auto properties = bound->GetStatementProperties();
  CHECK_FALSE(properties.IsReadOnly());
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Explicit CPU replay can run inside another query's open window",
                 "[integration][transparent][late_failure][native_window]")
{
  run_ok("SET enable_duckdb_fallback=true");
  auto runtime = sirius::test::get_registered_sirius_context(*con);
  auto outer   = duckdb::SiriusContext::StandaloneQueryScope(*runtime, *con->context, "outer");
  auto before  = runtime->get_transparent_execution_stats();
  auto rows    = con->Query("CALL gpu_execution('SELECT 42')");
  if (rows->HasError()) UNSCOPED_INFO(rows->GetError());
  REQUIRE_FALSE(rows->HasError());
  CHECK(rows->Collection().GetValue(0, 0).GetValue<int>() == 42);
  auto after = runtime->get_transparent_execution_stats();
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
  CHECK(after.lease_held_at_replay == before.lease_held_at_replay);
  CHECK(runtime->get_query_lifecycle_registry().accepts_work(outer.query_id()));
  CHECK(runtime->admission_counts().active_queries == 1);
  CHECK_FALSE(std::move(outer).finish().failure());
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Invalid host options unwind opening and leave admission reusable",
                 "[integration][query_lifecycle][native_window]")
{
  auto runtime = sirius::test::get_registered_sirius_context(*con);
  run_ok("SET sirius_test_internal_start_mode='invalid'");
  REQUIRE_THROWS_AS(
    duckdb::SiriusContext::StandaloneQueryScope(*runtime, *con->context, "bad options"),
    duckdb::SiriusBeginWindowFailureException);
  CHECK(runtime->admission_counts().active_queries == 0);
  CHECK(runtime->get_query_lifecycle_registry().size() == 0);
  CHECK_FALSE(duckdb::get_sirius_connection_state(*con->context)->execution_window_active);
  run_ok("SET sirius_test_internal_start_mode='read_only'");
  duckdb::SiriusContext::StandaloneQueryScope retry(*runtime, *con->context, "retry");
  CHECK_FALSE(std::move(retry).finish().failure());
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Native engine validates a Meld request against the linked build",
                 "[integration][query_lifecycle][native_window]")
{
  auto runtime = sirius::test::get_registered_sirius_context(*con);
  auto active  = duckdb::SiriusContext::AdmittedQuery::acquire(*runtime).open("meld");
  auto options =
    std::make_shared<const sirius::operator_params>(runtime->get_config().get_operator_params());
  duckdb::Value meld;
  // The SQL option is registered exactly when the linked engine has Meld support.
  if (con->context->TryGetCurrentSetting("meld_units", meld)) {
    REQUIRE_NOTHROW(sirius::sirius_engine(active, {options, true, true}));
  } else {
    REQUIRE_THROWS_WITH(
      sirius::sirius_engine(active, {options, true, true}),
      Catch::Matchers::ContainsSubstring("requires a Sirius build with Meld support"));
  }
  CHECK_FALSE(std::move(active).finish().failure());
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "late retry exhaustion uses common replay admission on both entrypoints",
                 "[integration][transparent][late_failure]")
{
  sirius::test::scratch_dir directory("late_retry");
  run_ok("SET gpu_execution=false");
  run_ok("COPY (SELECT i::INTEGER x FROM range(128) t(i)) TO " +
         directory.file_literal("data.parquet") + " (FORMAT PARQUET)");
  auto sql = "SELECT sum(x) FROM read_parquet(" + directory.file_literal("data.parquet") + ")";
  run_ok("SET gpu_execution=true");
  run_ok("SET sirius_test_gpu_task_retry_limit=1");
  run_ok("SET sirius_test_gpu_task_retry_backoff_ms=0");
  for (bool explicit_entry : {false, true}) {
    for (bool oom : {true, false}) {
      for (bool read_only : {true, false}) {
        INFO("explicit=" << explicit_entry << " oom=" << oom << " read_only=" << read_only);
        run_ok(std::string("SET sirius_test_override_read_only=") + (read_only ? "true" : "false"));
        run_ok(std::string("SET sirius_test_inject_gpu_task_oom=") + (oom ? "1000" : "0"));
        run_ok(std::string("SET sirius_test_inject_gpu_task_launch_error=") + (oom ? "0" : "1000"));
        auto before  = sirius::test::get_transparent_execution_stats(*con);
        auto started = std::chrono::steady_clock::now();
        auto result  = con->Query(
          explicit_entry ? "CALL gpu_execution(" + sirius::test::sql_literal(sql) + ")" : sql);
        if (result->HasError()) INFO(result->GetError());
        REQUIRE_FALSE(result->HasError());
        CHECK(result->Collection().GetValue(0, 0).ToString() == "8128");
        CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(1));
        auto after = sirius::test::get_transparent_execution_stats(*con);
        auto cause = static_cast<size_t>(oom ? late_failure_cause::oom_exhausted
                                             : late_failure_cause::retry_exhausted);
        CHECK(after.late_failures[cause] == before.late_failures[cause] + 1);
        CHECK(after.late_replays[cause] == before.late_replays[cause] + 1);
        CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
        CHECK(after.late_replay_not_read_only == before.late_replay_not_read_only + !read_only);
        CHECK(after.late_failure_no_replay == before.late_failure_no_replay);
        CHECK(after.lease_held_at_replay == before.lease_held_at_replay);
      }
    }
  }
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "late failure safety refusals and explicit fresh transaction exception",
                 "[integration][transparent][late_failure]")
{
  sirius::test::scratch_dir directory("late_refusal");
  run_ok("SET gpu_execution=false");
  run_ok("COPY (SELECT i::INTEGER x FROM range(128) t(i)) TO " +
         directory.file_literal("data.parquet") + " (FORMAT PARQUET)");
  auto sql = "SELECT sum(x) FROM read_parquet(" + directory.file_literal("data.parquet") + ")";
  run_ok("SET gpu_execution=true");
  run_ok("SET sirius_test_gpu_task_retry_limit=1");
  run_ok("SET sirius_test_gpu_task_retry_backoff_ms=0");
  run_ok("SET sirius_test_inject_gpu_task_oom=1000");
  for (bool explicit_entry : {false, true}) {
    for (auto [option, condition] : std::vector<std::pair<std::string, late_failure_condition>>{
           {"inject_transaction_mismatch", late_failure_condition::transaction_invalid},
           {"interrupt_before_replay", late_failure_condition::cancelled},
           {"inject_non_rollbackable_state", late_failure_condition::non_rollbackable}}) {
      INFO(option << " explicit=" << explicit_entry);
      run_ok("SET sirius_test_" + option + "=true");
      auto before = sirius::test::get_transparent_execution_stats(*con);
      auto result = con->Query(
        explicit_entry ? "CALL gpu_execution(" + sirius::test::sql_literal(sql) + ")" : sql);
      bool fresh_transaction =
        explicit_entry && condition == late_failure_condition::transaction_invalid;
      CHECK(result->HasError() != fresh_transaction);
      auto after = sirius::test::get_transparent_execution_stats(*con);
      CHECK(after.late_failures[static_cast<size_t>(late_failure_cause::oom_exhausted)] ==
            before.late_failures[static_cast<size_t>(late_failure_cause::oom_exhausted)] + 1);
      CHECK(after.late_failure_no_replay[static_cast<size_t>(condition)] ==
            before.late_failure_no_replay[static_cast<size_t>(condition)] + !fresh_transaction);
      CHECK(after.runtime_fallbacks == before.runtime_fallbacks + fresh_transaction);
      run_ok("SET sirius_test_" + option + "=false");
    }
  }
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "late physical failure follows publication and discards only unconsumed batches",
                 "[integration][transparent][late_failure]")
{
  sirius::test::scratch_dir directory("late_physical");
  run_ok("SET gpu_execution=false");
  run_ok("COPY (SELECT i::INTEGER x FROM range(4096) t(i)) TO " +
         directory.file_literal("a.parquet") + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
  run_ok("COPY (SELECT x::DOUBLE x FROM (VALUES (1.2),(2.0)) t(x)) TO " +
         directory.file_literal("b.parquet") + " (FORMAT PARQUET)");
  auto sql = "SELECT sum(x) FROM read_parquet(" + directory.file_literal("*.parquet") + ")";
  auto cpu = con->Query(sql);
  REQUIRE_FALSE(cpu->HasError());
  auto expected = cpu->Collection().GetValue(0, 0).ToString();
  run_ok("SET gpu_execution=true");
  auto previous_batch = con->Query("SELECT current_setting('scan_task_batch_size')::UBIGINT");
  REQUIRE_FALSE(previous_batch->HasError());
  struct restore_batch_size {
    duckdb::Connection& con;
    uint64_t value;
    ~restore_batch_size()
    {
      try {
        con.Query("SET scan_task_batch_size=" + std::to_string(value));
      } catch (...) { /* preserve the test failure */
      }
    }
  } restore{*con, previous_batch->Collection().GetValue(0, 0).GetValue<uint64_t>()};
  run_ok("SET scan_task_batch_size=1");
  run_ok("SET sirius_test_hold_footer_index=2");
  auto state = sirius::test::get_registered_sirius_context(*con);
  for (bool hold_batch : {false, true}) {
    for (bool fallback : {true, false}) {
      run_ok(std::string("SET sirius_test_hold_published_batch=") +
             (hold_batch ? "true" : "false"));
      run_ok(std::string("SET enable_duckdb_fallback=") + (fallback ? "true" : "false"));
      auto before = state->get_transparent_execution_stats();
      std::promise<void> footer_started;
      auto started = footer_started.get_future();
      std::atomic<bool> notified{false};
      auto counters                       = state->physical_counters();
      counters->parquet_phase_for_testing = [&](std::string const&, bool footer) {
        if (footer && !notified.exchange(true)) footer_started.set_value();
      };
      auto result    = std::async(std::launch::async, [&] { return con->Query(sql); });
      bool ready     = started.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
      bool published = ready && state->get_scan_manager().wait_for_publication_for_testing(
                                  std::chrono::seconds(20));
      state->get_scan_manager().release_footer_hold_for_testing(2);
      auto rows                           = result.get();
      counters->parquet_phase_for_testing = {};
      REQUIRE(ready);
      REQUIRE(published);
      if (rows->HasError()) INFO(rows->GetError());
      CHECK(rows->HasError() == !fallback);
      if (fallback) CHECK(rows->Collection().GetValue(0, 0).ToString() == expected);
      auto after = state->get_transparent_execution_stats();
      auto cause = static_cast<size_t>(late_failure_cause::physical_input);
      CHECK(after.late_failures[cause] == before.late_failures[cause] + 1);
      CHECK(after.late_replays[cause] == before.late_replays[cause] + fallback);
      CHECK(after.runtime_fallbacks == before.runtime_fallbacks + fallback);
      if (hold_batch) CHECK(after.discarded_speculative_work > before.discarded_speculative_work);
      CHECK(after.lease_held_at_replay == before.lease_held_at_replay);
    }
  }
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "late prepare checkpoint failure retains its typed cause through ErrorData",
                 "[integration][transparent][late_failure]")
{
  run_ok("CREATE TABLE late_pin AS SELECT i::INTEGER x FROM range(128) t(i)");
  run_ok("CHECKPOINT");
  run_ok("CALL pin_table(format='duckdb', name='late_pin', tier='host')");
  struct unpin_guard {
    duckdb::Connection& con;
    ~unpin_guard() { con.Query("CALL unpin_table('late_pin')"); }
  } unpin{*con};
  run_ok("INSERT INTO late_pin VALUES (1000)");
  run_ok("CHECKPOINT");
  run_ok("SET gpu_execution=true");
  for (bool fallback : {true, false}) {
    run_ok(std::string("SET enable_duckdb_fallback=") + (fallback ? "true" : "false"));
    auto before = sirius::test::get_transparent_execution_stats(*con);
    auto result = con->Query("SELECT sum(x) FROM late_pin");
    if (result->HasError()) INFO(result->GetError());
    REQUIRE(result->HasError() == !fallback);
    if (fallback)
      CHECK(result->Collection().GetValue(0, 0).ToString() == "9128");
    else
      CHECK(result->GetError().find("checkpointed after pin_table") != std::string::npos);
    auto after = sirius::test::get_transparent_execution_stats(*con);
    auto cause = static_cast<size_t>(late_failure_cause::checkpoint_revalidation);
    CHECK(after.late_failures[cause] == before.late_failures[cause] + 1);
    CHECK(after.late_replays[cause] == before.late_replays[cause] + fallback);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks + fallback);
    CHECK(after.window_tasks_started == before.window_tasks_started);
    CHECK(after.lease_held_at_replay == before.lease_held_at_replay);
  }
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "explicit late replay opens a fresh snapshot after a concurrent commit",
                 "[integration][transparent][late_failure]")
{
  run_ok("CREATE TABLE late_view AS SELECT i::INTEGER x FROM range(128) t(i)");
  run_ok("CHECKPOINT");
  run_ok("CALL pin_table(format='duckdb', name='late_view', tier='host')");
  struct cleanup_pin {
    duckdb::Connection& con;
    ~cleanup_pin()
    {
      con.Query("ROLLBACK");
      con.Query("CALL unpin_table('late_view')");
    }
  } cleanup{*con};
  run_ok("SET gpu_execution=false");
  run_ok("BEGIN TRANSACTION");
  run_ok("SELECT sum(x) FROM late_view");  // Establish the caller's old snapshot.
  duckdb::Connection writer(*con->context->db);
  REQUIRE_FALSE(writer.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(
    writer.Query("INSERT INTO " + attach_alias + ".late_view VALUES (1000)")->HasError());
  run_ok("SET gpu_execution=true");
  run_ok("SET sirius_test_inject_gpu_task_oom=1000");
  run_ok("SET sirius_test_gpu_task_retry_limit=1");
  run_ok("SET sirius_test_gpu_task_retry_backoff_ms=0");
  auto query       = "SELECT sum(x) FROM " + attach_alias + ".late_view";
  auto before      = sirius::test::get_transparent_execution_stats(*con);
  auto transparent = con->Query(query);
  REQUIRE_FALSE(transparent->HasError());
  CHECK(transparent->Collection().GetValue(0, 0).ToString() == "8128");
  auto explicit_result = con->Query("CALL gpu_execution(" + sirius::test::sql_literal(query) + ")");
  if (explicit_result->HasError()) INFO(explicit_result->GetError());
  REQUIRE_FALSE(explicit_result->HasError());
  CHECK(explicit_result->Collection().GetValue(0, 0).ToString() == "9128");
  auto after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 2);
  CHECK(after.late_replays[static_cast<size_t>(late_failure_cause::oom_exhausted)] ==
        before.late_replays[static_cast<size_t>(late_failure_cause::oom_exhausted)] + 2);
  run_ok("ROLLBACK");
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "replay retry and rendezvous settings are latched once for each window",
                 "[integration][transparent][late_failure]")
{
  run_ok("SET sirius_test_gpu_task_retry_limit=3");
  run_ok("SET sirius_test_gpu_task_retry_backoff_ms=7");
  run_ok("SET sirius_test_hold_footer_index=2");
  run_ok("SET sirius_test_hold_published_batch=true");
  auto state  = sirius::test::get_registered_sirius_context(*con);
  auto before = state->get_transparent_execution_stats();
  {
    duckdb::SiriusContext::StandaloneQueryScope window(*state, *con->context, "latch_test");
    auto injections = window.injections();
    REQUIRE(injections);
    auto& config = duckdb::DBConfig::GetConfig(*con->context);
    duckdb::optional_ptr<const duckdb::ConfigurationOption> option;
    for (auto name : {"sirius_test_gpu_task_retry_limit",
                      "sirius_test_gpu_task_retry_backoff_ms",
                      "sirius_test_hold_footer_index"}) {
      auto index = config.TryGetSettingIndex(name, option);
      REQUIRE(index.IsValid());
      con->context->config.user_settings.SetUserSetting(index.GetIndex(),
                                                        duckdb::Value::UBIGINT(9));
    }
    CHECK(injections->gpu_task_retry_limit == 3);
    CHECK(injections->gpu_task_retry_backoff_ms == 7);
    CHECK(injections->hold_footer_index == 2);
    CHECK(injections->hold_published_batch);
    CHECK(window.injections() == injections);
    std::move(window).finish();
  }
  CHECK(state->get_transparent_execution_stats().setting_lookups_per_attempt ==
        before.setting_lookups_per_attempt + 10);
  {
    duckdb::SiriusContext::StandaloneQueryScope window(*state, *con->context, "next_latch_test");
    CHECK(window.injections()->gpu_task_retry_limit == 9);
    CHECK(window.injections()->gpu_task_retry_backoff_ms == 9);
    CHECK(window.injections()->hold_footer_index == 9);
    std::move(window).finish();
  }
  CHECK(state->get_transparent_execution_stats().setting_lookups_per_attempt ==
        before.setting_lookups_per_attempt + 20);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "late replay accounting includes the retained SQL text S3 veto",
                 "[integration][transparent][late_failure]")
{
  sirius::test::scratch_dir directory("late_text_veto");
  run_ok("SET gpu_execution=false");
  run_ok("COPY (SELECT i::INTEGER x FROM range(128) t(i)) TO " +
         directory.file_literal("data.parquet") + " (FORMAT PARQUET)");
  // DuckDB never binds this unused CTE. The bound policy sees only the local
  // scan; the SQL-text S3 veto still conservatively forbids replay.
  auto sql =
    "WITH unused AS (SELECT * FROM read_parquet('s3://unread-source/file.parquet')) "
    "SELECT sum(x) FROM read_parquet(" +
    directory.file_literal("data.parquet") + ")";
  run_ok("SET gpu_execution=true");
  run_ok("SET sirius_test_inject_gpu_task_oom=1000");
  run_ok("SET sirius_test_gpu_task_retry_limit=1");
  run_ok("SET sirius_test_gpu_task_retry_backoff_ms=0");
  for (bool explicit_entry : {false, true}) {
    auto before = sirius::test::get_transparent_execution_stats(*con);
    sirius::test::scoped_recording_log_sink logs;
    auto result = con->Query(
      explicit_entry ? "CALL gpu_execution(" + sirius::test::sql_literal(sql) + ")" : sql);
    REQUIRE(result->HasError());
    CHECK(result->GetError().find("S3 CPU fallback is not supported") != std::string::npos);
    auto after = sirius::test::get_transparent_execution_stats(*con);
    auto cause = static_cast<size_t>(late_failure_cause::oom_exhausted);
    CHECK(after.late_failures[cause] == before.late_failures[cause] + 1);
    CHECK(after.late_replays == before.late_replays);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    size_t traces = 0;
    for (auto const& record : logs.records()) {
      if (record.message.starts_with("late failure cause=")) {
        ++traces;
        CHECK(record.message.find("replay=false") != std::string::npos);
        CHECK(record.message.size() < 128);
      }
    }
    CHECK(traces == 1);
  }
}

TEST_CASE("late failure classification uses exception types rather than message text",
          "[transparent][late_failure]")
{
  auto io = std::make_exception_ptr(duckdb::IOException("reader failed"));
  CHECK(classify_failure(io, late_failure_cause::gpu_error).cause == late_failure_cause::reader_io);
  auto credentials = std::make_exception_ptr(cucascade::io::credential_error("signing failed"));
  CHECK(classify_failure(credentials, late_failure_cause::gpu_error).cause ==
        late_failure_cause::reader_io);
  auto descriptor =
    std::make_exception_ptr(cucascade::io::descriptor_mismatch_error("descriptor mismatch"));
  CHECK(classify_failure(descriptor, late_failure_cause::gpu_error).cause ==
        late_failure_cause::reader_io);
  auto text_only = std::make_exception_ptr(
    std::runtime_error("OOM physical input checkpoint certificate reader failed"));
  CHECK(classify_failure(text_only).cause == late_failure_cause::other);
  CHECK(classify_failure(text_only, late_failure_cause::gpu_error).cause ==
        late_failure_cause::gpu_error);
}

TEST_CASE("Arrow schema drift reason survives terminal and preparation classification",
          "[transparent][late_failure][fw_s4]")
{
  auto raw         = GENERATE(false, true);
  auto same_cause  = GENERATE(false, true);
  std::string text = "Arrow schema does not match its bound program";
  CAPTURE(raw, same_cause);
  auto original = raw ? std::make_exception_ptr(arrow_schema_drift_error(text))
                      : std::make_exception_ptr(classified_execution_error(
                          late_failure_cause::physical_input, text, kArrowSchemaDrift));
  auto direct   = classify_failure(original, late_failure_cause::resource);
  CHECK(direct.cause == late_failure_cause::physical_input);
  CHECK(direct.detail == text);
  CHECK(direct.reason == kArrowSchemaDrift);

  sirius::pipeline::completion_handler terminal;
  terminal.report_error(original);
  CHECK(terminal.terminal_error() == original);
  CHECK(terminal.failure().cause == direct.cause);
  CHECK(terminal.failure().detail == direct.detail);
  CHECK(terminal.failure().reason == direct.reason);

  auto cause = same_cause ? late_failure_cause::physical_input : late_failure_cause::resource;
  sirius::scan_manager::preparation_failure prepared{
    cause, std::nullopt, "prepared input rejected", original};
  auto result = sirius::scan_manager::classify_failure(prepared);
  CHECK(result.cause == cause);
  CHECK(result.detail == prepared.detail);
  CHECK(result.reason == (same_cause ? kArrowSchemaDrift : ""));
  sirius::pipeline::completion_handler completion;
  completion.report_error(prepared);
  CHECK(completion.terminal_error() == original);
  CHECK(completion.failure().cause == result.cause);
  CHECK(completion.failure().detail == result.detail);
  CHECK(completion.failure().reason == result.reason);
  CHECK_FALSE(completion.failure_reason());
  prepared.original = {};
  CHECK(sirius::scan_manager::classify_failure(prepared).reason.empty());
}

namespace {
struct empty_cleanup_coalescer final : sirius::op::scan::batch_coalescer {
  size_t target_batch_bytes() const noexcept override { return 1; }
  std::vector<std::unique_ptr<sirius::op::scan::scan_info>> push(
    std::unique_ptr<sirius::op::scan::scan_info>) override
  {
    return {};
  }
  std::vector<std::unique_ptr<sirius::op::scan::scan_info>> flush() override { return {}; }
};

void retire_test_reader(sirius::pipeline::completion_handler& completion,
                        sirius::scan_manager::preparation_coordinator::execution_domain domain,
                        bool initial_error,
                        bool close_error)
{
  using namespace sirius::scan_manager;
  sirius::exec::static_thread_pool pool(1);
  sirius::exec::scoped_dispatcher dispatcher(pool);
  native_reader_executor native(1, 1);
  preparation_coordinator coordinator(
    completion, dispatcher, preparation_options{1, 1, 1, 1}, &native);
  size_t closed = 0;
  preparation_coordinator::source source;
  source.execution   = domain;
  source.coalescer   = std::make_shared<empty_cleanup_coalescer>();
  source.destination = std::make_shared<split_connector>();
  source.try_claim = [] { return preparation_coordinator::claim_result{preparation_exhausted{}}; };
  source.construct = [](auto) { return preparation_coordinator::publication{}; };
  source.close     = [&] {
    ++closed;
    if (close_error) throw std::runtime_error("reader close failed");
  };
  coordinator.add_source(std::move(source));
  coordinator.arm();
  if (initial_error)
    completion.report_error(std::make_exception_ptr(
      classified_execution_error(late_failure_cause::gpu_error, "original query failure")));
  coordinator.request_stop(stop_reason::normal_eos);
  coordinator.drain();
  CHECK(closed == 1);
  CHECK(coordinator.snapshot().phase == preparation_coordinator::lifecycle::quiescent);
}
}  // namespace

namespace {
// A real multi-row GPU_VALUES source that owns an observable resource. When armed, the task
// reports its sink completion as unconfirmed after the real stream wait succeeds, so the result
// collector has already appended the rows to its buffer-managed collections.
class observed_gpu_values final : public sirius::op::sirius_physical_gpu_values {
 public:
  observed_gpu_values(duckdb::vector<sirius::logical_type> types,
                      duckdb::idx_t cardinality,
                      duckdb::unique_ptr<duckdb::ColumnDataCollection> rows,
                      std::shared_ptr<int> token,
                      bool unconfirmed)
    : sirius_physical_gpu_values(std::move(types), cardinality, std::move(rows)),
      token_(std::move(token)),
      unconfirmed_(unconfirmed)
  {
  }
  std::unique_ptr<sirius::op::operator_data> execute(sirius::op::operator_data const& input,
                                                     ::cuda::stream_ref stream) override
  {
    auto output = sirius_physical_gpu_values::execute(input, stream);
    if (unconfirmed_) {
      // The same task publishes to the sink on this worker thread after execute() returns. The
      // hook outlives this call, so it fails only the next sink observation and then disarms.
      static thread_local sirius::gpu_completion_test_hooks hooks;
      hooks.fail = [armed = true](sirius::gpu_completion_point point) mutable {
        return point == sirius::gpu_completion_point::sink && std::exchange(armed, false);
      };
    }
    return output;
  }

 private:
  std::shared_ptr<int> token_;
  bool unconfirmed_;
};
}  // namespace

TEST_CASE("A SELECT with unconfirmed GPU completion keeps its operator tree",
          "[integration][transparent][late_failure][unsafe_completion]")
{
  // An unconfirmed completion latches the runtime unavailable, so each case gets a fresh process.
  auto const* child = std::getenv("SIRIUS_NATIVE_LEASE_UNAVAILABLE_VARIANT");
  auto variant      = child && *child ? std::stoi(child) : GENERATE(0, 1);
  if (sirius::test::run_isolated(std::to_string(variant))) return;
  bool const unconfirmed = variant == 0;
  CAPTURE(unconfirmed);
  // Outlives the database: the operator tree is the only owner of the token.
  std::weak_ptr<int> source;
  {
    sirius::test::GpuExecutionFixture fixture;
    auto& con             = fixture.con;
    auto state            = sirius::test::get_registered_sirius_context(*con);
    std::string const sql = "SELECT * FROM (VALUES (1), (2), (3)) t(x)";
    con->BeginTransaction();
    auto extracted = sirius::test::extract_logical_plan_sirius_order(*con->context, sql);
    // Rows held the way the planner holds VALUES: in a buffer-managed collection.
    auto rows = sirius::make_database_bound_collection(*con->context, extracted.prepared->types);
    {
      duckdb::DataChunk chunk;
      chunk.Initialize(duckdb::Allocator::DefaultAllocator(), extracted.prepared->types);
      for (duckdb::idx_t row = 0; row < 3; ++row) {
        chunk.SetValue(0, row, duckdb::Value::INTEGER(static_cast<int32_t>(row + 1)));
      }
      chunk.SetCardinality(3);
      rows->Append(chunk);
    }
    // The test keeps only a weak reference, and the prepared statement's last outside reference
    // goes to the query interface.
    auto token    = std::make_shared<int>(42);
    source        = token;
    auto prepared = duckdb::make_shared_ptr<sirius::sirius_prepared_statement_data>(
      extracted.prepared,
      duckdb::make_uniq<observed_gpu_values>(sirius::from_duckdb_vec(extracted.prepared->types),
                                             rows->Count(),
                                             std::move(rows),
                                             std::move(token),
                                             unconfirmed));
    {
      duckdb::SiriusContext::StandaloneQueryScope window(*state, *con->context, "collector_owner");
      bool failed = false;
      try {
        sirius::sirius_interface iface(*con->context, std::string("collector_owner"));
        auto result =
          iface.sirius_execute_query(*con->context, sql, std::move(prepared), window.query_id());
        REQUIRE(result);
        failed = result->HasError();
        if (!failed) { CHECK(result->Collection().Count() == 3); }
      } catch (duckdb::SiriusRuntimeUnavailableException const&) {
        // The query thread can observe failed health before the task's error reaches it.
        failed = true;
      }
      CHECK(failed == unconfirmed);
      if (unconfirmed) {
        // The interface released its prepared statement, but the retained collector owns it.
        CHECK_FALSE(source.expired());
        CHECK_THROWS_WITH(std::move(window).finish(),
                          Catch::Matchers::ContainsSubstring("GPU work may still run") &&
                            Catch::Matchers::ContainsSubstring("at sink"));
        // The tree and the collector's partial result stay until the database closes.
        CHECK_FALSE(source.expired());
      } else {
        // Query cleanup releases the collector, and with it the operator tree.
        CHECK_NOTHROW(std::move(window).finish());
        CHECK(source.expired());
      }
    }
    con->Rollback();
  }
  // The connection and every outside SiriusContext reference are gone; only the database keeps
  // the runtime, and through its registry the failed query's tree.
  CHECK(source.expired() != unconfirmed);
  // Close the shared database. DuckDB resets its buffer manager before Sirius is destroyed, so
  // the retained VALUES rows and collector result must already have returned their blocks.
  REQUIRE(sirius::test::g_integration_env);
  REQUIRE(sirius::test::g_integration_env->is_active());
  sirius::test::g_integration_env->pause();
  CHECK(source.expired());
}

TEST_CASE("A planned multi-row VALUES can outlive the database",
          "[integration][transparent][late_failure][unsafe_completion]")
{
  // Closing the shared database could crash the process, so run in a fresh one.
  if (sirius::test::run_isolated()) return;
  // The planner allocates the VALUES rows. A retained plan can be destroyed after the database.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan;
  {
    sirius::test::GpuExecutionFixture fixture;
    auto& con = *fixture.con;
    con.BeginTransaction();
    auto extracted = sirius::test::extract_logical_plan_sirius_order(
      *con.context, "SELECT * FROM (VALUES (1), (2), (3)) t(x)");
    sirius::planner::sirius_physical_plan_generator generator(*con.context);
    plan = generator.create_plan(std::move(extracted.logical_plan));
    std::function<bool(sirius::op::sirius_physical_operator const&)> holds_values =
      [&](sirius::op::sirius_physical_operator const& op) {
        using type = sirius::op::SiriusPhysicalOperatorType;
        if (op.type == type::GPU_VALUES || op.type == type::COLUMN_DATA_SCAN) return true;
        for (auto const& child : op.children)
          if (child && holds_values(*child)) return true;
        return false;
      };
    REQUIRE(plan);
    REQUIRE(holds_values(*plan));
    con.Rollback();
  }
  REQUIRE(sirius::test::g_integration_env);
  REQUIRE(sirius::test::g_integration_env->is_active());
  sirius::test::g_integration_env->pause();
  // With the default lifetime this returns the rows' blocks to the destroyed buffer manager.
  plan.reset();
}

TEST_CASE("Only the query with unconfirmed GPU completion keeps its resources",
          "[integration][transparent][late_failure][unsafe_completion]")
{
  // The failure latches the runtime unavailable, so each case gets a fresh process.
  auto const* child = std::getenv("SIRIUS_NATIVE_LEASE_UNAVAILABLE_VARIANT");
  auto variant      = child && *child ? std::stoi(child) : GENERATE(0, 1, 2);
  if (sirius::test::run_isolated(std::to_string(variant))) return;
  // 0: the window's own work is unconfirmed. 1: only another registered query's is.
  // 2: another query fails the runtime first; the window, which already has a terminal error,
  //    then reports its own unconfirmed completion through its handle.
  bool const late_own_report = variant == 2;
  bool const own_failure     = variant != 1;
  CAPTURE(variant);
  sirius::test::duckdb_identity_fixture checkpoint_storage;
  sirius::test::GpuExecutionFixture fixture;
  auto& con        = fixture.con;
  auto state       = sirius::test::get_registered_sirius_context(*con);
  auto& lifecycle  = state->get_query_lifecycle_registry();
  auto const other = sirius::make_query_id(4242);
  lifecycle.open_query(other);
  std::weak_ptr<int> resource;
  auto query_id = sirius::make_query_id(0);
  {
    duckdb::SiriusContext::StandaloneQueryScope window(*state, *con->context, "unconfirmed");
    query_id = window.query_id();
    REQUIRE(query_id != other);
    checkpoint_storage.con.BeginTransaction();
    auto& table = duckdb::Catalog::GetEntry<duckdb::DuckTableEntry>(
      *checkpoint_storage.con.context, "", "main", "identity_t");
    state->get_scan_manager().acquire_checkpoint_key(query_id, table.GetStorage().GetAttached());
    checkpoint_storage.con.Rollback();
    auto owned = std::make_shared<int>(42);
    resource   = owned;
    lifecycle.retain_resources(query_id, std::move(owned));

    REQUIRE(
      lifecycle.report_failure(std::make_exception_ptr(sirius::unjoined_gpu_work{
                                 cudaErrorIllegalAddress, sirius::gpu_completion_point::execute}),
                               own_failure && !late_own_report ? query_id : other));
    CHECK(state->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE);
    if (late_own_report) {
      // The query's completion already has a winner, so its error callback will not run again;
      // only the handle's own report can record what follows.
      window.report_failure(std::make_exception_ptr(std::runtime_error("query failed first")));
      window.report_failure(std::make_exception_ptr(
        sirius::unjoined_gpu_work{cudaErrorLaunchFailure, sirius::gpu_completion_point::sink}));
      // The runtime keeps the other query's failure as its first cause.
      auto const cause = lifecycle.runtime_failure_message();
      CHECK(cause.find("cudaErrorIllegalAddress") != std::string::npos);
      CHECK(cause.find("cudaErrorLaunchFailure") == std::string::npos);
      CHECK_THROWS_WITH(std::move(window).finish(),
                        Catch::Matchers::ContainsSubstring("sink") &&
                          Catch::Matchers::ContainsSubstring("cudaErrorLaunchFailure"));
    } else if (own_failure) {
      // The error names the stage and CUDA status instead of a generic completion failure.
      CHECK_THROWS_WITH(std::move(window).finish(),
                        Catch::Matchers::ContainsSubstring("execute") &&
                          Catch::Matchers::ContainsSubstring("cudaErrorIllegalAddress"));
    } else {
      // This query confirmed its own work: cleanup completes, which is what CPU replay needs.
      CHECK(std::move(window).finish().lease_release().keys_released == 1);
    }
  }
  CHECK(resource.expired() != own_failure);
  CHECK(state->get_scan_manager().checkpoint_key_count(query_id) == (own_failure ? 1 : 0));
}

TEST_CASE("Reader cleanup outcome controls window replay and runtime reuse",
          "[integration][transparent][preparation_cleanup]")
{
  // Each combination gets a fresh process because failed cleanup poisons the runtime.
  auto const* child = std::getenv("SIRIUS_NATIVE_LEASE_UNAVAILABLE_VARIANT");
  auto variant =
    child && *child ? std::stoi(child) : GENERATE(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
  if (sirius::test::run_isolated(std::to_string(variant))) return;
  using domain = sirius::scan_manager::preparation_coordinator::execution_domain;
  enum class outcome { clean_after_error, close_error_only, error_then_finish, error_then_unwind };
  auto execution =
    std::array{domain::metadata_worker, domain::query_owner, domain::native_reader}[variant / 4];
  auto mode = static_cast<outcome>(variant % 4);
  CAPTURE(execution, mode);
  bool const close_error   = mode != outcome::clean_after_error;
  bool const initial_error = mode != outcome::close_error_only;
  sirius::test::duckdb_identity_fixture checkpoint_storage;
  sirius::test::GpuExecutionFixture fixture;
  auto& con     = fixture.con;
  auto state    = sirius::test::get_registered_sirius_context(*con);
  auto before   = state->get_transparent_execution_stats();
  bool failed   = false;
  auto query_id = sirius::make_query_id(0);
  try {
    duckdb::SiriusContext::StandaloneQueryScope window(*state, *con->context, "reader_cleanup");
    query_id = window.query_id();
    checkpoint_storage.con.BeginTransaction();
    auto& table = duckdb::Catalog::GetEntry<duckdb::DuckTableEntry>(
      *checkpoint_storage.con.context, "", "main", "identity_t");
    state->get_scan_manager().acquire_checkpoint_key(query_id, table.GetStorage().GetAttached());
    checkpoint_storage.con.Rollback();
    REQUIRE(state->get_scan_manager().checkpoint_key_count(query_id) == 1);
    auto completion = state->window_completion(window.query_id());
    REQUIRE(completion);
    auto future = completion->get_awaitable();
    retire_test_reader(*completion, execution, initial_error, close_error);
    if (initial_error) CHECK(completion->failure().detail == "original query failure");
    CHECK_THROWS_WITH(future.get(),
                      initial_error ? "original query failure" : "reader close failed");
    if (mode == outcome::error_then_unwind)
      throw classified_execution_error(late_failure_cause::gpu_error, "original query failure");
    std::move(window).finish();
  } catch (classified_execution_error const& error) {
    failed = true;
    CHECK(initial_error);
    CHECK(error.cause == late_failure_cause::gpu_error);
    CHECK(std::string(error.what()) == "original query failure");
  } catch (std::runtime_error const& error) {
    failed = true;
    CHECK(mode == outcome::close_error_only);
    CHECK(std::string(error.what()) == "reader close failed");
  }
  CHECK(failed == close_error);
  CHECK(state->get_scan_manager().checkpoint_key_count(query_id) == (close_error ? 1 : 0));
  CHECK(state->get_runtime_health() == (close_error
                                          ? duckdb::SiriusContext::runtime_health::UNAVAILABLE
                                          : duckdb::SiriusContext::runtime_health::OK));
  CHECK(state->get_transparent_execution_stats().runtime_fallbacks == before.runtime_fallbacks);
  if (close_error) {
    CHECK_THROWS_AS(
      duckdb::SiriusContext::StandaloneQueryScope(*state, *con->context, "after_cleanup"),
      duckdb::SiriusRuntimeUnavailableException);
  } else {
    duckdb::SiriusContext::StandaloneQueryScope next(*state, *con->context, "after_read_error");
    CHECK_NOTHROW(std::move(next).finish());
  }
}

TEST_CASE("Window cleanup preserves core cancellation and translates only for DuckDB",
          "[integration][transparent][preparation_cleanup][core_interrupt]")
{
  auto const* child = std::getenv("SIRIUS_NATIVE_LEASE_UNAVAILABLE_VARIANT");
  auto variant      = child && *child ? std::stoi(child) : GENERATE(0, 1);
  if (sirius::test::run_isolated(std::to_string(variant))) return;
  sirius::test::GpuExecutionFixture fixture;
  auto state  = sirius::test::get_registered_sirius_context(*fixture.con);
  auto before = state->get_transparent_execution_stats();
  auto record = [&](sirius::query_id_t id) {
    auto completion = state->window_completion(id);
    REQUIRE(completion);
    auto original = std::make_exception_ptr(sirius::query_interrupted{});
    completion->report_error(original);
    completion->report_preparation_cleanup_error(
      std::make_exception_ptr(std::runtime_error("later reader close failure")));
    CHECK(completion->terminal_error() == original);
  };
  if (variant == 0) {
    duckdb::SiriusContext::StandaloneQueryScope window(
      *state, *fixture.con->context, "cancel_cleanup");
    record(window.query_id());
    CHECK_THROWS_AS(std::move(window).finish(), duckdb::InterruptException);
  } else {
    auto window =
      std::move(duckdb::SiriusContext::AdmittedQuery::acquire(*state)).open("cancel_cleanup");
    record(window.query_id());
    CHECK_THROWS_AS(std::move(window).finish(), sirius::query_interrupted);
  }
  CHECK(state->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE);
  CHECK(state->get_transparent_execution_stats().runtime_fallbacks == before.runtime_fallbacks);
}
