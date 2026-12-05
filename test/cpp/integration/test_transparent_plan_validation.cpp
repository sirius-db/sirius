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

#include "sirius_context.hpp"
#include "transparent/gpu_plan_validation.hpp"
#include "transparent/physical_sirius_execution.hpp"
#include "transparent/plan_decline_policy.hpp"
#include "transparent/plan_source_policy.hpp"

#include <catch.hpp>
#include <duckdb/common/error_data.hpp>
#include <duckdb/common/exception.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/planner.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/log_test_utils.hpp>
#include <utils/scoped_temp_directory.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <array>
#include <cstddef>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace sirius::transparent;

class PlanValidationFixture : public sirius::test::GpuExecutionFixture {
 public:
  ~PlanValidationFixture()
  {
    con->Query("ROLLBACK");
    con->Query("SET sirius_test_inject_read_view_mismatch = 'off'");
    con->Query("SET enable_duckdb_fallback = true");
    con->Query("RESET disabled_optimizers");
  }

  duckdb::unique_ptr<duckdb::SQLStatement> parse(std::string const& sql)
  {
    duckdb::Parser parser(*con->context);
    parser.ParseQuery(sql);
    REQUIRE(parser.statements.size() == 1);
    return std::move(parser.statements[0]);
  }

  /// DuckDB's optimized logical plan for @p sql, planned without the Sirius optimizer hooks.
  duckdb::unique_ptr<duckdb::LogicalOperator> logical_plan(std::string const& sql)
  {
    auto& context = *con->context;
    duckdb::SiriusContext::InternalQueryGuard guard(context);
    duckdb::Planner planner(context);
    planner.CreatePlan(parse(sql));
    duckdb::Optimizer optimizer(*planner.binder, context);
    auto logical = optimizer.Optimize(std::move(planner.plan));
    REQUIRE(logical);
    return logical;
  }

  /// DuckDB's physical plan for @p sql, planned without the Sirius optimizer hooks.
  duckdb::unique_ptr<duckdb::PhysicalPlan> cpu_plan(std::string const& sql)
  {
    duckdb::PhysicalPlanGenerator generator(*con->context);
    return generator.Plan(logical_plan(sql));
  }

  void make_table()
  {
    run_ok("CREATE OR REPLACE TABLE plan_validation_t AS SELECT range AS i FROM range(10)");
    run_ok("CHECKPOINT");
  }

  static constexpr char const* table_sql = "SELECT sum(i) FROM plan_validation_t";
};

/// What plan_decline_policy::apply raised.
struct raised_error {
  duckdb::ErrorData error;
  /// Thrown as a duckdb::Exception rather than a plain std::exception.
  bool duckdb_exception;
  bool runtime_unavailable;
};

std::optional<raised_error> apply_policy(duckdb::Connection& con,
                                         std::exception_ptr error,
                                         decline_stage stage,
                                         decline_statement statement,
                                         plan_source_policy const& policy,
                                         std::string const& sql)
{
  auto sirius_context = sirius::test::get_registered_sirius_context(con);
  try {
    plan_decline_policy::apply(error, stage, statement, policy, sql, *con.context, *sirius_context);
  } catch (duckdb::SiriusRuntimeUnavailableException& e) {
    return raised_error{duckdb::ErrorData(e), true, true};
  } catch (duckdb::Exception& e) {
    return raised_error{duckdb::ErrorData(e), true, false};
  } catch (std::exception& e) {
    return raised_error{duckdb::ErrorData(e), false, false};
  }
  return std::nullopt;
}

plan_source_policy local_policy() { return plan_source_policy{}; }

plan_source_policy s3_policy()
{
  plan_source_policy policy;
  policy.scans.push_back({"read_parquet", byte_source_class::sirius_owned_s3, false, "S3"});
  return policy;
}

plan_source_policy replay_veto_policy()
{
  plan_source_policy policy;
  policy.scans.push_back({"test_stream", byte_source_class::stream, false, "stream source"});
  return policy;
}

template <class T>
concept has_result = requires(T&& validation) { std::forward<T>(validation).result(); };

// run(...).result() would dangle.
static_assert(has_result<gpu_plan_validation&>);
static_assert(!has_result<gpu_plan_validation>);

constexpr std::array all_statements{
  decline_statement::select, decline_statement::explain, decline_statement::explain_analyze};

constexpr std::array all_stages{decline_stage::replan, decline_stage::validation};

/// The decline and fallback lines in @p logs.
std::vector<std::string> decline_lines(sirius::test::scoped_recording_log_sink const& logs)
{
  std::vector<std::string> lines;
  for (auto const& record : logs.records()) {
    if (record.message.starts_with("Transparent execution fallback") ||
        record.message.starts_with("Sirius EXPLAIN: would fall back to CPU") ||
        record.message.starts_with("Transparent execution read-view comparison failed")) {
      lines.push_back(record.message);
    }
  }
  return lines;
}

std::string const s3_refusal =
  "S3 CPU fallback is not supported: this query reads s3:// data, GPU execution failed, and "
  "Sirius has no CPU fallback for S3 data sources. Underlying GPU error: ";

}  // namespace

TEST_CASE_METHOD(PlanValidationFixture,
                 "GPU plan validation holds the planning permit and reports read-view mismatches",
                 "[transparent][plan_validation][integration]")
{
  make_table();
  auto const sql             = std::string(table_sql);
  auto const inject_mismatch = GENERATE(false, true);
  CAPTURE(inject_mismatch);
  run_ok(std::string("SET sirius_test_inject_read_view_mismatch = '") +
         (inject_mismatch ? "finalize" : "off") + "'");

  auto sirius_context = sirius::test::get_registered_sirius_context(*con);
  auto& context       = *con->context;
  auto connection     = duckdb::get_sirius_connection_state(context);
  run_ok("BEGIN");
  auto cpu       = cpu_plan(sql);
  auto candidate = planning_candidate::replan(parse(sql), context);
  REQUIRE(candidate);
  CHECK(candidate->origin() == candidate_origin::replan);
  CHECK(candidate->cte_reader_proofs() == nullptr);

  auto const planners_before = sirius_context->admission_counts().planners;
  auto const stats_before    = sirius_context->get_transparent_execution_stats();
  {
    sirius::test::scoped_recording_log_sink logs("info");
    auto validation = gpu_plan_validation::run(*sirius_context,
                                               context,
                                               std::move(*candidate),
                                               std::nullopt,
                                               &cpu->Root(),
                                               sql,
                                               connection.get());
    CHECK(sirius_context->admission_counts().planners == planners_before + 1);
    if (inject_mismatch) {
      auto const* mismatch = std::get_if<read_view_mismatch>(&validation.result());
      REQUIRE(mismatch);
      CHECK(mismatch->message.starts_with("read-view mismatch:"));
      auto const lines = decline_lines(logs);
      REQUIRE(lines.size() == 1);
      CHECK(lines[0] ==
            "Transparent execution read-view comparison failed (replan): " + mismatch->message);

      duckdb::PhysicalPlan arena(duckdb::Allocator::Get(context));
      CHECK_THROWS_AS(
        std::move(validation).install(arena, execution_inputs{.cpu_replay = no_cpu_replay{}}),
        duckdb::InternalException);
    } else {
      auto const* plan = std::get_if<validated>(&validation.result());
      REQUIRE(plan);
      CHECK(plan->origin() == candidate_origin::replan);
      CHECK(plan->physical_views().size() == 1);
      CHECK_FALSE(plan->logical_views().has_value());
      CHECK(plan->cte_reader_proofs() == nullptr);
      CHECK(decline_lines(logs).empty());
    }
  }
  CHECK(sirius_context->admission_counts().planners == planners_before);

  auto const stats_after = sirius_context->get_transparent_execution_stats();
  CHECK(stats_after.read_view_mismatches == stats_before.read_view_mismatches);
  CHECK(stats_after.fallbacks == stats_before.fallbacks);
  CHECK(stats_after.successful_rebinds == stats_before.successful_rebinds);
}

TEST_CASE_METHOD(
  PlanValidationFixture,
  "GPU plan validation of a copied capture keeps its views and proofs and installs once",
  "[transparent][plan_validation][integration]")
{
  make_table();
  auto const sql      = std::string(table_sql);
  auto sirius_context = sirius::test::get_registered_sirius_context(*con);
  auto& context       = *con->context;
  auto connection     = duckdb::get_sirius_connection_state(context);
  run_ok("BEGIN");
  auto cpu     = cpu_plan(sql);
  auto logical = logical_plan(sql);
  auto views   = sirius::op::scan::capture_bound_read_views(*logical, context);
  REQUIRE(views.size() == 1);
  auto const proofs = std::make_shared<sirius::planner::delim_cte_proofs const>();

  auto const captured = planning_candidate::captured(std::move(logical), proofs);
  auto copy           = planning_candidate::copy_of(captured, context);
  REQUIRE(copy);
  CHECK(copy->origin() == candidate_origin::copy);
  CHECK(copy->cte_reader_proofs() == proofs);

  auto const stats_before = sirius_context->get_transparent_execution_stats();
  auto validation         = gpu_plan_validation::run(*sirius_context,
                                             context,
                                             std::move(*copy),
                                             sirius::op::scan::logical_bound_read_view_capture{
                                               connection->planning_generation(), std::move(views)},
                                             &cpu->Root(),
                                             sql,
                                             connection.get());
  auto const* plan        = std::get_if<validated>(&validation.result());
  REQUIRE(plan);
  CHECK(plan->origin() == candidate_origin::copy);
  REQUIRE(plan->logical_views().has_value());
  CHECK(plan->logical_views()->views.size() == 1);
  CHECK(plan->physical_views().size() == 1);
  CHECK(plan->cte_reader_proofs() == proofs);

  duckdb::PhysicalPlan arena(duckdb::Allocator::Get(context));
  auto& execution =
    std::move(validation)
      .install(arena,
               execution_inputs{
                 .query_sql = sql, .cpu_replay = no_cpu_replay{}, .transaction_id = std::nullopt});
  CHECK(execution.type == PhysicalSiriusExecution::TYPE);
  // NOLINTBEGIN(bugprone-use-after-move)
  CHECK_THROWS_AS(
    std::move(validation).install(arena, execution_inputs{.cpu_replay = no_cpu_replay{}}),
    duckdb::InternalException);
  CHECK_THROWS_AS(validation.result(), duckdb::InternalException);
  // NOLINTEND(bugprone-use-after-move)
  CHECK_THROWS_AS(plan->plan(), duckdb::InternalException);

  auto const stats_after = sirius_context->get_transparent_execution_stats();
  CHECK(stats_after.read_view_mismatches == stats_before.read_view_mismatches);
  CHECK(stats_after.successful_rebinds == stats_before.successful_rebinds);
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "planning candidates keep their origin and proofs",
                 "[transparent][plan_validation][integration]")
{
  make_table();
  auto& context     = *con->context;
  auto const proofs = std::make_shared<sirius::planner::delim_cte_proofs const>();
  run_ok("BEGIN");

  CHECK_THROWS_AS(planning_candidate::captured(nullptr, proofs), duckdb::InternalException);

  auto const captured = planning_candidate::captured(logical_plan(table_sql), proofs);
  CHECK(captured.origin() == candidate_origin::copy);
  CHECK(captured.cte_reader_proofs() == proofs);

  auto const borrowed_plan = logical_plan(table_sql);
  auto const borrowed      = planning_candidate::copy_of(*borrowed_plan, context);
  REQUIRE(borrowed);
  CHECK(borrowed->origin() == candidate_origin::copy);
  CHECK(borrowed->cte_reader_proofs() == nullptr);
  auto const borrowed_with_proofs = planning_candidate::copy_of(*borrowed_plan, context, proofs);
  REQUIRE(borrowed_with_proofs);
  CHECK(borrowed_with_proofs->cte_reader_proofs() == proofs);

  auto const replanned = planning_candidate::replan(parse(table_sql), context);
  REQUIRE(replanned);
  auto const replanned_copy = planning_candidate::copy_of(*replanned, context);
  REQUIRE(replanned_copy);
  CHECK(replanned_copy->origin() == candidate_origin::replan);
  CHECK(replanned_copy->cte_reader_proofs() == nullptr);

  auto hollow = planning_candidate::captured(logical_plan(table_sql), proofs);
  CHECK(std::move(hollow).into_plan());
  // NOLINTNEXTLINE(bugprone-use-after-move)
  CHECK_THROWS_AS(planning_candidate::copy_of(hollow, context), duckdb::InternalException);
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "a plan whose bind data cannot be serialized has no copy",
                 "[transparent][plan_validation][integration]")
{
  sirius::test::scoped_temp_directory directory;
  auto const csv_path = directory.directory + "/uncopyable.csv";
  {
    std::ofstream csv(csv_path);
    csv << "i\n1\n2\n";
  }
  auto& context = *con->context;
  run_ok("BEGIN");
  // read_csv's bind data serializer throws NotImplementedException.
  auto const plan = logical_plan("SELECT * FROM read_csv('" + csv_path + "')");
  CHECK_FALSE(planning_candidate::copy_of(*plan, context).has_value());
  auto const captured =
    planning_candidate::captured(logical_plan("SELECT * FROM read_csv('" + csv_path + "')"),
                                 std::make_shared<sirius::planner::delim_cte_proofs const>());
  CHECK_FALSE(planning_candidate::copy_of(captured, context).has_value());
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "replanning a statement with an unbound parameter throws",
                 "[transparent][plan_validation][integration]")
{
  auto& context = *con->context;
  run_ok("BEGIN");
  // range(?) leaves DuckDB's planner without a plan.
  CHECK_THROWS_AS(planning_candidate::replan(parse("SELECT * FROM range(?)"), context),
                  duckdb::InternalException);
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "a SELECT whose replan loses its parameters goes through the decline policy",
                 "[transparent][plan_validation][integration]")
{
  sirius::test::scoped_temp_directory directory;
  auto const csv_path = directory.directory + "/parameterized.csv";
  {
    std::ofstream csv(csv_path);
    csv << "i\n1\n2\n";
  }
  auto sirius_context = sirius::test::get_registered_sirius_context(*con);
  // Sirius replans the SQL without the parameter values DuckDB planned with.
  auto const run = [&](bool csv) {
    return csv ? con->Query("SELECT sum(i) FROM read_csv(?)", duckdb::Value(csv_path))
               : con->Query("SELECT sum(range) FROM range(?)", 5);
  };
  for (bool const csv : {true, false}) {
    CAPTURE(csv);
    run_ok(csv ? "RESET disabled_optimizers" : "SET disabled_optimizers = 'extension'");

    run_ok("SET enable_duckdb_fallback = false");
    auto const declined = run(csv);
    REQUIRE(declined->HasError());
    INFO(declined->GetError());
    CHECK(declined->GetError().find("GPU plan generation failed: ") != std::string::npos);

    run_ok("SET enable_duckdb_fallback = true");
    auto const before = sirius_context->get_transparent_execution_stats();
    sirius::test::scoped_recording_log_sink logs("info");
    auto const result = run(csv);
    INFO((result->HasError() ? result->GetError() : std::string()));
    REQUIRE_FALSE(result->HasError());
    auto const lines = decline_lines(logs);
    REQUIRE(lines.size() == 1);
    CHECK(lines[0].starts_with("Transparent execution fallback (replan failed): "));
    auto const chunk = result->Fetch();
    REQUIRE(chunk);
    CHECK(chunk->GetValue(0, 0).GetValue<int64_t>() == (csv ? 3 : 10));
    auto const after = sirius_context->get_transparent_execution_stats();
    CHECK(after.fallbacks == before.fallbacks + 1);
  }
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "GPU plan validation rejects a released candidate",
                 "[transparent][plan_validation][integration]")
{
  make_table();
  auto sirius_context = sirius::test::get_registered_sirius_context(*con);
  auto& context       = *con->context;
  run_ok("BEGIN");
  auto candidate =
    planning_candidate::captured(logical_plan(table_sql), /*cte_reader_proofs=*/nullptr);
  CHECK(std::move(candidate).into_plan());
  // NOLINTNEXTLINE(bugprone-use-after-move)
  CHECK_THROWS_AS(
    gpu_plan_validation::run(
      *sirius_context, context, std::move(candidate), {}, nullptr, table_sql, nullptr),
    duckdb::InternalException);
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "a CPU replay plan requires a CPU physical plan",
                 "[transparent][plan_validation][integration]")
{
  CHECK_THROWS_AS(cpu_replay_plan(nullptr), duckdb::InternalException);
  auto prepared =
    duckdb::make_shared_ptr<duckdb::PreparedStatementData>(duckdb::StatementType::SELECT_STATEMENT);
  CHECK_THROWS_AS(cpu_replay_plan(prepared), duckdb::InternalException);
  prepared->physical_plan = cpu_plan("SELECT 42");
  CHECK(std::move(cpu_replay_plan(prepared)).into_prepared() == prepared);
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "SELECT logs a read-view mismatch exactly once",
                 "[transparent][plan_validation][integration]")
{
  make_table();
  run_ok("SET sirius_test_inject_read_view_mismatch = 'finalize'");
  auto sirius_context = sirius::test::get_registered_sirius_context(*con);
  auto const before   = sirius_context->get_transparent_execution_stats();
  {
    sirius::test::scoped_recording_log_sink logs("info");
    auto result = con->Query(table_sql);
    REQUIRE_FALSE(result->HasError());
    auto const lines = decline_lines(logs);
    REQUIRE(lines.size() == 1);
    CHECK(lines[0].starts_with(
      "Transparent execution read-view comparison failed (copy): read-view mismatch:"));
  }
  auto const after = sirius_context->get_transparent_execution_stats();
  CHECK(after.read_view_mismatches == before.read_view_mismatches + 1);
  CHECK(after.fallbacks == before.fallbacks + 1);
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "plan decline policy rethrows the same errors for every statement",
                 "[transparent][plan_decline][integration]")
{
  struct rethrow_case {
    char const* name;
    std::function<std::exception_ptr()> error;
    plan_source_policy policy;
    std::string sql;
    bool fallback;
    /// Unset for a plain std::exception.
    std::optional<duckdb::ExceptionType> type;
    std::string message;
    bool runtime_unavailable = false;
  };
  auto const local_sql = std::string("SELECT 42");
  auto const s3_sql    = std::string("SELECT * FROM read_parquet('s3://bucket/data.parquet')");
  auto const veto      = replay_veto_policy();
  auto const runtime_unavailable = [] {
    return std::make_exception_ptr(duckdb::SiriusRuntimeUnavailableException("unavailable"));
  };
  auto const unsupported = [] {
    return std::make_exception_ptr(duckdb::NotImplementedException("unsupported op"));
  };
  auto const failure = [] { return std::make_exception_ptr(std::runtime_error("planner failed")); };
  std::vector<rethrow_case> const cases{
    {"interrupt",
     [] { return std::make_exception_ptr(duckdb::InterruptException()); },
     local_policy(),
     local_sql,
     true,
     duckdb::ExceptionType::INTERRUPT,
     duckdb::InterruptException::INTERRUPT_MESSAGE},
    {"runtime unavailable without fallback",
     runtime_unavailable,
     local_policy(),
     local_sql,
     false,
     duckdb::ExceptionType::EXECUTOR,
     "unavailable",
     true},
    {"runtime unavailable from an S3 source",
     runtime_unavailable,
     s3_policy(),
     local_sql,
     true,
     duckdb::ExceptionType::EXECUTOR,
     "unavailable",
     true},
    {"runtime unavailable from S3 SQL",
     runtime_unavailable,
     local_policy(),
     s3_sql,
     true,
     duckdb::ExceptionType::EXECUTOR,
     "unavailable",
     true},
    {"runtime unavailable from a source that forbids replay",
     runtime_unavailable,
     veto,
     local_sql,
     true,
     std::nullopt,
     "CPU fallback is not supported: " + veto.reason() + ". Underlying GPU error: unavailable"},
    {"unsupported without fallback",
     unsupported,
     local_policy(),
     local_sql,
     false,
     duckdb::ExceptionType::NOT_IMPLEMENTED,
     "GPU plan generation failed: unsupported op"},
    {"unsupported from an S3 source",
     unsupported,
     s3_policy(),
     local_sql,
     true,
     std::nullopt,
     s3_refusal + "unsupported op"},
    {"unsupported from S3 SQL with a local source policy",
     unsupported,
     local_policy(),
     s3_sql,
     true,
     std::nullopt,
     s3_refusal + "unsupported op"},
    {"unsupported from a source that forbids replay",
     unsupported,
     veto,
     local_sql,
     true,
     std::nullopt,
     "CPU fallback is not supported: " + veto.reason() + ". Underlying GPU error: unsupported op"},
    {"internal error without fallback",
     [] { return std::make_exception_ptr(duckdb::InternalException("internal failure")); },
     local_policy(),
     local_sql,
     false,
     duckdb::ExceptionType::EXECUTOR,
     "GPU plan generation failed: internal failure"},
    {"failure without fallback",
     failure,
     local_policy(),
     local_sql,
     false,
     duckdb::ExceptionType::INVALID,
     "GPU plan generation failed: planner failed"},
    {"failure from an S3 source",
     failure,
     s3_policy(),
     local_sql,
     true,
     std::nullopt,
     s3_refusal + "planner failed"},
  };

  auto sirius_context = sirius::test::get_registered_sirius_context(*con);
  for (auto const& test : cases) {
    CAPTURE(test.name);
    run_ok(std::string("SET enable_duckdb_fallback = ") + (test.fallback ? "true" : "false"));
    for (auto const stage : all_stages) {
      CAPTURE(static_cast<int>(stage));
      auto const before = sirius_context->get_transparent_execution_stats();
      for (auto const statement : all_statements) {
        CAPTURE(static_cast<int>(statement));
        auto const raised =
          apply_policy(*con, test.error(), stage, statement, test.policy, test.sql);
        REQUIRE(raised.has_value());
        CHECK(raised->duckdb_exception == test.type.has_value());
        if (test.type) { CHECK(raised->error.Type() == *test.type); }
        CHECK(raised->error.RawMessage() == test.message);
        CHECK(raised->runtime_unavailable == test.runtime_unavailable);
      }
      auto const after = sirius_context->get_transparent_execution_stats();
      CHECK(after.fallbacks == before.fallbacks);
    }
  }
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "plan decline policy records a fallback only for executed statements",
                 "[transparent][plan_decline][integration]")
{
  run_ok("SET enable_duckdb_fallback = true");
  std::array<std::function<std::exception_ptr()>, 3> const errors{
    [] {
      return std::make_exception_ptr(duckdb::SiriusRuntimeUnavailableException("unavailable"));
    },
    [] { return std::make_exception_ptr(duckdb::NotImplementedException("unsupported op")); },
    [] { return std::make_exception_ptr(std::runtime_error("planner failed")); },
  };
  auto sirius_context = sirius::test::get_registered_sirius_context(*con);
  for (std::size_t index = 0; index < errors.size(); ++index) {
    CAPTURE(index);
    for (auto const stage : all_stages) {
      CAPTURE(static_cast<int>(stage));
      for (auto const statement : all_statements) {
        CAPTURE(static_cast<int>(statement));
        auto const before = sirius_context->get_transparent_execution_stats();
        auto const raised =
          apply_policy(*con, errors[index](), stage, statement, local_policy(), "SELECT 42");
        CHECK_FALSE(raised.has_value());
        auto const after    = sirius_context->get_transparent_execution_stats();
        auto const expected = statement == decline_statement::explain ? 0 : 1;
        CHECK(after.fallbacks == before.fallbacks + expected);
        CHECK(after.read_view_mismatches == before.read_view_mismatches);
      }
    }
  }
}

TEST_CASE_METHOD(PlanValidationFixture,
                 "plan decline policy logs each stage's label once per statement",
                 "[transparent][plan_decline][integration]")
{
  run_ok("SET enable_duckdb_fallback = true");
  struct log_case {
    char const* name;
    std::function<std::exception_ptr()> error;
    decline_stage stage;
    /// The line's suffix after the statement's prefix; unset when nothing is logged.
    std::optional<std::string> suffix;
  };
  auto const runtime_unavailable = [] {
    return std::make_exception_ptr(duckdb::SiriusRuntimeUnavailableException("unavailable"));
  };
  auto const unsupported = [] {
    return std::make_exception_ptr(duckdb::NotImplementedException("unsupported op"));
  };
  auto const mismatch = [] {
    return std::make_exception_ptr(duckdb::NotImplementedException("read-view mismatch: x"));
  };
  auto const failure = [] { return std::make_exception_ptr(std::runtime_error("planner failed")); };
  std::vector<log_case> const cases{
    {"runtime unavailable at replan",
     runtime_unavailable,
     decline_stage::replan,
     " (runtime unavailable): unavailable"},
    {"runtime unavailable at validation",
     runtime_unavailable,
     decline_stage::validation,
     " (runtime unavailable): unavailable"},
    {"unsupported at replan",
     unsupported,
     decline_stage::replan,
     " (replan unsupported): unsupported op"},
    {"unsupported at validation",
     unsupported,
     decline_stage::validation,
     " (unsupported): unsupported op"},
    {"read-view mismatch at replan",
     mismatch,
     decline_stage::replan,
     " (replan unsupported): read-view mismatch: x"},
    {"read-view mismatch at validation", mismatch, decline_stage::validation, std::nullopt},
    {"failure at replan", failure, decline_stage::replan, " (replan failed): planner failed"},
    {"failure at validation", failure, decline_stage::validation, ": planner failed"},
  };
  for (auto const& test : cases) {
    CAPTURE(test.name);
    for (auto const statement : all_statements) {
      CAPTURE(static_cast<int>(statement));
      sirius::test::scoped_recording_log_sink logs("info");
      REQUIRE_FALSE(
        apply_policy(*con, test.error(), test.stage, statement, local_policy(), "SELECT 42"));
      auto const lines = decline_lines(logs);
      if (!test.suffix) {
        CHECK(lines.empty());
        continue;
      }
      auto const prefix = statement == decline_statement::explain
                            ? std::string("Sirius EXPLAIN: would fall back to CPU")
                            : std::string("Transparent execution fallback");
      REQUIRE(lines.size() == 1);
      CHECK(lines[0] == prefix + *test.suffix);
    }
  }
}
