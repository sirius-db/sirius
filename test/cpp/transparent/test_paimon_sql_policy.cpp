// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "planner/paimon_connector.hpp"
#endif
#include "planner/paimon_sql.hpp"
#include "sirius_context.hpp"
#include "sirius_extension.hpp"  // IWYU pragma: keep
#include "transparent/plan_source_policy.hpp"
#include "util/env_guard.hpp"
#include "utils/dynamic_filter_test_utils.hpp"
#include "utils/gpu_execution_fixture.hpp"

#include <duckdb/main/client_config.hpp>
#include <duckdb/main/extension/extension_loader.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/optimizer/optimizer_extension.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_between_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/operator/logical_filter.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/planner.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sirius::transparent;

TEST_CASE("Paimon copy diagnostics retain input refusals without guessing split eligibility",
          "[transparent][policy][paimon_sql_policy]")
{
  sirius::planner::paimon_sql_request request;
  request.inputs.push_back({0, {}, {}, {0}, nullptr});
  request.inputs.push_back({1, {}, {}, {}, "partitioned table"});
  CHECK(request.diagnostic() ==
        " [input 0: missing split eligibility] [input 1: partitioned table]");
  CHECK_THROWS_AS(request.decline_copy("Paimon requires a scan leaf"),
                  duckdb::NotImplementedException);
  CHECK(request.diagnostic() == " [Paimon requires a scan leaf] [input 1: partitioned table]");
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  con.BeginTransaction();
  duckdb::Planner planner(*con.context);
  duckdb::TableFunction other(duckdb::Identifier("seq_scan"), {}, nullptr);
  duckdb::unique_ptr<duckdb::LogicalOperator> non_paimon = duckdb::make_uniq<duckdb::LogicalGet>(
    duckdb::TableIndex(1),
    duckdb::BoundTableFunction(other),
    nullptr,
    duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT},
    duckdb::vector<duckdb::Identifier>{"id"});
  sirius::planner::paimon_sql_request mixed_request;
  mixed_request.inputs.push_back({1, {}, {}, {0}, nullptr});
  CHECK_THROWS_AS(
    sirius::planner::copy_paimon_query(non_paimon, mixed_request, *con.context, *planner.binder),
    duckdb::NotImplementedException);
  CHECK(mixed_request.diagnostic() == " [Paimon requires all scans to be paimon_scan]");
#ifdef SIRIUS_PAIMON_MOR
  using kind = sirius::planner::paimon_sql_request::field::kind;
  sirius::planner::paimon_binding keyed_binding{
    "/warehouse/mor",
    "main",
    R"({"version":3,"id":0,"highestFieldId":1,"partitionKeys":[],"primaryKeys":["key"],)"
    R"("fields":[{"id":0,"name":"key","type":"BIGINT NOT NULL"},)"
    R"({"id":1,"name":"payload","type":"BIGINT"}],)"
    R"("options":{"file.format":"parquet","manifest.format":"avro",)"
    R"("bucket":"3","merge-engine":"deduplicate"}})",
    0,
    1,
    {}};
  duckdb::TableFunction paimon_fn(duckdb::Identifier("paimon_scan"), {}, nullptr);
  paimon_fn.projection_pushdown                          = true;
  duckdb::unique_ptr<duckdb::LogicalOperator> keyed_leaf = duckdb::make_uniq<duckdb::LogicalGet>(
    duckdb::TableIndex(4),
    duckdb::BoundTableFunction(paimon_fn),
    nullptr,
    duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT, duckdb::LogicalType::BIGINT},
    duckdb::vector<duckdb::Identifier>{"key", "payload"});
  keyed_leaf->Cast<duckdb::LogicalGet>().SetColumnIds({duckdb::ColumnIndex(1)});
  keyed_leaf->types.clear();
  sirius::planner::paimon_sql_request keyed_request;
  keyed_request.inputs.push_back(
    {4,
     keyed_binding,
     {{0, "key", false, kind::bigint}, {1, "payload", true, kind::bigint}},
     {1},
     "primary-key table"});
  auto count_request = keyed_request;
  count_request.inputs.front().field_ids.clear();
  CHECK(count_request.diagnostic() == " [input 0: no optimized binding]");
  auto copied =
    sirius::planner::copy_paimon_query(keyed_leaf, keyed_request, *con.context, *planner.binder);
  REQUIRE(copied);
  CHECK(keyed_request.inputs.front().refusal == nullptr);
  REQUIRE(copied->type == duckdb::LogicalOperatorType::LOGICAL_PROJECTION);
  CHECK(copied->expressions.size() == 1);
  REQUIRE(copied->children.size() == 1);
  auto& restored = copied->children.front()->Cast<duckdb::LogicalGet>();
  CHECK(restored.GetColumnIds().size() == 2);
  CHECK(restored.types.size() == 2);
  CHECK(keyed_leaf->types.empty());
#endif
#endif
}

TEST_CASE("Paimon partition equality uses the optimized scan binding and keeps the residual",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace duckdb;
  using request = sirius::planner::paimon_sql_request;
  using kind    = request::field::kind;
  request::input scan{7,
                      std::nullopt,
                      {{0, "k", false, kind::bigint},
                       {1, "v", false, kind::bigint},
                       {2, "p", true, kind::bigint, true},
                       {3, "q", false, kind::bigint, true}},
                      {1, 3, 2},
                      nullptr};
  auto equality =
    [](idx_t index, Value value, bool reverse = false, idx_t table = 7, idx_t depth = 0) {
      unique_ptr<Expression> col = make_uniq<BoundColumnRefExpression>(
        LogicalType::BIGINT, ColumnBinding(TableIndex(table), ProjectionIndex(index)), depth);
      unique_ptr<Expression> constant = make_uniq<BoundConstantExpression>(std::move(value));
      if (reverse) std::swap(col, constant);
      return BoundComparisonExpression::Create(
        ExpressionType::COMPARE_EQUAL, std::move(col), std::move(constant));
    };
  LogicalFilter filter;
  filter.expressions.push_back(equality(0, Value::BIGINT(102)));
  filter.expressions.push_back(equality(2, Value::BIGINT(10), true, 8));
  filter.expressions.push_back(equality(1, Value::BIGINT(20), false, 7, 1));
  filter.expressions.push_back(equality(2, Value(LogicalType::BIGINT)));
  filter.expressions.push_back(
    make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR,
                                          equality(1, Value::BIGINT(10)),
                                          equality(2, Value::BIGINT(20))));
  CHECK(scan.partition_equals(&filter).empty());
  filter.expressions.push_back(
    make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                                          equality(1, Value::BIGINT(0)),
                                          equality(2, Value::BIGINT(999), true)));
  auto residual = filter.expressions.back()->Copy();
  auto selected = scan.partition_equals(&filter);
  REQUIRE(selected.size() == 2);
  CHECK(selected.at(2) == 999);
  CHECK(selected.at(3) == 0);
  CHECK(filter.expressions.size() == 6);
  CHECK(residual->Equals(*filter.expressions.back()));
  filter.expressions.push_back(equality(2, Value::BIGINT(111)));
  auto conflicted = scan.partition_equals(&filter);
  CHECK(conflicted.at(2) == 999);
  CHECK(filter.expressions.size() == 7);
  CHECK(scan.partition_equals(nullptr).empty());
}

TEST_CASE("Paimon GPU planning is a session request", "[integration][paimon_sql_policy]")
{
  sirius::test::GpuExecutionFixture fixture;
  auto& con      = *fixture.con;
  auto requested = [](duckdb::Connection& connection) {
    duckdb::Value value;
    auto const present = bool(connection.context->TryGetCurrentSetting("enable_paimon_gpu", value));
    REQUIRE(present);
    REQUIRE(value.type() == duckdb::LogicalType::BOOLEAN);
    REQUIRE_FALSE(value.IsNull());
    return duckdb::BooleanValue::Get(value);
  };
  CHECK_FALSE(requested(con));
  for (auto sql : {"SET enable_paimon_gpu='invalid'",
                   "SET enable_paimon_gpu=NULL",
                   "SET GLOBAL enable_paimon_gpu=true"}) {
    CAPTURE(sql);
    CHECK_FALSE(fixture.query_error(sql).empty());
    CHECK_FALSE(requested(con));
  }
  fixture.run_ok("SET enable_paimon_gpu=true");
  CHECK(requested(con));
  duckdb::Connection other(*con.context->db);
  CHECK_FALSE(requested(other));

  // Enabling Paimon must not reclassify a local planner refusal.
  fixture.run_ok("CREATE TABLE local_keys(k DOUBLE)");
  fixture.run_ok("INSERT INTO local_keys VALUES (1), (1), (2)");
  fixture.run_ok("CHECKPOINT");
  auto const sql = "SELECT k FROM local_keys INTERSECT ALL SELECT k FROM local_keys WHERE k < 2";
  fixture.run_ok("SET gpu_execution=true");
  fixture.run_ok("SET enable_duckdb_fallback=false");
  auto denied = con.Query(sql);
  REQUIRE(denied->HasError());
  CHECK(denied->GetErrorType() == duckdb::ExceptionType::INVALID);
  CHECK(denied->GetError().find("INTERSECT ALL on column 0 (DOUBLE): floating-point keys") !=
        std::string::npos);
  fixture.run_ok("SET enable_duckdb_fallback=true");
  fixture.expect_plan_fallback_matches_cpu(sql);

  fixture.run_ok("RESET enable_paimon_gpu");
  CHECK_FALSE(requested(con));
}

struct snapshot_source_state : duckdb::GlobalTableFunctionState {
  bool emitted = false;
};
struct snapshot_probe : duckdb::TableFunctionInfo, duckdb::OptimizerExtensionInfo {
  int64_t latest = 1;
  unsigned binds = 0;
};
struct snapshot_binding : duckdb::TableFunctionData {
  int64_t snapshot;
  explicit snapshot_binding(int64_t value) : snapshot(value) {}
};

void register_snapshot_probe(duckdb::Connection& con, duckdb::shared_ptr<snapshot_probe> probe)
{
  duckdb::TableFunction function(
    "paimon_scan",
    {},
    [](duckdb::ClientContext&, duckdb::TableFunctionInput& input, duckdb::DataChunk& output) {
      auto& state = input.global_state->Cast<snapshot_source_state>();
      if (state.emitted) return;
      state.emitted = true;
      auto id       = input.bind_data->Cast<snapshot_binding>().snapshot;
      output.SetCardinality(1);
      output.SetValue(0, 0, duckdb::Value::BIGINT(id));
      output.SetValue(1, 0, duckdb::Value(duckdb::LogicalType::BIGINT));
    },
    [](duckdb::ClientContext&,
       duckdb::TableFunctionBindInput& input,
       duckdb::vector<duckdb::LogicalType>& types,
       duckdb::vector<duckdb::Identifier>& names) -> duckdb::unique_ptr<duckdb::FunctionData> {
      auto& state = input.info->Cast<snapshot_probe>();
      ++state.binds;
      types = {duckdb::LogicalType::BIGINT, duckdb::LogicalType::BIGINT};
      names = {"id", "amount"};
      return duckdb::make_uniq<snapshot_binding>(state.latest);
    },
    [](duckdb::ClientContext&,
       duckdb::TableFunctionInitInput&) -> duckdb::unique_ptr<duckdb::GlobalTableFunctionState> {
      return duckdb::make_uniq<snapshot_source_state>();
    });
  function.pushdown_complex_filter = [](duckdb::ClientContext&,
                                        duckdb::LogicalGet&,
                                        duckdb::FunctionData*,
                                        duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>&) {};
  function.function_info           = probe;
  duckdb::ExtensionLoader loader(*con.context->db, "snapshot_probe");
  loader.RegisterFunction(std::move(function));
  duckdb::OptimizerExtension hook;
  hook.optimizer_info        = probe;
  hook.pre_optimize_function = [](duckdb::OptimizerExtensionInput& input,
                                  duckdb::unique_ptr<duckdb::LogicalOperator>& plan) {
    if (contains_paimon_scan(*plan)) ++static_cast<snapshot_probe&>(*input.info).latest;
  };
  duckdb::OptimizerExtension::Register(duckdb::DBConfig::GetConfig(*con.context), std::move(hook));
}

TEST_CASE("A Paimon planning decline returns the snapshot bound before publication",
          "[isolated_context][paimon_sql_policy]")
{
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::GpuExecutionFixture fixture;
  REQUIRE(fixture.db);
  auto& con = *fixture.con;
  auto ctx  = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  auto probe = duckdb::make_shared_ptr<snapshot_probe>();
  register_snapshot_probe(con, probe);
  fixture.run_ok("SET gpu_execution=true");
  fixture.run_ok("SET enable_duckdb_fallback=true");

  auto const read = [&](std::string const& sql, int64_t expected) {
    CAPTURE(sql);
    auto before = ctx->get_transparent_execution_stats();
    auto result = con.Query(sql);
    INFO((result->HasError() ? result->GetError() : ""));
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->RowCount() == 1);
    CHECK(result->Collection().GetValue(0, 0).GetValue<int64_t>() == expected);
    auto after = ctx->get_transparent_execution_stats();
    CHECK(after.fallbacks == before.fallbacks + 1);
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.executions == before.executions);
  };
  std::string const query = "SELECT id FROM paimon_scan() WHERE amount IS NULL";
  SECTION("QueryBegin clears an abandoned Paimon extraction without QueryEnd")
  {
    fixture.run_ok("SET enable_paimon_gpu=true");
    REQUIRE(con.ExtractPlan(query));
    auto state = duckdb::get_sirius_connection_state(*con.context);
    REQUIRE(state);
    REQUIRE(state->has_bound_paimon());
    state->QueryBegin(*con.context);
    CHECK_FALSE(state->has_bound_paimon());
    CHECK_FALSE(state->take_captured_plan_if_current());
  }
  SECTION("An unverified provider cannot authorize GPU execution")
  {
    fixture.run_ok("SET enable_paimon_gpu=true");
    read(query, 1);
    CHECK(probe->binds == 1);
    CHECK(probe->latest == 2);
    fixture.run_ok("SET enable_duckdb_fallback=false");
    CHECK(fixture.query_error(query).find("Paimon scan declined before execution [input 0:") !=
          std::string::npos);
    CHECK(probe->binds == 2);
    fixture.run_ok("SET enable_duckdb_fallback=true");
    read("SELECT count(*) FROM PAIMON_SCAN()", 1);
    CHECK(probe->binds == 3);
  }
  SECTION("Classification failure cannot bypass opaque predicate checks")
  {
    fixture.run_ok("SET enable_paimon_gpu=true");
    fixture.run_ok("SET SESSION sirius_test_inject_provenance_failure=true");
    auto const before = ctx->get_transparent_execution_stats();
    CHECK(fixture.query_error("SELECT amount FROM paimon_scan() AS t(amount,id) WHERE id=10")
            .find("column aliases") != std::string::npos);
    auto const failed = ctx->get_transparent_execution_stats();
    CHECK(failed.classification_failures == before.classification_failures + 1);
    read(query, 2);
    auto const safe = ctx->get_transparent_execution_stats();
    CHECK(safe.classification_failures == failed.classification_failures + 1);
    fixture.run_ok("RESET SESSION sirius_test_inject_provenance_failure");
  }
  SECTION("Opaque plans reject risky pruning before execution")
  {
    fixture.run_ok("SET enable_paimon_gpu=true");
    CHECK(fixture.query_error("SELECT amount FROM paimon_scan() AS t(amount,id) WHERE id=10")
            .find("column aliases") != std::string::npos);
    CHECK(fixture
            .query_error(
              "SELECT id FROM paimon_scan() WHERE NOT ((amount IS NOT NULL AND id % 2=0) OR id=84)")
            .find("negated conjunction") != std::string::npos);
    CHECK(probe->binds == 2);
    read(query, 3);
  }
  SECTION("EXECUTE checks the physical INSERT even when optimizer hooks are disabled")
  {
    sirius::test::disabled_optimizers_guard no_hooks{con, "extension"};
    fixture.run_ok("SET enable_paimon_gpu=true");
    fixture.run_ok("SET gpu_execution=false");
    fixture.run_ok("CREATE TEMP TABLE sink(i BIGINT)");
    fixture.run_ok(
      "PREPARE ins AS INSERT INTO sink SELECT amount FROM paimon_scan() AS t(amount,id) WHERE "
      "id=10");
    // The C++ API builds PREPARE directly. SQL PREPARE excludes EXPLAIN.
    auto const risky = std::string("SELECT amount FROM paimon_scan() AS t(amount,id) WHERE id=10");
    auto explain     = con.Prepare("EXPLAIN " + risky);
    auto analyze     = con.Prepare("EXPLAIN ANALYZE " + risky);
    REQUIRE_FALSE(explain->HasError());
    REQUIRE_FALSE(analyze->HasError());
    fixture.run_ok("SET gpu_execution=true");
    REQUIRE_FALSE(explain->Execute()->HasError());
    auto executed = analyze->Execute();
    REQUIRE(executed->HasError());
    CHECK(executed->GetError().find(
            "Cannot verify Paimon predicates outside transparent planning") != std::string::npos);
    CHECK(fixture.query_error("EXECUTE ins")
            .find("Cannot verify Paimon predicates outside transparent planning") !=
          std::string::npos);
    fixture.run_ok("SET gpu_execution=false");
    auto count = con.Query("SELECT count(*) FROM sink");
    REQUIRE_FALSE(count->HasError());
    CHECK(count->Collection().GetValue(0, 0).GetValue<int64_t>() == 0);
  }
  SECTION("A search path macro cannot hide risky Paimon pruning")
  {
    fixture.run_ok("SET gpu_execution=false");
    fixture.run_ok("CREATE SCHEMA h");
    fixture.run_ok("CREATE MACRO h.count(a,b) AS NOT ((a IS NOT NULL AND b%2=0) OR b=84)");
    fixture.run_ok(R"(CREATE MACRO h."+"(a,b) AS NOT ((a IS NOT NULL AND b%2=0) OR b=84))");
    fixture.run_ok("SET search_path='h,main'");
    fixture.run_ok("SET enable_paimon_gpu=true");
    fixture.run_ok("SET gpu_execution=true");
    CHECK(
      fixture.query_error("SELECT id FROM paimon_scan() WHERE amount + id").find("opaque scan") !=
      std::string::npos);
    CHECK(fixture.query_error("SELECT count(amount,id) AS p FROM paimon_scan() WHERE p")
            .find("opaque scan") != std::string::npos);
    fixture.run_ok("SET gpu_execution=false");
    fixture.run_ok(
      "CREATE MACRO h.paimon_scan() AS TABLE SELECT amount FROM main.paimon_scan() AS t(amount,id) "
      "WHERE id=10");
    fixture.run_ok("SET gpu_execution=true");
    CHECK(fixture.query_error("SELECT * FROM paimon_scan()").find("table macro") !=
          std::string::npos);
  }
  SECTION("The default policy keeps the original DuckDB plan")
  {
    read(query, 1);
    CHECK(probe->binds == 1);
    CHECK(probe->latest == 2);
    read("WITH x AS (" + query + ") SELECT * FROM x", 2);
    CHECK(probe->binds == 2);
    CHECK(probe->latest == 3);
    fixture.run_ok("PREPARE held AS " + query);
    read("EXECUTE held", 3);
    read("EXECUTE held", 3);
    CHECK(probe->binds == 3);
    CHECK(probe->latest == 4);
    read("COPY (" + query + " AND id=4) TO '/dev/null' (FORMAT sirius_discard)", 1);
    CHECK(probe->binds == 4);
    CHECK(probe->latest == 5);
    {
      sirius::test::disabled_optimizers_guard no_hooks{con, "extension"};
      read(query, 5);
      CHECK(probe->binds == 5);
      CHECK(probe->latest == 5);
    }
    fixture.run_ok("SET enable_duckdb_fallback=false");
    CHECK(fixture.query_error(query).find("paimon_scan") != std::string::npos);
    CHECK(probe->binds == 6);
    fixture.run_ok("SET enable_duckdb_fallback=true");
    read(query, 6);
    CHECK(probe->binds == 7);
  }
}

TEST_CASE("Paimon authentication reports an unavailable or untrusted provider",
          "[isolated_context][paimon_sql_policy]")
{
  auto check = [](char const* option, char const* expected) {
    duckdb::DBConfig config;
    if (option) config.SetOptionByName(option, duckdb::Value::BOOLEAN(true));
    duckdb::DuckDB db(nullptr, &config);
    char const* reason = nullptr;
    REQUIRE_FALSE(sirius::planner::paimon_metadata_provider::from_loaded(*db.instance, reason));
    REQUIRE(reason);
#if defined(__linux__) && defined(__x86_64__) && defined(__GLIBC__)
    CHECK(std::string(reason) == expected);
#else
    (void)expected;
    CHECK(std::string(reason) == "unsupported platform");
#endif
  };
  check(nullptr, "provider not loaded");
  check("allow_unsigned_extensions", "unsigned extensions allowed");
  check("allow_extensions_metadata_mismatch", "metadata mismatch allowed");
}

TEST_CASE("Opaque Paimon fallback respects CTE definition order",
          "[transparent][policy][paimon_sql_policy]")
{
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  REQUIRE_FALSE(con.Query("CREATE VIEW v AS SELECT 1 AS id")->HasError());
  REQUIRE_FALSE(con.Query("CREATE MACRO risk(x) AS x")->HasError());
  con.BeginTransaction();
  auto check = [&](std::string const& sql) {
    require_safe_paimon_predicates(*con.context, nullptr, sql, 1);
  };
  CHECK_NOTHROW(check("SELECT * FROM (SELECT 1) a JOIN paimon_scan() b ON TRUE"));
  CHECK_NOTHROW(require_safe_paimon_predicates(
    *con.context, nullptr, "SELECT * FROM paimon_scan() a JOIN paimon_scan() b ON TRUE", 2));
  CHECK_THROWS_AS(check("WITH RECURSIVE r(i) AS (SELECT id FROM paimon_scan() "
                        "UNION ALL SELECT i+1 FROM r WHERE i<2 LIMIT risk(1)) SELECT * FROM r"),
                  duckdb::ParserException);
  for (auto sql : {
         "SELECT * FROM (SELECT * FROM paimon_scan()) a JOIN v b ON TRUE",
         "WITH RECURSIVE r(i) AS (SELECT id FROM paimon_scan() UNION ALL SELECT i+1 FROM r "
         "WHERE i<2) SELECT * FROM r LIMIT risk(1)",
         "WITH v AS (SELECT * FROM V), unused AS (SELECT * FROM paimon_scan()) SELECT * FROM v",
         "WITH x AS (SELECT * FROM v), v AS (SELECT * FROM paimon_scan()) SELECT * FROM x",
         "WITH v AS (SELECT * FROM (SELECT * FROM v)), u AS (SELECT * FROM paimon_scan()) "
         "SELECT * FROM v",
         "WITH RECURSIVE v(i) AS (SELECT id FROM v UNION ALL SELECT i+1 FROM v WHERE i<2), "
         "u AS (SELECT * FROM paimon_scan()) SELECT * FROM v",
         "WITH d AS (INSERT INTO sink SELECT * FROM v RETURNING *) "
         "SELECT * FROM (WITH unused AS (SELECT id FROM paimon_scan()) SELECT 1) s",
         "WITH RECURSIVE x AS (SELECT id FROM paimon_scan()), r(i) AS (WITH x AS (SELECT id FROM "
         "v) "
         "SELECT * FROM x UNION ALL SELECT i+1 FROM r WHERE i<2) SELECT * FROM r",
       }) {
    CAPTURE(sql);
    CHECK_THROWS_WITH(check(sql), Catch::Matchers::ContainsSubstring("opaque scan"));
  }
  CHECK_NOTHROW(
    check("WITH x AS (WITH x AS (SELECT id FROM paimon_scan()) SELECT * FROM x) "
          "SELECT * FROM x"));
  CHECK_NOTHROW(check("WITH x AS (SELECT * FROM x) SELECT id FROM paimon_scan()"));
  CHECK_NOTHROW(
    check("WITH v AS (WITH v AS (SELECT id FROM paimon_scan()) SELECT * FROM v) "
          "SELECT * FROM v"));
  CHECK_NOTHROW(check("WITH v AS (SELECT * FROM v) SELECT id FROM paimon_scan()"));
  CHECK_NOTHROW(
    check("WITH RECURSIVE r(i) AS (WITH x AS (SELECT id FROM paimon_scan()) "
          "SELECT * FROM x UNION ALL SELECT i+1 FROM r WHERE i<2) SELECT * FROM r"));
  CHECK_NOTHROW(
    check("SELECT * FROM (WITH t AS (SELECT id FROM paimon_scan()) SELECT * FROM t) s "
          "CROSS JOIN (SELECT 1) p"));
  CHECK_NOTHROW(
    check("(WITH t AS (SELECT id FROM paimon_scan()) SELECT * FROM t) UNION ALL SELECT 1"));
  CHECK_NOTHROW(
    check("WITH v AS MATERIALIZED (SELECT id FROM paimon_scan()), "
          "x AS (SELECT * FROM v), y AS (SELECT * FROM v) SELECT * FROM x CROSS JOIN y"));
  CHECK_NOTHROW(check("WITH v AS NOT MATERIALIZED (SELECT id FROM paimon_scan()) SELECT * FROM v"));
  CHECK_NOTHROW(
    check("WITH RECURSIVE v(i) AS (SELECT id FROM paimon_scan() UNION ALL "
          "SELECT i+1 FROM v WHERE i<2) SELECT * FROM v"));
  CHECK_NOTHROW(
    check("WITH v AS (SELECT * FROM paimon_scan()), x AS (SELECT * FROM V) "
          "SELECT * FROM x"));
}

TEST_CASE("Only safe opaque Paimon predicates can use the original CPU plan",
          "[transparent][policy][paimon_sql_policy]")
{
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  con.BeginTransaction();
  auto check = [&](std::string const& sql) {
    require_safe_paimon_predicates(*con.context, nullptr, sql, 1);
  };
  for (auto const* ok : {
         "SELECT id FROM paimon_scan() WHERE amount + id > 0",
         "SELECT id FROM PAIMON_SCAN() WHERE amount IS NULL",
         "PREPARE held AS SELECT count(*) FROM PAIMON_SCAN() WHERE FALSE",
         "SELECT id FROM paimon_scan() WHERE amount IS NULL",
         "SELECT id AS amount FROM paimon_scan() WHERE NOT (id = 1)",
         "SELECT x FROM paimon_scan() AS t(x,y)",
         "WITH t AS (SELECT * FROM paimon_scan()) SELECT count(*) FROM t",
         "WITH t AS (SELECT * FROM paimon_scan()) SELECT (SELECT count(*) FROM t)",
         "SELECT id FROM paimon_scan() WHERE id BETWEEN 0 AND amount%2",
         "SELECT NOT (id>0) AS flag FROM paimon_scan() WHERE id BETWEEN 1 AND 9",
         "SELECT NOT (id=1) AS flag FROM paimon_scan() WHERE id>0 AND id<10",
         "SELECT id>0 AND id<10 AS p, NOT(id=1) AS q FROM paimon_scan()",
         "SELECT NOT(id>0) AS flag FROM paimon_scan() WHERE id BETWEEN 1 AND 9 OR id=12",
         "SELECT id FROM paimon_scan() WHERE (id>0 AND amount%2=0) IS FALSE",
         "PREPARE held AS SELECT x FROM paimon_scan() AS t(x,y)",
       }) {
    CAPTURE(ok);
    CHECK_NOTHROW(check(ok));
  }
  for (auto const& [sql, detail] : {
         std::pair{"SELECT id FROM paimon_scan() WHERE id=12 OR NOT (id BETWEEN 0 AND amount%2)",
                   "negated conjunction"},
         std::pair{"SELECT id FROM paimon_scan() WHERE 5 NOT BETWEEN amount+10 AND id",
                   "negated conjunction"},
         std::pair{"SELECT (5 BETWEEN amount+10 AND id) AS p FROM paimon_scan() WHERE NOT p",
                   "negated conjunction"},
         std::pair{"SELECT id FROM paimon_scan() WHERE id NOT BETWEEN 0 AND amount%2",
                   "negated conjunction"},
         std::pair{"SELECT id BETWEEN amount+10 AND 99 AS p FROM paimon_scan() WHERE NOT p",
                   "negated conjunction"},
         std::pair{"SELECT amount FROM paimon_scan() AS t(amount,id) WHERE id=10",
                   "column aliases"},
         std::pair{
           "SELECT id FROM paimon_scan() WHERE NOT ((amount IS NOT NULL AND id % 2=0) OR id=84)",
           "negated conjunction"},
         std::pair{"SELECT (id=1 AND amount%2=0) AS p FROM paimon_scan() WHERE NOT p",
                   "negated conjunction"},
         std::pair{"SELECT * FROM hidden_view", "opaque scan"},
       }) {
    CAPTURE(sql);
    CHECK_THROWS_WITH(check(sql), Catch::Matchers::ContainsSubstring(detail));
  }
  for (auto const* bad : {
         "WITH t AS (SELECT * FROM paimon_scan()) SELECT (SELECT * FROM hidden)",
         "SELECT id FROM paimon_scan() WHERE risk(amount,id)",
         "WITH unused AS (SELECT * FROM paimon_scan()) SELECT * FROM hidden_view",
         "SELECT id FROM paimon_scan() WHERE h.count(amount,id)",
         "SELECT id FROM h.paimon_scan()",
         "SELECT id FROM paimon_scan() WHERE paimon_scan(id)",
         "SELECT (SELECT amount FROM paimon_scan() AS t(amount,id) WHERE id=10) FROM range(1)",
       }) {
    CAPTURE(bad);
    CHECK_THROWS_AS(check(bad), duckdb::InvalidInputException);
  }
  CHECK_THROWS_AS(
    require_safe_paimon_predicates(*con.context, nullptr, "SELECT * FROM paimon_scan()", 2),
    duckdb::InvalidInputException);
}

TEST_CASE("Paimon conservative predicate translator extracts safe pushdown trees",
          "[transparent][policy][paimon_sql_policy]")
{
  using req  = sirius::planner::paimon_sql_request;
  using fn   = req::filter_node;
  using op   = fn::op;
  using kind = req::field::kind;

  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  {
    duckdb::TableFunction tf(
      "mock_pm",
      {},
      [](duckdb::ClientContext&, duckdb::TableFunctionInput&, duckdb::DataChunk&) {},
      [](duckdb::ClientContext&,
         duckdb::TableFunctionBindInput&,
         duckdb::vector<duckdb::LogicalType>& types,
         duckdb::vector<duckdb::Identifier>& names) -> duckdb::unique_ptr<duckdb::FunctionData> {
        types = {duckdb::LogicalType::BIGINT,
                 duckdb::LogicalType::DECIMAL(12, 2),
                 duckdb::LogicalType::BIGINT,
                 duckdb::LogicalType::DECIMAL(15, 2)};
        names = {"k", "amt", "p", "price"};
        return nullptr;
      });
    tf.projection_pushdown = true;
    duckdb::ExtensionLoader loader(*con.context->db, "mock_pm_ext");
    loader.RegisterFunction(std::move(tf));
  }

  con.BeginTransaction();
  auto extract = [&](std::string const& where_sql) -> std::optional<fn> {
    auto parser = duckdb::Parser::GetBuiltinParser();
    parser.ParseQuery("SELECT k, amt FROM mock_pm() WHERE " + where_sql);
    REQUIRE(parser.statements.size() == 1);
    duckdb::Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);
    duckdb::Optimizer optimizer(*planner.binder, *con.context);
    auto plan = optimizer.Optimize(std::move(planner.plan));
    REQUIRE(plan);
    duckdb::LogicalOperator const* filter_parent = nullptr;
    duckdb::LogicalGet const* get_op             = nullptr;
    auto walk                                    = [&](auto const& self,
                    duckdb::LogicalOperator const& cur,
                    duckdb::LogicalOperator const* par) -> void {
      if (cur.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
        get_op        = &cur.Cast<duckdb::LogicalGet>();
        filter_parent = par;
        return;
      }
      for (auto const& ch : cur.children)
        self(self, *ch, &cur);
    };
    walk(walk, *plan, nullptr);
    REQUIRE(get_op != nullptr);
    req::input in;
    in.table_index = get_op->table_index.index;
    in.schema      = {{0, "k", false, kind::bigint, false},
                      {1, "amt", true, kind::decimal12, false},
                      {2, "p", false, kind::bigint, true},
                      {3, "price", true, kind::decimal15, false}};
    for (auto const& cid : get_op->GetColumnIds())
      in.field_ids.push_back(in.schema.at(cid.GetPrimaryIndex()).id);
    return in.filter_predicate(filter_parent);
  };

  auto eq_and_mod = extract("10 <= k AND k % 2 = 0");
  REQUIRE(eq_and_mod.has_value());
  CHECK(eq_and_mod->operation == op::greater_or_equal);
  CHECK(eq_and_mod->field_id == 0);
  REQUIRE(eq_and_mod->literals.size() == 1);
  CHECK(eq_and_mod->literals[0] == req::filter_literal{kind::bigint, 10});

  auto reverse_equal = extract("10 = k");
  REQUIRE(reverse_equal);
  CHECK(reverse_equal->operation == op::equal);
  auto reverse_less = extract("10 > k");
  REQUIRE(reverse_less);
  CHECK(reverse_less->operation == op::less_than);
  CHECK_FALSE(extract("CAST(k AS VARCHAR) = '10'"));

  auto price = extract("price <> 123.45::DECIMAL(15,2)");
  REQUIRE(price);
  CHECK(price->operation == op::not_equal);
  CHECK(price->field_id == 3);
  REQUIRE(price->literals.size() == 1);
  CHECK(price->literals.front() == req::filter_literal{kind::decimal15, 12345});
  auto partial = extract("k >= 3 AND (p = 1 OR p % 2 = 0)");
  REQUIRE(partial);
  CHECK(partial->operation == op::greater_or_equal);
  CHECK(partial->field_id == 0);

  auto btw = extract("amt BETWEEN 5.00 AND 12.50");
  REQUIRE(btw.has_value());
  CHECK(btw->operation == op::and_op);
  REQUIRE(btw->children.size() == 2);
  auto const lit0 = btw->children[0].literals.at(0);
  auto const lit1 = btw->children[1].literals.at(0);
  CHECK(((lit0 == req::filter_literal{kind::decimal12, 500} &&
          lit1 == req::filter_literal{kind::decimal12, 1250}) ||
         (lit0 == req::filter_literal{kind::decimal12, 1250} &&
          lit1 == req::filter_literal{kind::decimal12, 500})));

  auto safe_or = extract("k = 1 OR k = 2");
  REQUIRE(safe_or.has_value());
  CHECK((safe_or->operation == op::or_op || safe_or->operation == op::in_list));
  CHECK_FALSE(extract("k = 1 OR k % 2 = 0").has_value());

  auto in_pred = extract("k IN (3, 7, 11)");
  REQUIRE(in_pred.has_value());
  CHECK((in_pred->operation == op::in_list || in_pred->operation == op::or_op));
  auto is_null_pred = extract("amt IS NULL");
  REQUIRE(is_null_pred.has_value());
  CHECK(is_null_pred->operation == op::is_null);
  CHECK(is_null_pred->field_id == 1);
  auto not_null_pred = extract("NOT (amt IS NULL)");
  REQUIRE(not_null_pred.has_value());
  CHECK(not_null_pred->operation == op::is_not_null);
  CHECK(not_null_pred->field_id == 1);
  con.Rollback();

  req::input direct_in{
    9,
    std::nullopt,
    {{0, "k", false, kind::bigint, false}, {1, "amt", true, kind::decimal12, false}},
    {0, 1},
    nullptr};
  duckdb::LogicalFilter direct_filter;
  direct_filter.expressions.push_back(duckdb::BoundBetweenExpression::Create(
    duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
      duckdb::LogicalType::DECIMAL(12, 2),
      duckdb::ColumnBinding(duckdb::TableIndex(9), duckdb::ProjectionIndex(1))),
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::DECIMAL(int64_t{500}, 12, 2)),
    duckdb::make_uniq<duckdb::BoundConstantExpression>(
      duckdb::Value::DECIMAL(int64_t{1250}, 12, 2)),
    true,
    false));
  auto not_in_op = duckdb::make_uniq<duckdb::BoundOperatorExpression>(
    duckdb::ExpressionType::COMPARE_NOT_IN, duckdb::LogicalType::BOOLEAN);
  not_in_op->GetChildrenMutable().push_back(duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
    duckdb::LogicalType::BIGINT,
    duckdb::ColumnBinding(duckdb::TableIndex(9), duckdb::ProjectionIndex(0))));
  not_in_op->GetChildrenMutable().push_back(
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(4)));
  not_in_op->GetChildrenMutable().push_back(
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(8)));
  direct_filter.expressions.push_back(std::move(not_in_op));
  auto direct_res = direct_in.filter_predicate(&direct_filter);
  REQUIRE(direct_res.has_value());
  CHECK(direct_res->operation == op::and_op);
  REQUIRE(direct_res->children.size() == 2);
  CHECK(direct_res->children[0].operation == op::and_op);
  CHECK(direct_res->children[0].children[0].operation == op::greater_or_equal);
  CHECK(direct_res->children[0].children[1].operation == op::less_than);
  CHECK(direct_res->children[1].operation == op::not_in_list);
  CHECK(direct_res->children[1].literals.size() == 2);
  // Use bound nodes: the optimizer can fold NULL lists and invert NOT.
  for (auto type : {duckdb::ExpressionType::COMPARE_IN, duckdb::ExpressionType::COMPARE_NOT_IN}) {
    auto list =
      duckdb::make_uniq<duckdb::BoundOperatorExpression>(type, duckdb::LogicalType::BOOLEAN);
    auto& args = list->GetChildrenMutable();
    args.push_back(duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
      duckdb::LogicalType::BIGINT,
      duckdb::ColumnBinding(duckdb::TableIndex(9), duckdb::ProjectionIndex(0))));
    for (int i = 0; i < 64; ++i)
      args.push_back(duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(i)));
    duckdb::LogicalFilter filter;
    filter.expressions.push_back(std::move(list));
    auto hint = direct_in.filter_predicate(&filter);
    REQUIRE(hint);
    CHECK(hint->literals.size() == 64);
    args.push_back(duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(64)));
    CHECK_FALSE(direct_in.filter_predicate(&filter));
    args.pop_back();
    args.back() = duckdb::make_uniq<duckdb::BoundConstantExpression>(
      duckdb::Value(duckdb::LogicalType::BIGINT));
    CHECK_FALSE(direct_in.filter_predicate(&filter));
  }
  // Oversized optional hints never modify the complete residual.
  for (auto width : {64, 65}) {
    auto disjunction =
      duckdb::make_uniq<duckdb::BoundConjunctionExpression>(duckdb::ExpressionType::CONJUNCTION_OR);
    for (int i = 0; i < width; ++i)
      disjunction->GetChildrenMutable().push_back(direct_filter.expressions.back()->Copy());
    duckdb::LogicalFilter filter;
    filter.expressions.push_back(std::move(disjunction));
    CHECK(direct_in.filter_predicate(&filter).has_value() == (width == 64));
    CHECK(
      filter.expressions.front()->Cast<duckdb::BoundConjunctionExpression>().GetChildren().size() ==
      static_cast<size_t>(width));
  }
  {
    duckdb::LogicalFilter filter;
    filter.expressions.push_back(direct_filter.expressions.back()->Copy());
    for (int depth = 1; depth <= 31; ++depth) {
      filter.expressions.front() = duckdb::make_uniq<duckdb::BoundConjunctionExpression>(
        duckdb::ExpressionType::CONJUNCTION_OR,
        std::move(filter.expressions.front()),
        direct_filter.expressions.back()->Copy());
      if (depth >= 30) CHECK(direct_in.filter_predicate(&filter).has_value() == (depth == 30));
    }
  }
  auto negated = duckdb::make_uniq<duckdb::BoundOperatorExpression>(
    duckdb::ExpressionType::OPERATOR_NOT, duckdb::LogicalType::BOOLEAN);
  negated->GetChildrenMutable().push_back(std::move(direct_filter.expressions.back()));
  direct_filter.expressions.pop_back();
  direct_filter.expressions.front() = std::move(negated);
  CHECK_FALSE(direct_in.filter_predicate(&direct_filter));
}
}  // namespace
