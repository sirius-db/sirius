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

#include "exec/query_admission.hpp"
#include "exec/stream_plan_bindings.hpp"
#include "helper/type_conversions.hpp"
#include "log/sink.hpp"
#include "op/scan/generator/generate_function.hpp"
#include "op/scan/table_scan/bound_read_view.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "planner/connector_registry.hpp"
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "planner/paimon_connector.hpp"
#endif
#if defined(SIRIUS_PAIMON_NATIVE_SCAN) && defined(SIRIUS_PAIMON_MOR)
#include "op/scan/paimon/merge_admission.hpp"
#include "op/scan/paimon/paimon_query_budget.hpp"
#include "planner/paimon_merge_limits.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#endif
#include "planner/paimon_resources.hpp"
#include "planner/paimon_sql.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "scan_manager/preparation_test_support.hpp"
#include "sirius_context.hpp"
#include "sirius_extension.hpp"  // IWYU pragma: keep
#include "sirius_sql_rewrite.hpp"
#include "transparent/physical_sirius_execution.hpp"
#include "transparent/plan_source_policy.hpp"
#include "transparent/read_view_registry.hpp"
#include "util/env_guard.hpp"
#include "utils/dynamic_filter_test_utils.hpp"
#include "utils/gpu_execution_fixture.hpp"
#include "utils/isolated_checkpoint_test.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/scoped_temp_directory.hpp"
#include "utils/sirius_test_env.hpp"

#include <catch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <duckdb/catalog/catalog.hpp>
#include <duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp>
#include <duckdb/common/multi_file/multi_file_function.hpp>  // IWYU pragma: keep
#include <duckdb/execution/execution_context.hpp>
#include <duckdb/execution/operator/scan/physical_table_scan.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/main/client_config.hpp>
#include <duckdb/main/extension/extension_loader.hpp>
#include <duckdb/main/extension_manager.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/main/settings.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/optimizer/optimizer_extension.hpp>
#include <duckdb/parallel/interrupt.hpp>
#include <duckdb/parallel/thread_context.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/expression/bound_between_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/operator/logical_dummy_scan.hpp>
#include <duckdb/planner/operator/logical_filter.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <duckdb/planner/planner.hpp>
#include <parquet_extension.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace {
using namespace sirius::transparent;
using sirius::planner::testing::scoped_connector_overrides;

sirius::planner::connector parquet_policy_override(byte_source_class source, bool permitted)
{
  for (auto const& entry : sirius::planner::registered_connectors()) {
    if (entry.function_name != "parquet_scan") continue;
    auto replacement               = entry;
    replacement.byte_source        = source;
    replacement.permits_cpu_replay = permitted;
    replacement.registry_profile   = "test.replay.policy";
    return replacement;
  }
  throw std::logic_error("parquet_scan registry entry is missing");
}

duckdb::LogicalGet* find_policy_get(duckdb::LogicalOperator& node)
{
  if (node.type == duckdb::LogicalOperatorType::LOGICAL_GET)
    return &node.Cast<duckdb::LogicalGet>();
  for (auto& child : node.children) {
    if (auto* get = find_policy_get(*child)) return get;
  }
  return nullptr;
}

struct replay_parquet_fixture {
  sirius::test::scoped_sirius_disable disable;
  sirius::test::scratch_dir files{"replay_policy"};
  duckdb::DuckDB db{nullptr};
  duckdb::Connection con{db};

  replay_parquet_fixture()
  {
    db.LoadStaticExtension<duckdb::SiriusExtension>();
    db.LoadStaticExtension<duckdb::ParquetExtension>();
    REQUIRE(db.ExtensionIsLoaded("sirius"));
    REQUIRE(db.ExtensionIsLoaded("parquet"));
    auto written = con.Query("COPY (SELECT 42 AS id) TO " + files.file_literal("data.parquet") +
                             " (FORMAT PARQUET)");
    REQUIRE(written);
    if (written->HasError()) UNSCOPED_INFO(written->GetError());
    REQUIRE_FALSE(written->HasError());
    con.BeginTransaction();
  }

  duckdb::unique_ptr<duckdb::LogicalOperator> bind()
  {
    auto plan =
      con.ExtractPlan("SELECT id FROM parquet_scan(" + files.file_literal("data.parquet") + ")");
    REQUIRE(plan);
    return plan;
  }

  duckdb::LogicalGet& scan(duckdb::LogicalOperator& plan)
  {
    auto* get = find_policy_get(plan);
    REQUIRE(get);
    REQUIRE(get->function.GetName() == "parquet_scan");
    REQUIRE(get->bind_data);
    auto const* entry = sirius::planner::lookup_connector(*get, *con.context);
    REQUIRE(entry);
    REQUIRE(entry->registry_profile == "test.replay.policy");
    return *get;
  }
};

duckdb::unique_ptr<duckdb::LogicalGet> file_scan(std::string name, std::string path)
{
  auto bind       = duckdb::make_uniq<duckdb::MultiFileBindData>();
  bind->file_list = duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(
    duckdb::vector<duckdb::OpenFileInfo>{duckdb::OpenFileInfo(std::move(path))});
  duckdb::TableFunction function(duckdb::Identifier(name), {}, nullptr);
  return duckdb::make_uniq<duckdb::LogicalGet>(duckdb::TableIndex(1),
                                               duckdb::BoundTableFunction(function),
                                               std::move(bind),
                                               duckdb::vector<duckdb::LogicalType>{},
                                               duckdb::vector<duckdb::Identifier>{});
}

struct non_standard_discovery_error {};

struct throwing_list final : duckdb::SimpleMultiFileList {
  explicit throwing_list(bool non_standard = false)
    : SimpleMultiFileList({}), non_standard(non_standard)
  {
  }
  explicit throwing_list(std::exception_ptr error)
    : SimpleMultiFileList({}), error(std::move(error))
  {
  }
  [[noreturn]] void fail() const
  {
    if (error) std::rethrow_exception(error);
    if (non_standard) throw non_standard_discovery_error{};
    throw std::runtime_error("inventory extraction failed");
  }
  duckdb::vector<duckdb::OpenFileInfo> GetAllFiles() const override { fail(); }
  duckdb::FileExpandResult GetExpandResult() const override { fail(); }
  duckdb::idx_t GetTotalFileCount() const override { fail(); }
  duckdb::OpenFileInfo GetFile(duckdb::idx_t) const override { fail(); }

  bool non_standard = false;
  std::exception_ptr error;
};

struct external_child_operator final : duckdb::PhysicalOperator {
  external_child_operator(duckdb::PhysicalPlan& plan,
                          duckdb::PhysicalOperator const* child,
                          bool fail)
    : PhysicalOperator(plan, duckdb::PhysicalOperatorType::EXTENSION, {}, 0),
      child(child),
      fail(fail)
  {
  }
  duckdb::PhysicalOperator const* child;
  bool fail;
  duckdb::vector<duckdb::const_reference<duckdb::PhysicalOperator>> GetChildren() const override
  {
    if (fail) throw std::runtime_error("physical walk failed");
    if (child) return {*child};
    return {};
  }
};
}  // namespace

TEST_CASE("Registered replay veto survives local MultiFile classification and capture",
          "[transparent][planner][policy][connector_replay]")
{
  auto const declared_source = GENERATE(byte_source_class::unclassified,
                                        byte_source_class::local_file,
                                        byte_source_class::duckdb_native);
  replay_parquet_fixture fixture;
  scoped_connector_overrides scope(*fixture.db.instance,
                                   {parquet_policy_override(declared_source, false)});
  auto plan = fixture.bind();
  auto& get = fixture.scan(*plan);
  SECTION("local inventory") {}
  SECTION("empty inventory")
  {
    get.bind_data->Cast<duckdb::MultiFileBindData>().file_list =
      duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(duckdb::vector<duckdb::OpenFileInfo>{});
  }
  auto const policy = derive_plan_source_policy(*plan, *fixture.con.context);
  REQUIRE(policy.discovery_complete);
  REQUIRE(policy.scans.size() == 1);
  CHECK(policy.scans.front().source == declared_source);
  CHECK_FALSE(policy.cpu_replay_permitted());
  CHECK(policy.scans.front().reason == "connector policy forbids CPU replay");
  CHECK_THROWS_WITH(
    require_cpu_replay(policy, "", "forced GPU failure"),
    "CPU fallback is not supported: parquet_scan: connector policy forbids CPU replay. "
    "Underlying GPU error: forced GPU failure");

  auto const view = sirius::op::scan::capture_bound_read_view(get, *fixture.con.context);
  CHECK(view.replay_policy.source == declared_source);
  CHECK_FALSE(view.replay_policy.permits_cpu_replay);
  CHECK(view.replay_policy.reason == "connector policy");
}

TEST_CASE("Registered unclassified permission keeps its source classification",
          "[transparent][planner][policy][connector_replay]")
{
  replay_parquet_fixture fixture;
  scoped_connector_overrides scope(
    *fixture.db.instance, {parquet_policy_override(byte_source_class::unclassified, true)});
  auto plan         = fixture.bind();
  auto& get         = fixture.scan(*plan);
  auto const policy = derive_plan_source_policy(*plan, *fixture.con.context);
  REQUIRE(policy.discovery_complete);
  REQUIRE(policy.scans.size() == 1);
  CHECK(policy.scans.front().source == byte_source_class::unclassified);
  CHECK(policy.cpu_replay_permitted());
  CHECK(policy.scans.front().reason.empty());
  CHECK(policy.reason().empty());
  CHECK_NOTHROW(require_cpu_replay(policy, "", "forced GPU failure"));

  auto const view = sirius::op::scan::capture_bound_read_view(get, *fixture.con.context);
  CHECK(view.replay_policy.source == byte_source_class::unclassified);
  CHECK(view.replay_policy.permits_cpu_replay);
  CHECK(view.replay_policy.reason.empty());
}

TEST_CASE("S3 inventory restricts registered MultiFile replay policies",
          "[transparent][planner][policy][connector_replay]")
{
  auto const declared_source =
    GENERATE(byte_source_class::local_file, byte_source_class::unclassified);
  auto const permitted = GENERATE(false, true);
  replay_parquet_fixture fixture;
  scoped_connector_overrides scope(*fixture.db.instance,
                                   {parquet_policy_override(declared_source, permitted)});
  auto plan = fixture.bind();
  auto& get = fixture.scan(*plan);
  // Substitute inventory after local binding so no S3 I/O is needed to exercise the veto.
  get.bind_data->Cast<duckdb::MultiFileBindData>().file_list =
    duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(duckdb::vector<duckdb::OpenFileInfo>{
      duckdb::OpenFileInfo(fixture.files.file("data.parquet")),
      duckdb::OpenFileInfo("s3://bucket/replay-policy.parquet")});
  auto const policy = derive_plan_source_policy(*plan, *fixture.con.context);
  REQUIRE(policy.discovery_complete);
  REQUIRE(policy.scans.size() == 1);
  CHECK(policy.scans.front().source == byte_source_class::sirius_owned_s3);
  CHECK_FALSE(policy.cpu_replay_permitted());
  CHECK(policy.reads_sirius_owned_s3());
  CHECK(policy.scans.front().reason == "S3 CPU fallback is not supported");
  CHECK_THROWS_AS(require_cpu_replay(policy, "", "forced GPU failure"), std::runtime_error);

  auto const view = sirius::op::scan::capture_bound_read_view(get, *fixture.con.context);
  CHECK(view.replay_policy.source == byte_source_class::sirius_owned_s3);
  CHECK_FALSE(view.replay_policy.permits_cpu_replay);
  CHECK(view.replay_policy.reason == "s3");
}

TEST_CASE("Missing connector entries keep the local and S3 replay heuristics",
          "[transparent][planner][policy][connector_replay]")
{
  auto const remote = GENERATE(false, true);
  replay_parquet_fixture fixture;
  auto node = file_scan("unregistered_policy_probe",
                        remote ? "s3://bucket/replay-policy.parquet" : "local.parquet");
  REQUIRE(sirius::planner::lookup_connector(*node, *fixture.con.context) == nullptr);
  auto const policy = derive_plan_source_policy(*node, *fixture.con.context);
  REQUIRE(policy.discovery_complete);
  REQUIRE(policy.scans.size() == 1);
  CHECK(policy.scans.front().source ==
        (remote ? byte_source_class::sirius_owned_s3 : byte_source_class::local_file));
  CHECK(policy.cpu_replay_permitted() == !remote);
  if (remote) {
    CHECK(policy.scans.front().reason == "S3 CPU fallback is not supported");
    CHECK_THROWS_AS(require_cpu_replay(policy, "", "forced GPU failure"), std::runtime_error);
  } else {
    CHECK(policy.scans.front().reason.empty());
    CHECK_NOTHROW(require_cpu_replay(policy, "", "forced GPU failure"));
  }
}

TEST_CASE("Source policy permits complete empty local and native plans",
          "[transparent][policy][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  auto local  = file_scan("unregistered_local", "local.parquet");
  auto policy = derive_plan_source_policy(*local, *con.context);
  REQUIRE(policy.discovery_complete);
  REQUIRE(policy.cpu_replay_permitted());
  REQUIRE(policy.scans.at(0).source == byte_source_class::local_file);
  duckdb::LogicalDummyScan empty(duckdb::TableIndex(0));
  REQUIRE(derive_plan_source_policy(empty, *con.context).cpu_replay_permitted());
  REQUIRE_FALSE(con.Query("CREATE TEMP TABLE policy_native(id INTEGER)")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto native        = con.ExtractPlan("SELECT * FROM policy_native");
  auto native_policy = derive_plan_source_policy(*native, *con.context);
  REQUIRE(native_policy.discovery_complete);
  REQUIRE(native_policy.cpu_replay_permitted());
  REQUIRE(native_policy.scans.at(0).source == byte_source_class::duckdb_native);
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Source policy forbids S3 from unregistered MultiFile sources",
          "[transparent][policy][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con    = sirius::test::g_shared_env->make_connection();
  auto s3     = file_scan("unregistered_s3", "s3://bucket/data.parquet");
  auto policy = derive_plan_source_policy(*s3, *con.context);
  REQUIRE(policy.discovery_complete);
  REQUIRE_FALSE(policy.cpu_replay_permitted());
  REQUIRE(policy.scans.at(0).source == byte_source_class::sirius_owned_s3);
  REQUIRE(policy.reason().find("unregistered_s3") != std::string::npos);
}

TEST_CASE("Source policy preserves S3 veto beside local and unclassified nodes",
          "[transparent][policy][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  duckdb::LogicalDummyScan root(duckdb::TableIndex(0));
  root.children.push_back(file_scan("local", "local.parquet"));
  auto unknown = duckdb::make_uniq<duckdb::LogicalGet>(
    duckdb::TableIndex(2),
    duckdb::BoundTableFunction(duckdb::TableFunction("opaque_source", {}, nullptr)),
    nullptr,
    duckdb::vector<duckdb::LogicalType>{},
    duckdb::vector<duckdb::Identifier>{});
  auto alone = derive_plan_source_policy(*unknown, *con.context);
  REQUIRE(alone.discovery_complete);
  REQUIRE(alone.cpu_replay_permitted());
  REQUIRE(alone.scans.at(0).source == byte_source_class::unclassified);
  root.children.push_back(std::move(unknown));
  root.children.push_back(file_scan("remote", "S3://bucket/data.parquet"));
  auto policy = derive_plan_source_policy(root, *con.context);
  REQUIRE(policy.discovery_complete);
  REQUIRE_FALSE(policy.cpu_replay_permitted());
  REQUIRE(policy.reason().find("remote") != std::string::npos);
}

TEST_CASE("Source policy treats failed node extraction as incomplete",
          "[transparent][policy][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con          = sirius::test::g_shared_env->make_connection();
  auto node         = file_scan("broken", "local.parquet");
  auto& bind        = node->bind_data->Cast<duckdb::MultiFileBindData>();
  bool non_standard = false;
  SECTION("missing list") { bind.file_list.reset(); }
  SECTION("throwing list") { bind.file_list = duckdb::make_shared_ptr<throwing_list>(); }
  SECTION("non-standard exception")
  {
    non_standard   = true;
    bind.file_list = duckdb::make_shared_ptr<throwing_list>(true);
  }
  auto policy = derive_plan_source_policy(*node, *con.context);
  REQUIRE_FALSE(policy.discovery_complete);
  REQUIRE_FALSE(policy.cpu_replay_permitted());
  REQUIRE(policy.reason().find("incomplete") != std::string::npos);
  REQUIRE(policy.scans.size() == 1);
  CHECK(policy.scans.front().function_name == "broken");
  REQUIRE(policy.discovery_error);
  std::string discovery_message = !bind.file_list ? "Missing bound file list"
                                  : non_standard  ? "non-standard exception"
                                                  : "inventory extraction failed";
  REQUIRE_THROWS_AS(require_cpu_replay(policy, "", "GPU scan unsupported"), std::runtime_error);
  REQUIRE_THROWS_WITH(require_cpu_replay(policy, "", "GPU scan unsupported"),
                      "CPU fallback is not supported: source discovery failed: " +
                        discovery_message + ". Underlying GPU error: GPU scan unsupported");
}

TEST_CASE("Source policy does not wrap retained interrupts", "[transparent][policy]")
{
  plan_source_policy policy;
  policy.discovery_complete = false;
  policy.discovery_error    = std::make_exception_ptr(duckdb::InterruptException());
  REQUIRE_THROWS_AS(require_cpu_replay(policy, "", "GPU scan unsupported"),
                    duckdb::InterruptException);
}

TEST_CASE("Source policy preserves DuckDB error types and metadata", "[transparent][policy]")
{
  for (auto type : {duckdb::ExceptionType::CATALOG,
                    duckdb::ExceptionType::BINDER,
                    duckdb::ExceptionType::INVALID_INPUT,
                    duckdb::ExceptionType::INVALID,
                    duckdb::ExceptionType::OUT_OF_MEMORY,
                    duckdb::ExceptionType::INTERNAL,
                    duckdb::ExceptionType::FATAL}) {
    CAPTURE(type);
    plan_source_policy policy;
    policy.discovery_complete = false;
    policy.discovery_error    = std::make_exception_ptr(
      duckdb::Exception({{"position", "7"}}, type, "typed discovery failure"));
    duckdb::ErrorData error;
    try {
      require_cpu_replay(policy, "", "GPU scan unsupported");
    } catch (std::exception const& ex) {
      error = duckdb::ErrorData(ex);
    }
    REQUIRE(error.HasError());
    if (type == duckdb::ExceptionType::INTERNAL || type == duckdb::ExceptionType::FATAL) {
      CHECK(error.Type() == duckdb::ExceptionType::EXECUTOR);
    } else {
      CHECK(error.Type() == type);
      CHECK(error.ExtraInfo().at("position") == "7");
    }
    CHECK(error.RawMessage() ==
          "CPU fallback is not supported: source discovery failed: "
          "typed discovery failure. Underlying GPU error: GPU scan unsupported");
  }
}

TEST_CASE("Source policy visits physical GetChildren and forbids a failed walk",
          "[transparent][policy][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  duckdb::PhysicalPlan plan(duckdb::Allocator::Get(*con.context));
  auto logical = file_scan("hidden_remote", "s3://bucket/data.parquet");
  auto& leaf   = plan.Make<duckdb::PhysicalTableScan>(duckdb::vector<duckdb::LogicalType>{},
                                                    logical->function,
                                                    std::move(logical->bind_data),
                                                    duckdb::vector<duckdb::LogicalType>{},
                                                    duckdb::vector<duckdb::ColumnIndex>{},
                                                    duckdb::vector<duckdb::idx_t>{},
                                                    duckdb::vector<std::string>{},
                                                    nullptr,
                                                    0,
                                                    duckdb::ExtraOperatorInfo{},
                                                    duckdb::vector<duckdb::Value>{},
                                                    duckdb::virtual_column_map_t{});
  external_child_operator root(plan, &leaf, false);
  REQUIRE(root.children.empty());
  auto policy = derive_plan_source_policy(root, *con.context);
  REQUIRE(policy.discovery_complete);
  REQUIRE_FALSE(policy.cpu_replay_permitted());
  REQUIRE(policy.reason().find("hidden_remote") != std::string::npos);
  root.fail = true;
  policy    = derive_plan_source_policy(root, *con.context);
  REQUIRE_FALSE(policy.discovery_complete);
  REQUIRE_FALSE(policy.cpu_replay_permitted());
}

TEST_CASE("Source policy forbids verified stream and Sirius S3 sources",
          "[transparent][policy][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  for (std::string name : {"sirius_stream_source", "sirius_read_parquet", "sirius_generate"}) {
    auto& entry = duckdb::Catalog::GetSystemCatalog(*con.context)
                    .GetEntry<duckdb::TableFunctionCatalogEntry>(
                      *con.context, DEFAULT_SCHEMA, duckdb::Identifier(name));
    duckdb::unique_ptr<duckdb::FunctionData> bind;
    if (name == "sirius_stream_source") {
      bind = duckdb::make_uniq<sirius::exec::stream_source_bind_data>(42);
    } else if (name == "sirius_generate") {
      bind = duckdb::make_uniq<sirius::op::scan::generator::GenerateFunctionData>();
    } else {
      bind = duckdb::make_uniq<duckdb::SiriusReadParquetBindData>("s3://bucket/data.parquet", 1);
    }
    duckdb::LogicalGet node(duckdb::TableIndex(1),
                            duckdb::BoundTableFunction(entry.functions.GetFunctionByOffset(0)),
                            std::move(bind),
                            {},
                            {});
    auto policy = derive_plan_source_policy(node, *con.context);
    REQUIRE(policy.discovery_complete);
    REQUIRE_FALSE(policy.cpu_replay_permitted());
    if (name == "sirius_stream_source") {
      REQUIRE(policy.scans.at(0).source == byte_source_class::stream);
      REQUIRE(policy.reason().find("stream source has no CPU body") != std::string::npos);
    } else if (name == "sirius_generate") {
      // The generator shares the stream byte class, but its veto names it.
      REQUIRE(policy.scans.at(0).source == byte_source_class::stream);
      REQUIRE(policy.reason() == "sirius_generate: generator source has no CPU body");
    } else {
      REQUIRE(policy.scans.at(0).source == byte_source_class::sirius_owned_s3);
    }
  }
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Source policy marks a plan that holds a discard COPY",
          "[transparent][policy][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto const policy_of = [&](std::string const& sql) {
    auto plan = con.ExtractPlan(sql);
    REQUIRE(plan);
    return derive_plan_source_policy(*plan, *con.context);
  };
  auto const copy = std::string{"COPY (SELECT 42 AS i) TO '/dev/null' (FORMAT sirius_discard)"};

  auto const top_level = policy_of(copy);
  CHECK(top_level.discards_rows);
  // The source vetoes are untouched: a discard COPY the GPU never ran stays on DuckDB.
  CHECK(top_level.cpu_replay_permitted());
  REQUIRE_NOTHROW(require_cpu_replay(top_level, "", "boom"));
  REQUIRE_THROWS_WITH(
    require_non_discard_cpu_replay(top_level, "boom"),
    Catch::Matchers::ContainsSubstring("Sirius discard COPY failed (CPU replay disabled): boom"));

  // Inside a WITH clause the statement is a SELECT; the plan still holds the COPY.
  CHECK(policy_of("WITH copied AS (" + copy + ") SELECT * FROM copied").discards_rows);

  auto const plain = policy_of("SELECT 42 AS i");
  CHECK_FALSE(plain.discards_rows);
  REQUIRE_NOTHROW(require_non_discard_cpu_replay(plain, "boom"));
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Source policy preserves S3 error text and stream reason", "[transparent][policy]")
{
  read_view_comparison mismatch;
  mismatch.correspondence     = "none";
  mismatch.reason             = "no_correspondence";
  auto const mismatch_message = describe_read_view_mismatch(mismatch);

  plan_source_policy policy;
  policy.scans.push_back({"remote", byte_source_class::sirius_owned_s3, false, "S3"});
  REQUIRE_THROWS_WITH(
    require_cpu_replay(policy, "", "boom"),
    "S3 CPU fallback is not supported: this query reads s3:// data, GPU execution failed, and "
    "Sirius has no CPU fallback for S3 data sources. Underlying GPU error: boom");
  policy.scans = {
    {"sirius_stream_source", byte_source_class::stream, false, "stream source has no CPU body"}};
  REQUIRE_THROWS_WITH(
    require_cpu_replay(policy, "", mismatch_message),
    "CPU fallback is not supported: sirius_stream_source: stream source has no CPU body. "
    "Underlying GPU error: read-view mismatch: reason=no_correspondence, correspondence=none, "
    "original_count=0, candidate_count=0, different_total=0, different_original=0, "
    "different_candidate=0, "
    "original_hash=none, candidate_hash=none, original_depth=none, candidate_depth=none, "
    "only_original=[], only_candidate=[]");
  policy.scans.clear();
  policy.discovery_complete = false;
  REQUIRE_THROWS_WITH(
    require_cpu_replay(policy, "", "boom"),
    "CPU fallback is not supported: source discovery incomplete. Underlying GPU error: boom");
}

TEST_CASE("Source policy retains known S3 evidence after a sibling extraction failure",
          "[transparent][policy][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  duckdb::LogicalDummyScan root(duckdb::TableIndex(0));
  auto broken = file_scan("broken", "local.parquet");
  SECTION("missing list")
  {
    broken->bind_data->Cast<duckdb::MultiFileBindData>().file_list.reset();
  }
  SECTION("non-standard exception")
  {
    broken->bind_data->Cast<duckdb::MultiFileBindData>().file_list =
      duckdb::make_shared_ptr<throwing_list>(true);
  }
  root.children.push_back(std::move(broken));
  root.children.push_back(file_scan("remote_after_failure", "s3://bucket/data.parquet"));
  auto policy = derive_plan_source_policy(root, *con.context);
  REQUIRE_FALSE(policy.discovery_complete);
  REQUIRE_FALSE(policy.cpu_replay_permitted());
  REQUIRE(policy.reads_sirius_owned_s3());
  REQUIRE(policy.reason().find("remote_after_failure") != std::string::npos);
  REQUIRE(policy.discovery_error);
  REQUIRE_THROWS_WITH(require_cpu_replay(policy, "", "boom"),
                      Catch::Matchers::ContainsSubstring("S3 CPU fallback is not supported"));
  policy.scans = {{"stream", byte_source_class::stream, false, "stream source has no CPU body"}};
  REQUIRE_THROWS_WITH(require_cpu_replay(policy, "", "boom"),
                      Catch::Matchers::ContainsSubstring("stream source has no CPU body"));
}

// These cases exercise the explicit entry point. Its window-entry failure happens
// after bind-time source discovery and before any execution-time plan extraction.
TEST_CASE("Explicit replay rejects bind-time source discovery failure before window entry",
          "[integration][policy][explicit_replay]")
{
  if (sirius::test::run_isolated()) return;
  sirius::test::GpuExecutionFixture fixture;
  auto& con = *fixture.con;
  fixture.run_ok("SET gpu_execution = false");
  fixture.run_ok("SET enable_duckdb_fallback = true");

  duckdb::ExtensionLoader loader(*con.context->db, "replay_policy_test");
  loader.RegisterFunction(duckdb::TableFunction(
    "unreadable_policy_source",
    {},
    [](duckdb::ClientContext&, duckdb::TableFunctionInput&, duckdb::DataChunk&) {
      throw std::runtime_error("unexpected CPU source execution");
    },
    [](duckdb::ClientContext&,
       duckdb::TableFunctionBindInput&,
       duckdb::vector<duckdb::LogicalType>& types,
       duckdb::vector<duckdb::Identifier>& names) -> duckdb::unique_ptr<duckdb::FunctionData> {
      types           = {duckdb::LogicalType::INTEGER};
      names           = {"id"};
      auto bind       = duckdb::make_uniq<duckdb::MultiFileBindData>();
      bind->types     = types;
      bind->names     = names;
      bind->file_list = duckdb::make_shared_ptr<throwing_list>();
      return std::move(bind);
    }));
  auto context = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  unsigned replays                     = 0;
  context->cpu_replay_hook_for_testing = [&] { ++replays; };
  struct reset_hook {
    duckdb::SiriusContext& context;
    ~reset_hook() { context.cpu_replay_hook_for_testing = {}; }
  } reset{*context};
  fixture.run_ok("SET sirius_test_sync_cpu_replay = true");
  fixture.run_ok("SET sirius_test_mark_runtime_unavailable_before_window = true");

  auto prepared =
    con.Prepare("SELECT * FROM gpu_execution('SELECT * FROM unreadable_policy_source()')");
  REQUIRE(prepared);
  INFO((prepared->HasError() ? prepared->GetError() : ""));
  REQUIRE_FALSE(prepared->HasError());
  REQUIRE(context->get_runtime_health() != duckdb::SiriusContext::runtime_health::UNAVAILABLE);
  auto result = prepared->Execute();
  REQUIRE(result);
  REQUIRE(result->HasError());
  INFO((result->HasError() ? result->GetError() : ""));
  CHECK(result->GetError().find("inventory extraction failed") != std::string::npos);
  CHECK(result->GetError().find("unexpected CPU source execution") == std::string::npos);
  CHECK(replays == 0);
  CHECK(context->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE);
  CHECK_FALSE(context->get_scan_manager().holds_any_checkpoint_key());

  // Disabling fallback must keep the execution error ahead of the source veto.
  fixture.run_ok("SET enable_duckdb_fallback = false");
  result = con.Query("SELECT * FROM gpu_execution('SELECT * FROM unreadable_policy_source()')");
  REQUIRE(result->HasError());
  CHECK(result->GetError().find("SiriusExecuteQuery error:") != std::string::npos);
  CHECK(result->GetError().find("source discovery incomplete") == std::string::npos);
  CHECK(replays == 0);
}

TEST_CASE("Explicit replay permits local Parquet after refused window entry",
          "[integration][policy][explicit_replay]")
{
  if (sirius::test::run_isolated()) return;
  sirius::test::GpuExecutionFixture fixture;
  auto& con = *fixture.con;
  fixture.run_ok("SET gpu_execution = false");
  fixture.run_ok("SET enable_duckdb_fallback = true");
  auto path = std::filesystem::path(fixture.temp_db_path + ".parquet");
  struct remove_file {
    std::filesystem::path path;
    ~remove_file()
    {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  } cleanup{path};
  fixture.run_ok("COPY (SELECT 42::INTEGER AS id) TO '" + path.string() + "' (FORMAT PARQUET)");
  auto context = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  unsigned replays                     = 0;
  context->cpu_replay_hook_for_testing = [&] { ++replays; };
  struct reset_hook {
    duckdb::SiriusContext& context;
    ~reset_hook() { context.cpu_replay_hook_for_testing = {}; }
  } reset{*context};
  fixture.run_ok("SET sirius_test_sync_cpu_replay = true");
  fixture.run_ok("SET sirius_test_mark_runtime_unavailable_before_window = true");
  auto prepared = con.Prepare("SELECT * FROM gpu_execution('SELECT id FROM read_parquet(''" +
                              path.string() + "'')')");
  REQUIRE(prepared);
  INFO((prepared->HasError() ? prepared->GetError() : ""));
  REQUIRE_FALSE(prepared->HasError());
  REQUIRE(context->get_runtime_health() != duckdb::SiriusContext::runtime_health::UNAVAILABLE);
  auto result = prepared->Execute();
  REQUIRE(result);
  INFO((result->HasError() ? result->GetError() : ""));
  REQUIRE_FALSE(result->HasError());
  auto chunk = result->Fetch();
  REQUIRE(chunk);
  REQUIRE(chunk->size() == 1);
  CHECK(chunk->GetValue(0, 0).GetValue<int32_t>() == 42);
  auto end = result->Fetch();
  CHECK((!end || end->size() == 0));
  CHECK(replays == 1);
  CHECK(context->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE);
  CHECK_FALSE(context->get_scan_manager().holds_any_checkpoint_key());
}

namespace {
unsigned replay_source_executions = 0;
unsigned replay_source_binds      = 0;
std::string replay_source_behavior;

struct replay_source_state : duckdb::GlobalTableFunctionState {
  bool emitted = false;
};

// This source exposes its bound inventory without opening a filesystem. It proves
// the plan-policy check itself rejects a changed source, independently of httpfs.
duckdb::TableFunction rebound_policy_source(std::string name)
{
  return duckdb::TableFunction(
    duckdb::Identifier(name),
    {duckdb::LogicalType::VARCHAR, duckdb::LogicalType::BOOLEAN},
    [](duckdb::ClientContext&, duckdb::TableFunctionInput& input, duckdb::DataChunk& output) {
      auto& state = input.global_state->Cast<replay_source_state>();
      if (state.emitted) return;
      state.emitted = true;
      ++replay_source_executions;
      if (replay_source_behavior == "empty") return;
      if (replay_source_behavior == "error") {
        throw duckdb::InvalidInputException("CPU replay source failed");
      }
      output.SetCardinality(1);
      output.SetValue(0, 0, duckdb::Value::INTEGER(42));
    },
    [](duckdb::ClientContext& context,
       duckdb::TableFunctionBindInput& input,
       duckdb::vector<duckdb::LogicalType>& types,
       duckdb::vector<duckdb::Identifier>& names) -> duckdb::unique_ptr<duckdb::FunctionData> {
      auto state = duckdb::get_sirius_connection_state(context);
      if (state && state->is_cpu_fallback_active()) {
        ++replay_source_binds;
        duckdb::Settings::Set<duckdb::EnableOptimizerSetting>(
          context, duckdb::SetScope::LOCAL, input.inputs[1]);
      }
      types             = {duckdb::LogicalType::INTEGER};
      names             = {"id"};
      auto bind         = duckdb::make_uniq<duckdb::MultiFileBindData>();
      bind->types       = types;
      bind->names       = names;
      auto const source = input.inputs[0].ToString();
      if (source == "incomplete") {
        bind->file_list = duckdb::make_shared_ptr<throwing_list>();
      } else {
        bind->file_list = duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(
          duckdb::vector<duckdb::OpenFileInfo>{duckdb::OpenFileInfo(
            source == "s3" ? "s3://bucket/rebound.parquet" : "local.parquet")});
      }
      return std::move(bind);
    },
    [](duckdb::ClientContext&,
       duckdb::TableFunctionInitInput&) -> duckdb::unique_ptr<duckdb::GlobalTableFunctionState> {
      return duckdb::make_uniq<replay_source_state>();
    });
}
}  // namespace

TEST_CASE("Explicit replay validates sources after a view is replaced",
          "[integration][policy][explicit_replay][rebound_replay]")
{
  if (sirius::test::run_isolated()) return;
  auto const source    = GENERATE("s3", "incomplete", "local", "empty", "error", "throw");
  auto const optimizer = GENERATE(true, false);
  auto const fallback  = GENERATE(true, false);
  CAPTURE(source, optimizer, fallback);
  sirius::test::GpuExecutionFixture fixture;
  auto& con = *fixture.con;
  fixture.run_ok("SET gpu_execution=false");
  fixture.run_ok(std::string("SET enable_duckdb_fallback=") + (fallback ? "true" : "false"));
  auto const function = "replay_source_" + fixture.attach_alias;
  auto const view     = fixture.attach_alias + ".main.replay_view";
  duckdb::ExtensionLoader loader(*con.context->db, "rebound_replay_test");
  loader.RegisterFunction(rebound_policy_source(function));
  fixture.run_ok("CREATE VIEW " + view + " AS SELECT * FROM " + function + "('local', true)");

  duckdb::Connection replace(*con.context->db);
  REQUIRE_FALSE(replace.Query("SET gpu_execution=false")->HasError());
  auto context = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  unsigned replays                     = 0;
  context->cpu_replay_hook_for_testing = [&] {
    ++replays;
    replay_source_behavior = source;
    if (std::string_view(source) == "throw") {
      context->cpu_replay_query_hook_for_testing = [] {
        throw std::runtime_error("direct CPU replay exception");
      };
    }
    auto changed =
      replace.Query("CREATE OR REPLACE VIEW " + view + " AS SELECT * FROM " + function + "('" +
                    source + "', " + (optimizer ? "true" : "false") + ")");
    INFO((changed->HasError() ? changed->GetError() : "view replaced"));
    REQUIRE_FALSE(changed->HasError());
  };
  struct reset_hook {
    duckdb::SiriusContext& context;
    ~reset_hook()
    {
      context.cpu_replay_hook_for_testing       = {};
      context.cpu_replay_query_hook_for_testing = {};
      replay_source_behavior.clear();
    }
  } reset{*context};
  fixture.run_ok("SET sirius_test_sync_cpu_replay=true");
  fixture.run_ok("SET sirius_test_mark_runtime_unavailable_before_window=true");
  auto prepared = con.Prepare("SELECT * FROM gpu_execution('SELECT id FROM " + view + "')");
  REQUIRE(prepared);
  INFO((prepared->HasError() ? prepared->GetError() : ""));
  REQUIRE_FALSE(prepared->HasError());
  replay_source_executions = 0;
  replay_source_binds      = 0;
  replay_source_behavior   = "local";
  auto before              = context->get_transparent_execution_stats();
  auto result              = prepared->Execute();
  REQUIRE(result);
  INFO((result->HasError() ? result->GetError() : "CPU source executed"));
  CHECK(replays == (fallback ? 1 : 0));
  CHECK(replay_source_binds == (fallback && std::string_view(source) != "throw" ? 1 : 0));
  CHECK_FALSE(context->get_scan_manager().holds_any_checkpoint_key());
  if (fallback && std::string_view(source) == "local") {
    REQUIRE_FALSE(result->HasError());
    auto chunk = result->Fetch();
    REQUIRE(chunk);
    REQUIRE(chunk->size() == 1);
    CHECK(chunk->GetValue(0, 0).GetValue<int32_t>() == 42);
    CHECK(replay_source_executions == 1);
    for (int attempt = 0; attempt < 2; ++attempt) {
      try {
        auto next = result->Fetch();
        CHECK((!next || next->size() == 0));
      } catch (std::exception const&) {
        // DuckDB may surface the exhausted result as an exception.
      }
      CHECK(replay_source_executions == 1);
      CHECK(replays == 1);
    }
  } else if (fallback && std::string_view(source) == "empty") {
    REQUIRE_FALSE(result->HasError());
    auto chunk = result->Fetch();
    CHECK((!chunk || chunk->size() == 0));
    CHECK(replay_source_executions == 1);
  } else {
    CHECK(replay_source_executions == (fallback && std::string_view(source) == "error"));
    REQUIRE(result->HasError());
    if (fallback && std::string_view(source) == "throw") {
      CHECK(result->GetError().find("direct CPU replay exception") != std::string::npos);
    } else if (fallback && std::string_view(source) == "error") {
      CHECK(result->GetError().find("CPU replay source failed") != std::string::npos);
    } else if (!(fallback && std::string_view(source) == "incomplete")) {
      CHECK(result->GetError().find("Sirius GPU runtime is unavailable") != std::string::npos);
    }
    if (fallback && std::string_view(source) != "error" && std::string_view(source) != "throw") {
      CHECK(result->GetError().find(std::string_view(source) == "s3"
                                      ? "S3 CPU fallback is not supported"
                                      : "inventory extraction failed") != std::string::npos);
    } else if (!fallback) {
      CHECK(result->GetError().find("SiriusExecuteQuery error:") != std::string::npos);
      CHECK(result->GetErrorType() == duckdb::ExceptionType::EXECUTOR);
    }
  }
  auto after = context->get_transparent_execution_stats();
  auto const admitted =
    fallback && std::string_view(source) != "s3" && std::string_view(source) != "incomplete";
  auto const policy_refused = fallback && !admitted;
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks + admitted);
  CHECK(after.late_failure_no_replay[static_cast<size_t>(
          sirius::transparent::late_failure_condition::policy_refused_in_replay)] ==
        before.late_failure_no_replay[static_cast<size_t>(
          sirius::transparent::late_failure_condition::policy_refused_in_replay)] +
          policy_refused);
  auto replay_count = [](auto const& stats) {
    return std::accumulate(stats.late_replays.begin(), stats.late_replays.end(), uint64_t{0});
  };
  CHECK(replay_count(after) == replay_count(before) + admitted);
}

namespace {
int precedence_bind_count = 0;
std::string precedence_replan_error;
bool precedence_non_standard = false;

duckdb::unique_ptr<duckdb::FunctionData> bind_precedence_source(
  duckdb::ClientContext&,
  duckdb::TableFunctionBindInput&,
  duckdb::vector<duckdb::LogicalType>& types,
  duckdb::vector<duckdb::Identifier>& names)
{
  if (++precedence_bind_count > 1) {
    if (precedence_replan_error == "unsupported")
      throw duckdb::NotImplementedException("source replan refused");
    if (precedence_replan_error == "unavailable")
      throw duckdb::SiriusRuntimeUnavailableException("source runtime unavailable");
    if (precedence_replan_error == "generic") throw std::runtime_error("source replan failed");
  }
  types           = {duckdb::LogicalType::INTEGER};
  names           = {"id"};
  auto bind       = duckdb::make_uniq<duckdb::MultiFileBindData>();
  bind->types     = types;
  bind->names     = names;
  bind->file_list = duckdb::make_shared_ptr<throwing_list>(precedence_non_standard);
  return std::move(bind);
}
}  // namespace

TEST_CASE("Transparent finalize preserves GPU errors before incomplete-source veto",
          "[integration][policy][transparent_precedence]")
{
  precedence_non_standard = GENERATE(false, true);
  CAPTURE(precedence_non_standard);
  auto const* source_name =
    precedence_non_standard ? "precedence_non_standard_source" : "precedence_source";
  sirius::test::GpuExecutionFixture fixture;
  auto& con = *fixture.con;
  duckdb::ExtensionLoader loader(*con.context->db, "precedence_test");
  loader.RegisterFunction(duckdb::TableFunction(
    source_name,
    {},
    [](duckdb::ClientContext&, duckdb::TableFunctionInput&, duckdb::DataChunk&) {
      FAIL("CPU source must not execute");
    },
    bind_precedence_source));
  fixture.run_ok("SET gpu_execution = true");
  auto context = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  for (std::string replan_error : {"unsupported", "unavailable", "generic", ""}) {
    for (bool fallback : {false, true}) {
      CAPTURE(replan_error, fallback);
      fixture.run_ok(std::string("SET enable_duckdb_fallback = ") + (fallback ? "true" : "false"));
      precedence_bind_count   = 0;
      precedence_replan_error = replan_error;
      auto before             = context->get_transparent_execution_stats();
      duckdb::unique_ptr<duckdb::QueryResult> result;
      REQUIRE_NOTHROW(result = con.Query("SELECT * FROM " + std::string(source_name) + "()"));
      REQUIRE(result);
      REQUIRE(result->HasError());
      INFO(result->GetError());
      CHECK(precedence_bind_count >= 2);
      if (fallback) {
        CHECK(result->GetError().find(precedence_non_standard
                                        ? "non-standard exception"
                                        : "inventory extraction failed") != std::string::npos);
        CHECK(result->GetError().find("Underlying GPU error:") != std::string::npos);
        if (replan_error == "unsupported")
          CHECK(result->GetError().find("source replan refused") != std::string::npos);
        if (replan_error == "unavailable")
          CHECK(result->GetError().find("source runtime unavailable") != std::string::npos);
        if (replan_error == "generic")
          CHECK(result->GetError().find("source replan failed") != std::string::npos);
      } else {
        CHECK(result->GetError().find("CPU fallback is not supported") == std::string::npos);
        if (replan_error == "unavailable") {
          CHECK(result->GetErrorType() == duckdb::ExceptionType::EXECUTOR);
          CHECK(result->GetError().find("source runtime unavailable") != std::string::npos);
          // DuckDB converts the bind callback's derived exception to ExecutorException.
          CHECK(result->GetError().find("GPU plan generation failed:") != std::string::npos);
        } else {
          CHECK(result->GetErrorType() == (replan_error == "generic"
                                             ? duckdb::ExceptionType::INVALID
                                             : duckdb::ExceptionType::NOT_IMPLEMENTED));
          CHECK(result->GetError().find("GPU plan generation failed:") != std::string::npos);
          if (replan_error == "unsupported")
            CHECK(result->GetError().find("source replan refused") != std::string::npos);
          if (replan_error == "generic")
            CHECK(result->GetError().find("source replan failed") != std::string::npos);
        }
      }
      auto after = context->get_transparent_execution_stats();
      CHECK(after.fallbacks == before.fallbacks);
      CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
      fixture.run_ok("SELECT 1");
    }
  }
}

TEST_CASE("Discovery errors respect transaction and database validity at the query boundary",
          "[integration][policy][discovery_transaction]")
{
  sirius::test::GpuExecutionFixture fixture;
  auto& con             = *fixture.con;
  auto const name       = "typed_discovery_" + fixture.attach_alias;
  precedence_bind_count = 0;
  duckdb::ExtensionLoader loader(*con.context->db, "typed_discovery_test");
  loader.RegisterFunction(duckdb::TableFunction(
    duckdb::Identifier(name),
    {duckdb::LogicalType::VARCHAR},
    [](duckdb::ClientContext&, duckdb::TableFunctionInput&, duckdb::DataChunk&) {
      FAIL("CPU source must not execute");
    },
    [](duckdb::ClientContext&,
       duckdb::TableFunctionBindInput& input,
       duckdb::vector<duckdb::LogicalType>& types,
       duckdb::vector<duckdb::Identifier>& names) -> duckdb::unique_ptr<duckdb::FunctionData> {
      if (++precedence_bind_count > 1)
        throw duckdb::NotImplementedException("source GPU replan refused");
      types       = {duckdb::LogicalType::INTEGER};
      names       = {"id"};
      auto bind   = duckdb::make_uniq<duckdb::MultiFileBindData>();
      bind->types = types;
      bind->names = names;
      auto kind   = input.inputs[0].GetValue<std::string>();
      std::exception_ptr error;
      if (kind == "internal") {
        error = std::make_exception_ptr(duckdb::InternalException("internal discovery failure"));
      } else if (kind == "fatal") {
        error = std::make_exception_ptr(duckdb::FatalException("fatal discovery failure"));
      } else {
        error =
          std::make_exception_ptr(duckdb::CatalogException("inventory catalog entry missing"));
      }
      bind->file_list = duckdb::make_shared_ptr<throwing_list>(error);
      return std::move(bind);
    }));
  fixture.run_ok("SET gpu_execution = false");
  fixture.run_ok("SET enable_duckdb_fallback = true");
  fixture.run_ok("CREATE TEMP TABLE discovery_transaction_rows(id INTEGER)");
  for (auto const* policy :
       {"SYNTACTIC_ERRORS_DO_NOT_INVALIDATE", "ALL_ERRORS_INVALIDATE_TRANSACTION"}) {
    CAPTURE(policy);
    fixture.run_ok(std::string("SET default_transaction_invalidation_policy = '") + policy + "'");
    fixture.run_ok("BEGIN");
    fixture.run_ok("INSERT INTO discovery_transaction_rows VALUES (42)");
    fixture.run_ok("SET gpu_execution = true");
    precedence_bind_count = 0;
    duckdb::unique_ptr<duckdb::QueryResult> result;
    REQUIRE_NOTHROW(result = con.Query("SELECT * FROM " + name + "('catalog')"));
    REQUIRE(result);
    REQUIRE(result->HasError());
    INFO(result->GetError());
    CHECK(precedence_bind_count >= 2);
    CHECK(result->GetErrorType() == duckdb::ExceptionType::CATALOG);
    CHECK(result->GetError().find("inventory catalog entry missing") != std::string::npos);
    CHECK(result->GetError().find("source GPU replan refused") != std::string::npos);
    auto next = con.Query("SELECT count(*) FROM discovery_transaction_rows");
    REQUIRE(next);
    if (std::string_view(policy) == "SYNTACTIC_ERRORS_DO_NOT_INVALIDATE") {
      REQUIRE_FALSE(next->HasError());
      CHECK(next->Collection().GetValue(0, 0).GetValue<int64_t>() == 1);
      fixture.run_ok("COMMIT");
    } else {
      CHECK(next->HasError());
      CHECK(next->GetErrorType() == duckdb::ExceptionType::TRANSACTION);
      fixture.run_ok("ROLLBACK");
    }
    fixture.run_ok("SET gpu_execution = false");
    auto persisted = con.Query("SELECT count(*) FROM discovery_transaction_rows");
    REQUIRE_FALSE(persisted->HasError());
    CHECK(persisted->Collection().GetValue(0, 0).GetValue<int64_t>() == 1);
  }
  fixture.run_ok("SET gpu_execution = true");
  for (std::string kind : {"internal", "fatal"}) {
    CAPTURE(kind);
    precedence_bind_count = 0;
    auto result           = con.Query("SELECT * FROM " + name + "('" + kind + "')");
    REQUIRE(result->HasError());
    INFO(result->GetError());
    CHECK(result->GetErrorType() == duckdb::ExceptionType::EXECUTOR);
    CHECK(result->GetError().find(kind + " discovery failure") != std::string::npos);
    CHECK(result->GetError().find("source GPU replan refused") != std::string::npos);
    fixture.run_ok("SELECT 1");
  }
}

TEST_CASE("Finalize preserves runtime-unavailable errors after S3 scan elimination",
          "[integration][policy][transparent_precedence][finalize_s3_unavailable]")
{
  if (sirius::test::run_isolated()) return;
  sirius::test::GpuExecutionFixture fixture;
  auto& con = *fixture.con;
  fixture.run_ok("SET gpu_execution = false");
  duckdb::ExtensionLoader loader(*con.context->db, "eliminated_s3_test");
  // Bind an S3 inventory without network I/O. The extra argument selects this test overload.
  loader.RegisterFunction(duckdb::TableFunction(
    "read_parquet",
    {duckdb::LogicalType::VARCHAR, duckdb::LogicalType::INTEGER},
    [](duckdb::ClientContext&, duckdb::TableFunctionInput&, duckdb::DataChunk&) {
      FAIL("The eliminated scan must not execute");
    },
    [](duckdb::ClientContext&,
       duckdb::TableFunctionBindInput& input,
       duckdb::vector<duckdb::LogicalType>& types,
       duckdb::vector<duckdb::Identifier>& names) -> duckdb::unique_ptr<duckdb::FunctionData> {
      types           = {duckdb::LogicalType::INTEGER};
      names           = {"id"};
      auto bind       = duckdb::make_uniq<duckdb::MultiFileBindData>();
      bind->types     = types;
      bind->names     = names;
      bind->file_list = duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(
        duckdb::vector<duckdb::OpenFileInfo>{duckdb::OpenFileInfo(input.inputs[0].ToString())});
      return std::move(bind);
    }));
  std::string const source = "SELECT * FROM read_parquet('s3://bucket/data.parquet', 0)";
  std::string const query  = source + " WHERE false";
  REQUIRE(sirius::references_sirius_owned_s3_parquet(query));
  fixture.run_ok("BEGIN");
  for (bool eliminate : {false, true}) {
    auto logical = con.ExtractPlan(eliminate ? query : source);
    duckdb::PhysicalPlanGenerator generator(*con.context);
    auto physical = generator.Plan(std::move(logical));
    auto policy   = derive_plan_source_policy(physical->Root(), *con.context);
    REQUIRE(policy.discovery_complete);
    CHECK(policy.reads_sirius_owned_s3() == !eliminate);
    CHECK(policy.scans.empty() == eliminate);
  }
  fixture.run_ok("ROLLBACK");

  fixture.run_ok("SET gpu_execution = true");
  fixture.run_ok("SET enable_duckdb_fallback = false");
  auto context = sirius::test::get_registered_sirius_context(con);
  REQUIRE(context);
  context->mark_runtime_unavailable();
  auto local_error = con.Query("SELECT 42");
  REQUIRE(local_error->HasError());
  REQUIRE(local_error->GetErrorType() == duckdb::ExceptionType::EXECUTOR);
  auto const expected_message = local_error->GetErrorObject().RawMessage();
  REQUIRE(expected_message.starts_with("Sirius GPU runtime is unavailable"));

  for (bool fallback : {false, true}) {
    CAPTURE(fallback);
    fixture.run_ok(std::string("SET enable_duckdb_fallback = ") + (fallback ? "true" : "false"));
    auto const before = context->get_transparent_execution_stats();
    auto result       = con.Query(query);
    REQUIRE(result->HasError());
    INFO(result->GetError());
    CHECK(result->GetErrorType() == duckdb::ExceptionType::EXECUTOR);
    CHECK(result->GetErrorObject().RawMessage() == expected_message);
    auto const after = context->get_transparent_execution_stats();
    CHECK(after.fallbacks == before.fallbacks);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    CHECK(after.successful_rebinds == before.successful_rebinds);
    CHECK_FALSE(context->get_scan_manager().holds_any_checkpoint_key());
  }

  auto const before = context->get_transparent_execution_stats();
  auto local_result = con.Query("SELECT 42");
  REQUIRE_FALSE(local_result->HasError());
  CHECK(local_result->Collection().GetValue(0, 0).GetValue<int32_t>() == 42);
  CHECK(context->get_transparent_execution_stats().fallbacks == before.fallbacks + 1);
}

TEST_CASE("Transparent stream planning preserves errors when fallback is disabled",
          "[integration][policy][transparent_precedence]")
{
  sirius::test::GpuExecutionFixture fixture;
  auto& con    = *fixture.con;
  auto catalog = sirius::exec::catalog_for(*con.context);
  fixture.run_ok("SET gpu_execution = true");
  for (bool fallback : {false, true}) {
    CAPTURE(fallback);
    fixture.run_ok(std::string("SET enable_duckdb_fallback = ") + (fallback ? "true" : "false"));
    catalog->declare(
      0,
      sirius::exec::stream_input_binding{
        {"id"},
        sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
        std::make_shared<cucascade::shared_data_repository>(),
        {0},
        nullptr});
    auto result = con.Query("SELECT row_number() OVER () FROM sirius_stream_source(0)");
    REQUIRE(result);
    REQUIRE(result->HasError());
    INFO(result->GetError());
    if (fallback) {
      CHECK(result->GetError().find("sirius_stream_source: stream source has no CPU body") !=
            std::string::npos);
    } else {
      CHECK(result->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
      CHECK(result->GetError().find("GPU plan generation failed:") != std::string::npos);
      CHECK(result->GetError().find("CPU fallback is not supported") == std::string::npos);
    }
  }
}

TEST_CASE("Transparent execution preserves GPU errors before non-S3 replay vetoes",
          "[integration][policy][transparent_precedence]")
{
  if (sirius::test::run_isolated()) return;
  sirius::test::GpuExecutionFixture fixture;
  auto& con = *fixture.con;
  fixture.run_ok("SET gpu_execution = false");
  auto context = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  bool unavailable = false;
  SECTION("ordinary execution failure") {}
  SECTION("runtime unavailable")
  {
    unavailable = true;
    context->mark_runtime_unavailable();
  }
  for (auto const source : {"stream", "incomplete", "catalog", "s3", "s3_text"}) {
    for (bool fallback : {false, true}) {
      CAPTURE(source, fallback, unavailable);
      fixture.run_ok(std::string("SET enable_duckdb_fallback = ") + (fallback ? "true" : "false"));
      plan_source_policy policy;
      std::string query;
      bool s3 = std::string_view(source).starts_with("s3");
      if (std::string_view(source) == "stream") {
        policy.scans.push_back({"sirius_stream_source",
                                byte_source_class::stream,
                                false,
                                "stream source has no CPU body"});
      } else if (std::string_view(source) == "incomplete") {
        policy.discovery_complete = false;
      } else if (std::string_view(source) == "catalog") {
        policy.discovery_complete = false;
        policy.discovery_error    = std::make_exception_ptr(
          duckdb::CatalogException("runtime inventory catalog entry missing"));
      } else if (std::string_view(source) == "s3") {
        policy.scans.push_back({"read_parquet", byte_source_class::sirius_owned_s3, false, "S3"});
      } else {
        // Fail parsing before any remote access; the SQL-text S3 veto must still win.
        query = "SELECT FROM read_parquet('s3://bucket/data.parquet')";
      }
      duckdb::PhysicalPlan plan(duckdb::Allocator::Get(*con.context));
      auto cpu = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
        duckdb::StatementType::SELECT_STATEMENT);
      // No GPU template: a deterministic execution error before materialization.
      // A non-null CPU stash keeps the test focused on the fallback switch.
      PhysicalSiriusExecution op(plan,
                                 nullptr,
                                 candidate_origin::copy,
                                 std::nullopt,
                                 {},
                                 query,
                                 {duckdb::LogicalType::INTEGER},
                                 {"id"},
                                 cpu,
                                 policy,
                                 0);
      duckdb::ThreadContext thread(*con.context);
      duckdb::ExecutionContext execution(*con.context, thread, nullptr);
      auto global = op.GetGlobalSourceState(*con.context);
      auto local  = op.GetLocalSourceState(execution, *global);
      duckdb::InterruptState interrupt;
      duckdb::OperatorSourceInput input{*global, *local, interrupt};
      duckdb::DataChunk output;
      duckdb::ErrorData error;
      try {
        op.GetDataInternal(execution, output, input);
      } catch (std::exception& e) {
        error = duckdb::ErrorData(e);
      }
      REQUIRE(error.HasError());
      INFO(error.RawMessage());
      if (unavailable && s3) {
        CHECK(error.Type() == duckdb::ExceptionType::EXECUTOR);
        CHECK(error.RawMessage().find("Sirius GPU runtime is unavailable") != std::string::npos);
        CHECK(error.RawMessage().find("CPU fallback is not supported") == std::string::npos);
      } else if (s3) {
        CHECK(error.RawMessage().find("S3 CPU fallback is not supported") != std::string::npos);
      } else if (!fallback) {
        CHECK(error.Type() == duckdb::ExceptionType::EXECUTOR);
        CHECK(error.RawMessage().starts_with("Sirius GPU execution failed: "));
        CHECK(error.RawMessage().find("CPU fallback is not supported") == std::string::npos);
        CHECK(error.RawMessage().find(unavailable ? "Sirius GPU runtime is unavailable"
                                                  : "missing the logical plan template") !=
              std::string::npos);
      } else if (std::string_view(source) == "catalog") {
        CHECK(error.Type() == duckdb::ExceptionType::CATALOG);
        CHECK(error.RawMessage().find("runtime inventory catalog entry missing") !=
              std::string::npos);
        CHECK(error.RawMessage().find("Underlying GPU error:") != std::string::npos);
      } else {
        CHECK(error.RawMessage().find("CPU fallback is not supported:") != std::string::npos);
        CHECK(error.RawMessage().find(std::string_view(source) == "stream"
                                        ? "stream source has no CPU body"
                                        : "source discovery incomplete") != std::string::npos);
      }
      CHECK_FALSE(context->get_scan_manager().holds_any_checkpoint_key());
    }
  }
}

#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_INFO
static void check_runtime_failure_fallback(std::string_view failure_point)
{
  if (sirius::test::run_isolated()) return;
  sirius::test::GpuExecutionFixture fixture;
  fixture.run_ok("SET gpu_execution = false");
  fixture.run_ok("CREATE TABLE health_race AS SELECT i FROM range(10) t(i)");
  fixture.run_ok("CHECKPOINT");
  fixture.run_ok("SET gpu_execution = true");
  fixture.run_ok("SET enable_duckdb_fallback = true");
  auto& con    = *fixture.con;
  auto runtime = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime);
  auto prepared = con.Prepare("SELECT sum(i) FROM health_race");
  REQUIRE_FALSE(prepared->HasError());

  // Exercise both sides of the health check: window begin is before it, while
  // QueryBegin is after it and before lifecycle registration.
  // Use the existing log-sink interface to force the race without a production test hook.
  struct failure_at_begin_sink final : sirius::log::sink {
    duckdb::SiriusContext& runtime;
    std::shared_ptr<sirius::log::sink> previous = sirius::log::get_sink();
    std::atomic<bool> injected{false};
    std::string_view failure_point;
    failure_at_begin_sink(duckdb::SiriusContext& runtime, std::string_view failure_point)
      : runtime(runtime), failure_point(failure_point)
    {
    }
    void set_level(sirius::log::level level) override { previous->set_level(level); }
    bool should_log(sirius::log::level) const override { return true; }
    bool flush() override { return previous->flush(); }
    void log(sirius::log::level level,
             std::source_location const& location,
             std::string_view message) override
    {
      if (message.starts_with(failure_point) && !injected.exchange(true)) {
        runtime.get_query_lifecycle_registry().report_failure(
          std::make_exception_ptr(cudf::cuda_error(
            "synthetic fatal failure during window admission", cudaErrorIllegalAddress)));
      }
      previous->log(level, location, message);
    }
  };
  auto sink = std::make_shared<failure_at_begin_sink>(*runtime, failure_point);
  struct restore_sink {
    std::shared_ptr<sirius::log::sink> previous;
    ~restore_sink() { sirius::log::set_sink(std::move(previous)); }
  } restore{sink->previous};
  sirius::log::set_sink(sink);
  auto before = runtime->get_transparent_execution_stats();
  auto result = prepared->Execute();
  REQUIRE(sink->injected.load());
  try {
    runtime->throw_runtime_unavailable();
  } catch (duckdb::SiriusRuntimeUnavailableException const& error) {
    CHECK(std::string(error.what()).find("cudaErrorIllegalAddress") != std::string::npos);
    CHECK(std::string(error.what()).find("synthetic fatal failure during window admission") !=
          std::string::npos);
  }
  REQUIRE(result);
  INFO((result->HasError() ? result->GetError() : ""));
  REQUIRE_FALSE(result->HasError());
  auto chunk = result->Fetch();
  REQUIRE(chunk);
  CHECK(chunk->GetValue(0, 0).GetValue<int64_t>() == 45);
  CHECK(runtime->get_transparent_execution_stats().runtime_fallbacks ==
        before.runtime_fallbacks + 1);
  CHECK_FALSE(runtime->is_query_lifecycle_active());
  CHECK(runtime->get_query_lifecycle_registry().size() == 0);
  CHECK_FALSE(runtime->get_scan_manager().holds_any_checkpoint_key());
}
TEST_CASE("Runtime failure after slot acquisition preserves CPU fallback",
          "[integration][policy][device_health]")
{
  check_runtime_failure_fallback("[window] begin ");
}

TEST_CASE("Runtime failure during lifecycle registration preserves CPU fallback",
          "[integration][policy][device_health]")
{
  check_runtime_failure_fallback("QueryBegin: transparent_execution");
}
#endif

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
     nullptr});
  auto copied =
    sirius::planner::copy_paimon_query(keyed_leaf, keyed_request, *con.context, *planner.binder);
  REQUIRE(copied);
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

TEST_CASE("Paimon shares effective space limits once and keeps physical group capacity",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace cucascade::memory;
  gpu_memory_space_config gpu;
  gpu.memory_capacity            = 12800;
  gpu.reservation_limit_fraction = 1;
  gpu.downgrade_trigger_fraction = 0.8;
  gpu.downgrade_stop_fraction    = 0.6;
  host_memory_space_config host;
  host.memory_capacity         = 8192;
  host.downgrade_stop_fraction = 0.5;
  std::vector<memory_space_config> spaces{gpu, host};
  sirius::scan_manager::preparation_config prep;
  prep.lookahead_batches          = 8;
  prep.max_inflight_metadata_jobs = 0;
  auto const block_for_node       = [](int) { return uint64_t{64}; };
  auto resolve                    = [&](int q, int workers, int pipeline = 16) {
    sirius::planner::paimon_host_snapshot const snap{host.numa_id, host.memory_capacity};
    return sirius::planner::resolve_paimon_resources(
      spaces, q, pipeline, workers, prep, 64, 0, block_for_node, snap);
  };
  auto limits = resolve(1, 18);
  CHECK(limits.window == 8);
  prep.lookahead_batches = 32;
  CHECK(resolve(1, 18).window == 8);
  CHECK(resolve(1, 18, 5).window == 3);
  CHECK(resolve(1, 18, 1).window == 1);
  prep.lookahead_batches = 2;
  CHECK(resolve(1, 18).window == 2);
  prep.lookahead_batches = 8;
  CHECK(limits.execution_slots == 16);
  CHECK(limits.stop == 7680);
  CHECK(limits.trigger == 10240);
  gpu.device_id        = 1;
  gpu.memory_capacity  = 2560;
  host.numa_id         = 1;
  host.memory_capacity = 4100;
  spaces.emplace_back(gpu);
  spaces.emplace_back(host);
  prep.max_inflight_metadata_jobs = 1;  // Global dispatcher limit, not a per-source window.
  limits                          = resolve(2, 3);
  CHECK(limits.window == 3);
  CHECK(limits.execution_slots == 32);
  CHECK(limits.hard == 2560);
  CHECK(limits.limit_share == 1280);
  CHECK(limits.stop == 768);
  CHECK(limits.trigger == 1024);
  CHECK(limits.host == 1024);
  CHECK_THROWS_AS(resolve(1, 3, 0), std::invalid_argument);
  CHECK_THROWS_AS(resolve(0, 3), std::invalid_argument);
  CHECK_THROWS_AS(resolve(1, 0), std::invalid_argument);
  CHECK_THROWS_AS(resolve(64, 3), std::invalid_argument);
  spaces = {gpu};
  CHECK_THROWS_AS(resolve(1, 3), std::invalid_argument);
  spaces = {host};
  CHECK_THROWS_AS(resolve(1, 3), std::invalid_argument);
}

TEST_CASE("Paimon dynamic HOST share credits existing spill headroom before dividing queries",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace cucascade::memory;
  gpu_memory_space_config gpu;
  gpu.memory_capacity = 8192;
  host_memory_space_config host;
  host.block_size                 = 64;
  host.memory_capacity            = 1024;
  host.reservation_limit_fraction = 1;
  host.downgrade_stop_fraction    = 0.75;
  host.downgrade_trigger_fraction = 0.875;
  auto const block_for_node       = [](int) { return uint64_t{64}; };
  auto resolve                    = [&](size_t workers, int queries) {
    std::vector<memory_space_config> spaces{gpu, gpu, host};
    sirius::scan_manager::preparation_config const prep{};
    sirius::planner::paimon_host_snapshot const snap{host.numa_id, host.memory_capacity};
    return sirius::planner::resolve_paimon_resources(
             spaces, queries, 4, 2, prep, 64, workers, block_for_node, snap)
      .host;
  };
  CHECK(resolve(0, 1) == 768);
  CHECK(resolve(1, 1) == 768);
  CHECK(resolve(2, 1) == 768);
  CHECK(resolve(3, 1) == 640);
  CHECK(resolve(3, 2) == 320);
  CHECK(resolve(3, 3) == 192);
  CHECK_THROWS_AS(resolve(8, 1), std::invalid_argument);
  CHECK_THROWS_AS(resolve(SIZE_MAX, 1), std::invalid_argument);
  constexpr uint64_t mib          = 1ULL << 20;
  host.block_size                 = mib - 1;
  host.memory_capacity            = 401 * mib - 1;
  host.downgrade_stop_fraction    = 1;
  host.downgrade_trigger_fraction = 1;
  std::vector<memory_space_config> spaces{gpu, host};
  auto actual = sirius::planner::resolve_paimon_resources(
    spaces, 1, 4, 2, {}, mib, 1, [](int) { return mib; }, {host.numa_id, host.memory_capacity});
  CHECK(actual.host == 399 * mib);
}

TEST_CASE("Paimon dynamic HOST admission leaves space for concurrent consumers",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  using namespace cucascade::memory;
  constexpr uint64_t mib = 1ULL << 20;
  constexpr auto pool    = 16 * mib;
  gpu_memory_space_config gpu;
  gpu.memory_capacity = 12800 * mib;
  host_memory_space_config host;
  host.numa_id                    = 0;
  host.reservation_limit_fraction = 1;
  host.downgrade_stop_fraction    = 0.8;
  host.downgrade_trigger_fraction = 0.9;
  sirius::scan_manager::preparation_config prep;
  prep.lookahead_batches = 8;
  auto resolve           = [&](size_t q, uint64_t used) {
    std::vector<memory_space_config> spaces{gpu, host};
    return resolve_paimon_resources(
      spaces, q, 16, 18, prep, mib, 1, [](int) { return mib; }, {0, host.memory_capacity - used});
  };
  for (auto capacity : {3072 * mib, 5120 * mib}) {
    host.memory_capacity = capacity;
    auto r               = resolve(1, 0);
    auto h               = (capacity * 4 / 5) / mib * mib;
    CHECK(r.host == h);
    auto request = r.host_request(1, 0, 24, pool, 80 * mib);
    CHECK(request == pool + (h - pool) / 41 * 24);
    auto rounded = (request + mib - 1) / mib * mib;
    CHECK(rounded < h);
    if (capacity == 5120 * mib) CHECK(capacity - rounded >= 2048 * mib);
    CHECK(request - pool > 102 * mib);
    CHECK(r.host_request(1, 0, 1, pool, 80 * mib) == pool + (h - pool) / 18);
    CHECK(r.host_request(2, 1, 1, pool, 80 * mib) == 2 * pool + (h - 2 * pool) / 42 * 25);
    CHECK(r.host_request(1, 1, 1, pool, 80 * mib) > pool + 80 * mib);
    // Changing GPU memory alone cannot change HOST admission.
    gpu.memory_capacity /= 2;
    CHECK(resolve(1, 0).host_request(1, 0, 24, pool, 80 * mib) == request);
    CHECK(resolve(2, h / 2).host == h / 2 / mib * mib);
    CHECK(resolve(2, h - 96 * mib).host == 96 * mib);
    CHECK_THROWS_AS(resolve(1, h).host, std::invalid_argument);
    r.host = pool + mib;
    CHECK_THROWS_AS(r.host_request(1, 0, 1, pool, 80 * mib), std::invalid_argument);
    r.host += mib;
    CHECK(r.host_request(1, 0, 24, pool, 80 * mib) == pool + mib);
    CHECK_THROWS_AS(r.host_request(1, 0, 0, pool, 80 * mib), std::invalid_argument);
    CHECK_THROWS_AS(r.host_request(SIZE_MAX, 0, 1, pool, 80 * mib), std::invalid_argument);
  }
}

TEST_CASE("Paimon dynamic admission rechecks overlapping plans and protects DISK writers",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  using namespace cucascade::memory;
  namespace sm           = sirius::scan_manager;
  constexpr uint64_t mib = 1ULL << 20;
  gpu_memory_space_config gpu;
  gpu.memory_capacity = 12800 * mib;
  host_memory_space_config host;
  host.numa_id                    = 0;
  host.memory_capacity            = 5120 * mib;
  host.reservation_limit_fraction = 1;
  host.downgrade_stop_fraction    = 0.8;
  host.downgrade_trigger_fraction = 0.9;
  std::vector<memory_space_config> spaces{gpu, host};
  sm::preparation_config prep;
  prep.lookahead_batches    = 8;
  auto const block_for_node = [mib](int) { return mib; };
  auto resolve              = [&](int q, int pipeline, int metadata, size_t workers) {
    return resolve_paimon_resources(
      spaces, q, pipeline, metadata, prep, mib, workers, block_for_node, {0, host.memory_capacity});
  };
  auto r       = resolve(1, 16, 18, 1);
  auto request = r.host_request(1, 0, 24, 16 * mib, 80 * mib);
  auto guard   = r.after_grant(0, request);
  auto grant   = (request + mib - 1) / mib * mib;
  REQUIRE(guard.minimum == host.memory_capacity - grant);
  CHECK_NOTHROW(guard.check(0, guard.minimum));
  CHECK_THROWS_AS(guard.check(0, guard.minimum - 1), sm::preparation_resource_error);
  CHECK_THROWS_AS(guard.check(1, host.memory_capacity), sm::preparation_resource_error);
  auto shared = resolve(2, 16, 18, 1);
  CHECK_NOTHROW(shared.after_grant(0, request / 2).check(0, host.memory_capacity - grant));
  sm::test::test_reservation_provider provider;
  provider.quantum     = mib;
  provider.grant_bytes = grant;
  bool rolled_back = false, bound = false;
  sm::preparation_request plan{
    {{}, {request}, true},
    [&](sm::preparation_ledger&) { guard.check(0, host.memory_capacity - 2 * grant); },
    [&](auto) { bound = true; },
    [&]() noexcept { rolled_back = true; }};
  CHECK_THROWS_AS(sm::prepare_statement_resources(
                    provider, std::span{&plan, 1}, sm::memory_space_id{Tier::HOST, 0}),
                  sm::preparation_resource_error);
  CHECK(rolled_back);
  CHECK_FALSE(bound);
  CHECK(provider.outstanding() == 0);

  auto reserved = [&] { return resolve(1, 1, 1, 4).source_handles(206, 1, 1, 0, 0).reserved; };
  CHECK(reserved() == 2);
  spaces.emplace_back(disk_memory_space_config{});
  CHECK(reserved() == 18);
  host.numa_id = 1;
  spaces.emplace_back(host);
  CHECK(reserved() == 26);
}

TEST_CASE("Paimon dynamic FD shares retain spare opens beside DV indexes and merge groups",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  paimon_resources r{4096, 2400, 1001, 2000, 2400, 16, 8, 1, 18, 64, 0, 0};
  for (uint64_t limit : {256, 512, 1024}) {
    auto free = limit - 48;
    auto fd   = r.source_handles(free, 2, 2, 2, 0);
    CHECK(fd.reserved == 34);
    CHECK(fd.query_limit == (free - 34) / 2);
    CHECK(fd.independent.live_groups > 0);
    CHECK(fd.independent.handles >= 2);
    CHECK(2 * (2 * fd.independent.live_groups * (1 + fd.independent.handles)) + fd.reserved <=
          free);
    CHECK(r.source_handles(free - 1, 2, 2, 2, 0).query_limit <= fd.query_limit);
  }
  auto tight = r.source_handles(32, 1, 1, 0, 0);
  CHECK(tight.reserved == 30);
  CHECK(tight.independent.live_groups == 1);
  CHECK(tight.independent.handles == 2);
  CHECK(r.source_handles(131, 1, 1, 0, 0).independent.handles == 4);
  CHECK_THROWS_AS(r.source_handles(6, 1, 2, 2, 0), std::invalid_argument);
  auto dv = r.source_handles(7, 1, 2, 2, 0);
  CHECK(dv.reserved == 1);
  CHECK(dv.independent.handles == 2);
  auto shared = r.source_handles(84, 1, 2, 0, 1);
  CHECK(shared.reserved == 34);
  CHECK(shared.independent.live_groups == 12);
  CHECK(shared.merge.handles == 25);
  auto mixed = r.source_handles(19, 1, 2, 0, 1);
  CHECK(mixed.merge.for_merge(8).live_groups == 1);
  CHECK(mixed.merge.handles == 16);
  CHECK(mixed.independent.handles == 2);
  CHECK(r.source_handles(18, 1, 2, 0, 1).merge.handles == 15);
  CHECK_THROWS_AS(r.source_handles(8, 2, 2, 0, 0), std::invalid_argument);
  CHECK_THROWS_AS(r.source_handles(4096, SIZE_MAX, 2, 0, 0), std::invalid_argument);
  r.window = SIZE_MAX;
  CHECK(r.source_handles(4096, 1, 2, 0, 0).independent.live_groups == (4096 - 34) / 2 / 2);
}

#if defined(SIRIUS_PAIMON_NATIVE_SCAN) && defined(SIRIUS_PAIMON_MOR)
TEST_CASE("Paimon MERGE admits whole splits by file demand and validates their runs",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  using namespace sirius::op::scan::paimon_parquet;
  // Cross the former eight-file cutoff with one run and with one run per file.
  constexpr size_t count  = 50;
  constexpr size_t bytes  = 50 * 1024;
  auto split              = std::make_shared<append_split>();
  split->snapshot_id      = 1;
  split->schema_id        = 0;
  split->split_index      = 1;
  split->admission        = append_split::eligibility::merge;
  split->projection_count = 4;
  split->fields           = {{0, "k", 0, 0, false},
                             {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                             {2147483645, "_VALUE_KIND", 0, 0, false, true},
                             {1, "v", 0, 0, true},
                             {1073741823, "_KEY_k", 0, 0, false}};
  merge_layout layout;
  auto& runs = layout.groups.emplace_back().runs;
  runs.emplace_back();
  for (size_t i = 0; i < count; ++i) {
    auto path = "/data/" + std::to_string(i);
    auto key  = static_cast<int64_t>(i);
    layout.files.push_back({path, 1, key, key, bytes});
    split->files.push_back({path, bytes, 1, 0});
    runs.front().push_back(i);
  }
  auto small         = std::make_shared<append_split>(*split);
  small->split_index = 0;
  small->files       = {{"/data/other", 1698, 1, 0}};
  sirius::op::scan::paimon_append_plan plan{};
  plan.raw_splits = {small, split};
  REQUIRE_NOTHROW(validate_input(plan.raw_splits));
  auto limits = merge_limits;
  paimon_resources resources{4096, 2400, 1001, 2000, 2400, 16, 8, 1, 18, 64, 0, 0};
  // Allow all other workers their opens, then divide the remainder equally.
  auto const enough = resources.execution_slots + resources.metadata_workers + 2 * count * 2;
  auto handles      = [&](size_t free) {
    auto fd = resources.source_handles(free, 1, 2, 0, 1);
    REQUIRE(fd.independent.handles >= 2);
    return fd.merge.handles;
  };
  CHECK_THROWS_AS(merge_width(plan, handles(enough - 1)), sirius::op::scan::paimon_planning_error);
  limits.files = merge_width(plan, handles(enough));
  REQUIRE(limits.files == count);
  // Both boundaries must be computed from the scan share, excluding
  // sibling scans, the second query and non-source descriptors.
  for (auto queries : {1U, 2U}) {
    for (auto scans : {1U, 2U}) {
      auto const free =
        resources.execution_slots + resources.metadata_workers + queries * scans * 4 * count;
      auto fd    = resources.source_handles(free, queries, scans, 0, scans);
      auto exact = fd.merge.for_merge(count);
      CHECK(exact.live_groups == 2);
      CHECK(exact.handles == 2 * count);
      CHECK(resources.source_handles(free - 1, queries, scans, 0, scans)
              .merge.for_merge(count)
              .live_groups == 1);
      CHECK_THROWS_AS(fd.merge.for_merge(0), std::invalid_argument);
      CHECK_THROWS_AS(fd.merge.for_merge(SIZE_MAX), std::invalid_argument);
    }
  }
  CHECK(whole_merge_group(split->files, layout, limits).files == count);
  runs.clear();
  for (size_t i = count; i > 0; --i)
    runs.push_back({i - 1});
  auto charge = whole_merge_group(split->files, layout, limits);
  REQUIRE(charge.files == count);
  limits.host_bytes  = charge.host_bytes;
  limits.grant_limit = charge.device_bytes;
  for (auto field : {&group_limits::host_bytes, &group_limits::grant_limit}) {
    --(limits.*field);
    CHECK_THROWS_AS(whole_merge_group(split->files, layout, limits), std::length_error);
    ++(limits.*field);
    CHECK(whole_merge_group(split->files, layout, limits).files == count);
  }
  runs.back() = runs.front();
  CHECK_THROWS_AS(whole_merge_group(split->files, layout, limits), std::invalid_argument);

  SECTION("Wide MOR splits and deterministic capacity bounds decline through prepare")
  {
    namespace sm = sirius::scan_manager;
    using sirius::op::scan::paimon_planning_error;
    using sirius::op::scan::paimon_refusal;
    using sirius::op::scan::paimon_split_decision;
    using kind = sirius::planner::paimon_sql_request::field::kind;

    sirius::test::scoped_temp_directory temp;
    auto const small_yaml = std::filesystem::path(temp.directory) / "small_host.yaml";
    {
      std::ofstream yaml(small_yaml);
      yaml << "sirius:\n"
              "  topology:\n"
              "    num_gpus: 1\n"
              "  space:\n"
              "    gpu:\n"
              "      - device_id: 0\n"
              "        memory_capacity: 536870912\n"
              "        reservation_limit_fraction: 1.0\n"
              "    host:\n"
              "      - numa_id: 0\n"
              "        memory_capacity: 536870912\n"
              "        reservation_limit_fraction: 1.0\n"
              "        downgrade_stop_fraction: 0.75\n"
              "        downgrade_trigger_fraction: 0.85\n"
              "        block_size: 1048576\n"
              "        pool_size: 512\n"
              "        initial_number_pools: 1\n"
              "  executor:\n"
              "    pipeline:\n"
              "      num_threads: 4\n"
              "    task_creator:\n"
              "      num_threads: 2\n"
              "    downgrade:\n"
              "      num_threads: 1\n"
              "      monitor_period: 10ms\n";
      REQUIRE(yaml.good());
    }
    sirius::util::env_guard const small_cfg("SIRIUS_TEST_INTEGRATION_CONFIG", small_yaml.string());
    auto const trace_file = (std::filesystem::path(temp.directory) / "mor_prepare.trace").string();
    sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace_file);
    sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
    sirius::test::GpuExecutionFixture fixture;
    REQUIRE(fixture.db);
    auto& con = *fixture.con;
    fixture.run_ok("SET enable_paimon_gpu=true");
    auto ctx = sirius::test::get_registered_sirius_context(con);
    REQUIRE(ctx);
    auto hosts =
      ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    REQUIRE_FALSE(hosts.empty());
    auto const* host_space = hosts.front();
    auto const host_before = host_space->get_available_memory();

    auto planned         = std::make_shared<sirius::op::scan::paimon_append_plan>(plan);
    planned->admission   = paimon_split_decision::merge;
    planned->snapshot_id = 1;
    planned->schema_id   = 0;
    planned->fields      = {{0, "k", "BIGINT", false}, {1, "v", "BIGINT", true}};
    planned->splits      = {{0, small->files, planned->admission, 0},
                            {0, split->files, planned->admission, 1}};

    sirius::planner::paimon_binding mor_binding{
      "/warehouse/mor",
      "main",
      R"({"version":3,"id":0,"highestFieldId":1,"partitionKeys":[],"primaryKeys":["k"],)"
      R"("fields":[{"id":0,"name":"k","type":"BIGINT NOT NULL"},)"
      R"({"id":1,"name":"v","type":"BIGINT"}],)"
      R"("options":{"file.format":"parquet","manifest.format":"avro",)"
      R"("bucket":"1","merge-engine":"deduplicate"}})",
      0,
      1,
      {}};

    con.BeginTransaction();
    duckdb::Planner sql_planner(*con.context);
    auto state = duckdb::get_sirius_connection_state(*con.context);
    REQUIRE(state);

    auto make_candidate = [&] {
      duckdb::TableFunction fn(duckdb::Identifier("paimon_scan"), {}, nullptr);
      fn.projection_pushdown                           = true;
      duckdb::unique_ptr<duckdb::LogicalOperator> leaf = duckdb::make_uniq<duckdb::LogicalGet>(
        duckdb::TableIndex(4),
        duckdb::BoundTableFunction(fn),
        nullptr,
        duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT,
                                            duckdb::LogicalType::BIGINT},
        duckdb::vector<duckdb::Identifier>{"k", "v"});
      leaf->Cast<duckdb::LogicalGet>().SetColumnIds(
        {duckdb::ColumnIndex(0), duckdb::ColumnIndex(1)});
      leaf->ResolveOperatorTypes();
      state->QueryBegin(*con.context);
      state->check_bound_paimon(*leaf, *con.context);
      REQUIRE(state->paimon_request());
      state->paimon_request()->inputs = {
        {4,
         mor_binding,
         {{0, "k", false, kind::bigint}, {1, "v", true, kind::bigint}},
         {0, 1},
         nullptr}};
      return copy_paimon_query(leaf, *state->paimon_request(), *con.context, *sql_planner.binder);
    };

    // Transient HOST exhaustion raises a retryable preparation_resource_error,
    // whereas full configured capacity recovers immediately once released.
    {
      auto candidate = make_candidate();
      sm::host_reservation_provider host_provider(ctx->get_memory_manager());
      auto const drain_bytes = host_space->get_available_memory();
      REQUIRE(drain_bytes > 0);
      auto drained = host_provider.request(host_space->get_id(), drain_bytes);
      REQUIRE(drained.has_value());
      auto held_blocks = drained->handle->allocate_blocks(drain_bytes);
      REQUIRE(host_space->get_available_memory() == 0);
      bool saw_transient = false;
      try {
        admit_paimon_query(
          *candidate, 1, *con.context, true, std::make_shared<int>(1), std::make_shared<int>(1));
      } catch (sm::preparation_resource_error const& pressure) {
        saw_transient = !pressure.bound_exceeded;
      }
      CHECK(saw_transient);
      held_blocks = {};
      host_provider.release(std::move(*drained));
      CHECK_NOTHROW(admit_paimon_query(
        *candidate, 1, *con.context, true, std::make_shared<int>(1), std::make_shared<int>(1)));
    }
    CHECK(host_space->get_available_memory() == host_before);

    auto run_prepare = [&](testing::paimon_limit_hook limit_hook,
                           testing::paimon_make_scan_hook scan_hook = {}) {
      auto candidate = make_candidate();
      admit_paimon_query(
        *candidate, 1, *con.context, true, std::make_shared<int>(1), std::make_shared<int>(1));
      testing::scoped_paimon_prepare_hooks hooks(
        [planned](size_t) { return planned; }, std::move(limit_hook), std::move(scan_hook));
      sirius_physical_plan_generator generator(
        *con.context, scan_contract_provenance{std::nullopt, state->planning_generation()});
      (void)generator.create_plan(std::move(candidate));
    };

    // 1. Wide MOR split exceeding handle_share declines cleanly before execution.
    CHECK_THROWS_AS(run_prepare([&](size_t, uint64_t& share, uint64_t&) { share = 2 * count - 1; }),
                    paimon_read_plan_declined);
    CHECK_FALSE(std::filesystem::exists(trace_file));
    CHECK(host_space->get_available_memory() == host_before);

    // 2. Deterministic whole-split MOR capacity/run/resident rejections decline cleanly.
    auto const plenty = [&](size_t, uint64_t& share, uint64_t&) { share = 2 * count; };
    for (auto const* msg : {"Paimon MERGE split exceeds budget",
                            "Paimon MERGE workspace exceeds budget",
                            "Paimon file exceeds decode budget",
                            "Paimon merge run limit",
                            "Paimon merge row limit",
                            "Paimon MERGE needs 2048 device bytes, available 1024",
                            "Paimon group needs 2048 device bytes, available 1024"}) {
      CAPTURE(msg);
      CHECK_THROWS_AS(run_prepare(plenty, [msg](size_t) { throw std::length_error(msg); }),
                      paimon_read_plan_declined);
      CHECK_FALSE(std::filesystem::exists(trace_file));
      CHECK(host_space->get_available_memory() == host_before);
    }
    for (auto const* msg : {"Paimon layout peak exceeds host grant",
                            "Paimon unit exceeds scan limit",
                            "Cannot protect Paimon scan progress: required_host_bytes=8",
                            "Paimon floors exceed query limit"}) {
      CAPTURE(msg);
      CHECK_THROWS_AS(
        run_prepare(plenty,
                    [msg](size_t) { throw paimon_planning_error(paimon_refusal::limit, msg); }),
        paimon_read_plan_declined);
      CHECK_FALSE(std::filesystem::exists(trace_file));
      CHECK(host_space->get_available_memory() == host_before);
    }

    // 3. Internal layout/grant/budget invariant violations are never swallowed as declines.
    for (auto const* invariant : {"Paimon layout exceeded its bound",
                                  "Paimon layout allocation exceeds grant",
                                  "Paimon layout count overflow",
                                  "Paimon layout bound overflow",
                                  "Paimon layout budget denied",
                                  "Invalid Paimon group grant"}) {
      CAPTURE(invariant);
      CHECK_THROWS_AS(
        run_prepare(plenty, [invariant](size_t) { throw std::length_error(invariant); }),
        std::length_error);
      CHECK_FALSE(std::filesystem::exists(trace_file));
      CHECK(host_space->get_available_memory() == host_before);
    }
    for (auto const* invariant :
         {"Zero Paimon live group limit", "DV capacity exceeds Paimon pool"}) {
      CAPTURE(invariant);
      CHECK_THROWS_AS(run_prepare(plenty,
                                  [invariant](size_t) {
                                    throw paimon_planning_error(paimon_refusal::limit, invariant);
                                  }),
                      paimon_planning_error);
      CHECK_FALSE(std::filesystem::exists(trace_file));
      CHECK(host_space->get_available_memory() == host_before);
    }
    con.Rollback();
  }
}

TEST_CASE("Paimon MERGE handle shares cover running and retiring groups",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  using namespace sirius::op::scan;
  namespace sm = sirius::scan_manager;
  sm::test::test_reservation_provider provider;
  sm::preparation_ledger ledger(provider);
  std::vector<sm::scan_envelope> scans{{{}, {64}, true}, {{}, {0}, true}};
  REQUIRE(ledger.admit(scans, sm::memory_space_id{cucascade::memory::Tier::HOST, 0}).deferred);
  paimon_resources r{4096, 2400, 1001, 2000, 2400, 16, 8, 1, 18, 64, 0, 0};
  constexpr size_t width = 50;
  auto fd =
    r.source_handles(r.execution_slots + r.metadata_workers + 2 * 2 * 2 * width, 1, 2, 0, 2).merge;
  auto narrowed = fd.for_merge(width);
  REQUIRE(narrowed.live_groups == 2);
  paimon_query_budget b(
    64, {64, 48, 64, UINT64_MAX, 64}, {{1, 50, 50, fd.live_groups}, {1, 50, 50, fd.live_groups}});
  b.prepare(ledger);
  auto pool     = b.reserve_pool(0, 1);
  auto resident = b.reserve_resident(0, 2);
  b.bind_wakeup({});
  b.register_plan(1, {});
  b.register_plan(0, {4, 4, 8, 2, 1, 0, false, true}, narrowed.live_groups);
  auto first = b.reserve_group(0, 4, 4);
  REQUIRE(first);
  b.notify_started(first);
  auto second = b.reserve_group(0, 4, 4);
  REQUIRE(second);
  b.notify_started(second);
  CHECK_FALSE(b.reserve_group(0, 4, 4));
  b.notify_finished(first);
  CHECK_FALSE(b.reserve_group(0, 4, 4));
  first.reset();
  CHECK(b.reserve_group(0, 4, 4));
  b.notify_finished(second);
}
#endif

TEST_CASE("Paimon dynamic SDK shares protect input progress across preparation windows",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  paimon_resources r{4096, 2400, 1001, 2000, 2400, 16, 8, 1, 18, 64, 0, 0};
  CHECK(r.preparation_window(32, 8, 1, 1, 0) == 8);
  CHECK(r.preparation_window(6, 16, 1, 2, 0) == 3);
  CHECK(r.preparation_window(32, 16, 2, 2, 6) == 3);
  CHECK(r.preparation_window(32, 8, 2, 2, 0) == 2);
  CHECK(r.preparation_window(0, 8, 1, 3, 0) == 1);
  CHECK(r.preparation_window(1, 8, 1, 1, 0) == 1);
  CHECK(r.sdk_pool(3) < r.sdk_pool(1));
  for (uint64_t host : {4096, 1024, 128, 4096}) {
    r.host         = host;
    auto pool      = r.sdk_pool(3);
    auto requested = r.host_request(3, 0, 8, pool, 80);
    CHECK(requested > 3 * pool);
    CHECK(requested <= host - r.block);
    CHECK(pool == (host - r.block) / 47);
  }
  r.host = 65;
  CHECK_THROWS_AS(r.sdk_pool(2), std::invalid_argument);
  r.host = UINT64_MAX;
  CHECK_THROWS_AS(r.sdk_pool(SIZE_MAX), std::invalid_argument);
  constexpr uint64_t mib = 1ULL << 20;
  r.block                = mib;
  r.host                 = 192 * mib;
  auto pool              = r.sdk_pool(1);
  // A single 98 MiB file, a 2 MiB footer and a DV bit per row.
  CHECK(r.host_request(1, 0, 24, pool, 80 * mib) - pool >= 100 * mib + (3 * mib) / 8);
  r.host = 3840 * mib;
  CHECK(r.sdk_pool(1) > 16 * mib);
}

TEST_CASE("Paimon dynamic planning slot follows the last HOST reservation owner",
          "[transparent][policy][paimon_sql_policy]")
{
  namespace sm    = sirius::scan_manager;
  using admission = sirius::exec::query_admission;
  admission queue;
  sm::test::test_reservation_provider provider;
  auto const host = sm::memory_space_id{cucascade::memory::Tier::HOST, 0};
  // Two scans share one statement reservation. An execution-side reference
  // can still own that reservation after the planner has dropped its ledger.
  std::vector<sm::scan_envelope> scans{{{}, {provider.grant_bytes}, true}, {{}, {0}, true}};
  std::shared_ptr<void const> plan;
  {
    sm::preparation_ledger ledger(provider);
    auto permit = queue.acquire(admission::access::query, [] {});
    REQUIRE(ledger.admit(scans, host).deferred);
    ledger.hold_until_release(std::make_shared<admission::permit>(std::move(permit)));
    CHECK_THROWS_AS(ledger.hold_until_release(std::make_shared<int>()), std::logic_error);
    plan = ledger.reservation_lifetime();
    ledger.close();
  }
  REQUIRE(provider.outstanding() == 1);
  REQUIRE(queue.snapshot().active_queries == 1);
  // The first check runs before enqueue. Cancel only after the caller
  // really blocked on the outstanding grant.
  struct cancelled {};
  CHECK_THROWS_AS(queue.acquire(admission::access::query,
                                [&] {
                                  if (queue.snapshot().queued_queries) throw cancelled{};
                                }),
                  cancelled);
  CHECK(queue.snapshot().queued_queries == 0);
  CHECK(queue.snapshot().active_queries == 1);
  plan.reset();
  CHECK(provider.outstanding() == 0);
  CHECK(queue.snapshot().active_queries == 0);
  CHECK(queue.snapshot().completed_queries == 1);
  {
    admission grant_queue;
    auto held         = queue.acquire(admission::access::query, [] {});
    bool closed_error = false;
    std::atomic<bool> scope_live{false};
    std::jthread waiter([&] {
      auto scope = grant_queue.acquire(admission::access::planning, [] {});
      scope_live.store(true);
      try {
        (void)queue.acquire(admission::access::query, [] {});
      } catch (std::runtime_error const&) {
        closed_error = true;
      }
      scope_live.store(false);
    });
    while (!queue.snapshot().queued_queries)
      std::this_thread::yield();
    queue.close();
    grant_queue.close();
    // Drains the blocked prepare frame even while an existing HOST grant still retains its slot.
    grant_queue.wait_until_idle();
    CHECK_FALSE(scope_live.load());
    waiter.join();
    CHECK(closed_error);
    CHECK(queue.snapshot().queued_queries == 0);
    CHECK(queue.snapshot().active_queries == 1);
    held.reset();
    queue.wait_until_idle();
    CHECK(queue.snapshot().active_queries == 0);
  }
}

TEST_CASE("Paimon dynamic Q10 rounds once and rejects a one-byte short grant",
          "[transparent][policy][paimon_sql_policy]")
{
  using namespace sirius::planner;
  namespace sm = sirius::scan_manager;
  paimon_resources r{4096, 2400, 1001, 2000, 2400, 4, 2, 1, 18, 64, 0, 0};
  for (size_t n = 1; n <= 3; ++n) {
    auto const unrounded = 16 * n + (4096 - 16 * n) / (n + 10) * (n + 5);
    auto const expected  = (unrounded + 63) / 64 * 64;
    std::vector<sm::scan_envelope> inputs(n, sm::scan_envelope{{}, {0}, true});
    inputs.front().retained.front() = r.host_request(n, 0, 6, 16, 80);
    for (auto grant : {expected - 1, expected, expected + 1}) {
      sm::test::test_reservation_provider provider;
      provider.quantum     = 64;
      provider.grant_bytes = grant;
      {
        sm::preparation_ledger ledger(provider);
        auto result = ledger.admit(inputs, sm::memory_space_id{cucascade::memory::Tier::HOST, 0});
        CHECK(result.c_requested == expected);
        CHECK(result.c_obtained == grant);
        CHECK(result.deferred == (grant >= expected));
        CHECK(provider.seen->requests == 1);
      }
      CHECK(provider.outstanding() == 0);
    }
  }
}

TEST_CASE("A Paimon name can only veto acceleration and cannot override sibling policies",
          "[transparent][policy][paimon_sql_policy]")
{
  plan_source_policy policy;
  policy.scans.push_back({"paimon_scan_backup", byte_source_class::unclassified, true, ""});
  CHECK_FALSE(contains_paimon_scan(policy));
  policy.scans.push_back({"PaImOn_ScAn", byte_source_class::unclassified, true, ""});
  REQUIRE(contains_paimon_scan(policy));
  CHECK_NOTHROW(require_bound_paimon_fallback(policy, "", true));
  CHECK_THROWS_AS(require_bound_paimon_fallback(policy, "", false),
                  duckdb::NotImplementedException);

  // A discard statement may stay on its original plan only before a GPU attempt.
  policy.discards_rows = true;
  CHECK_NOTHROW(require_bound_paimon_fallback(policy, "", true));
  CHECK_THROWS_AS(require_non_discard_cpu_replay(policy, "failed"), duckdb::ExecutorException);

  policy.scans.push_back({"stream", byte_source_class::stream, false, "no CPU body"});
  CHECK_THROWS_WITH(require_bound_paimon_fallback(policy, "", true),
                    Catch::Matchers::ContainsSubstring("stream: no CPU body"));
  policy.scans.push_back({"remote", byte_source_class::sirius_owned_s3, false, "S3"});
  CHECK_THROWS_WITH(require_bound_paimon_fallback(policy, "", false),
                    Catch::Matchers::ContainsSubstring("S3 CPU fallback is not supported"));
}

TEST_CASE("The replan veto only matches explicit Paimon table functions",
          "[transparent][policy][paimon_sql_policy]")
{
  auto contains = [](std::string const& sql) {
    auto parser = duckdb::Parser::GetBuiltinParser();
    parser.ParseQuery(sql);
    REQUIRE(parser.statements.size() == 1);
    return contains_paimon_scan(*parser.statements.front());
  };
  CHECK(contains("SELECT * FROM main.\"PaImOn_ScAn\"() WHERE FALSE"));
  CHECK(contains("SELECT * FROM PAIMON_SCAN() WHERE FALSE"));
  CHECK(contains("PREPARE p AS SELECT * FROM PAIMON_SCAN() WHERE FALSE"));
  CHECK(contains("SELECT 1 WHERE EXISTS (SELECT * FROM paimon_scan())"));
  CHECK(contains("WITH x AS (SELECT * FROM paimon_scan()) SELECT * FROM x"));
  CHECK(contains("COPY (SELECT * FROM paimon_scan()) TO '/dev/null' (FORMAT sirius_discard)"));
  CHECK_FALSE(contains("SELECT 'paimon_scan()', paimon_scan(1) FROM paimon_scan_backup()"));
  CHECK_FALSE(contains("SELECT * FROM paimon_scan /* paimon_scan() */"));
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
  fixture.run_ok("RESET enable_paimon_gpu");
  CHECK_FALSE(requested(con));
}

TEST_CASE("A failed physical inventory cannot erase a bound Paimon veto",
          "[integration][paimon_sql_policy]")
{
  // This name-only stand-in may veto acceleration, but must never be trusted as a provider.
  sirius::test::GpuExecutionFixture fixture;
  duckdb::ExtensionLoader loader(*fixture.con->context->db, "incomplete_paimon");
  loader.RegisterFunction(duckdb::TableFunction(
    "paimon_scan",
    {},
    [](duckdb::ClientContext&, duckdb::TableFunctionInput&, duckdb::DataChunk&) {
      FAIL("incomplete discovery must refuse execution");
    },
    bind_precedence_source));
  fixture.run_ok("SET gpu_execution=true");
  fixture.run_ok("SET enable_duckdb_fallback=true");
  for (bool optimize : {true, false}) {
    CAPTURE(optimize);
    fixture.run_ok(optimize ? "PRAGMA enable_optimizer" : "PRAGMA disable_optimizer");
    precedence_non_standard = false;
    precedence_bind_count   = 0;
    precedence_replan_error = "generic";
    CHECK(fixture.query_error("SELECT * FROM paimon_scan()").find("inventory extraction failed") !=
          std::string::npos);
    CHECK(precedence_bind_count == 1);
  }
  fixture.run_ok("PRAGMA enable_optimizer");

  // DuckDB removes this scan. Only the pre-optimization marker can prevent
  // a second bind after the physical inventory becomes empty.
  auto const eliminated = "SELECT * FROM paimon_scan() WHERE FALSE";
  fixture.run_ok("SET enable_duckdb_fallback=false");
  auto const copy = std::string{"COPY ("} + eliminated + ") TO '/dev/null' (FORMAT sirius_discard)";
  auto const check_once = [&](std::string const& sql) {
    CAPTURE(sql);
    precedence_bind_count = 0;
    CHECK(fixture.query_error(sql).find(
            "Table function 'paimon_scan' is not supported in Sirius") != std::string::npos);
    CHECK(precedence_bind_count == 1);
  };
  check_once(eliminated);
  check_once(copy);
  check_once("WITH copied AS (" + copy + ") SELECT * FROM copied");
  {
    sirius::test::disabled_optimizers_guard no_hooks{*fixture.con, "extension"};
    check_once(eliminated);
    check_once(copy);
  }
  fixture.run_ok("SET enable_duckdb_fallback=true");
  fixture.run_ok("SELECT 42");
}

namespace {
// Publish a new latest snapshot after the table function has bound the first one.
// The hook lives only in this test's private DuckDB instance.
struct publish_after_bind : duckdb::OptimizerExtensionInfo {
  std::filesystem::path snapshot;
  bool published = false;
};

void check_bound_snapshot(duckdb::Connection& con, std::filesystem::path const& table)
{
  namespace fs = std::filesystem;
  sirius::test::scoped_temp_directory temp;
  auto copy = fs::path(temp.directory) / "reference.db" / "append_basic";
  fs::create_directories(copy.parent_path());
  fs::copy(table, copy, fs::copy_options::recursive);
  auto state      = duckdb::make_shared_ptr<publish_after_bind>();
  state->snapshot = copy / "snapshot";
  fs::rename(state->snapshot / "snapshot-2", copy / "held");
  REQUIRE((std::ofstream(state->snapshot / "LATEST") << "1").good());

  duckdb::OptimizerExtension hook;
  hook.optimizer_info        = state;
  hook.pre_optimize_function = [](duckdb::OptimizerExtensionInput& input,
                                  duckdb::unique_ptr<duckdb::LogicalOperator>& plan) {
    auto& update = static_cast<publish_after_bind&>(*input.info);
    if (update.published || !contains_paimon_scan(*plan)) return;
    fs::rename(update.snapshot.parent_path() / "held", update.snapshot / "snapshot-2");
    if (!(std::ofstream(update.snapshot / "LATEST") << "2"))
      throw std::runtime_error("Could not publish snapshot 2");
    update.published = true;
  };
  duckdb::OptimizerExtension::Register(duckdb::DBConfig::GetConfig(*con.context), std::move(hook));

  auto const source = "SELECT id FROM paimon_scan(" + duckdb::Value(copy.string()).ToSQLString();
  auto const filter = ") WHERE amount >= 5.00 ORDER BY id";
  auto check        = [&](std::string const& sql, std::vector<int64_t> const& ids) {
    CAPTURE(sql);
    auto result = con.Query(sql);
    INFO((result->HasError() ? result->GetError() : ""));
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->RowCount() == ids.size());
    for (size_t i = 0; i < ids.size(); ++i)
      CHECK(result->Collection().GetValue(0, i).GetValue<int64_t>() == ids[i]);
  };
  check(source + filter, {1, 1});
  REQUIRE(state->published);
  check(source + filter, {1, 1, 3});
  // Inlining may assign fresh table indices and rebind both copies to the
  // newly published snapshot. An unpaired read must not reach CPU fallback.
  fs::rename(state->snapshot / "snapshot-2", copy / "held");
  REQUIRE((std::ofstream(state->snapshot / "LATEST") << "1").good());
  state->published = false;
  auto copied =
    con.Query("WITH x AS NOT MATERIALIZED (" + source + ")) SELECT * FROM x a CROSS JOIN x b");
  REQUIRE(state->published);
  REQUIRE(copied->HasError());
  CHECK(copied->GetError().find("does not match the bound scan") != std::string::npos);
  CHECK(copied->RowCount() == 0);

  // DuckDB can rebind a prepared statement. An explicit snapshot must never
  // become an unqualified read during that rebind.
  auto prepare = con.Query("PREPARE pinned AS " + source + ", snapshot_from_id=1" + filter);
  REQUIRE_FALSE(prepare->HasError());
  check("EXECUTE pinned", {1, 1});
  REQUIRE(fs::remove(state->snapshot / "snapshot-1"));
  auto expired = con.Query("EXECUTE pinned");
  REQUIRE(expired->HasError());
  CHECK(expired->GetError().find("snapshot does not exist: 1") != std::string::npos);
  CHECK(expired->RowCount() == 0);
  check(source + filter, {1, 1, 3});
}

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
struct paimon_envelopes {
  std::shared_ptr<sirius::op::scan::physical_check_counters> counters;
  bool tracking, drop_backing = false;
  size_t calls{};
  std::vector<uint64_t> requests;

  explicit paimon_envelopes(duckdb::SiriusContext& context) : counters(context.physical_counters())
  {
    REQUIRE(counters);
    REQUIRE_FALSE(counters->preparation_envelope_for_testing);
    counters->preparation_envelope_for_testing = [this](auto& envelope) {
      ++calls;
      requests.insert(requests.end(), envelope.retained.begin(), envelope.retained.end());
      if (drop_backing) envelope.retained.clear();
    };
    tracking = counters->track_units.exchange(true);
  }
  ~paimon_envelopes()
  {
    counters->preparation_envelope_for_testing = {};
    counters->track_units                      = tracking;
  }
};
#endif
}  // namespace

// The integration tag borrows a DB that permits unsigned extensions. Keep this
// signed-provider test isolated so it cannot change another test's trust settings.
TEST_CASE("Bound Paimon joins keep their original rows or fail before execution",
          "[.][paimon_signed_sql]")
{
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::scoped_temp_directory temp;
  sirius::test::GpuExecutionFixture fixture;
  REQUIRE(fixture.db);
  auto& con = *fixture.con;
  REQUIRE_FALSE(duckdb::Settings::Get<duckdb::AllowUnsignedExtensionsSetting>(*con.context->db));
  REQUIRE_FALSE(
    duckdb::Settings::Get<duckdb::AllowExtensionsMetadataMismatchSetting>(*con.context->db));
  fixture.run_ok("SET autoinstall_known_extensions=false");
  fixture.run_ok("SET autoload_known_extensions=false");
  fixture.run_ok("SET gpu_execution=false");
  fixture.run_ok("SET enable_paimon_gpu=true");
  char const* reason = nullptr;
  REQUIRE_FALSE(sirius::planner::paimon_metadata_provider::from_loaded(*con.context->db, reason));
  REQUIRE(reason);
  CHECK(std::string(reason) == "provider not loaded");
  fixture.run_ok("LOAD paimon");
  auto provider = con.Query(
    "SELECT installed_from FROM duckdb_extensions() "
    "WHERE extension_name='paimon' AND loaded AND installed");
  REQUIRE_FALSE(provider->HasError());
  REQUIRE(provider->RowCount() == 1);
  REQUIRE(provider->Collection().GetValue(0, 0).ToString() == "community");
  {
    reason = "stale";
    CHECK(sirius::planner::paimon_metadata_provider::from_loaded(*con.context->db, reason));
    CHECK(reason == nullptr);
    auto const after_first =
      sirius::planner::paimon_metadata_provider::digest_verifications_for_testing();
    REQUIRE(after_first >= 1);
    reason = "stale";
    CHECK(sirius::planner::paimon_metadata_provider::from_loaded(*con.context->db, reason));
    CHECK(reason == nullptr);
    CHECK(sirius::planner::paimon_metadata_provider::digest_verifications_for_testing() ==
          after_first);

    auto const info = duckdb::ExtensionManager::Get(*con.context->db).GetExtensionInfo("paimon");
    REQUIRE(info);
    REQUIRE_FALSE(info->file_path.empty());
    auto const copy_path = std::filesystem::path(temp.directory) / "copied_paimon.duckdb_extension";
    std::filesystem::copy_file(info->file_path, copy_path);
    constexpr int64_t expected_size = 121167998;
    constexpr std::array<unsigned char, 32> expected_sha256{
      0x79, 0xe7, 0x0c, 0x45, 0xfd, 0x42, 0x2c, 0x9c, 0xe8, 0x59, 0xc6,
      0xe3, 0x07, 0x97, 0xdd, 0xe7, 0x39, 0xc0, 0xc0, 0x8f, 0x2a, 0x19,
      0xfe, 0x77, 0x95, 0x0b, 0x46, 0xcf, 0x50, 0x9e, 0x8e, 0xed};
    int tag_anchor = 0;
    // New inode forces a fresh SHA-256 pass, then hits the cache on repeat.
    CHECK(sirius::planner::paimon_metadata_provider::verify_artifact_digest_for_testing(
      copy_path.string(), &tag_anchor, expected_size, expected_sha256));
    CHECK(sirius::planner::paimon_metadata_provider::digest_verifications_for_testing() ==
          after_first + 1);
    CHECK(sirius::planner::paimon_metadata_provider::verify_artifact_digest_for_testing(
      copy_path.string(), &tag_anchor, expected_size, expected_sha256));
    CHECK(sirius::planner::paimon_metadata_provider::digest_verifications_for_testing() ==
          after_first + 1);
    // A different expected digest must miss the cache even on the same stat identity.
    auto wrong_sha256 = expected_sha256;
    wrong_sha256[0] ^= 0xff;
    CHECK_FALSE(sirius::planner::paimon_metadata_provider::verify_artifact_digest_for_testing(
      copy_path.string(), &tag_anchor, expected_size, wrong_sha256));
    CHECK(sirius::planner::paimon_metadata_provider::digest_verifications_for_testing() ==
          after_first + 2);
    // In-place byte modification + mtime advance invalidates the cached digest and fails SHA-256.
    {
      std::fstream mutate(copy_path, std::ios::in | std::ios::out | std::ios::binary);
      REQUIRE(mutate.good());
      char byte = 0;
      REQUIRE(mutate.read(&byte, 1).good());
      byte ^= 0x01;
      mutate.seekp(0);
      REQUIRE(mutate.write(&byte, 1).good());
    }
    std::filesystem::last_write_time(
      copy_path, std::filesystem::last_write_time(copy_path) + std::chrono::seconds(2));
    CHECK_FALSE(sirius::planner::paimon_metadata_provider::verify_artifact_digest_for_testing(
      copy_path.string(), &tag_anchor, expected_size, expected_sha256));
    CHECK(sirius::planner::paimon_metadata_provider::digest_verifications_for_testing() ==
          after_first + 3);
    std::filesystem::remove(copy_path);
  }
  // Equal physical types make a predicate on the wrong field silently discard real rows.
  auto warehouse = std::filesystem::path(temp.directory) / "warehouse";
  fixture.run_ok("ATTACH " + duckdb::Value(warehouse.string()).ToSQLString() +
                 " AS pm (TYPE paimon)");
  fixture.run_ok("CREATE SCHEMA pm.d");
  fixture.run_ok("CREATE TABLE pm.d.same_types (id BIGINT, amount BIGINT)");
  fixture.run_ok("INSERT INTO pm.d.same_types VALUES (1,10),(2,20)");
  fixture.run_ok("INSERT INTO pm.d.same_types VALUES (8,2)");
  fixture.run_ok("DETACH pm");
  fixture.run_ok("SET gpu_execution=true");
  fixture.run_ok("SET enable_duckdb_fallback=true");
  auto context = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  auto table = sirius::test::integration_config_path().parent_path() /
               "data/paimon_conformance/warehouse/reference.db/append_basic";
  check_bound_snapshot(con, table);
  auto scan = [&](int snapshot) {
    return "SELECT id FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
           ", snapshot_from_id=" + std::to_string(snapshot) + ") WHERE amount >= 5.00";
  };
  // Reusing either snapshot or swapping the scans changes this result.
  auto join = "SELECT x.id*10+y.id AS id FROM (" + scan(1) + ") x CROSS JOIN (" + scan(2) + ") y";
  auto rows = [&](std::string const& sql,
                  std::vector<std::vector<std::string>> const& expected,
                  std::string const& name = "id") {
    CAPTURE(sql);
    auto result = con.Query(sql);
    INFO((result->HasError() ? result->GetError() : ""));
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->ColumnCount() == 1);
    CHECK(result->GetNames().at(0).GetIdentifierName() == name);
    REQUIRE(result->GetTypes().at(0) == duckdb::LogicalType::BIGINT);
    CHECK(fixture.collect_rows(*result) == expected);
  };
  auto fallback_rows = [&](std::string const& sql,
                           std::vector<std::vector<std::string>> const& expected,
                           std::string const& name = "id") {
    auto const before = context->get_transparent_execution_stats();
    rows(sql, expected, name);
    auto const after = context->get_transparent_execution_stats();
    CHECK(after.executions == before.executions);
    CHECK(after.fallbacks == before.fallbacks + 1);
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  };
  auto route_rows = [&](std::string const& sql,
                        std::vector<std::vector<std::string>> const& expected,
                        std::string const& name = "id") {
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    auto const before = context->get_transparent_execution_stats();
    rows(sql, expected, name);
    auto const after = context->get_transparent_execution_stats();
    CHECK(after.executions == before.executions + 1);
    CHECK(after.fallbacks == before.fallbacks);
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
#else
    fallback_rows(sql, expected, name);
#endif
  };
  auto set_native_strict_mode = [&] {
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    fixture.run_ok("SET enable_duckdb_fallback=false");
#else
    fixture.run_ok("SET enable_duckdb_fallback=true");
#endif
  };
  auto const from =
    " FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() + ", snapshot_from_id=2)";
  // count(*) is folded away before the post-hook and falls back only when permitted.
  fallback_rows("SELECT count(*) AS id" + from, {{"4"}});
  fixture.run_ok("SET enable_duckdb_fallback=false");
  CHECK(fixture.query_error("SELECT count(*)" + from).find("no optimized binding") !=
        std::string::npos);
  for (auto const& [name, reason] : {std::pair{"orders_pk", "primary-key table"},
                                     std::pair{"partitioned_files", "partitioned table"}}) {
    auto path  = duckdb::Value((table.parent_path() / name).string()).ToSQLString();
    auto query = "SELECT * FROM paimon_scan(" + path + ", snapshot_from_id=1)";
    CHECK(fixture.query_error(query).find(reason) != std::string::npos);
  }
  set_native_strict_mode();
  route_rows("SELECT id" + from + " WHERE amount IS NULL", {{"2"}});
  route_rows("SELECT x FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
               ", snapshot_from_id=1) AS t(x,y) WHERE y >= 5.00",
             {{"1"}, {"1"}},
             "x");
  auto source = " FROM paimon_scan(" +
                duckdb::Value((warehouse / "d.db/same_types").string()).ToSQLString() +
                ", snapshot_from_id=2";
  auto same = source + ") AS t(amount,id)";
  route_rows("SELECT amount" + same + " WHERE id = 10", {{"1"}}, "amount");
  route_rows("SELECT id" + same + " WHERE amount = 1", {{"10"}});
  route_rows("SELECT amount" + same + " WHERE id >= 10 AND id % 20 = 0", {{"2"}}, "amount");
  route_rows("SELECT amount" + same + " WHERE NOT (id > 0 AND amount % 2 = 0)", {{"1"}}, "amount");
  route_rows("SELECT id" + source + ") WHERE NOT ((amount IS NOT NULL AND id % 2 = 0) OR id = 84)",
             {{"1"}});
  route_rows("SELECT id" + source + ") WHERE id NOT BETWEEN (amount+10) AND 99 ORDER BY id",
             {{"1"}, {"2"}, {"8"}});
  route_rows("SELECT id" + source + ") WHERE 5 NOT BETWEEN (amount+10) AND id ORDER BY id",
             {{"1"}, {"2"}, {"8"}});
  auto boolean_checks = [&](auto&& runner) {
    for (auto suffix : {"= FALSE", "<> TRUE", "IS FALSE", "IS NOT TRUE"})
      runner("SELECT id" + source + ") WHERE (id%2=0 AND amount>0) " + suffix, {{"1"}}, "id");
  };
  boolean_checks(route_rows);
  route_rows(
    "SELECT amount" + same + " WHERE id = 99 AND NOT (id > 0 AND amount % 2 = 0)", {}, "amount");
  {
    auto sql          = "SELECT *" + same + " ORDER BY amount";
    auto const before = context->get_transparent_execution_stats();
    CAPTURE(sql);
    auto result = con.Query(sql);
    INFO((result->HasError() ? result->GetError() : ""));
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->ColumnCount() == 2);
    CHECK(result->GetNames().at(0).GetIdentifierName() == "amount");
    CHECK(result->GetNames().at(1).GetIdentifierName() == "id");
    CHECK(result->GetTypes().at(0) == duckdb::LogicalType::BIGINT);
    CHECK(result->GetTypes().at(1) == duckdb::LogicalType::BIGINT);
    CHECK(fixture.collect_rows(*result, false) ==
          std::vector<std::vector<std::string>>{{"1", "10"}, {"2", "20"}, {"8", "2"}});
    auto const after = context->get_transparent_execution_stats();
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    CHECK(after.executions == before.executions + 1);
    CHECK(after.fallbacks == before.fallbacks);
#else
    CHECK(after.executions == before.executions);
    CHECK(after.fallbacks == before.fallbacks + 1);
#endif
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  }
  route_rows(scan(1), {{"1"}, {"1"}});
  route_rows(scan(2), {{"1"}, {"1"}, {"3"}});
  // A safe sibling must still prune the file on DuckDB's CPU scan when fallback runs.
  fixture.run_ok("SET enable_duckdb_fallback=true");
  fallback_rows("SELECT unnest([amount]) AS amount" + source +
                  ", debug_expected_splits=0) AS t(amount,id)"
                  " WHERE id = 99 AND NOT (id > 0 AND amount % 2 = 0)",
                {},
                "amount");
  std::vector<std::vector<std::string>> const expected{
    {"11"}, {"11"}, {"11"}, {"11"}, {"13"}, {"13"}};
  {
    sirius::test::disabled_optimizers_guard no_hooks{con, "extension"};
    fallback_rows(scan(1), {{"1"}, {"1"}});
    CHECK(fixture.query_error("SELECT amount" + same + " WHERE id = 10").find("column aliases") !=
          std::string::npos);
    CHECK(fixture
            .query_error("SELECT id" + source +
                         ") WHERE NOT ((amount IS NOT NULL AND id % 2 = 0) OR id = 84)")
            .find("negated conjunction") != std::string::npos);
    CHECK(fixture.query_error("SELECT id" + source + ") WHERE id NOT BETWEEN (amount+10) AND 99")
            .find("negated conjunction") != std::string::npos);
    CHECK(fixture.query_error("SELECT id" + source + ") WHERE 5 NOT BETWEEN (amount+10) AND id")
            .find("negated conjunction") != std::string::npos);
    CHECK(fixture.query_error("SELECT (5 BETWEEN amount+10 AND id) AS p" + source + ") WHERE NOT p")
            .find("negated conjunction") != std::string::npos);
    boolean_checks(fallback_rows);
    fixture.run_ok("PREPARE removed_scan AS " + scan(1) + " AND FALSE");
    fixture.run_ok("SET enable_duckdb_fallback=false");
    CHECK(fixture.query_error("EXECUTE removed_scan")
            .find("Table function 'paimon_scan' is not supported in Sirius") != std::string::npos);
    fixture.run_ok("SET enable_duckdb_fallback=true");
    fallback_rows("EXECUTE removed_scan", {});
  }
  fixture.run_ok("SET enable_duckdb_fallback=false");
  {
    REQUIRE(con.ExtractPlan(scan(1)));
    REQUIRE(con.ExtractPlan(scan(2)));
    // ExtractPlan has no query boundary. Neither kind of plan can inherit
    // the previous extraction's marker or GPU candidate.
    auto state = duckdb::get_sirius_connection_state(*con.context);
    REQUIRE(state);
    CHECK(state->has_bound_paimon());
    REQUIRE(con.ExtractPlan("SELECT 42"));
    CHECK_FALSE(state->has_bound_paimon());
    CHECK(state->take_captured_plan_if_current() != nullptr);
    REQUIRE(con.ExtractPlan("SELECT 43"));
    auto plan = con.ExtractPlan(scan(1));
    CHECK(state->has_bound_paimon());
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    CHECK(state->take_captured_plan_if_current() != nullptr);
#else
    CHECK(state->take_captured_plan_if_current() == nullptr);
#endif
    auto* get = find_policy_get(*plan);
    REQUIRE(get);
    std::unique_ptr<sirius::planner::paimon_metadata_provider const> verified;
    sirius::planner::paimon_sql_request request;
    request.capture(*plan, *con.context, verified);
    REQUIRE(verified);
    REQUIRE(request.inputs.size() == 1);
    REQUIRE(request.inputs.front().binding);
    CHECK(request.inputs.front().binding->snapshot_id == 1);
    CHECK(request.inputs.front().binding->schema_id == 0);
    request.check_optimized(*plan, *con.context, verified.get());
    CHECK(request.inputs.front().field_ids == std::vector<int32_t>{1, 0});

    // A busy loader must not exempt an unpaired copy from the check.
    CHECK_THROWS_AS(request.check_optimized(*plan, *con.context, nullptr),
                    duckdb::InvalidInputException);
    request.inputs.front().binding.reset();
    request.inputs.front().table_index++;
    CHECK_THROWS_AS(request.check_optimized(*plan, *con.context, nullptr),
                    duckdb::InvalidInputException);

    // A valid provider and bind cannot authorize a substituted callback.
    get->function.get_bind_info = [](duckdb::TableFunctionGetBindInfoInput&) -> duckdb::BindInfo {
      throw std::logic_error("a substituted callback must never run");
    };
    CHECK_FALSE(verified->capture(get->function, get->bind_data.get(), *con.context));
    sirius::planner::paimon_sql_request unverified;
    unverified.capture(*plan, *con.context, verified);
    REQUIRE(unverified.inputs.size() == 1);
    CHECK_FALSE(unverified.inputs.front().binding);
    CHECK(unverified.inputs.front().schema.empty());
    CHECK_THROWS_AS(unverified.check_optimized(*plan, *con.context, verified.get()),
                    duckdb::InvalidInputException);
    get->function.get_bind_info = get->function.GetDefinition()->get_bind_info;
    unverified.inputs.front().opaque_bind++;
    CHECK_THROWS_AS(unverified.check_optimized(*plan, *con.context, verified.get()),
                    duckdb::InvalidInputException);
    CHECK(unverified.inputs.front().field_ids.empty());
  }
  auto const prior = context->get_transparent_execution_stats();
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  rows(scan(2), {{"1"}, {"1"}, {"3"}});
  {
    paimon_envelopes probe(*context);
    rows(join, expected);
    REQUIRE(probe.calls == 2);
    REQUIRE(probe.requests.size() == 2);
    CHECK((probe.requests[0] == 0) != (probe.requests[1] == 0));
  }
  auto after = context->get_transparent_execution_stats();
  CHECK(after.executions == prior.executions + 2);
  CHECK(after.fallbacks == prior.fallbacks);
  CHECK(after.fallback_replans == prior.fallback_replans);
  CHECK(after.runtime_fallbacks == prior.runtime_fallbacks);
  {
    // Remove the actual statement backing. Neither branch may publish a scan.
    paimon_envelopes probe(*context);
    probe.drop_backing = true;
    auto failed        = con.Query(join);
    REQUIRE(failed);
    REQUIRE(probe.calls == 2);
    REQUIRE(failed->HasError());
    CHECK(failed->GetError().find("undersized Paimon statement reservation") != std::string::npos);
    CHECK(failed->RowCount() == 0);
  }
  rows(join, expected);  // A new attempt must not inherit cancellation.
  {
    // Keep A undriven on the thread that will synchronously execute B.
    // Check before B so even an eager reservation regression fails promptly.
    fixture.run_ok("SET threads=1");
    duckdb::Connection a(*fixture.db);
    for (auto sql : {"SET gpu_execution=true",
                     "SET enable_paimon_gpu=true",
                     "SET enable_duckdb_fallback=false"})
      REQUIRE_FALSE(a.Query(sql)->HasError());
    paimon_envelopes probe(*context);
    auto held = a.Submit(scan(1));
    REQUIRE_FALSE(held->HasError());
    REQUIRE(probe.calls == 0);
    rows(scan(2), {{"1"}, {"1"}, {"3"}});
    REQUIRE(probe.calls == 1);
    held->Complete();
    REQUIRE_FALSE(held->HasError());
    CHECK(fixture.collect_rows(*held) == std::vector<std::vector<std::string>>{{"1"}, {"1"}});
    REQUIRE(probe.calls == 2);
    auto dropped = a.Submit(scan(2));
    REQUIRE_FALSE(dropped->HasError());
    dropped.reset();
    REQUIRE(probe.calls == 2);
  }
  rows(join, expected);
  {
    // One worker executes A in the background while the caller retains
    // its unpolled error. B must not wait for A's result to be destroyed.
    fixture.run_ok("SET threads=2");
    duckdb::Connection a(*fixture.db);
    for (auto sql : {"SET gpu_execution=true",
                     "SET enable_paimon_gpu=true",
                     "SET enable_duckdb_fallback=false",
                     "SET sirius_test_internal_start_mode='invalid'"})
      REQUIRE_FALSE(a.Query(sql)->HasError());
    // Same watchdog as the integration stream gate, only for this already
    // warmed fixture. Neither admission nor release depends on the timer.
    constexpr auto watchdog = std::chrono::seconds(10);
    fixture.run_ok(
      "SET max_execution_time=" +
      std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(watchdog).count()));
    auto pending = a.Submit(scan(1));
    REQUIRE_FALSE(pending->HasError());
    auto const deadline = std::chrono::steady_clock::now() + watchdog;
    while (!a.context->IsInterrupted() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    REQUIRE(a.context->IsInterrupted());
    rows(scan(2), {{"1"}, {"1"}, {"3"}});
    pending->Complete();
    REQUIRE(pending->HasError());
    CHECK(pending->GetError().find("sirius_test_internal_start_mode") != std::string::npos);
    fixture.run_ok("RESET max_execution_time");
  }
  fixture.run_ok("RESET threads");
  fixture.run_ok("SET enable_duckdb_fallback=true");
#else
  auto denied = con.Query(join);
  REQUIRE(denied->HasError());
  CHECK(denied->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
  CHECK(denied->GetError().find("Paimon scan declined before execution") != std::string::npos);
  CHECK(denied->GetError().find("[input 0: missing split eligibility] "
                                "[input 1: missing split eligibility]") != std::string::npos);
  CHECK(denied->RowCount() == 0);
  CHECK_THROWS(denied->Fetch());
  auto const refused = context->get_transparent_execution_stats();
  CHECK(refused.executions == prior.executions);
  CHECK(refused.runtime_fallbacks == prior.runtime_fallbacks);
  CHECK(refused.fallback_replans == prior.fallback_replans);
  fixture.run_ok("SET enable_duckdb_fallback=true");
  auto before = context->get_transparent_execution_stats();
  rows(join, expected);
  auto after = context->get_transparent_execution_stats();
  CHECK(after.fallbacks == before.fallbacks + 1);
  CHECK(after.fallback_replans == before.fallback_replans);
  CHECK(after.executions == before.executions);
#endif
  // An unsupported parent fails planning before any native scan is prepared.
  fallback_rows("SELECT unnest([id]) AS id" + from + " WHERE amount >= 5.00",
                {{"1"}, {"1"}, {"3"}});
  set_native_strict_mode();
  auto const swapped =
    "SELECT x.id*10+y.id AS id FROM (" + scan(2) + ") x CROSS JOIN (" + scan(1) + ") y";
  route_rows(swapped, {{"11"}, {"11"}, {"11"}, {"11"}, {"31"}, {"31"}});
  fixture.run_ok("SET enable_duckdb_fallback=false");
  auto const before_missing = context->get_transparent_execution_stats();
  auto missing              = con.Query(scan(999));
  REQUIRE(missing->HasError());
  CHECK(missing->GetError().find("snapshot does not exist: 999") != std::string::npos);
  CHECK(missing->RowCount() == 0);
  auto const after_missing = context->get_transparent_execution_stats();
  CHECK(after_missing.executions == before_missing.executions);
  CHECK(after_missing.fallbacks == before_missing.fallbacks);
  set_native_strict_mode();
  route_rows("SELECT x FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
               ", snapshot_from_id=1) AS t(x,y) WHERE y >= 5.00",
             {{"1"}, {"1"}},
             "x");
  route_rows(scan(1), {{"1"}, {"1"}});
  fixture.run_ok("SET enable_duckdb_fallback=false");
  fixture.run_ok("SET gpu_execution=false");
  auto const forced = context->get_transparent_execution_stats();
  rows(join, expected);
  CHECK(context->get_transparent_execution_stats().executions == forced.executions);
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  {
    // Transient cross-engine HOST exhaustion before validate_gpu_plan drops
    // the execution slot, backs off, and succeeds once HOST blocks return.
    namespace sm          = sirius::scan_manager;
    auto const query_sql  = scan(2);
    auto const small_yaml = std::filesystem::path(temp.directory) / "small_signed_host.yaml";
    {
      std::ofstream yaml(small_yaml);
      yaml << "sirius:\n"
              "  topology:\n"
              "    num_gpus: 1\n"
              "  space:\n"
              "    gpu:\n"
              "      - device_id: 0\n"
              "        memory_capacity: 536870912\n"
              "        reservation_limit_fraction: 1.0\n"
              "    host:\n"
              "      - numa_id: 0\n"
              "        memory_capacity: 536870912\n"
              "        reservation_limit_fraction: 1.0\n"
              "        downgrade_stop_fraction: 0.75\n"
              "        downgrade_trigger_fraction: 0.85\n"
              "        block_size: 1048576\n"
              "        pool_size: 512\n"
              "        initial_number_pools: 1\n"
              "  executor:\n"
              "    pipeline:\n"
              "      num_threads: 4\n"
              "    task_creator:\n"
              "      num_threads: 2\n"
              "    downgrade:\n"
              "      num_threads: 1\n"
              "      monitor_period: 10ms\n";
      REQUIRE(yaml.good());
    }
    context.reset();
    fixture.con->Query("USE memory;");
    fixture.con->Query("DETACH " + fixture.attach_alias + ";");
    fixture.con.reset();
    fixture.db.reset();
    fixture.config_guard.reset();

    sirius::util::env_guard const small_cfg("SIRIUS_TEST_INTEGRATION_CONFIG", small_yaml.string());
    sirius::test::GpuExecutionFixture tiny;
    REQUIRE(tiny.db);
    tiny.run_ok("SET autoinstall_known_extensions=false");
    tiny.run_ok("SET autoload_known_extensions=false");
    tiny.run_ok("LOAD paimon");
    tiny.run_ok("SET gpu_execution=true");
    tiny.run_ok("SET enable_paimon_gpu=true");
    tiny.run_ok("SET enable_duckdb_fallback=false");
    auto tiny_ctx = sirius::test::get_registered_sirius_context(*tiny.con);
    REQUIRE(tiny_ctx);
    auto hosts =
      tiny_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    REQUIRE_FALSE(hosts.empty());
    sm::host_reservation_provider host_provider(tiny_ctx->get_memory_manager());
    auto const drain_bytes = hosts.front()->get_available_memory();
    REQUIRE(drain_bytes > 0);
    auto drained = host_provider.request(hosts.front()->get_id(), drain_bytes);
    REQUIRE(drained.has_value());
    auto held_blocks = drained->handle->allocate_blocks(drain_bytes);
    REQUIRE(hosts.front()->get_available_memory() == 0);
    auto const before = tiny_ctx->get_transparent_execution_stats();
    std::jthread release_host(
      [&host_provider, blocks = std::move(held_blocks), grant = std::move(*drained)]() mutable {
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        blocks = {};
        host_provider.release(std::move(grant));
      });
    auto res = tiny.con->Query(query_sql);
    REQUIRE(res);
    INFO((res->HasError() ? res->GetError() : ""));
    REQUIRE_FALSE(res->HasError());
    CHECK(tiny.collect_rows(*res) == std::vector<std::vector<std::string>>{{"1"}, {"1"}, {"3"}});
    auto const after = tiny_ctx->get_transparent_execution_stats();
    CHECK(after.executions == before.executions + 1);
    CHECK(after.fallbacks == before.fallbacks);
  }
#endif
}

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
TEST_CASE("Paimon native SQL requires the selected keyed reader before admission",
          "[.][paimon_signed_capabilities]")
{
  auto const* root = std::getenv("SIRIUS_PAIMON_KEYED_DB");
  REQUIRE(root);
  REQUIRE(std::filesystem::path(root).is_absolute());
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::GpuExecutionFixture fixture;
  REQUIRE(fixture.db);
  auto& con = *fixture.con;
  REQUIRE_FALSE(duckdb::Settings::Get<duckdb::AllowUnsignedExtensionsSetting>(*con.context->db));
  REQUIRE_FALSE(
    duckdb::Settings::Get<duckdb::AllowExtensionsMetadataMismatchSetting>(*con.context->db));
  fixture.run_ok("SET autoinstall_known_extensions=false");
  fixture.run_ok("SET autoload_known_extensions=false");
  fixture.run_ok("LOAD paimon");
  fixture.run_ok("SET gpu_execution=true");
  fixture.run_ok("SET enable_paimon_gpu=true");
  auto ctx = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  auto check = [&](char const* table,
                   int snapshot,
                   char const* disabled,
                   std::vector<std::vector<std::string>> const& expected) {
    auto path = (std::filesystem::path(root) / table).string();
    auto sql = "SELECT o_orderkey,o_custkey FROM paimon_scan(" + duckdb::Value(path).ToSQLString() +
               ",snapshot_from_id=" + std::to_string(snapshot) +
               ") WHERE o_custkey % 100 = 7 ORDER BY o_orderkey";
    CAPTURE(sql);
    fixture.run_ok("SET enable_duckdb_fallback=false");
    paimon_envelopes probe(*ctx);
    auto const before = ctx->get_transparent_execution_stats();
    if (disabled) {
      auto denied = con.Query(sql);
      REQUIRE(denied);
      REQUIRE(denied->HasError());
      CHECK(denied->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
      CHECK(denied->GetError().find(
              std::string("Paimon scan declined before execution [input 0: ") + disabled + "]") !=
            std::string::npos);
      CHECK(denied->RowCount() == 0);
      CHECK(ctx->get_transparent_execution_stats().executions == before.executions);
      fixture.run_ok("SET enable_duckdb_fallback=true");
    }
    auto result = con.Query(sql);
    REQUIRE(result);
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->ColumnCount() == 2);
    for (auto const& type : result->GetTypes())
      CHECK(type == duckdb::LogicalType::BIGINT);
    CHECK(fixture.collect_rows(*result, false) == expected);
    auto const after = ctx->get_transparent_execution_stats();
    CHECK(probe.calls == (disabled ? 0 : 1));
    CHECK(after.executions == before.executions + (disabled ? 0 : 1));
    CHECK(after.fallbacks == before.fallbacks + (disabled ? 1 : 0));
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  };
  // Independent row oracles across DV compaction/re-insert and MOR multi-run/compaction snapshots.
  char const* dv  = nullptr;
  char const* mor = nullptr;
#ifndef SIRIUS_PAIMON_DV
  dv = "native DV disabled";
#endif
#ifndef SIRIUS_PAIMON_MOR
  mor = "native MOR disabled";
#endif
  check("history", 2, dv, {{"186789", "134707"}});
  check("history", 4, dv, {{"3552389", "93107"}});
  check("history", 6, dv, {{"2", "78007"}, {"3552389", "93107"}});
  check("mor", 1, mor, {{"1", "107"}, {"2", "207"}, {"3", "307"}});
  check("mor", 2, mor, {{"4", "407"}});
  check("mor", 3, mor, {{"2", "607"}});
  check("mor", 4, mor, {{"2", "607"}});
#ifdef SIRIUS_PAIMON_MOR
  {
    sirius::test::scoped_temp_directory temp;
    auto const trace_path = (std::filesystem::path(temp.directory) / "mor_decline.trace").string();
    sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace_path);
    auto const mor_path = (std::filesystem::path(root) / "mor").string();
    auto const mor_sql  = "SELECT o_orderkey,o_custkey FROM paimon_scan(" +
                         duckdb::Value(mor_path).ToSQLString() +
                         ",snapshot_from_id=1) WHERE o_custkey % 100 = 7 ORDER BY o_orderkey";
    for (bool decline_by_handles : {true, false}) {
      CAPTURE(decline_by_handles);
      sirius::planner::testing::scoped_paimon_prepare_hooks narrow(
        {}, [decline_by_handles](size_t, uint64_t& handles, uint64_t& compressed) {
          if (decline_by_handles)
            handles = 1;
          else
            compressed = 1;
        });
      fixture.run_ok("SET enable_duckdb_fallback=false");
      auto const before_denied = ctx->get_transparent_execution_stats();
      auto denied              = con.Query(mor_sql);
      REQUIRE(denied);
      REQUIRE(denied->HasError());
      CHECK(denied->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
      CHECK(ctx->get_transparent_execution_stats().executions == before_denied.executions);
      CHECK_FALSE(std::filesystem::exists(trace_path));

      fixture.run_ok("SET enable_duckdb_fallback=true");
      auto const before_fb = ctx->get_transparent_execution_stats();
      auto fb_result       = con.Query(mor_sql);
      REQUIRE(fb_result);
      INFO((fb_result->HasError() ? fb_result->GetError() : ""));
      REQUIRE_FALSE(fb_result->HasError());
      CHECK(fixture.collect_rows(*fb_result, false) ==
            std::vector<std::vector<std::string>>{{"1", "107"}, {"2", "207"}, {"3", "307"}});
      auto const after_fb = ctx->get_transparent_execution_stats();
      CHECK(after_fb.executions == before_fb.executions);
      CHECK(after_fb.fallbacks == before_fb.fallbacks + 1);
      CHECK(after_fb.fallback_replans == before_fb.fallback_replans);
      CHECK(after_fb.runtime_fallbacks == before_fb.runtime_fallbacks);
      CHECK_FALSE(std::filesystem::exists(trace_path));
    }
  }
#endif
}
#endif

namespace {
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
      auto& state = input.global_state->Cast<replay_source_state>();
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
      return duckdb::make_uniq<replay_source_state>();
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
}  // namespace

// Keep the probe and optimizer extension local to this database. The regular
// shard runs this case without installing a signed Community extension.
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
    // COPY returns the number of rows written. Only the bound version passes.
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
    read(query, 6);  // The disabled optimizer skipped one publication.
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

TEST_CASE("Only safe opaque Paimon predicates can use the original CPU plan",
          "[transparent][policy][paimon_sql_policy]")
{
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  con.BeginTransaction();
  auto check = [&](std::string const& sql) {
    require_safe_paimon_predicates(*con.context, nullptr, sql, 1);
  };
  CHECK_NOTHROW(check("SELECT id FROM paimon_scan() WHERE amount + id > 0"));
  CHECK_NOTHROW(check("SELECT id FROM PAIMON_SCAN() WHERE amount IS NULL"));
  CHECK_NOTHROW(check("PREPARE held AS SELECT count(*) FROM PAIMON_SCAN() WHERE FALSE"));
  CHECK_NOTHROW(check("SELECT id FROM paimon_scan() WHERE amount IS NULL"));
  CHECK_NOTHROW(check("SELECT id AS amount FROM paimon_scan() WHERE NOT (id = 1)"));
  CHECK_NOTHROW(check("SELECT x FROM paimon_scan() AS t(x,y)"));
  CHECK_NOTHROW(check("WITH t AS (SELECT * FROM paimon_scan()) SELECT count(*) FROM t"));
  CHECK_NOTHROW(check("WITH t AS (SELECT * FROM paimon_scan()) SELECT (SELECT count(*) FROM t)"));
  CHECK_NOTHROW(check("SELECT id FROM paimon_scan() WHERE id BETWEEN 0 AND amount%2"));
  CHECK_NOTHROW(check("SELECT NOT (id>0) AS flag FROM paimon_scan() WHERE id BETWEEN 1 AND 9"));
  CHECK_NOTHROW(
    check("SELECT NOT(id>0) AS flag FROM paimon_scan() WHERE id BETWEEN 1 AND 9 OR id=12"));
  CHECK_THROWS_WITH(
    check("SELECT id FROM paimon_scan() WHERE id=12 OR NOT (id BETWEEN 0 AND amount%2)"),
    Catch::Matchers::ContainsSubstring("negated conjunction"));
  CHECK_THROWS_WITH(check("SELECT id FROM paimon_scan() WHERE 5 NOT BETWEEN amount+10 AND id"),
                    Catch::Matchers::ContainsSubstring("negated conjunction"));
  CHECK_THROWS_WITH(
    check("SELECT (5 BETWEEN amount+10 AND id) AS p FROM paimon_scan() WHERE NOT p"),
    Catch::Matchers::ContainsSubstring("negated conjunction"));
  CHECK_NOTHROW(check("SELECT id FROM paimon_scan() WHERE (id>0 AND amount%2=0) IS FALSE"));
  CHECK_THROWS_WITH(check("SELECT id FROM paimon_scan() WHERE id NOT BETWEEN 0 AND amount%2"),
                    Catch::Matchers::ContainsSubstring("negated conjunction"));
  CHECK_THROWS_WITH(check("SELECT id BETWEEN amount+10 AND 99 AS p FROM paimon_scan() WHERE NOT p"),
                    Catch::Matchers::ContainsSubstring("negated conjunction"));
  CHECK_THROWS_AS(check("WITH t AS (SELECT * FROM paimon_scan()) SELECT (SELECT * FROM hidden)"),
                  duckdb::InvalidInputException);
  CHECK_THROWS_WITH(check("SELECT amount FROM paimon_scan() AS t(amount,id) WHERE id=10"),
                    Catch::Matchers::ContainsSubstring("column aliases"));
  CHECK_THROWS_WITH(
    check("SELECT id FROM paimon_scan() WHERE NOT ((amount IS NOT NULL AND id % 2=0) OR id=84)"),
    Catch::Matchers::ContainsSubstring("negated conjunction"));
  CHECK_NOTHROW(check("PREPARE held AS SELECT x FROM paimon_scan() AS t(x,y)"));
  CHECK_THROWS_AS(check("SELECT id FROM paimon_scan() WHERE risk(amount,id)"),
                  duckdb::InvalidInputException);
  CHECK_THROWS_AS(check("WITH unused AS (SELECT * FROM paimon_scan()) SELECT * FROM hidden_view"),
                  duckdb::InvalidInputException);
  CHECK_THROWS_AS(check("SELECT id FROM paimon_scan() WHERE h.count(amount,id)"),
                  duckdb::InvalidInputException);
  CHECK_THROWS_AS(check("SELECT id FROM h.paimon_scan()"), duckdb::InvalidInputException);
  CHECK_THROWS_AS(check("SELECT id FROM paimon_scan() WHERE paimon_scan(id)"),
                  duckdb::InvalidInputException);
  CHECK_THROWS_AS(
    check("SELECT (SELECT amount FROM paimon_scan() AS t(amount,id) WHERE id=10) FROM range(1)"),
    duckdb::InvalidInputException);
  CHECK_THROWS_WITH(check("SELECT (id=1 AND amount%2=0) AS p FROM paimon_scan() WHERE NOT p"),
                    Catch::Matchers::ContainsSubstring("negated conjunction"));
  CHECK_THROWS_WITH(check("SELECT * FROM hidden_view"),
                    Catch::Matchers::ContainsSubstring("opaque scan"));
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
                 duckdb::LogicalType::BIGINT};
        names = {"k", "amt", "p"};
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
    auto walk = [&](auto const& self,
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
    in.schema      = {
      {0, "k", false, kind::bigint, false},
      {1, "amt", true, kind::decimal12, false},
      {2, "p", false, kind::bigint, true},
    };
    for (auto const& cid : get_op->GetColumnIds())
      in.field_ids.push_back(in.schema.at(cid.GetPrimaryIndex()).id);
    return in.filter_predicate(filter_parent);
  };

  // Flipped constant comparison + untranslatable modulo sibling drops only the modulo conjunct.
  auto eq_and_mod = extract("10 <= k AND k % 2 = 0");
  REQUIRE(eq_and_mod.has_value());
  CHECK(eq_and_mod->operation == op::greater_or_equal);
  CHECK(eq_and_mod->field_id == 0);
  REQUIRE(eq_and_mod->literals.size() == 1);
  CHECK(eq_and_mod->literals[0] == req::filter_literal{kind::bigint, 10});

  // BETWEEN on DECIMAL(12, 2) translates to exact unscaled [500, 1250] bounds.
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

  // OR requires every branch to translate; an untranslatable branch drops the whole OR.
  auto safe_or = extract("k = 1 OR k = 2");
  REQUIRE(safe_or.has_value());
  CHECK((safe_or->operation == op::or_op || safe_or->operation == op::in_list));
  CHECK_FALSE(extract("k = 1 OR k % 2 = 0").has_value());

  // IN / NOT IN and NULL checks.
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

  // Direct BoundBetweenExpression and COMPARE_NOT_IN expression shapes.
  req::input direct_in{9,
                       std::nullopt,
                       {{0, "k", false, kind::bigint, false},
                        {1, "amt", true, kind::decimal12, false}},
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
}
