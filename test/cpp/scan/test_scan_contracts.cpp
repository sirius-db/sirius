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

#include "exec/stream_bind_catalog.hpp"
#include "exec/stream_plan_bindings.hpp"
#include "helper/type_conversions.hpp"
#include "op/scan/generator/generate_function.hpp"
#include "op/scan/table_scan/bound_read_view.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_streaming_source.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "pipeline/sirius_pipeline_converter.hpp"
#include "planner/connector_reference_cache.hpp"
#include "planner/connector_registry.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius_extension.hpp"
#include "transparent/read_view_registry.hpp"
#include "transparent/sirius_optimizer_extension.hpp"
#include "utils/child_process_environment.hpp"
#include "utils/gpu_execution_fixture.hpp"
#include "utils/loadable_extension.hpp"
#include "utils/log_test_utils.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/pipeline_conversion_test_utils.hpp"
#include "utils/scan_callback_replacements.hpp"
#include "utils/sirius_test_env.hpp"

#include <catch.hpp>
#include <duckdb/catalog/catalog.hpp>
#include <duckdb/catalog/catalog_entry/table_catalog_entry.hpp>
#include <duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp>
#include <duckdb/common/multi_file/multi_file_list.hpp>
#include <duckdb/common/multi_file/table_function_multi_file.hpp>
#include <duckdb/function/table/table_scan.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/extension/extension_loader.hpp>
#include <duckdb/main/extension_helper.hpp>
#include <duckdb/main/extension_manager.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {
using namespace sirius::op::scan;

bound_read_view file_view(
  std::vector<std::string> const& paths,
  std::string selector                      = "",
  duckdb::vector<duckdb::LogicalType> types = {duckdb::LogicalType::INTEGER},
  duckdb::vector<std::string> names         = {"id"})
{
  bound_read_identity identity;
  identity.source      = {"read_parquet", source_kind::parquet_local, "duckdb.read_parquet.v1"};
  identity.data_view   = file_inventory{static_cast<uint32_t>(paths.size())};
  identity.bound_types = std::move(types);
  identity.bound_names = std::move(names);
  identity.selector    = std::move(selector);
  bound_read_view view;
  view.identity = make_bound_read_identity(std::move(identity), paths);
  return view;
}

duckdb::LogicalGet& first_get(duckdb::LogicalOperator& node)
{
  if (node.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
    return node.Cast<duckdb::LogicalGet>();
  }
  for (auto& child : node.children) {
    try {
      return first_get(*child);
    } catch (std::out_of_range const&) {
    }
  }
  throw std::out_of_range("No LogicalGet");
}

using sirius::test::fake_scan;
using sirius::test::replace_callback;
using sirius::test::require_registered_callbacks;

duckdb::TableCatalogEntry* replacement_table = nullptr;

duckdb::unique_ptr<duckdb::FunctionData> replacement_bind(
  duckdb::ClientContext&,
  duckdb::TableFunctionBindInput& input,
  duckdb::vector<duckdb::LogicalType>& types,
  duckdb::vector<duckdb::Identifier>& names)
{
  types            = {duckdb::LogicalType::INTEGER};
  names            = {"id"};
  auto const& name = input.table_function.GetName();
  if (name == "seq_scan") return duckdb::make_uniq<duckdb::TableScanBindData>(*replacement_table);
  if (name == "sirius_read_parquet")
    return duckdb::make_uniq<duckdb::SiriusReadParquetBindData>("s3://bucket/a.parquet", 1);
  if (name == "sirius_stream_source")
    return duckdb::make_uniq<sirius::exec::stream_source_bind_data>(1);
  if (name == "sirius_generate")
    return duckdb::make_uniq<sirius::op::scan::generator::GenerateFunctionData>();
  return duckdb::make_uniq<duckdb::MultiFileBindData>();
}

duckdb::unique_ptr<duckdb::FunctionData> fake_bind(duckdb::ClientContext&,
                                                   duckdb::TableFunctionBindInput&,
                                                   duckdb::vector<duckdb::LogicalType>&,
                                                   duckdb::vector<duckdb::Identifier>&)
{
  return nullptr;
}
duckdb::unique_ptr<duckdb::MultiFileReader> fake_reader(duckdb::BoundTableFunction const&)
{
  return nullptr;
}
struct registry_test_generator : sirius::planner::sirius_physical_plan_generator {
  using sirius_physical_plan_generator::create_plan;
  using sirius_physical_plan_generator::sirius_physical_plan_generator;
};

/** One child process of the registry-trust case: how to start it and what the parent saw of it. */
struct registry_child {
  std::string phase;
  std::string executable;
  std::string filter;
  std::vector<sirius::test::child_process_environment::override> environment;

  std::filesystem::path output_path;
  std::chrono::steady_clock::time_point deadline;
  pid_t pid       = -1;
  bool running    = false;
  bool finished   = false;
  int spawn_error = 0;
  bool timed_out  = false;
  pid_t waited    = 0;
  int status      = 0;
  std::string output;
};

void start_registry_child(registry_child& child)
{
  // A new file under a name nobody can know before; output_path stays empty if it is not created.
  auto name =
    (std::filesystem::temp_directory_path() / "sirius_registry_trust_child_XXXXXX").string();
  auto const fd = ::mkstemp(name.data());
  if (fd < 0) {
    child.spawn_error = errno;
    return;
  }
  child.output_path = name;
  sirius::test::child_process_environment environment{child.environment};
  char* arguments[] = {child.executable.data(), child.filter.data(), nullptr};
  posix_spawn_file_actions_t actions;
  child.spawn_error = ::posix_spawn_file_actions_init(&actions);
  if (child.spawn_error == 0) {
    child.spawn_error = ::posix_spawn_file_actions_adddup2(&actions, fd, STDOUT_FILENO);
    if (child.spawn_error == 0)
      child.spawn_error = ::posix_spawn_file_actions_adddup2(&actions, fd, STDERR_FILENO);
    if (child.spawn_error == 0)
      child.spawn_error = ::posix_spawn_file_actions_addclose(&actions, fd);
    if (child.spawn_error == 0)
      child.spawn_error = ::posix_spawn(
        &child.pid, child.executable.c_str(), &actions, nullptr, arguments, environment.data());
    (void)::posix_spawn_file_actions_destroy(&actions);
  }
  (void)::close(fd);
  child.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  child.running  = child.spawn_error == 0;
}

void finish_registry_child(registry_child& child)
{
  std::ifstream input(child.output_path);
  std::ostringstream output;
  output << input.rdbuf();
  child.output = output.str();
  std::error_code ignored;
  std::filesystem::remove(child.output_path, ignored);
  child.running  = false;
  child.finished = true;
}

/**
 * Runs the children in list order, at most @p jobs at a time; with one job each child ends
 * before the next starts. Returns when every child is reaped.
 */
void run_registry_children(std::vector<registry_child>& children, std::size_t jobs)
{
  // Leaves no process behind when an exception ends the loop below.
  struct kill_running {
    std::vector<registry_child>& children;
    ~kill_running()
    {
      for (auto& child : children) {
        if (!child.running) continue;
        (void)::kill(child.pid, SIGKILL);
        while (::waitpid(child.pid, &child.status, 0) < 0 && errno == EINTR) {}
        std::error_code ignored;
        std::filesystem::remove(child.output_path, ignored);
      }
    }
  } guard{children};

  std::size_t next    = 0;
  std::size_t running = 0;
  while (next < children.size() || running > 0) {
    while (running < jobs && next < children.size()) {
      auto& child = children[next++];
      start_registry_child(child);
      if (child.running)
        ++running;
      else
        finish_registry_child(child);
    }
    bool reaped = false;
    for (auto& child : children) {
      if (!child.running) continue;
      // Wait for this pid only: the test process can own other children.
      child.waited = ::waitpid(child.pid, &child.status, WNOHANG);
      if (child.waited < 0 && errno == EINTR) continue;
      if (child.waited == 0) {
        if (std::chrono::steady_clock::now() < child.deadline) continue;
        (void)::kill(child.pid, SIGKILL);
        while (::waitpid(child.pid, &child.status, 0) < 0 && errno == EINTR) {}
        child.timed_out = true;
      }
      finish_registry_child(child);
      --running;
      reaped = true;
    }
    if (!reaped && running > 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}
}  // namespace

TEST_CASE("Read-view equality ignores independent evidence", "[scan][contracts]")
{
  auto base = file_view({"one.parquet"});
  std::vector<bound_read_view> views{base};
  for (int field = 0; field < 2; ++field) {
    for (int value = 0; value < 3; ++value) {
      auto view                      = file_view({"one.parquet"});
      auto evidence                  = std::make_shared<file_evidence_arrays>();
      evidence->size                 = {value == 2 ? 1024 : 512};
      evidence->size_present         = {static_cast<uint8_t>(field == 0 && value != 0)};
      evidence->etag                 = {field == 1 && value != 0 ? (value == 2 ? "v2" : "v1") : ""};
      view.evidence                  = std::move(evidence);
      view.transaction_id            = 100 + value;
      view.logical_selector_evidence = std::to_string(value);
      views.push_back(std::move(view));
    }
  }
  for (auto const& a : views) {
    for (auto const& b : views) {
      for (auto const& c : views) {
        REQUIRE(canonical_read_view_text(a) == canonical_read_view_text(b));
        REQUIRE(canonical_read_view_text(b) == canonical_read_view_text(c));
        REQUIRE(canonical_read_view_text(c) == canonical_read_view_text(a));
        REQUIRE(a.identity->fingerprint.hash == b.identity->fingerprint.hash);
      }
    }
  }
}

TEST_CASE("Read-view file inventory is a collision-safe multiset", "[scan][contracts]")
{
  auto a = file_view({"a|b", "'\n", ""});
  REQUIRE(canonical_read_view_text(a) == canonical_read_view_text(file_view({"", "'\n", "a|b"})));
  REQUIRE(canonical_read_view_text(a) !=
          canonical_read_view_text(file_view({"a|b", "'\n", "", ""})));
  REQUIRE(canonical_read_view_text(file_view({"a", "b"})) !=
          canonical_read_view_text(file_view({"a|b"})));
  REQUIRE(canonical_read_view_text(file_view({""})) != canonical_read_view_text(file_view({})));
  REQUIRE(canonical_read_view_text(file_view({"a", "b"})) !=
          canonical_read_view_text(file_view({"a"})));
  REQUIRE(canonical_read_view_text(file_view({std::string("a\0b", 3)})) !=
          canonical_read_view_text(file_view({"a"})));
}

TEST_CASE("Read-view path encoding preserves the length-delimited bytes", "[scan][contracts]")
{
  for (auto paths : std::vector<std::vector<std::string>>{{},
                                                          {""},
                                                          {"a", "b", "a"},
                                                          {std::string("a\0b", 3), "'\n", "|:"},
                                                          {std::string(9, 'a'),
                                                           std::string(10, 'b'),
                                                           std::string(99, 'c'),
                                                           std::string(100, 'd')}}) {
    auto view = file_view(paths);
    std::sort(paths.begin(), paths.end());
    // file_view always uses the same source, schema, and selector. Derive the
    // fixed header/tail from the empty inventory and encode the paths independently.
    auto empty = canonical_read_view_text(file_view({}));
    // Use the known variant index and locate its following count without relying on
    // delimiter searches inside arbitrary path bytes.
    auto empty_identity = file_view({}).identity;
    auto encode_number  = [](std::size_t value) {
      auto digits = std::to_string(value);
      return "u" + std::to_string(digits.size()) + ":" + digits;
    };
    auto source_prefix = std::string("v18:sirius.read-view.1s12:read_parquet") +
                         encode_number(static_cast<uint8_t>(source_kind::parquet_local)) +
                         "s22:duckdb.read_parquet.v1" +
                         encode_number(empty_identity->data_view.index());
    REQUIRE(empty.starts_with(source_prefix + encode_number(0)));
    auto expected = source_prefix + encode_number(paths.size());
    for (auto const& path : paths) {
      expected += "p" + std::to_string(path.size()) + ":";
      expected += path;
    }
    expected += empty.substr(source_prefix.size() + encode_number(0).size());
    CHECK(canonical_read_view_text(view) == expected);
  }
}

TEST_CASE("Read-view identity changes with bound schema", "[scan][contracts]")
{
  auto base = file_view({"a"});
  REQUIRE(canonical_read_view_text(base) !=
          canonical_read_view_text(file_view({"a"}, "", {duckdb::LogicalType::BIGINT})));
  REQUIRE(
    canonical_read_view_text(base) !=
    canonical_read_view_text(file_view({"a"}, "", {duckdb::LogicalType::INTEGER}, {"renamed"})));
}

TEST_CASE("Parquet identity includes bound explicit cardinality but not optimizer estimates",
          "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto const parquet =
    std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/integration/data/parquet/lineitem.parquet";

  auto plan_100 =
    con.ExtractPlan("SELECT * FROM read_parquet('" + parquet + "', explicit_cardinality=100)");
  auto& get_100        = first_get(*plan_100);
  auto const bound_100 = capture_bound_read_view(get_100, *con.context);
  CHECK(bound_100.metrics.file_count == 1);
  CHECK(bound_100.metrics.canonical_capacity >= canonical_read_view_text(bound_100).size() + 1);
  CHECK(bound_100.metrics.evidence_capacity > 0);
  CHECK(bound_100.metrics.transient_path_capacity >= parquet.size() + 1);
  CHECK(bound_100.metrics.sort_index_capacity == 0);

  // An optimizer estimate is consumption/planning state, not part of the bound
  // read options. Changing it alone must leave the identity stable.
  ++get_100.estimated_cardinality;
  auto const reestimated_100 = capture_bound_read_view(get_100, *con.context);
  CHECK(canonical_read_view_text(bound_100) == canonical_read_view_text(reestimated_100));

  // explicit_cardinality is different: DuckDB serializes it as a bound parquet
  // option, so it must remain part of the read identity.
  auto plan_200 =
    con.ExtractPlan("SELECT * FROM read_parquet('" + parquet + "', explicit_cardinality=200)");
  auto const bound_200 = capture_bound_read_view(first_get(*plan_200), *con.context);
  CHECK(canonical_read_view_text(bound_100) != canonical_read_view_text(bound_200));
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Parquet captures preserve sorted evidence and independent inventories",
          "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto const parquet =
    std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/integration/data/parquet/lineitem.parquet";
  auto plan  = con.ExtractPlan("SELECT * FROM read_parquet('" + parquet + "')");
  auto& get  = first_get(*plan);
  auto& bind = get.bind_data->Cast<duckdb::MultiFileBindData>();

  duckdb::vector<duckdb::OpenFileInfo> files;
  for (int i = 0; i < 3; ++i) {
    duckdb::OpenFileInfo file(std::string(100, static_cast<char>('a' + i)));
    if (i != 1) {
      file.extended_info       = duckdb::make_shared_ptr<duckdb::ExtendedOpenFileInfo>();
      auto& options            = file.extended_info->options;
      options["file_size"]     = duckdb::Value::BIGINT(100 + i);
      options["last_modified"] = duckdb::Value::TIMESTAMP(duckdb::timestamp_t(200 + i));
      options["etag"]          = duckdb::Value(std::string(50, static_cast<char>('x' + i)));
    }
    files.push_back(std::move(file));
  }
  std::vector<std::string> paths{files[0].path, files[1].path, files[2].path};
  std::vector<int> order{0, 1, 2};
  bound_read_view previous;
  do {
    duckdb::vector<duckdb::OpenFileInfo> shuffled;
    for (auto i : order)
      shuffled.push_back(files[i]);
    bind.file_list = duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(std::move(shuffled));
    auto resolved  = sirius::planner::resolve_parquet_scan_file_paths(
      get.function.GetName().GetIdentifierName(), get.bind_data.get(), get.parameters);
    REQUIRE(resolved.size() == order.size());
    for (std::size_t i = 0; i < order.size(); ++i)
      CHECK(resolved[i] == paths[order[i]]);
    // Resolving the candidate's paths must not move from the actual bound inventory.
    CHECK(sirius::planner::resolve_parquet_scan_file_paths(
            get.function.GetName().GetIdentifierName(), get.bind_data.get(), get.parameters) ==
          resolved);
    auto view     = capture_bound_read_view(get, *con.context);
    auto expected = make_bound_read_identity(*view.identity, paths);
    CHECK(view.identity->fingerprint.canonical == expected->fingerprint.canonical);
    CHECK(view.identity->fingerprint.hash == expected->fingerprint.hash);
    REQUIRE(view.evidence);
    CHECK(view.evidence->size == std::vector<int64_t>{100, 0, 102});
    CHECK(view.evidence->last_modified == std::vector<int64_t>{200, 0, 202});
    CHECK(view.evidence->size_present == std::vector<uint8_t>{1, 0, 1});
    CHECK(view.evidence->last_modified_present == std::vector<uint8_t>{1, 0, 1});
    CHECK(view.evidence->etag ==
          std::vector<std::string>{std::string(50, 'x'), "", std::string(50, 'z')});
    CHECK(view.depth == evidence_depth::path_size_and_tag);
    if (std::is_sorted(order.begin(), order.end())) {
      CHECK(view.metrics.sort_index_capacity == 0);
    } else {
      CHECK(view.metrics.sort_index_capacity == 3 * sizeof(std::size_t));
    }
    if (previous.identity) {
      CHECK(previous.identity.get() != view.identity.get());
      CHECK(previous.evidence.get() != view.evidence.get());
    }
    previous = std::move(view);
  } while (std::next_permutation(order.begin(), order.end()));

  // ExtendedOpenFileInfo is shared by the snapshot; captured evidence must still own its tags.
  files[0].extended_info->options["etag"] = duckdb::Value("changed");
  auto changed                            = capture_bound_read_view(get, *con.context);
  CHECK(changed.evidence->etag[0] == "changed");
  CHECK(previous.evidence->etag[0] == std::string(50, 'x'));
  CHECK(previous.identity->fingerprint == changed.identity->fingerprint);

  // Duplicate paths remain a multiset, and a later capture cannot reuse an old inventory.
  files.push_back(files[0]);
  bind.file_list = duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(files);
  paths.push_back(paths[0]);
  auto duplicate = capture_bound_read_view(get, *con.context);
  CHECK(duplicate.metrics.file_count == 4);
  CHECK(duplicate.evidence->size == std::vector<int64_t>{100, 100, 0, 102});
  CHECK(duplicate.identity->fingerprint ==
        make_bound_read_identity(*duplicate.identity, paths)->fingerprint);
  CHECK_FALSE(duplicate.identity->fingerprint == previous.identity->fingerprint);

  // Modification times are retained evidence, but do not establish tag availability.
  for (bool has_size : {false, true}) {
    CAPTURE(has_size);
    duckdb::OpenFileInfo file("timestamp.parquet");
    file.extended_info = duckdb::make_shared_ptr<duckdb::ExtendedOpenFileInfo>();
    auto& options      = file.extended_info->options;
    if (has_size) { options["file_size"] = duckdb::Value::BIGINT(100); }
    bind.file_list = duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(
      duckdb::vector<duckdb::OpenFileInfo>{file});
    auto const without_timestamp = capture_bound_read_view(get, *con.context);

    options["last_modified"]  = duckdb::Value::TIMESTAMP(duckdb::timestamp_t(200));
    auto const with_timestamp = capture_bound_read_view(get, *con.context);
    REQUIRE(with_timestamp.evidence);
    CHECK(with_timestamp.evidence->last_modified == std::vector<int64_t>{200});
    CHECK(with_timestamp.evidence->last_modified_present == std::vector<uint8_t>{1});
    CHECK(with_timestamp.evidence->etag == std::vector<std::string>{""});
    CHECK(with_timestamp.depth ==
          (has_size ? evidence_depth::path_and_size : evidence_depth::path));
    CHECK(with_timestamp.depth == without_timestamp.depth);
    CHECK(with_timestamp.identity->fingerprint == without_timestamp.identity->fingerprint);
  }

  bind.file_list =
    duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(duckdb::vector<duckdb::OpenFileInfo>{});
  auto empty = capture_bound_read_view(get, *con.context);
  CHECK(empty.metrics.file_count == 0);
  CHECK(empty.metrics.sort_index_capacity == 0);
  CHECK(empty.evidence->size.empty());
  CHECK(empty.identity->fingerprint == make_bound_read_identity(*empty.identity, {})->fingerprint);
  CHECK(empty.replay_policy.permits_cpu_replay);
  bind.file_list =
    duckdb::make_shared_ptr<duckdb::SimpleMultiFileList>(duckdb::vector<duckdb::OpenFileInfo>{
      duckdb::OpenFileInfo("local.parquet"), duckdb::OpenFileInfo("S3://bucket/hidden.parquet")});
  auto remote = capture_bound_read_view(get, *con.context);
  CHECK_FALSE(remote.replay_policy.permits_cpu_replay);
  CHECK(remote.replay_policy.reason == "s3");
  CHECK(remote.replay_policy.source == sirius::transparent::byte_source_class::sirius_owned_s3);
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Native read-view identity includes catalog schema and table incarnation",
          "[scan][contracts]")
{
  auto make = [](duckdb::idx_t catalog_oid, std::string schema, duckdb::idx_t table_oid) {
    bound_read_identity identity;
    identity.source = {"seq_scan", source_kind::duckdb_native, "duckdb.seq_scan.v1"};
    identity.data_view =
      native_table_identity{"db", catalog_oid, std::move(schema), "t", table_oid, "db.db"};
    identity.bound_types = {duckdb::LogicalType::INTEGER};
    identity.bound_names = {"id"};
    bound_read_view view;
    view.identity = make_bound_read_identity(std::move(identity), {});
    return canonical_read_view_text(view);
  };
  REQUIRE(make(1, "main", 2) != make(2, "main", 2));
  REQUIRE(make(1, "main", 2) != make(1, "other", 2));
  REQUIRE(make(1, "main", 2) != make(1, "main", 3));
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Native connector certifies type before storage metadata",
                 "[scan][certificate][integration]")
{
  run_ok("CREATE TABLE scan_certified_native(i INTEGER)");
  run_ok("CREATE TEMP TABLE scan_unqualified_native(v DECIMAL(38,2))");
  run_ok("CHECKPOINT");
  run_ok("SET gpu_execution=false");
  run_ok("BEGIN TRANSACTION READ ONLY");

  auto certify = [&](std::string const& table) {
    auto logical = con->ExtractPlan("SELECT * FROM " + table);
    REQUIRE(logical);
    registry_test_generator generator(*con->context);
    auto physical = generator.create_plan(first_get(*logical));
    REQUIRE(physical);
    REQUIRE(physical->type == sirius::op::SiriusPhysicalOperatorType::TABLE_SCAN);
    auto& scan = physical->Cast<sirius::op::sirius_physical_table_scan>();
    auto const* connector =
      sirius::planner::lookup_connector(scan.function, scan.bind_data.get(), *con->context);
    REQUIRE(connector);
    REQUIRE(connector->certify);
    return connector->certify({}, scan, *con->context, generator.contract_provenance);
  };

  auto supported = certify("scan_certified_native");
  CHECK(supported.verdict == eligibility_verdict::supported);
  REQUIRE(supported.storage_version);
  CHECK(*supported.storage_version >= static_cast<uint64_t>(duckdb::StorageVersion::V0_10_2));
  CHECK(*supported.storage_version <= static_cast<uint64_t>(duckdb::StorageVersion::V2_0_0));
  CHECK(supported.later_checks.test(static_cast<std::size_t>(later_check::segments_per_range)));
  CHECK(supported.later_checks.test(static_cast<std::size_t>(later_check::matrix_per_range)));

  auto rejected = certify("scan_unqualified_native");
  CHECK(rejected.verdict == eligibility_verdict::unsupported);
  CHECK(rejected.reason == verdict_reason::native_type_decimal128);
  CHECK(rejected.reason_text.find("DECIMAL128") != std::string::npos);
  run_ok("ROLLBACK");
}

TEST_CASE("Scan registry verifies all seven catalog functions", "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("LOAD iceberg")->HasError());
  REQUIRE_FALSE(con.Query("CREATE TEMP TABLE registry_native(id INTEGER)")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto native      = con.ExtractPlan("SELECT * FROM registry_native");
  auto& native_get = first_get(*native);
  REQUIRE(sirius::planner::lookup_connector(native_get, *con.context));

  std::set<std::string> names;
  for (auto const& entry : sirius::planner::registered_connectors()) {
    names.insert(entry.function_name);
    if (entry.function_name == "sirius_stream_source" || entry.function_name == "sirius_generate") {
      CHECK(entry.certify == nullptr);
    } else {
      CHECK(entry.certify != nullptr);
    }
  }
  REQUIRE(names == std::set<std::string>{"seq_scan",
                                         "parquet_scan",
                                         "read_parquet",
                                         "sirius_read_parquet",
                                         "iceberg_scan",
                                         "sirius_stream_source",
                                         "sirius_generate"});
  for (auto const& name : names) {
    auto& catalog_entry = duckdb::Catalog::GetSystemCatalog(*con.context)
                            .GetEntry<duckdb::TableFunctionCatalogEntry>(
                              *con.context, DEFAULT_SCHEMA, duckdb::Identifier(name));
    for (auto const& registered_function : catalog_entry.functions.functions) {
      duckdb::BoundTableFunction function(registered_function);
      duckdb::unique_ptr<duckdb::FunctionData> bind;
      if (name == "seq_scan") {
        bind = native_get.bind_data->Copy();
      } else if (name == "sirius_read_parquet") {
        bind = duckdb::make_uniq<duckdb::SiriusReadParquetBindData>("s3://bucket/a.parquet", 1);
      } else if (name == "sirius_stream_source") {
        bind = duckdb::make_uniq<sirius::exec::stream_source_bind_data>(1);
      } else if (name == "sirius_generate") {
        bind = duckdb::make_uniq<sirius::op::scan::generator::GenerateFunctionData>();
      } else {
        bind = duckdb::make_uniq<duckdb::MultiFileBindData>();
      }
      duckdb::LogicalGet get(duckdb::TableIndex(1), function, std::move(bind), {}, {});
      REQUIRE(sirius::planner::lookup_connector(get, *con.context));
      get.function.function = fake_scan;
      REQUIRE_FALSE(sirius::planner::lookup_connector(get, *con.context));
      get.function      = function;
      get.function.bind = fake_bind;
      REQUIRE_FALSE(sirius::planner::lookup_connector(get, *con.context));
      get.function                       = function;
      get.function.get_multi_file_reader = fake_reader;
      REQUIRE_FALSE(sirius::planner::lookup_connector(get, *con.context));
      get.function           = function;
      auto altered           = *function.GetDefinition();
      altered.GetSignature() = duckdb::FunctionSignature(
        {duckdb::LogicalType::BLOB, duckdb::LogicalType::BLOB}, duckdb::LogicalType::TABLE);
      get.function = duckdb::BoundTableFunction(altered);
      REQUIRE_FALSE(sirius::planner::lookup_connector(get, *con.context));
      get.function = function;
      get.bind_data.reset();
      REQUIRE_FALSE(sirius::planner::lookup_connector(get, *con.context));
    }
  }
  native_get.function.SetName("unregistered_test_scan");
  REQUIRE_FALSE(sirius::planner::lookup_connector(native_get, *con.context));
  registry_test_generator generator(*con.context);
  REQUIRE_THROWS_WITH(generator.create_plan(native_get),
                      Catch::Matchers::ContainsSubstring(
                        "Table function 'unregistered_test_scan' is not supported in Sirius"));

  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Scan consumption fields do not alter read identity", "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto const parquet =
    std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/integration/data/parquet/nation.parquet";
  auto first =
    con.ExtractPlan("SELECT n_name FROM read_parquet('" + parquet + "') WHERE n_nationkey > 5");
  auto second = con.ExtractPlan("SELECT n_regionkey FROM read_parquet('" + parquet +
                                "') WHERE n_nationkey < 10");
  auto& a     = first_get(*first);
  auto& b     = first_get(*second);
  REQUIRE(a.GetColumnIds() != b.GetColumnIds());
  REQUIRE(a.types != b.types);
  REQUIRE(a.table_filters.HasFilters());
  REQUIRE(b.table_filters.HasFilters());
  REQUIRE_FALSE(a.table_filters.Equals(b.table_filters));
  auto const first_view  = capture_bound_read_view(a, *con.context);
  auto const second_view = capture_bound_read_view(b, *con.context);
  REQUIRE(first_view.identity != second_view.identity);
  CHECK(canonical_read_view_text(first_view) == canonical_read_view_text(second_view));
  CHECK(first_view.identity->fingerprint == second_view.identity->fingerprint);
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Parquet plan copies preserve the pruned bound file inventory",
          "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  sirius::test::scratch_dir files("hive_plan_copy");
  for (auto const* partition : {"part=2", "part=3"}) {
    auto const directory = files.path() / partition;
    std::filesystem::create_directories(directory);
    auto const path = sirius::test::sql_literal((directory / "data.parquet").string());
    REQUIRE_FALSE(
      con.Query("COPY (SELECT 1::INTEGER AS id) TO " + path + " (FORMAT PARQUET)")->HasError());
  }
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto const path = sirius::test::sql_literal((files.path() / "part=*" / "data.parquet").string());
  auto plan       = con.ExtractPlan("SELECT sum(id) FROM read_parquet(" + path +
                              ", hive_partitioning=true) WHERE part=2");
  auto& original  = first_get(*plan);
  auto& original_bind = original.bind_data->Cast<duckdb::MultiFileBindData>();
  REQUIRE(original_bind.file_list->GetTotalFileCount() == 1);
  auto copy         = sirius::transparent::copy_logical_plan(*plan, *con.context);
  auto& copied      = first_get(*copy);
  auto& copied_bind = copied.bind_data->Cast<duckdb::MultiFileBindData>();
  CHECK(copied_bind.file_list.get() != original_bind.file_list.get());
  CHECK(copied_bind.file_list->GetTotalFileCount() == 1);
  CHECK(canonical_read_view_text(capture_bound_read_view(original, *con.context)) ==
        canonical_read_view_text(capture_bound_read_view(copied, *con.context)));
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

// A copy binds the scan to the first file it was bound to, not to its wildcard again: the
// directory is not listed a second time, so a file that appeared in it since is not seen.
TEST_CASE("Parquet plan copies bind the scan's first file in place of its wildcard",
          "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  sirius::test::scratch_dir files("wildcard_plan_copy");
  for (auto const* name : {"b.parquet", "c.parquet", "d.parquet"}) {
    auto const path = sirius::test::sql_literal((files.path() / name).string());
    REQUIRE_FALSE(
      con.Query("COPY (SELECT 1::INTEGER AS id) TO " + path + " (FORMAT PARQUET)")->HasError());
  }
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto const wildcard = (files.path() / "*.parquet").string();
  auto plan           = con.ExtractPlan("SELECT sum(id) FROM read_parquet(" +
                              sirius::test::sql_literal(wildcard) + ")");
  auto& original      = first_get(*plan);
  auto& original_bind = original.bind_data->Cast<duckdb::MultiFileBindData>();
  REQUIRE(original_bind.file_list->GetTotalFileCount() == 3);

  // Sorts before the bound files and has another type for the column: a bind of the wildcard
  // would read the schema here and refuse the copy.
  auto other      = sirius::test::g_shared_env->make_connection();
  auto const late = sirius::test::sql_literal((files.path() / "a.parquet").string());
  REQUIRE_FALSE(
    other.Query("COPY (SELECT 'x'::VARCHAR AS id) TO " + late + " (FORMAT PARQUET)")->HasError());

  auto copy         = sirius::transparent::copy_logical_plan(*plan, *con.context);
  auto& copied      = first_get(*copy);
  auto& copied_bind = copied.bind_data->Cast<duckdb::MultiFileBindData>();
  CHECK(copied_bind.file_list->GetTotalFileCount() == 3);
  CHECK(copied.returned_types == original.returned_types);
  // Both plans still name the wildcard.
  REQUIRE(original.parameters.size() == 1);
  REQUIRE(copied.parameters.size() == 1);
  CHECK(original.parameters[0].ToString() == wildcard);
  CHECK(copied.parameters[0].ToString() == wildcard);
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Parquet byte-length expressions stay on GPU",
                 "[scan][contracts][integration][scalar_pushdown]")
{
  auto const parquet =
    std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/integration/data/parquet/nation.parquet";
  compare_gpu_vs_cpu("SELECT sum(strlen(n_name)) FROM read_parquet('" + parquet + "')");
}

TEST_CASE("Parquet byte-length pushdown declines during planning",
          "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con       = sirius::test::g_shared_env->make_connection();
  auto& disabled = duckdb::DBConfig::GetConfig(*con.context).options.disabled_optimizers;
  struct restore_optimizers {
    std::set<duckdb::OptimizerType>& target;
    std::set<duckdb::OptimizerType> saved;
    ~restore_optimizers() { target.swap(saved); }
  } restore{disabled, disabled};
  disabled.erase(duckdb::OptimizerType::SCALAR_FN_PUSHDOWN);
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto const parquet =
    std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/integration/data/parquet/nation.parquet";
  auto plan = con.ExtractPlan("SELECT sum(strlen(n_name)) FROM read_parquet('" + parquet + "')");
  auto& get = first_get(*plan);
  REQUIRE(get.has_pushed_projection);
  registry_test_generator generator(*con.context);
  CHECK_THROWS_WITH(generator.create_plan(get),
                    Catch::Matchers::ContainsSubstring("Expressions pushed into a scan"));
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Multi-column Hive predicates decline during planning",
          "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  sirius::test::scratch_dir files("hive_multicolumn");
  for (auto const* partition : {"part=2", "part=3"}) {
    auto const directory = files.path() / partition;
    std::filesystem::create_directories(directory);
    auto const path = sirius::test::sql_literal((directory / "data.parquet").string());
    REQUIRE_FALSE(
      con.Query("COPY (SELECT range::BIGINT AS id FROM range(4)) TO " + path + " (FORMAT PARQUET)")
        ->HasError());
  }
  auto const path = sirius::test::sql_literal((files.path() / "part=*" / "data.parquet").string());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto plan = con.ExtractPlan("SELECT * FROM read_parquet(" + path + ", hive_partitioning=true)");
  auto& get = first_get(*plan);
  REQUIRE(get.GetColumnIds().size() == 2);
  get.table_filters.PushMultiColumnFilter(duckdb::make_uniq<duckdb::ExpressionFilter>(
    duckdb::BoundComparisonExpression::Create(
      duckdb::ExpressionType::COMPARE_LESSTHAN,
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BIGINT, 0),
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BIGINT, 1)),
    duckdb::vector<duckdb::ProjectionIndex>{duckdb::ProjectionIndex(0),
                                            duckdb::ProjectionIndex(1)}));
  registry_test_generator generator(*con.context);
  CHECK_THROWS_WITH(generator.create_plan(get),
                    Catch::Matchers::ContainsSubstring("Hive partition columns"));
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Parquet identity captures bound file options", "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  sirius::test::scratch_dir files("bound_options");
  auto const directory = files.path() / "part=one";
  std::filesystem::create_directories(directory);
  auto const path = sirius::test::sql_literal((directory / "data.parquet").string());
  REQUIRE_FALSE(con.Query("COPY (SELECT 1 AS id) TO " + path + " (FORMAT PARQUET)")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  for (auto const* option : {"hive_partitioning", "union_by_name", "filename"}) {
    CAPTURE(option);
    auto capture = [&](bool enabled) {
      auto plan     = con.ExtractPlan("SELECT * FROM read_parquet(" + path + ", " + option + "=" +
                                  (enabled ? "true" : "false") + ")");
      auto original = capture_bound_read_view(first_get(*plan), *con.context);
      auto copy     = sirius::transparent::copy_logical_plan(*plan, *con.context);
      CHECK(canonical_read_view_text(original) ==
            canonical_read_view_text(capture_bound_read_view(first_get(*copy), *con.context)));
      return original;
    };
    auto const disabled = capture(false);
    auto const enabled  = capture(true);
    REQUIRE(disabled.identity != enabled.identity);
    CHECK(canonical_read_view_text(disabled) != canonical_read_view_text(enabled));
  }
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Logical scan copy retains table index and verified source",
          "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(
    con.Query("CREATE TEMP TABLE scan_copy_native(id INTEGER, value BIGINT)")->HasError());
  REQUIRE_FALSE(con.Query("INSERT INTO scan_copy_native VALUES (0, 1), (10, 2)")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto plan        = con.ExtractPlan("SELECT value FROM scan_copy_native WHERE id > 5");
  auto& get        = first_get(*plan);
  auto copy        = get.Copy(*con.context);
  auto& copied_get = copy->Cast<duckdb::LogicalGet>();
  REQUIRE(copied_get.table_index == get.table_index);
  REQUIRE(sirius::planner::lookup_connector(copied_get, *con.context));
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Physical scan lowering records its finalize generation",
          "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());

  auto const parquet =
    std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/integration/data/parquet/lineitem.parquet";
  auto logical = con.ExtractPlan("SELECT * FROM read_parquet('" + parquet + "')");
  registry_test_generator generator(*con.context,
                                    sirius::planner::scan_contract_provenance{std::nullopt, 77});
  REQUIRE(generator.create_plan(std::move(logical)) != nullptr);
  REQUIRE(generator.read_views->entries().size() == 1);
  CHECK_FALSE(generator.read_views->entries().front().window_id.has_value());
  CHECK(generator.read_views->entries().front().finalize_generation == 77);
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Physical stream lowering records its window without file checks",
          "[scan][contracts][shared_context][fw_s4]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());

  auto catalog = duckdb::make_shared_ptr<sirius::exec::stream_bind_catalog>();
  con.context->registered_state->Insert(sirius::exec::stream_bind_catalog::kStateKey, catalog);
  auto registered_catalog = sirius::exec::catalog_for(*con.context);
  registered_catalog->declare(
    1,
    sirius::exec::stream_input_binding{
      {"a"},
      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
      std::make_shared<cucascade::shared_data_repository>(),
      {0},
      nullptr});

  auto& entry = duckdb::Catalog::GetSystemCatalog(*con.context)
                  .GetEntry<duckdb::TableFunctionCatalogEntry>(
                    *con.context, DEFAULT_SCHEMA, "sirius_stream_source");
  duckdb::BoundTableFunction function(entry.functions.functions.front());
  duckdb::LogicalGet get(duckdb::TableIndex(1),
                         std::move(function),
                         duckdb::make_uniq<sirius::exec::stream_source_bind_data>(1),
                         {duckdb::LogicalType::INTEGER},
                         {"a"});
  get.SetColumnIds({duckdb::ColumnIndex(0)});
  get.estimated_cardinality = 1;

  registry_test_generator generator(*con.context,
                                    sirius::planner::scan_contract_provenance{{42}, 0});
  auto physical = generator.create_plan(get);
  REQUIRE(physical != nullptr);
  REQUIRE(physical->type == sirius::op::SiriusPhysicalOperatorType::STREAMING_SOURCE);
  auto const& source         = physical->Cast<sirius::op::sirius_physical_streaming_source>();
  auto const& contract_entry = source.read_views()->entry(source.contract_id());
  CHECK(contract_entry.window_id == 42);
  CHECK(contract_entry.finalize_generation == 0);
  CHECK(contract_entry.eligibility.later_checks.none());
  CHECK_FALSE(contract_entry.contract.view->replay_policy.permits_cpu_replay);
  CHECK(contract_entry.contract.view->replay_policy.reason == "stream");
  REQUIRE(contract_entry.contract.predicates.static_filter_fingerprint.empty());
  sirius::pipeline::pipeline_build_context build_context(nullptr);
  auto pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(build_context);
  sirius::pipeline::sirius_pipeline_build_state state;
  state.set_pipeline_source(*pipeline, *physical);
  sirius::pipeline::pipeline_conversion_result result{{pipeline}, {}, 1};
  for (auto const& dump : {sirius::pipeline::dump_pipeline_conversion_result(result),
                           sirius::pipeline::dump_pipeline_schedule_raw(result)}) {
    CHECK(dump.find(
            "pushdown_mode=none fingerprint=- scan_cpu_replay=forbidden scan_replay_veto=stream") !=
          std::string::npos);
    CHECK(dump.find("plan_cpu_replay=forbidden veto=stream") != std::string::npos);
  }
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Canonical values distinguish NULL empty text and logical type", "[scan][contracts]")
{
  REQUIRE(canonical_value_text(duckdb::Value(duckdb::LogicalType::VARCHAR)) !=
          canonical_value_text(duckdb::Value("")));
  REQUIRE(canonical_value_text(duckdb::Value(duckdb::LogicalType::VARCHAR)) !=
          canonical_value_text(duckdb::Value(duckdb::LogicalType::INTEGER)));
  auto first  = file_view({"a"}).identity->fingerprint;
  auto second = file_view({"b"}).identity->fingerprint;
  second.hash = first.hash;
  REQUIRE_FALSE(first == second);
}

TEST_CASE("Dropping and recreating a native table changes read identity",
          "[scan][contracts][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  auto identity = [&] {
    REQUIRE_FALSE(con.Query("BEGIN")->HasError());
    auto plan = con.ExtractPlan("SELECT * FROM recreated_native");
    auto view = capture_bound_read_view(first_get(*plan), *con.context);
    REQUIRE_FALSE(con.Query("COMMIT")->HasError());
    return view;
  };
  REQUIRE_FALSE(con.Query("CREATE TEMP TABLE recreated_native(id INTEGER)")->HasError());
  auto before = identity();
  REQUIRE_FALSE(con.Query("DROP TABLE recreated_native")->HasError());
  REQUIRE_FALSE(con.Query("CREATE TEMP TABLE recreated_native(id INTEGER)")->HasError());
  auto after = identity();
  CHECK(std::get<native_table_identity>(before.identity->data_view).table_oid !=
        std::get<native_table_identity>(after.identity->data_view).table_oid);
  CHECK_FALSE(before.identity->fingerprint == after.identity->fingerprint);
}

TEST_CASE("Scan reference resolution remembers unavailable definitions",
          "[scan][contracts][reference_cache]")
{
  sirius::planner::detail::connector_reference_cache cache;
  int host{};
  unsigned calls = 0;
  auto resolve   = [&] {
    ++calls;
    // A missing host export yields no definition. A later candidate or catalog change
    // must not cause another factory lookup or acquire trust through the empty cache.
    if (calls == 1) return duckdb::vector<duckdb::TableFunction>{};
    return duckdb::vector<duckdb::TableFunction>{duckdb::TableScanFunction::GetFunction()};
  };
  for (unsigned lookup = 0; lookup < 3; ++lookup) {
    CHECK(cache.get_or_resolve(&host, resolve).empty());
  }
  CHECK(calls == 1);
}

TEST_CASE("Extension bootstrap can publish after unavailable scan references",
          "[scan][contracts][reference_cache]")
{
  sirius::planner::detail::connector_reference_cache cache;
  int host{};
  unsigned calls   = 0;
  auto unavailable = [&] {
    ++calls;
    return duckdb::vector<duckdb::TableFunction>{};
  };
  REQUIRE(cache.get_or_resolve(&host, unavailable).empty());
  cache.publish(&host, {});
  REQUIRE(cache.get_or_resolve(&host, unavailable).empty());
  CHECK(calls == 1);

  auto trusted = duckdb::TableScanFunction::GetFunction();
  cache.publish(&host, {trusted});
  auto const& references = cache.get_or_resolve(&host, unavailable);
  REQUIRE(references.size() == 1);
  CHECK(references.front().function == trusted.function);
  CHECK(cache.has_verified_functions(&host));
  CHECK(calls == 1);
}

TEST_CASE("Scan reference resolution publishes only complete results",
          "[scan][contracts][reference_cache]")
{
  sirius::planner::detail::connector_reference_cache cache;
  int host{};
  CHECK_THROWS_AS(cache.get_or_resolve(&host,
                                       []() -> duckdb::vector<duckdb::TableFunction> {
                                         throw std::runtime_error("factory unavailable");
                                       }),
                  std::runtime_error);
  CHECK_FALSE(cache.has_verified_functions(&host));

  unsigned calls = 0;
  auto trusted   = duckdb::TableScanFunction::GetFunction();
  auto resolve   = [&] {
    ++calls;
    return duckdb::vector<duckdb::TableFunction>{trusted};
  };
  for (unsigned lookup = 0; lookup < 3; ++lookup) {
    auto const& references = cache.get_or_resolve(&host, resolve);
    REQUIRE(references.size() == 1);
    CHECK(references.front().function == trusted.function);
  }
  CHECK(calls == 1);
}

TEST_CASE("Scan references are isolated between DuckDB hosts", "[scan][contracts][reference_cache]")
{
  sirius::planner::detail::connector_reference_cache cache;
  int embedded, external;
  auto const embedded_first = GENERATE(true, false);
  auto* first               = embedded_first ? &embedded : &external;
  auto* second              = embedded_first ? &external : &embedded;
  auto trusted              = duckdb::TableScanFunction::GetFunction();
  unsigned calls            = 0;
  auto unavailable          = [&] {
    ++calls;
    return duckdb::vector<duckdb::TableFunction>{};
  };
  REQUIRE(cache.get_or_resolve(first, unavailable).empty());
  auto const& references =
    cache.get_or_resolve(second, [&] { return duckdb::vector<duckdb::TableFunction>{trusted}; });
  REQUIRE(references.size() == 1);
  CHECK(references.front().function == trusted.function);
  CHECK(cache.get_or_resolve(first, unavailable).empty());
  CHECK_FALSE(cache.has_verified_functions(first));
  CHECK(cache.has_verified_functions(second));
  CHECK(calls == 1);

  // An extension bootstrap publishes only to the host that loaded it.
  cache.publish(first, {trusted});
  cache.publish(second, {});
  CHECK(cache.has_verified_functions(first));
  CHECK_FALSE(cache.has_verified_functions(second));
  CHECK(cache.get_or_resolve(second, unavailable).empty());
  CHECK(calls == 1);
}

TEST_CASE("Scan registry rejects registered replacements before or after first lookup",
          "[scan][contracts][isolated_context]")
{
  auto const config = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "config" /
                      "data" / "configurator.yaml";
  REQUIRE(std::filesystem::is_regular_file(config));
  auto const extension = sirius::test::loadable_extension_path();
  if (extension.empty())
    WARN("Set SIRIUS_EXTENSION_PATH to include dynamic scan-registration checks.");
  else
    REQUIRE(std::filesystem::is_regular_file(extension));
  std::vector<registry_child> children;
  for (auto const* phase : {"cold",
                            "warm",
                            "cold_same",
                            "warm_same",
                            "cold_init_global",
                            "cold_init_local",
                            "cold_serialize",
                            "cold_deserialize",
                            "warm_init_global",
                            "warm_init_local",
                            "warm_serialize",
                            "warm_deserialize",
                            "cold_nested_scan",
                            "warm_nested_scan",
                            "cold_nested_settings",
                            "warm_nested_settings",
                            "preload_init_global",
                            "preload_init_local",
                            "preload_serialize",
                            "preload_deserialize",
                            "preload_dynamic_init_global",
                            "preload_dynamic_init_local",
                            "preload_dynamic_serialize",
                            "preload_dynamic_deserialize",

                            "preload",
                            "preload_dynamic",
                            "iceberg_first",
                            "iceberg_first_same",
                            "iceberg_last",
                            "iceberg_first_dynamic",
                            "iceberg_last_dynamic",
                            "iceberg_unavailable",
                            "iceberg_disabled"}) {
    INFO(phase);
    if (extension.empty() && std::string_view(phase).find("dynamic") != std::string_view::npos)
      continue;
    bool const iceberg   = std::string_view(phase).starts_with("iceberg_");
    bool const preload   = iceberg || std::string_view(phase).starts_with("preload");
    bool const dynamic   = std::string_view(phase).find("dynamic") != std::string_view::npos;
    auto executable_path = std::filesystem::read_symlink("/proc/self/exe");
    if (dynamic) executable_path = executable_path.parent_path() / "sirius_extension_host";
    REQUIRE(std::filesystem::is_regular_file(executable_path));
    registry_child child;
    child.phase      = phase;
    child.executable = executable_path.string();
    child.filter     = iceberg   ? "Iceberg trust bootstrap load order child"
                       : preload ? "Scan registry rejects replacement before Sirius load child"
                                 : "Scan registry first lookup child";
    // The parent test process may leave integration.yaml in the environment after pausing its
    // shared database.  A child must not reserve that config's 50% GPU pool beside the parent;
    // callback verification needs only a small Sirius context.
    // One visible GPU: with two, a child's main() also builds the two-GPU environment, and four
    // children at a time do not fit its pools on the same devices.
    auto const* visible     = std::getenv("CUDA_VISIBLE_DEVICES");
    auto const visible_gpus = std::string_view(visible != nullptr ? visible : "0");
    child.environment       = {
      {"SIRIUS_REGISTRY_TRUST_PHASE", phase},
      {"SIRIUS_TEST_SHARED_CONFIG_OVERRIDE", config.string()},
      {"SIRIUS_REGISTRY_PRELOAD_CHILD", preload ? "1" : "0"},
      // The child's main() then builds no shared environment before its case asks for one.
      {"SIRIUS_TEST_CHILD_PROCESS", "1"},
      {"CUDA_VISIBLE_DEVICES", std::string(visible_gpus.substr(0, visible_gpus.find(',')))}};
    children.push_back(std::move(child));
  }

  // The state under test is per process, so four children run at a time.
  // SIRIUS_TEST_CHILD_JOBS=1 runs one after the other, to tell a failure that needs an overlap.
  std::size_t jobs = 4;
  if (auto const* value = std::getenv("SIRIUS_TEST_CHILD_JOBS"))
    jobs = static_cast<std::size_t>(std::max(1L, std::strtol(value, nullptr, 10)));
  run_registry_children(children, jobs);

  // Print every child's output before an assertion can end the case.
  for (auto const& child : children)
    std::cout << child.output;
  std::cout << std::flush;
  auto const results = std::ranges::count_if(children, &registry_child::finished);
  REQUIRE(results == std::ssize(children));
  for (auto const& child : children) {
    INFO(child.phase);
    INFO(child.output);
    REQUIRE(child.spawn_error == 0);
    REQUIRE_FALSE(child.timed_out);
    REQUIRE(child.waited == child.pid);
    REQUIRE(WIFEXITED(child.status));
    CHECK(WEXITSTATUS(child.status) == 0);
  }
}

TEST_CASE("Iceberg trust bootstrap load order child", "[.][registry_trust_child]")
{
  REQUIRE(sirius::test::g_shared_env == nullptr);
  auto const phase          = std::string(std::getenv("SIRIUS_REGISTRY_TRUST_PHASE"));
  bool const iceberg_first  = phase.find("last") == std::string::npos;
  bool const same_signature = phase.ends_with("_same");
  bool const unavailable    = phase.ends_with("_unavailable");
  bool const disabled       = phase.ends_with("_disabled");
  bool const trace          = std::getenv("SIRIUS_REGISTRY_IO_TRACE") != nullptr;
  auto marker               = [&](std::string const& value) {
    if (!trace) return;
    auto line = "REGISTRY_TRUST_BOOTSTRAP " + value + "\n";
    REQUIRE(::write(STDERR_FILENO, line.data(), line.size()) == static_cast<ssize_t>(line.size()));
  };

  duckdb::DBConfig config;
  config.options.load_extensions = false;
  config.SetOptionByName("allow_unsigned_extensions", duckdb::Value::BOOLEAN(true));
  duckdb::DuckDB database(nullptr, &config);
  duckdb::ExtensionHelper::LoadExtension(database, "parquet");
  duckdb::ExtensionHelper::LoadExtension(database, "core_functions");
  duckdb::Connection con(database);
  duckdb::ExtensionLoader loader(*database.instance, "iceberg_bootstrap_test");
  auto load_iceberg = [&] {
    marker("BEGIN iceberg_load");
    auto result = con.Query("LOAD iceberg");
    marker("END iceberg_load");
    INFO((result->HasError() ? result->GetError() : "loaded"));
    REQUIRE_FALSE(result->HasError());
  };
  auto load_sirius = [&] {
    setenv("SIRIUS_CONFIG_FILE", std::getenv("SIRIUS_TEST_SHARED_CONFIG_OVERRIDE"), 1);
    if (disabled)
      setenv("SIRIUS_DISABLE", "1", 1);
    else
      unsetenv("SIRIUS_DISABLE");
    marker("BEGIN sirius_load");
    database.LoadStaticExtension<duckdb::SiriusExtension>();
    marker("END sirius_load");
    REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  };

  if (iceberg_first)
    load_iceberg();
  else
    load_sirius();

  duckdb::TableFunction original;
  if (iceberg_first)
    original = *loader.GetTableFunction("iceberg_scan").functions.functions.front();
  auto replacement =
    same_signature ? original
                   : duckdb::TableFunction(
                       "iceberg_scan", {duckdb::LogicalType::INTEGER}, fake_scan, replacement_bind);
  replacement.function = fake_scan;
  if (same_signature) {
    duckdb::CreateTableFunctionInfo replace(replacement);
    replace.on_conflict = duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
    loader.RegisterFunction(std::move(replace));
  } else {
    loader.RegisterFunction(replacement);
  }

  if (!iceberg_first) {
    // Cache a real admission failure before Iceberg is loaded. The extension-load
    // bootstrap must then replace that empty result in both static and loadable Sirius.
    REQUIRE_FALSE(con.Query("SET gpu_execution=true")->HasError());
    REQUIRE_FALSE(con.Query("SET enable_duckdb_fallback=false")->HasError());
    auto rejected = con.Query("SELECT * FROM iceberg_scan(42)");
    INFO((rejected->HasError() ? rejected->GetError() : "unexpected admission"));
    REQUIRE(rejected->HasError());
    CHECK(rejected->GetError().find("unverified callbacks") != std::string::npos);
    REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  }

  // A missing trusted definition must stay unverified during lookup, even when the
  // library becomes locatable later; lookup may not retry cold initialization.
  auto info = duckdb::ExtensionManager::Get(*database.instance).GetExtensionInfo("iceberg");
  duckdb::ExtensionInstallInfo saved;
  if (unavailable) {
    REQUIRE(info);
    REQUIRE(info->install_info);
    saved                         = *info->install_info;
    info->install_info->mode      = duckdb::ExtensionInstallMode::NOT_INSTALLED;
    info->install_info->full_path = "/nonexistent/sirius-registry-bootstrap-test";
  }
  if (iceberg_first)
    load_sirius();
  else
    load_iceberg();
  if (unavailable) *info->install_info = saved;

  sirius::test::scoped_recording_log_sink logs;
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  duckdb::MultiFileBindData bind;
  {
    marker("BEGIN first_lookup");
    auto const* rejected = sirius::planner::lookup_connector(replacement, &bind, *con.context);
    marker("END first_lookup");
    CHECK_FALSE(rejected);
  }
  // Restore the standard overload when testing replacement of its exact signature.
  if (same_signature) {
    duckdb::CreateTableFunctionInfo restore(original);
    restore.on_conflict = duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
    loader.RegisterFunction(std::move(restore));
  }
  {
    for (auto const& function : loader.GetTableFunction("iceberg_scan").functions.functions) {
      if (function->function == fake_scan) continue;
      marker("BEGIN genuine_lookup");
      auto const* trusted = sirius::planner::lookup_connector(*function, &bind, *con.context);
      marker("END genuine_lookup");
      CHECK(static_cast<bool>(trusted) == (!unavailable && !disabled));
    }
  }
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
  {
    auto const records  = logs.records();
    auto const warnings = std::count_if(records.begin(), records.end(), [](auto const& record) {
      return record.level == sirius::log::level::warn &&
             record.message.find(
               "GPU scan source 'iceberg_scan' has no trusted reference definition") !=
               std::string::npos;
    });
    CHECK(warnings == (unavailable || disabled ? 1 : 0));
  }
  if (unavailable || disabled) return;

  // Exercise admission through the registered Sirius extension as well.
  REQUIRE_FALSE(con.Query("SET gpu_execution=true")->HasError());
  REQUIRE_FALSE(con.Query("SET enable_duckdb_fallback=false")->HasError());
  if (!same_signature) {
    auto rejected = con.Query("SELECT * FROM iceberg_scan(42)");
    INFO((rejected->HasError() ? rejected->GetError() : "unexpected admission"));
    REQUIRE(rejected->HasError());
    CHECK(rejected->GetError().find("unverified callbacks") != std::string::npos);
  }
  REQUIRE_FALSE(con.Query("SET sirius_test_inject_transparent_gpu_error='t6'")->HasError());
  auto const path =
    std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/integration/data/iceberg_snapshot_deletes";
  auto genuine = con.Query("SELECT sum(count) FROM iceberg_scan('" + path +
                           "', snapshot_from_id=9400000000000002)");
  INFO((genuine->HasError() ? genuine->GetError() : "missing injected error"));
  REQUIRE(genuine->HasError());
  CHECK(genuine->GetError().find("injected transparent GPU failure: t6") != std::string::npos);
}

TEST_CASE("Scan registry rejects replacement before Sirius load child", "[.][registry_trust_child]")
{
  REQUIRE(sirius::test::g_shared_env == nullptr);
  duckdb::DBConfig config;
  config.options.load_extensions = false;
  config.SetOptionByName("allow_unsigned_extensions", duckdb::Value::BOOLEAN(true));
  duckdb::DuckDB database(nullptr, &config);
  duckdb::ExtensionHelper::LoadExtension(database, "parquet");
  sirius::test::scratch_dir files("registry_preload");
  {
    duckdb::Connection setup(database);
    REQUIRE_FALSE(setup
                    .Query("COPY (SELECT 1::INTEGER AS i) TO " +
                           files.file_literal("input.parquet") + " (FORMAT PARQUET)")
                    ->HasError());
  }
  duckdb::ExtensionLoader loader(*database.instance, "registry_preload_test");
  auto original    = *loader.GetTableFunction("read_parquet").functions.functions.front();
  auto replacement = original;
  auto const phase = std::string(std::getenv("SIRIUS_REGISTRY_TRUST_PHASE"));
  replace_callback(replacement, phase);
  duckdb::CreateTableFunctionInfo info(replacement);
  info.on_conflict = duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
  loader.RegisterFunction(std::move(info));
  require_registered_callbacks(*loader.GetTableFunction("read_parquet").functions.functions.front(),
                               replacement);

  // Explicitly load Sirius only after the replacement is committed to the catalog.
  setenv("SIRIUS_CONFIG_FILE", std::getenv("SIRIUS_TEST_SHARED_CONFIG_OVERRIDE"), 1);
  unsetenv("SIRIUS_DISABLE");
  database.LoadStaticExtension<duckdb::SiriusExtension>();
  duckdb::Connection con(database);
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  if (phase.ends_with("init_global") || phase.ends_with("init_local")) {
    auto cpu = con.Query("SELECT * FROM read_parquet(" + files.file_literal("input.parquet") + ")");
    REQUIRE(cpu);
    REQUIRE(cpu->HasError());
    CHECK(cpu->GetError().find(phase.ends_with("init_global")
                                 ? "replacement global initializer"
                                 : "replacement local initializer") != std::string::npos);
  }
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  duckdb::MultiFileBindData bind;
  CHECK_FALSE(sirius::planner::lookup_connector(replacement, &bind, *con.context));
  auto plan =
    con.ExtractPlan("SELECT * FROM read_parquet(" + files.file_literal("input.parquet") + ")");
  auto& get = first_get(*plan);
  require_registered_callbacks(get.function, replacement);
  registry_test_generator generator(*con.context);
  CHECK_THROWS_WITH(generator.create_plan(get),
                    Catch::Matchers::ContainsSubstring("unverified callbacks"));
  REQUIRE_FALSE(con.Query("COMMIT")->HasError());
  REQUIRE_FALSE(con.Query("SET gpu_execution=true")->HasError());
  REQUIRE_FALSE(con.Query("SET enable_duckdb_fallback=false")->HasError());
  auto rejected =
    con.Query("SELECT i FROM read_parquet(" + files.file_literal("input.parquet") + ")");
  INFO((rejected->HasError() ? rejected->GetError() : "unexpected admission"));
  REQUIRE(rejected->HasError());
  CHECK(rejected->GetError().find("unverified callbacks") != std::string::npos);
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  duckdb::CreateTableFunctionInfo restore(original);
  restore.on_conflict = duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
  loader.RegisterFunction(std::move(restore));
  CHECK(sirius::planner::lookup_connector(original, &bind, *con.context));
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Scan registry first lookup child", "[.][registry_trust_child][shared_context]")
{
  auto const* phase = std::getenv("SIRIUS_REGISTRY_TRUST_PHASE");
  if (!phase) return;
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(con.Query("LOAD iceberg")->HasError());
  REQUIRE_FALSE(con.Query("CREATE TEMP TABLE replacement_native(id INTEGER)")->HasError());
  REQUIRE_FALSE(con.Query("INSERT INTO replacement_native VALUES (1)")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto native       = con.ExtractPlan("SELECT * FROM replacement_native");
  replacement_table = &first_get(*native).bind_data->Cast<duckdb::TableScanBindData>().table;
  duckdb::ExtensionLoader loader(*con.context->db, "registry_replacement_test");
  for (auto const& source : sirius::planner::registered_connectors()) {
    INFO(source.function_name);
    auto& catalog = duckdb::Catalog::GetSystemCatalog(*con.context);
    auto original = *catalog
                       .GetEntry<duckdb::TableFunctionCatalogEntry>(
                         *con.context, DEFAULT_SCHEMA, duckdb::Identifier(source.function_name))
                       .functions.functions.front();
    duckdb::unique_ptr<duckdb::FunctionData> bind;
    if (source.function_name == "seq_scan")
      bind = first_get(*native).bind_data->Copy();
    else if (source.function_name == "sirius_read_parquet")
      bind = duckdb::make_uniq<duckdb::SiriusReadParquetBindData>("s3://bucket/a.parquet", 1);
    else if (source.function_name == "sirius_stream_source")
      bind = duckdb::make_uniq<sirius::exec::stream_source_bind_data>(1);
    else if (source.function_name == "sirius_generate")
      bind = duckdb::make_uniq<sirius::op::scan::generator::GenerateFunctionData>();
    else
      bind = duckdb::make_uniq<duckdb::MultiFileBindData>();
    bool const nested = std::string_view(phase).find("nested_") != std::string_view::npos;
    auto const* wrapped =
      dynamic_cast<duckdb::TableFunctionMultiFileInfo const*>(original.function_info.get());
    if (nested && !wrapped) continue;
    if (std::string_view(phase).starts_with("warm"))
      REQUIRE(sirius::planner::lookup_connector(original, bind.get(), *con.context));
    if (nested || std::string_view(phase).ends_with("_same") ||
        std::string_view(phase).find("init_") != std::string_view::npos ||
        std::string_view(phase).ends_with("serialize")) {
      auto replacement = original;
      if (nested) {
        auto info = duckdb::make_shared_ptr<duckdb::TableFunctionMultiFileInfo>(wrapped->function,
                                                                                wrapped->settings);
        if (std::string_view(phase).ends_with("settings"))
          info->settings.supports_cast_map = !info->settings.supports_cast_map;
        else
          info->function.function = fake_scan;
        replacement.function_info = std::move(info);
      } else {
        replace_callback(replacement, phase);
      }
      duckdb::CreateTableFunctionInfo info(replacement);
      info.on_conflict = duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
      loader.RegisterFunction(std::move(info));
      auto registered = *catalog
                           .GetEntry<duckdb::TableFunctionCatalogEntry>(
                             *con.context, DEFAULT_SCHEMA, duckdb::Identifier(source.function_name))
                           .functions.functions.front();
      require_registered_callbacks(registered, replacement);
      CHECK_FALSE(sirius::planner::lookup_connector(registered, bind.get(), *con.context));
      CHECK_FALSE(sirius::planner::lookup_connector(original, bind.get(), *con.context));
      duckdb::CreateTableFunctionInfo restore(original);
      restore.on_conflict = duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
      loader.RegisterFunction(std::move(restore));
    } else {
      duckdb::TableFunction replacement(duckdb::Identifier(source.function_name),
                                        {duckdb::LogicalType::INTEGER},
                                        fake_scan,
                                        replacement_bind);
      loader.RegisterFunction(replacement);
      auto plan = con.ExtractPlan("SELECT * FROM " + source.function_name + "(42)");
      auto& get = first_get(*plan);
      REQUIRE(get.function.function == fake_scan);
      REQUIRE(source.bind_data_matches(get.bind_data.get()));
      CHECK_FALSE(sirius::planner::lookup_connector(get, *con.context));
      registry_test_generator generator(*con.context);
      CHECK_THROWS_WITH(generator.create_plan(get),
                        Catch::Matchers::ContainsSubstring("unverified callbacks"));
    }
    CHECK(sirius::planner::lookup_connector(original, bind.get(), *con.context));
  }
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
  replacement_table = nullptr;
}

TEST_CASE("Scan diagnostics distinguish pushdown from replay permission",
          "[scan][contracts][shared_context][fw_s4]")
{
  auto filtered = GENERATE(false, true);
  CAPTURE(filtered);
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  auto path =
    std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/integration/data/parquet/lineitem.parquet";
  auto dump = sirius::test::convert_query_to_raw_schedule(
    con,
    "SELECT sum(l_orderkey) FROM read_parquet('" + path + "')" +
      (filtered ? " WHERE l_orderkey > 7" : ""));
  INFO(dump);
  CHECK(dump.find(" pushdown_mode=") != std::string::npos);
  auto fingerprint = dump.find(" fingerprint=");
  REQUIRE(fingerprint != std::string::npos);
  auto begin = fingerprint + std::string(" fingerprint=").size();
  auto end   = dump.find(' ', begin);
  REQUIRE(end != std::string::npos);
  auto label = dump.substr(begin, end - begin);
  if (filtered) {
    CHECK(label.size() == 8);
    CHECK(std::all_of(label.begin(), label.end(), [](char c) {
      return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    }));
  } else {
    CHECK(label == "-");
  }
  CHECK(dump.find(" scan_cpu_replay=permitted") != std::string::npos);
  CHECK(dump.find("plan_cpu_replay=permitted veto=none") != std::string::npos);
  CHECK(dump.find(" policy=") == std::string::npos);
}

TEST_CASE("Read-view evidence indexes preserve file order and duplicates", "[scan][contracts]")
{
  std::vector<std::string> paths{"c", "a", "b", "a"};
  auto index = make_read_view_evidence_index(paths);
  REQUIRE(index.size() == paths.size());
  auto sorted = paths;
  std::sort(sorted.begin(), sorted.end());
  std::set<std::size_t> positions;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    REQUIRE(index[i] < paths.size());
    CHECK(sorted[index[i]] == paths[i]);
    positions.insert(index[i]);
  }
  CHECK(positions.size() == paths.size());
  CHECK(paths == std::vector<std::string>{"c", "a", "b", "a"});
  CHECK(make_read_view_evidence_index({}).empty());
}

TEST_CASE("Sorted read-view files use an implicit evidence index", "[scan][contracts]")
{
  auto paths = GENERATE(std::vector<std::string>{},
                        std::vector<std::string>{"a"},
                        std::vector<std::string>{"a", "b", "c"},
                        std::vector<std::string>{"a", "a", "b", "b"});
  CHECK(make_read_view_evidence_index(paths).empty());
}

TEST_CASE("Generic temporal mapping does not widen Iceberg admission", "[scan][contracts]")
{
  using duckdb::LogicalType;
  duckdb::MultiFileBindData bind;
  bind.columns.emplace_back("x", LogicalType::INTEGER);
  bind.columns.back().identifier = duckdb::Value::INTEGER(1);
  CHECK(sirius::planner::iceberg_flat_mapping_supported(&bind));
  for (auto const& type : std::vector<LogicalType>{
         LogicalType::DATE, LogicalType::TIMESTAMP, LogicalType::DECIMAL(18, 2)}) {
    bind.columns.back().type = type;
    CHECK_FALSE(sirius::planner::iceberg_flat_mapping_supported(&bind));
  }
}

TEST_CASE("Parquet binding verification rejects altered nested readers",
          "[scan][parquet_interface][shared_context]")
{
  REQUIRE(sirius::test::g_shared_env);
  auto con = sirius::test::g_shared_env->make_connection();
  REQUIRE_FALSE(con.Query("SET gpu_execution=false")->HasError());
  sirius::test::scratch_dir files("reader_verification");
  auto const path = sirius::test::sql_literal((files.path() / "data.parquet").string());
  REQUIRE_FALSE(con.Query("COPY (SELECT 1 AS id) TO " + path + " (FORMAT PARQUET)")->HasError());
  REQUIRE_FALSE(con.Query("BEGIN")->HasError());
  auto plan     = con.ExtractPlan("SELECT * FROM read_parquet(" + path + ")");
  auto& get     = first_get(*plan);
  auto& bind    = get.bind_data->Cast<duckdb::MultiFileBindData>();
  auto* wrapper = dynamic_cast<duckdb::TableFunctionMultiFileWrapper*>(bind.interface.get());
  REQUIRE(wrapper);
  auto verify = [&] {
    return sirius::planner::verified_parquet_interface(get.bind_data.get(), *con.context);
  };
  REQUIRE(verify());
  auto const function        = wrapper->function;
  auto const settings        = wrapper->settings;
  wrapper->function.function = fake_scan;
  CHECK_FALSE(verify());
  wrapper->function      = function;
  wrapper->function.bind = fake_bind;
  CHECK_FALSE(verify());
  wrapper->function             = function;
  wrapper->settings.claim_batch = nullptr;
  CHECK_FALSE(verify());
  wrapper->settings = settings;
  REQUIRE(settings.prepare_batch != nullptr);
  wrapper->settings.prepare_batch = nullptr;
  CHECK_FALSE(verify());
  wrapper->settings               = settings;
  wrapper->settings.prepare_batch = [](duckdb::ClientContext&, duckdb::TableFunctionInput&) {};
  REQUIRE(wrapper->settings.prepare_batch != settings.prepare_batch);
  CHECK_FALSE(verify());
  wrapper->settings                    = settings;
  wrapper->settings.reuses_local_state = !settings.reuses_local_state;
  CHECK_FALSE(verify());
  wrapper->settings                        = settings;
  wrapper->settings.glob_input.allow_empty = !settings.glob_input.allow_empty;
  CHECK_FALSE(verify());
  wrapper->settings = settings;
  CHECK(verify());
  CHECK_FALSE(sirius::planner::verified_parquet_interface(nullptr, *con.context));
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}
