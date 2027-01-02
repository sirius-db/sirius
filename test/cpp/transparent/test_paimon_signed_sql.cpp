// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#if defined(SIRIUS_PAIMON_NATIVE_SCAN) && defined(SIRIUS_PAIMON_MOR)
#include "op/scan/paimon/merge_group.hpp"
#include "op/scan/paimon/sdk_read_plan.hpp"
#endif
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "op/scan/paimon/paimon_append_plan.hpp"
#include "planner/paimon_connector.hpp"
#include "yyjson.hpp"
#endif
#include "planner/paimon_sql.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "sirius_context.hpp"
#include "sirius_extension.hpp"  // IWYU pragma: keep
#include "transparent/paimon_policy_test_helpers.hpp"
#include "transparent/plan_source_policy.hpp"
#include "util/env_guard.hpp"
#include "utils/dynamic_filter_test_utils.hpp"
#include "utils/gpu_execution_fixture.hpp"
#include "utils/scoped_temp_directory.hpp"

#if defined(SIRIUS_PAIMON_DV) || defined(SIRIUS_PAIMON_NATIVE_SCAN)
#include <cucascade/utils/cleanup_utils.hpp>
#endif
#include <duckdb/main/client_config.hpp>
#include <duckdb/main/extension_helper.hpp>
#include <duckdb/main/extension_manager.hpp>
#include <duckdb/main/settings.hpp>
#include <duckdb/optimizer/optimizer_extension.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace sirius::transparent;
using namespace sirius::transparent::paimon_policy_test;

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
using scan_files = std::map<std::pair<uint64_t, uint64_t>, std::string>;

// Copy only the inventory, before the reader can pack several splits together.
auto observe_files(duckdb::ClientContext& context, scan_files& files)
{
  return sirius::planner::testing::scoped_paimon_prepare_hooks(
    context, {}, {}, {}, UINT64_MAX, {}, [&](auto const&, auto const& plan) {
      for (auto const& split : plan.raw_splits) {
        for (size_t i = 0; i < split->files.size(); ++i) {
          if (!files.emplace(std::pair{split->split_index, i}, split->files[i].path).second)
            throw std::logic_error("Duplicate Paimon input file ordinal");
        }
      }
    });
}

// A fresh file covers exactly one query. Decodes carry scan_id, not query_id.
// Only the filtered RAW fixtures expect a reduction inside the reader.
void check_scan_trace(std::filesystem::path const& path,
                      std::string const& sql,
                      uint64_t snapshot,
                      uint64_t rows,
                      std::string_view reduction,
                      scan_files inventory,
                      std::optional<uint64_t> filtered_selection = std::nullopt)
{
  using namespace duckdb_yyjson;
  struct group {
    uint64_t files = 0, file_rows = 0, selected = 0;
    std::optional<uint64_t> decoded, reduced, consumed;
  };
  std::map<std::array<uint64_t, 5>, group> groups;
  std::optional<uint64_t> query, scan;
  uint64_t planned = 0;
  std::set<std::pair<uint64_t, uint64_t>> files;
  std::set<uint64_t> batches;
  bool complete = false;
  std::ifstream input(path);
  REQUIRE(input.good());
  for (std::string line; std::getline(input, line);) {
    REQUIRE_FALSE(complete);
    std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
      yyjson_read(line.data(), line.size(), 0), yyjson_doc_free);
    REQUIRE(doc);
    auto root   = yyjson_doc_get_root(doc.get());
    auto number = [&](char const* key) {
      CAPTURE(key);
      auto value = yyjson_obj_get(root, key);
      REQUIRE(yyjson_is_uint(value));
      return yyjson_get_uint(value);
    };
    auto text = [&](char const* key) {
      auto value = yyjson_obj_get(root, key);
      REQUIRE(yyjson_is_str(value));
      return std::string_view(yyjson_get_str(value), yyjson_get_len(value));
    };
    auto event = text("event");
    CAPTURE(event);
    if (event == "bind") {
      REQUIRE_FALSE(query);
      query   = number("query_id");
      scan    = number("scan_id");
      planned = number("planned_files");
      REQUIRE(planned > 0);
      REQUIRE(planned == inventory.size());
      CHECK(number("snapshot_id") == snapshot);
      continue;
    }
    REQUIRE(query);
    if (event == "complete") {
      CHECK(number("query_id") == *query);
      CHECK(text("sql") == sql);
      CHECK(number("rows") == rows);
      CHECK(yyjson_is_true(yyjson_obj_get(root, "gpu")));
      CHECK(number("raw_batches") == groups.size());
      for (auto key : {"fallbacks", "cpu_scans", "arrow_imports", "non_raw_batches"})
        CHECK(number(key) == 0);
      complete = true;
      continue;
    }
    REQUIRE(number("scan_id") == *scan);
    REQUIRE(number("snapshot_id") == snapshot);
    auto first = number("first_file"), count = number("files");
    auto& g = groups[{number("contract"), number("unit"), number("split_index"), first, count}];
    if (event == "decode") {
      CHECK(text("backend") == "cudf");
      CHECK(yyjson_is_true(yyjson_obj_get(root, "stream_joined")));
      auto index = number("file_index");
      REQUIRE(index >= first);
      REQUIRE(index - first < count);
      // The physical split and file pair is unique even across different units.
      REQUIRE(files.emplace(number("split_index"), index).second);
      auto const packed = yyjson_obj_get(root, "source_split_index") != nullptr;
      REQUIRE(packed == (yyjson_obj_get(root, "source_file_index") != nullptr));
      auto origin = std::pair{number(packed ? "source_split_index" : "split_index"),
                              number(packed ? "source_file_index" : "file_index")};
      auto item   = inventory.extract(origin);
      REQUIRE_FALSE(item.empty());
      CHECK(text("path") == item.mapped());
      ++g.files;
      g.file_rows += number("rows");
      if (index == first) {
        g.decoded  = number("decoded_rows");
        g.selected = number("selected_rows");
        REQUIRE(*g.decoded <= g.selected);
        if (!filtered_selection) CHECK(*g.decoded == g.selected);
      }
    } else if (event == "visibility" || event == "merge") {
      REQUIRE(event == reduction);
      REQUIRE(g.files == count);
      REQUIRE(g.decoded);
      REQUIRE_FALSE(g.reduced);
      REQUIRE_FALSE(g.consumed);
      bool const dv = event == "visibility";
      CHECK(number(dv ? "rows" : "input_rows") == *g.decoded);
      g.reduced = number(dv ? "visible_rows" : "output_rows");
      REQUIRE(*g.reduced <= *g.decoded);
      if (dv)
        CHECK(number("deleted_rows") == *g.decoded - *g.reduced);
      else
        CHECK(yyjson_is_true(yyjson_obj_get(root, "stream_joined")));
    } else {
      REQUIRE(event == "consume");
      REQUIRE(g.files == count);
      REQUIRE(g.decoded);
      REQUIRE(number("query_id") == *query);
      CHECK(text("operator") == "GPU_SCAN");
      CHECK(text("input") == "scheduled_group");
      REQUIRE(batches.insert(number("batch_id")).second);
      REQUIRE_FALSE(g.consumed);
      g.consumed = number("rows");
    }
  }
  REQUIRE(input.eof());
  REQUIRE(complete);
  CHECK(files.size() == planned);
  CHECK(inventory.empty());
  uint64_t selected = 0, delivered = 0;
  for (auto const& [key, g] : groups) {
    CHECK(g.files == key.back());
    CHECK(g.file_rows == g.selected);
    selected += g.selected;
    REQUIRE(g.decoded);
    REQUIRE(g.consumed);
    if (!reduction.empty()) REQUIRE(g.reduced);
    CHECK(*g.consumed == g.reduced.value_or(*g.decoded));
    delivered += *g.consumed;
  }
  if (filtered_selection) CHECK(selected == *filtered_selection);
  CHECK((reduction.empty() ? delivered == rows : delivered >= rows));
}
#endif

struct publish_after_bind : duckdb::OptimizerExtensionInfo {
  std::filesystem::path snapshot;
  int pending = 0;

  void publish(int id)
  {
    auto name = "snapshot-" + std::to_string(id);
    std::filesystem::rename(snapshot.parent_path() / name, snapshot / name);
    if (!(std::ofstream(snapshot / "LATEST") << id))
      throw std::runtime_error("Could not publish snapshot");
  }
};

void check_bound_snapshot(sirius::test::GpuExecutionFixture& fixture,
                          std::filesystem::path const& table)
{
  auto& con    = *fixture.con;
  namespace fs = std::filesystem;
  sirius::test::scoped_temp_directory temp;
  auto copy = fs::path(temp.directory) / "reference.db" / "append_basic";
  fs::create_directories(copy.parent_path());
  fs::copy(table, copy, fs::copy_options::recursive);
  auto state       = duckdb::make_shared_ptr<publish_after_bind>();
  state->snapshot  = copy / "snapshot";
  auto hide_second = [&] {
    fs::rename(state->snapshot / "snapshot-2", copy / "snapshot-2");
    REQUIRE((std::ofstream(state->snapshot / "LATEST") << "1").good());
  };
  hide_second();

  duckdb::OptimizerExtension hook;
  hook.optimizer_info        = state;
  hook.pre_optimize_function = [](duckdb::OptimizerExtensionInput& input,
                                  duckdb::unique_ptr<duckdb::LogicalOperator>& plan) {
    auto& update = static_cast<publish_after_bind&>(*input.info);
    if (!update.pending || !contains_paimon_scan(*plan)) return;
    update.publish(std::exchange(update.pending, 0));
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
  auto runtime = sirius::test::get_registered_sirius_context(con);
  REQUIRE(runtime);
  auto original = [&](std::string const& sql, std::vector<int64_t> const& ids, bool intercept) {
    auto before = runtime->get_transparent_execution_stats();
    check(sql, ids);
    auto after = runtime->get_transparent_execution_stats();
    CHECK(after.executions == before.executions);
    CHECK(after.fallbacks == before.fallbacks + (intercept ? 1 : 0));
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  };
  // The provider opts out of statement caching. A new EXECUTE may bind
  // latest again, but each execution must use its own original CPU plan.
  for (bool intercept : {false, true}) {
    CAPTURE(intercept);
    fixture.run_ok(intercept ? "SET gpu_execution=true" : "SET gpu_execution=false");
    fixture.run_ok("PREPARE changing AS " + source +
                   ") WHERE amount >= 5.00 AND id >= $1 ORDER BY id");
    original("EXECUTE changing(1)", {1, 1}, intercept);
    state->publish(2);
    original("EXECUTE changing(1)", {1, 1, 3}, intercept);
    original("EXECUTE changing(2)", {3}, intercept);
    hide_second();
    state->pending = 2;
    original("EXECUTE changing(1)", {1, 1}, intercept);
    REQUIRE(state->pending == 0);
    if (intercept) {
      fixture.run_ok("SET enable_duckdb_fallback=false");
      auto denied = con.Query("EXECUTE changing(1)");
      REQUIRE(denied->HasError());
      CHECK(denied->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
      CHECK(denied->GetError().find("Paimon scan declined before execution") != std::string::npos);
      fixture.run_ok("SET enable_duckdb_fallback=true");
    }
    fixture.run_ok("DEALLOCATE changing");
    hide_second();
  }

  // No snapshot at bind is different from an empty filter result. Publish
  // the first snapshot before optimization and only expose it on a new bind.
  fs::rename(state->snapshot / "snapshot-1", copy / "snapshot-1");
  REQUIRE(fs::remove(state->snapshot / "LATEST"));
  state->pending = 1;
  original(source + filter, {}, true);
  REQUIRE(state->pending == 0);
  state->pending = 2;
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  auto before = runtime->get_transparent_execution_stats();
#endif
  check(source + filter, {1, 1});
  REQUIRE(state->pending == 0);
  check(source + filter, {1, 1, 3});
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  auto after = runtime->get_transparent_execution_stats();
  CHECK(after.executions == before.executions + 2);
  CHECK(after.fallbacks == before.fallbacks);
  CHECK(after.fallback_replans == before.fallback_replans);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
#endif
  hide_second();
  state->pending = 2;
  auto copied =
    con.Query("WITH x AS NOT MATERIALIZED (" + source + ")) SELECT * FROM x a CROSS JOIN x b");
  REQUIRE(state->pending == 0);
  REQUIRE(copied->HasError());
  CHECK(copied->GetError().find("does not match the bound scan") != std::string::npos);
  CHECK(copied->RowCount() == 0);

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

TEST_CASE("A signed provider loaded before Sirius retains its binding", "[.][paimon_signed_sql]")
{
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::sirius_config_env_guard config_guard(
    sirius::test::integration_config_path().string());
  duckdb::DBConfig config;
  config.options.load_extensions = false;
  duckdb::DuckDB db(nullptr, &config);
  REQUIRE(duckdb::ExtensionHelper::LoadExtension(db, "core_functions") ==
          duckdb::ExtensionLoadResult::LOADED_EXTENSION);
  {
    duckdb::Connection loader(db);
    for (auto query : {"SET autoinstall_known_extensions=false",
                       "SET autoload_known_extensions=false",
                       "LOAD paimon"})
      REQUIRE_FALSE(loader.Query(query)->HasError());
  }
  REQUIRE_FALSE(db.ExtensionIsLoaded("sirius"));
  REQUIRE(duckdb::ExtensionHelper::LoadExtension(db, "sirius") ==
          duckdb::ExtensionLoadResult::LOADED_EXTENSION);
  duckdb::Connection con(db);
  char const* reason = nullptr;
  auto provider      = sirius::planner::paimon_metadata_provider::from_loaded(*db.instance, reason);
  REQUIRE(provider);
  auto table = sirius::test::integration_config_path().parent_path() /
               "data/paimon_conformance/warehouse/reference.db/append_basic";
  auto plan =
    con.ExtractPlan("SELECT id FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
                    ", snapshot_from_id=2)");
  REQUIRE(plan);
  auto* get = find_policy_get(*plan);
  REQUIRE(get);
  auto binding = provider->capture(get->function, get->bind_data.get(), *con.context);
  REQUIRE(binding);
  CHECK(binding->snapshot_id == 2);
}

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
    CHECK(sirius::planner::paimon_metadata_provider::verify_artifact_digest_for_testing(
      copy_path.string(), &tag_anchor, expected_size, expected_sha256));
    CHECK(sirius::planner::paimon_metadata_provider::digest_verifications_for_testing() ==
          after_first + 1);
    CHECK(sirius::planner::paimon_metadata_provider::verify_artifact_digest_for_testing(
      copy_path.string(), &tag_anchor, expected_size, expected_sha256));
    CHECK(sirius::planner::paimon_metadata_provider::digest_verifications_for_testing() ==
          after_first + 1);
    auto wrong_sha256 = expected_sha256;
    wrong_sha256[0] ^= 0xff;
    CHECK_FALSE(sirius::planner::paimon_metadata_provider::verify_artifact_digest_for_testing(
      copy_path.string(), &tag_anchor, expected_size, wrong_sha256));
    CHECK(sirius::planner::paimon_metadata_provider::digest_verifications_for_testing() ==
          after_first + 2);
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
  auto warehouse = std::filesystem::path(temp.directory) / "warehouse";
  fixture.run_ok("ATTACH " + duckdb::Value(warehouse.string()).ToSQLString() +
                 " AS pm (TYPE paimon)");
  fixture.run_ok("CREATE SCHEMA pm.d");
  fixture.run_ok("CREATE TABLE pm.d.same_types (id BIGINT, amount BIGINT)");
  fixture.run_ok("INSERT INTO pm.d.same_types VALUES (1,10),(2,20)");
  fixture.run_ok("INSERT INTO pm.d.same_types VALUES (8,2)");
  fixture.run_ok("DETACH pm");
  auto source = " FROM paimon_scan(" +
                duckdb::Value((warehouse / "d.db/same_types").string()).ToSQLString() +
                ", snapshot_from_id=2";
  auto same = source + ") AS t(amount,id)";
  fixture.run_ok("CREATE VIEW swapped AS SELECT amount" + same + " WHERE id = 10");
  fixture.run_ok("CREATE TEMP TABLE sink(i BIGINT)");
  fixture.run_ok("SET gpu_execution=true");
  fixture.run_ok("SET enable_duckdb_fallback=true");
  auto context = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  auto table = sirius::test::integration_config_path().parent_path() /
               "data/paimon_conformance/warehouse/reference.db/append_basic";
  check_bound_snapshot(fixture, table);
  auto scan = [&](int snapshot) {
    return "SELECT id FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
           ", snapshot_from_id=" + std::to_string(snapshot) + ") WHERE amount >= 5.00";
  };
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
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  {
    auto trace = (std::filesystem::path(temp.directory) / "raw.trace").string();
    sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace);
    scan_files inventory;
    auto hooks = observe_files(*con.context, inventory);
    auto sql   = "SELECT id" + source + ")";
    route_rows(sql, {{"1"}, {"2"}, {"8"}});
    check_scan_trace(trace, sql, 2, 3, {}, std::move(inventory));
  }
  // id=2 keeps one of three selected rows. Snapshot 2 also schedules a
  // fully pruned file. Its empty batch cannot stand in for the matching one.
  auto check_raw = [&](uint64_t snapshot,
                       std::string const& predicate,
                       std::vector<std::vector<std::string>> const& expected,
                       std::optional<uint64_t> selected = std::nullopt) {
    auto sql = "SELECT id,amount FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
               ", snapshot_from_id=" + std::to_string(snapshot) + ")" + predicate;
    CAPTURE(sql);
    sirius::test::scoped_temp_directory dir;
    auto trace = (std::filesystem::path(dir.directory) / "raw.trace").string();
    sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace);
    scan_files inventory;
    auto hooks  = observe_files(*con.context, inventory);
    auto result = con.Query(sql);
    INFO((result->HasError() ? result->GetError() : ""));
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->ColumnCount() == 2);
    CHECK(result->GetTypes().at(0) == duckdb::LogicalType::BIGINT);
    CHECK(result->GetTypes().at(1) == duckdb::LogicalType::DECIMAL(12, 2));
    CHECK(fixture.collect_rows(*result) == expected);
    REQUIRE(inventory.size() == snapshot);
    check_scan_trace(trace, sql, snapshot, expected.size(), {}, std::move(inventory), selected);
  };
  check_raw(1, "", {{"1", "10.00"}, {"1", "10.00"}, {"2", "NULL"}});
  check_raw(1, " WHERE id=2", {{"2", "NULL"}}, 3);
  check_raw(2, " WHERE id=2", {{"2", "NULL"}}, 3);
  check_raw(2, " WHERE id=3", {{"3", "5.00"}}, 1);
#endif
  route_rows("SELECT id" + from + " WHERE amount IS NULL", {{"2"}});
  route_rows("SELECT x FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
               ", snapshot_from_id=1) AS t(x,y) WHERE y >= 5.00",
             {{"1"}, {"1"}},
             "x");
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
  auto negated_between = [&] {
    for (auto predicate :
         {"NOT (id BETWEEN (amount+10) AND 99)", "id = 12 OR NOT (id BETWEEN 0 AND amount%2)"})
      route_rows("SELECT id" + source + ") WHERE " + predicate + " ORDER BY id",
                 {{"1"}, {"2"}, {"8"}});
  };
  negated_between();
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
  fixture.run_ok("SET enable_duckdb_fallback=true");
  negated_between();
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
    fallback_rows(
      "SELECT (NOT (id=1))::BIGINT AS flag" + source + ") WHERE id>0 AND id<10 ORDER BY id",
      {{"0"}, {"1"}, {"1"}},
      "flag");
    fallback_rows(
      "SELECT (id>0 AND id<10)::BIGINT + (NOT (id=1))::BIGINT AS flag" + source + ") ORDER BY id",
      {{"1"}, {"2"}, {"2"}},
      "flag");
    auto const risky = "SELECT amount" + same + " WHERE id=10";
    fixture.run_ok("SET gpu_execution=false");
    fixture.run_ok("PREPARE ins AS INSERT INTO sink " + risky);
    fixture.run_ok("SET gpu_execution=true");
    fixture.run_ok("EXPLAIN " + risky);
    for (auto const& sql : {std::string("EXECUTE ins"), "EXPLAIN ANALYZE " + risky}) {
      CAPTURE(sql);
      CHECK(fixture.query_error(sql).find(
              "Cannot verify Paimon predicates outside transparent planning") != std::string::npos);
    }
    fixture.run_ok("SET gpu_execution=false");
    rows("SELECT count(*) AS id FROM sink", {{"0"}});
    fixture.run_ok("SET gpu_execution=true");
    // Only the view binds a scan. An unused definition must not vouch for it.
    auto const direct = "SELECT id" + source + ") WHERE amount = 10";
    auto const shadow = "WITH swapped AS (" + direct +
                        "), x AS (SELECT * FROM swapped) "
                        "SELECT * FROM x";
    fallback_rows(direct, {{"1"}});
    fallback_rows(shadow, {{"1"}});
    fallback_rows("WITH x AS (WITH x AS (" + direct + ") SELECT * FROM x) SELECT * FROM x",
                  {{"1"}});
    fallback_rows("WITH x AS (SELECT * FROM x) " + direct, {{"1"}});
    fallback_rows("WITH swapped AS (WITH swapped AS (" + direct +
                    ") SELECT * FROM swapped) SELECT * FROM swapped",
                  {{"1"}});
    fallback_rows("WITH swapped AS (SELECT * FROM swapped) " + direct, {{"1"}});
    fallback_rows("SELECT * FROM (WITH t AS (" + direct + ") SELECT * FROM t) s", {{"1"}});
    for (auto const& sql : {
           "WITH RECURSIVE x AS (" + direct +
             "), r(i) AS (WITH x AS (SELECT amount FROM swapped) SELECT * FROM x "
             "UNION ALL SELECT i+1 FROM r WHERE i<2) SELECT * FROM r",
           "WITH d AS (INSERT INTO sink SELECT * FROM swapped RETURNING *) "
           "SELECT * FROM (WITH unused AS (" +
             direct + ") SELECT 1) s",
           "WITH swapped AS (SELECT * FROM swapped), unused AS (" + direct +
             ") SELECT * FROM swapped",
           "WITH x AS (SELECT * FROM swapped), swapped AS (" + direct + ") SELECT * FROM x",
         }) {
      CAPTURE(sql);
      auto const before = context->get_transparent_execution_stats();
      CHECK(fixture.query_error(sql).find("opaque scan") != std::string::npos);
      auto const after = context->get_transparent_execution_stats();
      CHECK(after.executions == before.executions);
      CHECK(after.fallbacks == before.fallbacks);
      CHECK(after.fallback_replans == before.fallback_replans);
      CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    }
    fixture.run_ok("SET enable_duckdb_fallback=false");
    CHECK(fixture.query_error(shadow).find(
            "Table function 'paimon_scan' is not supported in Sirius") != std::string::npos);
    fixture.run_ok("SET enable_duckdb_fallback=true");
    fallback_rows(shadow, {{"1"}});
    CHECK(fixture.query_error("SELECT amount" + same + " WHERE id = 10").find("column aliases") !=
          std::string::npos);
    for (auto const& sql : {
           "SELECT id" + source + ") WHERE NOT ((amount IS NOT NULL AND id % 2 = 0) OR id = 84)",
           "SELECT id" + source + ") WHERE NOT (id BETWEEN (amount+10) AND 99)",
           "SELECT id" + source + ") WHERE id=12 OR NOT (id BETWEEN 0 AND amount%2)",
           "SELECT id" + source + ") WHERE id NOT BETWEEN (amount+10) AND 99",
           "SELECT id" + source + ") WHERE 5 NOT BETWEEN (amount+10) AND id",
           "SELECT (5 BETWEEN amount+10 AND id) AS p" + source + ") WHERE NOT p",
         }) {
      CHECK(fixture.query_error(sql).find("negated conjunction") != std::string::npos);
    }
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

    CHECK_THROWS_AS(request.check_optimized(*plan, *con.context, nullptr),
                    duckdb::InvalidInputException);
    request.inputs.front().binding.reset();
    request.inputs.front().table_index++;
    CHECK_THROWS_AS(request.check_optimized(*plan, *con.context, nullptr),
                    duckdb::InvalidInputException);

    auto missing = [&](auto& callback) {
      auto saved = callback;
      REQUIRE(saved != nullptr);
      callback = nullptr;
      CHECK_FALSE(verified->capture(get->function, get->bind_data.get(), *con.context));
      callback = saved;
    };
    missing(get->function.function);
    missing(get->function.bind);
    missing(get->function.init_global);
    missing(get->function.init_local);
    missing(get->function.pushdown_complex_filter);
    missing(get->function.get_partition_stats);
    get->function.function_info = duckdb::make_shared_ptr<duckdb::TableFunctionInfo>();
    CHECK_FALSE(verified->capture(get->function, get->bind_data.get(), *con.context));
    get->function.function_info.reset();
    duckdb::TableFunctionData alien;
    CHECK_FALSE(verified->capture(get->function, &alien, *con.context));
    REQUIRE(verified->capture(get->function, get->bind_data.get(), *con.context));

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
    paimon_envelopes probe(*context);
    probe.drop_backing = true;
    auto failed        = con.Query(join);
    REQUIRE(failed);
    REQUIRE(probe.calls == 2);
    REQUIRE(failed->HasError());
    CHECK(failed->GetError().find("undersized Paimon statement reservation") != std::string::npos);
    CHECK(failed->RowCount() == 0);
  }
  rows(join, expected);
  {
    fixture.run_ok("SET threads=1");
    duckdb::Connection a(*fixture.db);
    for (auto sql : {"SET gpu_execution=true",
                     "SET enable_paimon_gpu=true",
                     "SET enable_duckdb_fallback=false"})
      REQUIRE_FALSE(a.Query(sql)->HasError());
    paimon_envelopes probe(*context);
    // Both scopes are live, and the first exits while a's query is pending.
    // Each connection must see only its own callback, including on Complete.
    using namespace sirius::planner::testing;
    size_t main_calls = 0, pending_calls = 0;
    std::optional<scoped_paimon_prepare_hooks> first;
    first.emplace(
      *con.context, paimon_plan_hook{}, paimon_limit_hook{}, [&](size_t) { ++main_calls; });
    scoped_paimon_prepare_hooks second(*a.context, {}, {}, [&](size_t) { ++pending_calls; });
    auto held = a.Submit(scan(1));
    REQUIRE_FALSE(held->HasError());
    REQUIRE(probe.calls == 0);
    rows(scan(2), {{"1"}, {"1"}, {"3"}});
    REQUIRE(probe.calls == 1);
    CHECK(main_calls == 1);
    CHECK(pending_calls == 0);
    first.reset();
    held->Complete();
    REQUIRE_FALSE(held->HasError());
    CHECK(main_calls == 1);
    CHECK(pending_calls == 1);
    CHECK(fixture.collect_rows(*held) == std::vector<std::vector<std::string>>{{"1"}, {"1"}});
    REQUIRE(probe.calls == 2);
    auto dropped = a.Submit(scan(2));
    REQUIRE_FALSE(dropped->HasError());
    dropped.reset();
    REQUIRE(probe.calls == 2);
  }
  rows(join, expected);
  {
    fixture.run_ok("SET threads=2");
    duckdb::Connection a(*fixture.db);
    for (auto sql : {"SET gpu_execution=true",
                     "SET enable_paimon_gpu=true",
                     "SET enable_duckdb_fallback=false",
                     "SET sirius_test_internal_start_mode='invalid'"})
      REQUIRE_FALSE(a.Query(sql)->HasError());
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
  {
    // A non-interrupt after takeover must reach the native source veto even
    // with a valid CPU plan. Check both sides of the first scan delivery.
    auto no_replay = [&](std::string const& sql, char const* cause) {
      CAPTURE(sql);
      auto const before = context->get_transparent_execution_stats();
      auto failed       = con.Query(sql);
      REQUIRE(failed->HasError());
      INFO(failed->GetError());
      CHECK(failed->GetError().find("paimon_scan: connector policy forbids CPU replay") !=
            std::string::npos);
      CHECK(failed->GetError().find(cause) != std::string::npos);
      CHECK(failed->RowCount() == 0);
      CHECK_THROWS(failed->Fetch());
      auto const failed_stats = context->get_transparent_execution_stats();
      CHECK(failed_stats.executions == before.executions + 1);
      CHECK(failed_stats.fallbacks == before.fallbacks);
      CHECK(failed_stats.runtime_fallbacks == before.runtime_fallbacks);
      CHECK(failed_stats.fallback_replans == before.fallback_replans);
      CHECK(context->admission_counts().active_queries == 0);
      CHECK(context->admission_counts().queued_queries == 0);
    };
    fixture.run_ok("SET sirius_test_inject_transparent_gpu_error='paimon takeover'");
    no_replay(scan(2), "injected transparent GPU failure: paimon takeover");
    fixture.run_ok("RESET sirius_test_inject_transparent_gpu_error");
    route_rows(scan(2), {{"1"}, {"1"}, {"3"}});

    // The GPU projection needs real input. Only snapshot 2 has id=3,
    // which takes the sum one past the signed TINYINT maximum.
    {
      auto trace = (std::filesystem::path(temp.directory) / "late.trace").string();
      sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace);
      no_replay("SELECT CAST(id + 125 AS TINYINT)" + from, "Value out of range for a cast to");
      std::ifstream input(trace);
      std::string events{std::istreambuf_iterator<char>(input), {}};
      CHECK(events.find(R"("event":"consume")") != std::string::npos);
      CHECK(events.find(R"("event":"complete")") == std::string::npos);
    }
    route_rows(scan(2), {{"1"}, {"1"}, {"3"}});
  }
  {
    // Refuse the second RAW input before dispatch. Only the immutable
    // capacity refusal permits the whole bound join to run.
    using namespace sirius::op::scan;
    auto hosts =
      context->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    REQUIRE_FALSE(hosts.empty());
    auto const available = hosts.front()->get_available_memory();
    constexpr auto peak  = "Paimon layout peak exceeds host grant";
    auto trace           = (std::filesystem::path(temp.directory) / "capacity.trace").string();
    auto inject          = [&](auto const& error, bool decline) {
      sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace);
      auto message = error.what();
      CAPTURE(message, decline);
      sirius::planner::testing::scoped_paimon_prepare_hooks hooks(
        *con.context, {}, {}, [=](size_t slot) {
          if (slot == 1) throw error;
        });
      if (decline) {
        fixture.run_ok("SET enable_duckdb_fallback=false");
        auto denied = con.Query(join);
        REQUIRE(denied->HasError());
        CHECK(denied->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
        CHECK(denied->GetError().find(message) != std::string::npos);
        fixture.run_ok("SET enable_duckdb_fallback=true");
        fallback_rows(join, expected);
      } else {
        CHECK(fixture.query_error(join).find(message) != std::string::npos);
      }
      CHECK(context->admission_counts().active_queries == 0);
      CHECK(hosts.front()->get_available_memory() == available);
      CHECK_FALSE(std::filesystem::exists(trace));
    };
    inject(paimon_capacity_error(peak), true);
    inject(paimon_planning_error(paimon_refusal::limit, peak), false);
    inject(paimon_planning_error(paimon_refusal::pressure, peak), false);
    inject(paimon_planning_error(paimon_refusal::limit, "Paimon unit exceeds scan limit"), false);
    inject(std::length_error("Paimon file exceeds decode budget"), false);
#ifdef SIRIUS_PAIMON_MOR
    inject(paimon_parquet::merge_capacity_error("unexpected MOR error on RAW"), false);
#endif
    {
      // An earlier hard failure wins even when a later input would decline.
      sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace);
      sirius::planner::testing::scoped_paimon_prepare_hooks failures(
        *con.context, {}, {}, [first = true](size_t) mutable {
          if (std::exchange(first, false)) throw std::invalid_argument("invalid first RAW input");
          throw paimon_capacity_error("second input too large");
        });
      auto before = context->get_transparent_execution_stats();
      CHECK(fixture.query_error(join).find("invalid first RAW input") != std::string::npos);
      CHECK(context->get_transparent_execution_stats().fallbacks == before.fallbacks);
      CHECK_FALSE(std::filesystem::exists(trace));
      CHECK(hosts.front()->get_available_memory() == available);
    }
    {
      sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace);
      sirius::planner::testing::scoped_paimon_prepare_hooks narrow(
        *con.context, {}, [](size_t slot, uint64_t&, uint64_t& compressed) {
          if (slot == 1) compressed = 1;  // Smaller than any valid Parquet file.
        });
      fixture.run_ok("SET enable_duckdb_fallback=false");
      auto denied = con.Query(join);
      REQUIRE(denied->HasError());
      CHECK(denied->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
      CHECK(denied->GetError().find("Paimon file exceeds decode budget") != std::string::npos);
      fixture.run_ok("SET enable_duckdb_fallback=true");
      fallback_rows(join, expected);
      CHECK_FALSE(std::filesystem::exists(trace));
      CHECK(hosts.front()->get_available_memory() == available);
    }
    route_rows(join, expected);
  }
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
}

namespace {
void load_signed_paimon(sirius::test::GpuExecutionFixture& fixture)
{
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
}
}  // namespace

TEST_CASE("Paimon wide scans preserve safe bound fallback", "[.][paimon_signed_sql]")
{
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::scoped_temp_directory temp;
  sirius::test::GpuExecutionFixture fixture;
  load_signed_paimon(fixture);
  auto& con = *fixture.con;
  auto ctx  = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto warehouse = std::filesystem::path(temp.directory) / "warehouse";
  fixture.run_ok("SET gpu_execution=false");
  fixture.run_ok("ATTACH " + duckdb::Value(warehouse.string()).ToSQLString() +
                 " AS pm (TYPE paimon)");
  fixture.run_ok("CREATE SCHEMA pm.d");
  constexpr std::array widths{64, 65, 129};
  for (auto width : widths) {
    auto table = "pm.d.w" + std::to_string(width);
    std::string columns, values;
    for (int i = 0; i < width; ++i) {
      columns += (i ? ",c" : "c") + std::to_string(i) + " BIGINT";
      values += (i ? "," : "") + std::to_string(i + 1);
    }
    fixture.run_ok("CREATE TABLE " + table + "(" + columns + ")");
    fixture.run_ok("INSERT INTO " + table + " VALUES (" + values + ")");
  }
  fixture.run_ok("DETACH pm");
  fixture.run_ok("SET gpu_execution=true");
  for (auto width : widths) {
    CAPTURE(width);
    auto path = warehouse / "d.db" / ("w" + std::to_string(width));
    auto from =
      " FROM paimon_scan(" + duckdb::Value(path.string()).ToSQLString() + ", snapshot_from_id=1)";
    auto sql = "SELECT c" + std::to_string(width - 1) + from;
    fixture.run_ok("SET enable_duckdb_fallback=true");
    auto before = ctx->get_transparent_execution_stats();
    auto result = con.Query(sql);
    INFO((result->HasError() ? result->GetError() : ""));
    REQUIRE_FALSE(result->HasError());
    CHECK(fixture.collect_rows(*result) ==
          std::vector<std::vector<std::string>>{{std::to_string(width)}});
    auto after = ctx->get_transparent_execution_stats();
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    bool native = width == 64;
#else
    bool native = false;
#endif
    CHECK(after.executions == before.executions + native);
    CHECK(after.fallbacks == before.fallbacks + !native);
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    if (width == 64) continue;

    auto plan = con.ExtractPlan(sql);
    REQUIRE(plan);
    auto* get = find_policy_get(*plan);
    REQUIRE(get);
    std::unique_ptr<sirius::planner::paimon_metadata_provider const> provider;
    sirius::planner::paimon_sql_request request;
    request.capture(*plan, *con.context, provider);
    REQUIRE(request.inputs.size() == 1);
    REQUIRE(request.inputs.front().binding);
    request.inputs.front().binding->snapshot_id = 2;
    CHECK_THROWS_AS(request.check_optimized(*plan, *con.context, provider.get()),
                    duckdb::InvalidInputException);
    // Unsupported width must not hide invalid optimized ordinals.
    sirius::planner::paimon_sql_request bad_projection;
    bad_projection.capture(*plan, *con.context, provider);
    get->projection_ids.emplace_back(get->GetColumnIds().size());
    CHECK_THROWS_AS(bad_projection.check_optimized(*plan, *con.context, provider.get()),
                    duckdb::InvalidInputException);
    get->projection_ids.pop_back();
    sirius::planner::paimon_sql_request bad_column;
    bad_column.capture(*plan, *con.context, provider);
    get->AddColumnId(get->names.size());
    CHECK_THROWS_AS(bad_column.check_optimized(*plan, *con.context, provider.get()),
                    duckdb::InvalidInputException);
    get->GetMutableColumnIds().pop_back();
    get->returned_types.back() = duckdb::LogicalType::INTEGER;
    sirius::planner::paimon_sql_request damaged;
    CHECK_THROWS_AS(damaged.capture(*plan, *con.context, provider), duckdb::InvalidInputException);
    before = ctx->get_transparent_execution_stats();
    CHECK(fixture.query_error("SELECT c1" + from + " AS t(c1,c0) WHERE c0=2")
            .find("Cannot verify Paimon") != std::string::npos);
    fixture.run_ok("SET enable_duckdb_fallback=false");
    CHECK(fixture.query_error(sql).find("64 columns") != std::string::npos);
    after = ctx->get_transparent_execution_stats();
    CHECK(after.executions == before.executions);
    CHECK(after.fallbacks == before.fallbacks);
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  }
}

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
namespace {
void check_signed_bigints(duckdb::QueryResult& result,
                          char const* column,
                          std::vector<std::vector<std::string>> const& rows)
{
  INFO((result.HasError() ? result.GetError() : ""));
  REQUIRE_FALSE(result.HasError());
  REQUIRE(result.ColumnCount() == 1);
  CHECK(result.GetNames().at(0).GetIdentifierName() == column);
  CHECK(result.GetTypes().at(0) == duckdb::LogicalType::BIGINT);
  CHECK(sirius::test::collect_rows(result, false) == rows);
}
}  // namespace

TEST_CASE("Paimon signed scans distinguish schema publication from snapshot expiry",
          "[.][paimon_signed_sql]")
{
  namespace fs = std::filesystem;
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  auto source = sirius::test::integration_config_path().parent_path() /
                "data/paimon_conformance/warehouse/reference.db/append_basic";
  for (bool fallback : {false, true}) {
    CAPTURE(fallback);
    sirius::test::scoped_temp_directory temp;
    auto table = fs::path(temp.directory) / "reference.db" / "append_basic";
    fs::create_directories(table.parent_path());
    fs::copy(source, table, fs::copy_options::recursive);
    // Stage a rename of the filter-only field without rewriting schema 0 or the files.
    std::ifstream input(table / "schema/schema-0");
    std::string schema{std::istreambuf_iterator<char>(input), {}};
    std::string const id = "\"id\": 0", name = "\"amount\"";
    auto version = schema.find(id);
    auto column  = schema.find(name);
    REQUIRE(schema.find("\"fields\"") < column);
    REQUIRE(version < schema.find("\"fields\""));
    REQUIRE(column != std::string::npos);
    schema.replace(column, name.size(), "\"amount_new\"");
    schema.replace(version, id.size(), "\"id\": 1");
    REQUIRE((std::ofstream(table / "pending") << schema).good());

    sirius::test::GpuExecutionFixture fixture;
    load_signed_paimon(fixture);
    fixture.run_ok(fallback ? "SET enable_duckdb_fallback=true"
                            : "SET enable_duckdb_fallback=false");
    auto& con = *fixture.con;
    auto ctx  = sirius::test::get_registered_sirius_context(con);
    REQUIRE(ctx);
    struct mutation : duckdb::OptimizerExtensionInfo {
      fs::path table;
      enum class action { expire, publish, idle } next = action::expire;
    };
    auto state   = duckdb::make_shared_ptr<mutation>();
    state->table = table;
    duckdb::OptimizerExtension hook;
    hook.optimizer_info        = state;
    hook.pre_optimize_function = [](duckdb::OptimizerExtensionInput& in,
                                    duckdb::unique_ptr<duckdb::LogicalOperator>& plan) {
      auto& change = static_cast<mutation&>(*in.info);
      if (!contains_paimon_scan(*plan)) return;
      auto action = std::exchange(change.next, mutation::action::idle);
      if (action == mutation::action::expire && !fs::remove(change.table / "snapshot/snapshot-1"))
        throw std::runtime_error("Missing snapshot before expiry");
      if (action == mutation::action::publish)
        fs::rename(change.table / "pending", change.table / "schema/schema-1");
    };
    duckdb::OptimizerExtension::Register(duckdb::DBConfig::GetConfig(*con.context),
                                         std::move(hook));

    auto prefix  = "SELECT id FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString();
    auto latest  = prefix + ") WHERE amount >= 5.00 ORDER BY id";
    auto before  = ctx->get_transparent_execution_stats();
    auto expired = con.Query(prefix + ", snapshot_from_id=1) WHERE amount >= 5.00 ORDER BY id");
    REQUIRE(state->next == mutation::action::idle);
    REQUIRE(expired->HasError());
    {
      INFO(expired->GetError());
      CHECK(expired->GetError().find("snapshot-1") != std::string::npos);
    }
    CHECK(expired->RowCount() == 0);
    auto after = ctx->get_transparent_execution_stats();
    CHECK(after.executions == before.executions);
    CHECK(after.fallbacks == before.fallbacks);
    auto check_rows = [](duckdb::QueryResult& result) {
      check_signed_bigints(result, "id", {{"1"}, {"1"}, {"3"}});
    };
    auto recovered = con.Query(latest);
    check_rows(*recovered);
    CHECK(ctx->get_transparent_execution_stats().executions == before.executions + 1);

    state->next   = mutation::action::publish;
    bool original = false;
    auto bound    = [&] {
      sirius::planner::testing::scoped_paimon_prepare_hooks observe(
        *con.context, {}, {}, {}, UINT64_MAX, {}, [&](auto const& read, auto const& plan) {
          original =
            read.schema_id == 0 && read.snapshot_id == 2 && plan.schema_id == 0 &&
            plan.snapshot_id == 2 &&
            plan.admission == sirius::op::scan::paimon_split_decision::missing_split_eligibility;
        });
      return con.Query(latest);
    }();
    CHECK(original);
    REQUIRE(state->next == mutation::action::idle);
    if (fallback) {
      check_rows(*bound);
    } else {
      REQUIRE(bound->HasError());
      INFO(bound->GetError());
      CHECK(bound->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
      CHECK(bound->GetError().find("missing_split_eligibility") != std::string::npos);
      CHECK(bound->RowCount() == 0);
    }
    after = ctx->get_transparent_execution_stats();
    CHECK(after.executions == before.executions + 1);
    CHECK(after.fallbacks == before.fallbacks + fallback);
    auto stale = con.Query(latest);
    REQUIRE(stale->HasError());
    CHECK(stale->GetErrorType() == duckdb::ExceptionType::BINDER);
    CHECK(stale->GetError().find("amount") != std::string::npos);
    // A new bind sees schema 1. Native evolution is outside the admitted profile.
    fixture.run_ok("SET enable_duckdb_fallback=true");
    auto renamed = con.Query(prefix + ") WHERE amount_new >= 5.00 ORDER BY id");
    check_rows(*renamed);
    after = ctx->get_transparent_execution_stats();
    CHECK(after.executions == before.executions + 1);
    CHECK(after.fallbacks == before.fallbacks + fallback + 1);
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    CHECK(ctx->admission_counts().active_queries == 0);
    CHECK(ctx->admission_counts().queued_queries == 0);

    // Publish only on y after binding. In one direction x has already
    // qualified when y declines. In the other, x must not be read at all.
    using route = sirius::op::scan::paimon_split_decision;
    sirius::test::disabled_optimizers_guard fixed_order{con, "join_order,build_side_probe_side"};
    fixture.run_ok(fallback ? "SET enable_duckdb_fallback=true"
                            : "SET enable_duckdb_fallback=false");
    auto hosts =
      ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    REQUIRE_FALSE(hosts.empty());
    auto x = "(SELECT id FROM paimon_scan(" + duckdb::Value(source.string()).ToSQLString() +
             ", snapshot_from_id=1) WHERE amount >= 5.00) x";
    auto y     = "(" + prefix + ") WHERE amount >= 5.00) y";
    auto trace = (fs::path(temp.directory) / "mixed.trace").string();
    for (bool first : {false, true}) {
      CAPTURE(first);
      fs::rename(table / "schema/schema-1", table / "pending");
      auto sql = "SELECT x.id * 10 + y.id AS id FROM " +
                 (first ? y + " CROSS JOIN " + x : x + " CROSS JOIN " + y) + " ORDER BY id";
      auto check_join = [](duckdb::QueryResult& result) {
        check_signed_bigints(result, "id", {{"11"}, {"11"}, {"11"}, {"11"}, {"13"}, {"13"}});
      };
      sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace);
      before = ctx->get_transparent_execution_stats();
      check_join(*con.Query(sql));
      after = ctx->get_transparent_execution_stats();
      REQUIRE(after.executions == before.executions + 1);
      REQUIRE(after.fallbacks == before.fallbacks);
      REQUIRE(fs::remove(trace));
      auto const available    = hosts.front()->get_available_memory();
      auto const reservations = hosts.front()->get_active_reservation_count();
      state->next             = mutation::action::publish;
      std::vector<route> planned;
      auto mixed = [&] {
        sirius::planner::testing::scoped_paimon_prepare_hooks observe(
          *con.context, {}, {}, {}, UINT64_MAX, {}, [&](auto const&, auto const& plan) {
            planned.push_back(plan.admission);
          });
        return con.Query(sql);
      }();
      REQUIRE(state->next == mutation::action::idle);
      auto const missing = route::missing_split_eligibility;
      CHECK(planned == (first ? std::vector{missing} : std::vector{route::raw, missing}));
      if (fallback) {
        check_join(*mixed);
      } else {
        REQUIRE(mixed->HasError());
        INFO(mixed->GetError());
        CHECK(mixed->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
        CHECK(mixed->GetError().find(
                first ? "[input 0: Paimon missing_split_eligibility] [input 1: not admitted]"
                      : "[input 0: not admitted] [input 1: Paimon missing_split_eligibility]") !=
              std::string::npos);
        CHECK(mixed->RowCount() == 0);
      }
      mixed.reset();
      auto const declined = ctx->get_transparent_execution_stats();
      CHECK(declined.executions == after.executions);
      CHECK(declined.fallbacks == after.fallbacks + fallback);
      CHECK(declined.runtime_fallbacks == before.runtime_fallbacks);
      CHECK(declined.fallback_replans == before.fallback_replans);
      CHECK_FALSE(fs::exists(trace));
      CHECK(ctx->get_scan_manager().num_active_queries() == 0);
      CHECK(hosts.front()->get_available_memory() == available);
      CHECK(hosts.front()->get_active_reservation_count() == reservations);
    }
  }
}

TEST_CASE("Paimon signed admission cancels and resumes behind occupied SQL slots",
          "[.][paimon_signed_sql]")
{
  using namespace std::chrono_literals;
  namespace fs = std::filesystem;
  auto table   = sirius::test::integration_config_path().parent_path() /
               "data/paimon_conformance/warehouse/reference.db/append_basic";
  auto from   = "SELECT id FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString();
  auto old    = from + ", snapshot_from_id=1) WHERE amount >= 5.00 ORDER BY id";
  auto latest = from + ", snapshot_from_id=2) WHERE amount >= 5.00 ORDER BY id";
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::scoped_temp_directory temp;
  auto yaml = fs::path(temp.directory) / "queue.yaml";
  write_small_host_config(yaml);
  // Fill both execution slots but leave one Paimon permit free. The next
  // signed query must reach the observable execution queue before reserving HOST.
  REQUIRE((std::ofstream(yaml, std::ios::app) << "  max_concurrent_queries: 2\n").good());
  sirius::util::env_guard const small("SIRIUS_TEST_INTEGRATION_CONFIG", yaml.string());
  sirius::test::GpuExecutionFixture fixture;
  load_signed_paimon(fixture);
  fixture.run_ok("SET gpu_execution=false");
  auto file = duckdb::Value((fs::path(temp.directory) / "other.parquet").string()).ToSQLString();
  fixture.run_ok("COPY (SELECT 42::BIGINT AS x) TO " + file + " (FORMAT PARQUET)");
  auto other = "SELECT x FROM read_parquet(" + file + ")";
  fixture.run_ok("SET gpu_execution=true");
  fixture.run_ok("SET enable_duckdb_fallback=false");
  auto& con = *fixture.con;
  auto ctx  = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  REQUIRE(ctx->get_config().max_concurrent_queries() == 2);
  duckdb::Connection first(*fixture.db), second(*fixture.db);
  for (auto* client : {&first, &second}) {
    for (auto sql : {"SET gpu_execution=true",
                     "SET enable_paimon_gpu=true",
                     "SET enable_duckdb_fallback=false"})
      REQUIRE_FALSE(client->Query(sql)->HasError());
  }
  fixture.run_ok(other);
  fixture.run_ok(latest);
  // Bound the rendezvous as in the HOST case. Give the waiter a separate
  // deadline for queueing and execution if a permit fails to return.
  constexpr auto watchdog = 10s;
  fixture.run_ok(
    "SET max_execution_time=" +
    std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(2 * watchdog).count()));
  auto hosts = ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  REQUIRE_FALSE(hosts.empty());
  auto& host        = *hosts.front();
  auto reservations = host.get_active_reservation_count();
  auto capacity     = host.get_available_memory();
  auto before       = ctx->get_transparent_execution_stats();
  auto await        = [&](auto ready) {
    auto end = std::chrono::steady_clock::now() + watchdog;
    while (!ready() && std::chrono::steady_clock::now() < end)
      std::this_thread::yield();
    return ready();
  };
  std::promise<void> release;
  std::atomic<unsigned> opened{0};
  struct reset_hook {
    duckdb::SiriusContext& ctx;
    ~reset_hook() { ctx.window_repository_hook_for_testing = {}; }
  } reset{*ctx};
  ctx->window_repository_hook_for_testing = [&, gate = release.get_future().share()](auto) {
    ++opened;
    if (gate.wait_for(watchdog) != std::future_status::ready)
      throw std::runtime_error("SQL slot gate timed out");
  };
  auto a = std::async(std::launch::async, [&] { return first.Query(old); });
  auto b = std::async(std::launch::async, [&] { return second.Query(other); });
  REQUIRE(await([&] { return opened == 2; }));
  REQUIRE(ctx->admission_counts().active_queries == 2);
  auto held      = host.get_active_reservation_count();
  auto available = host.get_available_memory();
  auto queue     = [&] {
    auto pending = std::async(std::launch::async, [&] { return con.Query(latest); });
    REQUIRE(await([&] { return ctx->admission_counts().queued_queries == 1; }));
    CHECK(ctx->admission_counts().active_queries == 2);
    CHECK(host.get_active_reservation_count() == held);
    CHECK(host.get_available_memory() == available);
    return pending;
  };
  auto interrupted = queue();
  con.Interrupt();
  REQUIRE(interrupted.wait_for(watchdog) == std::future_status::ready);
  auto cancelled = interrupted.get();
  REQUIRE(cancelled->HasError());
  CHECK(cancelled->GetErrorType() == duckdb::ExceptionType::INTERRUPT);
  CHECK(cancelled->RowCount() == 0);
  CHECK(ctx->admission_counts().queued_queries == 0);
  CHECK(ctx->admission_counts().active_queries == 2);
  auto retry = queue();
  CHECK(opened.load() == 2);
  release.set_value();
  auto check =
    [&](auto& pending, char const* column, std::vector<std::vector<std::string>> expected) {
      REQUIRE(pending.wait_for(watchdog) == std::future_status::ready);
      auto result = pending.get();
      check_signed_bigints(*result, column, expected);
    };
  check(a, "id", {{"1"}, {"1"}});
  check(b, "x", {{"42"}});
  check(retry, "id", {{"1"}, {"1"}, {"3"}});
  CHECK(opened.load() == 3);
  auto after = ctx->get_transparent_execution_stats();
  CHECK(after.executions == before.executions + 3);
  CHECK(after.fallbacks == before.fallbacks);
  CHECK(after.fallback_replans == before.fallback_replans);
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  CHECK(ctx->admission_counts().active_queries == 0);
  CHECK(ctx->admission_counts().queued_queries == 0);
  CHECK(ctx->get_scan_manager().num_active_queries() == 0);
  CHECK(host.get_active_reservation_count() == reservations);
  CHECK(host.get_available_memory() == capacity);
}

TEST_CASE("Paimon planning and device waits honor query deadlines", "[.][paimon_signed_sql]")
{
  using namespace std::chrono_literals;
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::GpuExecutionFixture fixture;
  load_signed_paimon(fixture);
  fixture.run_ok("SET enable_duckdb_fallback=false");
  auto& con = *fixture.con;
  auto ctx  = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  auto table = sirius::test::integration_config_path().parent_path() /
               "data/paimon_conformance/warehouse/reference.db/append_basic";
  auto sql = "SELECT id FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
             ", snapshot_from_id=2) WHERE amount >= 5.00 ORDER BY id";
  fixture.run_ok(sql);
  auto hosts = ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  REQUIRE_FALSE(hosts.empty());
  auto& host        = *hosts.front();
  auto capacity     = host.get_available_memory();
  auto reservations = host.get_active_reservation_count();
  std::optional<duckdb::Connection> outer(std::in_place, *fixture.db);
  REQUIRE_FALSE(con.context->base_context);
  enum class stage { sdk, sdk_fallback, first_error, device, outer_device, cancel, ready, close };
  for (auto phase : {stage::sdk,
                     stage::sdk_fallback,
                     stage::first_error,
                     stage::device,
                     stage::outer_device,
                     stage::cancel,
                     stage::ready,
                     stage::close}) {
    CAPTURE(static_cast<int>(phase));
    bool const closing = phase == stage::close;
    bool const cancel  = phase == stage::cancel || closing;
    std::optional<duckdb::Connection> victim;
    if (closing) {
      victim.emplace(*fixture.db);
      for (auto setting : {"SET gpu_execution=true",
                           "SET enable_paimon_gpu=true",
                           "SET enable_duckdb_fallback=true"})
        REQUIRE_FALSE(victim->Query(setting)->HasError());
    }
    auto& client = closing ? *victim : con;
    std::shared_ptr<void const> consumer;
    bool read = false, advanced = false, polled = false, worker_clear = false;
    bool const sdk = phase == stage::sdk || phase == stage::sdk_fallback;
    auto device    = !sdk && phase != stage::first_error;
    fixture.run_ok(device || phase == stage::sdk_fallback ? "SET enable_duckdb_fallback=true"
                                                          : "SET enable_duckdb_fallback=false");
    // Match the warmed HOST test budget. The SDK observer spans the entire
    // budget so the caller must notice expiry before accepting a ready plan.
    constexpr auto budget = 1000ms;
    if (sdk) fixture.run_ok("SET max_execution_time=" + std::to_string(budget.count()));
    auto before = ctx->get_transparent_execution_stats();
    std::stop_token execution_stop;
    std::promise<void> injected;
    std::atomic<bool> missed_poll{false};
    REQUIRE(ctx->get_scan_manager().num_active_queries() == 0);
    if (phase == stage::outer_device) con.context->base_context = outer->context;
    if (device) {
      // The scan enters the registry after the startup checks and before
      // the owner polls in await_query_completion.
      ctx->window_repository_hook_for_testing = [&](auto id) {
        auto completion         = ctx->window_completion(id);
        execution_stop          = completion->execution_stop_token();
        completion->interrupted = [&,
                                   check = completion->interrupted,
                                   owner = std::this_thread::get_id(),
                                   ready = injected.get_future().share(),
                                   end   = std::chrono::steady_clock::now() + 10s] {
          if (std::this_thread::get_id() != owner) {
            // The independent scan driver can otherwise finish this tiny
            // query before the first owner poll. Bound a missed rendezvous
            // by the same watchdog as the HOST cancellation test.
            if (ready.wait_until(end) != std::future_status::ready) missed_poll = true;
            return check();
          }
          if (!polled && ctx->get_scan_manager().num_active_queries()) {
            polled = true;
            if (cancel) {
              client.Interrupt();
            } else {
              auto& target                   = phase == stage::outer_device ? *outer : con;
              target.context->query_deadline = 1;
            }
            // Close only the idle peer while the interrupted scan is registered.
            // The query thread still owns the executing connection.
            worker_clear = !std::async(std::launch::async, [&] {
                              if (closing) outer.reset();
                              return check();
                            }).get();
            injected.set_value();
          }
          // Simulate expiry after the last poll. Let the real future finish
          // successfully so only the check before publication can catch it.
          return phase == stage::ready && polled ? false : check();
        };
      };
    }
    auto result = [&] {
      sirius::planner::testing::scoped_paimon_prepare_hooks hooks(
        *client.context,
        {},
        [&](size_t, uint64_t&, uint64_t&) {
          advanced = true;
          if (phase == stage::first_error) {
            con.context->query_deadline = 1;
            throw std::runtime_error("first planning failure");
          }
        },
        {},
        UINT64_MAX,
        {},
        [&](auto const&, auto const& plan) {
          if (closing) consumer = plan.owner;
          read = true;
          if (sdk) std::this_thread::sleep_for(budget);
        });
      return client.Query(sql);
    }();
    ctx->window_repository_hook_for_testing = {};
    con.context->base_context.reset();
    if (phase == stage::outer_device) outer->context->query_deadline.SetInvalid();
    if (sdk) fixture.run_ok("RESET max_execution_time");
    CHECK(read);
    CHECK(advanced == !sdk);
    CHECK(polled == device);
    CHECK_FALSE(missed_poll.load());
    CHECK(worker_clear == (device && !cancel));
    CHECK(execution_stop.stop_requested() == (device && phase != stage::ready));
    REQUIRE(result->HasError());
    INFO(result->GetError());
    CHECK(result->RowCount() == 0);
    if (phase == stage::first_error) {
      CHECK(result->GetErrorType() != duckdb::ExceptionType::INTERRUPT);
      CHECK(result->GetError().find("first planning failure") != std::string::npos);
    } else {
      CHECK(result->GetErrorType() == duckdb::ExceptionType::INTERRUPT);
      CHECK((result->GetError().find("Query exceeded maximum execution time") !=
             std::string::npos) == (!cancel));
    }
    result.reset();
    auto after = ctx->get_transparent_execution_stats();
    CHECK(after.executions == before.executions + device);
    CHECK(after.fallbacks == before.fallbacks);
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    CHECK(ctx->admission_counts().active_queries == 0);
    CHECK(ctx->admission_counts().queued_queries == 0);
    CHECK(ctx->get_scan_manager().num_active_queries() == 0);
    if (closing) {
      REQUIRE_FALSE(outer);
      REQUIRE(consumer);
      // Query, hooks and result have all retired. The SDK plan owner alone
      // must keep the statement reservation across the connection close.
      victim.reset();
      CHECK(host.get_active_reservation_count() > reservations);
      CHECK(host.get_available_memory() < capacity);
      std::weak_ptr<void const> owner = consumer;
      consumer.reset();
      CHECK(owner.expired());
    }
    CHECK(host.get_available_memory() == capacity);
    CHECK(host.get_active_reservation_count() == reservations);
    auto next = con.Query(sql);
    REQUIRE_FALSE(next->HasError());
    auto recovered = ctx->get_transparent_execution_stats();
    CHECK(recovered.executions == after.executions + 1);
    CHECK(recovered.fallbacks == after.fallbacks);
    CHECK(recovered.runtime_fallbacks == after.runtime_fallbacks);
    CHECK(fixture.collect_rows(*next, false) ==
          std::vector<std::vector<std::string>>{{"1"}, {"1"}, {"3"}});
  }
}

TEST_CASE("Paimon HOST admission waits outside the execution slot", "[.][paimon_signed_sql]")
{
  namespace sm = sirius::scan_manager;
  using namespace std::chrono_literals;
  auto table = sirius::test::integration_config_path().parent_path() /
               "data/paimon_conformance/warehouse/reference.db/append_basic";
  auto sql = "SELECT id FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
             ", snapshot_from_id=2) WHERE amount >= 5.00 ORDER BY id";
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::scoped_temp_directory temp;
  auto yaml = std::filesystem::path(temp.directory) / "host.yaml";
  for (bool impossible : {false, true}) {
    CAPTURE(impossible);
    write_small_host_config(yaml);
    if (impossible) {
      // One consumer per configured block leaves less than one block per
      // query after mandatory spill headroom, even with no live allocations.
      std::ofstream config(yaml, std::ios::app);
      config << "  max_concurrent_queries: 512\n";
      REQUIRE(config.good());
    }
    sirius::util::env_guard const small("SIRIUS_TEST_INTEGRATION_CONFIG", yaml.string());
    sirius::test::GpuExecutionFixture fixture;
    load_signed_paimon(fixture);
    fixture.run_ok("SET enable_duckdb_fallback=false");
    auto& con = *fixture.con;
    auto ctx  = sirius::test::get_registered_sirius_context(con);
    REQUIRE(ctx);
    auto hosts =
      ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    REQUIRE_FALSE(hosts.empty());
    auto& host = *hosts.front();
    sm::host_reservation_provider provider(ctx->get_memory_manager());
    // First use can populate the runtime's small pinned pools. Establish one
    // baseline after warming this query, then compare every attempt to it.
    if (!impossible) fixture.run_ok(sql);
    auto const capacity     = host.get_available_memory();
    auto const reservations = host.get_active_reservation_count();
    REQUIRE(capacity > 0);
    CAPTURE(capacity, reservations);

    enum class action {
      available,
      release,
      exhaust,
      deadline,
      cancel,
      unavailable,
      delayed_release,
      partial_release
    };
    auto run = [&](action mode) {
      CAPTURE(static_cast<int>(mode));
      bool const contend      = mode != action::available;
      bool const delayed      = mode == action::delayed_release || mode == action::partial_release;
      bool const returns_host = mode == action::release || delayed;
      bool const success      = !impossible && (!contend || returns_host);
      bool const timed        = mode == action::deadline || delayed;
      // Hold for half a query budget after an observed refusal. The remaining
      // half allows the warmed single-scan query to finish. No latency assertion.
      constexpr auto budget = 1000ms;
      if (timed) fixture.run_ok("SET max_execution_time=" + std::to_string(budget.count()));
      auto const before = ctx->get_transparent_execution_stats();
      auto const slots  = ctx->admission_counts().completed_queries;
      paimon_envelopes probe(*ctx);
      std::optional<sm::reservation_grant> held, partial;
      sm::backing_blocks blocks{};
      auto const block = provider.allocation_granularity(host.get_id());
      if (mode == action::partial_release) {
        REQUIRE(capacity > block);
        partial = provider.request(host.get_id(), block);
        REQUIRE(partial);
      }
      if (contend) {
        auto const remaining = host.get_available_memory();
        held                 = provider.request(host.get_id(), remaining);
        REQUIRE(held);
        blocks = held->handle->allocate_blocks(remaining);
        REQUIRE(host.get_available_memory() == 0);
      }
      auto release = [&] {
        blocks = {};
        provider.release(std::move(*held));
        held.reset();
      };
      // This fixture has one client. Only dropping an execution permit advances
      // completed_queries. Planning and the Paimon FIFO use different counters.
      auto pending            = std::async(std::launch::async, [&] { return con.Query(sql); });
      constexpr auto watchdog = 10s;  // As in the signed cancellation test, only a hang guard.
      auto const end          = std::chrono::steady_clock::now() + watchdog;
      if (contend) {
        while (ctx->admission_counts().completed_queries == slots &&
               pending.wait_for(0ms) != std::future_status::ready &&
               std::chrono::steady_clock::now() < end)
          std::this_thread::yield();
        auto const rejected = ctx->admission_counts();
        CHECK(rejected.completed_queries > slots);
        CHECK(rejected.active_queries == 0);
        CHECK(host.get_available_memory() == 0);
        if (partial) {
          // A block returned and reclaimed by another consumer cannot fund
          // even the SDK pool plus the mandatory spare block. Stay off-slot.
          provider.release(std::move(*partial));
          CHECK(host.get_available_memory() == block);
          CHECK(pending.wait_for(budget / 4) == std::future_status::timeout);
          CHECK(ctx->admission_counts().completed_queries == slots + 1);
          CHECK(ctx->admission_counts().active_queries == 0);
          partial = provider.request(host.get_id(), block);
          CHECK(partial);
          CHECK(host.get_available_memory() == 0);
          CHECK(pending.wait_for(budget / 4) == std::future_status::timeout);
          CHECK(ctx->admission_counts().completed_queries == slots + 1);
          CHECK(ctx->admission_counts().active_queries == 0);
          if (partial) provider.release(std::move(*partial));
        } else if (delayed) {
          CHECK(pending.wait_for(budget / 2) == std::future_status::timeout);
          CHECK(ctx->admission_counts().completed_queries == slots + 1);
          CHECK(ctx->admission_counts().active_queries == 0);
        }
        if (returns_host) release();
        if (mode == action::cancel) con.Interrupt();
        if (mode == action::unavailable) ctx->mark_runtime_unavailable();
      }
      auto const done = pending.wait_until(end) == std::future_status::ready;
      if (!done) con.Interrupt();
      if (held) release();
      auto result = pending.get();
      REQUIRE(done);
      REQUIRE(result);
      INFO((result->HasError() ? result->GetError() : ""));
      auto const counts   = ctx->admission_counts();
      auto const attempts = counts.completed_queries - slots;
      CAPTURE(attempts);
      // Unchanged HOST capacity must not churn execution admissions.
      CHECK(attempts == (returns_host ? 2 : 1));
      CHECK(counts.active_queries == 0);
      CHECK(counts.queued_queries == 0);
      CHECK(probe.calls == (success ? 1 : 0));
      auto const after = ctx->get_transparent_execution_stats();
      CHECK(after.executions == before.executions + success);
      CHECK(after.fallbacks == before.fallbacks);
      CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
      CHECK(after.fallback_replans == before.fallback_replans);
      if (success) {
        REQUIRE_FALSE(result->HasError());
        CHECK(fixture.collect_rows(*result, false) ==
              std::vector<std::vector<std::string>>{{"1"}, {"1"}, {"3"}});
      } else {
        REQUIRE(result->HasError());
        CHECK(result->RowCount() == 0);
        if (mode == action::cancel || mode == action::deadline) {
          CHECK(result->GetErrorType() == duckdb::ExceptionType::INTERRUPT);
          if (mode == action::deadline)
            CHECK(result->GetError().find("Query exceeded maximum execution time") !=
                  std::string::npos);
        } else if (mode == action::unavailable) {
          CHECK(result->GetError().find("Sirius GPU runtime is unavailable") != std::string::npos);
        } else {
          CHECK(result->GetError().find("Paimon HOST share cannot fund one block") !=
                std::string::npos);
        }
      }
      result.reset();
      CHECK(host.get_available_memory() == capacity);
      CHECK(host.get_active_reservation_count() == reservations);
      if (timed) fixture.run_ok("RESET max_execution_time");
    };
    run(action::available);
    if (impossible) continue;
    // One block of repeated BIGINTs gives the signed reader a compressible
    // input with a real, measurable surplus after binding.
    auto warehouse = std::filesystem::path(temp.directory) / "warehouse";
    auto rows      = provider.allocation_granularity(host.get_id()) / sizeof(int64_t);
    fixture.run_ok("SET gpu_execution=false");
    fixture.run_ok("ATTACH " + duckdb::Value(warehouse.string()).ToSQLString() +
                   " AS pm (TYPE paimon)");
    fixture.run_ok("CREATE SCHEMA pm.d");
    fixture.run_ok("CREATE TABLE pm.d.repeated (v BIGINT)");
    fixture.run_ok("INSERT INTO pm.d.repeated SELECT 1::BIGINT FROM range(" + std::to_string(rows) +
                   ")");
    fixture.run_ok("DETACH pm");
    fixture.run_ok("SET gpu_execution=true");
    auto scan = "SELECT sum(v) FROM paimon_scan(" +
                duckdb::Value((warehouse / "d.db/repeated").string()).ToSQLString() + ")";
    fixture.run_ok(scan);
    for (bool busy : {true, false}) {
      CAPTURE(busy);
      auto trace = (warehouse / (busy ? "busy.trace" : "idle.trace")).string();
      sirius::util::env_guard const capture("SIRIUS_PAIMON_TRACE", trace);
      auto before = ctx->get_transparent_execution_stats();
      sirius::exec::query_admission::permit peer;
      uint64_t initial = 0, final_grant = 0;
      sirius::planner::testing::scoped_paimon_prepare_hooks hooks(
        *con.context, {}, {}, [&](size_t) {
          initial = capacity - host.get_available_memory();
          if (busy) peer = ctx->try_paimon_grant();
        });
      cucascade::utils::on_scope_exit reset{
        [&]() noexcept { ctx->window_repository_hook_for_testing = {}; }};
      ctx->window_repository_hook_for_testing = [&](auto) {
        final_grant = capacity - host.get_available_memory();
      };
      auto result = con.Query(scan);
      REQUIRE_FALSE(result->HasError());
      CHECK(fixture.collect_rows(*result, false) ==
            std::vector<std::vector<std::string>>{{std::to_string(rows)}});
      REQUIRE(bool(peer) == busy);
      REQUIRE(final_grant > 0);
      CHECK((busy ? final_grant == initial : final_grant < initial));
      std::ifstream input(trace);
      std::string bind;
      REQUIRE(std::getline(input, bind).good());
      CHECK(bind.find("\"host_granted\":" + std::to_string(initial) + ",") != std::string::npos);
      CHECK(bind.find(busy ? R"("host_trim":"contention")" : R"("host_trim":"attempted")") !=
            std::string::npos);
      CHECK(bind.find("\"host_after_bind\":" + std::to_string(final_grant) + ",") !=
            std::string::npos);
      auto after = ctx->get_transparent_execution_stats();
      CHECK(after.executions == before.executions + 1);
      CHECK(after.fallbacks == before.fallbacks);
      CHECK(after.fallback_replans == before.fallback_replans);
      CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
      CHECK(host.get_available_memory() == capacity);
      CHECK(host.get_active_reservation_count() == reservations);
    }
    run(action::release);
    run(action::exhaust);
    run(action::deadline);
    run(action::cancel);
    run(action::available);  // Same connection and single Paimon permit after cancellation.
    run(action::delayed_release);
    run(action::partial_release);
    run(action::unavailable);
  }
}
#endif

#if defined(SIRIUS_PAIMON_NATIVE_SCAN) && defined(SIRIUS_PAIMON_MOR)
TEST_CASE("Paimon MOR value pushdown preserves snapshot visibility",
          "[.][paimon_signed_capabilities]")
{
  namespace scan     = sirius::op::scan;
  namespace pq       = scan::paimon_parquet;
  namespace physical = scan::physical_read;
  using node         = pq::filter_node;
  using rows         = std::vector<std::vector<std::string>>;
  auto const* root   = std::getenv("SIRIUS_PAIMON_KEYED_DB");
  REQUIRE(root);
  REQUIRE(std::filesystem::path(root).is_absolute());
  auto const path = (std::filesystem::path(root) / "mor").string();
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::GpuExecutionFixture fixture;
  load_signed_paimon(fixture);
  fixture.run_ok("SET enable_duckdb_fallback=false");
  auto ctx = sirius::test::get_registered_sirius_context(*fixture.con);
  REQUIRE(ctx);

  auto check = [&](int snapshot, bool equality, rows const& expected) {
    auto sql = "SELECT o_orderkey FROM paimon_scan(" + duckdb::Value(path).ToSQLString() +
               ",snapshot_from_id=" + std::to_string(snapshot) + ") WHERE o_custkey " +
               (equality ? "= 107" : "IN (107,207,307,407)") + " ORDER BY o_orderkey";
    CAPTURE(sql);
    // DuckDB can rewrite a short IN to a disjunction of equalities.
    node list{node::op::in_list, 1};
    node disjunction{node::op::or_op};
    for (auto value : {107, 207, 307, 407}) {
      pq::filter_literal lit{pq::filter_literal::kind::bigint, value};
      list.literals.push_back(lit);
      disjunction.children.push_back(node{node::op::equal, 1, {lit}});
    }
    auto matches = [&](node const& filter) {
      return equality ? filter == disjunction.children.front()
                      : filter == list || filter == disjunction;
    };

    // The planning worker is joined before Query returns. Copy no SDK handles out of it.
    size_t calls = 0;
    bool bound = false, sdk_value = false, early_filter = false;
    std::string predicate;
    sirius::planner::testing::scoped_paimon_prepare_hooks hooks(
      *fixture.con->context,
      {},
      {},
      {},
      UINT64_MAX,
      {},
      [&](scan::paimon_read_metadata const& input, scan::paimon_append_plan const& plan) {
        ++calls;
        bound =
          input.snapshot_id == snapshot && plan.snapshot_id == snapshot &&
          (plan.admission == scan::paimon_split_decision::merge || plan.partition_pruned_empty);
        if (input.filter && matches(*input.filter))
          predicate = equality                                       ? "equal"
                      : input.filter->operation == node::op::in_list ? "in"
                                                                     : "or";
        for (auto const& split : plan.raw_splits) {
          for (auto const& file : split->files)
            early_filter |= file.pushdown_filter.has_value();
          // Overlapping runs suppress value predicates. The initial single-run
          // snapshot exposes the actual SDK predicate before Sirius drops it for MOR.
          if (snapshot != 1 || sdk_value) continue;
          auto const* descriptor = plan.descriptor(split->split_index);
          if (!descriptor) continue;
          for (auto const& file : descriptor->Files()) {
            auto pred = file.GetPushDownPredicate();
            if (!pred) continue;
            auto fields = physical::schema(file.GetFileReadSchema());
            std::optional<pq::field> column;
            auto resolve = [&](int32_t ordinal) -> pq::field const* {
              column = physical::fixed_field(fields.at(ordinal));
              return column && column->name == "o_custkey" ? &*column : nullptr;
            };
            uint64_t room = UINT64_MAX;
            auto actual   = physical::convert_sdk_predicate(pred, resolve, room, [] {});
            sdk_value     = actual && matches(*actual);
            if (sdk_value) break;
          }
        }
      });
    auto const before = ctx->get_transparent_execution_stats();
    auto result       = fixture.con->Query(sql);
    REQUIRE(result);
    INFO((result->HasError() ? result->GetError() : ""));
    REQUIRE_FALSE(result->HasError());
    auto const after = ctx->get_transparent_execution_stats();
    CHECK(calls == 1);
    CHECK(bound);
    CAPTURE(predicate);
    CHECK_FALSE(predicate.empty());
    if (snapshot == 1) CHECK(sdk_value);
    CHECK_FALSE(early_filter);
    CHECK(after.executions == before.executions + 1);
    CHECK(after.fallbacks == before.fallbacks);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    CHECK(after.fallback_replans == before.fallback_replans);
    REQUIRE(result->ColumnCount() == 1);
    CHECK(result->GetTypes().at(0) == duckdb::LogicalType::BIGINT);
    CHECK(fixture.collect_rows(*result, false) == expected);
  };
  std::array<rows, 4> const visible{rows{{"1"}, {"2"}, {"3"}}, rows{{"4"}}, rows{}, rows{}};
  for (size_t i = 0; i < visible.size(); ++i) {
    check(i + 1, false, visible[i]);
    check(i + 1, true, i == 0 ? rows{{"1"}} : rows{});
  }
}

TEST_CASE("Paimon statement floor decline preserves the bound join in every registration order",
          "[.][paimon_signed_capabilities]")
{
  namespace fs = std::filesystem;
  using route  = sirius::op::scan::paimon_split_decision;
  using rows   = std::vector<std::vector<std::string>>;
  auto root    = std::getenv("SIRIUS_PAIMON_KEYED_DB");
  REQUIRE(root);
  REQUIRE(fs::path(root).is_absolute());
  sirius::test::scoped_temp_directory temp;
  auto dir   = fs::path(temp.directory);
  auto table = dir / "reference.db" / "append_basic";
  fs::create_directories(table.parent_path());
  fs::copy(sirius::test::integration_config_path().parent_path() /
             "data/paimon_conformance/warehouse/reference.db/append_basic",
           table,
           fs::copy_options::recursive);
  auto latest = table / "snapshot" / "LATEST";
  auto second = table / "snapshot" / "snapshot-2";
  auto held   = dir / "held";
  fs::rename(second, held);
  REQUIRE((std::ofstream(latest) << "1").good());

  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::GpuExecutionFixture fixture;
  load_signed_paimon(fixture);
  auto& con = *fixture.con;
  sirius::test::disabled_optimizers_guard fixed_order{con, "join_order,build_side_probe_side"};
  auto ctx = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  auto hosts = ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  REQUIRE_FALSE(hosts.empty());
  auto append = "(SELECT id FROM paimon_scan(" + duckdb::Value(table.string()).ToSQLString() +
                ") WHERE amount >= 5.00) a";
  auto keyed = "(SELECT o_custkey FROM paimon_scan(" +
               duckdb::Value((fs::path(root) / "mor").string()).ToSQLString() +
               ", snapshot_from_id=1) WHERE o_orderkey = ";
  auto mor = keyed + "1) m";

  for (bool reverse : {false, true}) {
    for (bool empty_tail : {false, true}) {
      auto sql = std::string("SELECT a.id + m.o_custkey") +
                 (empty_tail ? " + e.o_custkey FROM " : " FROM ") +
                 (reverse ? append + " CROSS JOIN " + mor : mor + " CROSS JOIN " + append);
      std::vector<route> order =
        reverse ? std::vector{route::raw, route::merge} : std::vector{route::merge, route::raw};
      if (empty_tail) {
        sql += " CROSS JOIN " + keyed + "999999) e";
        order.push_back(route::empty);
      }
      auto expected = empty_tail ? rows{} : rows{{"108"}, {"108"}};
      auto run      = [&](uint64_t strict, bool decline, bool fallback) {
        CAPTURE(sql, strict, decline, fallback);
        fixture.run_ok(fallback ? "SET enable_duckdb_fallback=true"
                                : "SET enable_duckdb_fallback=false");
        auto const trace = (dir / "floor.trace").string();
        fs::remove(trace);
        sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace);
        std::vector<route> seen;
        std::vector<uint64_t> resident_bytes;
        uint64_t total          = 0;
        auto const before       = ctx->get_transparent_execution_stats();
        auto const available    = hosts.front()->get_available_memory();
        auto const reservations = hosts.front()->get_active_reservation_count();
        sirius::planner::testing::scoped_paimon_prepare_hooks hooks(
          *con.context, {}, {}, {}, strict, [&](route actual, uint64_t device, uint64_t resident) {
            seen.push_back(actual);
            resident_bytes.push_back(resident);
            total += device;
            // Publish only after all SDK plans exist. A rebind would add 3 + 107.
            if (decline && fallback && seen.size() == order.size()) {
              fs::rename(held, second);
              if (!(std::ofstream(latest) << "2")) throw std::runtime_error("publish failed");
            }
          });
        auto result = con.Query(sql);
        REQUIRE(result);
        INFO((result->HasError() ? result->GetError() : ""));
        REQUIRE(seen == order);
        // The append input retains file paths, MOR retains its layout, and
        // the pruned tail constructs neither. Check both registration orders.
        REQUIRE(resident_bytes.size() == order.size());
        for (size_t i = 0; i < order.size(); ++i) {
          CAPTURE(i, resident_bytes[i]);
          CHECK((resident_bytes[i] != 0) == (order[i] != route::empty));
        }
        auto const after = ctx->get_transparent_execution_stats();
        CHECK(after.executions == before.executions + !decline);
        CHECK(after.fallbacks == before.fallbacks + (decline && fallback));
        CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
        CHECK(after.fallback_replans == before.fallback_replans);
        CHECK(fs::exists(trace) == !decline);
        if (decline && !fallback) {
          REQUIRE(result->HasError());
          CHECK(result->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
          CHECK(result->GetError().find("Paimon floors exceed query limit") != std::string::npos);
          CHECK(result->RowCount() == 0);
        } else {
          REQUIRE_FALSE(result->HasError());
          CHECK(fixture.collect_rows(*result, false) == expected);
        }
        if (decline && fallback) {
          fs::rename(second, held);
          REQUIRE((std::ofstream(latest) << "1").good());
        }
        result.reset();
        CHECK(ctx->admission_counts().active_queries == 0);
        CHECK(ctx->admission_counts().queued_queries == 0);
        CHECK(ctx->get_scan_manager().num_active_queries() == 0);
        // The first unconstrained execution warms the pinned pools. Both
        // exact-floor success and refusal must then return the whole grant.
        if (strict != UINT64_MAX) {
          CHECK(hosts.front()->get_available_memory() == available);
          CHECK(hosts.front()->get_active_reservation_count() == reservations);
        }
        return total;
      };
      // Use this layout's real device floors. No fixed assumption about GPU workspace.
      auto const floor = run(UINT64_MAX, false, false);
      REQUIRE(floor > 0);
      for (bool fallback : {false, true}) {
        auto const refused = run(floor - 1, true, fallback);
        CHECK(refused == floor);
        auto const exact = run(floor, false, fallback);
        CHECK(exact == floor);
      }
    }
  }
}
#endif

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
TEST_CASE("Paimon native SQL requires the selected keyed reader before admission",
          "[.][paimon_signed_capabilities]")
{
  auto const* root = std::getenv("SIRIUS_PAIMON_KEYED_DB");
  REQUIRE(root);
  REQUIRE(std::filesystem::path(root).is_absolute());
  sirius::util::env_guard const enabled("SIRIUS_DISABLE", std::nullopt);
  sirius::test::GpuExecutionFixture fixture;
  load_signed_paimon(fixture);
  auto& con = *fixture.con;
  auto ctx  = sirius::test::get_registered_sirius_context(con);
  REQUIRE(ctx);
  namespace fs   = std::filesystem;
  auto keyed_sql = [](fs::path const& path, int snapshot) {
    return "SELECT o_orderkey,o_custkey FROM paimon_scan(" +
           duckdb::Value(path.string()).ToSQLString() +
           ",snapshot_from_id=" + std::to_string(snapshot) +
           ") WHERE o_custkey % 100 = 7 ORDER BY o_orderkey";
  };
  auto check = [&](fs::path const& table,
                   int snapshot,
                   char const* disabled,
                   std::vector<std::vector<std::string>> const& expected) {
    auto sql = keyed_sql(fs::path(root) / table, snapshot);
    CAPTURE(sql);
    fixture.run_ok("SET enable_duckdb_fallback=false");
    sirius::test::scoped_temp_directory window;
    auto trace = (fs::path(window.directory) / "keyed.trace").string();
    sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace);
    scan_files inventory;
    auto hooks = observe_files(*con.context, inventory);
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
    if (disabled) {
      CHECK_FALSE(fs::exists(trace));
    } else {
      check_scan_trace(trace,
                       sql,
                       snapshot,
                       expected.size(),
                       table.filename() == "mor" ? "merge" : "visibility",
                       std::move(inventory));
    }
  };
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
#ifdef SIRIUS_PAIMON_DV
  {
    // Snapshot 4 needs the sole index. Damage only our copy, after native
    // admission and before the first task opens the deferred DV stream.
    sirius::test::scoped_temp_directory temp;
    auto table  = fs::path(temp.directory) / "tpch.db" / "history";
    auto source = fs::path(root) / "history";
    fs::create_directories(table.parent_path());
    fs::copy(source, table, fs::copy_options::recursive);
    fs::path index;
    for (auto const& file : fs::directory_iterator(table / "index")) {
      if (!file.path().filename().string().starts_with("index-")) continue;
      REQUIRE(index.empty());
      index = file.path();
    }
    REQUIRE_FALSE(index.empty());
    auto original = source / "index" / index.filename();
    REQUIRE_FALSE(fs::equivalent(index, original));
    auto const size = fs::file_size(index);
    REQUIRE(size > 1);
    fixture.run_ok("SET enable_duckdb_fallback=true");
    fixture.run_ok("SET sirius_test_sync_native_checkpoint=true");
    auto const before = ctx->get_transparent_execution_stats();
    auto failed       = [&] {
      cucascade::utils::on_scope_exit reset{
        [&]() noexcept { ctx->native_checkpoint_hook_for_testing = {}; }};
      ctx->native_checkpoint_hook_for_testing = [&](auto& client, auto phase, auto) {
        if (&client == con.context.get() && phase == "before_window")
          fs::resize_file(index, size - 1);
      };
      return con.Query(keyed_sql(table, 4));
    }();
    fixture.run_ok("RESET sirius_test_sync_native_checkpoint");
    REQUIRE(fs::file_size(index) == size - 1);
    REQUIRE(failed->HasError());
    INFO(failed->GetError());
    CHECK(failed->GetError().find("Paimon DV read failed:") != std::string::npos);
    CHECK(failed->GetError().find("paimon_scan: connector policy forbids CPU replay") !=
          std::string::npos);
    CHECK(failed->RowCount() == 0);
    CHECK_THROWS(failed->Fetch());
    auto const after = ctx->get_transparent_execution_stats();
    CHECK(after.executions == before.executions + 1);
    CHECK(after.fallbacks == before.fallbacks);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(ctx->admission_counts().active_queries == 0);
    CHECK(ctx->get_scan_manager().num_active_queries() == 0);
    fs::copy_file(original, index, fs::copy_options::overwrite_existing);
    check(table, 4, nullptr, {{"3552389", "93107"}});
  }
#endif
  check("mor", 1, mor, {{"1", "107"}, {"2", "207"}, {"3", "307"}});
  check("mor", 2, mor, {{"4", "407"}});
  check("mor", 3, mor, {{"2", "607"}});
  check("mor", 4, mor, {{"2", "607"}});
#if defined(SIRIUS_PAIMON_MOR) || defined(SIRIUS_PAIMON_DV)
  auto decline = [&](std::string const& table,
                     int snapshot,
                     bool decline_by_handles,
                     std::vector<std::vector<std::string>> const& expected) {
    sirius::test::scoped_temp_directory temp;
    auto const trace_path =
      (std::filesystem::path(temp.directory) / "keyed_decline.trace").string();
    sirius::util::env_guard const trace_env("SIRIUS_PAIMON_TRACE", trace_path);
    auto const sql = keyed_sql(fs::path(root) / table, snapshot);
    CAPTURE(sql, decline_by_handles);
    sirius::planner::testing::scoped_paimon_prepare_hooks narrow(
      *con.context, {}, [decline_by_handles](size_t, uint64_t& handles, uint64_t& compressed) {
        if (decline_by_handles)
          handles = 1;
        else
          compressed = 1;
      });
    fixture.run_ok("SET enable_duckdb_fallback=false");
    auto const before_denied = ctx->get_transparent_execution_stats();
    auto denied              = con.Query(sql);
    REQUIRE(denied);
    REQUIRE(denied->HasError());
    CHECK(denied->GetErrorType() == duckdb::ExceptionType::NOT_IMPLEMENTED);
    INFO(denied->GetError());
    CHECK(denied->GetError().find(decline_by_handles
                                    ? "Paimon MERGE exceeds file handle share"
                                    : "Paimon file exceeds decode budget") != std::string::npos);
    CHECK(denied->RowCount() == 0);
    CHECK(ctx->get_transparent_execution_stats().executions == before_denied.executions);
    CHECK_FALSE(std::filesystem::exists(trace_path));

    fixture.run_ok("SET enable_duckdb_fallback=true");
    auto const before_fb = ctx->get_transparent_execution_stats();
    auto fb_result       = con.Query(sql);
    REQUIRE(fb_result);
    INFO((fb_result->HasError() ? fb_result->GetError() : ""));
    REQUIRE_FALSE(fb_result->HasError());
    CHECK(fixture.collect_rows(*fb_result, false) == expected);
    auto const after_fb = ctx->get_transparent_execution_stats();
    CHECK(after_fb.executions == before_fb.executions);
    CHECK(after_fb.fallbacks == before_fb.fallbacks + 1);
    CHECK(after_fb.fallback_replans == before_fb.fallback_replans);
    CHECK(after_fb.runtime_fallbacks == before_fb.runtime_fallbacks);
    CHECK_FALSE(fs::exists(trace_path));
  };
#endif
#ifdef SIRIUS_PAIMON_DV
  decline("history", 4, false, {{"3552389", "93107"}});
  check("history", 4, nullptr, {{"3552389", "93107"}});
#endif
#ifdef SIRIUS_PAIMON_MOR
  decline("mor", 2, true, {{"4", "407"}});
  // Even when no complete split fits, a bad SDK ordinal is a plan error.
  // Mutate only the private SDK-owned MergeReadInfo before publication.
  {
    fixture.run_ok("SET enable_duckdb_fallback=true");
    bool corrupted = false;
    sirius::planner::testing::scoped_paimon_prepare_hooks corrupt(
      *con.context,
      {},
      [](size_t, uint64_t& handles, uint64_t&) { handles = 1; },
      {},
      UINT64_MAX,
      {},
      [&](auto const&, auto const& plan) {
        for (size_t i = plan.raw_splits.size(); i > 0; --i) {
          auto const* descriptor = plan.descriptor(i - 1);
          auto const* info       = descriptor ? descriptor->GetMergeReadInfo() : nullptr;
          if (!info || info->sections.empty()) continue;
          auto const& runs = info->sections.back().sorted_runs;
          if (runs.size() < 2 || runs.front().file_indices.empty() ||
              runs.back().file_indices.empty())
            continue;
          auto& indices = const_cast<paimon::MergeReadInfo&>(*info)
                            .sections.back()
                            .sorted_runs.back()
                            .file_indices;
          indices.front() = runs.front().file_indices.front();
          corrupted       = true;
          return;
        }
      });
    auto const before = ctx->get_transparent_execution_stats();
    auto result       = con.Query(keyed_sql(fs::path(root) / "mor", 2));
    REQUIRE(corrupted);
    REQUIRE(result);
    REQUIRE(result->HasError());
    CHECK(result->GetError().find("Repeated Paimon merge input") != std::string::npos);
    CHECK(result->RowCount() == 0);
    auto const after = ctx->get_transparent_execution_stats();
    CHECK(after.executions == before.executions);
    CHECK(after.fallbacks == before.fallbacks);
    CHECK(after.fallback_replans == before.fallback_replans);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    CHECK(ctx->admission_counts().active_queries == 0);
    CHECK(ctx->get_scan_manager().num_active_queries() == 0);
  }
  for (bool by_handles : {true, false}) {
    decline("mor", 1, by_handles, {{"1", "107"}, {"2", "207"}, {"3", "307"}});
    check("mor", 1, nullptr, {{"1", "107"}, {"2", "207"}, {"3", "307"}});
  }
#endif
}
#endif
}  // namespace
