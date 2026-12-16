// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

#include "paimon_e2e_route.hpp"

#include <catch.hpp>
#include <config_loading.hpp>
#include <duckdb.hpp>
#include <duckdb/execution/operator/helper/physical_result_collector.hpp>
#include <duckdb/execution/operator/scan/physical_table_scan.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/main/client_config.hpp>
#include <duckdb/main/database.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <planner/paimon_metadata_provider.hpp>
#include <planner/paimon_scan_adapter.hpp>
#include <unistd.h>
#include <utils/log_test_utils.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iterator>
#include <optional>
#include <set>
#include <tuple>

namespace {
namespace fs = std::filesystem;

fs::path canonical_input(char const* variable)
{
  INFO(variable);
  auto const* value = std::getenv(variable);
  REQUIRE(value);
  fs::path const path(value);
  REQUIRE(path.is_absolute());
  REQUIRE(fs::canonical(path) == path);
  return path;
}

void run_sql(duckdb::Connection& connection, std::string const& sql)
{
  auto result = connection.Query(sql);
  REQUIRE(result);
  if (result->HasError()) FAIL(result->GetError());
}

bool setting(duckdb::Connection& connection, std::string const& name)
{
  duckdb::Value value;
  const bool found = connection.context->TryGetCurrentSetting(duckdb::Identifier{name}, value);
  REQUIRE(found);
  REQUIRE(value.type() == duckdb::LogicalType::BOOLEAN);
  REQUIRE_FALSE(value.IsNull());
  return value.GetValue<bool>();
}

using append_row = std::tuple<std::int64_t, std::optional<std::string>>;

std::vector<append_row> expected_append_rows(std::uint64_t snapshot)
{
  // Independent append_a and append_b write intent, with scale and duplicate.
  std::vector<append_row> rows{{1, "10.00"}, {1, "10.00"}, {2, std::nullopt}};
  if (snapshot == 2) rows.emplace_back(3, "5.00");
  return rows;
}

std::vector<append_row> read_append_rows(duckdb::QueryResult& result)
{
  REQUIRE(result.ColumnCount() == 2);
  REQUIRE(result.GetNames()[0].GetIdentifierName() == "id");
  REQUIRE(result.GetNames()[1].GetIdentifierName() == "amount");
  REQUIRE(result.GetTypes()[0] == duckdb::LogicalType::BIGINT);
  REQUIRE(result.GetTypes()[1] == duckdb::LogicalType::DECIMAL(12, 2));
  std::vector<append_row> actual;
  for (duckdb::idx_t row = 0; row < result.RowCount(); ++row) {
    auto id     = result.Collection().GetValue(0, row);
    auto amount = result.Collection().GetValue(1, row);
    REQUIRE_FALSE(id.IsNull());
    actual.emplace_back(id.GetValue<std::int64_t>(),
                        amount.IsNull() ? std::nullopt : std::optional{amount.ToString()});
  }
  std::sort(actual.begin(), actual.end());
  return actual;
}

class cpu_binding_witness {
 public:
  cpu_binding_witness(duckdb::Connection& connection,
                      fs::path const& table,
                      std::uint64_t ordinal,
                      bool& delegated)
    : config_(duckdb::ClientConfig::GetConfig(*connection.context))
  {
    REQUIRE_FALSE(config_.get_result_collector);
    config_.get_result_collector = [&table, ordinal, &delegated](
                                     duckdb::ClientContext& context,
                                     duckdb::PreparedStatementData& data) {
      REQUIRE_FALSE(delegated);
      auto state = duckdb::get_sirius_connection_state(context);
      REQUIRE(state->current_query_ordinal() == ordinal);
      duckdb::Value value;
      const bool found = context.TryGetCurrentSetting(duckdb::Identifier{"gpu_execution"}, value);
      REQUIRE(found);
      REQUIRE(value.type() == duckdb::LogicalType::BOOLEAN);
      REQUIRE_FALSE(value.IsNull());
      REQUIRE_FALSE(value.GetValue<bool>());
      REQUIRE(data.physical_plan);

      auto provider =
        sirius::planner::loaded_paimon_provider(duckdb::DatabaseInstance::GetDatabase(context));
      REQUIRE(provider);
      unsigned scans = 0;
      auto visit     = [&](auto&& self, duckdb::PhysicalOperator const& op) -> void {
        if (op.type == duckdb::PhysicalOperatorType::TABLE_SCAN) {
          REQUIRE(++scans == 1);
          auto const& scan = op.Cast<duckdb::PhysicalTableScan>();
          REQUIRE(sirius::planner::lookup_connector(scan, context));
          auto const metadata = provider->capture(scan.function, scan.bind_data.get(), context);
          REQUIRE(metadata);
          REQUIRE(metadata->path == table.string());
          REQUIRE(metadata->snapshot_id == std::optional<std::int64_t>(2));
          REQUIRE(metadata->schema_id == 0);
          auto schema = sirius::planner::validate_paimon_metadata_schema(
            *metadata, scan.returned_types, scan.names);
          REQUIRE(schema);
          REQUIRE(schema->field_ids == (std::vector<std::int32_t>{0, 1}));
        }
        for (auto const& child : op.GetChildren())
          self(self, child.get());
      };
      visit(visit, data.physical_plan->Root());
      REQUIRE(scans == 1);
      auto collector = duckdb::PhysicalResultCollector::GetResultCollector(context, data);
      REQUIRE(collector);
      delegated = true;
      return collector;
    };
  }

  ~cpu_binding_witness() { config_.get_result_collector = nullptr; }
  cpu_binding_witness(cpu_binding_witness const&)            = delete;
  cpu_binding_witness& operator=(cpu_binding_witness const&) = delete;

 private:
  duckdb::ClientConfig& config_;
};

class recorded_sql_log {
 public:
  explicit recorded_sql_log(fs::path const& path)
    : output_(path),
      previous_(sirius::log::get_sink()),
      current_(std::make_shared<sirius::test::recording_log_sink>())
  {
    REQUIRE(output_);
    sirius::log::set_sink(current_, sirius::log::level::debug);
  }

  ~recorded_sql_log() { sirius::log::set_sink(std::move(previous_)); }
  recorded_sql_log(recorded_sql_log const&)            = delete;
  recorded_sql_log& operator=(recorded_sql_log const&) = delete;

  std::string retain()
  {
    auto const records = current_->records();
    for (auto const& record : records) {
      // Only analysis selects production records. Keep every message, with site.
      output_ << '[' << record.file << ':' << record.line << "] " << record.message << '\n';
    }
    output_.close();
    REQUIRE(output_);
    std::string messages;
    for (auto const& record : records) {
      messages += record.message;
      messages += '\n';
    }
    return messages;
  }

 private:
  std::ofstream output_;
  std::shared_ptr<sirius::log::sink> previous_;
  std::shared_ptr<sirius::test::recording_log_sink> current_;
};

fs::path only_entry(fs::path const& parent)
{
  auto entries = fs::directory_iterator(parent);
  // Catch's success reporter can consume the single-pass iterator operand.
  auto const has_entry = entries != fs::directory_iterator{};
  REQUIRE(has_entry);
  auto const path          = entries->path();
  auto const has_one_entry = ++entries == fs::directory_iterator{};
  REQUIRE(has_one_entry);
  REQUIRE_FALSE(fs::is_symlink(path));
  return path;
}

std::set<fs::path> telemetry_contexts(fs::path const& root)
{
  std::set<fs::path> paths;
  for (auto const& entry : fs::directory_iterator(root)) {
    REQUIRE_FALSE(entry.is_symlink());
    REQUIRE(entry.is_directory());
    paths.emplace(entry.path());
  }
  return paths;
}

void qualify_append_snapshot(bool gpu,
                             std::uint64_t snapshot,
                             char const* case_directory,
                             bool omit_snapshot = false)
{
  auto const extension    = canonical_input("SIRIUS_PAIMON_TEST_EXTENSION");
  auto const warehouse    = canonical_input("SIRIUS_METADATA_TEST_WAREHOUSE");
  auto const artifacts    = canonical_input("SIRIUS_PAIMON_E2E_ARTIFACTS");
  auto const input_config = canonical_input("SIRIUS_TEST_INTEGRATION_CONFIG");
  auto const table        = warehouse / "reference.db" / "append_basic";
  REQUIRE(fs::is_regular_file(extension));
  REQUIRE(fs::canonical(table) == table);
  auto const snapshots = table / "snapshot";
  REQUIRE(fs::is_regular_file(snapshots / ("snapshot-" + std::to_string(snapshot))));
  REQUIRE(paimon_q::read_file(snapshots / "LATEST") == "2");
  auto const directory = artifacts / case_directory;
  REQUIRE(fs::create_directory(directory));

  const auto configuration_bytes = paimon_q::read_file(input_config);
  {
    std::ofstream original(directory / "sirius-original.yaml", std::ios::binary);
    original.exceptions(std::ios::failbit | std::ios::badbit);
    original << configuration_bytes;
    original.close();
  }
  const auto parsed              = sirius::load_configuration(input_config);
  const auto& telemetry_settings = parsed.get_telemetry_config();
  REQUIRE(telemetry_settings.enable_quent);
  REQUIRE_FALSE(telemetry_settings.enable_nvtx);
  const fs::path telemetry(telemetry_settings.output_directory);
  REQUIRE(telemetry.is_absolute());
  REQUIRE(fs::is_directory(telemetry));
  REQUIRE(fs::canonical(telemetry) == telemetry);
  const auto relative = telemetry.lexically_relative(artifacts);
  REQUIRE_FALSE(relative.empty());
  REQUIRE(*relative.begin() != "..");
  REQUIRE(relative != ".");
  const auto contexts_before = telemetry_contexts(telemetry);
  std::ofstream receipt(directory / "result.txt");
  receipt.exceptions(std::ios::failbit | std::ios::badbit);

  auto const selector = omit_snapshot ? "" : ", snapshot_from_id=" + std::to_string(snapshot);
  auto const sql      = "SELECT id, amount FROM paimon_scan(" +
                   duckdb::Value(table.string()).ToSQLString() + selector + ")";
  auto const expected = expected_append_rows(snapshot);
  std::string messages;
  paimon_q::isolated_query_observation observation{};
  {
    auto db = sirius::test::open_sirius_db(nullptr, input_config);
    duckdb::Connection connection(*db);
    auto context = sirius::test::get_registered_sirius_context(connection);
    REQUIRE(context->is_initialized());
    auto const& telemetry_config = context->get_config().get_telemetry_config();
    REQUIRE(telemetry_config.output_directory == telemetry.string());
    REQUIRE(telemetry_config.enable_quent);
    REQUIRE_FALSE(telemetry_config.enable_nvtx);
    run_sql(connection, "SET gpu_execution=false");
    run_sql(connection, "SET allow_extensions_metadata_mismatch=false");
    run_sql(connection, "LOAD " + duckdb::Value(extension.string()).ToSQLString());
    REQUIRE(sirius::planner::loaded_paimon_provider(*db->instance));
    run_sql(connection, "SET enable_duckdb_fallback=false");
    run_sql(connection, "SET enable_paimon_gpu=true");
    if (gpu) run_sql(connection, "SET gpu_execution=true");
    auto const actual_gpu = setting(connection, "gpu_execution");
    REQUIRE(actual_gpu == gpu);
    REQUIRE(setting(connection, "enable_paimon_gpu"));
    REQUIRE_FALSE(setting(connection, "enable_duckdb_fallback"));

    auto state         = duckdb::get_sirius_connection_state(*connection.context);
    auto const ordinal = state->current_query_ordinal() + 1;
    auto const before  = context->get_transparent_execution_stats();
    decltype(connection.Query(sql)) result;
    bool delegated = false;
    {
      recorded_sql_log capture(directory / "sql.log");
      std::exception_ptr query_error;
      try {
        if (gpu) {
          result = connection.Query(sql);
        } else {
          cpu_binding_witness witness(connection, table, ordinal, delegated);
          result = connection.Query(sql);
        }
      } catch (...) {
        query_error = std::current_exception();
      }
      messages = capture.retain();
      if (query_error) std::rethrow_exception(query_error);
    }
    REQUIRE(result);
    if (result->HasError()) FAIL(result->GetError());
    REQUIRE(state->current_query_ordinal() == ordinal);
    // This private Context executes only the measured Query between snapshots. The count
    // is executor starts for all pipelines; the route checker requires exactly one pipeline.
    auto const after = context->get_transparent_execution_stats();
    REQUIRE(after.window_tasks_started >= before.window_tasks_started);
    observation = {state->connection_id(),
                   ordinal,
                   state->planning_generation(),
                   after.window_tasks_started - before.window_tasks_started,
                   static_cast<std::uint64_t>(::getpid()),
                   delegated};
    receipt << "query_ordinal=" << ordinal
            << " planning_generation=" << observation.planning_generation
            << " gpu_execution=" << actual_gpu << " fallback=false"
            << " window_tasks_started_before=" << before.window_tasks_started
            << " window_tasks_started_after=" << after.window_tasks_started
            << " gpu_task_starts=" << observation.task_starts << '\n'
            << result->ToString() << '\n';
    receipt.flush();
    auto const actual = read_append_rows(*result);
    REQUIRE(actual == expected);
    if (omit_snapshot) {
      REQUIRE(actual != expected_append_rows(1));
      receipt << "snapshot_1_oracle=typed_result_mismatch\n";
    }
    REQUIRE(after.executions == before.executions + (gpu ? 1 : 0));
    REQUIRE(after.fallbacks == before.fallbacks);
    REQUIRE(after.runtime_fallbacks == before.runtime_fallbacks);
    REQUIRE(after.fallback_replans == before.fallback_replans);
    if (!gpu) REQUIRE(delegated);

    run_sql(connection, "SET gpu_execution=false");
    auto live = connection.Query("SELECT 42::BIGINT AS answer");
    REQUIRE(live);
    REQUIRE_FALSE(live->HasError());
    REQUIRE(live->ColumnCount() == 1);
    REQUIRE(live->GetTypes()[0] == duckdb::LogicalType::BIGINT);
    REQUIRE(live->RowCount() == 1);
    auto answer = live->Collection().GetValue(0, 0);
    REQUIRE_FALSE(answer.IsNull());
    REQUIRE(answer.GetValue<int64_t>() == 42);
    receipt << "recovery=" << answer.ToString() << " type=" << answer.type().ToString() << '\n'
            << "process_id=" << observation.process_id << '\n';
    receipt.flush();
  }

  REQUIRE(paimon_q::read_file(input_config) == configuration_bytes);
  REQUIRE(paimon_q::read_file(snapshots / "LATEST") == "2");
  const auto contexts_after = telemetry_contexts(telemetry);
  std::vector<fs::path> added;
  std::set_difference(contexts_after.begin(),
                      contexts_after.end(),
                      contexts_before.begin(),
                      contexts_before.end(),
                      std::back_inserter(added));
  REQUIRE(added.size() == 1);
  const auto& stream_root = added.front();
  {
    std::ofstream stream_directory(directory / "telemetry-directory.txt");
    stream_directory.exceptions(std::ios::failbit | std::ios::badbit);
    stream_directory << stream_root.lexically_relative(artifacts).string();
    stream_directory.close();
  }
  auto const checked_streams = directory / "checked-streams";
  REQUIRE(fs::create_directory(checked_streams));
  auto read_stream = [&](std::string const& entity) {
    auto const path = only_entry(stream_root / entity);
    REQUIRE(fs::is_regular_file(path));
    REQUIRE(path.extension() == ".ndjson");
    auto bytes = paimon_q::read_file(path);
    std::ofstream copy(checked_streams / (entity + ".ndjson"), std::ios::binary);
    copy.exceptions(std::ios::failbit | std::ios::badbit);
    copy << bytes;
    copy.close();
    return bytes;
  };
  paimon_q::expected_snapshot const expected_route{snapshot, expected.size()};
  if (gpu) {
    REQUIRE_NOTHROW(paimon_q::require_gpu(messages, sql, read_stream, observation, expected_route));
  } else {
    REQUIRE_THROWS_AS(
      paimon_q::require_gpu(messages, sql, read_stream, observation, expected_route),
      paimon_q::cpu_route_rejection);
    receipt << "cpu_binding=authenticated-and-delegated gpu_qualification=cpu_route_rejection\n";
  }
  receipt.close();
}
}  // namespace

TEST_CASE("Paimon E2E append snapshot GPU", "[.][paimon_e2e][isolated_context]")
{
  qualify_append_snapshot(true, 2, "gpu");
}

TEST_CASE("Paimon E2E forced CPU rejects GPU qualification", "[.][paimon_e2e][isolated_context]")
{
  qualify_append_snapshot(false, 2, "forced-cpu");
}

TEST_CASE("Paimon E2E binds a retained historical snapshot",
          "[.][paimon_e2e_history][isolated_context]")
{
  qualify_append_snapshot(true, 1, "history");
  qualify_append_snapshot(true, 2, "history-latest-control", true);
}
