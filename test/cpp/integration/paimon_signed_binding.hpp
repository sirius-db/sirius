// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "paimon_evidence.hpp"

#include <catch.hpp>
#include <dlfcn.h>
#include <duckdb.hpp>
#include <duckdb/execution/operator/helper/physical_result_collector.hpp>
#include <duckdb/execution/operator/scan/physical_table_scan.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/main/client_config.hpp>
#include <duckdb/main/extension_manager.hpp>
#include <duckdb/main/prepared_statement_data.hpp>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <tuple>
#include <vector>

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
  REQUIRE(result.GetTypes()[1].InternalType() == duckdb::PhysicalType::INT64);
  using keyed_row =
    std::tuple<std::int64_t, std::optional<std::int64_t>, std::optional<std::string>>;
  std::vector<keyed_row> keyed;
  for (duckdb::idx_t row = 0; row < result.RowCount(); ++row) {
    auto id     = result.Collection().GetValue(0, row);
    auto amount = result.Collection().GetValue(1, row);
    REQUIRE_FALSE(id.IsNull());
    if (amount.IsNull()) {
      keyed.emplace_back(id.GetValue<std::int64_t>(), std::nullopt, std::nullopt);
    } else {
      REQUIRE(amount.type().InternalType() == duckdb::PhysicalType::INT64);
      keyed.emplace_back(
        id.GetValue<std::int64_t>(), amount.GetValueUnsafe<std::int64_t>(), amount.ToString());
    }
  }
  std::sort(keyed.begin(), keyed.end());
  std::vector<append_row> actual;
  actual.reserve(keyed.size());
  for (auto& [id, cents, text] : keyed) {
    (void)cents;
    actual.emplace_back(id, std::move(text));
  }
  return actual;
}

void load_signed_paimon(duckdb::Connection& connection, fs::path const& extension)
{
  run_sql(connection, "SET allow_unsigned_extensions=false");
  run_sql(connection, "SET allow_extensions_metadata_mismatch=false");
  run_sql(connection, "SET autoinstall_known_extensions=false");
  run_sql(connection, "SET autoload_known_extensions=false");
  REQUIRE_FALSE(setting(connection, "allow_unsigned_extensions"));
  REQUIRE_FALSE(setting(connection, "allow_extensions_metadata_mismatch"));
  REQUIRE(fs::is_regular_file(extension.string() + ".info"));
  auto directory = extension.parent_path().parent_path().parent_path();
  run_sql(connection, "SET extension_directory=" + duckdb::Value(directory.string()).ToSQLString());
  run_sql(connection, "LOAD paimon");
  auto& db  = duckdb::DatabaseInstance::GetDatabase(*connection.context);
  auto info = duckdb::ExtensionManager::Get(db).GetExtensionInfo("paimon");
  REQUIRE(info);
  REQUIRE(info->is_loaded);
  REQUIRE(info->install_info);
  REQUIRE(info->install_info->mode == duckdb::ExtensionInstallMode::REPOSITORY);
  REQUIRE(info->install_info->repository_type == duckdb::ExtensionRepositoryType::COMMUNITY);
  REQUIRE_FALSE(info->install_info->signature_key_fingerprint.empty());
  REQUIRE(info->file_path == extension.string());
}

// Fixed two-column append query only. Inspect the binding on the plan about to run.
void check_append_binding(duckdb::BindInfo const& metadata,
                          duckdb::PhysicalTableScan const& scan,
                          duckdb::vector<duckdb::ColumnIndex> const& reads,
                          std::string const& path,
                          int64_t snapshot)
{
  using namespace paimon_q;
  auto option = [&](char const* key, duckdb::LogicalType const& type) -> duckdb::Value const& {
    auto const& value = metadata.options.at(key);
    if (value.IsNull() || value.type() != type) throw std::runtime_error("Invalid Paimon option");
    return value;
  };
  if (metadata.type != duckdb::ScanType::EXTERNAL ||
      option("paimon.version", duckdb::LogicalType::INTEGER).GetValue<int32_t>() != 1 ||
      option("paimon.path", duckdb::LogicalType::VARCHAR).GetValue<std::string>() != path ||
      option("paimon.branch", duckdb::LogicalType::VARCHAR).GetValue<std::string>() != "main" ||
      option("paimon.snapshot_id", duckdb::LogicalType::BIGINT).GetValue<int64_t>() != snapshot ||
      option("paimon.schema_id", duckdb::LogicalType::BIGINT).GetValue<int64_t>() != 0)
    throw std::runtime_error("Unexpected bound Paimon snapshot");
  auto json = option("paimon.schema_json", duckdb::LogicalType::VARCHAR).GetValue<std::string>();
  std::unique_ptr<qjson::yyjson_doc, decltype(&qjson::yyjson_doc_free)> doc(
    qjson::yyjson_read(json.data(), json.size(), 0), qjson::yyjson_doc_free);
  if (!doc) throw std::runtime_error("Invalid Paimon schema");
  auto* root = qjson::yyjson_doc_get_root(doc.get());
  unique_json_keys(root);
  if (quint(qfield(root, "id")) != 0) throw std::runtime_error("Unexpected bound schema ID");
  auto* fields = qfield(root, "fields");
  if (!qjson::yyjson_is_arr(fields) || qjson::yyjson_arr_size(fields) != 2 ||
      scan.names.size() != 2 || scan.returned_types.size() != 2 || scan.GetTypes().size() != 2 ||
      reads.size() != 2 || (!scan.projection_ids.empty() && scan.projection_ids.size() != 2))
    throw std::runtime_error("Unexpected Paimon column count");

  // The fixture writes id then amount. The amount accepts NULL, the id does not.
  std::array<std::string_view, 2> const names{"id", "amount"};
  std::array<std::string_view, 2> const types{"BIGINT NOT NULL", "DECIMAL(12, 2)"};
  std::array<duckdb::LogicalType, 2> const expected{duckdb::LogicalType::BIGINT,
                                                    duckdb::LogicalType::DECIMAL(12, 2)};
  for (std::size_t i = 0; i < names.size(); ++i) {
    auto* field = qjson::yyjson_arr_get(fields, i);
    if (quint(qfield(field, "id")) != i || qstring(qfield(field, "name")) != names[i] ||
        qstring(qfield(field, "type")) != types[i] || scan.names[i] != names[i] ||
        scan.returned_types[i] != expected[i])
      throw std::runtime_error("Paimon schema differs from append fixture");
    if (!reads[i].HasPrimaryIndex() || reads[i].HasChildren() || reads[i].GetPrimaryIndex() != i)
      throw std::runtime_error("Wrong Paimon read column");
    auto const slot = scan.projection_ids.empty() ? i : scan.projection_ids[i];
    if (slot >= reads.size() || !reads[slot].HasPrimaryIndex() ||
        reads[slot].GetPrimaryIndex() != i || scan.GetTypes()[i] != expected[i])
      throw std::runtime_error("Wrong Paimon output order");
  }
}

class cpu_binding_witness {
 public:
  cpu_binding_witness(
    duckdb::Connection& connection,
    fs::path const& table,
    fs::path const& extension,
    int64_t snapshot,
    bool& delegated,
    std::function<void(duckdb::ClientContext&, duckdb::PhysicalTableScan const&)> check_scan)
    : config_(duckdb::ClientConfig::GetConfig(*connection.context))
  {
    REQUIRE_FALSE(config_.get_result_collector);
    config_.get_result_collector = [&, snapshot, check_scan](duckdb::ClientContext& context,
                                                             duckdb::PreparedStatementData& data) {
      REQUIRE(&context == connection.context.get());
      REQUIRE_FALSE(delegated);
      REQUIRE(data.physical_plan);
      auto const& root = data.physical_plan->Root();
      unsigned scans   = 0;
      auto visit       = [&](auto&& self, duckdb::PhysicalOperator const& op) -> void {
        if (op.type == duckdb::PhysicalOperatorType::TABLE_SCAN) {
          REQUIRE(++scans == 1);
          auto const& scan = op.Cast<duckdb::PhysicalTableScan>();
          REQUIRE(scan.bind_data);
          check_scan(context, scan);
          auto from_extension = [&](auto callback) {
            Dl_info module{};
            REQUIRE(callback != nullptr);
            REQUIRE(dladdr(reinterpret_cast<void const*>(callback), &module) != 0);
            REQUIRE(module.dli_fname);
            REQUIRE(fs::canonical(module.dli_fname) == extension);
          };
          from_extension(scan.function.bind);
          from_extension(scan.function.function);
          from_extension(scan.function.get_bind_info);
          duckdb::TableFunctionGetBindInfoInput input(context, scan.bind_data.get());
          auto metadata = scan.function.get_bind_info(input);
          check_append_binding(metadata, scan, scan.column_ids, table.string(), snapshot);
          // Swap only our copy. The live binding, returned rows and names stay unchanged.
          auto crossed = scan.column_ids;
          std::swap(crossed[0], crossed[1]);
          REQUIRE_THROWS_WITH(
            check_append_binding(metadata, scan, crossed, table.string(), snapshot),
            "Wrong Paimon read column");
        }
        for (auto const& child : op.GetChildren())
          self(self, child.get());
      };
      visit(visit, root);
      REQUIRE(scans == 1);
      auto collector = duckdb::PhysicalResultCollector::GetResultCollector(context, data);
      REQUIRE(collector);
      auto children = collector->GetChildren();
      REQUIRE(children.size() == 1);
      REQUIRE(&children[0].get() == &root);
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
}  // namespace
