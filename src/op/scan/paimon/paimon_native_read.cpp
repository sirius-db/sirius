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

#include "op/scan/paimon/paimon_native_read.hpp"

#include "duckdb/common/string_util.hpp"
#include "yyjson.hpp"

#include <paimon/catalog/identifier.h>
#include <paimon/defs.h>
#include <paimon/executor.h>
#include <paimon/fs/file_system.h>
#include <paimon/memory/memory_pool.h>
#include <paimon/read_context.h>
#include <paimon/scan_context.h>
#include <paimon/status.h>
#include <paimon/table/source/plan.h>
#include <paimon/table/source/table_read.h>
#include <paimon/table/source/table_scan.h>

#include <filesystem>
#include <functional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace sirius::op::scan {
namespace {
void check_stop(scan_manager::preparation_stop_token stop)
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
}
template <class T>
T checked(paimon::Result<T>&& result)
{
  if (!result.ok()) detail::throw_paimon_status(result.status());
  return std::move(result).value();
}
class inline_executor final : public paimon::Executor {
 public:
  void Add(std::function<void()> task) override { task(); }
  void ShutdownNow() override {}
  uint32_t GetThreadNum() const override { return 1; }
};

void check_table_profile_option(std::string const& key, std::string const& value)
{
  if (key.starts_with("__paimon.internal."))
    throw std::invalid_argument("Paimon native read forbids internal SDK options");
  if (key == paimon::Options::TYPE && !duckdb::StringUtil::CIEquals(value, "table"))
    throw std::invalid_argument("Paimon native read requires a managed table");
  if (key == paimon::Options::DATA_EVOLUTION_ENABLED ||
      key == paimon::Options::DELETION_VECTORS_ENABLED) {
    auto const setting = duckdb::StringUtil::Lower(value);
    if (setting != "false" && setting != "f" && setting != "no" && setting != "n" && setting != "0")
      throw std::invalid_argument("Unsupported Paimon native reader option: " + key);
  }
}

void check_append_table_schema(paimon_read_metadata const& metadata)
{
  using namespace duckdb_yyjson;
  std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
    yyjson_read(metadata.schema_json.data(), metadata.schema_json.size(), 0), yyjson_doc_free);
  auto* root = doc ? yyjson_doc_get_root(doc.get()) : nullptr;
  if (!yyjson_is_obj(root)) throw std::invalid_argument("Invalid Paimon table schema");

  yyjson_val* primary_keys   = nullptr;
  yyjson_val* schema_options = nullptr;
  size_t index, count;
  yyjson_val *key, *value;
  yyjson_obj_foreach(root, index, count, key, value)
  {
    std::string_view name(yyjson_get_str(key), yyjson_get_len(key));
    if (name.find('\0') != name.npos)
      throw std::invalid_argument("Invalid Paimon table schema key");
    if (name == "primaryKeys") {
      if (primary_keys) throw std::invalid_argument("Duplicate Paimon primaryKeys");
      primary_keys = value;
    } else if (name == "options") {
      if (schema_options) throw std::invalid_argument("Duplicate Paimon schema options");
      schema_options = value;
    }
  }
  if (!yyjson_is_arr(primary_keys) || !yyjson_is_obj(schema_options))
    throw std::invalid_argument("Paimon schema requires primaryKeys and options");
  if (yyjson_arr_size(primary_keys))
    throw std::invalid_argument("Paimon native read supports append tables only");

  std::set<std::string> seen;
  yyjson_obj_foreach(schema_options, index, count, key, value)
  {
    if (!yyjson_is_str(value)) throw std::invalid_argument("Invalid Paimon schema option");
    std::string name(yyjson_get_str(key), yyjson_get_len(key));
    std::string setting(yyjson_get_str(value), yyjson_get_len(value));
    if (name.find('\0') != name.npos || setting.find('\0') != setting.npos ||
        !seen.insert(name).second)
      throw std::invalid_argument("Invalid or duplicate Paimon schema option");
    // Schema options establish the table profile before caller overrides. The scan
    // context fixes startup mode and snapshot, but the reader can still follow a
    // fallback branch. Other stored scan defaults do not select a different snapshot.
    check_table_profile_option(name, setting);
    if (name == paimon::Options::SCAN_FALLBACK_BRANCH)
      throw std::invalid_argument("Paimon native read forbids a fallback branch");
    if (name == "branch" && !metadata.options.contains(name) && setting != metadata.branch)
      throw std::invalid_argument("Paimon read options disagree with retained branch");
  }
}

void check_data_table_path(std::string_view path)
{
  if (path.find('\0') != path.npos) throw std::invalid_argument("Invalid Paimon table path");
  while (path.size() > 1 && path.ends_with('/'))
    path.remove_suffix(1);
  std::filesystem::path const table_path(path);
  // Match the pinned SDK's global system namespace and delegate object-name parsing to its
  // public Identifier. The static SDK factory can inject options for these aliases.
  auto const parent = table_path.parent_path().filename().string();
  paimon::Identifier identifier(parent, table_path.filename().string());
  auto system = identifier.IsSystemTable();
  auto branch = identifier.GetBranchNameOrDefault();
  if (parent == "sys" || !system.ok() || system.value() || !branch.ok() ||
      branch.value() != paimon::Identifier::kDefaultMainBranch)
    throw std::invalid_argument("Paimon native read requires an ordinary main-branch table");
}

struct read_owners {
  paimon_native_environment environment;
  std::shared_ptr<paimon::Executor> executor;
  std::unique_ptr<paimon::TableScan> scan;
  std::shared_ptr<paimon::Plan> plan;
  std::unique_ptr<paimon::TableRead> read;
};
}  // namespace
std::unique_ptr<paimon_batch_cursor> open_paimon_read(paimon_read_metadata const& metadata,
                                                      std::vector<int32_t> const& ids,
                                                      paimon_native_environment environment,
                                                      int64_t max_rows,
                                                      scan_manager::preparation_stop_token stop)
{
  check_stop(stop);
  if (!environment.pool || !environment.modules || max_rows <= 0 || ids.empty() ||
      metadata.branch != "main" || metadata.path.empty() || metadata.schema_json.empty() ||
      metadata.schema_id < 0 || (metadata.snapshot_id && *metadata.snapshot_id <= 0))
    throw std::invalid_argument("Paimon read requires retained main metadata, owners and limits");
  std::set<int32_t> unique;
  for (auto id : ids)
    if (id < 0 || !unique.insert(id).second)
      throw std::invalid_argument("Paimon read projection requires distinct stable field IDs");
  check_data_table_path(metadata.path);
  check_append_table_schema(metadata);
  for (auto const& [key, value] : metadata.options) {
    check_table_profile_option(key, value);
    if (key == "branch" && value != metadata.branch)
      throw std::invalid_argument("Paimon read options disagree with retained branch");
    if (!key.starts_with("scan.")) continue;
    if (key == "scan.mode" && value == "from-snapshot-full") continue;
    if (key == "scan.snapshot-id" && metadata.snapshot_id &&
        value == std::to_string(*metadata.snapshot_id))
      continue;
    throw std::invalid_argument("Paimon read options disagree with retained snapshot selection");
  }
  auto options         = metadata.options;
  options["branch"]    = metadata.branch;
  options["scan.mode"] = "from-snapshot-full";
  if (metadata.snapshot_id) options["scan.snapshot-id"] = std::to_string(*metadata.snapshot_id);
  options["read.batch-size"]                    = std::to_string(max_rows);
  options["read.preparation-window"]            = "1";
  options["parquet.read.enable-pre-buffer"]     = "false";
  options["parquet.read.executor.thread-count"] = "0";
  auto owners                                   = std::make_shared<read_owners>();
  owners->environment                           = std::move(environment);
  owners->executor                              = std::make_shared<inline_executor>();
  auto const& filesystem                        = owners->environment.filesystem;
  if (metadata.snapshot_id) {
    paimon::ScanContextBuilder scan(metadata.path);
    if (filesystem) scan.WithFileSystem(filesystem);
    owners->scan =
      checked(paimon::TableScan::Create(checked(scan.SetOptions(options)
                                                  .SetTableSchema(metadata.schema_json)
                                                  .WithMemoryPool(owners->environment.pool)
                                                  .WithExecutor(owners->executor)
                                                  .Finish())));
    owners->plan = checked(owners->scan->CreatePlan());
    if (owners->plan->SnapshotId() != metadata.snapshot_id)
      throw std::runtime_error("Paimon plan changed the retained snapshot");
  }
  check_stop(stop);
  paimon::ReadContextBuilder read(metadata.path);
  if (filesystem) read.WithFileSystem(filesystem);
  owners->read =
    checked(paimon::TableRead::Create(checked(read.WithBranch(metadata.branch)
                                                .SetTableSchema(metadata.schema_json)
                                                .SetOptions(options)
                                                .SetReadFieldIds(ids)
                                                .WithMemoryPool(owners->environment.pool)
                                                .WithExecutor(owners->executor)
                                                .EnablePrefetch(false)
                                                .EnableMultiThreadRowToBatch(false)
                                                .EnableLateMaterializing(false)
                                                .SetReadAheadCacheEnabled(false)
                                                .EnablePredicateFilter(false)
                                                .Finish())));
  check_stop(stop);
  // Initializing the retained schema and projection is required even for empty-at-bind.
  // Never plan "latest" for a null snapshot; later commits cannot make it nonempty.
  if (!metadata.snapshot_id || owners->plan->Splits().empty()) return {};
  auto reader = checked(owners->read->CreateReader(owners->plan->Splits()));
  try {
    check_stop(stop);
    return std::make_unique<paimon_batch_cursor>(std::move(reader), owners);
  } catch (...) {
    // Covers a stop or cursor-holder allocation failure before ownership transfer.
    if (reader) {
      try {
        reader->Close();
      } catch (...) {
      }
    }
    throw;
  }
}
}  // namespace sirius::op::scan
