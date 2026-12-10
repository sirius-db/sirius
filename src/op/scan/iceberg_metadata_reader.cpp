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

#include "io/path_utils.hpp"
#include "io/s3/duckdb_secret_config.hpp"
#include "yyjson.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/cudf_utils.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/io_context.hpp>
#include <duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp>
#include <duckdb/common/error_data.hpp>
#include <duckdb/common/file_system.hpp>
#include <duckdb/common/path.hpp>
#include <duckdb/common/types/value_map.hpp>
#include <duckdb/common/vector/map_vector.hpp>
#include <duckdb/common/vector/struct_vector.hpp>
#include <duckdb/common/vector/unified_vector_format.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/connection.hpp>
#include <duckdb/main/database.hpp>
#include <duckdb/main/extension/extension_loader.hpp>
#include <duckdb/main/query_result_stream.hpp>
#include <duckdb/parallel/scan_read_ahead.hpp>
#include <duckdb/parallel/task_executor.hpp>
#include <duckdb/parallel/task_scheduler.hpp>
#include <duckdb/transaction/meta_transaction.hpp>
#include <log/logging.hpp>
#include <memory/device_transfer.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>
#include <op/scan/iceberg_metadata_connection.hpp>
#include <op/scan/iceberg_metadata_reader.hpp>
#include <op/scan/parquet_delete_reader.hpp>
#include <op/scan/puffin_reader.hpp>
#include <sirius_context.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sirius::op::scan {

namespace {

std::string escape_sql_string(std::string const& s)
{
  std::string out = s;
  for (std::string::size_type pos = 0; (pos = out.find('\'', pos)) != std::string::npos; pos += 2) {
    out.replace(pos, 1, "''");
  }
  return out;
}

/// @p path without a `file:` scheme: a view of @p path itself unless it has one, and then of
/// @p stripped, which receives it.
std::string_view without_file_scheme(std::string_view path, std::string& stripped)
{
  constexpr std::string_view scheme = "file:";
  if (path.size() <= scheme.size() || (path[0] != 'f' && path[0] != 'F') ||
      !duckdb::StringUtil::CIEquals(std::string(path.substr(0, scheme.size())),
                                    std::string(scheme)))
    return path;
  stripped = sirius::io::strip_file_scheme(path);
  return stripped;
}

/// The partition tuple a manifest stores one of its entries under. A spec without fields has a
/// tuple without fields.
struct stored_at {
  duckdb::Value tuple;

  [[nodiscard]] bool has_fields() const
  {
    return !tuple.IsNull() && tuple.type().id() == duckdb::LogicalTypeId::STRUCT;
  }
};

/// @p tuple with @p changed applied to the value of each field.
template <typename Change>
duckdb::Value with_fields(duckdb::Value const& tuple, Change const& changed)
{
  if (tuple.IsNull() || tuple.type().id() != duckdb::LogicalTypeId::STRUCT) return tuple;
  auto const& fields = duckdb::StructType::GetChildTypes(tuple.type());
  auto const& values = duckdb::StructValue::GetChildren(tuple);
  duckdb::child_list_t<duckdb::Value> result;
  for (std::size_t i = 0; i < values.size(); ++i)
    result.emplace_back(fields[i].first, changed(values[i]));
  return duckdb::Value::STRUCT(std::move(result));
}

/// @p tuple with each field in the type its values compare in. A manifest keeps the type its
/// column had, so a value is widened as a promotion that keeps it does. A date is its number
/// of days since 1970-01-01, which a manifest also writes the value of a `day` transform as.
duckdb::Value promoted(duckdb::Value const& tuple)
{
  return with_fields(tuple, [](duckdb::Value const& value) {
    auto const& type = value.type();
    switch (type.id()) {
      case duckdb::LogicalTypeId::INTEGER: return value.DefaultCastAs(duckdb::LogicalType::BIGINT);
      case duckdb::LogicalTypeId::FLOAT: return value.DefaultCastAs(duckdb::LogicalType::DOUBLE);
      case duckdb::LogicalTypeId::DECIMAL:
        return value.DefaultCastAs(duckdb::LogicalType::DECIMAL(
          duckdb::DecimalType::MaxWidth(), duckdb::DecimalType::GetScale(type)));
      case duckdb::LogicalTypeId::DATE:
        return value.IsNull() ? duckdb::Value(duckdb::LogicalType::BIGINT)
                              : duckdb::Value::BIGINT(duckdb::DateValue::Get(value).days);
      default: return value;
    }
  });
}

/// Hands @p row each row of @p columns that `read_avro` reads from @p manifests where @p where
/// holds, with its manifest's index. One query reads them all. When it fails, @p again is
/// called and each manifest is read by a query of its own, which hands @p row once more the
/// rows it had before the failure. Returns the error of a read that failed again, or an empty
/// string.
std::string read_manifests(
  duckdb::ClientContext& context,
  iceberg_metadata_connection& connection,
  std::vector<std::string_view> const& manifests,
  std::vector<std::string> const& columns,
  std::string const& where,
  std::function<void(duckdb::DataChunk&, duckdb::idx_t, std::size_t)> const& row,
  std::function<void()> const& again)
{
  auto const read = [&](std::size_t first, std::size_t count) -> std::string {
    // The pattern selects `status` again and, with it, any column of the manifests themselves
    // named `file_index`, which is bound before read_avro's own.
    std::string sql = "SELECT file_index";
    for (auto const& column : columns)
      sql += ", " + column;
    sql += ", COLUMNS('(?i)^(status|file_index)$') FROM read_avro([";
    // A file given as a struct is opened by its name. A name given as a string is a pattern.
    for (auto i = first; i < first + count; ++i)
      sql += (i == first ? "{'filename': '" : ", {'filename': '") +
             escape_sql_string(std::string(manifests[i])) + "'}";
    // The manifests bind by name to the union of their columns and a type each casts to, so
    // tuples of one spec that name different fields have another type than the spec's.
    sql += std::string(count > 1 ? "], union_by_name = true)" : "])") + " WHERE " + where;
    auto result = connection.get().Submit(sql);
    if (!result || result->HasError()) return result ? result->GetError() : "null result";
    if (result->ColumnCount() != columns.size() + 2) return "a manifest has a column file_index";
    duckdb::QueryResultStream<> stream(std::move(result));
    while (auto chunk = stream.Fetch()) {
      if (chunk->size() == 0) break;
      for (duckdb::idx_t i = 0; i < chunk->size(); ++i) {
        auto const index = chunk->GetValue(0, i).GetValue<uint64_t>();
        if (index >= count) return "read_avro opened more files than it was named";
        row(*chunk, i, first + index);
      }
    }
    return stream.HasError() ? stream.GetError() : std::string();
  };
  if (manifests.empty()) return {};
  auto error = read(0, manifests.size());
  if (error.empty() || manifests.size() == 1) return error;
  // DuckDB has no common type for a field the manifests write in two, as a `day` value is a
  // date or an int. The failed query aborted the transaction, so the repeat has a new one.
  connection = iceberg_metadata_connection(context);
  again();
  for (std::size_t i = 0; i < manifests.size(); ++i)
    if (error = read(i, 1); !error.empty()) return error;
  return {};
}

/// The live delete entries a manifest lists and, in the same order, where it stores each.
struct manifest_deletes {
  std::vector<IcebergDeleteFileEntry> entries;
  std::vector<stored_at> stores;
};

/// Reads the manifests' live POSITION_DELETES entries. @p conn must already be bracketed as an
/// internal query. `lower()` is load-bearing: Iceberg writes "PUFFIN" but is_deletion_vector()
/// tests "puffin", and without the fold the table reads as having no deletes.
///
/// `status <> 2` drops DELETED entries. A manifest is a log, not a picture of the present: an
/// entry retired by a later commit stays listed, and a compaction that REPLACES a deletion vector
/// leaves the old one at status 2 beside its status 1 replacement. Both describe the same
/// referenced_data_file, so materialize_positional_deletes() would file them under one key and
/// the survivor would be whichever the manifest happens to list last -- an order Iceberg gives no
/// precedence meaning. Reading the retired one restores rows the table deleted.
///
/// @p out receives, by manifest, the entries and where each is stored. The manifests share a
/// spec. A manifest written before format version 3 has no deletion-vector fields, and they are
/// read only when @p vectors: when the inventory lists a vector in each of these manifests.
void read_deletion_vectors_from_manifests(
  duckdb::ClientContext& context,
  iceberg_metadata_connection& conn,
  std::vector<std::string_view> const& manifests,
  bool vectors,
  std::unordered_map<std::string_view, manifest_deletes>& out)
{
  std::vector<std::string> columns{"data_file.file_path", "lower(data_file.file_format)"};
  if (vectors)
    columns.insert(columns.end(),
                   {"COALESCE(data_file.referenced_data_file, '')",
                    "COALESCE(data_file.content_offset, -1)",
                    "COALESCE(data_file.content_size_in_bytes, -1)"});
  else
    columns.insert(columns.end(), {"''", "-1::BIGINT", "-1::BIGINT"});
  columns.insert(columns.end(),
                 {"COALESCE(data_file.record_count, -1)",
                  "COALESCE(data_file.file_size_in_bytes, -1)",
                  "data_file.\"partition\""});
  auto const none_read = [&] {
    for (auto const manifest : manifests)
      out[manifest] = {};
  };
  none_read();
  auto const error = read_manifests(
    context,
    conn,
    manifests,
    columns,
    "data_file.content = 1 AND status <> 2",
    [&](duckdb::DataChunk& chunk, duckdb::idx_t i, std::size_t manifest) {
      auto const manifest_path = std::string(manifests[manifest]);
      IcebergDeleteFileEntry entry;
      entry.content               = 1;
      entry.file_path             = chunk.GetValue(1, i).ToString();
      entry.file_format           = chunk.GetValue(2, i).ToString();
      entry.referenced_data_file  = chunk.GetValue(3, i).ToString();
      entry.content_offset        = chunk.GetValue(4, i).GetValue<int64_t>();
      entry.content_size_in_bytes = chunk.GetValue(5, i).GetValue<int64_t>();
      entry.record_count          = chunk.GetValue(6, i).GetValue<int64_t>();
      entry.file_size_in_bytes    = chunk.GetValue(7, i).GetValue<int64_t>();

      // Every entry here is live. A Puffin one the manifest failed to locate cannot be skipped:
      // skipping drops its deletes, and dropped deletes are returned rows.
      if (entry.is_deletion_vector() && !entry.has_complete_descriptor()) {
        throw std::runtime_error(
          "[iceberg] Manifest '" + manifest_path + "' lists a live deletion vector at '" +
          entry.file_path + "' with no usable blob descriptor (content_offset=" +
          std::to_string(entry.content_offset) +
          ", content_size_in_bytes=" + std::to_string(entry.content_size_in_bytes) +
          "); its deletes cannot be read and ignoring it would return deleted rows");
      }
      if (entry.is_deletion_vector() && entry.referenced_data_file.empty()) {
        throw std::runtime_error("[iceberg] Manifest '" + manifest_path +
                                 "' lists a live deletion vector at '" + entry.file_path +
                                 "' with no referenced_data_file, so the data file its deletes "
                                 "apply to is unknown");
      }
      // record_count is what bounds the Roaring expansion, and it is a required field. Refuse
      // here rather than at decode time so the verdict is reached while the plan can still
      // decline. See kMaxDeletionVectorPositions for why the bound cannot come from the table.
      if (entry.is_deletion_vector() && !entry.has_decodable_record_count()) {
        throw std::runtime_error(
          "[iceberg] Manifest '" + manifest_path + "' lists a live deletion vector at '" +
          entry.file_path + "' with record_count=" + std::to_string(entry.record_count) +
          ", which is either absent (leaving its decoded size unchecked and unbounded) or above "
          "the " +
          std::to_string(kMaxDeletionVectorPositions) +
          " positions this reader will materialize while planning");
      }
      auto& read = out[manifests[manifest]];
      read.entries.push_back(std::move(entry));
      read.stores.push_back({chunk.GetValue(8, i)});
    },
    none_read);
  if (!error.empty()) {
    // Never degrade to an empty list: that means "no deletion vectors" and returns deleted rows.
    throw std::runtime_error(
      "[iceberg] Failed to read manifest '" + std::string(manifests.front()) + "'" +
      (manifests.size() > 1 ? " or one of " + std::to_string(manifests.size() - 1) + " others"
                            : std::string()) +
      ": " + error);
  }
}

std::shared_ptr<physical_check_counters> iceberg_counters(duckdb::ClientContext& context)
{
  auto state = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  return state ? state->physical_counters() : nullptr;
}

bool iceberg_metadata_accepts_expected_table_uuid(duckdb::ClientContext& context)
{
  duckdb::ExtensionLoader loader(duckdb::DatabaseInstance::GetDatabase(context), "iceberg");
  auto entry = loader.TryGetTableFunction(duckdb::Identifier("iceberg_metadata"));
  if (!entry) return false;
  duckdb::Identifier const option("expected_table_uuid");
  auto const& functions = entry->Cast<duckdb::TableFunctionCatalogEntry>().functions.functions;
  return std::ranges::any_of(functions, [&](auto const& function) {
    auto const& signature = function->GetSignature();
    auto const kwargs     = signature.GetTypedKwargs();
    return signature.GetParameterIndexByName(option).IsValid() || (kwargs && kwargs->Find(option));
  });
}

}  // namespace

void validate_deletion_vector_claims(iceberg_delete_discovery const& files)
{
  int64_t total = 0;
  for (auto const& dv : files.deletion_vector_entries) {
    if (dv.record_count < 0 || dv.record_count > kMaxDeletionVectorPositionsPerStatement - total)
      throw std::runtime_error(
        "[iceberg] The live deletion vectors of this scan declare more than the " +
        std::to_string(kMaxDeletionVectorPositionsPerStatement) +
        " deleted positions this reader will retain while planning (reached at '" + dv.file_path +
        "'); the scan declines rather than sizing a plan-time allocation "
        "from what the table wrote");
    total += dv.record_count;
  }
  std::set<std::string_view> claimed;
  for (auto const& dv : files.deletion_vector_entries) {
    if (!claimed.insert(dv.referenced_data_file).second)
      throw std::runtime_error(
        "[iceberg] Two live deletion vectors both claim data file '" + dv.referenced_data_file +
        "' (the second is in '" + dv.file_path +
        "'); which one applies would depend on manifest order, which Iceberg does not define");
  }
}

bool IcebergDeleteFileEntry::has_decodable_record_count() const
{
  return record_count >= 0 && record_count <= kMaxDeletionVectorPositions;
}

std::unordered_set<std::string> iceberg_files_without_partition_values(
  duckdb::ClientContext& context, iceberg_delete_inventory const& inventory)
{
  iceberg_metadata_connection connection(context);
  std::unordered_map<std::string, bool> manifests;
  std::unordered_set<std::string> files, unproved;
  for (auto const& entry : inventory.entries) {
    if (entry.content != "DATA") continue;
    auto [it, fresh] = manifests.emplace(entry.manifest_path, false);
    if (fresh) {
      // The manifest is given as a file to open by its name: as a string it is a pattern.
      auto result = connection.Query("SELECT data_file.partition FROM read_avro([{'filename': '" +
                                     escape_sql_string(entry.manifest_path) + "'}]) LIMIT 0");
      // The pinned Avro reader represents an empty record as NULL (older builds
      // used INTEGER). Nonempty partition records are STRUCTs. Unknown/
      // unavailable schemas grant no proof.
      it->second = result && !result->HasError() && result->GetTypes().size() == 1 &&
                   (result->GetTypes()[0] == duckdb::LogicalType::SQLNULL ||
                    result->GetTypes()[0] == duckdb::LogicalType::INTEGER);
    }
    auto const path = sirius::io::strip_file_scheme(entry.file_path);
    if (it->second)
      files.insert(path);
    else
      unproved.insert(path);
  }
  for (auto const& path : unproved)
    files.erase(path);
  return files;
}

inventory_result read_delete_inventory(
  duckdb::ClientContext& context,
  std::string const& table_path,
  std::optional<int64_t> snapshot_id,
  std::string_view injection,
  std::string_view expected_table_uuid,
  std::function<std::string(duckdb::ClientContext&)> const& unconfirmed_table)
{
  auto counters = iceberg_counters(context);
  iceberg_metadata_connection metadata_conn(context);
  auto& conn            = metadata_conn.get();
  std::string arguments = "('" + escape_sql_string(table_path) + "'";
  if (snapshot_id.has_value()) {
    arguments += ", snapshot_from_id = " + std::to_string(snapshot_id.value());
  }
  auto source = "iceberg_metadata" + arguments;
  bool const extension_checks_uuid =
    !expected_table_uuid.empty() && iceberg_metadata_accepts_expected_table_uuid(context);
  if (extension_checks_uuid) {
    source +=
      ", expected_table_uuid = '" + escape_sql_string(std::string(expected_table_uuid)) + "'";
  }
  source += ")";
  // status is the entry's liveness (ADDED / EXISTING / DELETED); a manifest keeps listing entries
  // that later commits retired. Without this filter a delete file that a compaction replaced is
  // read back as live and removes rows the current snapshot keeps.
  auto const live = source + " WHERE status <> 'DELETED'";

  // Injection is latched by the planning attempt, after the original scan bound successfully.
  if (injection == "missing") throw inventory_query_error("", true);
  if (injection == "fail") throw inventory_query_error("injected inventory query failure", false);
  if (unconfirmed_table && !extension_checks_uuid) {
    // Returned, not thrown: an exception from the callback would invalidate this connection's
    // transaction, which the inventory query below runs in.
    std::string reason;
    conn.read_catalog([&](duckdb::ClientContext& inner) { reason = unconfirmed_table(inner); });
    if (!reason.empty()) throw inventory_query_error(reason, false, /*unconfirmed=*/true);
  }
  // One query supplies the equality count and the inventory the equality plan is checked against.
  if (counters) ++counters->iceberg_manifest_walks;
  auto meta_result = conn.Submit(
    "SELECT content::VARCHAR, file_path, manifest_sequence_number, file_format, manifest_path, "
    "data_sequence_number "
    "FROM " +
    live);
  if (!meta_result) throw inventory_query_error("", true);
  if (meta_result->HasError()) throw inventory_query_error(meta_result->GetError(), false);
  inventory_result result{iceberg_delete_inventory{}, 0};
  result.inventory->table = table_path;
  std::vector<duckdb::unique_ptr<duckdb::DataChunk>> chunks;
  uint64_t bytes      = sizeof(iceberg_delete_inventory);
  uint64_t peak_bytes = bytes;
  try {
    duckdb::QueryResultStream<> stream(std::move(meta_result));
    while (auto chunk = stream.Fetch()) {
      if (chunk->size() == 0) break;
      duckdb::UnifiedVectorFormat content;
      chunk->data[0].ToUnifiedFormat(chunk->size(), content);
      auto const* values = content.GetData<duckdb::string_t>();
      for (duckdb::idx_t i = 0; i < chunk->size(); ++i) {
        auto const row = content.sel->get_index(i);
        if (content.validity.RowIsValid(row) &&
            std::string_view(values[row].GetDataUnsafe(), values[row].GetSize()) ==
              "EQUALITY_DELETES")
          ++result.equality_count;
      }
      peak_bytes = std::max(peak_bytes, bytes + chunk->GetAllocationSize());
      bytes += chunk->GetAllocationSize();
      chunks.push_back(std::move(chunk));
    }
    if (stream.HasError()) throw std::runtime_error(stream.GetError());
  } catch (std::exception const& error) {
    throw inventory_query_error(error.what(), false);
  }
  for (auto& chunk : chunks) {
    for (duckdb::idx_t i = 0; i < chunk->size(); ++i) {
      // A NULL inherited sequence number cannot order a delete against a data file. Keep it
      // distinguishable from every real one; read_equality_plan() refuses it.
      auto const data_seq = chunk->GetValue(5, i);
      iceberg_delete_inventory::entry row{
        chunk->GetValue(0, i).ToString(),
        chunk->GetValue(1, i).ToString(),
        chunk->GetValue(2, i).GetValue<int64_t>(),
        chunk->GetValue(3, i).ToString(),
        chunk->GetValue(4, i).ToString(),
        data_seq.IsNull() ? int64_t{-1} : data_seq.GetValue<int64_t>()};
      bytes += row.content.capacity() + row.file_path.capacity() + row.file_format.capacity() +
               row.manifest_path.capacity() + 4;
      auto old_capacity = result.inventory->entries.capacity();
      result.inventory->entries.push_back(std::move(row));
      auto capacity = result.inventory->entries.capacity();
      peak_bytes    = std::max(peak_bytes,
                            bytes + (capacity + (capacity != old_capacity ? old_capacity : 0)) *
                                      sizeof(iceberg_delete_inventory::entry));
    }
    bytes -= chunk->GetAllocationSize();
    chunk.reset();
  }
  // A position delete is compared by the spec its manifest is written under, which the manifest
  // list names for every manifest. Read here, in the transaction that read the entries.
  if (std::any_of(result.inventory->entries.begin(),
                  result.inventory->entries.end(),
                  [](auto const& entry) { return entry.content == "POSITION_DELETES"; })) {
    auto listed =
      conn.Query("SELECT path, partition_spec_id FROM iceberg_manifests" + arguments + ")");
    if (!listed) throw inventory_query_error("", true);
    if (listed->HasError()) throw inventory_query_error(listed->GetError(), false);
    while (auto chunk = listed->Fetch()) {
      if (chunk->size() == 0) break;
      for (duckdb::idx_t i = 0; i < chunk->size(); ++i)
        result.inventory->manifest_specs.emplace(chunk->GetValue(0, i).ToString(),
                                                 chunk->GetValue(1, i).GetValue<int32_t>());
    }
    // The entries and the list are two reads of the table. A list that does not name a manifest
    // the entries were read from is of a table that replaced this one between them.
    if (injection == "replaced") result.inventory->manifest_specs.clear();
    std::string_view named;
    for (auto const& entry : result.inventory->entries) {
      if (entry.manifest_path == named) continue;
      named = entry.manifest_path;
      if (!result.inventory->manifest_specs.contains(entry.manifest_path))
        throw inventory_query_error(
          "the manifest list read for " + table_path + " does not list manifest '" +
            entry.manifest_path +
            "', which its entries were read from: the table was replaced between the two reads, "
            "so its delete files cannot be tied to the bound table",
          false,
          /*unconfirmed=*/true);
    }
  }
  if (counters) {
    auto peak = counters->iceberg_inventory_bytes_peak.load();
    while (peak < peak_bytes &&
           !counters->iceberg_inventory_bytes_peak.compare_exchange_weak(peak, peak_bytes)) {}
  }
  return result;
}

static_assert(kMaxEqualityDeleteRowsPerFile == kMaxDeletionVectorPositions,
              "the per-file equality-delete ceiling is the per-vector deletion-vector ceiling");

bool charge_equality_deletes(iceberg_equality_plan const& plan,
                             equality_delete_charge& total,
                             int64_t statement_row_limit)
{
  for (auto const& file : plan.files) {
    // Compared by subtraction: the terms come from manifests, and a sum could overflow.
    if (file.record_count < 0 || file.file_size_in_bytes < 0 ||
        file.record_count > kMaxEqualityDeleteRowsPerFile ||
        file.record_count > statement_row_limit - total.rows ||
        file.file_size_in_bytes > kMaxEqualityDeleteBytesPerStatement - total.bytes)
      return false;
    total.rows += file.record_count;
    total.bytes += file.file_size_in_bytes;
  }
  return true;
}

namespace {

/// Whether a manifest's `partition-spec` partitions: it has a field whose transform is not `void`.
bool spec_partitions(std::string const& spec_json)
{
  using namespace duckdb_yyjson;
  std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
    yyjson_read(spec_json.data(), spec_json.size(), 0), yyjson_doc_free);
  auto* fields = doc ? yyjson_doc_get_root(doc.get()) : nullptr;
  if (!yyjson_is_arr(fields)) throw std::invalid_argument("partition-spec is not a JSON array");
  std::size_t index, count;
  yyjson_val* field;
  yyjson_arr_foreach(fields, index, count, field)
  {
    auto const* transform = yyjson_get_str(yyjson_obj_get(field, "transform"));
    if (!transform) throw std::invalid_argument("partition-spec field has no transform");
    if (std::string_view(transform) != "void") return true;
  }
  return false;
}

/// What a manifest records about one key column of one file.
struct key_bounds {
  std::string lower, upper;  // Serialized bounds; empty when not recorded.
  bool no_nulls = false;     // The null count is recorded as zero.
  // Of a delete file's key once the compared keys are known: its position among them, which is
  // also its position in a data file's bounds. It takes no room beside `no_nulls`.
  uint32_t ranged = 0;
};

static_assert(sizeof(key_bounds) == 2 * sizeof(std::string) + sizeof(std::size_t));

/// The same as views of a manifest chunk: nothing is copied before the caller has room for it.
struct key_bounds_view {
  std::string_view lower, upper;
  bool no_nulls = false;

  /// The host bytes a copy takes.
  [[nodiscard]] std::size_t bytes() const
  {
    return sizeof(key_bounds) + lower.size() + upper.size();
  }
  [[nodiscard]] key_bounds copy() const
  {
    return {std::string(lower), std::string(upper), no_nulls};
  }
};

/// The host bytes copies of @p keys take.
std::size_t bytes_of(std::vector<key_bounds_view> const& keys)
{
  std::size_t bytes = 0;
  for (auto const& key : keys)
    bytes += key.bytes();
  return bytes;
}

std::vector<key_bounds> copies_of(std::vector<key_bounds_view> const& keys)
{
  std::vector<key_bounds> copies;
  copies.reserve(keys.size());
  for (auto const& key : keys)
    copies.push_back(key.copy());
  return copies;
}

/// What the `data_file` column of a manifest chunk records about keys, read from its child
/// vectors. The three maps are optional fields, looked up by name: without them, nothing.
class key_bounds_reader {
 public:
  /// @param max_bound_length A longer bound counts as not recorded.
  key_bounds_reader(duckdb::Vector const& data_file, std::size_t max_bound_length)
    : _max_bound_length(max_bound_length)
  {
    if (data_file.GetType().id() != duckdb::LogicalTypeId::STRUCT) return;
    data_file.ToUnifiedFormat(_rows);
    auto const& members = duckdb::StructVector::GetEntries(data_file);
    for (duckdb::idx_t member = 0; member < members.size(); ++member) {
      auto const& name = duckdb::StructType::GetChildName(data_file.GetType(), member);
      if (name == "lower_bounds") _lower.bind(members[member], duckdb::LogicalTypeId::BLOB);
      if (name == "upper_bounds") _upper.bind(members[member], duckdb::LogicalTypeId::BLOB);
      if (name == "null_value_counts") _nulls.bind(members[member], duckdb::LogicalTypeId::BIGINT);
    }
  }

  /// What the entry in row @p row records about field @p id, valid while the chunk is. Throws
  /// when a map lists the field twice: nothing says which entry to trust.
  [[nodiscard]] key_bounds_view of(duckdb::idx_t row, int32_t id) const
  {
    if (_rows.sel == nullptr || !_rows.validity.RowIsValid(_rows.sel->get_index(row))) return {};
    auto const nulls = _nulls.find(row, id);
    return {bound(_lower, row, id),
            bound(_upper, row, id),
            nulls && duckdb::UnifiedVectorFormat::GetData<int64_t>(_nulls.values)[*nulls] == 0};
  }

 private:
  /// One map of field ID to value. A column of another shape is left unbound and finds nothing.
  struct metric_map {
    void bind(duckdb::Vector const& map, duckdb::LogicalTypeId value_type)
    {
      if (map.GetType().id() != duckdb::LogicalTypeId::MAP ||
          duckdb::MapType::KeyType(map.GetType()).id() != duckdb::LogicalTypeId::INTEGER ||
          duckdb::MapType::ValueType(map.GetType()).id() != value_type)
        return;
      map.ToUnifiedFormat(lists);
      duckdb::MapVector::GetKeys(map).ToUnifiedFormat(keys);
      duckdb::MapVector::GetValues(map).ToUnifiedFormat(values);
      bound = true;
    }

    /// Where `values` holds what row @p row maps field @p id to, when it holds a value.
    [[nodiscard]] std::optional<duckdb::idx_t> find(duckdb::idx_t row, int32_t id) const
    {
      if (!bound) return std::nullopt;
      auto const index = lists.sel->get_index(row);
      if (!lists.validity.RowIsValid(index)) return std::nullopt;
      auto const entry = duckdb::UnifiedVectorFormat::GetData<duckdb::list_entry_t>(lists)[index];
      auto const* ids  = duckdb::UnifiedVectorFormat::GetData<int32_t>(keys);
      std::optional<duckdb::idx_t> found;
      for (auto at = entry.offset; at < entry.offset + entry.length; ++at) {
        auto const key = keys.sel->get_index(at);
        if (!keys.validity.RowIsValid(key) || ids[key] != id) continue;
        if (found) throw std::invalid_argument("a metric map lists a field twice");
        found = at;
      }
      if (!found) return std::nullopt;
      auto const value = values.sel->get_index(*found);
      return values.validity.RowIsValid(value) ? std::optional(value) : std::nullopt;
    }

    duckdb::UnifiedVectorFormat lists, keys, values;
    bool bound = false;
  };

  /// A serialized bound, or empty when the manifest records none or one longer than the plan
  /// keeps.
  [[nodiscard]] std::string_view bound(metric_map const& map, duckdb::idx_t row, int32_t id) const
  {
    auto const at = map.find(row, id);
    if (!at) return {};
    // A reference: a short string is stored in the vector's own entry.
    auto const& bytes = duckdb::UnifiedVectorFormat::GetData<duckdb::string_t>(map.values)[*at];
    if (bytes.GetSize() > _max_bound_length) return {};
    return {bytes.GetData(), bytes.GetSize()};
  }

  std::size_t _max_bound_length;
  duckdb::UnifiedVectorFormat _rows;
  metric_map _lower, _upper, _nulls;
};

/// Takes what one data-file entry records and the position, in the list read, of the manifest
/// it is in; false to stop reading.
using key_bounds_sink =
  std::function<bool(std::string const&, std::size_t, std::vector<key_bounds_view> const&)>;

/// Hands @p sink what the live entries of @p manifests record for @p ids, one entry per ID.
/// False when the manifests cannot be read or @p sink stops: bounds are optional and so is
/// pruning by them, so that is not an error. The query names no optional field, which a
/// manifest may not have, and is streamed, so the stream's buffer is held and not every entry.
/// It can still fail, and a failed query aborts the connection's transaction: nothing may
/// follow it. `file_index` is the position of a row's manifest in the list, whatever the
/// spelling `read_avro` reports it under; the caller passes only names `read_avro` opens as
/// they are written, since any other could open several files and shift the positions.
/// @p before_fetch, when set, is called before each chunk is fetched, with the number fetched
/// so far.
bool read_key_bounds(iceberg_metadata_connection& connection,
                     std::vector<std::string_view> const& manifests,
                     std::vector<int32_t> const& ids,
                     std::size_t max_bound_length,
                     key_bounds_sink const& sink,
                     std::function<void(std::size_t)> const& before_fetch)
{
  // The pattern selects `status` again and, with it, any column of the manifests themselves
  // named `file_index`. No other column is asked for: one that a later manifest lacks, as a
  // format version 1 manifest lacks the sequence numbers, would fail the read.
  std::string sql =
    "SELECT data_file.file_path, file_index, data_file, "
    "COLUMNS('(?i)^(status|file_index)$') FROM read_avro([";
  for (auto const manifest : manifests)
    sql += (sql.back() == '[' ? "'" : ", '") + escape_sql_string(std::string(manifest)) + "'";
  sql += "]) WHERE status <> 2";
  try {
    auto result = connection.get().Submit(sql);
    if (!result || result->HasError()) return false;
    // A manifest column named `file_index` is bound before read_avro's own, and what it holds
    // is the file's to choose.
    auto const& names = result->GetNames();
    for (duckdb::idx_t column = 3; column < names.size(); ++column)
      if (duckdb::StringUtil::CIEquals(names[column].GetIdentifierName(), "file_index"))
        return false;
    duckdb::QueryResultStream<> stream(std::move(result));
    std::vector<key_bounds_view> keys;
    for (std::size_t fetched = 0;; ++fetched) {
      if (before_fetch) before_fetch(fetched);
      auto chunk = stream.Fetch();
      if (!chunk || chunk->size() == 0) break;
      chunk->Flatten();
      key_bounds_reader const bounds(chunk->data[2], max_bound_length);
      for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
        keys.clear();
        for (auto const id : ids)
          keys.push_back(bounds.of(row, id));
        if (!sink(chunk->GetValue(0, row).ToString(),
                  chunk->GetValue(1, row).GetValue<uint64_t>(),
                  keys))
          return false;
      }
    }
    if (stream.HasError()) return false;
  } catch (std::exception const&) {
    return false;
  }
  return true;
}

/// A bound of an integral key as a manifest serializes it: little-endian, in the width of the
/// type that wrote it. Nullopt for any other length.
std::optional<int64_t> integral_bound(duckdb::LogicalTypeId type, std::string_view bytes)
{
  uint64_t raw = 0;
  for (auto i = bytes.size(); i-- > 0;)
    raw = raw << 8 | static_cast<uint8_t>(bytes[i]);
  switch (type) {
    case duckdb::LogicalTypeId::BOOLEAN:
      return bytes.size() == 1 ? std::optional<int64_t>(raw != 0) : std::nullopt;
    case duckdb::LogicalTypeId::BIGINT:
      // A file written before the key was promoted from int records 4-byte bounds.
      if (bytes.size() == 8) return static_cast<int64_t>(raw);
      [[fallthrough]];
    case duckdb::LogicalTypeId::INTEGER:
    case duckdb::LogicalTypeId::DATE:
      return bytes.size() == 4 ? std::optional<int64_t>(static_cast<int32_t>(raw)) : std::nullopt;
    case duckdb::LogicalTypeId::TIMESTAMP:
    case duckdb::LogicalTypeId::TIMESTAMP_NS:
      return bytes.size() == 8 ? std::optional<int64_t>(static_cast<int64_t>(raw)) : std::nullopt;
    default: return std::nullopt;
  }
}

}  // namespace

bool equality_key_ranges_disjoint(duckdb::LogicalType const& type,
                                  std::string_view a_lower,
                                  std::string_view a_upper,
                                  std::string_view b_lower,
                                  std::string_view b_upper)
{
  if (a_lower.empty() || a_upper.empty() || b_lower.empty() || b_upper.empty()) return false;
  if (type.id() == duckdb::LogicalTypeId::VARCHAR) {
    for (auto const bound : {a_lower, a_upper, b_lower, b_upper})
      if (!std::all_of(bound.begin(), bound.end(), [](unsigned char c) { return c < 0x80; }))
        return false;
    return a_upper < b_lower || b_upper < a_lower;
  }
  auto const a_low  = integral_bound(type.id(), a_lower);
  auto const a_high = integral_bound(type.id(), a_upper);
  auto const b_low  = integral_bound(type.id(), b_lower);
  auto const b_high = integral_bound(type.id(), b_upper);
  return a_low && a_high && b_low && b_high && (*a_high < *b_low || *b_high < *a_low);
}

iceberg_equality_plan read_equality_plan(duckdb::ClientContext& context,
                                         iceberg_delete_inventory const& inventory,
                                         std::size_t max_files_per_data_file,
                                         equality_key_types const& key_types,
                                         equality_key_bounds_limits const& limits)
{
  auto const fail = [](std::string const& what) {
    return equality_plan_error("[iceberg] equality deletes: " + what);
  };

  struct listed {
    int64_t sequence;
    std::string_view manifest;
    bool read = false;
  };
  std::unordered_map<std::string_view, listed> data, deletes;
  for (auto const& entry : inventory.entries) {
    auto* files = entry.content == "DATA"               ? &data
                  : entry.content == "EQUALITY_DELETES" ? &deletes
                                                        : nullptr;
    if (!files) continue;
    // Without its inherited sequence number a file cannot be ordered against the others.
    if (entry.data_sequence_number < 0)
      throw fail("'" + entry.file_path + "' has no data sequence number");
    if (!files->emplace(entry.file_path, listed{entry.data_sequence_number, entry.manifest_path})
           .second)
      throw fail("the inventory lists '" + entry.file_path + "' twice");
  }

  iceberg_metadata_connection metadata_conn(context);
  // One manifest's live entries of one content kind, with the spec its header names. Kind 0 is
  // not tested: a data manifest holds data files only, and has no `content` field when format
  // version 1 wrote it. The inventory supplies the manifest paths, so the table path is not
  // resolved again. The read is streamed, so the stream's buffer is held and not every entry
  // of the manifest: the result hands out the next chunk, or null after the last, and throws
  // when the read fails part way as it does when it fails at once.
  auto const read_manifest = [&](std::string_view manifest, std::string const& columns, int kind) {
    auto const path       = "'" + escape_sql_string(std::string(manifest)) + "'";
    auto const unreadable = [&fail, name = std::string(manifest)](std::string const& why) {
      return fail("manifest '" + name + "' could not be read: " + why);
    };
    // read_avro is given the manifest as a file to open by its name: as a string it is a pattern.
    auto result = metadata_conn.get().Submit(
      "SELECT data_file.file_path, data_file.\"partition\", "
      "(SELECT value FROM avro_metadata(" +
      path +
      ") WHERE key = 'partition-spec-id'), "
      "(SELECT value FROM avro_metadata(" +
      path + ") WHERE key = 'partition-spec')" + columns + " FROM read_avro([{'filename': " + path +
      "}]) WHERE " +
      (kind == 0 ? "" : "data_file.\"content\" = " + std::to_string(kind) + " AND ") +
      "status <> 2");
    if (!result || result->HasError())
      throw unreadable(result ? result->GetError() : "null result");
    return [stream = std::make_unique<duckdb::QueryResultStream<>>(std::move(result)), unreadable] {
      auto chunk = stream->Fetch();
      if (!chunk && stream->HasError()) throw unreadable(stream->GetError());
      return chunk;
    };
  };
  // Marks @p path as read from @p manifest, or refuses an entry the inventory does not list there.
  auto const claim = [&](std::unordered_map<std::string_view, listed>& files,
                         std::string const& path,
                         std::string_view manifest) -> std::pair<std::string_view, listed const&> {
    auto const found = files.find(path);
    if (found == files.end() || found->second.manifest != manifest || found->second.read)
      throw fail("manifest '" + std::string(manifest) + "' lists '" + path +
                 "' as live, which the inventory does not list there exactly once");
    found->second.read = true;
    return {found->first, found->second};
  };
  auto const require_all_read = [&](std::unordered_map<std::string_view, listed> const& files) {
    for (auto const& [path, entry] : files)
      if (!entry.read)
        throw fail("the inventory lists '" + std::string(path) + "' in manifest '" +
                   std::string(entry.manifest) + "', which does not list it as live");
  };
  auto const spec_id_of = [&](duckdb::Value const& value, std::string_view manifest) {
    try {
      if (!value.IsNull()) return value.GetValue<int32_t>();
    } catch (std::exception const&) {
    }
    throw fail("manifest '" + std::string(manifest) + "' does not name its partition spec");
  };

  struct scoped_delete {
    uint32_t file;
    int64_t sequence;
  };
  std::vector<iceberg_equality_delete_file> files;
  // Deletes stored under a spec that does not partition apply to every data file. The others
  // apply within their partition: the same spec and the same partition tuple.
  std::vector<scoped_delete> everywhere;
  std::map<int32_t, duckdb::value_map_t<std::vector<scoped_delete>>> by_partition;
  std::map<int32_t, duckdb::LogicalType> tuple_type;

  std::set<std::string_view> delete_manifests;
  for (auto const& [path, entry] : deletes)
    delete_manifests.insert(entry.manifest);
  // What each delete file records about its keys, in `equality_ids` order, and each data file
  // about the keys of `ranged_ids`. They are host memory that grows with the files, so a file's
  // bounds are copied out of its manifest chunk only when the ceiling leaves room for them.
  std::vector<std::vector<key_bounds>> delete_bounds;
  std::unordered_map<std::string, std::vector<key_bounds>> data_bounds;
  std::size_t bounds_bytes = 0;
  auto const has_room      = [&](std::size_t bytes) {
    if (bounds_bytes + bytes > limits.max_bytes) return false;
    bounds_bytes += bytes;
    return true;
  };
  // Whether `read_avro` opens every manifest as its name is written: a name without pattern
  // characters that DuckDB's own path parser calls absolute, a path from the root or a URI. A
  // pattern may be read from another file than the inventory names. So may a name with a
  // leading `~`, which is replaced by the home directory before the name is looked at for a
  // pattern, and one with a backslash, which DuckDB's httpfs takes for a pattern in an S3 name.
  // Any other name DuckDB resolves against the working directory, the home directory or the
  // directories of `file_search_path`, where it opens a file in each that has one. In a list
  // either shifts the positions rows are attributed by. Every read below passes the names as
  // they are written, so all of them read the same files while this holds; the bounds of a
  // table with another name are not used.
  auto const named_literally = [](std::unordered_map<std::string_view, listed> const& files) {
    return std::all_of(files.begin(), files.end(), [](auto const& file) {
      auto const name = std::string(file.second.manifest);
      if (name.starts_with('~') || name.find('\\') != std::string::npos) return false;
      try {
        return !duckdb::FileSystem::HasGlob(name) && duckdb::Path::FromString(name).IsAbsolute();
      } catch (std::exception const&) {
        // The parser rejects a `file://` name of another host.
        return false;
      }
    });
  };
  // Bounds are read and compared while this holds. When it stops holding, for whatever reason,
  // no bounds are used and both sets are released.
  bool pruning = key_types && limits.max_bytes > 0 && limits.max_comparisons > 0 &&
                 limits.max_bound_length > 0 && named_literally(deletes) && named_literally(data);
  auto const stop_pruning = [&] {
    pruning = false;
    decltype(delete_bounds)().swap(delete_bounds);
    decltype(data_bounds)().swap(data_bounds);
  };
  for (auto const manifest : delete_manifests) {
    // The bounds come with the entries, as the whole `data_file`: they are optional fields, and
    // naming a field a manifest does not have fails the query and aborts this connection's
    // transaction.
    auto const with_bounds = pruning;
    auto const next_chunk =
      read_manifest(manifest,
                    std::string(", data_file.equality_ids, data_file.record_count, "
                                "data_file.file_size_in_bytes") +
                      (with_bounds ? ", data_file" : ""),
                    2);
    while (true) {
      auto chunk = next_chunk();
      if (!chunk || chunk->size() == 0) break;
      std::optional<key_bounds_reader> bounds;
      if (with_bounds) {
        chunk->Flatten();
        bounds.emplace(chunk->data[7], limits.max_bound_length);
      }
      for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
        auto const [path, entry] = claim(deletes, chunk->GetValue(0, row).ToString(), manifest);
        iceberg_equality_delete_file file;
        file.file_path = std::string(path);
        auto const ids = chunk->GetValue(4, row);
        if (!ids.IsNull())
          for (auto const& id : duckdb::ListValue::GetChildren(ids)) {
            if (id.IsNull())
              throw fail("an equality_ids entry of '" + file.file_path + "' is NULL");
            file.equality_ids.push_back(id.GetValue<int32_t>());
          }
        if (file.equality_ids.empty())
          throw fail("equality delete '" + file.file_path + "' has no equality_ids");
        if (std::set<int32_t>(file.equality_ids.begin(), file.equality_ids.end()).size() !=
            file.equality_ids.size())
          throw fail("equality delete '" + file.file_path + "' repeats an equality id");
        auto const rows  = chunk->GetValue(5, row);
        auto const bytes = chunk->GetValue(6, row);
        if (rows.IsNull() || bytes.IsNull() || rows.GetValue<int64_t>() < 0 ||
            bytes.GetValue<int64_t>() < 0)
          throw fail("equality delete '" + file.file_path +
                     "' has no usable record count or file size");
        file.record_count       = rows.GetValue<int64_t>();
        file.file_size_in_bytes = bytes.GetValue<int64_t>();
        if (bounds && pruning) {
          std::vector<key_bounds_view> keys;
          try {
            for (auto const id : file.equality_ids)
              keys.push_back(bounds->of(row, id));
          } catch (std::exception const&) {
            keys.clear();  // Maps of an unexpected shape prove nothing.
          }
          if (has_room(sizeof(std::vector<key_bounds>) + bytes_of(keys)))
            delete_bounds.push_back(copies_of(keys));
          else
            stop_pruning();
        }

        auto const spec_id = spec_id_of(chunk->GetValue(2, row), manifest);
        auto const spec    = chunk->GetValue(3, row);
        bool partitions    = false;
        try {
          if (spec.IsNull()) throw std::invalid_argument("no partition-spec");
          partitions = spec_partitions(spec.ToString());
        } catch (std::invalid_argument const& error) {
          throw fail("manifest '" + std::string(manifest) + "': " + error.what());
        }
        scoped_delete const scoped{static_cast<uint32_t>(files.size()), entry.sequence};
        if (!partitions) {
          everywhere.push_back(scoped);
        } else {
          // In the types its values compare in, as the tuple of a position delete is.
          auto tuple = promoted(chunk->GetValue(1, row));
          if (tuple.IsNull() || tuple.type().id() != duckdb::LogicalTypeId::STRUCT)
            throw fail("equality delete '" + file.file_path + "' has no partition tuple");
          // DuckDB's Iceberg reader takes -0.0 and +0.0 for one partition, while the spec compares
          // their bit patterns. A delete stored under either zero is left to DuckDB.
          for (auto const& value : duckdb::StructValue::GetChildren(tuple))
            if (!value.IsNull() && value.type().IsFloating() && value.GetValue<double>() == 0)
              throw fail("equality delete '" + file.file_path +
                         "' is stored under a floating-point partition value of zero");
          // Tuples of one spec are compared as values, which needs one type for all of them.
          if (auto const [type, fresh] = tuple_type.emplace(spec_id, tuple.type());
              !fresh && type->second != tuple.type())
            throw fail("partition tuples of spec " + std::to_string(spec_id) + " differ in type");
          by_partition[spec_id][std::move(tuple)].push_back(scoped);
        }
        files.push_back(std::move(file));
      }
    }
  }
  require_all_read(deletes);

  std::set<std::string_view> data_manifests;
  for (auto const& [path, entry] : data)
    data_manifests.insert(entry.manifest);

  // The keys whose type the caller compares. The data manifests are read for their bounds only
  // when a delete file records a usable range of such a key.
  std::vector<int32_t> ranged_ids;
  std::vector<duckdb::LogicalType> ranged_types;
  if (pruning) {
    std::set<int32_t> ids;
    for (auto const& file : files)
      ids.insert(file.equality_ids.begin(), file.equality_ids.end());
    for (auto const id : ids) {
      if (auto type = key_types(id)) {
        ranged_ids.push_back(id);
        ranged_types.push_back(std::move(*type));
      }
    }
    // Each delete file keeps only the keys a data file is looked at for: those whose type is
    // compared and whose range the file records. A pair of files then costs no more than these
    // keys, however many the delete file has.
    bool usable = false;
    for (std::size_t file = 0; file < files.size(); ++file) {
      auto& keys       = delete_bounds[file];
      std::size_t kept = 0;
      for (std::size_t key = 0; key < keys.size(); ++key) {
        auto const id     = files[file].equality_ids[key];
        auto const ranged = std::lower_bound(ranged_ids.begin(), ranged_ids.end(), id);
        if (ranged == ranged_ids.end() || *ranged != id || keys[key].lower.empty() ||
            keys[key].upper.empty())
          continue;
        keys[key].ranged = static_cast<uint32_t>(ranged - ranged_ids.begin());
        if (kept != key) keys[kept] = std::move(keys[key]);
        ++kept;
      }
      keys.resize(kept);
      usable |= kept != 0;
    }
    if (!usable) stop_pruning();
  }
  // A data file's bounds are kept with its path, under the same ceiling.
  std::size_t entries_read = 0;
  auto const keep_bounds   = [&](std::string_view path, std::vector<key_bounds_view> const& keys) {
    if (!has_room(sizeof(decltype(data_bounds)::value_type) + path.size() + bytes_of(keys)))
      return false;
    data_bounds.emplace(std::string(path), copies_of(keys));
    ++entries_read;
    return true;
  };

  // Data manifests are read for their partitions when a delete is partition-scoped, and for
  // their bounds when a delete file records a usable range: one read serves both.
  struct placement {
    int32_t spec_id;
    duckdb::Value tuple;
  };
  std::unordered_map<std::string_view, placement> placed;
  if (!by_partition.empty()) {
    for (auto const manifest : data_manifests) {
      auto const with_bounds = pruning;
      auto const next_chunk  = read_manifest(manifest, with_bounds ? ", data_file" : "", 0);
      while (true) {
        auto chunk = next_chunk();
        if (!chunk || chunk->size() == 0) break;
        std::optional<key_bounds_reader> bounds;
        if (with_bounds) {
          chunk->Flatten();
          bounds.emplace(chunk->data[4], limits.max_bound_length);
        }
        for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
          auto const path = claim(data, chunk->GetValue(0, row).ToString(), manifest).first;
          placed.emplace(path,
                         placement{spec_id_of(chunk->GetValue(2, row), manifest),
                                   promoted(chunk->GetValue(1, row))});
          if (!bounds || !pruning) continue;
          try {
            std::vector<key_bounds_view> keys;
            for (auto const id : ranged_ids)
              keys.push_back(bounds->of(row, id));
            if (!keep_bounds(path, keys)) stop_pruning();
          } catch (std::exception const&) {
            stop_pruning();  // Maps of an unexpected shape prove nothing.
          }
        }
      }
    }
    require_all_read(data);
  } else if (pruning) {
    // The last query on this connection: it may fail. An entry counts when the inventory lists
    // its path in the manifest it was read from and no entry of that path came before: two
    // entries may record different bounds, and nothing says which to trust.
    std::vector<std::string_view> const manifests(data_manifests.begin(), data_manifests.end());
    auto const counters = iceberg_counters(context);
    auto const complete = read_key_bounds(
      metadata_conn,
      manifests,
      ranged_ids,
      limits.max_bound_length,
      [&](std::string const& path, std::size_t manifest, std::vector<key_bounds_view> const& keys) {
        auto const found = data.find(path);
        if (found == data.end() || found->second.read || manifest >= manifests.size() ||
            found->second.manifest != manifests[manifest])
          return false;
        found->second.read = true;
        return keep_bounds(found->first, keys);
      },
      counters && counters->track_units ? counters->iceberg_key_bounds_fetch_for_testing
                                        : std::function<void(std::size_t)>{});
    if (!complete) stop_pruning();
  }
  if (auto counters = iceberg_counters(context))
    counters->iceberg_key_bounds_entries_read += entries_read;

  // Whether the bounds prove that delete file @p file matches no row of a data file. One key is
  // enough. A NULL key matches a NULL value and bounds leave NULLs out, so a key decides only
  // when one of the two files holds no NULL in it and both record a range. Each usable key
  // looked at for a data file counts against the plan's budget, whether or not it decides;
  // past the budget nothing is looked at, and the file may match.
  std::size_t compared = 0;
  auto const ruled_out = [&](uint32_t file, std::vector<key_bounds> const& data_keys) {
    for (auto const& deleted : delete_bounds[file]) {
      if (compared == limits.max_comparisons) return false;
      ++compared;
      auto const& existing = data_keys[deleted.ranged];
      if (!deleted.no_nulls && !existing.no_nulls) continue;
      if (existing.lower.empty() || existing.upper.empty()) continue;
      if (equality_key_ranges_disjoint(ranged_types[deleted.ranged],
                                       deleted.lower,
                                       deleted.upper,
                                       existing.lower,
                                       existing.upper))
        return true;
    }
    return false;
  };

  auto const by_sequence = [](scoped_delete const& a, scoped_delete const& b) {
    return a.sequence < b.sequence;
  };
  std::sort(everywhere.begin(), everywhere.end(), by_sequence);
  for (auto& [spec_id, tuples] : by_partition)
    for (auto& [tuple, scope] : tuples)
      std::sort(scope.begin(), scope.end(), by_sequence);

  iceberg_equality_plan plan;
  std::vector<bool> applies(files.size(), false);
  // The data files each list of deletes is ordered against: (data sequence number, data file).
  using domain = std::vector<std::pair<int64_t, std::size_t>>;
  std::unordered_map<std::vector<scoped_delete> const*, domain> domains;
  std::size_t data_index = 0;
  for (auto const& [path, entry] : data) {
    std::vector<uint32_t> applicable;
    std::vector<key_bounds> const* data_keys = nullptr;
    if (pruning) {
      if (auto const found = data_bounds.find(std::string(path)); found != data_bounds.end())
        data_keys = &found->second;
    }
    // Strictly newer deletes only: an upsert must not delete the row it writes.
    auto const add = [&](std::vector<scoped_delete> const& scope) {
      domains[&scope].emplace_back(entry.sequence, data_index);
      auto first = std::upper_bound(
        scope.begin(), scope.end(), entry.sequence, [](int64_t sequence, scoped_delete const& d) {
          return sequence < d.sequence;
        });
      for (; first != scope.end() && applicable.size() <= max_files_per_data_file; ++first)
        if (data_keys == nullptr || !ruled_out(first->file, *data_keys))
          applicable.push_back(first->file);
    };
    add(everywhere);
    if (auto const place = placed.find(path); place != placed.end()) {
      if (auto const spec = by_partition.find(place->second.spec_id); spec != by_partition.end()) {
        if (place->second.tuple.type() != tuple_type.at(spec->first))
          throw fail("partition tuples of spec " + std::to_string(spec->first) + " differ in type");
        if (auto const scope = spec->second.find(place->second.tuple); scope != spec->second.end())
          add(scope->second);
      }
    }
    std::sort(applicable.begin(), applicable.end());
    for (auto file : applicable)
      applies[file] = true;
    plan.by_data_file.emplace(std::string(path), std::move(applicable));
    ++data_index;
    if (pruning && compared == limits.max_comparisons) stop_pruning();
  }
  stop_pruning();

  // Deletes share a scope when they apply to the same data files by sequence number and
  // partition, whatever the bounds ruled out. In one list those are the deletes that follow the
  // same number of its data files. Every data file is in the list of `everywhere` and in at
  // most one partition's, in the same order, so the first n files of two lists are the same
  // files exactly when both end at the same file: (n, that file) names the set.
  std::map<std::pair<std::size_t, std::size_t>, uint32_t> scope_of_set;
  for (auto& [deletes, data_files] : domains) {
    std::sort(data_files.begin(), data_files.end());
    std::ptrdiff_t preceding = -1;
    uint32_t scope           = 0;
    for (auto const& scoped : *deletes) {
      auto const below =
        std::lower_bound(
          data_files.begin(), data_files.end(), std::pair{scoped.sequence, std::size_t{0}}) -
        data_files.begin();
      if (below != preceding) {
        auto const count = static_cast<std::size_t>(below);
        auto const last  = count == 0 ? std::size_t{0} : data_files[count - 1].second;
        scope            = scope_of_set
                  .emplace(std::pair{count, last}, static_cast<uint32_t>(scope_of_set.size() + 1))
                  .first->second;
      }
      preceding                = below;
      files[scoped.file].scope = scope;
    }
  }

  // A delete file that applies to nothing is neither charged nor opened.
  std::vector<uint32_t> renumbered(files.size(), 0);
  for (std::size_t file = 0; file < files.size(); ++file) {
    if (!applies[file]) continue;
    renumbered[file] = static_cast<uint32_t>(plan.files.size());
    plan.files.push_back(std::move(files[file]));
  }
  for (auto& [path, applicable] : plan.by_data_file)
    for (auto& file : applicable)
      file = renumbered[file];
  return plan;
}

bool names_data_file(std::string_view name,
                     std::string_view path,
                     std::unordered_set<std::string> const& exact_data_files)
{
  if (name == path) return true;
  std::string stripped_name, stripped_path;
  auto const first  = without_file_scheme(name, stripped_name);
  auto const second = without_file_scheme(path, stripped_path);
  if (first == second) return true;
  auto const longer  = first.size() >= second.size() ? first : second;
  auto const shorter = first.size() >= second.size() ? second : first;
  if (shorter.empty() || !longer.ends_with(shorter) ||
      longer[longer.size() - shorter.size() - 1] != '/')
    return false;
  // Two data files whose paths end in one another are not one file spelled two ways.
  return !exact_data_files.contains(std::string(first)) ||
         !exact_data_files.contains(std::string(second));
}

namespace {

/// The live data files of @p inventory whose path ends in "/" plus another's, and those others,
/// without a `file:` scheme.
std::unordered_set<std::string> data_files_ending_in_another(
  iceberg_delete_inventory const& inventory)
{
  auto const is_data = [](auto const& entry) { return entry.content == "DATA"; };
  std::unordered_set<std::string> exact;
  // A scan matches the name a delete gives to the files it reads by path suffix, so the path of
  // one data file also fits a data file whose path ends in "/" plus it. Paths end in one another
  // only when their last components are equal, which the sorted hashes find without keeping a
  // path; only the paths that share one are looked at.
  auto const last_component = [](std::string_view path) {
    auto const slash = path.find_last_of('/');
    return std::hash<std::string_view>{}(slash == std::string_view::npos ? path
                                                                         : path.substr(slash + 1));
  };
  std::string stripped;
  std::vector<std::size_t> names;
  for (auto const& entry : inventory.entries)
    if (is_data(entry))
      names.push_back(last_component(without_file_scheme(entry.file_path, stripped)));
  std::sort(names.begin(), names.end());
  std::unordered_set<std::size_t> shared;
  for (std::size_t i = 1; i < names.size(); ++i)
    if (names[i] == names[i - 1]) shared.insert(names[i]);
  if (!shared.empty()) {
    std::deque<std::string> owned;
    std::vector<std::string_view> paths;
    for (auto const& entry : inventory.entries) {
      if (!is_data(entry)) continue;
      auto path = without_file_scheme(entry.file_path, stripped);
      if (!shared.contains(last_component(path))) continue;
      if (path.data() != entry.file_path.data()) path = owned.emplace_back(std::move(stripped));
      paths.push_back(path);
    }
    // One pass from the last character hashes every ending of a path that follows a "/", and
    // the whole path last. A path ends in another only when one of those hashes is the other's
    // whole hash, so the paths are compared only then.
    auto const endings = [](std::string_view path, auto const& ending) {
      std::size_t hash = 1469598103934665603ULL;
      for (auto at = path.size(); at-- > 0;) {
        hash = (hash ^ static_cast<unsigned char>(path[at])) * 1099511628211ULL;
        if (at > 0 && path[at - 1] == '/') ending(at, hash);
      }
      return hash;
    };
    std::vector<std::size_t> whole;
    whole.reserve(paths.size());
    for (auto const path : paths)
      whole.push_back(endings(path, [](std::size_t, std::size_t) {}));
    std::sort(whole.begin(), whole.end());
    std::optional<std::unordered_set<std::string_view>> listed;
    for (auto const path : paths) {
      endings(path, [&](std::size_t start, std::size_t hash) {
        if (!std::binary_search(whole.begin(), whole.end(), hash)) return;
        if (!listed) listed.emplace(paths.begin(), paths.end());
        auto const ending = path.substr(start);
        if (!listed->contains(ending)) return;
        exact.emplace(path);
        exact.emplace(ending);
      });
    }
  }
  return exact;
}

/// The order of the position deletes of @p inventory against its data files, or nullopt when it
/// has none. Throws @ref position_order_error when a position delete or a data file has no data
/// sequence number, or when a data-file path, or the vectors of one Puffin file, are listed at
/// two and the answer depends on which.
std::optional<position_delete_order> order_position_deletes(
  iceberg_delete_inventory const& inventory)
{
  auto const fail = [](std::string const& what) {
    return position_order_error("[iceberg] position deletes: " + what);
  };
  // Without the number a file cannot be ordered, and a delete applied by path alone could remove
  // rows a newer file holds.
  auto const sequence_of = [&](iceberg_delete_inventory::entry const& entry) {
    if (entry.data_sequence_number < 0)
      throw fail("'" + entry.file_path +
                 "' has no data sequence number, so which data files a position delete applies "
                 "to is unknown");
    return entry.data_sequence_number;
  };
  auto const twice = [&](std::string const& path) {
    return fail("the inventory lists data file '" + path +
                "' at two data sequence numbers, so which position deletes apply to it is "
                "unknown");
  };
  auto const is_data = [](auto const& entry) { return entry.content == "DATA"; };

  std::optional<position_delete_order> order;
  auto oldest = std::numeric_limits<int64_t>::max();
  for (auto const& entry : inventory.entries) {
    if (entry.content != "POSITION_DELETES") continue;
    if (!order) order.emplace();
    auto const sequence = sequence_of(entry);
    oldest              = std::min(oldest, sequence);
    if (!duckdb::StringUtil::CIEquals(entry.file_format, "PUFFIN"))
      order->delete_files.push_back(sequence);
  }
  if (!order) return order;

  // Only a data file newer than the oldest delete can be newer than a delete that names it.
  for (auto const& entry : inventory.entries) {
    if (!is_data(entry) || sequence_of(entry) <= oldest) continue;
    auto const [listed, fresh] =
      order->newer_data_files.emplace(entry.file_path, entry.data_sequence_number);
    if (!fresh && listed->second != entry.data_sequence_number) throw twice(entry.file_path);
  }
  if (order->newer_data_files.empty()) return order;
  // The same path at an older number is a second entry of the file, which the delete reaches.
  // A vector takes the number the inventory gives its (manifest, Puffin file): one commit
  // writes a Puffin file, so the vectors it holds share one.
  std::map<std::pair<std::string_view, std::string>, int64_t> vectors;
  for (auto const& entry : inventory.entries) {
    if (is_data(entry)) {
      if (entry.data_sequence_number <= oldest && order->newer_data_files.contains(entry.file_path))
        throw twice(entry.file_path);
    } else if (entry.content == "POSITION_DELETES" &&
               duckdb::StringUtil::CIEquals(entry.file_format, "PUFFIN")) {
      auto const [listed, fresh] =
        vectors.emplace(std::pair{std::string_view(entry.manifest_path),
                                  sirius::io::strip_file_scheme(entry.file_path)},
                        entry.data_sequence_number);
      if (!fresh && listed->second != entry.data_sequence_number)
        throw fail("the deletion vectors at '" + entry.file_path + "' in manifest '" +
                   entry.manifest_path +
                   "' are listed at two data sequence numbers, so which data files they apply "
                   "to is unknown");
    }
  }
  return order;
}

/// Decides whether a position delete applies to the data file it names.
class delete_reach {
 public:
  explicit delete_reach(position_delete_order const& order) : _order(order) {}

  /// False when a delete at data sequence number @p sequence, stored under @p partition, does
  /// not apply to @p data_file: the name is no live data file, or the file is in another
  /// partition or newer than the delete. A name is a data file's when it equals the path the
  /// manifest writes, as the specification compares the two.
  [[nodiscard]] bool applies(std::string const& data_file,
                             int64_t sequence,
                             uint32_t partition) const
  {
    auto const file = _order.data_files.find(data_file);
    if (file == _order.data_files.end() || file->second != partition) return false;
    auto const newer = _order.newer_data_files.find(data_file);
    return newer == _order.newer_data_files.end() || newer->second <= sequence;
  }

 private:
  position_delete_order const& _order;
};

/// Numbers the partitions that hold a table's position deletes, from 1: one per spec and
/// partition tuple. A spec without partition fields has one partition.
class delete_partitions {
 public:
  /// The number of the partition a position delete of spec @p spec_id is stored under; a
  /// partition seen for the first time takes the next one.
  uint32_t of_delete(stored_at const& at, int32_t spec_id, std::string const& manifest)
  {
    auto const tuple = at.has_fields() ? promoted(at.tuple) : duckdb::Value();
    same_type(_types.emplace(spec_id, tuple.type()).first->second, tuple, spec_id, manifest);
    auto const [number, fresh] = _numbers[spec_id].emplace(compared(tuple), _count + 1);
    if (fresh) ++_count;
    return number->second;
  }

  /// Whether a data file of spec @p spec_id needs its tuple to be numbered: a delete of that
  /// spec is stored under a tuple with fields.
  [[nodiscard]] bool reads_tuples(int32_t spec_id) const
  {
    auto const type = _types.find(spec_id);
    return type != _types.end() && type->second.id() == duckdb::LogicalTypeId::STRUCT;
  }

  /// The number of the partition a data file of spec @p spec_id is stored in under @p stored,
  /// or 0 when no position delete is stored there.
  [[nodiscard]] uint32_t of_data_file(int32_t spec_id,
                                      duckdb::Value const& stored = duckdb::Value(),
                                      std::string const& manifest = {}) const
  {
    auto const numbers = _numbers.find(spec_id);
    if (numbers == _numbers.end()) return 0;
    auto const tuple = promoted(stored);
    same_type(_types.at(spec_id), tuple, spec_id, manifest);
    auto const number = numbers->second.find(compared(tuple));
    return number == numbers->second.end() ? 0 : number->second;
  }

 private:
  /// @p tuple as the specification compares it: a floating-point field by its bits, so that the
  /// two zeros differ, with every NaN as one.
  static duckdb::Value compared(duckdb::Value const& tuple)
  {
    return with_fields(tuple, [](duckdb::Value const& value) {
      if (!value.type().IsFloating()) return value;
      if (value.IsNull()) return duckdb::Value(duckdb::LogicalType::BIGINT);
      auto const number = value.GetValue<double>();
      return duckdb::Value::BIGINT(std::bit_cast<int64_t>(
        std::isnan(number) ? std::numeric_limits<double>::quiet_NaN() : number));
    });
  }

  /// Tuples of one spec are compared as values, which needs one type for all of them.
  static void same_type(duckdb::LogicalType const& first,
                        duckdb::Value const& tuple,
                        int32_t spec_id,
                        std::string const& manifest)
  {
    if (tuple.type() != first)
      throw position_order_error("[iceberg] position deletes: partition tuples of spec " +
                                 std::to_string(spec_id) + " differ in type, in manifest '" +
                                 manifest + "'");
  }

  std::map<int32_t, duckdb::value_map_t<uint32_t>> _numbers;
  std::map<int32_t, duckdb::LogicalType> _types;
  uint32_t _count = 0;
};

}  // namespace

iceberg_delete_discovery discover_from_manifests(duckdb::ClientContext& context,
                                                 std::string const& table_path,
                                                 iceberg_delete_inventory&& inventory)
{
  iceberg_delete_discovery result;
  result.equality_plan   = std::move(inventory.equality);
  std::size_t data_files = 0;

  // See iceberg_metadata_connection for why this is a connection, why it cannot observe a
  // different snapshot than the bind did, and why it mirrors settings instead of forcing them.
  iceberg_metadata_connection metadata_conn(context);

  // Values of iceberg_metadata()'s `content` column -- what KIND of file an entry describes.
  static constexpr auto kPositionDeletes = "POSITION_DELETES";
  static constexpr auto kEqualityDeletes = "EQUALITY_DELETES";
  static constexpr auto kContentDataFile = "DATA";
  static constexpr auto kFormatPuffin    = "PUFFIN";

  // iceberg_metadata() returns one PUFFIN row per deletion vector, but read_avro returns ALL of
  // a manifest's vectors at once — so a manifest must be expanded exactly once. Keyed on the
  // manifest rather than the row: N vectors in one manifest would otherwise yield N² entries,
  // and materialize_positional_deletes opens the Puffin file once per entry.
  std::unordered_set<std::string> expanded_manifests;

  // Every PUFFIN row iceberg_metadata() reported, as (manifest, vector path) -> COUNT. The two
  // queries read the same manifests by different routes; if the second one comes back without a
  // vector the first one saw, marking the manifest expanded discards that entry's deletes in
  // silence -- a fail-OPEN, and deleted rows come back. Checked after the loop because one
  // manifest is expanded once no matter how many of its rows the discovery query returns.
  //
  // Keyed on the MANIFEST too, not the vector path alone: one Puffin file can be referenced from
  // more than one manifest, and a path-only key would let a manifest that expanded correctly cover
  // for one that did not.
  //
  // COUNTED, not merely present: one Puffin can hold SEVERAL deletion vectors, distinguished by
  // content_offset and referenced_data_file but sharing a path. Membership alone lets 2-reported
  // vs 1-expanded pass -- both sides hold the same single pair -- and the second vector's deleted
  // rows come back. `iceberg_v3_dv_misbound` has exactly that shape.
  std::map<std::pair<std::string, std::string>, size_t> puffin_rows_from_metadata;
  std::map<std::pair<std::string, std::string>, size_t> expanded_vectors;

  result.position_order = order_position_deletes(inventory);
  // The scan matches the name a delete or an equality plan gives to its files by path suffix:
  // it is told which data files that cannot tell apart.
  if (result.position_order || result.equality_plan)
    result.exact_data_files = data_files_ending_in_another(inventory);
  // The (manifest, path) of each expanded vector, and the data sequence number the inventory
  // gives that pair: what orders a vector against the data file it names.
  std::vector<std::pair<std::string, std::string>> vector_keys;
  std::map<std::pair<std::string, std::string>, int64_t> vector_sequences;
  // Where the manifests store each expanded vector, and each Parquet position-delete file by
  // its (manifest, path); `file_keys` names those of `positional_delete_files`, in that order.
  std::vector<stored_at> vector_stores;
  std::map<std::pair<std::string, std::string>, stored_at> file_stores;
  std::vector<std::pair<std::string, std::string>> file_keys;
  std::unordered_set<std::string_view> vector_manifests;
  for (auto const& row : inventory.entries)
    if (row.content == kPositionDeletes &&
        duckdb::StringUtil::CIEquals(row.file_format, kFormatPuffin))
      vector_manifests.insert(row.manifest_path);
  // Every position-delete manifest, read before the entries are walked: those of one spec that
  // hold a vector or hold none in one query. One the manifest list names no spec for is read
  // alone.
  std::unordered_map<std::string_view, manifest_deletes> delete_manifests;
  {
    std::map<std::pair<bool, int64_t>, std::vector<std::string_view>> by_spec;
    int64_t unlisted = std::numeric_limits<int32_t>::min();
    for (auto const& row : inventory.entries) {
      if (row.content != kPositionDeletes || delete_manifests.contains(row.manifest_path)) continue;
      delete_manifests[row.manifest_path];
      auto const spec = inventory.manifest_specs.find(row.manifest_path);
      by_spec[{vector_manifests.contains(row.manifest_path),
               spec == inventory.manifest_specs.end() ? --unlisted : spec->second}]
        .push_back(row.manifest_path);
    }
    for (auto const& [group, manifests] : by_spec) {
      if (auto counters = iceberg_counters(context))
        counters->iceberg_dv_manifest_reads += manifests.size();
      read_deletion_vectors_from_manifests(
        context, metadata_conn, manifests, group.first, delete_manifests);
    }
  }

  for (auto& row : inventory.entries) {
    auto const& content = row.content;
    auto& filepath      = row.file_path;

    if (content == kPositionDeletes) {
      auto const& file_format = row.file_format;
      // iceberg_metadata() omits the V3 fields and where an entry is stored, so re-read the
      // manifest via read_avro.
      auto const& manifest_path = row.manifest_path;
      auto const key            = std::pair{manifest_path, sirius::io::strip_file_scheme(filepath)};
      if (expanded_manifests.insert(manifest_path).second) {
        auto& [entries, stores] = delete_manifests.at(manifest_path);
        for (std::size_t entry = 0; entry < entries.size(); ++entry) {
          auto& dv       = entries[entry];
          auto entry_key = std::pair{manifest_path, sirius::io::strip_file_scheme(dv.file_path)};
          if (dv.is_deletion_vector()) {
            vector_keys.push_back(std::move(entry_key));
            ++expanded_vectors[vector_keys.back()];
            result.deletion_vector_entries.push_back(std::move(dv));
            vector_stores.push_back(std::move(stores[entry]));
          } else {
            file_stores.emplace(std::move(entry_key), std::move(stores[entry]));
          }
        }
      }
      // Writers disagree on the case: DuckDB records "puffin".
      if (duckdb::StringUtil::CIEquals(file_format, kFormatPuffin)) {
        ++puffin_rows_from_metadata[key];
        vector_sequences.emplace(key, row.data_sequence_number);
      } else {
        file_keys.push_back(key);
        result.positional_delete_files.push_back(std::move(filepath));
      }
    } else if (content == kEqualityDeletes) {
      IcebergDeleteFileEntry entry;
      entry.file_path = std::move(filepath);
      entry.content   = 2;
      result.equality_delete_entries.push_back(std::move(entry));
    } else if (content == kContentDataFile) {
      ++data_files;
    } else {
      // Unknown content could omit data-file sequence numbers or a new delete class.
      // Decline rather than risk applying or skipping deletes incorrectly.
      throw std::runtime_error(
        "[iceberg] iceberg_metadata() returned an unrecognized content kind '" + content +
        "' for '" + filepath +
        "'; this scan path knows only POSITION_DELETES, EQUALITY_DELETES and DATA, "
        "and guessing which one it resembles would risk applying or skipping deletes wrongly");
    }
  }

  // Hold the inventory and expansion to EXACT agreement, per (manifest, vector path). At the end
  // both directions are a reader disagreement: under-delivery drops a live vector's deletes, and
  // over-delivery APPLIES deletes the discovery pass never reported as live.
  auto const reconcile =
    [&](std::pair<std::string, std::string> const& key, size_t reported, size_t expanded) {
      if (reported == expanded) { return; }
      throw std::runtime_error(
        "[iceberg] The two metadata passes disagree about the deletion vector(s) at '" +
        key.second + "' in manifest '" + key.first + "' for table '" + table_path +
        "': iceberg_metadata() "
        "reports " +
        std::to_string(reported) + " live, re-reading the manifest returned " +
        std::to_string(expanded) +
        ". A Puffin may hold several vectors at one path, so this is a count and not a presence "
        "check; proceeding would " +
        (reported > expanded ? std::string("drop deleted rows back into the result")
                             : std::string("apply deletes that were never reported as live")));
    };
  for (auto const& [key, reported] : puffin_rows_from_metadata) {
    auto const it = expanded_vectors.find(key);
    reconcile(key, reported, it == expanded_vectors.end() ? 0 : it->second);
  }
  for (auto const& [key, expanded] : expanded_vectors) {
    if (puffin_rows_from_metadata.count(key) == 0) { reconcile(key, 0, expanded); }
  }

  if (result.position_order) {
    auto& order     = *result.position_order;
    auto const fail = [](std::string const& what) {
      return position_order_error("[iceberg] position deletes: " + what);
    };
    // A delete applies within its partition: the spec its manifest is written under, which the
    // manifest list names, and the tuple the manifest stores it under.
    auto const spec_of = [&](std::string const& manifest) {
      auto const listed = inventory.manifest_specs.find(manifest);
      if (listed == inventory.manifest_specs.end())
        throw fail("the manifest list names no partition spec for manifest '" + manifest + "'");
      return listed->second;
    };
    delete_partitions partitions;
    std::vector<uint32_t> vector_partitions;
    for (std::size_t i = 0; i < vector_keys.size(); ++i)
      vector_partitions.push_back(partitions.of_delete(
        vector_stores[i], spec_of(vector_keys[i].first), vector_keys[i].first));
    for (auto const& key : file_keys) {
      auto const stored = file_stores.find(key);
      if (stored == file_stores.end())
        throw fail("manifest '" + key.first + "' does not list '" + key.second +
                   "' as live, which the inventory lists there");
      order.delete_partitions.push_back(
        partitions.of_delete(stored->second, spec_of(key.first), key.first));
    }

    // Every live data file with its partition. Under a spec without partition fields the spec
    // is the partition. A data manifest is read for its tuples only when a delete is stored
    // under a tuple of its spec. Such a manifest must list the live data files the inventory
    // lists there and no other: one that is missed would read as a file of another partition
    // and keep the rows a delete removes.
    struct tuple_read {
      std::string_view manifest;
      std::size_t file;
      bool read = false;
    };
    std::deque<std::string> stripped;
    std::unordered_map<std::string_view, tuple_read> listed;
    std::map<std::string_view, int32_t> manifests;
    // The partition of each data entry, in inventory order. The entries of a manifest follow
    // one another, so its spec is looked up once.
    std::vector<uint32_t> numbers;
    numbers.reserve(data_files);
    std::string_view listing;
    int32_t listing_spec = 0;
    bool reads_tuples    = false;
    uint32_t spec_alone  = 0;
    for (auto const& row : inventory.entries) {
      if (row.content != kContentDataFile) continue;
      if (row.manifest_path != listing) {
        listing      = row.manifest_path;
        listing_spec = spec_of(row.manifest_path);
        reads_tuples = partitions.reads_tuples(listing_spec);
        spec_alone   = reads_tuples ? 0 : partitions.of_data_file(listing_spec);
      }
      numbers.push_back(spec_alone);
      if (!reads_tuples) continue;
      std::string without;
      auto path = without_file_scheme(row.file_path, without);
      if (path.data() != row.file_path.data()) path = stripped.emplace_back(std::move(without));
      if (!listed.emplace(path, tuple_read{row.manifest_path, numbers.size() - 1}).second)
        throw fail("the inventory lists data file '" + row.file_path +
                   "' twice, so which entry a delete stored under a partition applies to is "
                   "unknown");
      manifests.emplace(row.manifest_path, listing_spec);
    }
    // The data manifests of one spec are read in one query.
    std::map<int32_t, std::vector<std::string_view>> by_spec;
    for (auto const& [manifest, spec] : manifests)
      by_spec[spec].push_back(manifest);
    for (auto const& [spec, names] : by_spec) {
      if (auto counters = iceberg_counters(context))
        counters->iceberg_dv_manifest_reads += names.size();
      auto const error = read_manifests(
        context,
        metadata_conn,
        names,
        {"data_file.file_path", "data_file.\"partition\""},
        "status <> 2",
        [&](duckdb::DataChunk& chunk, duckdb::idx_t i, std::size_t manifest) {
          auto const name = std::string(names[manifest]);
          auto const file = chunk.GetValue(1, i).ToString();
          std::string without;
          auto const found = listed.find(without_file_scheme(file, without));
          if (found == listed.end() || found->second.manifest != names[manifest])
            throw fail("manifest '" + name + "' lists '" + file +
                       "' as live, which the inventory does not list there");
          numbers[found->second.file] = partitions.of_data_file(spec, chunk.GetValue(2, i), name);
          found->second.read          = true;
        },
        // A file is marked and not taken off the list: read again, it is found again.
        [] {});
      if (!error.empty())
        throw fail("the data manifests of spec " + std::to_string(spec) +
                   " could not be read for their partitions: " + error);
    }
    for (auto const& [path, file] : listed)
      if (!file.read)
        throw fail("the inventory lists '" + std::string(path) + "' in manifest '" +
                   std::string(file.manifest) + "', which does not list it as live");
    listed.clear();
    // Nothing views the paths any longer, so the order takes them from the inventory.
    std::size_t file = 0;
    for (auto& row : inventory.entries) {
      if (row.content != kContentDataFile) continue;
      auto const [kept, fresh] = order.data_files.emplace(std::move(row.file_path), numbers[file]);
      if (!fresh && kept->second != numbers[file])
        throw fail("data file '" + kept->first +
                   "' is listed in two partitions, so which position deletes apply to it is "
                   "unknown");
      ++file;
    }

    // A deletion vector applies as any position delete does: to the live data file it names
    // when that file is not newer than it and is in its partition.
    delete_reach reach(order);
    auto& vectors    = result.deletion_vector_entries;
    std::size_t kept = 0;
    for (std::size_t i = 0; i < vectors.size(); ++i) {
      if (!reach.applies(vectors[i].referenced_data_file,
                         vector_sequences.at(vector_keys[i]),
                         vector_partitions[i]))
        continue;
      if (kept != i) vectors[kept] = std::move(vectors[i]);
      ++kept;
    }
    vectors.resize(kept);
  }
  // Only the load of Parquet position-delete files reads the order after this.
  if (result.positional_delete_files.empty()) result.position_order.reset();

  SIRIUS_LOG_INFO(
    "[iceberg] '{}': {} positional-delete, {} equality-delete, "
    "{} deletion-vector, {} data file(s).",
    table_path,
    result.positional_delete_files.size(),
    result.equality_delete_entries.size(),
    result.deletion_vector_entries.size(),
    data_files);

  // The gate plans equality deletes before lowering. Entries without a plan mean a caller
  // skipped it, and loading them unplanned would apply them to every data file.
  if (!result.equality_delete_entries.empty() && !result.equality_plan) {
    throw std::runtime_error("[iceberg] '" + table_path + "' has " +
                             std::to_string(result.equality_delete_entries.size()) +
                             " live equality-delete entr(ies) but no equality plan reached "
                             "lowering; the plan gate must plan them or decline the scan");
  }

  return result;
}

std::vector<int64_t>& position_delete_run_builder::positions_of(uint64_t row_group,
                                                                std::string data_file)
{
  bool const same_group = !runs.empty() && runs.back().row_group == row_group;
  if (same_group && runs.back().data_file == data_file) return runs.back().positions;
  if (!same_group) current_.clear();
  auto const [entry, added] = current_.try_emplace(data_file, runs.size());
  if (added) runs.push_back({row_group, std::move(data_file), {}});
  return runs[entry->second].positions;
}

void append_position_delete_runs(
  std::vector<position_delete_run> runs,
  std::unordered_map<std::string, std::vector<int64_t>>& positions_by_data_file)
{
  // One worker decodes a whole row group, so a stable sort keeps the runs of a row group in the
  // order that worker read them.
  std::stable_sort(runs.begin(), runs.end(), [](auto const& left, auto const& right) {
    return left.row_group < right.row_group;
  });
  struct incoming_positions {
    size_t total   = 0;
    size_t max_run = 0;
  };
  std::unordered_map<std::string_view, incoming_positions> incoming;
  for (auto const& run : runs) {
    auto& stats = incoming[run.data_file];
    stats.total += run.positions.size();
    stats.max_run = std::max(stats.max_run, run.positions.size());
  }
  for (auto const& [data_file, stats] : incoming) {
    auto& dest = positions_by_data_file[std::string(data_file)];
    // A single run supplying an empty destination moves its buffer below without a second copy.
    if (dest.empty() && stats.max_run == stats.total) continue;
    // For small appends, retain vector's amortized growth across delete files.
    if (stats.total > dest.size()) dest.reserve(dest.size() + stats.total);
  }
  for (auto& run : runs) {
    if (run.positions.empty()) continue;
    auto& dest = positions_by_data_file.at(run.data_file);
    if (dest.empty() && run.positions.size() == incoming.at(run.data_file).total) {
      dest = std::move(run.positions);
      continue;
    }
    dest.insert(dest.end(), run.positions.begin(), run.positions.end());
    std::vector<int64_t>().swap(run.positions);
  }
}

bool sort_delete_positions_if_unordered(std::vector<int64_t>& positions)
{
  if (std::is_sorted(positions.begin(), positions.end())) return false;
  std::sort(positions.begin(), positions.end());
  return true;
}

namespace {

/// Decodes one positional-delete file into runs, for the data files @p applies_to accepts;
/// every data file when it is empty. Schema must be { file_path VARCHAR, pos BIGINT }.
/// @p check_stop throws to abandon the read.
std::vector<position_delete_run> read_positional_delete_file(
  duckdb::ClientContext& context,
  std::string const& delete_file_path,
  std::function<bool(std::string const&)> const& applies_to,
  std::function<void()> const& check_stop)
{
  std::deque<position_delete_run_builder> partials;
  read_parquet_delete_batches(
    context,
    duckdb::OpenFileInfo(delete_file_path),
    {.check_stop = check_stop},
    [](auto const& columns, uint64_t) {
      std::vector<uint64_t> projection;
      for (auto const& required : {std::string("file_path"), std::string("pos")}) {
        std::optional<uint64_t> found;
        for (uint64_t i = 0; i < columns.size(); ++i) {
          if (duckdb::StringUtil::CIEquals(columns[i].name, required)) {
            if (found) throw std::runtime_error("[iceberg] Ambiguous position-delete column");
            found = i;
          }
        }
        auto type = required == "pos" ? duckdb::LogicalType::BIGINT : duckdb::LogicalType::VARCHAR;
        if (!found || columns[*found].type != type)
          throw std::runtime_error(
            "[iceberg] Position deletes require file_path VARCHAR and pos BIGINT");
        projection.push_back(*found);
      }
      return projection;
    },
    [&] {
      auto& worker = partials.emplace_back();
      return [&worker](duckdb::DataChunk& chunk, uint64_t row_group) {
        duckdb::UnifiedVectorFormat paths;
        duckdb::UnifiedVectorFormat offsets;
        chunk.data[0].ToUnifiedFormat(paths);
        chunk.data[1].ToUnifiedFormat(offsets);
        auto const* path_data = duckdb::UnifiedVectorFormat::GetData<duckdb::string_t>(paths);
        auto const* pos_data  = duckdb::UnifiedVectorFormat::GetData<int64_t>(offsets);
        std::vector<int64_t>* target = nullptr;
        duckdb::string_t target_key;
        for (duckdb::idx_t i = 0; i < chunk.size(); ++i) {
          auto const path_idx = paths.sel->get_index(i);
          auto const pos_idx  = offsets.sel->get_index(i);
          if (!paths.validity.RowIsValid(path_idx) || !offsets.validity.RowIsValid(pos_idx))
            throw std::runtime_error("[iceberg] Invalid null position delete");
          auto const& key = path_data[path_idx];
          if (target == nullptr || !(key == target_key)) {
            target     = &worker.positions_of(row_group, key.GetString());
            target_key = key;
          }
          // Preserve signed legacy positions; visibility filtering excludes out-of-range values.
          target->push_back(pos_data[pos_idx]);
        }
      };
    });
  std::vector<position_delete_run> runs;
  for (auto& partial : partials) {
    for (auto& run : partial.runs) {
      if (!applies_to || applies_to(run.data_file)) runs.push_back(std::move(run));
    }
  }
  return runs;
}

struct concurrent_index_errors {
  std::exception_ptr file_error;
  std::exception_ptr executor_error;
};

/// Calls @p work(i, check_stop) for every i in [0, count) on the caller and DuckDB's scheduler
/// threads, returning the lowest-index file failure and any executor failure separately.
/// @p check_stop throws once a lower index has failed, so work that calls it ends early.
concurrent_index_errors for_each_index_concurrently(
  duckdb::ClientContext& context,
  std::size_t count,
  std::function<void(std::size_t, std::function<void()> const&)> const& work)
{
  std::vector<std::exception_ptr> errors(count);
  std::atomic<std::size_t> lowest_failed{count};
  auto run = [&](std::size_t index) {
    try {
      // Only the indexes after a failure stop: an earlier one may yet fail and be the one to
      // report.
      std::function<void()> const check_stop = [&lowest_failed, index] {
        if (lowest_failed.load(std::memory_order_acquire) < index)
          throw std::runtime_error(
            "[iceberg] Stopped after an earlier position-delete file failed");
      };
      check_stop();
      work(index, check_stop);
    } catch (...) {
      errors[index] = std::current_exception();
      auto lowest   = lowest_failed.load(std::memory_order_relaxed);
      while (index < lowest &&
             !lowest_failed.compare_exchange_weak(
               lowest, index, std::memory_order_release, std::memory_order_relaxed)) {}
    }
  };
  concurrent_index_errors result;
  if (count == 1) {
    run(0);
  } else if (count > 1) {
    duckdb::TaskExecutor executor(context);
    try {
      duckdb::vector<duckdb::unique_ptr<duckdb::BaseExecutorTask>> tasks;
      for (std::size_t index = 0; index < count; ++index)
        tasks.push_back(
          duckdb::make_uniq<delete_scan_task>(executor, [&run, index] { run(index); }));
      executor.ScheduleTasks(std::move(tasks));
      executor.WorkOnTasks();
    } catch (...) {
      result.executor_error = std::current_exception();
      executor.CancelAndDrain();
    }
  }
  for (auto const& error : errors) {
    if (error) {
      result.file_error = error;
      break;
    }
  }
  return result;
}

/// How many position-delete files may open concurrently under DuckDB's shared open-file budget.
std::size_t open_file_allowance(duckdb::ClientContext& context)
{
  duckdb::idx_t limit = 0;
  duckdb::Value setting;
  if (context.TryGetCurrentSetting("debug_file_descriptor_limit", setting) && !setting.IsNull())
    limit = setting.GetValue<duckdb::idx_t>();
  if (limit == 0) {
    auto const system_limit = duckdb::FileSystem::GetFileDescriptorLimit();
    if (!system_limit.IsValid()) return kPositionDeleteFilesReadAtOnce;
    limit = system_limit.GetIndex();
  }
  auto const budget = duckdb::FileSystem::GetFileDescriptorShare(limit);
  auto const in_use = duckdb::ReadAheadOpenFile::Count();
  return in_use < budget ? static_cast<std::size_t>(budget - in_use) : 1;
}

/// True when @p error is an I/O failure caused by process or system file-descriptor exhaustion.
bool is_descriptor_exhausted(std::exception_ptr const& error)
{
  try {
    if (error) std::rethrow_exception(error);
  } catch (duckdb::Exception const& ex) {
    duckdb::ErrorData data(ex);
    if (data.Type() != duckdb::ExceptionType::IO) return false;
    auto const& extra = data.ExtraInfo();
    auto const it     = extra.find("errno");
    if (it == extra.end()) return false;
    return it->second == std::to_string(EMFILE) || it->second == std::to_string(ENFILE);
  } catch (...) {
  }
  return false;
}

/// Top-level leaf columns of a parquet file by Iceberg field ID. Nested keys are declined by the
/// gate, so nested leaves are skipped.
std::unordered_map<int32_t, std::string> top_level_leaves_by_field_id(
  cudf::io::parquet::FileMetaData const& file_meta)
{
  std::unordered_map<int32_t, std::string> result;
  std::unordered_set<int32_t> repeated;
  if (file_meta.schema.empty()) return result;
  std::size_t next = 1;
  for (int32_t child = 0; child < file_meta.schema[0].num_children; ++child) {
    if (next >= file_meta.schema.size())
      throw std::runtime_error("[iceberg] equality-delete file has a truncated parquet schema");
    auto const& element = file_meta.schema[next];
    if (element.num_children == 0 && element.field_id.has_value() &&
        !result.emplace(element.field_id.value(), element.name).second)
      repeated.insert(element.field_id.value());
    // Skip this element's whole subtree.
    std::size_t pending = 1;
    while (pending > 0) {
      if (next >= file_meta.schema.size())
        throw std::runtime_error("[iceberg] equality-delete file has a truncated parquet schema");
      pending += static_cast<std::size_t>(std::max(file_meta.schema[next].num_children, 0));
      --pending;
      ++next;
    }
  }
  for (auto id : repeated)
    result.erase(id);
  return result;
}

/// Reads the key columns of one equality-delete file onto the device, in @p key_field_ids order
/// and normalized to the bound key types. No other column is read.
std::unique_ptr<cudf::table> read_equality_delete_file(
  iceberg_equality_delete_file const& file,
  std::shared_ptr<cucascade::io::ioctx> const& ioctx,
  std::vector<int32_t> const& key_field_ids,
  iceberg_equality_plan const& plan,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const& delete_file_path = file.file_path;
  // Check the file against the manifest values charged during planning before decoding keys.
  std::vector<std::unique_ptr<cudf::io::datasource>> sources;
  sources.push_back(sirius::io::open_datasource(ioctx, delete_file_path));
  if (file.file_size_in_bytes < 0 ||
      sources.front()->size() != static_cast<uint64_t>(file.file_size_in_bytes))
    throw std::runtime_error("[iceberg] equality-delete file '" + delete_file_path +
                             "' size differs from its manifest entry");
  auto footers = cudf::io::read_parquet_footers(sources);
  if (footers.size() != 1)
    throw std::runtime_error("[iceberg] Failed to read equality-delete footer: " +
                             delete_file_path);
  auto rows_remaining = file.record_count;
  for (auto const& group : footers.front().row_groups) {
    if (group.num_rows < 0 || group.num_rows > rows_remaining)
      throw std::runtime_error("[iceberg] equality-delete file '" + delete_file_path +
                               "' row count differs from its manifest entry");
    rows_remaining -= group.num_rows;
  }
  if (rows_remaining != 0 || footers.front().num_rows != file.record_count)
    throw std::runtime_error("[iceberg] equality-delete file '" + delete_file_path +
                             "' row count differs from its manifest entry");
  auto const leaves = top_level_leaves_by_field_id(footers[0]);

  // Keys are found by field ID, never by name: a renamed key keeps its ID and changes its name.
  std::vector<std::string> names;
  names.reserve(key_field_ids.size());
  for (auto id : key_field_ids) {
    auto const leaf = leaves.find(id);
    if (leaf == leaves.end())
      throw std::runtime_error("[iceberg] equality-delete file '" + delete_file_path +
                               "' has no top-level column with field id " + std::to_string(id) +
                               ", which its manifest entry lists in equality_ids");
    names.push_back(leaf->second);
  }
  if (std::set<std::string>(names.begin(), names.end()).size() != names.size())
    throw std::runtime_error("[iceberg] equality-delete file '" + delete_file_path +
                             "' maps two key field ids to one column name");

  auto opts   = cudf::io::parquet_reader_options::builder().column_names(names).build();
  auto result = cudf::io::read_parquet(std::move(sources), std::move(footers), opts, stream, mr);
  if (!result.tbl || result.metadata.schema_info.size() != names.size() ||
      static_cast<std::size_t>(result.tbl->num_columns()) != names.size())
    throw std::runtime_error("[iceberg] Failed to read equality-delete file: " + delete_file_path);

  // Placed by returned name rather than trusting the reader to keep the requested order.
  auto columns = result.tbl->release();
  std::vector<std::unique_ptr<cudf::column>> keys(names.size());
  for (std::size_t k = 0; k < names.size(); ++k) {
    std::size_t found = names.size();
    for (std::size_t c = 0; c < names.size(); ++c)
      if (result.metadata.schema_info[c].name == names[k]) found = c;
    if (found == names.size() || !columns[found])
      throw std::runtime_error("[iceberg] equality-delete file '" + delete_file_path +
                               "' did not return key column '" + names[k] + "'");
    auto const& bound = plan.keys.at(key_field_ids[k]).type;
    auto const want   = equality_key_cudf_type(bound);
    auto const have   = columns[found]->type();
    if (want && have == *want) {
      keys[k] = std::move(columns[found]);
    } else if (want && have.id() == cudf::type_id::INT32 && want->id() == cudf::type_id::INT64) {
      // The one promotion Iceberg allows for an integer key: the delete file predates it.
      keys[k] = cudf::cast(columns[found]->view(), *want, stream, mr);
    } else {
      throw std::runtime_error("[iceberg] equality-delete file '" + delete_file_path +
                               "' stores key field id " + std::to_string(key_field_ids[k]) +
                               " as cuDF type " + std::to_string(static_cast<int>(have.id())) +
                               ", which cannot be compared with the bound " + bound.ToString() +
                               " column");
    }
  }
  stream.sync();
  auto table = std::make_unique<cudf::table>(std::move(keys));
  SIRIUS_LOG_INFO("[iceberg] read equality-delete: path={} rows={} key_cols={}",
                  delete_file_path,
                  table->num_rows(),
                  table->num_columns());
  return table;
}

/// Merges V2 positional deletes and V3 deletion vectors into one per-data-file map. Returns the
/// number of data files whose positions it had to sort.
std::size_t materialize_positional_deletes(
  duckdb::ClientContext& context,
  iceberg_delete_discovery const& files,
  std::unordered_map<std::string, std::vector<int64_t>>& out_map)
{
  if (!files.positional_delete_files.empty()) {
    SIRIUS_LOG_INFO("[iceberg] Loading {} positional-delete file(s).",
                    files.positional_delete_files.size());
    // A remote read mostly waits on storage, so a window of files is read at once. Each window
    // is appended in list order, which builds the map a one-by-one read builds and holds at most
    // a window of decoded files beside it.
    auto const& paths = files.positional_delete_files;
    // A delete file's positions are kept for the data files it applies to.
    std::optional<delete_reach> reach;
    if (files.position_order) reach.emplace(*files.position_order);
    auto const threads =
      static_cast<std::size_t>(duckdb::TaskScheduler::GetScheduler(context).NumberOfThreads());
    bool serial_only = false;
    for (std::size_t begin = 0; begin < paths.size();) {
      auto const allowed = serial_only ? std::size_t{1} : open_file_allowance(context);
      auto const width =
        std::clamp<std::size_t>(std::min(threads, allowed), 1, kPositionDeleteFilesReadAtOnce);
      auto const window = std::min(width, paths.size() - begin);
      std::vector<std::vector<position_delete_run>> decoded(window);
      std::vector<uint8_t> counted(window, 0);
      std::vector<uint8_t> done(window, 0);
      auto read_one = [&](std::size_t index, std::function<void()> const& check_stop) {
        auto const file = begin + index;
        if (!counted[index]) {
          if (auto counters = iceberg_counters(context)) ++counters->iceberg_delete_payload_loads;
          counted[index] = 1;
        }
        SIRIUS_LOG_DEBUG("[iceberg] Reading positional-delete file: {}", paths[file]);
        std::function<bool(std::string const&)> applies_to;
        if (reach) {
          auto const& order = *files.position_order;
          applies_to        = [&reach,
                        partition = order.delete_partitions.at(file),
                        sequence  = order.delete_files.at(file)](std::string const& data_file) {
            return reach->applies(data_file, sequence, partition);
          };
        }
        duckdb::ReadAheadOpenFile open_file;
        decoded[index] = read_positional_delete_file(context, paths[file], applies_to, check_stop);
        done[index]    = 1;
      };
      auto const failed = for_each_index_concurrently(context, window, read_one);
      if (failed.file_error || failed.executor_error) {
        if (window > 1 && is_descriptor_exhausted(failed.file_error)) {
          SIRIUS_LOG_INFO(
            "[iceberg] File descriptors exhausted while reading position-delete "
            "files concurrently; retrying serially.");
          serial_only = true;
          for (std::size_t index = 0; index < window; ++index)
            if (!done[index]) read_one(index, {});
          if (failed.executor_error) std::rethrow_exception(failed.executor_error);
        } else {
          std::rethrow_exception(failed.file_error ? failed.file_error : failed.executor_error);
        }
      }
      for (auto& runs : decoded)
        append_position_delete_runs(std::move(runs), out_map);
      begin += window;
    }
  }

  // Per spec, deletion vectors supersede positional deletes for the same data file.
  if (!files.deletion_vector_entries.empty()) {
    SIRIUS_LOG_INFO("[iceberg] Loading {} deletion vector(s).",
                    files.deletion_vector_entries.size());

    // Charge the WHOLE statement's deletion-vector payload before opening the first Puffin. The
    // per-vector ceiling admits each of N vectors on its own, but all N are retained together
    // until execution ends, so N admissible vectors still add up to an inadmissible total. Summed
    // over live ENTRIES, not Puffin paths -- one Puffin may hold several vectors -- and the
    // addition is overflow-checked because every term comes from a manifest.
    int64_t total_positions = 0;
    for (auto const& dv_entry : files.deletion_vector_entries) {
      if (dv_entry.record_count < 0 ||
          dv_entry.record_count > kMaxDeletionVectorPositionsPerStatement - total_positions) {
        throw std::runtime_error(
          "[iceberg] The live deletion vectors of this scan declare more than the " +
          std::to_string(kMaxDeletionVectorPositionsPerStatement) +
          " deleted positions this reader will retain while planning (reached at '" +
          dv_entry.file_path +
          "'); the scan declines rather than sizing a plan-time allocation "
          "from what the table wrote");
      }
      total_positions += dv_entry.record_count;
    }
    // Which data files a DV has already claimed. Superseding a POSITIONAL entry in out_map is the
    // spec'd behaviour above; a second DV claiming the same data file is not, and assigning it
    // would make the result depend on manifest order, which carries no precedence meaning.
    std::unordered_set<std::string> claimed_by_dv;

    for (auto const& dv_entry : files.deletion_vector_entries) {
      SIRIUS_LOG_DEBUG("[iceberg] Reading deletion vector for data file '{}' from '{}'",
                       dv_entry.referenced_data_file,
                       dv_entry.file_path);
      if (!claimed_by_dv.insert(dv_entry.referenced_data_file).second) {
        throw std::runtime_error(
          "[iceberg] Two live deletion vectors both claim data file '" +
          dv_entry.referenced_data_file + "' (the second is in '" + dv_entry.file_path +
          "'); which one applies would depend on manifest order, which Iceberg does not define");
      }

      auto counters = iceberg_counters(context);
      if (counters) ++counters->iceberg_delete_payload_loads;
      if (counters && counters->track_units && counters->iceberg_dv_phase_for_testing)
        counters->iceberg_dv_phase_for_testing(dv_entry.file_path, true);
      auto positions =
        read_deletion_vector({.puffin_path           = dv_entry.file_path,
                              .content_offset        = dv_entry.content_offset,
                              .content_size_in_bytes = dv_entry.content_size_in_bytes,
                              .referenced_data_file  = dv_entry.referenced_data_file,
                              .record_count          = dv_entry.record_count});
      if (counters && counters->track_units && counters->iceberg_dv_phase_for_testing)
        counters->iceberg_dv_phase_for_testing(dv_entry.file_path, false);

      // The footer check above ties the blob to this entry; this ties the decoded bitmap to the
      // count both of them declare, which is the one thing the footer cannot vouch for.
      if (dv_entry.record_count >= 0 &&
          dv_entry.record_count != static_cast<int64_t>(positions.size())) {
        throw std::runtime_error(
          "[iceberg] Deletion vector for data file '" + dv_entry.referenced_data_file + "' in '" +
          dv_entry.file_path + "' decoded " + std::to_string(positions.size()) +
          " positions, but its manifest entry records " + std::to_string(dv_entry.record_count) +
          "; the blob at offset " + std::to_string(dv_entry.content_offset) +
          " is not the one this entry describes");
      }

      out_map[dv_entry.referenced_data_file] = std::move(positions);
    }
  }

  // A position-delete file stores its rows in order and the load keeps that order, so only a
  // data file with several delete files, or a file that breaks the rule, is still sorted here.
  size_t sorted = 0;
  for (auto& [path, positions] : out_map)
    sorted += sort_delete_positions_if_unordered(positions);
  if (sorted) SIRIUS_LOG_INFO("[iceberg] Sorted the delete positions of {} data file(s).", sorted);

  if (!out_map.empty()) {
    SIRIUS_LOG_INFO("[iceberg] Loaded positional deletes for {} data file(s).", out_map.size());
  }
  return sorted;
}

/// Indexes a group's distinct @p keys for the probe.
EqualityDeleteGroup index_equality_group(std::vector<int32_t> key_field_ids,
                                         std::vector<std::size_t> key_primary_indices,
                                         std::unique_ptr<cudf::table> keys,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr)
{
  // A NULL delete key matches a NULL data value -- `col IS NULL`, the opposite of a SQL join.
  auto hash_join = std::make_unique<cudf::distinct_hash_join>(
    keys->view(), cudf::null_equality::EQUAL, 0.5, stream, mr);
  stream.sync();

  EqualityDeleteGroup group;
  group.delete_table        = std::move(keys);
  group.key_field_ids       = std::move(key_field_ids);
  group.key_primary_indices = std::move(key_primary_indices);
  group.hash_join           = std::move(hash_join);
  return group;
}

/// Builds the delete groups the scan probes, once on each device of @p resources, and records
/// which of them each data file needs. The first device reads and decodes the delete files; the
/// others index a copy of its keys.
/// A group is the delete files that share their keys and their scope, so memory grows with the
/// delete rows, not with the number of distinct applicability sets, and key bounds only take
/// groups off a data file's list.
void materialize_equality_deletes(duckdb::ClientContext& context,
                                  iceberg_equality_plan const& plan,
                                  std::shared_ptr<cucascade::io::ioctx> const& ioctx,
                                  std::span<equality_build_resources const> resources,
                                  IcebergDeleteData& data)
{
  auto grouping           = group_equality_deletes(plan);
  auto const& group_files = grouping.files;

  SIRIUS_LOG_INFO("[iceberg] Loading equality deletes: {} file(s) in {} group(s).",
                  plan.files.size(),
                  group_files.size());
  // A scan's batches land on every device of @p resources, and each probes tables in its own
  // device's memory: whether another device's can be reached depends on the hardware.
  // Deletes that apply to no data file leave no group, and no replica to hold one.
  if (group_files.empty()) resources = {};
  data.equality_replicas.reserve(resources.size());
  for (auto const& target : resources) {
    data.equality_replicas.push_back({target.device, {}});
    data.equality_replicas.back().groups.resize(group_files.size());
  }
  for (uint32_t group_index = 0; group_index < group_files.size(); ++group_index) {
    // Canonical key order, as the grouping compared it.
    auto ids = plan.files[group_files[group_index].front()].equality_ids;
    std::sort(ids.begin(), ids.end());
    std::vector<std::size_t> primary;
    primary.reserve(ids.size());
    for (auto id : ids)
      primary.push_back(plan.keys.at(id).primary_index);
    auto const& origin = resources.front();
    rmm::cuda_set_device_raii origin_guard{origin.device};
    {
      std::vector<std::unique_ptr<cudf::table>> tables;
      std::vector<cudf::table_view> views;
      for (auto file : group_files[group_index]) {
        auto const counters = iceberg_counters(context);
        if (counters) ++counters->iceberg_delete_payload_loads;
        auto const& path = plan.files[file].file_path;
        if (counters && counters->track_units && counters->iceberg_equality_open_for_testing)
          counters->iceberg_equality_open_for_testing(path);
        auto file_ioctx = ioctx;
        if (sirius::io::s3::is_s3_path(path)) {
          file_ioctx = origin.remote_ioctx ? origin.remote_ioctx(path) : nullptr;
          // Never read as "no deletes": the scan would return the rows this file removes.
          if (!file_ioctx)
            throw std::runtime_error(
              "[iceberg] no S3 backend is available to read equality-delete file '" + path + "'");
        }
        tables.push_back(read_equality_delete_file(
          plan.files[file], file_ioctx, ids, plan, origin.stream, origin.mr));
        views.push_back(tables.back()->view());
      }
      data.equality_replicas.front().groups[group_index] =
        build_equality_group(ids, primary, views, origin.stream, origin.mr);
    }
    if (resources.size() == 1) continue;
    // The other devices get the group's keys in one buffer copied from the first, so the files
    // are read and decoded once.
    auto const packed =
      cudf::pack(data.equality_replicas.front().groups[group_index].delete_table->view(),
                 origin.stream,
                 origin.mr);
    origin.stream.sync();
    for (std::size_t device = 1; device < resources.size(); ++device) {
      auto const& target = resources[device];
      rmm::cuda_set_device_raii device_guard{target.device};
      std::unique_ptr<cudf::table> keys;
      {
        rmm::device_buffer copy{packed.gpu_data->size(), target.stream, target.mr};
        (void)sirius::memory::enqueue_device_copy(
          {static_cast<std::byte*>(copy.data()), copy.size()},
          target.device,
          target.stream,
          {static_cast<std::byte const*>(packed.gpu_data->data()), copy.size()},
          origin.device,
          origin.space,
          sirius::memory::source_already_complete{},
          target.space
            ? sirius::memory::sirius_memory_reservation_manager::host_staging_space(*target.space)
            : nullptr);
        // The copy reads the first device's buffer: finish it before either buffer can go.
        target.stream.sync();
        keys = std::make_unique<cudf::table>(
          cudf::unpack(packed.metadata->data(), static_cast<uint8_t const*>(copy.data())),
          target.stream,
          target.mr);
        // The keys are read out of the buffer before it goes, so that the hash table is not
        // built beside a second copy of them.
        target.stream.sync();
      }
      data.equality_replicas[device].groups[group_index] =
        index_equality_group(ids, primary, std::move(keys), target.stream, target.mr);
    }
  }

  data.equality_groups_by_data_file = std::move(grouping.by_data_file);
}

}  // anonymous namespace

equality_grouping group_equality_deletes(iceberg_equality_plan const& plan)
{
  equality_grouping grouping;
  std::map<std::pair<std::vector<int32_t>, uint32_t>, uint32_t> group_of;
  std::vector<uint32_t> group_of_file(plan.files.size(), 0);
  for (uint32_t file = 0; file < plan.files.size(); ++file) {
    // Canonical key order, so two files listing the same ids in a different order still merge.
    auto ids = plan.files[file].equality_ids;
    std::sort(ids.begin(), ids.end());
    auto const [slot, fresh] = group_of.emplace(std::pair{std::move(ids), plan.files[file].scope},
                                                static_cast<uint32_t>(grouping.files.size()));
    if (fresh) grouping.files.emplace_back();
    grouping.files[slot->second].push_back(file);
    group_of_file[file] = slot->second;
  }
  // One list object per distinct list of groups, not of files: key bounds leave data files of
  // one scope with different files of the same groups, and those still share a batch.
  std::map<equality_group_list, std::shared_ptr<equality_group_list const>> shared;
  for (auto const& [data_file, files] : plan.by_data_file) {
    equality_group_list groups;
    for (auto file : files)
      groups.push_back(group_of_file[file]);
    std::sort(groups.begin(), groups.end());
    groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
    auto& list = shared[groups];
    if (!list) list = std::make_shared<equality_group_list const>(std::move(groups));
    grouping.by_data_file.emplace(data_file, list);
  }
  return grouping;
}

std::optional<cudf::data_type> equality_key_cudf_type(duckdb::LogicalType const& type)
{
  switch (type.id()) {
    case duckdb::LogicalTypeId::BOOLEAN:
    case duckdb::LogicalTypeId::INTEGER:
    case duckdb::LogicalTypeId::BIGINT:
    case duckdb::LogicalTypeId::DATE:
    case duckdb::LogicalTypeId::TIMESTAMP:
    case duckdb::LogicalTypeId::TIMESTAMP_NS:
    case duckdb::LogicalTypeId::VARCHAR: return sirius::get_cudf_type(type);
    default: return std::nullopt;
  }
}

IcebergDeleteData::~IcebergDeleteData()
{
  for (auto& replica : equality_replicas) {
    rmm::cuda_set_device_raii device_guard{replica.device};
    replica.groups.clear();
  }
}

void IcebergDeleteData::release_equality_replicas_outside(std::span<int const> devices) const
{
  auto const excluded = [&](equality_replica const& replica) {
    return std::find(devices.begin(), devices.end(), replica.device.value()) == devices.end();
  };
  // Emptied first, each with its device current: the erase moves kept replicas into their slots.
  for (auto& replica : equality_replicas) {
    if (!excluded(replica)) continue;
    rmm::cuda_set_device_raii device_guard{replica.device};
    replica.groups.clear();
  }
  std::erase_if(equality_replicas, excluded);
}

std::vector<EqualityDeleteGroup> const& IcebergDeleteData::equality_groups_on(
  rmm::cuda_device_id device) const
{
  for (auto const& replica : equality_replicas)
    if (replica.device == device) return replica.groups;
  throw std::invalid_argument("[iceberg] no equality-delete tables were built on GPU " +
                              std::to_string(device.value()));
}

EqualityDeleteGroup build_equality_group(std::vector<int32_t> key_field_ids,
                                         std::vector<std::size_t> key_primary_indices,
                                         std::vector<cudf::table_view> const& views,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr)
{
  if (views.empty() || key_field_ids.empty() || key_field_ids.size() != key_primary_indices.size())
    throw std::invalid_argument("[iceberg] an equality-delete group needs files and keys");
  for (auto const& view : views)
    if (static_cast<std::size_t>(view.num_columns()) != key_field_ids.size())
      throw std::invalid_argument("[iceberg] an equality-delete table does not match its keys");

  auto all_rows = (views.size() == 1) ? std::make_unique<cudf::table>(views[0], stream, mr)
                                      : cudf::concatenate(views, stream, mr);

  std::vector<cudf::size_type> all_key_indices(static_cast<size_t>(all_rows->num_columns()));
  std::iota(all_key_indices.begin(), all_key_indices.end(), cudf::size_type{0});

  auto deduped = cudf::distinct(all_rows->view(),
                                all_key_indices,
                                cudf::duplicate_keep_option::KEEP_FIRST,
                                cudf::null_equality::EQUAL,
                                cudf::nan_equality::ALL_EQUAL,
                                stream,
                                mr);

  SIRIUS_LOG_INFO("[iceberg] Equality-delete group over {} key column(s): {} row(s).",
                  key_field_ids.size(),
                  deduped->num_rows());

  return index_equality_group(
    std::move(key_field_ids), std::move(key_primary_indices), std::move(deduped), stream, mr);
}

namespace {

/// See the header.
std::atomic<uint64_t> g_uncached_read_count{0};

}  // namespace

uint64_t iceberg_delete_data_uncached_read_count()
{
  return g_uncached_read_count.load(std::memory_order_relaxed);
}

namespace {

std::shared_ptr<const IcebergDeleteData> read_iceberg_delete_data_uncached(
  duckdb::ClientContext& context,
  std::string const& table_path,
  std::shared_ptr<cucascade::io::ioctx> const& metadata_ioctx,
  iceberg_delete_discovery const& discovery,
  std::span<equality_build_resources const> equality_resources)
{
  g_uncached_read_count.fetch_add(1, std::memory_order_relaxed);

  auto data = std::make_shared<IcebergDeleteData>();

  if (metadata_ioctx == nullptr) {
    throw std::invalid_argument(
      "[iceberg] read_iceberg_delete_data: metadata_ioctx is null; caller must provide an "
      "ioctx.");
  }

  // Errors propagate rather than degrading to empty delete data: empty is indistinguishable
  // from a table that genuinely has no deletes, so swallowing here would turn a failure to READ
  // the deletes into a decision to IGNORE them, and the scan would return deleted rows. The
  // caller decides what an unreadable manifest means; for the planner that is declining the GPU
  // scan and letting DuckDB read the table.

  bool has_pos_deletes =
    !discovery.positional_delete_files.empty() || !discovery.deletion_vector_entries.empty();
  bool has_eq_deletes = !discovery.equality_delete_entries.empty();

  if (!has_pos_deletes && !has_eq_deletes) {
    SIRIUS_LOG_DEBUG("[iceberg] No delete files for '{}'; append-only.", table_path);
    return data;
  }

  data->exact_data_files = discovery.exact_data_files;
  if (has_pos_deletes) {
    data->position_sets_sorted =
      materialize_positional_deletes(context, discovery, data->positional_deletes);
  }
  if (has_eq_deletes) {
    if (!discovery.equality_plan)
      throw std::runtime_error("[iceberg] '" + table_path +
                               "' has live equality deletes but no equality plan; the plan gate "
                               "must plan them or decline the scan");
    if (equality_resources.empty())
      throw std::invalid_argument("[iceberg] '" + table_path +
                                  "' has live equality deletes but no stream and allocator to "
                                  "build their tables with");
    materialize_equality_deletes(
      context, *discovery.equality_plan, metadata_ioctx, equality_resources, *data);
  }

  return data;
}

}  // namespace

std::shared_ptr<const IcebergDeleteData> load_delete_payload(
  duckdb::ClientContext& context,
  std::string const& table_path,
  std::shared_ptr<cucascade::io::ioctx> const& metadata_ioctx,
  iceberg_delete_discovery const& discovery,
  std::vector<equality_build_resources> equality_resources)
{
  return read_iceberg_delete_data_uncached(
    context, table_path, metadata_ioctx, discovery, equality_resources);
}

}  // namespace sirius::op::scan
