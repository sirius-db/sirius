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

#include "cudf/cudf_utils.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/catalog/entry_lookup_info.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/segment/uncompressed.hpp"
#include "duckdb/storage/statistics/string_stats.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"
#include "exec/stream_bind_catalog.hpp"
#include "exec/stream_plan_bindings.hpp"
#include "expression/ast/from_duckdb.hpp"
#include "expression/ast/node.hpp"
#include "helper/numeric_narrowing.hpp"
#include "helper/type_conversions.hpp"
#include "io/path_utils.hpp"
#include "log/logging.hpp"
#include "op/scan/duckdb_mvcc_visibility.hpp"
#include "op/scan/generator/generate_function.hpp"
#include "op/scan/iceberg_metadata_reader.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_generator.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "planner/connector_registry.hpp"
#include "planner/scan_returned_types.hpp"
#include "planner/scan_source_names.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_projection_utils.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "transparent/read_view_registry.hpp"

#include <cucascade/io/uri_parser.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

using scan_reason  = sirius::op::scan::verdict_reason;
using scan_verdict = sirius::op::scan::eligibility_verdict;
using pre_decline  = sirius::op::scan::pre_decline;

pre_decline iceberg_decline(scan_reason reason,
                            std::string text,
                            scan_verdict verdict = scan_verdict::unsupported)
{
  return {verdict, reason, "iceberg_scan declines the GPU scan path: " + std::move(text)};
}

// The scheme of @p path when it names a remote object, else nullopt.
std::optional<std::string> remote_scheme(std::string const& path)
{
  try {
    auto scheme = cucascade::io::parse(path).scheme;
    if (scheme == "file") { return std::nullopt; }
    return scheme;
  } catch (std::invalid_argument const&) {
    // A bare relative path is not a URI; only an explicit scheme marker makes one remote.
    auto const marker = path.find("://");
    if (marker == std::string::npos) { return std::nullopt; }
    return path.substr(0, marker);
  }
}

/// The columns of @p columns that field @p id names: the first one, and whether there is another.
std::pair<duckdb::MultiFileColumnDefinition const*, bool> columns_of_field(
  duckdb::vector<duckdb::MultiFileColumnDefinition> const& columns, int32_t id)
{
  duckdb::MultiFileColumnDefinition const* found = nullptr;
  for (auto const& column : columns) {
    if (column.identifier.IsNull() ||
        column.identifier.type().id() != duckdb::LogicalTypeId::INTEGER ||
        column.identifier.GetValue<int32_t>() != id)
      continue;
    if (found != nullptr) return {found, true};
    found = &column;
  }
  return {found, false};
}

// Plans the live equality deletes of a snapshot into @p inventory, or says why the GPU path
// cannot apply them: resolves each key field ID to a bound column and enforces the GPU limits.
std::optional<pre_decline> plan_equality_deletes(duckdb::LogicalGet& op,
                                                 duckdb::ClientContext& context,
                                                 duckdb::SiriusContext& sirius_ctx,
                                                 op::scan::iceberg_delete_inventory& inventory)
{
  auto const counters = sirius_ctx.physical_counters();
  auto const files_limit =
    counters && counters->track_units && counters->equality_files_per_data_file_limit_for_testing
      ? *counters->equality_files_per_data_file_limit_for_testing
      : op::scan::kMaxEqualityDeleteFilesPerDataFile;
  auto const* bind = dynamic_cast<duckdb::MultiFileBindData const*>(op.bind_data.get());
  // The bound type of a key this path compares, so that its recorded bounds can rule a delete
  // file out for a data file. A key the checks below refuse has no type here.
  auto const key_type = [&](int32_t id) -> std::optional<duckdb::LogicalType> {
    if (bind == nullptr) return std::nullopt;
    auto const [column, twice] = columns_of_field(
      bind->reader_bind.schema.empty() ? bind->columns : bind->reader_bind.schema, id);
    if (column == nullptr || twice || !column->children.empty() ||
        !op::scan::equality_key_cudf_type(column->type))
      return std::nullopt;
    return column->type;
  };
  auto const options = duckdb::query_operator_options(context);
  op::scan::equality_key_bounds_limits const bounds_limits{
    options->iceberg_equality_key_bounds_max_bytes,
    options->iceberg_equality_key_bounds_max_comparisons,
    options->iceberg_equality_key_bound_max_length};
  op::scan::iceberg_equality_plan plan;
  try {
    plan = op::scan::read_equality_plan(context, inventory, files_limit, key_type, bounds_limits);
  } catch (op::scan::equality_plan_error const& e) {
    return iceberg_decline(scan_reason::iceberg_equality_plan_unproven, e.what());
  }
  // The plan keeps the delete files on a data file's list, and only those are opened. A live
  // delete on none is never read, so its format does not matter, like its URI.
  //
  // The spec also allows Avro and ORC delete files. The format is in the inventory, so no
  // delete file is opened to find out.
  std::unordered_set<std::string_view> applicable;
  for (auto const& file : plan.files) {
    applicable.insert(file.file_path);
  }
  for (auto const& entry : inventory.entries) {
    if (entry.content == "EQUALITY_DELETES" && applicable.contains(entry.file_path) &&
        !duckdb::StringUtil::CIEquals(entry.file_format, "parquet")) {
      return iceberg_decline(scan_reason::iceberg_equality_file_format,
                             "equality delete '" + entry.file_path + "' is stored as " +
                               entry.file_format +
                               "; the GPU scan path reads Parquet equality deletes only");
    }
  }
  // A remote delete file is read through the REST backend. Whether one serves it is decided
  // from the URI and the registered backends, without building a context or opening anything.
  for (auto const& file : plan.files) {
    auto const scheme = remote_scheme(file.file_path);
    if (!scheme) { continue; }
    auto const backend = sirius_ctx.get_scan_manager().planning_io_backend(file.file_path);
    if (*scheme != "s3" || backend != cucascade::io::io_context_type::restful) {
      return iceberg_decline(
        scan_reason::iceberg_equality_remote,
        "equality delete '" + file.file_path + "' is remote and no Sirius backend reads its URI");
    }
  }

  if (bind == nullptr) {
    return iceberg_decline(scan_reason::iceberg_equality_key_unsupported,
                           "the binding does not expose the table schema, so equality-delete "
                           "keys cannot be resolved to columns");
  }
  auto const& columns = bind->reader_bind.schema.empty() ? bind->columns : bind->reader_bind.schema;
  auto const names    = scan_source_names(op);
  for (auto const& file : plan.files) {
    for (auto const id : file.equality_ids) {
      if (plan.keys.contains(id)) continue;
      auto const unsupported = [&](std::string const& why) {
        return iceberg_decline(scan_reason::iceberg_equality_key_unsupported,
                               "equality delete '" + file.file_path + "' uses key field id " +
                                 std::to_string(id) + ", " + why);
      };
      // Top level only. A key the table has since dropped is not in the bound schema at all;
      // the spec still requires it, and this path cannot project it.
      auto const [found, twice] = columns_of_field(columns, id);
      if (twice) return unsupported("which the bound schema lists twice");
      if (found == nullptr)
        return unsupported(
          "which is not a top-level column of the bound schema (dropped or "
          "nested keys are not supported)");
      if (!found->children.empty()) return unsupported("which is a nested column");
      if (!op::scan::equality_key_cudf_type(found->type))
        return unsupported("of type " + found->type.ToString() +
                           "; keys must be BOOLEAN, INTEGER, BIGINT, DATE, TIMESTAMP, "
                           "TIMESTAMP_NS or VARCHAR");
      std::optional<std::size_t> primary;
      for (std::size_t p = 0; p < names.size() && p < op.returned_types.size(); ++p) {
        if (names[p] != found->name.GetIdentifierName()) continue;
        if (primary) return unsupported("whose column name is ambiguous in the scan schema");
        primary = p;
      }
      if (!primary || op.returned_types[*primary] != found->type)
        return unsupported("which the scan schema does not expose with its bound type");
      plan.keys.emplace(id, op::scan::iceberg_equality_plan::key{*primary, found->type});
    }
  }

  // One scan above a ceiling is refused here, where the refusal is a clean pre-decline. The
  // statement-wide sum over every scan is charged again at lowering.
  auto const row_limit =
    counters && counters->track_units && counters->statement_equality_limit_for_testing
      ? *counters->statement_equality_limit_for_testing
      : op::scan::kMaxEqualityDeleteRowsPerStatement;
  op::scan::equality_delete_charge charged;
  if (!op::scan::charge_equality_deletes(plan, charged, row_limit)) {
    return iceberg_decline(scan_reason::iceberg_equality_budget,
                           "this iceberg table's applicable equality deletes exceed the " +
                             std::to_string(op::scan::kMaxEqualityDeleteRowsPerFile) +
                             " rows per delete file, " + std::to_string(row_limit) +
                             " rows per statement or " +
                             std::to_string(op::scan::kMaxEqualityDeleteBytesPerStatement) +
                             " bytes per statement the GPU scan path loads while planning");
  }
  for (auto const& [data_file, files] : plan.by_data_file) {
    if (files.size() > files_limit) {
      return iceberg_decline(scan_reason::iceberg_equality_budget,
                             "data file '" + data_file + "' is subject to more than the " +
                               std::to_string(files_limit) +
                               " equality-delete files the GPU scan path probes per batch");
    }
  }
  inventory.equality = std::move(plan);
  return std::nullopt;
}

// Why an `iceberg_scan` table must decline the GPU path, or nullopt when it may run there.
//
// V2 positional deletes, V3 deletion vectors and V2 equality deletes are applied on GPU.
// Equality deletes are admitted only after plan_equality_deletes() has planned them.
//
// Conservative by construction: any failure to PROVE what the table's deletes are declines to
// CPU. A false positive costs performance; a false negative would drop deletes silently.
//
// Each decline returns the reason it actually hit — a probe that never managed to look is not
// the same as a table that really carries equality deletes.
std::optional<pre_decline> iceberg_gpu_scan_decline_reason(
  duckdb::LogicalGet& op,
  duckdb::ClientContext& context,
  uint64_t& delete_time_us,
  std::optional<op::scan::iceberg_delete_inventory>& inventory,
  std::optional<op::scan::bound_row_lineage>& row_lineage,
  std::string_view injection)
{
  // The Iceberg extension scans its empty column when a query needs none, so the row-id column
  // in a scan is `_row_id` of a V3 table. The scan computes row lineage from what the extension
  // says of each data file; a row-id column bound as anything else would read as a count marker.
  bool reads_row_lineage = false;
  for (auto const& id : op.GetColumnIds()) {
    auto const bound   = id.HasPrimaryIndex() ? op.virtual_columns.find(id.GetPrimaryIndex())
                                              : op.virtual_columns.end();
    bool const lineage = bound != op.virtual_columns.end() &&
                         is_iceberg_row_lineage_column(bound->first, bound->second);
    if (id.IsRowIdColumn() && !lineage) {
      return iceberg_decline(scan_reason::iceberg_row_lineage,
                             "the scan reads the row-id column, which is not bound as '_row_id'");
    }
    reads_row_lineage |= lineage;
  }
  if (reads_row_lineage) {
    try {
      row_lineage = bound_file_row_lineage(op.bind_data.get());
    } catch (std::exception const& error) {
      return iceberg_decline(scan_reason::iceberg_row_lineage,
                             std::string("the query reads row lineage and ") + error.what());
    }
  }

  std::string table_path;
  std::optional<duckdb::QualifiedName> catalog_name;
  bool const catalog_table = op.parameters.empty() || op.parameters.front().IsNull();
  if (catalog_table) {
    // A catalog table's scan has no path argument. Address the table by its quoted qualified
    // name, which iceberg_metadata() resolves through the same catalog.
    duckdb::optional_ptr<duckdb::TableCatalogEntry> table;
    try {
      table = op.GetTable();
    } catch (...) {
      // GetTable() runs extension code; a failure leaves no table to address.
    }
    if (!table) {
      return iceberg_decline(
        scan_reason::iceberg_no_table_path,
        "iceberg_scan called without a table path, so its delete files cannot be inspected");
    }
    auto const quoted = [](std::string const& name) {
      return duckdb::KeywordHelper::WriteQuotedAndEscaped(name, '"');
    };
    table_path = quoted(table->ParentCatalog().GetName().GetIdentifierName()) + "." +
                 quoted(table->ParentSchema().name.GetIdentifierName()) + "." +
                 quoted(table->name.GetIdentifierName());
    catalog_name.emplace(table->ParentCatalog().GetName(), table->ParentSchema().name, table->name);
  } else {
    try {
      // GetValue<string>() calls ToString() even for INTEGER at this DuckDB pin.
      if (op.parameters.front().type().id() != duckdb::LogicalTypeId::VARCHAR)
        throw duckdb::InvalidInputException("Iceberg table path must be VARCHAR");
      table_path = op.parameters.front().GetValue<std::string>();
    } catch (...) {
      return iceberg_decline(
        scan_reason::iceberg_table_path_not_string,
        "iceberg_scan table path is not a string, so its delete files cannot be inspected");
    }
  }
  if (table_path.empty()) {
    return iceberg_decline(
      scan_reason::iceberg_table_path_empty,
      "iceberg_scan table path is empty, so its delete files cannot be inspected");
  }

  // Keep the existing refusal for non-ID selectors. For a default scan, reuse the
  // selected snapshot below without changing how Iceberg binds the data schema.
  for (auto const& selector : {"snapshot_from_timestamp", "version"}) {
    auto it = op.named_parameters.find(selector);
    if (it != op.named_parameters.end() && !it->second.IsNull()) {
      return iceberg_decline(
        scan_reason::iceberg_selector_not_snapshot_id,
        std::string("iceberg_scan was given '") + selector +
          "', but the GPU scan path resolves delete files only by snapshot_from_id, so its "
          "deletes would be read from the wrong snapshot");
    }
  }

  // The flag rewrites bound data-file paths to <table_path>/data/<name>, while delete discovery
  // calls iceberg_metadata() without it and keeps the manifests' originals. The two then match
  // nothing and every delete is silently dropped.
  if (auto it = op.named_parameters.find("allow_moved_paths");
      it != op.named_parameters.end() && !it->second.IsNull()) {
    bool moved = false;
    try {
      moved = it->second.GetValue<bool>();
    } catch (...) {
      moved = true;  // Unparsable: assume the rewrite is on rather than assume it is off.
    }
    if (moved) {
      return iceberg_decline(
        scan_reason::iceberg_moved_paths,
        "iceberg_scan was given 'allow_moved_paths', which rewrites its data-file paths; the "
        "GPU path discovers delete files under the paths the manifests record, so the two "
        "would not match and the table's deletes would be dropped");
    }
  }

  std::optional<int64_t> snapshot_id;
  auto const sid_it          = op.named_parameters.find("snapshot_from_id");
  bool const has_explicit_id = sid_it != op.named_parameters.end() && !sid_it->second.IsNull();
  auto const bound = op::scan::capture_iceberg_snapshot(op.function, op.bind_data.get(), context);
  if (!has_explicit_id) {
    if (!bound) {
      // The extension withholds the snapshot of a table that has none and of a scan that also
      // reads the transaction's own uncommitted changes. A catalog query names neither
      // iceberg_scan nor snapshot_from_id, so say it in terms of the table.
      if (catalog_table) {
        return pre_decline{
          scan_verdict::unsupported,
          scan_reason::iceberg_no_snapshot_id,
          "Iceberg table " + table_path +
            " has no committed snapshot the GPU scan path can read: the table is empty, or "
            "this statement also reads changes its transaction has not committed"};
      }
      return iceberg_decline(
        scan_reason::iceberg_no_snapshot_id,
        "iceberg_scan was called without 'snapshot_from_id' and the binding did not publish "
        "a committed snapshot identity for delete discovery");
    }
    snapshot_id = bound->snapshot_id;
  }

  if (!iceberg_table_schema_has_field_ids(op.bind_data.get())) {
    return iceberg_decline(
      scan_reason::iceberg_table_schema_no_field_ids,
      "iceberg_scan table schema has no complete field-id mapping; the GPU path requires "
      "field IDs to prove per-file schema correspondence");
  }

  if (has_explicit_id) {
    try {
      snapshot_id = sid_it->second.GetValue<int64_t>();
    } catch (...) {
      return iceberg_decline(
        scan_reason::iceberg_snapshot_id_not_integer,
        "iceberg_scan snapshot_from_id is not an integer, so the snapshot the scan will read "
        "cannot be inspected for delete files");
    }
  }
  try {
    // Opening a second Connection to the same database re-registers the SAME SiriusContext, so
    // its query-lifecycle callbacks would fire QueryBegin (resetting next_operator_id and
    // task_creator state) and QueryEnd (clearing all data repositories) underneath the query
    // currently being planned. InternalQueryGuard suppresses both; without it this probe hangs
    // the outer query. Same pattern as sirius_extension.cpp's CPU-fallback replay.
    auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    if (!sirius_ctx) {
      SIRIUS_LOG_DEBUG(
        "[sirius_plan_get] iceberg delete probe: no SiriusContext — CPU fallback for '{}'",
        table_path);
      return iceberg_decline(
        scan_reason::interface_unavailable,
        "the iceberg delete probe could not acquire the Sirius context, so the table's delete "
        "files could not be inspected",
        scan_verdict::incomplete);
    }
    duckdb::SiriusContext::InternalQueryGuard guard(context);

    // Reopen metadata for the selected snapshot, even if the table head has moved.
    struct probe_timer {
      uint64_t& elapsed;
      std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
      bool stopped                                = false;
      void stop()
      {
        if (stopped) return;
        elapsed += std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - start)
                     .count();
        stopped = true;
      }
      ~probe_timer() { stop(); }
    } timer{delete_time_us};
    // The catalog resolves the name again on the connection that reads the inventory, and the
    // first lookup pins the table for that transaction. The table bound there under the same
    // name is therefore the one the inventory is read from: its UUID must be the bound one.
    //
    // This lookup names no snapshot, so it binds the table's current one, and only its UUID is
    // compared. The statement may read a retained snapshot of a table that has no current
    // snapshot: the inner binding then publishes a UUID and no snapshot ID. Which snapshot is
    // read stays the inventory's choice, made from the snapshot ID the statement bound.
    std::function<std::string(duckdb::ClientContext&)> unconfirmed_table;
    if (catalog_name && bound) {
      unconfirmed_table = [&](duckdb::ClientContext& inner) -> std::string {
        duckdb::EntryLookupInfo lookup(duckdb::CatalogType::TABLE_ENTRY, *catalog_name);
        auto entry = duckdb::Catalog::GetEntry(inner, lookup, duckdb::OnEntryNotFound::RETURN_NULL);
        std::optional<std::string> resolved;
        if (entry && entry->type == duckdb::CatalogType::TABLE_ENTRY) {
          duckdb::unique_ptr<duckdb::FunctionData> bind;
          auto const function =
            entry->Cast<duckdb::TableCatalogEntry>().GetScanFunction(inner, bind, lookup);
          if (lookup_connector(function, bind.get(), inner)) {
            resolved = op::scan::capture_iceberg_table_uuid(
              duckdb::BoundTableFunction(function), bind.get(), inner);
          }
        }
        if (resolved && *resolved == bound->table_uuid) { return {}; }
        // Another UUID is another table. No table under the name, or one that publishes no
        // UUID, is not known to be another table: its identity is unknown, and the text says so.
        if (resolved) {
          return "Table UUID mismatch: " + table_path + " was bound as table " + bound->table_uuid +
                 " and now resolves to table " + *resolved +
                 ", so its delete files would be read from another table";
        }
        return table_path + " was bound as table " + bound->table_uuid +
               ", and the delete lookup could not identify the table that name now resolves "
               "to, so its delete files cannot be tied to the bound table";
      };
    }
    auto result = op::scan::read_delete_inventory(
      context,
      table_path,
      snapshot_id,
      injection,
      bound ? std::string_view(bound->table_uuid) : std::string_view{},
      unconfirmed_table);
    auto const n_delete_files = result.equality_count;
    if (n_delete_files > 0) {
      if (!result.inventory) {
        return iceberg_decline(scan_reason::iceberg_equality_deletes,
                               "this iceberg table has " + std::to_string(n_delete_files) +
                                 " equality-delete file(s), but no inventory to plan them against");
      }
      if (auto decline = plan_equality_deletes(op, context, *sirius_ctx, *result.inventory)) {
        return decline;
      }
    }
    timer.stop();

    inventory = std::move(result.inventory);

    return std::nullopt;
  } catch (op::scan::inventory_query_error const& e) {
    if (e.missing_result) {
      return iceberg_decline(
        scan_reason::evidence_missing,
        "the iceberg delete probe returned no rows, so the table's delete files could not be "
        "inspected",
        scan_verdict::incomplete);
    }
    if (e.unconfirmed_table) {
      // The metadata was readable, but not shown to be the bound table's: the lookup reached
      // another table, or one it could not identify. what() says which.
      return iceberg_decline(
        scan_reason::evidence_missing, std::string(e.what()), scan_verdict::incomplete);
    }
    return iceberg_decline(scan_reason::evidence_missing,
                           "the iceberg delete probe could not read this table's metadata (" +
                             std::string(e.what()) +
                             "), so its delete files could not be inspected",
                           scan_verdict::incomplete);
  } catch (std::exception const& e) {
    SIRIUS_LOG_DEBUG("[sirius_plan_get] iceberg plan-time probe threw for '{}': {} — CPU fallback",
                     table_path,
                     e.what());
    return iceberg_decline(scan_reason::evidence_missing,
                           "an iceberg plan-time probe threw (" + std::string(e.what()) +
                             "), so the table's delete files and schema could not be inspected",
                           scan_verdict::incomplete);
  }
}

// Translate a vector of DuckDB expressions into Sirius AST nodes at the planner
// boundary. The source vector is drained; size and order are preserved, with a
// null slot wherever from_duckdb declines an unsupported shape (a fallback
// signal) — matching the prior bulk-translation null-skip semantics.
duckdb::vector<std::unique_ptr<sirius::ast::node>> translate_expressions(
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs)
{
  duckdb::vector<std::unique_ptr<sirius::ast::node>> out;
  out.reserve(exprs.size());
  for (auto& e : exprs) {
    out.push_back(e ? sirius::ast::from_duckdb(*e) : nullptr);
  }
  return out;
}

// The scan's own filter evaluates on the decoded batch, before normalization, so a filtered column
// keeps its native carrier.
bool scan_filters_column(duckdb::LogicalGet const& op, std::size_t ids_position)
{
  if (op.table_filters.HasMultiColumnFilters()) { return true; }
  for (auto const& filter : op.table_filters) {
    if (filter.GetIndex() == ids_position) { return true; }
  }
  return false;
}

// The position in the scan's column ids that feeds output column @p output_idx, if any.
std::optional<std::size_t> scan_ids_position(duckdb::LogicalGet const& op,
                                             std::size_t output_idx,
                                             std::size_t ids_size)
{
  std::size_t ids_position = output_idx;
  if (!op.projection_ids.empty()) {
    if (output_idx >= op.projection_ids.size()) { return std::nullopt; }
    ids_position = op.projection_ids[output_idx];
  }
  if (ids_position >= ids_size) { return std::nullopt; }
  return ids_position;
}

void carry_as_dictionary(cudf::data_type& carrier,
                         std::size_t output_idx,
                         duckdb::ColumnIndex const& id)
{
  carrier = cudf::data_type{cudf::type_id::DICTIONARY32};
  SIRIUS_LOG_DEBUG("[sirius_plan_get] scan output {} (table column {}) carried as DICTIONARY32",
                   output_idx,
                   id.GetPrimaryIndex());
}

// An unpinned DuckDB-native scan carries an unfiltered string column as DICTIONARY32
// when its storage dictionary-encodes it (@p dictionary_encoded, by table column index): the reader
// then returns its codes and keys without gathering strings.
std::vector<cudf::data_type> source_dictionary_schema(
  duckdb::LogicalGet& op,
  const duckdb::vector<duckdb::ColumnIndex>& ids,
  std::unordered_set<std::size_t> const& dictionary_encoded)
{
  std::vector<cudf::data_type> result;
  result.reserve(op.types.size());
  bool changed = false;
  for (std::size_t output_idx = 0; output_idx < op.types.size(); output_idx++) {
    auto const native = sirius::get_cudf_type(sirius::from_duckdb(op.types[output_idx]));
    if (!native) { return {}; }
    result.push_back(*native);
    if (native->id() != cudf::type_id::STRING) { continue; }
    auto const ids_position = scan_ids_position(op, output_idx, ids.size());
    if (!ids_position || !ids[*ids_position].HasPrimaryIndex() ||
        ids[*ids_position].IsVirtualColumn() || scan_filters_column(op, *ids_position) ||
        !dictionary_encoded.contains(ids[*ids_position].GetPrimaryIndex())) {
      continue;
    }
    carry_as_dictionary(result.back(), output_idx, ids[*ids_position]);
    changed = true;
  }
  return changed ? result : std::vector<cudf::data_type>{};
}

// A DuckDB table column whose distinct-count estimate is at most this is a dictionary candidate.
// DuckDB picks dictionary segments for such columns; a split that stores one otherwise decodes to
// strings, the carrier's STRING form.
constexpr duckdb::idx_t native_dictionary_carrier_max_distinct = 1 << 16;

// The table columns among @p ids that a DuckDB-native scan's storage dictionary-encodes.
std::unordered_set<std::size_t> source_dictionary_columns(
  duckdb::ClientContext& context,
  duckdb::LogicalGet& op,
  const duckdb::vector<duckdb::ColumnIndex>& ids)
{
  std::unordered_set<std::size_t> result;
  if (op.function.GetName() != "seq_scan") { return result; }
  auto* bind = dynamic_cast<duckdb::TableScanBindData*>(op.bind_data.get());
  if (bind == nullptr || !bind->table.IsDuckTable()) { return result; }
  auto& table = bind->table.Cast<duckdb::DuckTableEntry>();
  for (auto const& id : ids) {
    if (!id.HasPrimaryIndex() || id.IsVirtualColumn()) { continue; }
    auto const primary = id.GetPrimaryIndex();
    if (primary >= op.returned_types.size() ||
        op.returned_types[primary].id() != duckdb::LogicalTypeId::VARCHAR) {
      continue;
    }
    auto const stats = table.GetStatistics(context, primary);
    if (!stats) { continue; }
    auto const distinct = stats->GetDistinctCount();
    if (distinct == 0 || distinct > native_dictionary_carrier_max_distinct) { continue; }
    // Keys bounded by every distinct value at the longest length; a column that may exceed the
    // carrier cap would have its dictionary built only for the scan to decode it.
    if (duckdb::StringStats::HasMaxStringLength(*stats) &&
        distinct * (duckdb::StringStats::MaxStringLength(*stats) + sizeof(cudf::size_type)) >
          sirius::dictionary_carrier_max_keys_bytes) {
      continue;
    }
    result.insert(primary);
  }
  return result;
}

std::vector<cudf::data_type> scan_physical_schema(duckdb::LogicalGet& op,
                                                  duckdb::SiriusContext* state,
                                                  bool compressed_materialization_on,
                                                  bool dictionary_carrier_on,
                                                  const duckdb::vector<duckdb::ColumnIndex>& ids,
                                                  sirius::scan_manager::pinned_entry const* entry)
{
  if (!state || (!compressed_materialization_on && !dictionary_carrier_on) || entry == nullptr) {
    return {};
  }

  // Install a narrow sidecar only when the pinned cache can serve this scan. Each target comes from
  // recorded stored-column metadata, so compressed and uncompressed chunks use the same path. A
  // chunk already at the target passes through; one stored narrower widens to the target. An
  // unpinned scan follows the native path, and a pinned-native column is not narrowed while
  // serving. A pin that cannot serve every requested column also takes the native disk-read path,
  // avoiding recurring range verification and downcasts.
  auto const projection = entry->cache_info.column_projection_for(ids, scan_source_names(op));
  if (projection.empty()) { return {}; }

  std::vector<cudf::data_type> result;
  result.reserve(op.types.size());
  bool changed = false;
  for (std::size_t output_idx = 0; output_idx < op.types.size(); output_idx++) {
    auto const logical = sirius::from_duckdb(op.types[output_idx]);
    auto const native  = sirius::get_cudf_type(logical);
    if (!native) { return {}; }
    result.push_back(*native);
    bool const dictionary_candidate =
      native->id() == cudf::type_id::STRING && dictionary_carrier_on;
    bool const numeric_candidate =
      compressed_materialization_on && sirius::is_narrowable_numeric_type(logical);
    if (!numeric_candidate && !dictionary_candidate) { continue; }

    auto const ids_position = scan_ids_position(op, output_idx, ids.size());
    if (!ids_position) { continue; }

    if (dictionary_candidate) {
      if (!scan_filters_column(op, *ids_position) &&
          sirius::scan_manager::pinned_column_dictionary_carriable(
            *entry, projection[*ids_position], sirius::dictionary_carrier_max_keys_bytes)) {
        carry_as_dictionary(result.back(), output_idx, ids[*ids_position]);
        changed = true;
      }
      continue;
    }

    auto const target = sirius::scan_manager::pinned_column_narrow_carrier(
      *entry, projection[*ids_position], *native);
    if (!target) { continue; }
    result.back() = *target;
    changed       = true;
  }
  return changed ? result : std::vector<cudf::data_type>{};
}

// Pushed-down filters bypass LogicalFilter, so validate the remaining predicate at plan
// time. The runtime translates again because it resolves references against
// batch-relative positions.
void reject_untranslatable_table_filter(duckdb::TableFilter const& filter,
                                        duckdb::LogicalType const& column_type,
                                        std::string const& column_name)
{
  if (duckdb::ExpressionFilter::IsOptionalFilter(filter)) { return; }
  auto column_ref = duckdb::make_uniq<duckdb::BoundReferenceExpression>(column_type, 0);
  auto expression = filter.ToExpression(*column_ref);
  if (sirius::ast::from_duckdb(*expression) == nullptr) {
    throw duckdb::NotImplementedException("Unsupported filter predicate on column '" + column_name +
                                          "' (falling back to CPU): " + expression->ToString());
  }
}

// True when the MVCC-blind disk-native read of @p table would not reproduce this
// transaction's view of it: rows the last checkpoint did not write (transaction-local
// appends, transient segments), rows it deleted that the image still carries, or
// in-memory update chains. Every physical column is walked, so a projection-free scan is
// covered too. Walks every row group, so call it only where a scan is about to be
// refused anyway (see #1160).
[[nodiscard]] bool diverges_from_checkpointed_image(duckdb::ClientContext& context,
                                                    duckdb::DuckTableEntry& table)
{
  auto& storage = table.GetStorage();
  if (duckdb::LocalStorage::Get(context, storage.GetAttached()).GetStorage(storage)) {
    return true;
  }
  std::vector<duckdb::storage_t> all_columns(storage.ColumnCount());
  std::iota(all_columns.begin(), all_columns.end(), static_cast<duckdb::storage_t>(0));
  if (sirius::op::scan::any_uncheckpointed_appends(storage, all_columns)) { return true; }
  auto& transaction = duckdb::DuckTransaction::Get(context, table.ParentCatalog());
  return sirius::op::scan::check_native_read_mvcc_state(
           storage, all_columns, duckdb::TransactionData(transaction)) !=
         sirius::op::scan::native_read_mvcc_state::exact;
}

}  // namespace

duckdb::unique_ptr<duckdb::TableFilterSet> create_table_filter_set(
  duckdb::TableFilterSet& table_filters, const duckdb::vector<duckdb::ColumnIndex>& column_ids)
{
  // V2 filter indexes already address column_ids, including multi-column references.
  auto table_filter_set = table_filters.Copy();
  for (auto const& entry : *table_filter_set) {
    if (entry.GetIndex().GetIndex() >= column_ids.size()) {
      throw duckdb::InternalException("Table filter index is outside scan columns");
    }
  }

  return table_filter_set;
}

op::scan::pre_capture_result registered_iceberg_decline_reason(duckdb::LogicalGet& op,
                                                               duckdb::ClientContext& context,
                                                               scan_contract_provenance& provenance)
{
  op::scan::pre_capture_result result;
  result.decline = iceberg_gpu_scan_decline_reason(op,
                                                   context,
                                                   result.cost.delete_preparation_time_us,
                                                   result.inventory,
                                                   result.row_lineage,
                                                   provenance.injections.iceberg_discovery);
  return result;
}

sirius::op::scan::scan_contract_id sirius_physical_plan_generator::allocate_stream_contract(
  duckdb::LogicalGet& op, duckdb::vector<duckdb::ColumnIndex> column_ids, std::string profile)
{
  auto view = std::make_shared<sirius::op::scan::bound_read_view const>(
    sirius::op::scan::capture_bound_read_view(op, context));
  sirius::op::scan::column_requirements columns;
  columns.column_ids = std::move(column_ids);
  sirius::op::scan::materializer_contract_identity materializer{
    sirius::op::scan::materializer_kind::stream, std::move(profile)};
  auto const contract_id =
    sirius::op::scan::allocate_scan_contract(*read_views,
                                             contract_provenance.window_id,
                                             contract_provenance.finalize_generation,
                                             next_scan_node_id++,
                                             std::move(view),
                                             std::move(columns),
                                             {},
                                             std::move(materializer),
                                             op.returned_types,
                                             op.table_index.index);
  sirius::op::scan::certification_result result;
  result.verdict = sirius::op::scan::eligibility_verdict::supported;
  read_views->record_verdict(contract_id, result);
  return contract_id;
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_streaming_source_plan(duckdb::LogicalGet& op)
{
  auto const* bind = dynamic_cast<sirius::exec::stream_source_bind_data const*>(op.bind_data.get());
  if (bind == nullptr) {
    throw duckdb::InternalException("sirius_stream_source is missing its stream bind data");
  }

  auto catalog        = sirius::exec::catalog_for(context);
  auto const& binding = catalog->get(bind->stream_id);

  // Projection pushdown is off; a narrowed column list here would disagree with the binder.
  auto column_ids = op.GetColumnIds();
  if (column_ids.size() != binding.types.size()) {
    throw duckdb::NotImplementedException(
      "sirius_stream_source: column projection into a stream read is not supported (stream "
      "declares %llu columns, plan requests %llu)",
      static_cast<unsigned long long>(binding.types.size()),
      static_cast<unsigned long long>(column_ids.size()));
  }

  auto const contract_id = allocate_stream_contract(op, op.GetColumnIds(), "sirius.stream.v1");
  auto source =
    duckdb::make_uniq<sirius::op::sirius_physical_streaming_source>(binding.types,
                                                                    op.EstimateCardinality(context),
                                                                    binding.repository,
                                                                    binding.expected_senders,
                                                                    read_views,
                                                                    contract_id);

  // GPU admission sizes the stream from the declared count; the cardinality above is one row
  // for a stream that declared none.
  source->set_declared_rows(binding.estimated_rows);

  // Plan owns op; catalog.built back-pointer for session registration.
  catalog->set_built(bind->stream_id, source.get());
  return source;
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_generator_plan(duckdb::LogicalGet& op)
{
  auto const* bind =
    dynamic_cast<sirius::op::scan::generator::GenerateFunctionData const*>(op.bind_data.get());
  if (bind == nullptr) {
    throw duckdb::InternalException("sirius_generate is missing its generator bind data");
  }
  auto const& spec = bind->spec;

  if (op.returned_types.size() != spec.columns.size()) {
    throw duckdb::InternalException("sirius_generate: bound schema disagrees with its spec");
  }
  // The binder lists only the columns the query references, even with projection pushdown
  // off. The source generates exactly those, in that order; each keeps the values it has in the
  // full spec because it is drawn with its index in the spec.
  auto column_ids = op.GetColumnIds();
  if (column_ids.empty()) {
    // Nothing is referenced and no output type is resolved yet (LogicalGet::ResolveTypes would
    // name column 0): only the row count matters, so generate the cheapest column.
    std::size_t narrowest = 0;
    for (std::size_t column = 1; column < spec.columns.size(); ++column) {
      if (sirius::op::scan::generator::estimated_row_bytes(spec, {column}) <
          sirius::op::scan::generator::estimated_row_bytes(spec, {narrowest})) {
        narrowest = column;
      }
    }
    column_ids.emplace_back(narrowest);
  }
  std::vector<std::size_t> output_columns;
  duckdb::vector<duckdb::LogicalType> output_types;
  output_columns.reserve(column_ids.size());
  for (auto const& column_id : column_ids) {
    if (column_id.IsVirtualColumn()) {
      throw duckdb::NotImplementedException("sirius_generate has no virtual columns");
    }
    auto const column = column_id.GetPrimaryIndex();
    if (column >= spec.columns.size()) {
      throw duckdb::InternalException("sirius_generate: column index is outside its spec");
    }
    output_columns.push_back(column);
    output_types.push_back(op.returned_types[column]);
  }

  // The generator reuses the stream materializer kind; the profile tells the two apart.
  auto const contract_id = allocate_stream_contract(op, column_ids, "sirius.generate.v1");
  // Exact: bind rejected a product that overflows.
  return duckdb::make_uniq<sirius::op::sirius_physical_generator>(
    sirius::from_duckdb_vec(output_types),
    spec,
    std::move(output_columns),
    spec.num_batches * spec.rows_per_batch,
    read_views,
    contract_id);
}

duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> extract_unpushed_scan_filters(
  duckdb::LogicalGet const& op, duckdb::TableFilterSet& table_filters)
{
  if (!op.function.supports_pushdown_type) { return {}; }
  auto const& column_ids     = op.GetColumnIds();
  auto const& projection_ids = op.projection_ids;
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> select_list;
  duckdb::unordered_set<std::size_t> to_remove;
  for (auto& entry : table_filters) {
    auto column_id = column_ids[entry.GetIndex()].GetPrimaryIndex();
    auto& type     = op.returned_types[column_id];

    // If the table function doesn't support pushdown for this column type,
    // create a separate filter operator for it
    if (!op.function.supports_pushdown_type(*op.bind_data, column_id)) {
      auto const pos = std::find(projection_ids.begin(), projection_ids.end(), entry.GetIndex());
      if (!projection_ids.empty() && pos == projection_ids.end()) {
        throw duckdb::InternalException("Filter column is missing from the scan projection");
      }
      std::size_t column_id_filter = projection_ids.empty()
                                       ? entry.GetIndex().GetIndex()
                                       : static_cast<std::size_t>(pos - projection_ids.begin());
      auto column = duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, column_id_filter);
      select_list.push_back(entry.Filter().ToExpression(*column));
      to_remove.insert(entry.GetIndex());
    }
  }
  for (auto& col : to_remove) {
    table_filters.RemoveFilterByColumnIndex(duckdb::ProjectionIndex(col));
  }
  return select_list;
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalGet& op)
{
  if (op.has_pushed_projection) {
    throw duckdb::NotImplementedException(
      "Expressions pushed into a scan are not supported in Sirius");
  }
  auto column_ids = op.GetColumnIds();
  for (auto const& column : column_ids) {
    if (column.IsPushdownExtract()) {
      throw duckdb::NotImplementedException(
        "Nested field extraction pushed into a scan is not supported in Sirius");
    }
  }

  auto const lookup  = lookup_connector_classified(op, context);
  auto const* source = lookup.entry;
  if (!source) {
    if (read_views->record_declined_lookup(op, lookup.decline)) {
      auto state = context.registered_state
                     ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                     : nullptr;
      if (state) {
        sirius::op::scan::eligibility_certificate refusal;
        auto const& record = read_views->declined_lookups().at(op.table_index.index);
        refusal.verdict    = record.verdict;
        refusal.reason     = record.reason;
        state->record_scan_certification(refusal);
        state->record_semantic_decline(refusal.reason);
      }
    }
    throw duckdb::NotImplementedException(
      "Table function '%s' is not supported in Sirius (unverified callbacks, overload or bind "
      "data)",
      op.function.GetName().GetIdentifierName());
  }

  // An iceberg table's data files are parquet, and `iceberg_scan` binds them into the same
  // MultiFileBindData `read_parquet` uses, so the parquet ingestible reads them as-is; the
  // iceberg ingestible then applies positional deletes, deletion vectors and planned equality
  // deletes to each decoded batch. Reading a table whose deletes could not be planned as plain
  // parquet would silently return rows the table logically deleted — so refuse here, where
  // NotImplementedException is the established CPU-fallback signal.
  //
  // The pre-capture check retains today's order, before residency and view capture.
  // A marked scan is recorded in L0; S1.4 makes that a two-pass operation.
  auto pre_capture    = source->decline_reason
                          ? source->decline_reason(op, context, contract_provenance)
                          : sirius::op::scan::pre_capture_result{};
  auto marked_decline = std::move(pre_capture.decline);
  if (marked_decline && !contract_provenance.first_pre_decline) {
    contract_provenance.first_pre_decline = std::pair{marked_decline->reason, marked_decline->text};
  }

  auto sirius_state = context.registered_state
                        ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                        : nullptr;

  // Resolved once for this plan against the connection being planned for, so the parquet
  // identity probe and the residency gate below cannot disagree about which carriers are on.
  bool const compressed_materialization_on = duckdb::compressed_materialization_enabled(context);
  bool const dictionary_carrier_on         = duckdb::dictionary_carrier_enabled(context);

  // One pinned-entry probe per scan: the compressed-materialization residency gate and
  // the seq_scan MVCC cache-or-CPU guard below share the result. The parquet identity
  // feeds only the gate, so its file resolution runs only when a carrier setting is on.
  // Both probes are OWNING: the shared_ptr holds the entry alive across the guards below, so a
  // concurrent UNPIN on another connection cannot invalidate it mid-check. `pinned` is the
  // shared raw view over whichever probe matched.
  std::shared_ptr<sirius::scan_manager::pinned_entry const> pinned_owner;
  sirius::scan_manager::pinned_entry const* pinned = nullptr;
  bool serves_insert_deltas                        = false;
  if (!marked_decline && sirius_state && op.function.GetName() == "seq_scan") {
    auto* bind = dynamic_cast<duckdb::TableScanBindData*>(op.bind_data.get());
    if (bind != nullptr && bind->table.IsDuckTable()) {
      auto& table        = bind->table.Cast<duckdb::DuckTableEntry>();
      auto& scan_manager = sirius_state->get_scan_manager();
      auto const catalog = table.ParentCatalog().GetName().GetIdentifierName();
      auto const& schema = table.ParentSchema().name.GetIdentifierName();
      sirius::duckdb_table_identity const identity{table.oid,
                                                   table.GetStorage().GetRowGroupCollection()};
      pinned_owner = scan_manager.find_pinned_entry_for_duckdb_table(
        catalog, schema, table.name.GetIdentifierName(), identity, &column_ids, &op.returned_types);
      pinned = pinned_owner.get();
      // A same-name pin for an older table cannot serve this scan, and the disk-native
      // read behind it is MVCC-blind, so it may still hold the dropped table's image or
      // this table's deleted rows.
      if (pinned == nullptr) {
        auto const superseded = scan_manager.pinned_entry_name_for_superseded_duckdb_table(
          catalog, schema, table.name.GetIdentifierName(), identity);
        if (superseded && diverges_from_checkpointed_image(context, table)) {
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' was dropped and recreated (or altered) after "
            "pin_table, so pinned entry '%s' holds a different table, and this table has "
            "diverged from its last-checkpointed image, which is all the disk-native read "
            "sees. Run CHECKPOINT, or CALL unpin_table('%s') and pin_table again",
            table.name,
            *superseded,
            *superseded);
        }
      }
      // Rows beyond the pinned prefix serve as insert-delta splits, decoded fresh at native
      // width. A narrow sidecar over them would pay per-batch exact-range verification and, on
      // an out-of-range inserted value, fail the query over to the CPU fallback — so the
      // residency gate below installs no narrow targets for a delta-serving scan. Entry chunks
      // and their storage metadata are untouched by deltas. See issue ticket #1311.
      if (pinned != nullptr && pinned->mvcc != nullptr &&
          static_cast<std::size_t>(table.GetStorage().GetTotalRows()) > pinned->mvcc->n_cache()) {
        serves_insert_deltas = true;
      }
    }
  } else if (!marked_decline && sirius_state &&
             (compressed_materialization_on || dictionary_carrier_on)) {
    auto const files = resolve_parquet_scan_file_paths(
      op.function.GetName().GetIdentifierName(), op.bind_data.get(), op.parameters);
    if (!files.empty()) {
      pinned_owner = sirius_state->get_scan_manager().find_pinned_entry_for_parquet_files(files);
      pinned       = pinned_owner.get();
    }
  }

  auto physical_types            = scan_physical_schema(op,
                                             sirius_state.get(),
                                             compressed_materialization_on,
                                             dictionary_carrier_on,
                                             column_ids,
                                             serves_insert_deltas ? nullptr : pinned);
  bool source_dictionary_sidecar = false;
  if (physical_types.empty() && pinned == nullptr && !marked_decline && sirius_state &&
      dictionary_carrier_on) {
    auto const eligible = source_dictionary_columns(context, op, column_ids);
    if (!eligible.empty()) {
      physical_types            = source_dictionary_schema(op, column_ids, eligible);
      source_dictionary_sidecar = !physical_types.empty();
    }
  }

  if (!op.children.empty()) {
    throw duckdb::NotImplementedException("Table Input Output functions are not supported yet");
  }

  if (!op.projected_input.empty()) {
    throw duckdb::InternalException(
      "LogicalGet::project_input can only be set for table-in-out functions");
  }

  // STREAMING_SOURCE leaf: fragment-declared repo + senders, not a file scan.
  if (op.function.GetName() == sirius::exec::kStreamSourceFunctionName) {
    return create_streaming_source_plan(op);
  }

  // GENERATOR leaf: synthetic data produced on the GPU from the bound spec, not a file scan.
  if (op.function.GetName() == sirius::op::scan::generator::kGenerateFunctionName) {
    return create_generator_plan(op);
  }

  // Plan-time probe for the duckdb-native seq_scan path: strings at/over
  // StringUncompressed::GetStringBlockLimit (a per-value limit) live in overflow
  // blocks the GPU string decoder cannot resolve. Refuse HERE, where the throw still
  // becomes a clean CPU fallback — the walker's refusal at pipeline conversion
  // surfaces as a mid-query error with none. Conservative for DICT_FSST, which
  // inlines strings up to 16 KiB (see prepare_duckdb_native_walk).
  if (op.function.GetName() == "seq_scan" && op.bind_data) {
    auto* table_scan_bind = dynamic_cast<duckdb::TableScanBindData*>(op.bind_data.get());
    if (table_scan_bind != nullptr && table_scan_bind->table.IsDuckTable()) {
      auto& table   = table_scan_bind->table.Cast<duckdb::DuckTableEntry>();
      auto& storage = table.GetStorage();
      auto const block_size =
        storage.GetAttached().GetStorageManager().GetBlockManager().GetBlockSize();
      auto const overflow_limit = duckdb::StringUncompressed::GetStringBlockLimit(block_size);
      for (auto const& col_idx : column_ids) {
        if (!col_idx.HasPrimaryIndex() || col_idx.IsRowIdColumn() || col_idx.IsVirtualColumn() ||
            col_idx.IsEmptyColumn()) {
          continue;
        }
        auto const primary = col_idx.GetPrimaryIndex();
        if (primary >= op.returned_types.size() ||
            op.returned_types[primary].id() != duckdb::LogicalTypeId::VARCHAR) {
          continue;
        }
        auto stats = table.GetStatistics(context, primary);
        if (!stats || !duckdb::StringStats::HasMaxStringLength(*stats) ||
            duckdb::StringStats::MaxStringLength(*stats) >= overflow_limit) {
          auto text = duckdb::Exception::ConstructMessage(
            "duckdb-native scan: varchar column %llu may contain strings at/over the "
            "overflow-block limit (%llu bytes); overflow strings are not GPU-decodable",
            static_cast<unsigned long long>(primary),
            static_cast<unsigned long long>(overflow_limit));
          marked_decline = pre_decline{
            scan_verdict::unsupported, scan_reason::native_varchar_overflow, std::move(text)};
          if (!contract_provenance.first_pre_decline) {
            contract_provenance.first_pre_decline =
              std::pair{marked_decline->reason, marked_decline->text};
          }
          break;
        }
      }

      // Sentinel columns (rowid/virtual/empty/field) have no storage backing,
      // which makes a pin unservable for this scan.
      bool has_unservable_column = false;
      for (auto const& col_idx : column_ids) {
        if (!col_idx.HasPrimaryIndex() || col_idx.IsRowIdColumn() || col_idx.IsVirtualColumn() ||
            col_idx.IsEmptyColumn()) {
          has_unservable_column = true;
          break;
        }
      }

      // Plan and serve must judge recorded types against the scan's the same way. Treat a
      // mismatched pin as unpinned so the fresh disk path remains available.
      if (pinned != nullptr && pinned->mvcc != nullptr &&
          sirius::scan_manager::pinned_native_types_match_columns(
            *pinned, column_ids, op.returned_types)) {
        // Cache-or-CPU guards: while this table is MVCC-pinned, a GPU plan
        // either serves exactly from the pinned cache (DELETE keep-masks) or is
        // refused HERE, where the throw still becomes a clean CPU fallback. The
        // disk-native path is MVCC-blind, and the pin's checkpoint suppression
        // makes its snapshot increasingly stale — so scans the pin cannot serve
        // never fall through to it.

        // (a) snapshot-too-old: this transaction opened before the pin, so
        // the cache's base image is from its future.
        auto const start_time =
          duckdb::DuckTransaction::Get(context, table.ParentCatalog()).start_time;
        if (start_time < pinned->mvcc->v_base) {
          throw duckdb::NotImplementedException(
            "duckdb-native scan: transaction snapshot (%llu) predates the pinned cache "
            "snapshot (%llu) for table '%s'",
            static_cast<unsigned long long>(start_time),
            static_cast<unsigned long long>(pinned->mvcc->v_base),
            table.name.GetIdentifierName());
        }
        // (b) transaction-local appends: rows in this transaction's
        // LocalStorage live outside the table's segment trees, so neither the
        // cache nor the insert delta can serve them. Committed rows beyond
        // the pinned prefix are served by the prepare-time insert-delta job,
        // masked to this snapshot's visibility.
        if (duckdb::LocalStorage::Get(context, storage.GetAttached()).GetStorage(storage)) {
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' has uncommitted appends in this transaction; "
            "transaction-local inserts are not served from the cache",
            table.name.GetIdentifierName());
        }
        bool pin_serves = !has_unservable_column;
        if (pin_serves && !column_ids.empty()) {
          pin_serves = !pinned->cache_info.column_projection_for(column_ids).empty();
        }
        if (!pin_serves) {
          // (d) column-mismatch: the scan would fall through to the MVCC-blind
          // disk-native read, so it always declines. The disabled clean-table
          // relaxation below lets a table that provably matches its
          // last-checkpointed image fall through instead (#1160).
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' is MVCC-pinned and the pin cannot serve the "
            "requested columns",
            table.name.GetIdentifierName());
        }
        // Every guard passed, so the pinned entry serves this scan.
#if 0
        // Disabled — these guards walk every row group of the table at plan
        // time, per query. With this block off, (d) above has no clean-table
        // relaxation. The update-chain branch is redundant because UPDATE
        // statements on pinned tables are rejected before execution; direct
        // UPDATE serving remains out of scope here (#1162).
        auto const n_cache = pinned->mvcc->n_cache();
        std::vector<duckdb::storage_t> projected;
        for (auto const& col_idx : column_ids) {
          if (col_idx.HasPrimaryIndex() && !col_idx.IsRowIdColumn() &&
              !col_idx.IsVirtualColumn() && !col_idx.IsEmptyColumn()) {
            projected.push_back(col_idx.GetPrimaryIndex());
          }
        }
        if (!pin_serves) {
          // (d) column-mismatch: the scan falls through to the disk-native
          // read, so it must pass the same exactness check as an unpinned
          // scan. Guards (a)/(b) already excluded post-pin inserts and
          // transaction-local appends.
          auto& txn = duckdb::DuckTransaction::Get(context, table.ParentCatalog());
          if (sirius::op::scan::check_native_read_mvcc_state(
                storage, projected, duckdb::TransactionData(txn)) !=
              sirius::op::scan::native_read_mvcc_state::exact) {
            throw duckdb::NotImplementedException(
              "duckdb-native scan: table '%s' is MVCC-pinned, the pin cannot serve the "
              "requested columns, and the table has diverged from its last-checkpointed "
              "image",
              table.name.GetIdentifierName());
          }
        } else if (sirius::op::scan::any_update_chains(storage, projected, n_cache)) {
          // (c) update-present on a column the cache would serve: update
          // chains version values in place, invisibly to the DELETE
          // keep-masks — the cached values would be stale.
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' has in-memory update chains on a scanned "
            "column; updated values are not served from the cache",
            table.name.GetIdentifierName());
        }
#endif
      }
#if 0
      // Disabled — plan-time MVCC guards for duckdb-native scans of unpinned
      // tables: the exactness walk touches every row group of the table, per
      // query; #1160 tracks running it from the scan manager at execution
      // time instead. With this block off, the disk-native read of an
      // unpinned table is MVCC-blind (#1143): uncheckpointed deletes and
      // update chains are served silently, and committed-but-uncheckpointed
      // inserts fail loudly at execution.
      if (pinned == nullptr || pinned->mvcc == nullptr) {
        // No MVCC-pinned cache for this table: the plan is the disk-native
        // read, which applies no visibility filtering — refuse any state it
        // would misread HERE, where the throw still becomes a clean CPU
        // fallback. Residual race: a row committing between this check and
        // the scan's metadata capture is read unmasked; the prepare-time
        // keep-masks planned in #1143 close it.
        std::vector<duckdb::storage_t> projected;
        for (auto const& col_idx : column_ids) {
          if (col_idx.HasPrimaryIndex() && !col_idx.IsRowIdColumn() &&
              !col_idx.IsVirtualColumn() && !col_idx.IsEmptyColumn()) {
            projected.push_back(col_idx.GetPrimaryIndex());
          }
        }
        if (duckdb::LocalStorage::Get(context, storage.GetAttached()).GetStorage(storage)) {
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' has uncommitted appends in this transaction; "
            "the disk-native read cannot see transaction-local rows",
            table.name.GetIdentifierName());
        }
        auto& txn = duckdb::DuckTransaction::Get(context, table.ParentCatalog());
        switch (sirius::op::scan::check_native_read_mvcc_state(
          storage, projected, duckdb::TransactionData(txn))) {
          case sirius::op::scan::native_read_mvcc_state::has_update_chains:
            throw duckdb::NotImplementedException(
              "duckdb-native scan: table '%s' has in-memory update chains on a scanned "
              "column; the disk-native read would return stale values",
              table.name.GetIdentifierName());
          case sirius::op::scan::native_read_mvcc_state::has_invisible_rows:
            throw duckdb::NotImplementedException(
              "duckdb-native scan: table '%s' has rows not visible to this transaction "
              "(uncheckpointed deletes or in-flight inserts); the disk-native read is "
              "MVCC-blind",
              table.name.GetIdentifierName());
          case sirius::op::scan::native_read_mvcc_state::exact: break;
        }
      }
#endif
    }
  }

  duckdb::unique_ptr<duckdb::TableFilterSet> table_filters;
  if (op.table_filters.HasFilters() || op.table_filters.HasMultiColumnFilters()) {
    table_filters = create_table_filter_set(op.table_filters, column_ids);
    // Predicates pushed into table_filters bypass the LogicalFilter guard —
    // reject nested columns here too (e.g. `WHERE items IS NULL`).
    for (auto const& entry : *table_filters) {
      auto const column_id      = column_ids[entry.GetIndex()].GetPrimaryIndex();
      auto const virtual_column = op.virtual_columns.find(column_id);
      if (virtual_column != op.virtual_columns.end()) {
        reject_nested_column_type(virtual_column->second.type,
                                  virtual_column->second.name.GetIdentifierName(),
                                  "a filter predicate");
        reject_untranslatable_table_filter(entry.Filter(),
                                           virtual_column->second.type,
                                           virtual_column->second.name.GetIdentifierName());
      } else if (column_id < op.returned_types.size()) {
        auto const column_name = column_id < op.names.size()
                                   ? op.names[column_id].GetIdentifierName()
                                   : std::to_string(column_id);
        reject_nested_column_type(op.returned_types[column_id], column_name, "a filter predicate");
        reject_untranslatable_table_filter(
          entry.Filter(), op.returned_types[column_id], column_name);
      }
    }
  }

  if (table_filters) {
    auto const* multi_file = dynamic_cast<duckdb::MultiFileBindData const*>(op.bind_data.get());
    for (auto const& filter : table_filters->GetMultiColumnFilters()) {
      auto const& expression =
        duckdb::ExpressionFilter::GetExpressionFilter(*filter, "scan planning");
      for (auto index : expression.column_indexes) {
        if (index.GetIndex() >= column_ids.size()) {
          throw duckdb::InternalException("Multi-column filter index is outside scan columns");
        }
        auto const primary = column_ids[index].GetPrimaryIndex();
        if (!duckdb::ExpressionFilter::IsOptionalFilter(expression)) {
          if (multi_file) {
            for (auto const& partition : multi_file->reader_bind.hive_partitioning_indexes) {
              if (partition.index == primary) {
                throw duckdb::NotImplementedException(
                  "Multi-column scan predicates on Hive partition columns are not supported in "
                  "Sirius");
              }
            }
          }
        }
        if (primary < op.returned_types.size()) {
          auto const column_name = primary < op.names.size() ? op.names[primary].GetIdentifierName()
                                                             : std::to_string(primary);
          reject_nested_column_type(op.returned_types[primary], column_name, "a filter predicate");
        }
      }
      if (!duckdb::ExpressionFilter::IsOptionalFilter(expression) &&
          sirius::ast::from_duckdb(*expression.expr) == nullptr) {
        throw duckdb::NotImplementedException(
          "Unsupported multi-column scan predicate (falling back to CPU): %s",
          expression.expr->ToString());
      }
    }
  }

  if (op.function.dependency) { op.function.dependency(dependencies, op.bind_data.get()); }

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> filter;
  auto& projection_ids = op.projection_ids;

  // With FILTER_PUSHDOWN enabled, filters from WHERE clauses are pushed into table_filters.
  // Since we don't pass filters to the DuckDB table function (they're applied by Sirius),
  // we need to ensure all filter columns are included in BOTH column_ids and projection_ids.
  // Empty projection_ids means all column_ids are already read and emitted.
  // Do not turn that into an explicit projection containing only filter columns.

  // Save the original types before we modify projection_ids, because modifying projection_ids
  // might affect the types when we call ResolveOperatorTypes()
  duckdb::vector<duckdb::LogicalType> original_types = op.types;
  auto const projected_output_count                  = original_types.size();

  if (table_filters && !projection_ids.empty()) {
    auto include_column = [&](duckdb::ProjectionIndex index) {
      if (index.GetIndex() >= column_ids.size()) {
        throw duckdb::InternalException("Table filter index is outside scan columns");
      }
      if (std::find(projection_ids.begin(), projection_ids.end(), index) == projection_ids.end()) {
        projection_ids.push_back(index);
      }
    };
    for (auto const& entry : *table_filters) {
      include_column(entry.GetIndex());
    }
    for (auto const& filter : table_filters->GetMultiColumnFilters()) {
      auto const& expr_filter =
        duckdb::ExpressionFilter::GetExpressionFilter(*filter, "scan projection");
      for (auto const index : expr_filter.column_indexes) {
        include_column(index);
      }
    }
  }

  // Handle cases where table function doesn't support pushdown for specific column types
  if (table_filters && op.function.supports_pushdown_type) {
    auto select_list = extract_unpushed_scan_filters(op, *table_filters);

    if (!select_list.empty()) {
      duckdb::vector<duckdb::LogicalType> filter_types;
      for (auto& c : projection_ids) {
        auto column_id = column_ids[c].GetPrimaryIndex();
        filter_types.push_back(op.returned_types[column_id]);
      }
      // sirius_physical_filter owns a single expression; AND-merge predicates when there are many.
      duckdb::unique_ptr<duckdb::Expression> combined;
      if (select_list.size() > 1) {
        auto conjunction = duckdb::make_uniq<duckdb::BoundConjunctionExpression>(
          duckdb::ExpressionType::CONJUNCTION_AND);
        for (auto& expr : select_list) {
          conjunction->GetChildrenMutable().push_back(std::move(expr));
        }
        combined = std::move(conjunction);
      } else {
        combined = std::move(select_list[0]);
      }
      auto unpushed =
        duckdb::make_uniq<sirius::op::sirius_physical_filter>(sirius::from_duckdb_vec(filter_types),
                                                              sirius::ast::from_duckdb(*combined),
                                                              op.estimated_cardinality);
      // These are table filters of the scan, which DuckDB runs in an order of its own.
      unpushed->is_filter_set = true;
      filter                  = std::move(unpushed);
    }
  }
  op.ResolveOperatorTypes();
  auto source_names = scan_source_names(op);
  // create the table scan node
  if (!op.function.projection_pushdown) {
    // function does not support projection pushdown
    auto node = duckdb::make_uniq<sirius::op::sirius_physical_table_scan>(
      sirius::from_duckdb_vec(op.returned_types),
      op.function,
      std::move(op.bind_data),
      sirius::from_duckdb_vec(op.returned_types),
      column_ids,
      duckdb::vector<duckdb::column_t>(),
      std::move(source_names),
      std::move(table_filters),
      op.estimated_cardinality,
      std::move(op.extra_info),
      std::move(op.parameters),
      std::move(op.virtual_columns),
      projected_output_count,
      op.returned_types);
    node->named_parameters = std::move(op.named_parameters);
    planned_scan_sources.insert_or_assign(node.get(), &op);
    node->read_views                   = read_views;
    node->scan_node_id                 = next_scan_node_id++;
    node->table_index                  = op.table_index.index;
    node->contract_window_id           = contract_provenance.window_id;
    node->contract_finalize_generation = contract_provenance.finalize_generation;
    node->host_export_available        = contract_provenance.host_export_available;
    node->delete_preparation_time_us   = pre_capture.cost.delete_preparation_time_us;
    node->pre_declined                 = marked_decline;
    node->delete_inventory             = std::move(pre_capture.inventory);
    node->row_lineage                  = std::move(pre_capture.row_lineage);
    // first check if an additional projection is necessary
    if (column_ids.size() == op.returned_types.size()) {
      bool projection_necessary = false;
      for (std::size_t i = 0; i < column_ids.size(); i++) {
        if (column_ids[i].GetPrimaryIndex() != i) {
          projection_necessary = true;
          break;
        }
      }
      if (!projection_necessary) {
        // a projection is not necessary if all columns have been requested in-order
        // in that case we just return the node
        if (filter) {
          filter->children.push_back(std::move(node));
          return filter;
        }
        return std::move(node);
      }
    }
    // push a projection on top that does the projection
    duckdb::vector<duckdb::LogicalType> types;
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> expressions;
    for (std::size_t i = 0; i < column_ids.size(); ++i) {
      auto& column_id = column_ids[i];
      if (column_id.IsVirtualColumn()) {
        throw duckdb::NotImplementedException("Virtual columns require projection pushdown");
      } else {
        auto col_id = column_id.GetPrimaryIndex();
        auto type   = op.returned_types[col_id];
        types.push_back(type);
        // The Sirius scan emits exactly the column_ids columns, in order, at
        // positions 0..M-1 (build_scan_plan with empty projection_ids) — unlike
        // DuckDB's native full-width scan this branch was modeled on.  So
        // reference the column by its position i in the scan output, not by its
        // original parquet index col_id, which can exceed the M-column width.
        expressions.push_back(duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, i));
      }
    }
    duckdb::unique_ptr<sirius::op::sirius_physical_operator> scan_child;
    if (filter) {
      filter->children.push_back(std::move(node));
      scan_child = std::move(filter);
    } else {
      scan_child = std::move(node);
    }
    return push_projection(std::move(scan_child),
                           sirius::from_duckdb_vec(types),
                           translate_expressions(std::move(expressions)),
                           op.estimated_cardinality);
  }

  auto node = duckdb::make_uniq<sirius::op::sirius_physical_table_scan>(
    sirius::from_duckdb_vec(original_types),  // Use original types, not modified
    op.function,
    std::move(op.bind_data),
    scan_returned_types(op.returned_types, column_ids),
    column_ids,
    duckdb::vector<std::size_t>(op.projection_ids.begin(), op.projection_ids.end()),
    std::move(source_names),
    std::move(table_filters),
    op.estimated_cardinality,
    std::move(op.extra_info),
    std::move(op.parameters),
    std::move(op.virtual_columns),
    projected_output_count,
    original_types);
  if (!physical_types.empty() && physical_types.size() == node->types.size()) {
    node->set_physical_types(std::move(physical_types));
    node->sidecar_from_gpu_tier_pin =
      pinned != nullptr && pinned->tier == cucascade::memory::Tier::GPU;
    node->sidecar_from_source_dictionaries = source_dictionary_sidecar;
    if (sirius_state) {
      sirius_state->get_event_publisher().publish_compressed_materialization(
        sirius::event::compressed_materialization_activity::scan_sidecar_installed);
    }
  }
  node->named_parameters = std::move(op.named_parameters);
  planned_scan_sources.insert_or_assign(node.get(), &op);
  node->read_views                   = read_views;
  node->scan_node_id                 = next_scan_node_id++;
  node->table_index                  = op.table_index.index;
  node->contract_window_id           = contract_provenance.window_id;
  node->contract_finalize_generation = contract_provenance.finalize_generation;
  node->host_export_available        = contract_provenance.host_export_available;
  node->delete_preparation_time_us   = pre_capture.cost.delete_preparation_time_us;
  node->pre_declined                 = marked_decline;
  node->delete_inventory             = std::move(pre_capture.inventory);
  node->row_lineage                  = std::move(pre_capture.row_lineage);
  if (filter) {
    filter->children.push_back(std::move(node));
    return filter;
  }
  return std::move(node);
}

}  // namespace sirius::planner
