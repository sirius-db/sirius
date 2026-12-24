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

#include "planner/sirius_physical_plan_generator.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/common/type_visitor.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/query_profiler.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/parser/expression/cast_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/list.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "exchange/distributed_session.hpp"
#include "exchange/exchange_service.hpp"
#include "expression/aggregate_id.hpp"
#include "expression/ast/aggregate.hpp"
#include "expression/ast/cast.hpp"
#include "expression/ast/coalesce.hpp"
#include "expression/ast/constant.hpp"
#include "expression/ast/node.hpp"
#include "expression/ast/reference.hpp"
#include "expression/ast/utils.hpp"
#include "expression/function_id.hpp"
#include "helper/type_conversions.hpp"
#include "io/path_utils.hpp"
#include "io/s3/duckdb_secret_config.hpp"
#include "log/logging.hpp"
#include "memory/runtime_stream_pool.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/discard_copy_function.hpp"
#include "op/dynamic_filter/sirius_physical_build_filter.hpp"
#include "op/partition/consumer_partition_policy.hpp"
#include "op/scan/duckdb_native_gpu_ingestible.hpp"
#include "op/scan/iceberg_dv_preparation.hpp"
#include "op/scan/iceberg_gpu_ingestible.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/scan/sirius_physical_dynamic_filter.hpp"
#include "op/sirius_physical_column_data_scan.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_dense_count_join.hpp"
#include "op/sirius_physical_discard_sink.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_limit.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "op/sirius_physical_nested_loop_join.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_passthrough_sink.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "op/sirius_physical_sort_key_sample.hpp"
#include "op/sirius_physical_sort_partition.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "op/sirius_physical_top_n.hpp"
#include "op/sirius_physical_top_n_merge.hpp"
#include "op/sirius_physical_ungrouped_aggregate.hpp"
#include "op/sirius_physical_ungrouped_aggregate_merge.hpp"
#include "op/sirius_physical_union.hpp"
#include "op/sirius_physical_window.hpp"
#include "op/sirius_physical_window_ghost_slice.hpp"
#include "planner/build_side_choice.hpp"
#include "planner/connector_registry.hpp"
#include "planner/distributed_plan.hpp"
#include "planner/gpu_admission.hpp"
#include "planner/gpu_scan_leaf.hpp"
#include "planner/lake_scan_source.hpp"
#include "planner/mark_join_conversion.hpp"
#include "planner/sirius_plan_compressed_schema.hpp"
#include "planner/sirius_plan_projection_utils.hpp"
#include "planner/sirius_plan_sort_exchange.hpp"
#include "planner/sirius_plan_window.hpp"
#include "planner/substrait_scan_ranges.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "transparent/read_view_registry.hpp"

#include <cudf/cudf_utils.hpp>

#include <rmm/cuda_device.hpp>

#include <cucascade/io/io_context.hpp>
#include <cucascade/io/uri_parser.hpp>
#include <duckdb/common/serializer/binary_serializer.hpp>
#include <duckdb/common/serializer/memory_stream.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::planner {

std::vector<std::string> resolve_parquet_scan_file_paths(
  std::string_view function_name,
  duckdb::FunctionData const* bind_data,
  duckdb::vector<duckdb::Value> const& parameters)
{
  if (function_name == "sirius_read_parquet") {
    // Internal S3 rewrite target: its bind_data is SiriusReadParquetBindData, not
    // MultiFileBindData — the resolved URI travels in parameters[0].
    if (parameters.empty() || parameters.front().IsNull()) { return {}; }
    return {parameters.front().GetValue<std::string>()};
  }
  if (function_name == "parquet_scan" || function_name == "read_parquet" ||
      function_name == "iceberg_scan") {
    // iceberg_scan belongs here: the iceberg extension resolves its manifests into the same
    // MultiFileBindData file list read_parquet produces, which is what lets the parquet
    // ingestible read an iceberg table's data files unchanged.
    //
    // dynamic_cast (never Cast<>, which asserts/throws): an unresolvable
    // identity must degrade to empty, not fail the caller.
    auto const* multi_file_bind = dynamic_cast<duckdb::MultiFileBindData const*>(bind_data);
    if (multi_file_bind == nullptr || !multi_file_bind->file_list ||
        multi_file_bind->file_list->IsEmpty()) {
      return {};
    }
    auto files = multi_file_bind->file_list->GetAllFiles();
    std::vector<std::string> file_paths;
    file_paths.reserve(files.size());
    // The bulk snapshot owns these strings; transfer them without copying each path again.
    // The bound file list remains untouched for independent original/candidate captures.
    for (auto& file : files) {
      file_paths.push_back(std::move(file.path));
    }
    return file_paths;
  }
  return {};
}

bool is_iceberg_row_lineage_column(duckdb::column_t id, duckdb::TableColumn const& column)
{
  // The extension gives `_row_id` the row-id column id and the other an id of its own.
  return column.type == duckdb::LogicalType::BIGINT &&
         column.name.GetIdentifierName() ==
           (id == duckdb::COLUMN_IDENTIFIER_ROW_ID ? "_row_id" : "_last_updated_sequence_number");
}

op::scan::bound_row_lineage bound_file_row_lineage(duckdb::FunctionData const* bind_data)
{
  using lineage     = std::optional<op::scan::file_row_lineage>;
  auto const* bound = dynamic_cast<duckdb::MultiFileBindData const*>(bind_data);
  if (bound == nullptr || !bound->file_list)
    throw std::invalid_argument("the scan has no bound file list");
  op::scan::bound_row_lineage by_path;
  for (auto const& file : bound->file_list->GetAllFiles()) {
    auto const fail = [&](char const* what) {
      throw std::invalid_argument("data file '" + file.path + "' " + what);
    };
    // Absent or NULL reads as "not set"; anything but a non-negative integer proves nothing.
    auto const number = [&](char const* key) -> std::optional<int64_t> {
      auto const found = file.extended_info->options.find(key);
      if (found == file.extended_info->options.end() || found->second.IsNull()) return std::nullopt;
      auto const value = found->second.type().IsIntegral()
                           ? found->second.DefaultTryCastAs(duckdb::LogicalType::BIGINT)
                           : std::nullopt;
      if (!value || value->GetValue<int64_t>() < 0)
        fail("has a row-lineage property that is not a non-negative integer");
      return value->GetValue<int64_t>();
    };
    if (!file.extended_info) fail("has no Iceberg file properties");
    // 0 is the extension's mode for a committed file: a stored value, else an inherited one.
    if (number("row_lineage_mode") != 0) fail("does not read committed row lineage");
    lineage entry;
    if (auto const first_row_id = number("first_row_id")) {
      auto const sequence_number = number("sequence_number");
      if (!sequence_number) fail("has a first row id and no data sequence number");
      entry = op::scan::file_row_lineage{*first_row_id, *sequence_number};
    }
    if (auto const [seen, inserted] = by_path.emplace(file.path, entry);
        !inserted && seen->second != entry)
      fail("is listed with two row lineages");
  }
  return by_path;
}

namespace {
std::atomic<uint64_t> next_standalone_plan_generation{1};

// @p selected_paths without a `file:` scheme: stripped by the caller once, which
// names_data_file() would otherwise do for every descriptor and path.
bool descriptor_targets_selected_file(sirius::op::scan::IcebergDeleteFileEntry const& descriptor,
                                      std::vector<std::string> const& selected_paths,
                                      std::unordered_set<std::string> const& exact_data_files)
{
  auto const target = sirius::io::strip_file_scheme(descriptor.referenced_data_file);
  return std::ranges::any_of(selected_paths, [&](auto const& selected) {
    return sirius::op::scan::names_data_file(target, selected, exact_data_files);
  });
}

uint64_t reserve_standalone_plan_generation()
{
  auto const generation = next_standalone_plan_generation.fetch_add(1, std::memory_order_relaxed);
  if (generation == 0) { throw std::overflow_error("standalone plan generation space exhausted"); }
  return generation;
}

bool is_nested_logical_type(duckdb::LogicalType const& type)
{
  auto const id = type.id();
  return duckdb::StructType::IsStruct(id) || id == duckdb::LogicalTypeId::LIST ||
         id == duckdb::LogicalTypeId::MAP;
}

// Install the S3 configuration this statement resolves for @p path and record it in @p info, so
// the scan opens the file with it.
void plan_s3_config(sirius::op::scan::parquet_ingestible_table_info& info,
                    std::string const& path,
                    duckdb::ClientContext& context,
                    duckdb::SiriusContext& sirius_ctx)
{
  if (!sirius::io::s3::is_s3_path(path)) { return; }
  auto config = sirius::io::s3::resolve_duckdb_s3_secret(
    context, path, sirius_ctx.get_config().get_scan_manager_config().object_store);
  if (auto planned = sirius_ctx.get_scan_manager().install_s3_config(path, std::move(config))) {
    info.s3_configs.insert_or_assign(path, std::move(*planned));
  }
}

void install_parquet_s3_configs(sirius::op::scan::parquet_ingestible_table_info& table_info,
                                duckdb::ClientContext& context,
                                duckdb::SiriusContext* sirius_ctx)
{
  if (sirius_ctx == nullptr) { return; }
  for (auto const& path : table_info.resolved_file_paths) {
    plan_s3_config(table_info, path, context, *sirius_ctx);
  }
}

//! Insert `factory(std::move(parent.children[i]))` between `parent` and its i-th child. The
//! factory takes ownership of the original child and must return a wrapper subtree that
//! already holds the original as a descendant.
template <typename WrapperFactory>
void wrap_child(sirius::op::sirius_physical_operator& parent,
                std::size_t i,
                WrapperFactory&& factory)
{
  auto original      = std::move(parent.children[i]);
  auto wrapper       = std::forward<WrapperFactory>(factory)(std::move(original));
  parent.children[i] = std::move(wrapper);
}

//! Replace the operator at `slot` with `factory(std::move(slot))`: used for sink-wrap rewrites
//! where the original operator becomes a descendant of the wrapper that now occupies its slot.
template <typename WrapperFactory>
void wrap_above(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
                WrapperFactory&& factory)
{
  auto original = std::move(slot);
  slot          = std::forward<WrapperFactory>(factory)(std::move(original));
}

//! Attach the plan-carried byte ranges to the scan's files, claiming each file's ranges from the
//! per-plan registry. A file keeps ONE entry holding all its ranges: the bound read view requires
//! one entry per bound file. If the bind kept repeated occurrences of a ranged path, the first
//! carries the ranges and the repeats own nothing, so no row group is read twice.
void attach_byte_ranges(sirius::op::scan::parquet_ingestible_table_info& info,
                        sirius::planner::scan_byte_ranges_state& ranges)
{
  // A range of length 0 owns no row group (parquet_byte_range.hpp), and unlike (0,0) it is not a
  // whole-file read.
  static constexpr std::pair<std::uint64_t, std::uint64_t> kOwnsNothing{
    std::numeric_limits<std::uint64_t>::max(), 0};
  std::vector<std::vector<sirius::planner::scan_byte_range>> splits(
    info.resolved_file_paths.size());
  std::set<std::string> claimed;
  for (std::size_t i = 0; i < info.resolved_file_paths.size(); ++i) {
    auto const& path = info.resolved_file_paths[i];
    if (!ranges.has(path)) { continue; }
    if (claimed.insert(path).second) {
      splits[i] = ranges.claim(path);
    } else {
      splits[i] = {kOwnsNothing};
    }
  }
  info.set_splits(std::move(info.resolved_file_paths), std::move(splits));
}

//! Fill the parquet bind data from a TABLE_SCAN. Split out from
//! `build_parquet_table_info` so the iceberg path can populate the same fields into its own
//! subclass — an iceberg table's data files are parquet, so every field here applies unchanged.
void populate_parquet_schema(sirius::op::scan::parquet_ingestible_table_info& out,
                             sirius::op::sirius_physical_table_scan const& scan_op,
                             duckdb::ClientContext& context)
{
  auto* info                   = &out;
  info->returned_types         = scan_op.returned_types;
  info->column_ids             = scan_op.column_ids;
  info->projection_ids         = scan_op.projection_ids;
  info->projected_output_count = scan_op.projected_output_count;
  info->names                  = scan_op.names;
  info->virtual_columns.reserve(scan_op.virtual_columns.size());
  for (auto const& [column_id, column] : scan_op.virtual_columns) {
    std::optional<sirius::op::scan::scan_plan::parquet_virtual_column_kind> kind;
    if (column_id == duckdb::MultiFileReader::COLUMN_IDENTIFIER_FILENAME) {
      kind = sirius::op::scan::scan_plan::parquet_virtual_column_kind::FILENAME;
    } else if (column_id == duckdb::MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX) {
      kind = sirius::op::scan::scan_plan::parquet_virtual_column_kind::FILE_INDEX;
    } else if (column_id == duckdb::MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER) {
      kind = sirius::op::scan::scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER;
    } else if (scan_op.function.GetName() == "iceberg_scan" &&
               is_iceberg_row_lineage_column(column_id, column)) {
      kind =
        column_id == duckdb::COLUMN_IDENTIFIER_ROW_ID
          ? sirius::op::scan::scan_plan::parquet_virtual_column_kind::ROW_ID
          : sirius::op::scan::scan_plan::parquet_virtual_column_kind::LAST_UPDATED_SEQUENCE_NUMBER;
    }
    info->virtual_columns.push_back(sirius::op::scan::bound_virtual_column{
      column_id, column.name.GetIdentifierName(), sirius::from_duckdb(column.type), kind});
  }
  if (scan_op.function.GetName() != "sirius_read_parquet" &&
      dynamic_cast<duckdb::MultiFileBindData const*>(scan_op.bind_data.get())) {
    auto const& bind_data   = scan_op.bind_data->Cast<duckdb::MultiFileBindData>();
    info->partition_indices = bind_data.reader_bind.hive_partitioning_indexes;
    for (std::size_t p = 0; p < bind_data.types.size(); ++p) {
      if (bind_data.types[p].id() == duckdb::LogicalTypeId::SQLNULL) {
        info->always_null_primary_indices.push_back(p);
      }
    }
    // Legacy options use ordinary schema positions; normalize them here.
    auto add_legacy_virtual = [&](duckdb::idx_t primary_idx,
                                  sirius::op::scan::scan_plan::parquet_virtual_column_kind kind) {
      if (primary_idx >= scan_op.names.size() || primary_idx >= scan_op.returned_types.size()) {
        return;
      }
      auto const id     = static_cast<duckdb::column_t>(primary_idx);
      auto const exists = std::any_of(info->virtual_columns.begin(),
                                      info->virtual_columns.end(),
                                      [id](auto const& column) { return column.column_id == id; });
      if (!exists) {
        info->virtual_columns.push_back(sirius::op::scan::bound_virtual_column{
          id, scan_op.names[primary_idx], scan_op.returned_types[primary_idx], kind});
      }
    };
    if (bind_data.reader_bind.filename_idx.IsValid() &&
        bind_data.reader_bind.filename_idx.GetIndex() !=
          duckdb::MultiFileReader::COLUMN_IDENTIFIER_FILENAME) {
      add_legacy_virtual(bind_data.reader_bind.filename_idx.GetIndex(),
                         sirius::op::scan::scan_plan::parquet_virtual_column_kind::FILENAME);
    }
    // Read the option from the bind callback. Inferring it from initial_reader is ambiguous with a
    // physical column carrying Iceberg's ordinal field id, and initial_reader is absent for
    // explicit schema= binds.
    bool legacy_file_row_number = false;
    if (scan_op.function.get_bind_info) {
      duckdb::TableFunctionGetBindInfoInput input(context, scan_op.bind_data.get());
      auto bind_info         = scan_op.function.get_bind_info(input);
      auto const option      = bind_info.options.find("file_row_number");
      legacy_file_row_number = option != bind_info.options.end() && option->second.GetValue<bool>();
    }
    if (legacy_file_row_number) {
      auto const output = std::find(scan_op.names.begin(), scan_op.names.end(), "file_row_number");
      if (output != scan_op.names.end()) {
        add_legacy_virtual(
          static_cast<duckdb::idx_t>(output - scan_op.names.begin()),
          sirius::op::scan::scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER);
      }
    }
  }
}

//! The size the bound file list holds for each of @p paths: a glob lists a file with the size
//! its directory entry had. Empty when the list is not @p paths, file by file; nullopt for a
//! file listed without a size.
std::vector<std::optional<std::uint64_t>> listed_file_bytes(duckdb::FunctionData const* bind_data,
                                                            std::vector<std::string> const& paths)
{
  auto const* multi_file_bind = dynamic_cast<duckdb::MultiFileBindData const*>(bind_data);
  if (multi_file_bind == nullptr || !multi_file_bind->file_list) { return {}; }
  auto const files = multi_file_bind->file_list->GetAllFiles();
  if (files.size() != paths.size()) { return {}; }
  std::vector<std::optional<std::uint64_t>> bytes(files.size());
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (files[i].path != paths[i]) { return {}; }
    duckdb::idx_t size = 0;
    if (files[i].extended_info && files[i].extended_info->TryGetOption("file_size", size)) {
      bytes[i] = size;
    }
  }
  return bytes;
}

void populate_parquet_table_info(sirius::op::scan::parquet_ingestible_table_info& out,
                                 sirius::op::sirius_physical_table_scan& scan_op,
                                 const sirius::operator_params& op_params,
                                 duckdb::ClientContext& context)
{
  populate_parquet_schema(out, scan_op, context);
  auto* info          = &out;
  info->table_filters = std::move(scan_op.table_filters);
  auto resolved_file_paths =
    scan_op.contract_file_paths.empty()
      ? resolve_parquet_scan_file_paths(scan_op.function.GetName().GetIdentifierName(),
                                        scan_op.bind_data.get(),
                                        scan_op.parameters)
      : std::move(scan_op.contract_file_paths);
  if (scan_op.function.GetName() == "sirius_read_parquet") {
    if (resolved_file_paths.empty()) {
      throw std::runtime_error(
        "[sirius_physical_plan_generator::build_parquet_table_info] sirius_read_parquet scan "
        "has no URI parameter");
    }
    info->resolved_file_paths = std::move(resolved_file_paths);
  } else {
    if (resolved_file_paths.empty()) {
      throw std::runtime_error(
        "[sirius_physical_plan_generator::build_parquet_table_info] No input files to scan");
    }
    auto listed_bytes = op_params.distributed()
                          ? listed_file_bytes(scan_op.bind_data.get(), resolved_file_paths)
                          : std::vector<std::optional<std::uint64_t>>{};
    auto const scans  = op_params.distributed()
                          ? context.registered_state->Get<plan_scans>(plan_scans::kStateKey)
                          : nullptr;
    try {
      assign_files_to_worker(
        *info, std::move(resolved_file_paths), op_params, listed_bytes, scans.get());
    } catch (sirius::invalid_input_exception const& e) {
      // This worker's file list is not the one of the plan's description, or a file cannot be
      // sized. The other workers may already wait for this worker in the all-gather of
      // descriptions, and this worker never numbers the query, so nothing else would tell
      // them. Not while the plan is only
      // described: no peer was sent the number, and the abort would fail the read that the
      // gateway then runs under it.
      auto const sirius_ctx =
        op_params.distributed_query_id != 0 && !(scans && scans->describing)
          ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
          : nullptr;
      if (sirius_ctx) {
        try {
          sirius_ctx->get_exchange_service(op_params)->abort(op_params.distributed_query_id,
                                                             e.what());
        } catch (...) {  // best effort: the failure itself goes on
        }
      }
      throw;
    }
  }

  info->approximate_batch_size = op_params.scan_task_batch_size;
  info->read_views             = scan_op.read_views;
}

std::unique_ptr<sirius::op::scan::parquet_ingestible_table_info> build_parquet_table_info(
  sirius::op::sirius_physical_table_scan& scan_op,
  const sirius::operator_params& op_params,
  duckdb::ClientContext& context)
{
  auto info = std::make_unique<sirius::op::scan::parquet_ingestible_table_info>();
  populate_parquet_table_info(*info, scan_op, op_params, context);
  return info;
}

void collect_iceberg_schema(std::vector<duckdb::MultiFileColumnDefinition> const& columns,
                            sirius::op::scan::iceberg_table_schema& schema)
{
  for (auto const& column : columns) {
    if (!column.identifier.IsNull() &&
        column.identifier.type().id() == duckdb::LogicalTypeId::INTEGER) {
      schema.fields.push_back({column.name.GetIdentifierName(),
                               column.identifier.GetValue<int32_t>(),
                               column.children.empty() ? column.type.ToString() : std::string{}});
    }
    collect_iceberg_schema(column.children, schema);
  }
}

}  // namespace

//! Make every equality-delete key readable by the scan without changing what it outputs. Keys
//! the query does not read are appended behind `projected_output_count`, so the plan gives them
//! the DELETE_KEY role and the output projection drops them. Only `info` changes.
void widen_scan_for_equality_keys(sirius::op::scan::parquet_ingestible_table_info& info,
                                  sirius::op::scan::iceberg_equality_plan const& plan)
{
  if (plan.files.empty()) return;
  // An empty projection means "every column_id is read and emitted". Spell that out first, or
  // an appended key would become an output column.
  if (info.projection_ids.empty()) {
    if (info.projected_output_count != info.column_ids.size()) {
      throw duckdb::NotImplementedException(
        "iceberg_scan with equality deletes: the scan emits %llu column(s) but binds %llu, so "
        "its key columns cannot be appended without changing its output",
        static_cast<unsigned long long>(info.projected_output_count),
        static_cast<unsigned long long>(info.column_ids.size()));
    }
    for (duckdb::idx_t c = 0; c < info.column_ids.size(); ++c)
      info.projection_ids.push_back(c);
  }
  // Ascending field-ID order keeps the widened layout independent of hash-map iteration.
  std::map<int32_t, std::size_t> keys;
  for (auto const& [field_id, key] : plan.keys)
    keys.emplace(field_id, key.primary_index);
  for (auto const& [field_id, primary] : keys) {
    if (primary >= info.names.size()) {
      throw duckdb::InternalException("equality-delete key field id %d is outside the scan schema",
                                      field_id);
    }
    if (std::find(info.delete_key_primary_indices.begin(),
                  info.delete_key_primary_indices.end(),
                  primary) == info.delete_key_primary_indices.end())
      info.delete_key_primary_indices.push_back(primary);
    std::optional<duckdb::idx_t> position;
    for (duckdb::idx_t c = 0; c < info.column_ids.size(); ++c) {
      if (info.column_ids[c].GetPrimaryIndex() == primary) {
        position = c;
        break;
      }
    }
    if (!position) {
      position = info.column_ids.size();
      info.column_ids.emplace_back(primary);
    }
    if (std::find(info.projection_ids.begin(), info.projection_ids.end(), *position) ==
        info.projection_ids.end())
      info.projection_ids.push_back(*position);
  }
}

namespace {

//! Runs @p read, which reads a scan's position deletes. One whose data files cannot be decided
//! declines the scan under its own reason.
template <typename Read>
auto reading_position_deletes(duckdb::SiriusContext& sirius_ctx,
                              sirius::op::scan::scan_contract_id contract,
                              Read const& read)
{
  using namespace sirius::op::scan;
  try {
    return read();
  } catch (position_order_error const& error) {
    sirius_ctx.record_semantic_decline(verdict_reason::iceberg_position_order);
    throw scan_verdict_declined(std::string("iceberg_scan declines the GPU path: ") + error.what(),
                                {{contract, verdict_reason::iceberg_position_order}});
  }
}

//! Load a scan's delete payload. Equality-delete tables are built here, at plan time, once for
//! each GPU the query can be admitted to: on its device, from its memory space, on one of its
//! streams. A scan's batches land on any of those GPUs.
std::shared_ptr<const sirius::op::scan::IcebergDeleteData> load_scan_delete_payload(
  duckdb::ClientContext& context,
  duckdb::SiriusContext& sirius_ctx,
  sirius::op::scan::iceberg_ingestible_table_info const& info,
  sirius::op::scan::iceberg_delete_discovery const& discovery)
{
  auto const& table_path = info.table_path;
  auto& scan_manager     = sirius_ctx.get_scan_manager();
  auto const& ioctx      = scan_manager.shared_io_ctx();
  if (discovery.equality_delete_entries.empty())
    return sirius::op::scan::load_delete_payload(context, table_path, ioctx, discovery);
  auto const spaces =
    sirius_ctx.get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  // Admission takes a prefix of the sorted GPUs no longer than `topology.gpus_per_query`, then
  // may shorten it by an estimate that needs the finished plan. No task runs past that prefix,
  // and the tables of the GPUs the estimate leaves out are released when it is made.
  std::vector<int> admissible;
  for (auto const* space : spaces)
    if (space) admissible.push_back(space->get_device_id());
  std::sort(admissible.begin(), admissible.end());
  admissible.erase(std::unique(admissible.begin(), admissible.end()), admissible.end());
  admissible =
    sirius::planner::apply_gpu_cap(std::move(admissible), sirius_ctx.get_config().gpus_per_query());
  if (admissible.empty()) {
    throw duckdb::NotImplementedException(
      "iceberg_scan with equality deletes builds its delete tables on a GPU, but none is "
      "configured");
  }
  // A remote delete file opens with the configuration this statement planned for it. A context
  // built for a configuration its path has since left belongs to this load, so keep one each.
  // The load may be the last reader of the others, and an execution need not follow it: once
  // they are let go, on a return or an error, the idle contexts beyond the bound are dropped.
  struct planned_contexts {
    sirius::scan_manager::sirius_scan_manager& manager;
    std::unordered_map<std::uint64_t, std::shared_ptr<cucascade::io::ioctx>> by_config;
    ~planned_contexts()
    {
      by_config.clear();
      manager.idle_rest_sweeper()->sweep();
    }
  } planned_ioctxs{scan_manager, {}};
  auto const remote_ioctx = [&](std::string const& path) -> std::shared_ptr<cucascade::io::ioctx> {
    auto const planned = info.s3_configs.find(path);
    if (planned == info.s3_configs.end()) { return nullptr; }
    auto& io_ctx = planned_ioctxs.by_config[planned->second.id];
    if (!io_ctx) { io_ctx = scan_manager.io_ctx_for(path, &planned->second); }
    return io_ctx;
  };
  std::vector<sirius::memory::runtime_stream_pool::lease> streams;
  std::vector<sirius::op::scan::equality_build_resources> resources;
  streams.reserve(admissible.size());
  resources.reserve(admissible.size());
  // One space per device: a batch looks its tables up by device, so a device configured with
  // several spaces would hold copies that are never probed.
  for (auto const device_id : admissible) {
    auto const* space =
      sirius_ctx.get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, device_id);
    rmm::cuda_device_id const device{device_id};
    rmm::cuda_set_device_raii device_guard{device};
    streams.push_back(sirius::memory::runtime_stream_pool::acquire(*space));
    resources.push_back(
      {device, streams.back().get(), space->get_default_allocator(), remote_ioctx, space});
  }
  return sirius::op::scan::load_delete_payload(
    context, table_path, ioctx, discovery, std::move(resources));
}

//! Build an `iceberg_ingestible_table_info`: the parquet bind data plus the table's delete
//! data, resolved here at plan time.
//!
//! Reading the deletes can fail — an unreadable manifest, a delete file that is not where the
//! metadata says. Every such failure throws out of here, which the caller turns into a CPU
//! fallback. It must never be softened into "no deletes": that is indistinguishable from an
//! append-only table, and would return rows the table logically deleted.
std::unique_ptr<sirius::op::scan::iceberg_ingestible_table_info> build_iceberg_table_info(
  sirius::op::sirius_physical_table_scan& scan_op,
  const sirius::operator_params& op_params,
  duckdb::ClientContext& context,
  sirius::op::scan::iceberg_delete_discovery* supplied_discovery = nullptr)
{
  if (scan_op.prepared_iceberg_info) return std::move(scan_op.prepared_iceberg_info);
  auto info = std::make_unique<sirius::op::scan::iceberg_ingestible_table_info>();
  populate_parquet_table_info(*info, scan_op, op_params, context);
  bool const reads_row_lineage =
    std::any_of(info->column_ids.begin(), info->column_ids.end(), [&](auto const& id) {
      return id.HasPrimaryIndex() &&
             std::any_of(
               info->virtual_columns.begin(), info->virtual_columns.end(), [&](auto const& v) {
                 return v.column_id == id.GetPrimaryIndex() && v.kind &&
                        sirius::op::scan::scan_plan::is_row_lineage(*v.kind);
               });
    });
  if (reads_row_lineage) {
    // The plan gate read the lineage of every bound file; this scan takes its own files'.
    if (!scan_op.row_lineage) {
      throw duckdb::InternalException(
        "iceberg_scan reached lowering without the row lineage it reads");
    }
    auto const lineage = std::move(*scan_op.row_lineage);
    scan_op.row_lineage.reset();
    info->resolved_file_lineage.reserve(info->resolved_file_paths.size());
    for (auto const& path : info->resolved_file_paths) {
      auto const found = lineage.find(path);
      if (found == lineage.end())
        throw std::invalid_argument("data file '" + path + "' is not in the bound file list");
      info->resolved_file_lineage.push_back(found->second);
    }
  }
  if (iceberg_table_schema_has_field_ids(scan_op.bind_data.get())) {
    auto const* bind = dynamic_cast<duckdb::MultiFileBindData const*>(scan_op.bind_data.get());
    D_ASSERT(bind != nullptr);
    sirius::op::scan::iceberg_table_schema schema;
    collect_iceberg_schema(
      bind->reader_bind.schema.empty() ? bind->columns : bind->reader_bind.schema, schema);
    if (!schema.fields.empty() && !info->file_paths().empty())
      info->physical_schema = std::move(schema);
  }

  // Preserve the bound Iceberg field-ID/default contract for files whose physical
  // schema is an older or newer snapshot.  Only constant defaults are admitted to
  // the GPU mapper; expression defaults remain on the ordinary fallback path.
  if (iceberg_flat_mapping_supported(scan_op.bind_data.get())) {
    auto const& bind    = scan_op.bind_data->Cast<duckdb::MultiFileBindData>();
    auto const& columns = bind.reader_bind.schema.empty() ? bind.columns : bind.reader_bind.schema;
    std::vector<sirius::op::scan::field_requirement> requirements;
    requirements.reserve(info->names.size());
    for (std::size_t p = 0; p < info->names.size(); ++p) {
      auto found = std::find_if(columns.begin(), columns.end(), [&](auto const& column) {
        return column.name == info->names[p] &&
               (!column.children.empty() ||
                column.type == sirius::to_duckdb(info->returned_types.at(p)));
      });
      if (found == columns.end()) {
        requirements.clear();
        break;
      }
      if (!found->children.empty()) {
        // Keep the bound slot and exact type: Sirius nested types cannot round-trip
        // through to_duckdb. The mapper rejects this field if the scan needs it.
        requirements.push_back({found->GetIdentifierFieldId(), found->type, std::nullopt});
        continue;
      }
      std::optional<duckdb::Value> missing;
      if (found->default_expression) {
        auto const* expression = found->default_expression.get();
        while (auto const* cast = dynamic_cast<duckdb::CastExpression const*>(expression))
          expression = &cast->Child();
        auto const* constant = dynamic_cast<duckdb::ConstantExpression const*>(expression);
        if (!constant) {
          requirements.clear();
          break;
        }
        missing = constant->GetLiteral().ToValue().DefaultCastAs(found->type, true);
      }
      requirements.push_back(
        {found->GetIdentifierFieldId(), found->type, std::move(missing), true, true});
    }
    if (requirements.size() == info->names.size())
      info->field_mapping_requirements = std::move(requirements);
  }

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw duckdb::NotImplementedException(
      "iceberg delete data cannot be read without a registered SiriusContext");
  }

  // Delete discovery opens its own Connection to run iceberg_metadata() and to read the
  // positional-delete parquet files, which re-registers this same SiriusContext. Bracket the
  // planning connection as an internal query so its lifecycle callbacks stay out of the way of
  // the query being planned. Same guard the delete gate uses.
  duckdb::SiriusContext::InternalQueryGuard guard(context);
  auto const delete_started = std::chrono::steady_clock::now();
  if (!scan_op.delete_inventory) {
    throw duckdb::InternalException("iceberg_scan reached lowering without its delete inventory");
  }
  auto inventory = std::move(*scan_op.delete_inventory);
  scan_op.delete_inventory.reset();
  if (inventory.equality) widen_scan_for_equality_keys(*info, *inventory.equality);
  info->table_path = inventory.table;
  if (info->field_mapping_requirements)
    info->files_without_partition_values =
      sirius::op::scan::iceberg_files_without_partition_values(context, inventory);
  auto discovery = reading_position_deletes(*sirius_ctx, scan_op.contract_id, [&] {
    return sirius::op::scan::discover_from_manifests(
      context, info->table_path, std::move(inventory));
  });
  // Deletion vectors and equality-delete files are opened by path after this. Install the
  // credential this statement resolves for them now, as for the data files. A caller that
  // takes the discovery prunes the vectors to the files it scans first and installs theirs
  // itself: a vector it never opens must not need a credential Sirius can resolve.
  if (!supplied_discovery) {
    for (auto const& dv : discovery.deletion_vector_entries) {
      plan_s3_config(*info, dv.file_path, context, *sirius_ctx);
    }
  }
  if (discovery.equality_plan) {
    for (auto const& file : discovery.equality_plan->files) {
      plan_s3_config(*info, file.file_path, context, *sirius_ctx);
    }
  }
  if (supplied_discovery) {
    *supplied_discovery = std::move(discovery);
  } else {
    info->delete_data = reading_position_deletes(*sirius_ctx, scan_op.contract_id, [&] {
      return load_scan_delete_payload(context, *sirius_ctx, *info, discovery);
    });
  }
  auto const delete_elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - delete_started)
                                .count();
  scan_op.read_views->record_delete_preparation(scan_op.contract_id, delete_elapsed);
  sirius_ctx->record_delete_preparation(delete_elapsed);

  return info;
}

void prepare_scan_statement(sirius::op::sirius_physical_operator& root,
                            sirius::operator_params const& params,
                            duckdb::ClientContext& context)
{
  using namespace sirius::op::scan;
  using namespace sirius::scan_manager;
  struct candidate {
    sirius::op::sirius_physical_table_scan* scan;
    std::unique_ptr<iceberg_ingestible_table_info> info;
    std::shared_ptr<iceberg_delete_discovery> discovery =
      std::make_shared<iceberg_delete_discovery>();
  };
  std::vector<candidate> scans;
  std::vector<preparation_request> requests;
  // Connector requests are required: the statement cannot proceed without their admission.
  std::vector<preparation_request> required_requests;
  std::vector<std::pair<scan_contract_id, std::string>> required_origins;
  std::function<void(sirius::op::sirius_physical_operator&)> visit = [&](auto& node) {
    using type = sirius::op::SiriusPhysicalOperatorType;
    for (auto& child : node.children)
      if (child) visit(*child);
    if (node.type != type::TABLE_SCAN) return;
    auto& scan = node.template Cast<sirius::op::sirius_physical_table_scan>();
    if (auto const* connector = lookup_connector(scan.function, scan.bind_data.get(), context);
        connector && connector->prepare) {
      if (auto request = connector->prepare(scan, params, context)) {
        if (!request->prepare || !request->bind || !request->rollback)
          throw std::invalid_argument("incomplete preparation resource request");
        required_requests.push_back(std::move(*request));
        required_origins.emplace_back(scan.contract_id, scan.function.GetName());
      }
    }
    if (scan.function.GetName() != "iceberg_scan") return;
    candidate c{&scan, {}};
    c.info = build_iceberg_table_info(scan, params, context, c.discovery.get());
    scans.push_back(std::move(c));
  };
  visit(root);
  if (scans.empty() && required_requests.empty()) return;
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) throw duckdb::InternalException("scan preparation requires a SiriusContext");
  struct remote_puffin {
    scan_contract_id contract;
    std::string path;
    std::string scheme;
    bool backend_available;
  };
  std::vector<remote_puffin> remote_puffins;
  auto const& scan_manager   = sirius_ctx->get_scan_manager();
  auto inspect_remote_puffin = [&](scan_contract_id contract, auto const& dv) {
    bool remote = false;
    std::string scheme;
    try {
      auto const parsed = cucascade::io::parse(dv.file_path);
      scheme            = parsed.scheme;
      remote            = parsed.scheme != "file";
    } catch (std::invalid_argument const&) {
      // Preserve the legacy handling for bare local paths. A malformed URI
      // is remote only when it has an explicit scheme marker.
      remote = dv.file_path.find("://") != std::string::npos;
    }
    if (!remote) return;
    auto const backend = scan_manager.planning_io_backend(dv.file_path);
    auto const backend_available =
      scheme == "s3" && backend.has_value() && *backend == cucascade::io::io_context_type::restful;
    remote_puffins.push_back({contract, dv.file_path, std::move(scheme), backend_available});
  };
  std::vector<scan_dv_count> counts;
  bool qualified = true;
  for (auto const& c : scans) {
    if (c.discovery->positional_delete_files.empty()) validate_deletion_vector_claims(*c.discovery);
    // The manifest can carry descriptors for data files pruned from this scan.  Keep only the
    // descriptors that belong to the final file list so unsupported sidecars cannot reject or
    // later get opened by an otherwise valid plan.
    auto& descriptors = c.discovery->deletion_vector_entries;
    if (!descriptors.empty()) {
      std::vector<std::string> selected;
      selected.reserve(c.info->resolved_file_paths.size());
      for (auto const& path : c.info->resolved_file_paths)
        selected.push_back(sirius::io::strip_file_scheme(path));
      std::erase_if(descriptors, [&](auto const& dv) {
        return !descriptor_targets_selected_file(dv, selected, c.discovery->exact_data_files);
      });
    }
    uint64_t total = 0;
    for (auto const& dv : descriptors) {
      // Only the vectors that survived the pruning are opened, so only they get a credential.
      plan_s3_config(*c.info, dv.file_path, context, *sirius_ctx);
      inspect_remote_puffin(c.scan->contract_id, dv);
      if (dv.record_count < 0 ||
          static_cast<uint64_t>(dv.record_count) > std::numeric_limits<uint64_t>::max() - total) {
        qualified = false;
        break;
      }
      total += dv.record_count;
    }
    counts.push_back({c.scan->contract_id, total});
    if (!c.discovery->positional_delete_files.empty() ||
        !c.discovery->equality_delete_entries.empty())
      continue;
    if (c.discovery->deletion_vector_entries.empty())
      continue;  // append-only requires no DV capacity
    try {
      auto e = iceberg_dv_preparation::envelope(*c.discovery, c.info->resolved_file_paths);
      qualified &= e.qualified;
      auto* candidate = &c;
      requests.push_back({std::move(e),
                          [candidate](preparation_ledger& ledger) {
                            candidate->info->deferred = std::make_shared<iceberg_dv_preparation>(
                              candidate->scan->contract_id,
                              candidate->info->table_path,
                              candidate->info->resolved_file_paths,
                              candidate->discovery,
                              ledger);
                          },
                          [candidate](std::shared_ptr<preparation_admission> admission) {
                            candidate->info->deferred->bind_admission(std::move(admission));
                          },
                          [candidate]() noexcept { candidate->info->deferred.reset(); }});
    } catch (std::overflow_error const&) {
      qualified = false;
    }
  }
  if (auto const unsupported =
        std::ranges::find_if(remote_puffins, [](auto const& p) { return !p.backend_available; });
      unsupported != remote_puffins.end()) {
    sirius_ctx->record_semantic_decline(verdict_reason::iceberg_puffin_uri_unsupported);
    throw scan_verdict_declined(
      "iceberg_scan declines the GPU path: Puffin URI '" + unsupported->path +
        "' has no planning-capable remote backend",
      {{unsupported->contract, verdict_reason::iceberg_puffin_uri_unsupported}});
  }
  // Equality deletes are charged per statement, like deletion vectors: each scan passed the
  // ceilings on its own at the plan gate, but every scan's delete tables are retained together.
  {
    auto const counters  = sirius_ctx->physical_counters();
    auto const row_limit = counters->track_units && counters->statement_equality_limit_for_testing
                             ? *counters->statement_equality_limit_for_testing
                             : kMaxEqualityDeleteRowsPerStatement;
    equality_delete_charge charged;
    for (auto const& c : scans) {
      if (!c.discovery->equality_plan ||
          charge_equality_deletes(*c.discovery->equality_plan, charged, row_limit))
        continue;
      sirius_ctx->record_semantic_decline(verdict_reason::iceberg_equality_budget);
      std::vector<std::pair<scan_contract_id, verdict_reason>> declined;
      for (auto const& scan : scans)
        if (scan.discovery->equality_plan)
          declined.emplace_back(scan.scan->contract_id, verdict_reason::iceberg_equality_budget);
      throw scan_verdict_declined(
        "iceberg_scan declines the GPU path: the statement's equality deletes exceed the " +
          std::to_string(row_limit) + " rows or " +
          std::to_string(kMaxEqualityDeleteBytesPerStatement) +
          " bytes one statement loads while planning",
        std::move(declined));
    }
  }
  host_reservation_provider provider(sirius_ctx->get_memory_manager(),
                                     std::make_shared<decltype(sirius_ctx)>(sirius_ctx));
  auto counters  = sirius_ctx->physical_counters();
  auto* selected = counters->track_units && counters->preparation_provider_for_testing
                     ? counters->preparation_provider_for_testing.get()
                     : &provider;
  if (counters->track_units && counters->preparation_envelope_for_testing) {
    for (auto& request : required_requests)
      counters->preparation_envelope_for_testing(request.envelope);
    for (auto& request : requests)
      counters->preparation_envelope_for_testing(request.envelope);
  }
  admission_decision decision;
  bool arena_failed = false;
  bool route_allowed =
    counters->track_units && counters->statement_dv_limit_for_testing
      ? statement_dv_route_allowed(counts, *counters->statement_dv_limit_for_testing)
      : statement_dv_route_allowed(counts);
  // DV qualification only selects optional DV participation; required connector requests
  // always take part in the single shared admission attempt.
  bool const dv_eligible = qualified && route_allowed && !requests.empty();
  bool const required    = !required_requests.empty();
  std::vector<preparation_request> participants;
  bool helper_rolled_back        = false;
  std::string_view refusal_cause = {};
  if (dv_eligible || required) {
    auto spaces =
      sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    if (spaces.empty()) {
      if (required) refusal_cause = "no HOST memory space";
    } else {
      auto const& config = sirius_ctx->get_config().get_scan_manager_config();
      auto limits        = config.preparation.resolve(config.thread_pool.num_threads);
      auto permits       = static_cast<size_t>(config.thread_pool.num_threads);
      if (limits.max_inflight_dv_jobs) permits = std::min(permits, limits.max_inflight_dv_jobs);
      participants.reserve(required_requests.size() + (dv_eligible ? requests.size() : 0));
      for (auto& request : required_requests)
        participants.push_back(std::move(request));
      if (dv_eligible)
        for (auto& request : requests)
          participants.push_back(std::move(request));
      try {
        decision = prepare_statement_resources(*selected,
                                               participants,
                                               spaces.front()->get_id(),
                                               static_cast<uint32_t>(permits),
                                               &helper_rolled_back);
      } catch (preparation_resource_error const&) {
        arena_failed = true;
      } catch (std::bad_alloc const&) {
        arena_failed = true;
      }
      if (required && !decision.deferred)
        refusal_cause = arena_failed ? "arena allocation failed" : "HOST admission refused";
    }
  }
  bool const refused = !refusal_cause.empty();
  if (refused && !helper_rolled_back) {
    // The helper reports whether it ran rollback; otherwise the unprepared requests
    // still need their refusal cleanup.
    auto& pending = participants.empty() ? required_requests : participants;
    for (auto it = pending.rbegin(); it != pending.rend(); ++it)
      it->rollback();
  }
  std::string_view route_reason = refused              ? "provider_admission_refused"
                                  : !qualified         ? "unqualified_envelope"
                                  : !route_allowed     ? "statement_dv_limit"
                                  : requests.empty()   ? "no_deferred_dv_work"
                                  : arena_failed       ? "arena_allocation"
                                  : !decision.deferred ? "host_admission"
                                                       : "deferred";
  if (!remote_puffins.empty()) {
    // Check each remote scan's final route; statement-level admission can leave a
    // mixed positional/DV statement partly eager.
    auto const eager_remote = std::ranges::find_if(remote_puffins, [&](auto const& remote) {
      auto const scan = std::ranges::find_if(scans, [&](auto const& candidate) {
        return candidate.scan->contract_id == remote.contract;
      });
      return scan == scans.end() || !scan->info->deferred;
    });
    if (eager_remote != remote_puffins.end()) {
      sirius_ctx->record_semantic_decline(verdict_reason::iceberg_puffin_remote_eager);
      if (refused && counters->track_units && counters->iceberg_statement_route_for_testing)
        counters->iceberg_statement_route_for_testing(route_reason, decision);
      throw scan_verdict_declined(
        "iceberg_scan declines the GPU path: remote Puffin requires deferred preparation",
        {{eager_remote->contract, verdict_reason::iceberg_puffin_remote_eager}});
    }
  }
  if (refused) {
    sirius_ctx->record_semantic_decline(verdict_reason::provider_admission_refused);
    if (counters->track_units && counters->iceberg_statement_route_for_testing)
      counters->iceberg_statement_route_for_testing(route_reason, decision);
    std::vector<std::pair<scan_contract_id, verdict_reason>> declined;
    std::string functions;
    for (auto const& [contract, function] : required_origins) {
      declined.emplace_back(contract, verdict_reason::provider_admission_refused);
      functions += functions.empty() ? function : ", " + function;
    }
    throw scan_verdict_declined("connector preparation declines the GPU path: " +
                                  std::string(refusal_cause) + " for " + functions,
                                std::move(declined));
  }
  if (counters->track_units && counters->iceberg_statement_route_for_testing)
    counters->iceberg_statement_route_for_testing(route_reason, decision);
  for (auto const& c : scans) {
    if (counters->track_units && counters->iceberg_preparation_route_for_testing)
      counters->iceberg_preparation_route_for_testing(c.scan->contract_id, bool(c.info->deferred));
  }
  for (auto& c : scans) {
    if (!c.info->deferred) {
      duckdb::SiriusContext::InternalQueryGuard guard(context);
      auto started        = std::chrono::steady_clock::now();
      c.info->delete_data = reading_position_deletes(*sirius_ctx, c.scan->contract_id, [&] {
        return load_scan_delete_payload(context, *sirius_ctx, *c.info, *c.discovery);
      });
      auto us             = std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::steady_clock::now() - started)
                  .count();
      c.scan->read_views->record_delete_preparation(c.scan->contract_id, us);
      sirius_ctx->record_delete_preparation(us);
    }
    c.scan->prepared_iceberg_info = std::move(c.info);
  }
}

//! Build a `duckdb_native_ingestible_table_info` from a `seq_scan` TABLE_SCAN. Requires a
//! live `ClientContext` (the ingestible reads table storage during `prepare_for_query`);
//! throws on non-base-table scans.
std::unique_ptr<sirius::op::scan::duckdb_native_ingestible_table_info>
build_duckdb_native_table_info(sirius::op::sirius_physical_table_scan& scan_op,
                               const sirius::operator_params& op_params,
                               duckdb::ClientContext& context)
{
  if (!scan_op.bind_data) {
    throw std::runtime_error(
      "[sirius_physical_plan_generator::build_duckdb_native_table_info] seq_scan has no bind_data");
  }
  auto* table_scan_bind = dynamic_cast<duckdb::TableScanBindData*>(scan_op.bind_data.get());
  if (table_scan_bind == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_plan_generator::build_duckdb_native_table_info] seq_scan bind_data is not "
      "TableScanBindData; the GPU-native duckdb scan path supports only seq_scan over base "
      "tables.");
  }
  auto& bind_data = *table_scan_bind;
  auto& table     = bind_data.table.Cast<duckdb::DuckTableEntry>();

  auto info     = std::make_unique<sirius::op::scan::duckdb_native_ingestible_table_info>();
  info->storage = &table.GetStorage();
  info->context = &context;
  info->db_path = table.GetStorage().GetAttached().GetStorageManager().GetDBPath();
  // Derive the cache identity from the resolved entry on both pin and scan paths.
  info->catalog_name           = table.ParentCatalog().GetName().GetIdentifierName();
  info->schema_name            = table.ParentSchema().name.GetIdentifierName();
  info->table_name             = table.name.GetIdentifierName();
  info->table_identity         = {table.oid, table.GetStorage().GetRowGroupCollection()};
  info->approximate_batch_size = op_params.scan_task_batch_size;

  std::vector<std::size_t> source_ids_fallback;
  if (scan_op.projection_ids.empty()) {
    source_ids_fallback.resize(scan_op.column_ids.size());
    std::iota(source_ids_fallback.begin(), source_ids_fallback.end(), 0);
  }
  auto const& source_ids =
    scan_op.projection_ids.empty() ? source_ids_fallback : scan_op.projection_ids;

  info->projected_cols.reserve(source_ids.size());
  info->projected_types.reserve(source_ids.size());
  for (std::size_t k = 0; k < source_ids.size(); ++k) {
    auto pid            = source_ids[k];
    auto const& col_idx = scan_op.column_ids[pid];
    sirius::op::scan::projected_column pc;
    pc.is_rowid = col_idx.IsRowIdColumn();
    if (!pc.is_rowid) { pc.storage_idx = duckdb::StorageIndex(col_idx.GetPrimaryIndex()); }
    info->projected_cols.push_back(pc);

    sirius::logical_type t;
    if (k < scan_op.types.size()) {
      t = scan_op.types[k];
    } else {
      t = scan_op.returned_types.at(col_idx.GetPrimaryIndex());
    }
    info->projected_types.push_back(t);
    info->dictionary_projected.push_back(scan_op.carries_source_dictionary(k));
  }

  // Filters drive row-group pruning in the metadata walk and post-decode filtering.
  if (scan_op.table_filters) { info->table_filters = scan_op.table_filters->Copy(); }
  info->column_ids             = scan_op.column_ids;
  info->projection_ids         = scan_op.projection_ids;
  info->projected_output_count = scan_op.projected_output_count;
  info->returned_types         = scan_op.returned_types;
  info->output_types           = scan_op.types;
  return info;
}

gpu_scan_leaf_spec leaf_spec_of(const sirius::op::sirius_physical_table_scan& scan)
{
  gpu_scan_leaf_spec spec;
  spec.types                 = scan.types;
  spec.duckdb_types          = scan.duckdb_types;
  spec.estimated_cardinality = scan.estimated_cardinality;
  spec.contract_id           = scan.contract_id;
  spec.read_views            = scan.read_views;
  spec.dynamic_filters       = scan.sirius_dynamic_filters;
  if (scan.has_physical_overrides()) { spec.physical_types = scan.get_physical_types(); }
  spec.host_export_available = scan.host_export_available;
  return spec;
}

void add_admission_hint(gpu_scan_leaf_spec& spec,
                        const sirius::op::sirius_physical_table_scan& scan,
                        const sirius::operator_params& op_params,
                        duckdb::ClientContext& context)
{
  // Admission runs after SQL lowering, so collect any needed row-count and string-width
  // information while the table function and bind data are available.
  if (sirius::planner::admission_estimate_needed(context)) {
    spec.admission_hint = sirius::planner::derive_scan_admission_hint(
      context, scan, op_params.avg_variable_column_bytes);
  }
}

/**
 * @brief Builds a GPU scan, wrapping it when registered dynamic-filter producers exist
 *
 * @p mode selects membership-only or AST-plus-membership post-decode filtering. @p sirius_ctx,
 * when not null, observes compressed materialization and receives the dynamic-filter counters.
 */
duckdb::unique_ptr<sirius::op::sirius_physical_operator> assemble_gpu_scan_leaf(
  std::shared_ptr<sirius::op::scan::gpu_ingestible> ingestible,
  const gpu_scan_leaf_spec& spec,
  const sirius::operator_params& op_params,
  sirius::op::scan::dynamic_filter_apply_mode mode,
  duckdb::SiriusContext* sirius_ctx)
{
  auto dynamic_filters = spec.dynamic_filters;
  if (dynamic_filters && !dynamic_filters->has_producers()) dynamic_filters.reset();
  auto consumer =
    dynamic_filters
      ? sirius::op::scan::make_dynamic_filter_consumer(
          dynamic_filters,
          mode,
          op_params.dynamic_filter_keep_threshold,
          ingestible ? sirius::op::scan::scan_decode_bindings(*ingestible, spec.types.size())
                     : std::vector<sirius::op::scan::binding>{},
          sirius_ctx ? &sirius_ctx->get_dynamic_filter_stats() : nullptr)
      : nullptr;
  auto gpu_scan =
    duckdb::make_uniq<sirius::op::scan::sirius_gpu_scan_operator>(spec.types,
                                                                  spec.estimated_cardinality,
                                                                  std::move(ingestible),
                                                                  spec.contract_id,
                                                                  sirius_ctx,
                                                                  spec.read_views,
                                                                  consumer);
  if (spec.admission_hint) { gpu_scan->set_admission_hint(*spec.admission_hint); }
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> leaf = std::move(gpu_scan);
  // Preserve propagated carriers; dynamic-filter targets are already native.
  if (spec.physical_types) { leaf->set_physical_types(*spec.physical_types); }

  if (dynamic_filters) {
    auto dynamic_filter_op = duckdb::make_uniq<sirius::op::scan::sirius_physical_dynamic_filter>(
      spec.types, spec.estimated_cardinality, std::move(consumer));
    if (spec.physical_types) { dynamic_filter_op->set_physical_types(*spec.physical_types); }
    dynamic_filter_op->children.push_back(std::move(leaf));
    leaf = std::move(dynamic_filter_op);
  }
  return leaf;
}

//! A scan source once its contract is bound: its ingestible, or the typed empty source that
//! replaces a Parquet scan whose file selection is empty.
struct prepared_scan_source {
  std::shared_ptr<sirius::op::scan::gpu_ingestible> ingestible;
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> empty_source;
};

template <typename InfoT>
prepared_scan_source prepare_scan_source(std::unique_ptr<InfoT> info,
                                         const gpu_scan_leaf_spec& spec)
{
  auto dynamic_filters = spec.dynamic_filters;
  if (dynamic_filters && !dynamic_filters->has_producers()) { dynamic_filters.reset(); }
  // Parquet also prunes with its own snapshot of the channel.
  if constexpr (requires { info->sirius_dynamic_filters; }) {
    info->sirius_dynamic_filters = dynamic_filters;
  }
  info->contract_id = spec.contract_id;
  info->profiles    = spec.read_views->profiles;
  info->injections  = spec.read_views->injections;
  if constexpr (std::is_base_of_v<op::scan::parquet_ingestible_table_info, InfoT>) {
    info->physical_contract          = spec.read_views->entry(spec.contract_id).contract;
    info->physical_contract.profiles = info->profiles;
    info->physical_contract.host_export_available = spec.host_export_available;
    info->bound_types      = info->physical_contract.view->identity->bound_types;
    info->semantic_columns = spec.read_views->entry(spec.contract_id).eligibility.semantic_columns;
  }

  prepared_scan_source prepared;
  auto ingestible = sirius::op::scan::make_ingestible(std::move(info));
  if constexpr (std::is_same_v<InfoT, op::scan::parquet_ingestible_table_info>) {
    if (ingestible->source_selection_empty()) {
      // Reuse EMPTY_RESULT's typed empty input. A zero-split scan can complete,
      // but does not run its in-pipeline ungrouped aggregate (COUNT must emit 0).
      // No execution-time resolver, datasource or footer is needed, and no
      // physical-input certificate is fabricated for an eliminated file.
      // The exact DuckDB schema retains LIST/STRUCT child metadata that the
      // flat Sirius types omit. An owned empty collection carries it without IO.
      auto schema = duckdb::make_uniq<duckdb::ColumnDataCollection>(
        duckdb::Allocator::DefaultAllocator(), spec.duckdb_types);
      auto empty = duckdb::make_uniq<op::sirius_physical_gpu_values>(
        spec.types,
        0,
        duckdb::optionally_owned_ptr<duckdb::ColumnDataCollection>(std::move(schema)));
      if (spec.physical_types) { empty->set_physical_types(*spec.physical_types); }
      prepared.empty_source = std::move(empty);
      return prepared;
    }
  }
  prepared.ingestible = std::move(ingestible);
  return prepared;
}

template <typename InfoT>
duckdb::unique_ptr<sirius::op::sirius_physical_operator> make_gpu_scan_leaf(
  std::unique_ptr<InfoT> info,
  const sirius::op::sirius_physical_table_scan& scan,
  const sirius::operator_params& op_params,
  sirius::op::scan::dynamic_filter_apply_mode mode,
  duckdb::SiriusContext* sirius_ctx,
  duckdb::ClientContext& context)
{
  auto spec     = leaf_spec_of(scan);
  auto prepared = prepare_scan_source(std::move(info), spec);
  if (prepared.empty_source) { return std::move(prepared.empty_source); }
  add_admission_hint(spec, scan, op_params, context);
  return assemble_gpu_scan_leaf(std::move(prepared.ingestible), spec, op_params, mode, sirius_ctx);
}

// A leaf reference uses reader input identity, never the post-projection output index.
struct semantic_leaf {
  op::sirius_physical_table_scan* scan;
  std::size_t input;
};
using column_lineage = std::vector<semantic_leaf>;
struct plan_lineage {
  std::vector<column_lineage> columns;
  column_lineage inputs;
};
void mark_semantic(column_lineage const& leaves)
{
  for (auto const& leaf : leaves)
    leaf.scan->semantic_columns.at(leaf.input) = true;
}
void mark_semantic_columns(std::vector<column_lineage> const& columns)
{
  for (auto const& column : columns)
    mark_semantic(column);
}
column_lineage lineage_at(plan_lineage const& input, std::size_t index)
{
  if (index < input.columns.size()) return input.columns[index];
  mark_semantic(input.inputs);
  return input.inputs;
}
void mark_expression(ast::node const* expression, plan_lineage const& input)
{
  if (!expression) {
    mark_semantic(input.inputs);
    return;
  }
  ast::visit_references(*expression, [&](ast::reference const& ref) {
    mark_semantic(lineage_at(input, ref.column_index));
  });
}
void mark_expression(duckdb::Expression const& expression, plan_lineage const& input)
{
  if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
    mark_semantic(lineage_at(input, expression.Cast<duckdb::BoundReferenceExpression>().Index()));
  } else {
    duckdb::ExpressionIterator::EnumerateChildren(
      expression, [&](duckdb::Expression const& child) { mark_expression(child, input); });
  }
}

template <typename Indices>
void append_lineage(plan_lineage& output, plan_lineage const& input, Indices const& indices)
{
  for (auto index : indices)
    output.columns.push_back(lineage_at(input, index));
}

// One bottom-up walk for the whole plan. Computed values have already marked their
// inputs; only pass-through values need to carry leaf identities to their consumers.
plan_lineage collect_semantic_lineage(op::sirius_physical_operator& node,
                                      bool force_all,
                                      duckdb::ClientContext& context)
{
  using type = op::SiriusPhysicalOperatorType;
  if (node.type == type::TABLE_SCAN && node.children.empty()) {
    auto& scan = node.Cast<op::sirius_physical_table_scan>();
    plan_lineage result;
    result.columns.resize(scan.types.size());
    if (scan.function.GetName() != "seq_scan" && scan.children.empty() && !scan.pre_declined) {
      op::scan::parquet_ingestible_table_info info;
      populate_parquet_schema(info, scan, context);
      // Lineage must permit the same carrier-free virtual layout as the plain
      // Parquet metadata reader. The ingestible still checks its final physical
      // dependencies and read-mode eligibility before producing any split.
      auto const& function_name = scan.function.GetName();
      bool const allow_metadata_only =
        (function_name == "parquet_scan" || function_name == "read_parquet" ||
         function_name == "sirius_read_parquet") &&
        info.has_requested_user_virtual_columns() &&
        (!scan.sirius_dynamic_filters || !scan.sirius_dynamic_filters->has_producers());
      auto layout = op::scan::build_scan_plan(info.column_ids,
                                              info.projection_ids,
                                              info.names,
                                              info.returned_types,
                                              info.projected_output_count,
                                              info.partition_indices,
                                              info.virtual_columns,
                                              allow_metadata_only,
                                              {},
                                              info.always_null_primary_indices);
      scan.semantic_columns.assign(layout.data_columns.size(), false);
      for (std::size_t d = 0; d < layout.data_columns.size(); ++d)
        result.inputs.push_back({&scan, d});
      for (std::size_t i = 0; i < layout.output_layout.size() && i < result.columns.size(); ++i) {
        auto const& output = layout.output_layout[i];
        if (output.source == op::scan::scan_plan::output_entry::DATA &&
            output.idx < result.inputs.size())
          result.columns[i].push_back(result.inputs[output.idx]);
      }
      if (scan.table_filters) {
        if (!scan.table_filters->GetMultiColumnFilters().empty()) mark_semantic(result.inputs);
        for (auto const& filter : *scan.table_filters) {
          auto const c = filter.GetIndex().GetIndex();
          if (c >= layout.batch_position_by_column_id.size()) {
            mark_semantic(result.inputs);
            continue;
          }
          auto d = layout.batch_position_by_column_id[c];
          if (d && *d < result.inputs.size()) mark_semantic({result.inputs[*d]});
        }
      }
      for (auto d : layout.filter_only_batch_positions())
        mark_semantic({result.inputs.at(d)});
    } else {
      scan.semantic_columns.assign(scan.column_ids.size(), false);
      for (std::size_t c = 0; c < scan.column_ids.size(); ++c)
        result.inputs.push_back({&scan, c});
      for (std::size_t i = 0; i < result.columns.size(); ++i) {
        auto c = scan.projection_ids.empty() ? i : scan.projection_ids.at(i);
        if (c < result.inputs.size())
          result.columns[i].push_back(result.inputs[c]);
        else
          mark_semantic(result.inputs);
      }
      if (scan.table_filters) {
        if (!scan.table_filters->GetMultiColumnFilters().empty()) mark_semantic(result.inputs);
        for (auto const& filter : *scan.table_filters) {
          auto const c = filter.GetIndex().GetIndex();
          if (c < result.inputs.size())
            mark_semantic({result.inputs[c]});
          else
            mark_semantic(result.inputs);
        }
      }
    }
    if (force_all) mark_semantic(result.inputs);
    return result;
  }
  std::vector<plan_lineage> children;
  plan_lineage result;
  for (auto& child : node.children) {
    children.push_back(collect_semantic_lineage(*child, force_all, context));
    auto const& inputs = children.back().inputs;
    result.inputs.insert(result.inputs.end(), inputs.begin(), inputs.end());
  }
  auto all = [&] {
    mark_semantic(result.inputs);
    // All inputs are already semantic; no need to duplicate that set for every output.
    result.columns.assign(node.types.size(), {});
  };
  if (node.type == type::PROJECTION && children.size() == 1) {
    for (auto const& expression : node.Cast<op::sirius_physical_projection>().select_list) {
      if (expression && expression->holds<ast::reference>())
        result.columns.push_back(
          lineage_at(children[0], expression->get<ast::reference>().column_index));
      else {
        mark_expression(expression.get(), children[0]);
        result.columns.emplace_back();
      }
    }
  } else if (node.type == type::FILTER && children.size() == 1) {
    auto& filter = node.Cast<op::sirius_physical_filter>();
    mark_expression(filter.expression.get(), children[0]);
    if (auto* indices = std::get_if<std::vector<cudf::size_type>>(&filter.output_columns))
      append_lineage(result, children[0], *indices);
    else
      result.columns = children[0].columns;
  } else if (node.type == type::HASH_GROUP_BY && children.size() == 1) {
    auto& aggregate = node.Cast<op::sirius_physical_grouped_aggregate>();
    for (auto index : aggregate.group_idx)
      if (index >= 0) mark_semantic(lineage_at(children[0], index));
    for (auto index : aggregate.cudf_aggregate_idx)
      if (index >= 0) mark_semantic(lineage_at(children[0], index));
    // FIRST carries its inputs and order keys through cuDF gathers and concatenation.
    for (auto index : op::make_carried_block_layout(aggregate.aggregate_slots).inputs)
      mark_semantic(lineage_at(children[0], index));
    result.columns.resize(node.types.size());
  } else if (node.type == type::UNGROUPED_AGGREGATE && children.size() == 1) {
    for (auto const& expression : node.Cast<op::sirius_physical_ungrouped_aggregate>().aggregates)
      mark_expression(expression.get(), children[0]);
    result.columns.resize(node.types.size());
  } else if ((node.type == type::HASH_JOIN || node.type == type::NESTED_LOOP_JOIN) &&
             children.size() == 2) {
    duckdb::JoinType kind;
    auto join = [&](auto const& physical, auto const& left_indices, auto const& right_indices) {
      kind = physical.join_type;
      for (auto const& condition : physical.conditions) {
        mark_expression(condition.left.get(), children[0]);
        mark_expression(condition.right.get(), children[1]);
      }
      if (kind != duckdb::JoinType::RIGHT_SEMI && kind != duckdb::JoinType::RIGHT_ANTI)
        append_lineage(result, children[0], left_indices);
      if (kind == duckdb::JoinType::MARK)
        result.columns.emplace_back();
      else if (kind != duckdb::JoinType::SEMI && kind != duckdb::JoinType::ANTI)
        append_lineage(result, children[1], right_indices);
    };
    if (node.type == type::HASH_JOIN) {
      auto& physical = node.Cast<op::sirius_physical_hash_join>();
      join(physical, physical.lhs_output_columns.col_idxs, physical.rhs_output_columns.col_idxs);
      if (physical.build_counts()) { result.columns.emplace_back(); }
    } else {
      auto& physical = node.Cast<op::sirius_physical_nested_loop_join>();
      auto left = physical.left_output_col_idxs, right = physical.right_output_col_idxs;
      if (left.empty()) {
        left.resize(children[0].columns.size());
        std::iota(left.begin(), left.end(), 0);
      }
      if (right.empty()) {
        right.resize(children[1].columns.size());
        std::iota(right.begin(), right.end(), 0);
      }
      join(physical, left, right);
    }
    if (result.columns.size() != node.types.size()) all();
    // Join payloads are concatenated in cuDF before the host exporter can cast them.
    mark_semantic_columns(result.columns);
  } else if ((node.type == type::ORDER_BY || node.type == type::TOP_N) && children.size() == 1) {
    if (node.type == type::ORDER_BY) {
      auto& order = node.Cast<op::sirius_physical_order>();
      for (auto const& key : order.orders)
        mark_expression(*key.expression, children[0]);
      if (order.projections.empty())
        result.columns = children[0].columns;
      else
        append_lineage(result, children[0], order.projections);
    } else {
      for (auto const& key : node.Cast<op::sirius_physical_top_n>().orders)
        mark_expression(*key.expression, children[0]);
      result.columns = children[0].columns;
    }
    // Sort and TOP_N carry their payload through cuDF before host export.
    mark_semantic_columns(result.columns);
  } else if ((node.type == type::LIMIT || node.type == type::STREAMING_LIMIT ||
              node.type == type::UNORDERED_STREAMING_LIMIT ||
              node.type == type::RESULT_COLLECTOR) &&
             children.size() == 1) {
    result.columns = children[0].columns;
  } else if (node.type == type::UNION && children.size() >= 2) {
    result.columns.resize(node.types.size());
    for (auto const& child : children) {
      if (child.columns.size() != result.columns.size()) {
        all();
        break;
      }
      for (std::size_t i = 0; i < result.columns.size(); ++i)
        result.columns[i].insert(
          result.columns[i].end(), child.columns[i].begin(), child.columns[i].end());
    }
  } else
    all();
  if (force_all) mark_semantic(result.inputs);
  return result;
}

void require_complete_native_scan_schema(const sirius::op::sirius_physical_table_scan& scan)
{
  for (std::size_t column_idx = 0; column_idx < scan.types.size(); ++column_idx) {
    auto const& type = scan.types[column_idx];
    if (sirius::get_cudf_type(type)) { continue; }
    throw duckdb::NotImplementedException(
      "GPU scan output column %llu (%s) has no native cuDF "
      "carrier",
      static_cast<unsigned long long>(column_idx),
      type.to_string());
  }
}

op::scan::eligibility_verdict finish_scan_certification(op::sirius_physical_table_scan& scan,
                                                        op::scan::certification_result result,
                                                        scan_contract_provenance& provenance,
                                                        uint64_t elapsed_us)
{
  using namespace op::scan;
  result.semantic_columns                = std::move(scan.semantic_columns);
  result.cost.delete_preparation_time_us = scan.delete_preparation_time_us;
  result.cost.added_time_us += elapsed_us + std::exchange(provenance.lineage_time_us, 0);
  result.cost.added_bytes = sizeof(eligibility_certificate) + result.reason_text.capacity() +
                            (result.semantic_columns.capacity() + 7) / 8;
  if (scan.bound_view) {
    auto const& metrics                 = scan.bound_view->metrics;
    result.cost.inherited_capture_bytes = metrics.canonical_capacity + metrics.evidence_capacity;
    result.cost.borrowed_files          = metrics.file_count;
  }
  // Injection is a charged amount, not a sleep; wall time outside certify is never charged.
  if (!scan.pre_declined && !provenance.budget.declines()) {
    result.cost.added_time_us += provenance.injections.certification_delay_ms * 1000;
    result.cost.added_bytes += provenance.injections.certification_bytes;
  }
  provenance.budget.charge(std::chrono::microseconds{result.cost.added_time_us},
                           result.cost.added_bytes);
  if (!scan.pre_declined && result.verdict != eligibility_verdict::unsupported &&
      provenance.budget.declines()) {
    result.verdict     = eligibility_verdict::incomplete;
    result.reason      = provenance.budget.time_exceeded() ? verdict_reason::budget_time
                                                           : verdict_reason::budget_bytes;
    result.reason_text = "GPU scan certification test budget exceeded";
  }
  auto const verdict = result.verdict;
  scan.read_views->record_verdict(scan.contract_id, result);
  return verdict;
}

/// A declared scan that is not certified has no other way to run: its statement reports why.
void note_declared_decline(connector const& source,
                           op::scan::eligibility_verdict verdict,
                           duckdb::ClientContext& context)
{
  namespace lake = op::scan::lake;
  if (source.kind != op::scan::source_kind::lake_scan ||
      verdict == op::scan::eligibility_verdict::supported)
    return;
  lake::statement_report_of(context)->note(lake::reason::lake_missing_evidence,
                                           lake::phase::validation);
}

//! Record one verdict per scan before lowering any source in the tree.
void certify_table_scan(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& table_scan_slot,
                        const sirius::operator_params& op_params,
                        duckdb::ClientContext& context,
                        scan_contract_provenance& contract_provenance)
{
  // Table-in-out functions wear a TABLE_SCAN with children — skip them; wrapping would change
  // a child layout the converter and downstream operators don't expect.
  if (!table_scan_slot->children.empty()) { return; }

  auto& scan        = table_scan_slot->Cast<sirius::op::sirius_physical_table_scan>();
  const auto& fn    = scan.function.GetName().GetIdentifierName();
  auto const* entry = lookup_connector(scan.function, scan.bind_data.get(), context);
  if (!entry || !entry->lower) {
    throw duckdb::NotImplementedException(
      "Table function '%s' is not supported in Sirius (unverified scan source)", fn);
  }
  if (!scan.read_views) {
    throw std::runtime_error("GPU scan has no query-local read-view registry");
  }

  using namespace sirius::op::scan;
  ++contract_provenance.certification_scan_index;
  if (scan.pre_declined) {
    // A connector-owned capture can retain its original semantic binding without
    // resolving a file inventory. Keep it even when its GPU profile is closed:
    // correspondence must not lose the snapshot of a refused scan occurrence.
    // Other sources keep the existing pre-capture refusal order.
    if (entry->capture) {
      scan.bound_view = std::make_shared<bound_read_view const>(
        entry->capture(scan.function, scan.bind_data.get(), context));
    }
    scan.contract_id = scan.read_views->allocate_declined_scan(scan, *entry);
    certification_result result;
    result.verdict     = scan.pre_declined->verdict;
    result.reason      = scan.pre_declined->reason;
    result.reason_text = scan.pre_declined->text;
    note_declared_decline(
      *entry, finish_scan_certification(scan, std::move(result), contract_provenance, 0), context);
    return;
  }

  scan.contract_file_paths = resolve_parquet_scan_file_paths(
    scan.function.GetName().GetIdentifierName(), scan.bind_data.get(), scan.parameters);
  scan.bound_view = std::make_shared<sirius::op::scan::bound_read_view const>(
    sirius::op::scan::capture_bound_read_view(scan, context, scan.contract_file_paths));

  sirius::op::scan::column_requirements columns;
  columns.column_ids     = scan.column_ids;
  columns.projection_ids = scan.projection_ids;
  for (auto const& column : scan.column_ids) {
    if (column.IsRowIdColumn()) columns.requires_row_id = true;
    if (column.IsVirtualColumn() && column.HasPrimaryIndex()) {
      columns.virtual_columns.push_back(column.GetPrimaryIndex());
    }
  }
  sirius::op::scan::predicate_contract predicates;
  predicates.pushdown_mode = std::to_string(static_cast<uint8_t>(entry->filter_mode));
  if (scan.table_filters) {
    duckdb::MemoryStream buffer;
    duckdb::BinarySerializer::Serialize(*scan.table_filters, buffer);
    predicates.static_filter_fingerprint.assign(reinterpret_cast<char const*>(buffer.GetData()),
                                                buffer.GetPosition());
  }

  auto materializer_kind = sirius::op::scan::materializer_kind::parquet;
  if (entry->kind == sirius::op::scan::source_kind::duckdb_native) {
    materializer_kind = sirius::op::scan::materializer_kind::duckdb_native;
  } else if (entry->function_name == "iceberg_scan") {
    materializer_kind = sirius::op::scan::materializer_kind::iceberg;
  }
  scan.contract_id =
    sirius::op::scan::allocate_scan_contract(*scan.read_views,
                                             contract_provenance.window_id,
                                             contract_provenance.finalize_generation,
                                             scan.scan_node_id,
                                             scan.bound_view,
                                             std::move(columns),
                                             std::move(predicates),
                                             {materializer_kind, entry->registry_profile},
                                             scan.duckdb_types,
                                             scan.table_index);
  auto started = std::chrono::steady_clock::now();
  certification_result result;
  try {
    require_complete_native_scan_schema(scan);
  } catch (duckdb::NotImplementedException const& error) {
    result.verdict     = eligibility_verdict::unsupported;
    result.reason      = verdict_reason::carrier_missing;
    result.reason_text = duckdb::ErrorData(error).Message();
  }
  if (result.verdict == eligibility_verdict::not_evaluated) {
    if (contract_provenance.budget.declines()) {
      result.verdict     = eligibility_verdict::incomplete;
      result.reason      = contract_provenance.budget.time_exceeded() ? verdict_reason::budget_time
                                                                      : verdict_reason::budget_bytes;
      result.reason_text = "GPU scan certification test budget exceeded";
    } else {
      result = entry->certify(
        scan.read_views->entry(scan.contract_id).contract, scan, context, contract_provenance);
    }
  }
  auto const& injected = contract_provenance.injections.scan_verdict;
  auto separator       = injected.find('@');
  auto value           = injected.substr(0, separator);
  uint64_t target =
    separator == std::string::npos ? 1 : std::stoull(injected.substr(separator + 1));
  if (!value.empty() && target == contract_provenance.certification_scan_index &&
      result.verdict == eligibility_verdict::supported) {
    result.verdict =
      value == "unsupported" ? eligibility_verdict::unsupported : eligibility_verdict::incomplete;
    result.reason =
      value == "unsupported" ? verdict_reason::carrier_missing : verdict_reason::evidence_missing;
    result.reason_text = "Injected GPU scan certification " + value;
  }
  auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - started)
                   .count();
  note_declared_decline(
    *entry,
    finish_scan_certification(scan, std::move(result), contract_provenance, elapsed),
    context);
}

void lower_table_scan(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
                      sirius::operator_params const& params,
                      duckdb::ClientContext& context)
{
  if (!slot->children.empty()) return;
  auto& scan = slot->Cast<sirius::op::sirius_physical_table_scan>();
  require_complete_native_scan_schema(scan);
  auto const* entry = lookup_connector(scan.function, scan.bind_data.get(), context);
  if (!entry || !entry->lower || !scan.contract_id ||
      scan.read_views->entry(scan.contract_id).eligibility.verdict !=
        sirius::op::scan::eligibility_verdict::supported) {
    throw std::logic_error("scan lowering requires a supported verdict");
  }
  auto state = context.registered_state
                 ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                 : nullptr;
  if (state) state->record_scan_lowering(scan.contract_id);
  if (params.distributed()) { check_distributed_scan(scan, *entry, context); }
  slot = entry->lower(scan, params, context, entry->filter_mode);
}

// Certify every TABLE_SCAN in the subtree.
void certify_scans_recursive(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
                             sirius::operator_params const& params,
                             duckdb::ClientContext& context,
                             scan_contract_provenance& provenance)
{
  if (!slot) return;
  for (auto& child : slot->children)
    certify_scans_recursive(child, params, context, provenance);
  using type = sirius::op::SiriusPhysicalOperatorType;
  if (slot->type == type::TABLE_SCAN) certify_table_scan(slot, params, context, provenance);
}

//! Replace a COLUMN_DATA_SCAN, EMPTY_RESULT, or DUMMY_SCAN slot in place with a GPU_VALUES
//! source. Unlike the scan-companion wraps, no leaf child and no extra pipeline is created:
//! GPU_VALUES is a first-class in-pipeline source driven by the normal task creation
//! loop, exactly like GPU_SCAN (same shape as wrap_table_scan_source's replace path).
//! The viability gates run BEFORE the collection is moved out so an unsupported type or oversized
//! single-task source falls back to DuckDB CPU with its data intact.
void replace_with_gpu_values(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
                             std::size_t max_source_bytes)
{
  if (!slot->children.empty()) { return; }

  duckdb::unique_ptr<sirius::op::sirius_physical_gpu_values> gpu_values;
  switch (slot->type) {
    case sirius::op::SiriusPhysicalOperatorType::COLUMN_DATA_SCAN: {
      auto& col_scan = slot->Cast<sirius::op::sirius_physical_column_data_scan>();
      sirius::op::sirius_physical_gpu_values::throw_if_unsupported_types(slot->types);
      sirius::op::sirius_physical_gpu_values::throw_if_collection_too_large(*col_scan.collection,
                                                                            max_source_bytes);
      gpu_values = duckdb::make_uniq<sirius::op::sirius_physical_gpu_values>(
        slot->types, slot->estimated_cardinality, std::move(col_scan.collection));
      break;
    }
    case sirius::op::SiriusPhysicalOperatorType::DUMMY_SCAN:
      sirius::op::sirius_physical_gpu_values::throw_if_unsupported_types(slot->types);
      gpu_values = duckdb::make_uniq<sirius::op::sirius_physical_gpu_values>(
        slot->types, slot->estimated_cardinality, /*produce_single_row=*/true);
      break;
    case sirius::op::SiriusPhysicalOperatorType::EMPTY_RESULT:
      sirius::op::sirius_physical_gpu_values::throw_if_unsupported_types(slot->types);
      gpu_values = duckdb::make_uniq<sirius::op::sirius_physical_gpu_values>(
        slot->types, slot->estimated_cardinality, /*produce_single_row=*/false);
      break;
    default: return;
  }
  slot = std::move(gpu_values);
}

//! When a grouped aggregate merges partials early, from what the GPUs and the host hold before they
//! spill. The test-only setting replaces that size. Zero never merges early.
sirius::op::early_merge_limits early_merge_limits(duckdb::ClientContext& context)
{
  auto const sirius_ctx = context.registered_state
                            ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                            : nullptr;
  if (!sirius_ctx) { return {}; }
  std::uint64_t memory = 0;
  for (auto const& space : sirius_ctx->get_config().get_memory_space_configs()) {
    if (auto const* gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&space)) {
      memory += gpu->downgrade_trigger_threshold();
    } else if (auto const* host =
                 std::get_if<cucascade::memory::host_memory_space_config>(&space)) {
      memory += host->downgrade_trigger_threshold();
    }
  }
  // A merge holds its input, their concatenation and the result.
  sirius::op::early_merge_limits limits{
    .memory_bytes = memory,
    .merge_bytes  = sirius_ctx->get_config().smallest_gpu_downgrade_threshold() / 16};
  duckdb::Value setting;
  if (context.TryGetCurrentSetting("early_grouped_merge_bytes", setting) && !setting.IsNull()) {
    if (auto const bytes = setting.GetValue<std::uint64_t>(); bytes > 0) {
      limits.memory_bytes = bytes;
    }
  }
  return limits;
}

//! Replace a HASH_GROUP_BY slot with `GROUPED_AGGREGATE_MERGE → PARTITION → HASH_GROUP_BY →
//! original_input`: the original stays the per-thread sink, PARTITION buckets for the merge.
//! The aggregate's physical sidecar (narrow group keys, native aggregate outputs) is copied onto
//! both wrappers: PARTITION forwards the partial-aggregate batches unchanged, and the merge
//! re-groups with raw key views so its output carriers equal the aggregate's.
void wrap_hash_group_by(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
                        const sirius::operator_params& op_params,
                        duckdb::SiriusContext* compressed_materialization_observer,
                        sirius::op::early_merge_limits early_merge)
{
  wrap_above(slot, [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> hgb_op) {
    auto* hgb_ptr = hgb_op.get();

    // Construct the merge while the child still carries the final SQL schema. COUNT(DISTINCT)
    // emits LIST sets locally and only becomes BIGINT after merge post-processing;
    // STDDEV_SAMP emits count/mean/M2 STRUCT states and only becomes DOUBLE after merge; the local
    // schema puts FIRST columns after the partials.
    auto merge = duckdb::make_uniq<sirius::op::sirius_physical_grouped_aggregate_merge>(
      &hgb_ptr->Cast<sirius::op::sirius_physical_grouped_aggregate>(),
      op_params.hash_partition_bytes);
    if (hgb_ptr->has_physical_overrides()) {
      merge->set_physical_types(hgb_ptr->get_physical_types());
    }

    auto& grouped = hgb_ptr->Cast<sirius::op::sirius_physical_grouped_aggregate>();
    bool const has_supported_count_distinct_layout =
      grouped.has_count_distinct && !grouped.has_avg && !grouped.has_first() &&
      !hgb_ptr->has_physical_overrides() &&
      hgb_ptr->types.size() == grouped.num_output_group_columns() + grouped.aggregate_slots.size();
    if (grouped.has_stddev_samp() || grouped.has_first()) {
      hgb_ptr->types = grouped.local_types;
    } else if (has_supported_count_distinct_layout) {
      hgb_ptr->types = grouped.get_count_distinct_local_output_types();
    }
    // A wide integer SUM's partials are INT64 or DECIMAL128, batch by batch, until the merge
    // reconciles them; both the aggregate and PARTITION may emit either.
    auto alternate_types = grouped.wide_integer_sum_partial_types();
    hgb_ptr->set_alternate_physical_types(alternate_types);

    // Only aggregate-fanout partitions use runtime size estimation.
    auto partition = duckdb::make_uniq<sirius::op::sirius_physical_partition>(
      hgb_ptr->types,
      hgb_ptr->estimated_cardinality,
      sirius::op::partition_spec{grouped.get_output_grouping_indices(), {}, true},
      sirius::op::MemoryBarrierType::FULL,
      compressed_materialization_observer,
      op_params.enable_runtime_size_estimation);
    auto* partition_ptr = partition.get();
    if (hgb_ptr->has_physical_overrides()) {
      partition->set_physical_types(hgb_ptr->get_physical_types());
    }
    partition->set_alternate_physical_types(std::move(alternate_types));
    partition->children.push_back(std::move(hgb_op));

    // Bind merge sizing independently of the local aggregate's explicit key description.
    sirius::op::bind_partition_input(*merge, *partition_ptr, early_merge);
    merge->children.push_back(std::move(partition));
    return merge;
  });
}

//! Replace an UNGROUPED_AGGREGATE slot with `UNGROUPED_AGGREGATE_MERGE → UNGROUPED_AGGREGATE →
//! original_input`. No PARTITION: the merge consumes the single per-thread accumulator directly.
void wrap_ungrouped_aggregate(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot)
{
  wrap_above(slot, [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> ungrouped_op) {
    auto* ungrouped_ptr = ungrouped_op.get();
    auto merge          = duckdb::make_uniq<sirius::op::sirius_physical_ungrouped_aggregate_merge>(
      &ungrouped_ptr->Cast<sirius::op::sirius_physical_ungrouped_aggregate>());
    // MERGE_AGGREGATE keeps the final SQL schema copied above. The child emits per-task
    // accumulator carriers instead: AVG is SUM + COUNT, so its runtime width is larger than the
    // final width. Recording that schema on the child keeps task-level output validation exact.
    ungrouped_ptr->types = ungrouped_ptr->Cast<sirius::op::sirius_physical_ungrouped_aggregate>()
                             .get_local_output_types();
    merge->children.push_back(std::move(ungrouped_op));
    return merge;
  });
}

//! Replace a TOP_N slot with `TOP_N_MERGE → TOP_N → original_input`.
void wrap_top_n(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot)
{
  wrap_above(slot, [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> topn_op) {
    auto* topn_ptr = &topn_op->Cast<sirius::op::sirius_physical_top_n>();
    auto merge     = duckdb::make_uniq<sirius::op::sirius_physical_top_n_merge>(topn_ptr);
    merge->children.push_back(std::move(topn_op));
    return merge;
  });
}

//! Replace an ORDER_BY slot with `MERGE_SORT → SORT_PARTITION → SORT_SAMPLE → SORT_KEY_SAMPLE →
//! ORDER_BY → original_input`, built by `build_sort_exchange` with every sort key used for the
//! range boundaries.
void wrap_order_by(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
                   const sirius::operator_params& op_params)
{
  wrap_above(slot, [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> order_op) {
    if (order_op->children.empty()) {
      throw std::runtime_error(
        "[sirius_physical_plan_generator::wrap_order_by] ORDER_BY has no child input");
    }
    // Rows equal on the full sort key are interchangeable, so they may be split across ranges.
    return sirius::planner::build_sort_exchange(
      duckdb::unique_ptr_cast<sirius::op::sirius_physical_operator,
                              sirius::op::sirius_physical_order>(std::move(order_op)),
      sirius::planner::sort_exchange_options::from(op_params, sirius::op::split_equal_keys::yes));
  });
}

//! Extract the join's initial whole-partition requirement at the wrapping boundary.
bool join_concat_all(sirius::op::sirius_physical_operator const& join, bool is_build)
{
  using T = sirius::op::SiriusPhysicalOperatorType;
  if (join.type == T::NESTED_LOOP_JOIN) {
    // The join runs one task per batch pair, so the side that rows are padded, kept or marked
    // against must arrive whole.
    auto const& nested_loop_join = join.Cast<sirius::op::sirius_physical_nested_loop_join>();
    switch (nested_loop_join.join_type) {
      case duckdb::JoinType::INNER: return false;
      case duckdb::JoinType::LEFT:
      case duckdb::JoinType::SEMI:
      case duckdb::JoinType::ANTI:
      case duckdb::JoinType::MARK: return is_build;
      case duckdb::JoinType::RIGHT: return !is_build;
      case duckdb::JoinType::OUTER: return true;
      default:
        throw duckdb::NotImplementedException(
          "sirius_physical_nested_loop_join: unsupported join type: " +
          duckdb::JoinTypeToString(nested_loop_join.join_type));
    }
  }
  auto const& hash_join = join.Cast<sirius::op::sirius_physical_hash_join>();
  // A join that preserves a side it can record matches for (LEFT, ANTI, RIGHT, FULL OUTER, and a
  // RIGHT ANTI that keeps no build) pairs each probe batch with each build batch of its partition
  // and decides the unmatched rows itself, so both sides may stay in batches. A join that keeps
  // its hash table asks for the whole build again when it picks that mode. A join that counts its
  // build matches emits one row per build key and batch, so a key's build rows must share a batch.
  if (hash_join.can_record_matches()) { return is_build && hash_join.build_counts().has_value(); }
  switch (hash_join.join_type) {
    case duckdb::JoinType::LEFT:
    case duckdb::JoinType::SINGLE:
    case duckdb::JoinType::SEMI:
    case duckdb::JoinType::ANTI:
    // Every probe row must see its partition's whole build to get one mark; MARK may run
    // hash-partitioned STANDARD, like SEMI.
    case duckdb::JoinType::MARK: return is_build;
    case duckdb::JoinType::RIGHT_SEMI:
    case duckdb::JoinType::RIGHT_ANTI:
      // A kept-build join folds its build into one hash table per partition and streams the probe.
      if (hash_join.kept_build_streaming()) { return is_build; }
      return !is_build;
    case duckdb::JoinType::RIGHT: return !is_build;
    case duckdb::JoinType::OUTER: return true;
    case duckdb::JoinType::INNER: return false;
    default:
      throw duckdb::NotImplementedException("sirius_physical_hash_join: unsupported join type: " +
                                            duckdb::JoinTypeToString(hash_join.join_type));
  }
}

//! Wrap `join_op.children[child_idx]` with `CONCAT → PARTITION → original_child`. `is_build`
//! identifies the join edge; CONCAT receives only the resulting grouping requirement.
void wrap_join_child(sirius::op::sirius_physical_operator& join_op,
                     std::size_t child_idx,
                     bool is_build,
                     const sirius::operator_params& op_params,
                     duckdb::SiriusContext* compressed_materialization_observer)
{
  D_ASSERT(join_op.type == sirius::op::SiriusPhysicalOperatorType::HASH_JOIN ||
           join_op.type == sirius::op::SiriusPhysicalOperatorType::NESTED_LOOP_JOIN);
  sirius::op::partition_spec spec;
  if (join_op.type == sirius::op::SiriusPhysicalOperatorType::HASH_JOIN) {
    for (auto const& key : join_op.Cast<sirius::op::sirius_physical_hash_join>().prepared_keys()) {
      spec.key_columns.push_back(is_build ? key.right_index : key.left_index);
      spec.key_cast_types.push_back(key.type);
    }
  } else {
    spec.mode = sirius::op::partition_mode::single;
  }
  wrap_child(
    join_op, child_idx, [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> child_orig) {
      // Capture types/cardinality before the child is moved into PARTITION.
      auto child_types    = child_orig->types;
      auto est_card       = child_orig->estimated_cardinality;
      auto child_physical = child_orig->has_physical_overrides() ? child_orig->get_physical_types()
                                                                 : std::vector<cudf::data_type>{};

      if (is_build && join_op.type == sirius::op::SiriusPhysicalOperatorType::HASH_JOIN) {
        auto& join = join_op.Cast<sirius::op::sirius_physical_hash_join>();
        if ((join.join_type == duckdb::JoinType::RIGHT_SEMI ||
             join.join_type == duckdb::JoinType::RIGHT_ANTI) &&
            join.publishes_dynamic_filters() &&
            join.dynamic_filter_plan().multi_partition_enabled()) {
          auto publish = duckdb::make_uniq<sirius::op::sirius_physical_build_filter>(
            child_types, est_card, join.dynamic_filter_session());
          if (!child_physical.empty()) { publish->set_physical_types(child_physical); }
          publish->children.push_back(std::move(child_orig));
          child_orig = std::move(publish);
        }
      }

      auto concat = duckdb::make_uniq<sirius::op::sirius_physical_concat>(
        child_types, est_card, join_concat_all(join_op, is_build), op_params.concat_batch_bytes);
      auto partition = duckdb::make_uniq<sirius::op::sirius_physical_partition>(
        std::move(child_types),
        est_card,
        std::move(spec),
        sirius::op::MemoryBarrierType::FULL,
        compressed_materialization_observer);
      if (!child_physical.empty()) {
        partition->set_physical_types(child_physical);
        concat->set_physical_types(std::move(child_physical));
      }
      partition->children.push_back(std::move(child_orig));
      concat->children.push_back(std::move(partition));
      return concat;
    });
}

//! Wrap each child of a DENSE_COUNT_JOIN with a bare `PARTITION → original_child`, so the fused
//! operator consumes one partition of each side per task instead of both inputs whole.
//!
//! No CONCAT, unlike the join wrap: CONCAT exists to fold a join's build side into one batch for
//! its hash table, and this operator builds no hash table — it drains whole partitions.
//!
//! Bind preserved and counted inputs explicitly. The policy waits for both inputs before
//! sizing their combined working set.
void wrap_dense_count_join(sirius::op::sirius_physical_operator& dense_count_op,
                           duckdb::SiriusContext* compressed_materialization_observer)
{
  D_ASSERT(dense_count_op.type == sirius::op::SiriusPhysicalOperatorType::DENSE_COUNT_JOIN);
  D_ASSERT(dense_count_op.children.size() == 2);
  auto& dense_count = dense_count_op.Cast<sirius::op::sirius_physical_dense_count_join>();

  // children[0] is the preserved side, children[1] the counted side (stamped by
  // try_plan_dense_count_join).
  for (std::size_t child_idx = 0; child_idx < 2; ++child_idx) {
    bool const is_build = (child_idx == 0);
    wrap_child(dense_count_op,
               child_idx,
               [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> child_orig) {
                 auto child_types    = child_orig->types;
                 auto est_card       = child_orig->estimated_cardinality;
                 auto child_physical = child_orig->has_physical_overrides()
                                         ? child_orig->get_physical_types()
                                         : std::vector<cudf::data_type>{};

                 auto partition = duckdb::make_uniq<sirius::op::sirius_physical_partition>(
                   std::move(child_types),
                   est_card,
                   sirius::op::partition_spec{{static_cast<int>(
                     is_build ? dense_count.preserved_key_idx() : dense_count.counted_key_idx())}},
                   sirius::op::MemoryBarrierType::FULL,
                   compressed_materialization_observer);
                 if (!child_physical.empty()) {
                   partition->set_physical_types(std::move(child_physical));
                 }
                 partition->children.push_back(std::move(child_orig));
                 return partition;
               });
  }
  sirius::op::bind_partition_inputs(
    dense_count,
    dense_count_op.children[0]->Cast<sirius::op::sirius_physical_partition>(),
    dense_count_op.children[1]->Cast<sirius::op::sirius_physical_partition>());
}

// Bind the exact wrappers just constructed by this pass. Conversion does not discover roles.
void bind_wrapped_join(sirius::op::sirius_physical_operator& join_op, bool probe_drives)
{
  if (join_op.children.size() != 2) { throw std::logic_error("partitioned join needs two inputs"); }
  auto& build_concat = join_op.children[1]->Cast<sirius::op::sirius_physical_concat>();
  auto& build        = build_concat.children[0]->Cast<sirius::op::sirius_physical_partition>();
  auto& probe_concat = join_op.children[0]->Cast<sirius::op::sirius_physical_concat>();
  auto& probe        = probe_concat.children[0]->Cast<sirius::op::sirius_physical_partition>();
  if (join_op.type == sirius::op::SiriusPhysicalOperatorType::HASH_JOIN) {
    auto& join              = join_op.Cast<sirius::op::sirius_physical_hash_join>();
    auto* kept_probe_concat = join.kept_build_streaming() ? &probe_concat : nullptr;
    sirius::op::bind_partition_inputs(
      join, build, probe, &build_concat, probe_drives, &probe_concat, kept_probe_concat);
  } else {
    sirius::op::bind_partition_inputs(
      join_op.Cast<sirius::op::sirius_physical_nested_loop_join>(), build, probe);
  }
}

//! Wrap both children of a HASH_JOIN / NESTED_LOOP_JOIN with the CONCAT/PARTITION feeder
//! chain (probe = children[0], build = children[1]) and bind the two inputs. A right-family hash
//! join is sized from its probe side, except a kept-build RIGHT_SEMI/RIGHT_ANTI, which is sized
//! from its build side.
void wrap_join(sirius::op::sirius_physical_operator& join_op,
               const sirius::operator_params& op_params,
               duckdb::SiriusContext* compressed_materialization_observer)
{
  if (join_op.children.size() != 2) { throw std::logic_error("partitioned join needs two inputs"); }
  wrap_join_child(
    join_op, /*child_idx=*/0, /*is_build=*/false, op_params, compressed_materialization_observer);
  wrap_join_child(
    join_op, /*child_idx=*/1, /*is_build=*/true, op_params, compressed_materialization_observer);
  bool probe_drives = false;
  if (join_op.type == sirius::op::SiriusPhysicalOperatorType::HASH_JOIN) {
    auto& hash_join = join_op.Cast<sirius::op::sirius_physical_hash_join>();
    // A streamed join that pads unmatched build rows may make its NULL probe columns from the
    // probe's types, before any probe batch arrives, and those types do not hold a LIST or
    // STRUCT column's children. A join that counts its build matches makes no probe columns.
    bool const nested_probe =
      std::ranges::any_of(hash_join.children[0]->types, [](sirius::logical_type const& type) {
        return type.id() == sirius::type_id::LIST || type.id() == sirius::type_id::STRUCT;
      });
    bool const right_stream =
      op_params.stream_right_joins && hash_join.join_type == duckdb::JoinType::RIGHT &&
      !hash_join.is_mixed_join() && (hash_join.build_counts().has_value() || !nested_probe);
    hash_join.set_right_may_stream(right_stream);
    if (hash_join.build_counts() && !right_stream) {
      throw std::logic_error("a hash join counting its build matches must stream its probe");
    }
    probe_drives =
      hash_join.is_right_family() && !hash_join.kept_build_streaming() && !right_stream;
  }
  bind_wrapped_join(join_op, probe_drives);
}

//! Terminate one UNION arm with a `PASSTHROUGH_SINK`. Where a join arm needs `PARTITION -> CONCAT`
//! (a shuffle plus a coalesce), a union needs neither, so one operator does the whole job: it
//! forwards each batch unchanged and unpartitioned into UNION's `"union_{child_idx}"` port, which
//! keeps every batch on the GPU its scan produced it on. The sink owns that port name — the wiring
//! descriptor and the upstream `next_port_info` both retain a `string_view` into it.
void wrap_union_child(sirius::op::sirius_physical_operator& union_op, std::size_t child_idx)
{
  D_ASSERT(union_op.type == sirius::op::SiriusPhysicalOperatorType::UNION);
  wrap_child(
    union_op, child_idx, [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> child_orig) {
      // Capture cardinality before the child is moved into the sink.
      auto est_card       = child_orig->estimated_cardinality;
      auto child_physical = child_orig->has_physical_overrides() ? child_orig->get_physical_types()
                                                                 : std::vector<cudf::data_type>{};

      // The binder has already cast every arm to the union's schema.
      auto sink = duckdb::make_uniq<sirius::op::sirius_physical_passthrough_sink>(
        union_op.types, est_card, sirius::op::sirius_physical_union::port_label(child_idx));
      // Expected to be empty: the compressed-schema pass treats UNION as a native boundary and
      // restores every arm before this runs. Carried anyway so the sink never silently declares a
      // different carrier than the batches flowing through it, mirroring wrap_join_child.
      if (!child_physical.empty()) { sink->set_physical_types(std::move(child_physical)); }
      sink->children.push_back(std::move(child_orig));
      return sink;
    });
}

//! Wrap every UNION arm. `wrap_child` replaces the slot in place rather than resizing `children`,
//! so indexing over the original size is safe.
void wrap_union(sirius::op::sirius_physical_operator& union_op)
{
  D_ASSERT(union_op.children.size() >= 2);
  const auto num_children = union_op.children.size();
  for (std::size_t i = 0; i < num_children; i++) {
    wrap_union_child(union_op, i);
  }
}

//! Post-order recursive walk over the plan tree: children are rewritten before the dispatch on
//! `slot->type`, so freshly-inserted wrapper subtrees are never re-visited and no node can be
//! double-wrapped.
void insert_gpu_pipeline_operators_recursive(
  duckdb::unique_ptr<sirius::op::sirius_physical_operator>& slot,
  const sirius::operator_params& op_params,
  duckdb::ClientContext& context,
  duckdb::SiriusContext* compressed_materialization_observer,
  scan_contract_provenance const& contract_provenance)
{
  if (!slot) { return; }

  for (auto& child_slot : slot->children) {
    insert_gpu_pipeline_operators_recursive(
      child_slot, op_params, context, compressed_materialization_observer, contract_provenance);
  }

  switch (slot->type) {
    case sirius::op::SiriusPhysicalOperatorType::TABLE_SCAN:
      // Lowering a scan lists and sizes its files: a cancel takes effect between two scans.
      if (context.IsInterrupted()) { throw duckdb::InterruptException(); }
      lower_table_scan(slot, op_params, context);
      break;
    case sirius::op::SiriusPhysicalOperatorType::COLUMN_DATA_SCAN:
    case sirius::op::SiriusPhysicalOperatorType::EMPTY_RESULT:
    case sirius::op::SiriusPhysicalOperatorType::DUMMY_SCAN:
      replace_with_gpu_values(slot,
                              op_params.scan_task_batch_size == 0
                                ? sirius::config::DEFAULT_SCAN_TASK_BATCH_SIZE
                                : op_params.scan_task_batch_size);
      break;
    case sirius::op::SiriusPhysicalOperatorType::WINDOW: {
      auto const& window = slot->Cast<sirius::op::sirius_physical_window>();
      std::vector<duckdb::idx_t> keys(window.partition_columns().begin(),
                                      window.partition_columns().end());
      if (window.input_exchange() == sirius::op::window_exchange::sorted) {
        slot->children[0] = sirius::planner::build_window_sort_exchange(
          std::move(slot->children[0]),
          keys,
          window.order(),
          slot->estimated_cardinality,
          // A window partition must stay whole in one range.
          sirius::planner::sort_exchange_options::from(op_params,
                                                       sirius::op::split_equal_keys::no));
      } else if (window.input_exchange() == sirius::op::window_exchange::sorted_full_key) {
        auto range_index  = std::make_shared<sirius::op::window_range_index>();
        auto indexed_sort = sirius::planner::build_window_sort_exchange(
          std::move(slot->children[0]),
          keys,
          window.order(),
          slot->estimated_cardinality,
          sirius::planner::sort_exchange_options::from(op_params,
                                                       sirius::op::split_equal_keys::yes),
          range_index,
          window.restore_key_types());
        auto slicer = duckdb::make_uniq<sirius::op::sirius_physical_window_ghost_slice>(
          window.prepared_types(),
          slot->estimated_cardinality,
          *window.framed_plan(),
          std::move(range_index));
        slicer->children.push_back(std::move(indexed_sort));
        slot->children[0] = std::move(slicer);
      } else {
        slot->children[0] = build_window_exchange(std::move(slot->children[0]),
                                                  keys,
                                                  slot->estimated_cardinality,
                                                  op_params.hash_partition_bytes);
      }
      break;
    }
    case sirius::op::SiriusPhysicalOperatorType::HASH_GROUP_BY:
      wrap_hash_group_by(
        slot, op_params, compressed_materialization_observer, early_merge_limits(context));
      break;
    case sirius::op::SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE:
      wrap_ungrouped_aggregate(slot);
      break;
    case sirius::op::SiriusPhysicalOperatorType::ORDER_BY: wrap_order_by(slot, op_params); break;
    case sirius::op::SiriusPhysicalOperatorType::TOP_N: wrap_top_n(slot); break;
    case sirius::op::SiriusPhysicalOperatorType::HASH_JOIN:
    case sirius::op::SiriusPhysicalOperatorType::NESTED_LOOP_JOIN:
      wrap_join(*slot, op_params, compressed_materialization_observer);
      break;
    case sirius::op::SiriusPhysicalOperatorType::DENSE_COUNT_JOIN:
      wrap_dense_count_join(*slot, compressed_materialization_observer);
      break;
    case sirius::op::SiriusPhysicalOperatorType::STREAMING_LIMIT: {
      // Children are fully expanded: global ORDER BY/TOP N now end in their merge operators.
      // An unresolved INSERTION_ORDER leaf is not proof of unordered input.
      auto const has_inline_replicate = [](sirius::op::sirius_physical_operator const& input) {
        auto const* current = &input;
        while (!current->is_source()) {
          if (current->type == sirius::op::SiriusPhysicalOperatorType::REPLICATE) { return true; }
          if (current->children.size() != 1) { break; }
          current = current->children.front().get();
        }
        return false;
      };
      // REPLICATE can return several batches in one task, including through projection/filter.
      // The barrier publishes them separately so LIMIT's one-batch claims remain valid.
      if (slot->children.at(0)->output_order() == sirius::OrderPreservationType::NO_ORDER &&
          !has_inline_replicate(*slot->children.at(0))) {
        auto& limit      = slot->Cast<sirius::op::sirius_physical_streaming_limit>();
        auto replacement = duckdb::make_uniq<sirius::op::sirius_physical_unordered_streaming_limit>(
          limit.types, limit.spec, limit.estimated_cardinality, limit.parallel);
        if (limit.has_physical_overrides()) {
          replacement->set_physical_types(limit.get_physical_types());
        }
        replacement->children = std::move(limit.children);
        slot                  = std::move(replacement);
        break;
      }
      // Claims require complete, position-addressable input before any limit task executes.
      wrap_child(*slot, 0, [](duckdb::unique_ptr<sirius::op::sirius_physical_operator> child) {
        auto sink = duckdb::make_uniq<sirius::op::sirius_physical_passthrough_sink>(
          child->types, child->estimated_cardinality, "default");
        if (child->has_physical_overrides()) {
          sink->set_physical_types(child->get_physical_types());
        }
        sink->children.push_back(std::move(child));
        return sink;
      });
      break;
    }
    case sirius::op::SiriusPhysicalOperatorType::UNION: wrap_union(*slot); break;
    default: break;
  }
}

/// Whether scans of this plan may install physical sidecars, which the compressed-schema passes
/// then propagate: a setting that installs them (compressed materialization for numeric carriers,
/// the dictionary carrier for strings) is on, and the Sirius runtime that holds the plan sidecar is
/// registered on the context.
bool physical_sidecars_enabled(duckdb::ClientContext& context)
{
  if (!context.registered_state) { return false; }
  auto state = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  return state != nullptr && (duckdb::compressed_materialization_enabled(context) ||
                              duckdb::dictionary_carrier_enabled(context));
}

}  // namespace

scan_contract_provenance standalone_scan_contract_provenance()
{
  return scan_contract_provenance{std::nullopt, reserve_standalone_plan_generation()};
}

duckdb::unique_ptr<op::sirius_physical_operator> assemble_parquet_scan_leaf(
  std::unique_ptr<op::scan::parquet_ingestible_table_info> info,
  gpu_scan_leaf_spec const& spec,
  operator_params const& op_params,
  op::scan::dynamic_filter_apply_mode mode,
  duckdb::SiriusContext* sirius_ctx)
{
  auto prepared = prepare_scan_source(std::move(info), spec);
  if (prepared.empty_source) { return std::move(prepared.empty_source); }
  return assemble_gpu_scan_leaf(std::move(prepared.ingestible), spec, op_params, mode, sirius_ctx);
}

duckdb::unique_ptr<op::sirius_physical_operator> lower_prepared_scan(
  std::shared_ptr<op::scan::gpu_ingestible> ingestible,
  op::sirius_physical_table_scan const& scan,
  operator_params const& params,
  duckdb::ClientContext& context,
  op::scan::dynamic_filter_apply_mode mode)
{
  if (!ingestible) throw std::logic_error("prepared scan has no materializer");
  auto runtime = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto spec    = leaf_spec_of(scan);
  add_admission_hint(spec, scan, params, context);
  return assemble_gpu_scan_leaf(std::move(ingestible), spec, params, mode, runtime.get());
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator> lower_native_scan(
  sirius::op::sirius_physical_table_scan& scan,
  sirius::operator_params const& op_params,
  duckdb::ClientContext& context,
  sirius::op::scan::dynamic_filter_apply_mode mode)
{
  auto sirius_ctx = context.registered_state
                      ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                      : nullptr;
  auto leaf       = make_gpu_scan_leaf(build_duckdb_native_table_info(scan, op_params, context),
                                 scan,
                                 op_params,
                                 mode,
                                 sirius_ctx.get(),
                                 context);
  if (sirius_ctx) { sirius_ctx->observe_native_checkpoint_for_testing(context, "native_leaf"); }
  return leaf;
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator> lower_parquet_scan(
  sirius::op::sirius_physical_table_scan& scan,
  sirius::operator_params const& op_params,
  duckdb::ClientContext& context,
  sirius::op::scan::dynamic_filter_apply_mode mode)
{
  auto sirius_ctx = context.registered_state
                      ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                      : nullptr;
  auto table_info = build_parquet_table_info(scan, op_params, context);
  // DuckDB may bind an explicit file list after opening only its first file. Sirius opens every
  // resolved file later, so install the matching secret snapshot for each path before the bind
  // data moves into the GPU ingestible.
  install_parquet_s3_configs(*table_info, context, sirius_ctx.get());
  // The FFI refuses remote LocalFiles inputs before binding, so its registered ranges are local.
  if (auto byte_ranges = context.registered_state->Get<sirius::planner::scan_byte_ranges_state>(
        sirius::planner::scan_byte_ranges_state::kStateKey)) {
    attach_byte_ranges(*table_info, *byte_ranges);
  }
  return make_gpu_scan_leaf(
    std::move(table_info), scan, op_params, mode, sirius_ctx.get(), context);
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator> lower_iceberg_scan(
  sirius::op::sirius_physical_table_scan& scan,
  sirius::operator_params const& op_params,
  duckdb::ClientContext& context,
  sirius::op::scan::dynamic_filter_apply_mode mode)
{
  auto sirius_ctx = context.registered_state
                      ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                      : nullptr;
  auto table_info = build_iceberg_table_info(scan, op_params, context);
  // Iceberg resolves manifests into parquet data files. Some files may not be opened during
  // binding, so install each path's credential snapshot before the ingestible opens them later.
  install_parquet_s3_configs(*table_info, context, sirius_ctx.get());
  return make_gpu_scan_leaf(
    std::move(table_info), scan, op_params, mode, sirius_ctx.get(), context);
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator> lower_lake_scan(
  sirius::op::sirius_physical_table_scan& scan,
  sirius::operator_params const& op_params,
  duckdb::ClientContext& context,
  sirius::op::scan::dynamic_filter_apply_mode mode)
{
  auto const* bind = dynamic_cast<lake_scan_bind_data const*>(scan.bind_data.get());
  if (!bind || !bind->declaration) {
    throw duckdb::InternalException("sirius_lake_scan is missing its bound declaration");
  }
  auto const& request = *bind->declaration->entry.value;
  auto report         = sirius::op::scan::lake::statement_report_of(context);
  // An assignment without files is a source of its own: the leaf's empty case only covers a
  // file list that pruning emptied.
  if (request.files().empty()) {
    auto schema = duckdb::make_uniq<duckdb::ColumnDataCollection>(
      duckdb::Allocator::DefaultAllocator(), scan.duckdb_types);
    auto source = duckdb::make_uniq<sirius::op::sirius_physical_gpu_values>(
      scan.types, 0, duckdb::optionally_owned_ptr<duckdb::ColumnDataCollection>(std::move(schema)));
    if (scan.has_physical_overrides()) { source->set_physical_types(scan.get_physical_types()); }
    source->set_scan_occurrence(scan.read_views, scan.contract_id);
    report->mark_lowered();
    return source;
  }
  auto sirius_ctx = context.registered_state
                      ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                      : nullptr;
  auto info       = std::make_unique<sirius::op::scan::parquet_ingestible_table_info>();
  populate_parquet_schema(*info, scan, context);
  // SQL aliases are not file names. Even SELECT * must read in declaration order, not file order.
  info->names = scan.bound_view->identity->bound_names;
  if (info->projection_ids.empty()) {
    info->projection_ids.resize(info->column_ids.size());
    std::iota(info->projection_ids.begin(), info->projection_ids.end(), duckdb::idx_t{0});
  }
  auto declared      = std::make_shared<sirius::op::scan::declared_read>();
  declared->observer = bind->declaration->observer;
  declared->report   = report;
  info->resolved_file_paths.reserve(request.files().size());
  info->resolved_file_ranges.reserve(request.files().size());
  declared->file_bytes.reserve(request.files().size());
  for (auto const& file : request.files()) {
    info->resolved_file_paths.push_back(sirius::op::scan::lake::local_path_of(file.location));
    declared->file_bytes.push_back(file.size);
    auto& ranges = info->resolved_file_ranges.emplace_back();
    if (file.ranges) {
      ranges.reserve(file.ranges->size());
      for (auto const& range : *file.ranges)
        ranges.emplace_back(range.start, range.length);
    }
  }
  info->declared                 = std::move(declared);
  info->approximate_batch_size   = op_params.scan_task_batch_size;
  info->read_views               = scan.read_views;
  info->validate_declared_schema = true;
  info->cached_rows_allowed      = false;
  auto leaf = make_gpu_scan_leaf(std::move(info), scan, op_params, mode, sirius_ctx.get(), context);
  report->mark_lowered();
  return leaf;
}

void sirius_physical_plan_generator::reject_nested_column_operation(duckdb::Expression const& expr,
                                                                    std::string_view operation)
{
  // A nested-typed BOUND_REF names the offending column directly.
  if (is_nested_logical_type(expr.GetReturnType()) &&
      expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
    auto name = expr.GetName().GetIdentifierName();
    if (name.empty()) { name = expr.ToString(); }
    throw std::runtime_error("nested column operation on column '" + name + "' (" +
                             expr.GetReturnType().ToString() + ") is unsupported in " +
                             std::string(operation) +
                             ": Sirius reads and projects nested columns but cannot operate on "
                             "them yet");
  }

  // Recurse first so a column reference wins over a constructed nested value.
  duckdb::ExpressionIterator::EnumerateChildren(expr,
                                                [&operation](duckdb::Expression const& child) {
                                                  reject_nested_column_operation(child, operation);
                                                });

  // Constructed nested values (struct_pack, list constructors, ...) cannot run
  // on the GPU path either.
  if (is_nested_logical_type(expr.GetReturnType())) {
    throw std::runtime_error("nested column operation on '" + expr.ToString() + "' (" +
                             expr.GetReturnType().ToString() + ") is unsupported in " +
                             std::string(operation));
  }
}

bool sirius_physical_plan_generator::reads_case_mapping(duckdb::Expression const& expression,
                                                        duckdb::LogicalOperator const& child)
{
  if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_FUNCTION) {
    auto const& function = expression.Cast<duckdb::BoundFunctionExpression>();
    auto const id        = sirius::from_duckdb_function_name(
      function.Function().GetName().GetIdentifierName(), function.GetChildren().size());
    if (id == sirius::function_id::lower || id == sirius::function_id::upper) { return true; }
  }
  if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF &&
      child.type == duckdb::LogicalOperatorType::LOGICAL_PROJECTION) {
    auto const& projection = child.Cast<duckdb::LogicalProjection>();
    auto const index       = expression.Cast<duckdb::BoundReferenceExpression>().Index();
    return index < projection.expressions.size() &&
           reads_case_mapping(*projection.expressions[index], *projection.children[0]);
  }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(expression, [&](duckdb::Expression const& term) {
    found = found || reads_case_mapping(term, child);
  });
  return found;
}

void sirius_physical_plan_generator::reject_nested_column_type(duckdb::LogicalType const& type,
                                                               std::string_view column_name,
                                                               std::string_view operation)
{
  if (is_nested_logical_type(type)) {
    throw std::runtime_error("nested column operation on column '" + std::string(column_name) +
                             "' (" + type.ToString() + ") is unsupported in " +
                             std::string(operation) +
                             ": Sirius reads and projects nested columns but cannot operate on "
                             "them yet");
  }
}

sirius_physical_plan_generator::sirius_physical_plan_generator(duckdb::ClientContext& context)
  : sirius_physical_plan_generator(
      context, scan_contract_provenance{std::nullopt, reserve_standalone_plan_generation()})
{
}

sirius_physical_plan_generator::sirius_physical_plan_generator(duckdb::ClientContext& context,
                                                               scan_contract_provenance provenance)
  : read_views(std::make_shared<sirius::transparent::read_view_registry>()),
    contract_provenance(std::move(provenance)),
    context(context)
{
  if (context.registered_state) {
    auto state = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    if (state) read_views->profiles->counters = state->physical_counters();
  }
  // Match option registration: production performs no setting lookups.
  auto const* enabled = std::getenv("SIRIUS_ENABLE_TEST_OPTIONS");
  if (enabled && std::string_view(enabled) == "1") {
    if (read_views->profiles->counters) read_views->profiles->counters->track_units = true;
    duckdb::Value value;
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_inject_certification_delay_ms", value))
      contract_provenance.injections.certification_delay_ms = value.GetValue<uint64_t>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_inject_certification_bytes", value))
      contract_provenance.injections.certification_bytes = value.GetValue<uint64_t>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_budget_declines", value))
      contract_provenance.injections.budget_declines = value.GetValue<bool>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_inject_scan_verdict", value))
      contract_provenance.injections.scan_verdict = value.GetValue<std::string>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_inject_iceberg_discovery", value))
      contract_provenance.injections.iceberg_discovery = value.GetValue<std::string>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_pause_after_certify_ms", value))
      contract_provenance.injections.pause_after_certify_ms = value.GetValue<uint64_t>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_lineage_unmodelled", value))
      contract_provenance.injections.lineage_unmodelled = value.GetValue<bool>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_synthetic_parquet_codec", value))
      contract_provenance.injections.synthetic_parquet_codec = value.GetValue<std::string>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_synthetic_native_segment", value))
      contract_provenance.injections.synthetic_native_segment = value.GetValue<std::string>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_strip_encryption_evidence", value))
      contract_provenance.injections.strip_encryption_evidence = value.GetValue<bool>();
    ++contract_provenance.setting_lookups;
    if (context.TryGetCurrentSetting("sirius_test_invalidate_pin_witness", value))
      contract_provenance.injections.invalidate_pin_witness = value.GetValue<bool>();
    contract_provenance.budget = op::scan::certification_budget(
      std::chrono::milliseconds{50}, 8u << 20, contract_provenance.injections.budget_declines);
  }
  read_views->injections    = contract_provenance.injections;
  auto const has_window     = contract_provenance.window_id.has_value();
  auto const has_generation = contract_provenance.finalize_generation != 0;
  if (has_window == has_generation) {
    throw std::invalid_argument(
      "scan contract provenance requires exactly one of window or plan generation");
  }
}

sirius_physical_plan_generator::~sirius_physical_plan_generator() {}

void sirius_physical_plan_generator::set_parent_ops(sirius::op::sirius_physical_operator& op,
                                                    sirius::op::sirius_physical_operator* parent)
{
  op.set_parent_op(parent);

  // CTE is transparent on its consumer side: children[0] materializes into the CTE while
  // children[1]'s result is the CTE's tree output. Assign the CTE's
  // own parent to children[1] so the tree-parent wiring never emits
  // consumer_sink -> CTE_pipeline edges, which would close a cycle with the CTE sink's own
  // CTE_pipeline -> consumer emissions.
  if (op.type == sirius::op::SiriusPhysicalOperatorType::CTE) {
    D_ASSERT(op.children.size() == 2);
    set_parent_ops(*op.children[0], &op);
    set_parent_ops(*op.children[1], parent);
    return;
  }

  for (auto& child : op.children) {
    if (child) { set_parent_ops(*child, &op); }
  }
  // RESULT_COLLECTOR keeps its tree child in `plan` (a reference, outside `children[]`) —
  // it's the engine-injected root wrapper. Without descending, the wrapped sink's `_parent_op`
  // stays null and the wiring silently leaves the RESULT_COLLECTOR pipeline with no input
  // source — runtime hang.
  if (op.type == sirius::op::SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    auto& rc = op.Cast<sirius::op::sirius_physical_result_collector>();
    set_parent_ops(rc.plan, &op);
  }
}

namespace {

//! Whether a sink's input semantics permit merge fusion.
//!
//! Only sinks with special multi-input wiring are excluded. Everything else is fusable.
//! Total-input structural sinks such as TOP_N and an outer GROUP BY buffer their full input
//! anyway, so folding the merge into their pipeline does not change when they observe complete
//! data. SORT_KEY_SAMPLE, the sink of an ORDER BY's first pipeline, passes each batch through
//! and needs no complete input. In both cases fusion only removes a task launch and a
//! repository round-trip.
bool terminal_sink_supports_fusion(const sirius::op::sirius_physical_operator& sink)
{
  using T = sirius::op::SiriusPhysicalOperatorType;
  switch (sink.type) {
    // Joins and CTE terminals have multiple inputs or bespoke sink wiring.
    case T::CTE:
    case T::DENSE_COUNT_JOIN:
    case T::HASH_JOIN:
    case T::NESTED_LOOP_JOIN: return false;
    // Publication needs its complete-input ledger and a separate source pipeline.
    case T::BUILD_FILTER: return false;
    // Partition sinks require complete upstream input in a single task.
    case T::PARTITION:
    case T::SORT_PARTITION: return false;
    default: return true;
  }
}

//! Whether the path to the first downstream sink is unary, streaming, and safe to fuse.
bool merge_downstream_is_streaming_dead_end(const sirius::op::sirius_physical_operator& merge)
{
  for (auto* cur = merge.get_parent_op(); cur != nullptr; cur = cur->get_parent_op()) {
    if (cur->is_sink()) { return terminal_sink_supports_fusion(*cur); }
    if (cur->is_source() || cur->children.size() != 1) { return false; }
  }
  return false;
}

}  // namespace

void sirius_physical_plan_generator::mark_fusable_merge_pipelines(
  duckdb::ClientContext& context, sirius::op::sirius_physical_operator& op)
{
  mark_fusable_merge_pipelines(op, merge_fusion_enabled(context));
}

bool sirius_physical_plan_generator::merge_fusion_enabled(duckdb::ClientContext& context)
{
  // Merge fusion is the engine-owned production policy. Unit tests can expose a guarded setting
  // to exercise the unfused reference path without making that implementation detail a user knob.
  duckdb::Value setting;
  bool fusion_enabled = true;
  if (context.TryGetCurrentSetting("fuse_merge_pipelines", setting) && !setting.IsNull()) {
    fusion_enabled = setting.GetValue<bool>();
  }
  return fusion_enabled;
}

void sirius_physical_plan_generator::mark_fusable_merge_pipelines(
  sirius::op::sirius_physical_operator& op, bool fusion_enabled)
{
  // Ungrouped aggregate merges use a different partial-result handoff.
  if (op.type == sirius::op::SiriusPhysicalOperatorType::MERGE_GROUP_BY) {
    op.Cast<sirius::op::sirius_physical_grouped_aggregate_merge>().set_fuse_into_parent(
      fusion_enabled && merge_downstream_is_streaming_dead_end(op));
  } else if (op.type == sirius::op::SiriusPhysicalOperatorType::MERGE_TOP_N) {
    op.Cast<sirius::op::sirius_physical_top_n_merge>().set_fuse_into_parent(
      fusion_enabled && merge_downstream_is_streaming_dead_end(op));
  }

  for (auto& child : op.children) {
    if (child) { mark_fusable_merge_pipelines(*child, fusion_enabled); }
  }
  // The result collector stores its subtree outside children[].
  if (op.type == sirius::op::SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    mark_fusable_merge_pipelines(op.Cast<sirius::op::sirius_physical_result_collector>().plan,
                                 fusion_enabled);
  }
}

void sirius_physical_plan_generator::insert_gpu_pipeline_operators(
  duckdb::unique_ptr<sirius::op::sirius_physical_operator>& plan,
  std::span<std::uint64_t const> swapped_joins)
{
  // Sink wraps use resolved sizing params, or hardware defaults without a context.
  // The context also observes compressed-materialization counters for PARTITION wraps.
  auto sirius_ctx = context.registered_state
                      ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                      : nullptr;
  auto op_params =
    sirius_ctx
      ? *duckdb::query_operator_options(context)
      : sirius::operator_params::with_batch_size(sirius::config::derived_default_batch_size());

  auto lineage_started = std::chrono::steady_clock::now();
  collect_semantic_lineage(*plan, contract_provenance.injections.lineage_unmodelled, context);
  contract_provenance.lineage_time_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::steady_clock::now() - lineage_started)
                                          .count();
  certify_scans_recursive(plan, op_params, context, contract_provenance);
  std::vector<std::pair<op::scan::scan_contract_id, op::scan::verdict_reason>> declined;
  std::string first_message;
  if (sirius_ctx)
    sirius_ctx->record_certification_budget(contract_provenance.budget.time_exceeded(),
                                            contract_provenance.budget.bytes_exceeded(),
                                            contract_provenance.setting_lookups);
  for (auto const& entry : read_views->entries()) {
    if (sirius_ctx) sirius_ctx->record_scan_certification(entry.eligibility);
    if (entry.eligibility.verdict == op::scan::eligibility_verdict::supported) continue;
    if (declined.empty()) first_message = entry.eligibility.reason_text;
    declined.emplace_back(entry.eligibility.contract_id, entry.eligibility.reason);
    if (sirius_ctx) sirius_ctx->record_semantic_decline(entry.eligibility.reason);
    SIRIUS_LOG_INFO("Scan verdict declined: contract={} reason={} text={}",
                    entry.eligibility.contract_id,
                    static_cast<unsigned>(entry.eligibility.reason),
                    entry.eligibility.reason_text.substr(0, 512));
  }
  if (!declined.empty()) {
    if (contract_provenance.first_pre_decline)
      first_message = contract_provenance.first_pre_decline->second;
    throw op::scan::scan_verdict_declined(std::move(first_message), std::move(declined));
  }
  if (sirius_ctx && sirius_ctx->physical_counters()->track_units &&
      sirius_ctx->physical_counters()->after_certify_for_testing)
    sirius_ctx->physical_counters()->after_certify_for_testing();
  if (contract_provenance.injections.pause_after_certify_ms)
    std::this_thread::sleep_for(
      std::chrono::milliseconds{contract_provenance.injections.pause_after_certify_ms});
  // A description that another worker made of this query (sirius_worker_use_plan): this worker
  // then builds what it says. A worker that only describes numbers no query.
  std::optional<plan_description> given;
  if (op_params.distributed() && !describe_into && op_params.distributed_query_id != 0 &&
      sirius_ctx) {
    if (auto* session = sirius_ctx->distributed()) {
      if (auto const bytes = session->take_plan(op_params.distributed_query_id)) {
        given = decode(*bytes);
      }
    }
  }
  // The scans' records, while the scans are lowered.
  struct scan_lists {
    duckdb::ClientContext& context;
    duckdb::shared_ptr<plan_scans> state;
    scan_lists(duckdb::ClientContext& c, bool distributed) : context(c)
    {
      if (!distributed) { return; }
      state = duckdb::make_shared_ptr<plan_scans>();
      context.registered_state->Remove(plan_scans::kStateKey);
      context.registered_state->Insert(plan_scans::kStateKey, state);
    }
    ~scan_lists()
    {
      if (state) { context.registered_state->Remove(plan_scans::kStateKey); }
    }
  } lists{context, op_params.distributed()};
  if (lists.state && given) { lists.state->given = &given->scans; }
  if (lists.state) { lists.state->describing = describe_into != nullptr; }
  prepare_scan_statement(*plan, op_params, context);
  insert_gpu_pipeline_operators_recursive(
    plan, op_params, context, sirius_ctx.get(), contract_provenance);
  if (sirius_ctx && sirius_ctx->physical_counters()->track_units &&
      sirius_ctx->physical_counters()->after_lowering_for_testing)
    sirius_ctx->physical_counters()->after_lowering_for_testing();
  if (op_params.distributed()) {
    // The scans above took this worker's share; without the exchanges each worker's answer is
    // partial.
    if (!sirius_ctx) {
      throw sirius::internal_exception(
        "distributed execution: sirius_exchange_peers set on a connection without Sirius state");
    }
    // The last point where a cancel leaves nothing behind: no description is made yet, and no
    // query numbered for the other workers to wait on.
    if (context.IsInterrupted()) { throw duckdb::InterruptException(); }
    if (describe_into) {
      // sirius_worker_describe: the decisions only. No query is numbered, and the plan is left
      // without its exchanges, for the caller to drop.
      *describe_into       = describe_plan(plan,
                                     op_params.exchange_peers.size(),
                                     op_params.distributed_sort_sample_bytes(),
                                     swapped_joins);
      describe_into->scans = std::move(lists.state->made);
      return;
    }
    auto* gpu = sirius_ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
    sirius::planner::distribute_plan(
      plan,
      sirius_ctx->get_exchange_service(op_params),
      *gpu,
      sirius_ctx->next_distributed_query(context, op_params.distributed_query_id),
      sirius_ctx->get_query_lifecycle_registry(),
      op_params.distributed_sort_sample_bytes(),
      lists.state.get(),
      given ? &*given : nullptr,
      op_params.enable_complete_group_having
        ? planner::parquet_footer_reader{[&scans = sirius_ctx->get_scan_manager()](
                                           std::string const& path,
                                           sirius::io::scoped_object_store_configs::snapshot const*
                                             planned) {
            return scans.parquet_footer(path, planned);
          }}
        : planner::parquet_footer_reader{},
      [&scans = sirius_ctx->get_scan_manager()](
        std::string const& path, sirius::io::scoped_object_store_configs::snapshot const* planned) {
        return scans.parquet_footer(path, planned);
      },
      swapped_joins,
      planner::complete_group_footer_limits,
      planner::complete_group_guards{
        .pinned =
          [&scans = sirius_ctx->get_scan_manager()](std::span<std::string const> files) {
            return !scans.find_pinned_entries_within_parquet_files(files).empty();
          },
        .interrupted = [&ctx = context] { return ctx.IsInterrupted(); }});
  }
}

namespace {

bool has_delim_join(duckdb::LogicalOperator const& op)
{
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_DELIM_JOIN) { return true; }
  for (auto const& child : op.children) {
    if (has_delim_join(*child)) { return true; }
  }
  return false;
}

/// Types the untyped columns of Parquet scans as VARCHAR. A Parquet file can mark a column as
/// always NULL (logical type UNKNOWN), and DuckDB binds it as SQLNULL. The scan does not read such
/// a column but makes the NULLs, and refuses a file that does not mark it
/// (check_always_null_column). Any other source of SQLNULL keeps its type, for
/// refuse_untyped_columns(). Runs on Sirius's own copy of the plan, before its types are resolved.
void type_untyped_parquet_columns(duckdb::LogicalOperator& op)
{
  auto const type_column = [](duckdb::LogicalType& type) {
    if (type.id() == duckdb::LogicalTypeId::SQLNULL) { type = duckdb::LogicalType::VARCHAR; }
  };
  for (auto& child : op.children) {
    type_untyped_parquet_columns(*child);
  }
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
    auto& get        = op.Cast<duckdb::LogicalGet>();
    auto const& name = get.function.GetName();
    // A pushed-down filter is typed by the bound column. An optional one, such as a Top-N bound,
    // only saves work and goes; a scan with any other stays refused.
    bool filtered = get.table_filters.HasMultiColumnFilters();
    for (std::size_t i = 0; i < get.GetColumnIds().size(); ++i) {
      duckdb::ProjectionIndex const index(i);
      auto const filter = get.table_filters.TryGetFilterByColumnIndex(index);
      if (!filter ||
          get.GetColumnType(get.GetColumnIds()[i]).id() != duckdb::LogicalTypeId::SQLNULL) {
        continue;
      }
      if (duckdb::ExpressionFilter::IsOptionalFilter(*filter)) {
        get.table_filters.RemoveFilterByColumnIndex(index);
      } else {
        filtered = true;
      }
    }
    if ((name == "read_parquet" || name == "parquet_scan") && !filtered) {
      std::for_each(get.returned_types.begin(), get.returned_types.end(), type_column);
    }
  } else if (op.type == duckdb::LogicalOperatorType::LOGICAL_CTE_REF) {
    auto& types = op.Cast<duckdb::LogicalCTERef>().chunk_types;
    std::for_each(types.begin(), types.end(), type_column);
  }
  duckdb::LogicalOperatorVisitor::EnumerateExpressions(
    op, [](duckdb::unique_ptr<duckdb::Expression>* expression) {
      duckdb::ExpressionIterator::VisitExpressionMutable<duckdb::BoundColumnRefExpression>(
        *expression,
        [](duckdb::BoundColumnRefExpression& ref, duckdb::unique_ptr<duckdb::Expression>&) {
          if (ref.GetReturnType().id() == duckdb::LogicalTypeId::SQLNULL) {
            ref.SetReturnType(duckdb::LogicalType::VARCHAR);
          }
        });
    });
}

/// SQLNULL-typed columns (e.g. an uncast NULL in VALUES) have no cuDF representation:
/// require_cudf_type() / fixed_width_byte_size() reject them at execution time, after the GPU plan
/// is already running. Refusing the plan makes transparent execution fall back to DuckDB CPU. Runs
/// before column-binding resolution, which fails on a reference that
/// type_untyped_parquet_columns() typed over such a column.
void refuse_untyped_columns(duckdb::LogicalOperator const& op)
{
  for (const auto& type : op.types) {
    if (duckdb::TypeVisitor::Contains(type, duckdb::LogicalTypeId::SQLNULL)) {
      throw duckdb::NotImplementedException("SQLNULL-typed column not supported");
    }
  }
  for (auto const& child : op.children) {
    refuse_untyped_columns(*child);
  }
}

}  // namespace

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::unique_ptr<duckdb::LogicalOperator> op)
{
  // Sirius plans a correlated subquery only as the CTE DuckDB makes of it by default. With
  // `delim_join_as_cte = false` (deprecated in DuckDB) a subquery DuckDB cannot flatten arrives as
  // a delim join instead. Such a plan is declined here, before any pass reads it; every other
  // plan runs under either value of the setting.
  if (has_delim_join(*op)) {
    constexpr auto message =
      "the plan has a delim join, which Sirius does not run. It comes from a correlated subquery "
      "planned with delim_join_as_cte = false; SET delim_join_as_cte = true (DuckDB's default) to "
      "run the query on the GPU";
    SIRIUS_LOG_WARN("Not running the query on the GPU: {}", message);
    throw duckdb::NotImplementedException(message);
  }
  type_untyped_parquet_columns(*op);

  auto& profiler = duckdb::QueryProfiler::Get(context);

  // Before binding resolution (DuckDB's own conversion is off in delim CTE plans): a MARK join
  // under FILTER(mark) becomes SEMI, which can publish dynamic filters; one under FILTER(NOT mark)
  // becomes ANTI, which cannot publish but no longer builds a mark. Either one is then built on
  // its outer side (RIGHT_SEMI, RIGHT_ANTI) when that side is the small, filtered one, so that its
  // keys are published into the subquery.
  sirius::planner::convert_mark_joins(context, op);

  std::vector<std::uint64_t> swapped_joins;
  {
    auto const sirius_ctx = context.registered_state
                              ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                              : nullptr;
    if (sirius_ctx) {
      // With the GPU memory unknown, nothing is swapped.
      if (auto const budget = sirius_ctx->get_config().smallest_gpu_downgrade_threshold();
          budget > 0) {
        swapped_joins = sirius::planner::swap_unfiltered_builds(context, *op, budget);
      }
    }
  }
  {
    auto timer = profiler.StartTimer<duckdb::MetricPhysicalPlannerResolveTypes>();
    op->ResolveOperatorTypes();
  }
  refuse_untyped_columns(*op);
  {
    auto timer = profiler.StartTimer<duckdb::MetricPhysicalPlannerColumnBinding>();
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*op);
  }
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan;
  auto preserve_first_pre_decline = [&] {
    if (!contract_provenance.first_pre_decline) return;
    auto const& [reason, message] = *contract_provenance.first_pre_decline;
    auto state                    = context.registered_state
                                      ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                                      : nullptr;
    if (state) state->record_semantic_decline(reason);
    SIRIUS_LOG_INFO("Scan verdict declined before complete tree: reason={} text={}",
                    static_cast<unsigned>(reason),
                    message.substr(0, 512));
    throw duckdb::NotImplementedException(message);
  };
  try {
    auto timer = profiler.StartTimer<duckdb::MetricPhysicalPlannerCreatePlan>();
    plan       = create_plan(*op);
  } catch (duckdb::NotImplementedException const&) {
    // A pre-capture refusal used to throw before parent planning. Preserve
    // that first error if a later ordinary planner decline aborts tree build.
    preserve_first_pre_decline();
    throw;
  } catch (duckdb::InvalidInputException const&) {
    preserve_first_pre_decline();
    throw;
  } catch (duckdb::Exception const&) {
    // Interrupt, source-policy and other classified engine errors keep priority.
    throw;
  } catch (sirius::not_implemented_exception const&) {
    preserve_first_pre_decline();
    throw;
  } catch (std::runtime_error const& error) {
    // Existing nested-column planner declines and read-view capture failures use
    // an unclassified runtime_error. Never replace typed contract/cleanup errors.
    if (typeid(error) == typeid(std::runtime_error)) preserve_first_pre_decline();
    throw;
  } catch (std::invalid_argument const&) {
    preserve_first_pre_decline();
    throw;
  }

  // Every scan a join relied on must have had a dynamic filter bound to it by a join above.
  std::uint64_t unconfirmed = 0;
  for (auto const& relied : relied_filter_targets) {
    if (relied.second.confirmed) { continue; }
    ++unconfirmed;
    SIRIUS_LOG_INFO(
      "[sirius_physical_plan_generator] Scan {} was counted as dynamic-filter build evidence, but "
      "no join bound a filter to it.",
      relied.second.name);
  }
  if (unconfirmed > 0) {
    auto sirius_ctx = context.registered_state
                        ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                        : nullptr;
    if (sirius_ctx) {
      sirius_ctx->get_dynamic_filter_stats().expected_targets_unbound.fetch_add(
        unconfirmed, std::memory_order_relaxed);
    }
  }
  relied_filter_targets.clear();
  planned_scan_sources.clear();

  plan = fold_adjacent_projections(std::move(plan));
  if (physical_sidecars_enabled(context)) {
    auto const retracted = apply_compressed_schema_passes(plan);
    if (retracted > 0) {
      auto sirius_ctx = context.registered_state
                          ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                          : nullptr;
      if (sirius_ctx) {
        sirius_ctx->get_event_publisher().publish_compressed_materialization(
          sirius::event::compressed_materialization_activity::scan_narrow_targets_retracted,
          retracted);
      }
    }
  }
  plan->verify();

  // Rewrite the plan tree to contain the GPU pipeline operators so the converter becomes a
  // pure topology pass over `build_pipelines` virtuals; `set_parent_ops` then derives every
  // `_parent_op` from the final tree for the tree-parent-lookup wiring.
  try {
    insert_gpu_pipeline_operators(plan, swapped_joins);
  } catch (duckdb::NotImplementedException const&) {
    preserve_first_pre_decline();
    throw;
  } catch (duckdb::InvalidInputException const&) {
    preserve_first_pre_decline();
    throw;
  } catch (duckdb::Exception const&) {
    // Interrupt, source-policy and other classified engine errors keep priority.
    throw;
  } catch (sirius::not_implemented_exception const&) {
    preserve_first_pre_decline();
    throw;
  } catch (std::runtime_error const& error) {
    // Existing nested-column planner declines and read-view capture failures use
    // an unclassified runtime_error. Never replace typed contract/cleanup errors.
    if (typeid(error) == typeid(std::runtime_error)) preserve_first_pre_decline();
    throw;
  } catch (std::invalid_argument const&) {
    preserve_first_pre_decline();
    throw;
  }
  set_parent_ops(*plan, /*parent=*/nullptr);

  // A plan-carried byte range that no scan consumed would degrade to a whole-file read and
  // duplicate rows across splits — fail here, before anything executes.
  if (auto byte_ranges = context.registered_state->Get<sirius::planner::scan_byte_ranges_state>(
        sirius::planner::scan_byte_ranges_state::kStateKey)) {
    byte_ranges->assert_all_consumed();
  }

  return plan;
}

namespace {

//! The order check of a discard sink placed on @p root: the ORDER BY keys as columns of @p root's
//! output. The check is left off (and the reason logged at WARN, since the user asked for it)
//! when @p root is not an ORDER BY, or a key is an expression or a column the ORDER BY does not
//! output. The sink then reports `order_checked=0`.
sirius::op::discard_sink_options discard_order_check(
  const sirius::op::sirius_physical_operator& root)
{
  if (root.type != sirius::op::SiriusPhysicalOperatorType::ORDER_BY) {
    SIRIUS_LOG_WARN("sirius_discard: check_order disabled, the query's root is {} and not ORDER BY",
                    sirius::op::SiriusPhysicalOperatorToString(root.type));
    return {};
  }
  auto const& order = root.Cast<sirius::op::sirius_physical_order>();
  sirius::op::discard_sink_options options;
  for (auto const& key : order.orders) {
    std::optional<std::size_t> output_column;
    if (key.expression->GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
      auto const input_column = key.expression->Cast<duckdb::BoundReferenceExpression>().Index();
      if (order.projections.empty()) {
        output_column = input_column;
      } else {
        auto const it = std::find(order.projections.begin(), order.projections.end(), input_column);
        if (it != order.projections.end()) { output_column = it - order.projections.begin(); }
      }
    }
    if (!output_column) {
      SIRIUS_LOG_WARN(
        "sirius_discard: check_order disabled, ORDER BY key {} is not a column of the output",
        key.expression->ToString());
      return {};
    }
    options.key_columns.push_back(static_cast<cudf::size_type>(*output_column));
    options.column_order.push_back(sirius::op::to_cudf_order(key.type));
    options.null_precedence.push_back(sirius::op::to_cudf_null_order(key.type, key.null_order));
  }
  options.check_order = !options.key_columns.empty();
  return options;
}

//! `COPY (query) TO … (FORMAT sirius_discard)`: @p query → DISCARD_SINK → SUM of the per-batch
//! row counts → the COPY result, one BIGINT row.
duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_discard_copy(
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> query, bool check_order)
{
  auto const bigint  = sirius::from_duckdb(duckdb::LogicalType::BIGINT);
  auto const hugeint = sirius::from_duckdb(duckdb::LogicalType::HUGEINT);

  auto sink = duckdb::make_uniq<sirius::op::sirius_physical_discard_sink>(
    query->types,
    check_order ? discard_order_check(*query) : sirius::op::discard_sink_options{},
    query->estimated_cardinality);
  sink->children.push_back(std::move(query));

  // SUM(BIGINT) is HUGEINT, as DuckDB binds it.
  std::vector<std::unique_ptr<sirius::ast::node>> count;
  count.push_back(std::make_unique<sirius::ast::node>(sirius::ast::reference{0, bigint}));
  duckdb::vector<std::unique_ptr<sirius::ast::node>> aggregates;
  aggregates.push_back(std::make_unique<sirius::ast::node>(
    sirius::ast::aggregate{sirius::aggregate_id::sum, std::move(count), hugeint, false, {}}));
  auto sum = duckdb::make_uniq<sirius::op::sirius_physical_ungrouped_aggregate>(
    duckdb::vector<sirius::logical_type>{hugeint}, std::move(aggregates), 1);
  sum->children.push_back(std::move(sink));

  // COPY returns a BIGINT, and 0 for a query without rows, where the SUM is NULL.
  std::vector<std::unique_ptr<sirius::ast::node>> alternatives;
  alternatives.push_back(std::make_unique<sirius::ast::node>(sirius::ast::cast{
    std::make_unique<sirius::ast::node>(sirius::ast::reference{0, hugeint}), bigint}));
  alternatives.push_back(std::make_unique<sirius::ast::node>(
    sirius::ast::constant{sirius::value{std::int64_t{0}}, bigint}));
  duckdb::vector<std::unique_ptr<sirius::ast::node>> select_list;
  select_list.push_back(
    std::make_unique<sirius::ast::node>(sirius::ast::coalesce{std::move(alternatives), bigint}));
  return push_projection(
    std::move(sum), duckdb::vector<sirius::logical_type>{bigint}, std::move(select_list), 1);
}

}  // namespace

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalOperator& op)
{
  SIRIUS_LOG_DEBUG("Creating sirius physical plan for logical operator type: {}",
                   duckdb::LogicalOperatorToString(op.type));
  op.estimated_cardinality                                      = op.EstimateCardinality(context);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan = nullptr;

  switch (op.type) {
    case duckdb::LogicalOperatorType::LOGICAL_GET:
      plan = create_plan(op.Cast<duckdb::LogicalGet>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_PROJECTION:
      plan = create_plan(op.Cast<duckdb::LogicalProjection>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_EMPTY_RESULT:
      plan = create_plan(op.Cast<duckdb::LogicalEmptyResult>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_FILTER:
      plan = create_plan(op.Cast<duckdb::LogicalFilter>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
      plan = create_plan(op.Cast<duckdb::LogicalAggregate>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_WINDOW:
      plan = create_plan(op.Cast<duckdb::LogicalWindow>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_UNNEST:
      throw duckdb::NotImplementedException("Unnest not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalUnnest>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_LIMIT:
      plan = create_plan(op.Cast<duckdb::LogicalLimit>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_SAMPLE:
      throw duckdb::NotImplementedException("Sample not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalSample>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_ORDER_BY:
      plan = create_plan(op.Cast<duckdb::LogicalOrder>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_TOP_N:
      plan = create_plan(op.Cast<duckdb::LogicalTopN>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_COPY_TO_FILE: {
      // The discard format writes nothing and ends the query in a discard sink; every other
      // format goes to the Parquet export, which refuses what it cannot write.
      auto& copy = op.Cast<duckdb::LogicalCopyToFile>();
      if (!(copy.function.name == sirius::op::kDiscardCopyFormat)) {
        plan = create_plan(copy);
        break;
      }
      if (!copy.bind_data || op.children.size() != 1 || op.types.size() != 1 ||
          op.types[0].id() != duckdb::LogicalTypeId::BIGINT) {
        throw duckdb::NotImplementedException("Copy to file not supported");
      }
      plan =
        plan_discard_copy(create_plan(*op.children[0]),
                          copy.bind_data->Cast<sirius::op::discard_copy_bind_data>().check_order);
      break;
    }
    case duckdb::LogicalOperatorType::LOGICAL_DUMMY_SCAN:
      plan = create_plan(op.Cast<duckdb::LogicalDummyScan>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_ANY_JOIN:
      plan = create_plan(op.Cast<duckdb::LogicalAnyJoin>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_ASOF_JOIN:
      throw duckdb::NotImplementedException("Asof join not supported");
      break;
    case duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
      plan = create_plan(op.Cast<duckdb::LogicalComparisonJoin>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
      plan = create_plan(op.Cast<duckdb::LogicalCrossProduct>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_POSITIONAL_JOIN:
      throw duckdb::NotImplementedException("Positional join not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalPositionalJoin>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_UNION:
    case duckdb::LogicalOperatorType::LOGICAL_EXCEPT:
    case duckdb::LogicalOperatorType::LOGICAL_INTERSECT: {
      plan = create_plan(op.Cast<duckdb::LogicalSetOperation>());
      break;
    }
    case duckdb::LogicalOperatorType::LOGICAL_INSERT:
      throw duckdb::NotImplementedException("Insert not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalInsert>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_DELETE:
      throw duckdb::NotImplementedException("Delete not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalDelete>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CHUNK_GET:
      plan = create_plan(op.Cast<duckdb::LogicalColumnDataGet>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_EXPRESSION_GET:
      plan = create_plan(op.Cast<duckdb::LogicalExpressionGet>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_UPDATE:
      throw duckdb::NotImplementedException("Update not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalUpdate>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CREATE_TABLE:
      throw duckdb::NotImplementedException("Create table not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalCreateTable>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CREATE_INDEX:
      throw duckdb::NotImplementedException("Create index not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalCreateIndex>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CREATE_SECRET:
      throw duckdb::NotImplementedException("Create secret not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalCreateSecret>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_EXPLAIN:
      throw duckdb::NotImplementedException("Explain not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalExplain>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_DISTINCT:
      plan = create_plan(op.Cast<duckdb::LogicalDistinct>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_PREPARE:
      throw duckdb::NotImplementedException("Prepare not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalPrepare>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_EXECUTE:
      throw duckdb::NotImplementedException("Execute not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalExecute>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CREATE_VIEW:
    case duckdb::LogicalOperatorType::LOGICAL_CREATE_SEQUENCE:
    case duckdb::LogicalOperatorType::LOGICAL_CREATE_SCHEMA:
    case duckdb::LogicalOperatorType::LOGICAL_CREATE_MACRO:
    case duckdb::LogicalOperatorType::LOGICAL_CREATE_TYPE:
      throw duckdb::NotImplementedException("Create not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalCreate>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_PRAGMA:
      throw duckdb::NotImplementedException("Pragma not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalPragma>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_VACUUM:
      throw duckdb::NotImplementedException("Vacuum not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalVacuum>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_TRANSACTION:
    case duckdb::LogicalOperatorType::LOGICAL_ALTER:
    case duckdb::LogicalOperatorType::LOGICAL_DROP:
    case duckdb::LogicalOperatorType::LOGICAL_LOAD:
    case duckdb::LogicalOperatorType::LOGICAL_ATTACH:
    case duckdb::LogicalOperatorType::LOGICAL_DETACH:
      throw duckdb::NotImplementedException("Simple not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalSimple>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
      throw duckdb::NotImplementedException("Recursive CTE not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalRecursiveCTE>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
      plan = create_plan(op.Cast<duckdb::LogicalMaterializedCTE>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_CTE_REF:
      plan = create_plan(op.Cast<duckdb::LogicalCTERef>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_EXPORT:
      throw duckdb::NotImplementedException("Export not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalExport>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_SET:
      throw duckdb::NotImplementedException("Set not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalSet>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_RESET:
      throw duckdb::NotImplementedException("Reset not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalReset>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_PIVOT:
      throw duckdb::NotImplementedException("Pivot not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalPivot>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_COPY_DATABASE:
      throw duckdb::NotImplementedException("Copy database not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalCopyDatabase>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_UPDATE_EXTENSIONS:
      throw duckdb::NotImplementedException("Update extensions not supported");
      // plan = create_plan(op.Cast<duckdb::LogicalSimple>());
      break;
    case duckdb::LogicalOperatorType::LOGICAL_EXTENSION_OPERATOR:
      throw duckdb::NotImplementedException("Extension operator not supported");
      // plan = op.Cast<duckdb::LogicalExtensionOperator>().create_plan(context, *this);

      // if (!plan) {
      // 	throw duckdb::InternalException("Missing sirius_physical_operator for Extension
      // Operator");
      // }
      break;
    case duckdb::LogicalOperatorType::LOGICAL_JOIN:
    case duckdb::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
    case duckdb::LogicalOperatorType::LOGICAL_INVALID: {
      throw duckdb::NotImplementedException("Unimplemented logical operator type!");
    }
    default: throw duckdb::NotImplementedException("Unimplemented logical operator type");
  }
  if (!plan) { throw duckdb::InternalException("Physical plan generator - no plan generated"); }

  plan->estimated_cardinality = op.estimated_cardinality;

  return plan;
}

}  // namespace sirius::planner
