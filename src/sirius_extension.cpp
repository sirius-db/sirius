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

#include "compression/plan_utils.hpp"
#include "compression/spill_compression.hpp"
#include "config.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/assert.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/common/open_file_info.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension_callback_manager.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/main/query_result.hpp"
#include "duckdb/main/relation.hpp"
#include "duckdb/main/secret/secret_manager.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/column_list.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/planner/planner.hpp"
#include "duckdb/storage/object_cache.hpp"
#include "duckdb/storage/single_file_block_manager.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "exchange/exchange_runtime.hpp"
#include "exchange/worker_control.hpp"
#include "expression_evaluator/expression_evaluator_strategy.hpp"
#include "planner/connector_registry.hpp"
#include "planner/lake_scan_source.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_partial_aggregate_pushdown.hpp"
#include "planner/unsupported_optimizers.hpp"
#include "telemetry/nvtx.hpp"
#include "transparent/parquet_footer_statistics.hpp"
#include "transparent/plan_source_policy.hpp"
#include "transparent/sirius_optimizer_extension.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

#include <absl/cleanup/cleanup.h>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
// #include "from_substrait.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/connection_manager.hpp"
#include "exec/stream_plan_bindings.hpp"
#include "exec/thread_util.hpp"
#include "helper/type_conversions.hpp"
#include "io/s3/duckdb_secret_config.hpp"
#include "io/s3/sirius_httpfs.hpp"  // sirius::io::s3::sirius_httpfs
#include "late_mat/column_origin.hpp"
#include "late_mat/pin_uniqueness.hpp"
#include "log/logging.hpp"
#include "op/discard_copy_function.hpp"
#include "op/result/host_table_chunk_reader.hpp"
#include "op/scan/duckdb_mvcc_visibility.hpp"
#include "op/scan/duckdb_native_gpu_ingestible.hpp"
#include "op/scan/generator/generate_function.hpp"
#include "op/scan/gpu_ingestible.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "pin_table.hpp"
#include "profiler_functions.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius/duckdb.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "sirius_interface.hpp"
#include "sirius_registration.hpp"
#include "sirius_sql_rewrite.hpp"

#ifdef SIRIUS_WITH_MELD_UNITS
#include "meld/meld_units_pass.hpp"
#endif
#include "util/segfault_backtrace.hpp"
#include "vss/cuvs_index_cache.hpp"
#include "vss/distance_metric.hpp"
#include "vss/ivf_flat_index.hpp"
#include "vss/pinned_column.hpp"
#include "vss/vector_search.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace duckdb {

constexpr char QUERY_LABEL_PARAM_KEY[]      = "query_label";
constexpr char ENABLE_OPTIMIZER_PARAM_KEY[] = "enable_optimizer";

namespace {

bool test_options_enabled() noexcept
{
  auto const* value = std::getenv("SIRIUS_ENABLE_TEST_OPTIONS");
  return value != nullptr && std::string_view{value} == "1";
}

/// Whether this build registers the settings and functions of distributed execution. A released
/// extension (SIRIUS_DISTRIBUTION_DEFAULTS) does not: distributed Sirius runs from a source build.
bool distributed_options_enabled() noexcept
{
  return sirius::distributed_config::default_register_options;
}

enum class option_visibility { user, internal, distributed };

template <typename... Args>
void add_sirius_option(DBConfig& config,
                       option_visibility visibility,
                       const std::string& name,
                       std::string description,
                       Args&&... args)
{
  if (visibility == option_visibility::internal && !test_options_enabled()) { return; }
  if (visibility == option_visibility::distributed && !distributed_options_enabled()) { return; }
  if (visibility == option_visibility::internal) { description = "TEST ONLY: " + description; }
  config.AddExtensionOption(Identifier(name), description, std::forward<Args>(args)...);
}

std::uint64_t count_narrowed_columns(
  sirius::pinned_column_storage_matrix const& column_storage) noexcept
{
  std::uint64_t count = 0;
  for (auto const& chunk : column_storage) {
    for (auto const& column : chunk) {
      count += column.narrowed ? 1 : 0;
    }
  }
  return count;
}

// SQL replay binds again on another connection. Validate that connection's final
// CPU plan, including when optimization is disabled, before any source executes.
struct cpu_replay_policy_validator final : ClientContextState {
  cpu_replay_policy_validator(std::string error, std::shared_ptr<bool> refused)
    : gpu_error(std::move(error)), policy_refused(std::move(refused))
  {
  }

  bool CanRequestRebind() override { return true; }

  RebindQueryInfo OnFinalizePrepare(ClientContext& context,
                                    PreparedStatementData& prepared,
                                    PreparedStatementMode) override
  {
    auto policy = prepared.physical_plan ? sirius::transparent::derive_plan_source_policy(
                                             prepared.physical_plan->Root(), context)
                                         : sirius::transparent::plan_source_policy{{}, false};
    try {
      sirius::transparent::require_cpu_replay(policy, "", gpu_error);
    } catch (...) {
      *policy_refused = true;
      throw;
    }
    return RebindQueryInfo::DO_NOT_REBIND;
  }

 private:
  std::string gpu_error;
  std::shared_ptr<bool> policy_refused;
};

struct cpu_replay_result {
  unique_ptr<QueryResult> result;
  bool policy_refused = false;
  std::exception_ptr thrown;
  unique_ptr<QueryResult> take()
  {
    if (thrown) std::rethrow_exception(thrown);
    return std::move(result);
  }
};
cpu_replay_result run_internal_cpu_fallback_query(ClientContext& context,
                                                  Connection& connection,
                                                  const string& query,
                                                  const string& gpu_error             = "",
                                                  duckdb::SiriusContext* test_context = nullptr)
{
  // S3 CPU fallback is not supported. Sirius reads s3:// only on the GPU path
  // (sirius_read_parquet -> describe_parquet -> cuDF via s3_ioctx); DuckDB's CPU
  // read_parquet has no S3 filesystem, so a query that reads s3:// cannot fall
  // back to CPU. Surface a clear error (with the underlying GPU cause) instead
  // of replaying a query that would fail anyway. Local / non-s3 queries are
  // unaffected and fall through to the normal DuckDB CPU replay below.
  if (sirius::references_sirius_owned_s3_parquet(query)) {
    throw std::runtime_error(
      "S3 CPU fallback is not supported: this query reads s3:// data, GPU execution failed, and "
      "Sirius has no CPU fallback for S3 data sources. Underlying GPU error: " +
      gpu_error);
  }

  // CpuFallbackGuard marks this replay so sirius_httpfs refuses to serve s3://
  // data reached indirectly (e.g. through a view) to the CPU plan — the
  // string-level references_sirius_owned_s3_parquet check above only catches a
  // literal read_parquet('s3://') in the query text. Both guards bind to the
  // TARGET executing connection (the replay runs on `connection`, not on the
  // context that issued the original query) and are no-ops when Sirius has no
  // per-connection state there.
  duckdb::SiriusContext::InternalQueryGuard guard(*connection.context);
  duckdb::SiriusContext::CpuFallbackGuard cpu_fallback_guard(*connection.context);
  auto& states                 = *connection.context->registered_state;
  constexpr auto validator_key = "sirius_cpu_replay_policy";
  auto policy_refused          = std::make_shared<bool>(false);
  states.Insert(validator_key,
                make_shared_ptr<cpu_replay_policy_validator>(gpu_error, policy_refused));
  absl::Cleanup remove_validator = [&] { states.Remove(validator_key); };
  try {
    if (test_context && test_context->cpu_replay_query_hook_for_testing)
      test_context->cpu_replay_query_hook_for_testing();
    auto result = connection.Query(query);
    return {std::move(result), *policy_refused, {}};
  } catch (...) {
    return {{}, *policy_refused, std::current_exception()};
  }
}

// Bind callback for the sirius_read_parquet table function — a thin forwarder.
// It resolves the URI to the connection's scan_manager and probes the parquet
// footer through describe_parquet (footer-only, no full-file download), then
// hands the inferred schema back to DuckDB. Bind data carries the URI and
// footer row count so the cardinality callback can expose a real estimate to
// the optimizer; the pipeline converter still reads the URI from parameters[0].
unique_ptr<FunctionData> SiriusReadParquetBind(ClientContext& context,
                                               TableFunctionBindInput& input,
                                               vector<LogicalType>& return_types,
                                               vector<Identifier>& names)
{
  if (input.inputs.size() != 1 || input.inputs[0].IsNull()) {
    throw std::runtime_error("sirius_read_parquet expects a single non-null parquet URI");
  }
  auto const uri = input.inputs[0].GetValue<std::string>();

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw std::runtime_error("sirius_read_parquet: Sirius is not initialized on this connection");
  }
  // This bind reads the shared scan manager, which must not be consulted
  // after the runtime is latched unavailable.
  if (sirius_ctx->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE) {
    sirius_ctx->throw_runtime_unavailable();
  }

  std::optional<sirius::scan_manager::sirius_scan_manager::s3_config_snapshot> planned;
  if (sirius::io::s3::is_s3_path(uri)) {
    auto s3_config = sirius::io::s3::resolve_duckdb_s3_secret(
      context, uri, sirius_ctx->get_config().get_scan_manager_config().object_store);
    planned = sirius_ctx->get_scan_manager().install_s3_config(uri, std::move(s3_config));
  }
  if (auto const counters = sirius_ctx->physical_counters();
      counters->track_units && counters->s3_config_installed_for_testing) {
    counters->s3_config_installed_for_testing(uri);
  }

  auto bind_result =
    sirius_ctx->get_scan_manager().describe_parquet(uri, planned ? &*planned : nullptr);
  return_types = std::move(bind_result.return_types);
  names        = StringsToIdentifiers(bind_result.names);
  return make_uniq<SiriusReadParquetBindData>(
    uri, bind_result.total_num_rows, return_types, IdentifiersToStrings(names));
}

virtual_column_map_t SiriusReadParquetVirtualColumns(ClientContext&, optional_ptr<FunctionData>)
{
  // Match the native Parquet binder's identities and types. These are virtual
  // bindings, not footer columns: SELECT * and physical name collisions remain
  // governed by DuckDB's normal table-function binding rules.
  virtual_column_map_t columns;
  columns.emplace(MultiFileReader::COLUMN_IDENTIFIER_FILENAME,
                  TableColumn("filename", LogicalType::VARCHAR));
  columns.emplace(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX,
                  TableColumn("file_index", LogicalType::UBIGINT));
  columns.emplace(MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER,
                  TableColumn("file_row_number", LogicalType::BIGINT));
  columns.emplace(COLUMN_IDENTIFIER_EMPTY, TableColumn("", LogicalType::BOOLEAN));
  return columns;
}

// Execute callback for sirius_read_parquet. The real scan runs through the
// Sirius GPU pipeline; this table function is an internal rewrite target for
// read_parquet('s3://...') inside gpu_execution, NOT a user-facing function.
// A direct DuckDB (CPU) execution is rejected cleanly — query S3 Parquet via
// read_parquet('s3://...'), which the bind-time rewrite routes here for the GPU
// path. S3 has no CPU fallback: if GPU execution fails, an s3:// query errors
// (S3 CPU fallback is not supported) rather than replaying on the CPU.
void SiriusReadParquetFunction(ClientContext&, TableFunctionInput&, DataChunk&)
{
  throw std::runtime_error(
    "sirius_read_parquet is an internal rewrite target; query S3 Parquet with "
    "read_parquet('s3://...') inside gpu_execution()");
}

}  // namespace

unique_ptr<NodeStatistics> SiriusReadParquetCardinality(ClientContext&,
                                                        FunctionData const* bind_data_p)
{
  if (bind_data_p == nullptr) { return nullptr; }
  auto const* typed = dynamic_cast<SiriusReadParquetBindData const*>(bind_data_p);
  if (typed == nullptr) { return nullptr; }
  return make_uniq<NodeStatistics>(typed->total_num_rows, typed->total_num_rows);
}

TableFunction GetSiriusReadParquetFunction()
{
  TableFunction sirius_read_parquet("sirius_read_parquet",
                                    {LogicalType::VARCHAR},
                                    SiriusReadParquetFunction,
                                    SiriusReadParquetBind);
  sirius_read_parquet.cardinality         = SiriusReadParquetCardinality;
  sirius_read_parquet.get_virtual_columns = SiriusReadParquetVirtualColumns;
  sirius_read_parquet.projection_pushdown = true;
  sirius_read_parquet.filter_pushdown     = true;
  sirius_read_parquet.filter_prune        = true;
  return sirius_read_parquet;
}

struct SiriusTableFunctionData : public TableFunctionData {
  SiriusTableFunctionData() = default;
  // Bind data carries only re-executable input: the SQL template, schema,
  // query label and bound source policy. The physical plan, interface, connection
  // and result are per-execution state (SiriusExecutionGlobalState): a plan built at bind time
  // would cache pin-registry pointers that a later unpin invalidates, and a
  // bind-held result cannot serve a prepared statement's second execution.
  string query;
  // Pre-rewrite query used for the CPU fallback of LOCAL (non-s3) reads. The GPU
  // path runs the rewritten `query` (read_parquet('s3://…') ->
  // sirius_read_parquet('s3://…')), which throws if executed on the CPU, so a
  // fallback replays this original instead. For local / non-s3 queries the
  // rewrite is a no-op, so this equals `query` and replays normally. For s3://
  // queries there is no CPU fallback: run_internal_cpu_fallback_query detects the
  // s3:// read and raises a clear "S3 CPU fallback is not supported" error.
  string cpu_fallback_query;
  // Bind-time discovery survives failures before execution can rebuild a plan.
  // A missing plan must never grant permission to replay.
  sirius::transparent::plan_source_policy source_policy{{}, false};
  bool enable_optimizer    = true;
  bool statement_read_only = true;
  // Schema captured at bind time; each execution rebuilds its
  // PreparedStatementData from these (parameterized execution is not
  // supported on this path, so no value_map is needed — same as the
  // transparent operator's minimal PreparedStatementData).
  vector<Identifier> bind_names;
  vector<LogicalType> bind_types;
  std::optional<std::string> query_label;
  //! Original options from the connection
  bool original_enable_optimizer;

  void PrepareConnection(ClientContext& context)
  {
    // First collect original options
    original_enable_optimizer = Settings::Get<EnableOptimizerSetting>(context);
    // The user might want to disable the optimizer of the new connection.
    // (connection-local ClientConfig — safe to toggle per execution)
    Settings::Set<EnableOptimizerSetting>(
      context, SetScope::LOCAL, Value::BOOLEAN(enable_optimizer));
    // The old per-query DBConfig::disabled_optimizers save/modify/restore is
    // gone: that set is DB-global and read locklessly by every connection's
    // optimizer, so per-query mutation was an unprotected concurrent write.
    // The mask is published once at extension load
    // (publish_transparent_optimizer_mask); shapes previously avoided by the
    // DEBUG-only COLUMN_LIFETIME disable fall back to CPU via create_plan
    // rejection instead.
  }

  // Reset configuration
  void CleanupConnection(ClientContext& context) const
  {
    Settings::Set<EnableOptimizerSetting>(
      context, SetScope::LOCAL, Value::BOOLEAN(original_enable_optimizer));
  }

  //! Parses gpu_execution's SQL argument, which must hold exactly one statement.
  static unique_ptr<SQLStatement> ParseStatement(ClientContext& context, const string& sql)
  {
    Parser parser(context);
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1) {
      throw InvalidInputException("gpu_execution expects exactly one SQL statement, got %llu",
                                  parser.statements.size());
    }
    return std::move(parser.statements[0]);
  }

  unique_ptr<LogicalOperator> ExtractPlan(ClientContext& context, bool* read_only = nullptr)
  {
    PrepareConnection(context);
    unique_ptr<LogicalOperator> plan;
    try {
      Planner planner(context);
      planner.CreatePlan(ParseStatement(context, query));
      D_ASSERT(planner.plan);
      if (read_only) *read_only = planner.properties.IsReadOnly();

      plan = std::move(planner.plan);

      if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(context)) {
        Optimizer optimizer(*planner.binder, context);
        plan = optimizer.Optimize(std::move(plan));
      }

      // After optimization, refresh types before column binding resolution
      // to ensure types are consistent (some optimizers may have set stale types)
      plan->ResolveOperatorTypes();

      // Verify the bindings here. The physical planner resolves them to positions after it
      // chooses join sides, which can change the order of a join's output columns.
      ColumnBindingResolver verifier(true);
      verifier.VisitOperator(*plan);
    } catch (...) {
      CleanupConnection(context);
      throw;
    }

    CleanupConnection(context);
    return plan;
  }
};

static unique_ptr<sirius::op::sirius_physical_operator> SiriusGeneratePhysicalPlan(
  ClientContext& context, unique_ptr<LogicalOperator>& logical_plan, sirius::query_id_t query_id)
{
  sirius::planner::sirius_physical_plan_generator physical_planner =
    sirius::planner::sirius_physical_plan_generator(context, {{sirius::value_of(query_id)}, 0});
  auto physical_plan = physical_planner.create_plan(std::move(logical_plan));
  return physical_plan;
}

// The result of the GPUExecutionBind function is a unique pointer to a FunctionData object.
// This result of this function is used as an argument to the GPUExecutionFunction function (data_p
// argument), which is called to execute the table function.
unique_ptr<FunctionData> SiriusRegistration::GPUExecutionBind(ClientContext& context,
                                                              TableFunctionBindInput& input,
                                                              vector<LogicalType>& return_types,
                                                              vector<Identifier>& names)
{
  auto result   = make_uniq<SiriusTableFunctionData>();
  result->query = input.inputs[0].ToString();
  if (auto it = input.named_parameters.find(ENABLE_OPTIMIZER_PARAM_KEY);
      it != input.named_parameters.end() && !it->second.IsNull()) {
    result->enable_optimizer = BooleanValue::Get(it->second);
  }

  std::optional<std::string> query_label = std::nullopt;
  // take any query_label that was set using sirius_set_query_label SQL call
  // (connection-scoped: it lives on THIS connection's per-connection state).
  if (auto conn_state = get_sirius_connection_state(context)) {
    query_label = conn_state->take_pending_query_label();
  }
  // however, give precedence to a query_label that was set inline in with
  // gpu_execution SQL call.
  if (auto it = input.named_parameters.find(QUERY_LABEL_PARAM_KEY);
      it != input.named_parameters.end() && not it->second.IsNull()) {
    query_label = it->second.ToString();
  }
  // Stored on the bind data; each execution builds its own sirius_interface
  // from it (execution state is per-execution, not bind-held).
  result->query_label = std::move(query_label);

  if (input.inputs[0].IsNull()) {
    throw BinderException("gpu_execution cannot be called with a NULL parameter");
  }

  // Route Sirius-owned remote parquet reads through Sirius's own bind:
  // read_parquet('s3://…') -> sirius_read_parquet('s3://…'). DuckDB core has no
  // S3 filesystem, so without this rewrite the s3:// bind fails before Sirius
  // ever runs. Local paths and non-s3 calls are left untouched.
  //
  // Capture the pre-rewrite query first: a CPU fallback of a LOCAL read must
  // replay the original read_parquet (not the rewritten sirius_read_parquet,
  // which throws off the GPU). An s3:// query has no CPU fallback — the fallback
  // path detects it and raises a clear error instead of replaying.
  result->cpu_fallback_query = result->query;
  result->query              = sirius::rewrite_sirius_owned_remote_parquet_calls(result->query);

  // Parse the query just to get the result type information. The Sirius
  // physical plan is NOT built here: it is regenerated fresh inside each
  // execution's window (GPUExecutionFunction) so every execution observes the
  // pin registry and configuration current at execute time — a plan built at
  // bind would carry pin-registry pointers a later unpin invalidates.
  Planner planner(context);
  planner.CreatePlan(SiriusTableFunctionData::ParseStatement(context, result->query));
  D_ASSERT(planner.plan);
  if (planner.plan) {
    result->source_policy = sirius::transparent::derive_plan_source_policy(*planner.plan, context);
  }

  result->statement_read_only = planner.properties.IsReadOnly();
  result->bind_names          = planner.names;
  result->bind_types          = planner.types;

  for (auto& column : planner.names) {
    names.emplace_back(column);
  }
  for (auto& type : planner.types) {
    return_types.emplace_back(type);
  }

  return std::move(result);
}

// Per-execution state for gpu_execution(): a reusable prepared statement gets a
// FRESH instance for every execution (init_global runs once per execution),
// while the bind data above stays a pure re-executable template.
struct SiriusExecutionGlobalState : public GlobalTableFunctionState {
  unique_ptr<QueryResult> res;
  unique_ptr<Connection> conn;
  unique_ptr<::sirius::sirius_interface> sirius_iface;
  bool finished = false;
  idx_t MaxThreads() const override { return 1; }
};

unique_ptr<GlobalTableFunctionState> SiriusRegistration::GPUExecutionInitGlobal(
  ClientContext& context, TableFunctionInitInput& input)
{
  auto gstate  = make_uniq<SiriusExecutionGlobalState>();
  gstate->conn = make_uniq<Connection>(*context.db);
  return std::move(gstate);
}

void SiriusRegistration::GPUExecutionFunction(ClientContext& context,
                                              TableFunctionInput& data_p,
                                              DataChunk& output)
{
  auto& data   = (SiriusTableFunctionData&)*data_p.bind_data;
  auto& gstate = data_p.global_state->Cast<SiriusExecutionGlobalState>();
  if (gstate.finished) { return; }

  if (!gstate.res) {
    auto conn_state    = get_sirius_connection_state(context);
    auto session_label = conn_state ? conn_state->session_label() : std::optional<std::string>{};
    auto start         = std::chrono::high_resolution_clock::now();
    auto sirius_ctx    = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    ErrorData gpu_error;
    bool statement_read_only       = data.statement_read_only;
    bool gpu_failed                = false;
    bool runtime_unavailable_error = false;
    sirius::transparent::failure_cause failure;
    sirius::transparent::late_failure_trace failure_trace;
    bool non_rollbackable_state = false;
    std::shared_ptr<sirius::op::scan::test_injections const> injections;

    // The execution window: fresh plan extraction, Sirius physical plan
    // generation, execution and mandatory cleanup all happen inside one scope
    // on this thread; released before the first Fetch. The CPU fallback below
    // runs outside the window.
    {
      std::optional<duckdb::SiriusContext::StandaloneQueryScope> window;
      try {
        if (sirius_ctx) {
          Value mark_unavailable;
          if (context.TryGetCurrentSetting("sirius_test_mark_runtime_unavailable_before_window",
                                           mark_unavailable) &&
              !mark_unavailable.IsNull() && mark_unavailable.GetValue<bool>()) {
            sirius_ctx->mark_runtime_unavailable();
          }
          window.emplace(*sirius_ctx, context, "gpu_execution");
        }

        unique_ptr<LogicalOperator> query_plan;
        {
          // Suppress the optimizer hooks for this nested planning pass.
          duckdb::SiriusContext::InternalQueryGuard guard(context);
          query_plan = data.ExtractPlan(context, &statement_read_only);
        }
        SIRIUS_LOG_DEBUG("Query plan:\n{}", query_plan->ToString());
        auto sirius_physical_plan =
          SiriusGeneratePhysicalPlan(context, query_plan, window->query_id());
        SIRIUS_LOG_DEBUG("Done generating sirius physical plan");

        auto prepared     = make_shared_ptr<PreparedStatementData>(StatementType::SELECT_STATEMENT);
        prepared->names   = data.bind_names;
        prepared->types   = data.bind_types;
        auto gpu_prepared = make_shared_ptr<::sirius::sirius_prepared_statement_data>(
          std::move(prepared), std::move(sirius_physical_plan));

        gstate.sirius_iface =
          make_uniq<::sirius::sirius_interface>(context, data.query_label, session_label);
        gstate.res = gstate.sirius_iface->sirius_execute_query(
          context, data.query, std::move(gpu_prepared), window->query_id());
        if (gstate.res->HasError()) {
          gpu_error = gstate.res->GetErrorObject();
          gstate.res.reset();
          gpu_failed = true;
        }
      } catch (duckdb::SiriusBeginWindowFailureException&) {
        // Typed begin-window failure: never a fallback candidate.
        throw;
      } catch (duckdb::SiriusRuntimeUnavailableException& e) {
        gpu_error                 = ErrorData(e);
        gpu_failed                = true;
        runtime_unavailable_error = true;
      } catch (std::exception& e) {
        if (window) window->report_failure(std::current_exception());
        gpu_error  = ErrorData(e);
        gpu_failed = true;
      }
      // Mandatory cleanup + release BEFORE any fallback/throw decision — no
      // exit may skip it; a non-std exception is handled by the window's
      // destructor backstop.
      if (window) {
        injections             = window->injections();
        non_rollbackable_state = window->non_rollbackable_state();
        if (gpu_failed) {
          failure_trace.cause = window->failure().cause;
          if (sirius_ctx) sirius_ctx->record_late_failure(*failure_trace.cause);
        }
        failure = std::move(*window).finish().failure().value_or(failure);
        window.reset();
      } else if (gpu_failed && sirius_ctx) {
        sirius_ctx->record_late_failure(failure.cause);
      }
    }

    if (gpu_failed) {
      failure_trace.cause = failure.cause;
      // Cancellation is never a fallback candidate; a pre-existing-unavailable
      // error on an S3 query keeps its stable typed message (no CPU fallback
      // exists for S3, so the S3 rewrite inside the fallback helper must not
      // replace it).
      if (gpu_error.Type() == ExceptionType::INTERRUPT) { gpu_error.Throw(); }
      if (runtime_unavailable_error &&
          sirius::references_sirius_owned_s3_parquet(data.cpu_fallback_query)) {
        gpu_error.Throw();
      }
      // A discard COPY measures or checks the GPU run. This function's only fallback reruns the
      // SQL on DuckDB, so a statement that holds one is not answered that way, whether its plan
      // or its run failed.
      sirius::transparent::require_non_discard_cpu_replay(data.source_policy,
                                                          gpu_error.RawMessage());
      if (!duckdb_fallback_enabled(context)) {
        // Match transparent execution: keep ordinary types, but do not let a GPU
        // INTERNAL/FATAL error invalidate the database.
        if (gpu_error.Type() == ExceptionType::INTERNAL ||
            gpu_error.Type() == ExceptionType::FATAL) {
          throw ExecutorException("SiriusExecuteQuery error: " + gpu_error.RawMessage());
        }
        gpu_error.Throw("SiriusExecuteQuery error: ");
      }
      // Check the bound sources before entering CPU replay. The helper below
      // retains its existing SQL-text check as an additional S3 signal.
      sirius::transparent::require_cpu_replay(data.source_policy, "", gpu_error.RawMessage());
      if (sirius_ctx) { sirius_ctx->before_cpu_replay_for_testing(context); }
      // The retained helper also vetoes S3 mentioned only in SQL text (for example
      // an unused CTE omitted from the bound plan). Count replay only after this
      // final source guard and successful retirement of any window opened for this attempt.
      sirius::transparent::require_s3_cpu_replay(
        data.source_policy, data.cpu_fallback_query, gpu_error.RawMessage());
      D_ASSERT(!gstate.res && !gstate.finished);
      if (injections && injections->interrupt_before_replay) context.Interrupt();
      auto const read_only = injections && injections->override_read_only
                               ? *injections->override_read_only
                               : statement_read_only;
      auto admission       = sirius::transparent::admit_cpu_replay(
        context, read_only, std::nullopt, non_rollbackable_state, false);
      failure_trace.replay     = false;
      failure_trace.refused_by = admission.refused_by;
      if (!admission.admitted) {
        if (sirius_ctx) sirius_ctx->record_late_refusal(*admission.refused_by);
        throw std::runtime_error("Sirius CPU replay refused: " + gpu_error.RawMessage());
      }
      SIRIUS_LOG_ERROR("SiriusExecuteQuery error: {}", gpu_error.RawMessage());
      print_cpu_fallback_banner(gpu_error.RawMessage());
      auto cpu_replay = run_internal_cpu_fallback_query(
        context, *gstate.conn, data.cpu_fallback_query, gpu_error.RawMessage(), sirius_ctx.get());
      if (cpu_replay.policy_refused) {
        failure_trace.refused_by =
          sirius::transparent::late_failure_condition::policy_refused_in_replay;
        if (sirius_ctx) sirius_ctx->record_late_refusal(*failure_trace.refused_by);
      } else {
        failure_trace.replay = true;
        if (sirius_ctx) {
          sirius_ctx->record_late_replay(failure.cause, read_only);
          sirius_ctx->record_transparent_runtime_fallback();
        }
      }
      gstate.res = cpu_replay.take();
    }
    auto end      = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    SIRIUS_LOG_INFO("Execute query time: {:.2f} ms", duration.count() / 1000.0);
  }

  auto result_chunk = gstate.res->Fetch();
  if (result_chunk == nullptr) {
    gstate.finished = true;
    output.CheckCardinality(0);
    return;
  }

  output.Reference(*result_chunk);
  return;
}

[[maybe_unused]] static unique_ptr<LogicalOperator> OptimizePlan(ClientContext& context,
                                                                 Planner& planner,
                                                                 Connection& new_conn)
{
  unique_ptr<LogicalOperator> plan;
  plan = std::move(planner.plan);

  Optimizer optimizer(*planner.binder, context);
  plan = optimizer.Optimize(std::move(plan));
  SIRIUS_LOG_DEBUG("Query plan:\n{}", plan->ToString());

  ColumnBindingResolver resolver;
  ColumnBindingResolver verifier(true);
  verifier.VisitOperator(*plan);
  resolver.VisitOperator(*plan);

  plan->ResolveOperatorTypes();

  return plan;
}

struct PinTableArgs {
  std::string path;
  std::string tier;
  std::string name;
  std::optional<std::vector<std::string>> cols;
  /// Per-column usefulness hints from `unique_cols`; each name denotes an independent key.
  std::vector<std::string> declared_unique_columns;
  /// Optional per-call request for Simpatico pin compression. When omitted,
  /// the legacy session/config setting remains the default.
  std::optional<bool> compression;
  /// Resolved at bind time: "parquet" or "duckdb". Chosen from an explicit
  /// `format` named parameter, else inferred from the path extension
  /// (.parquet -> parquet, .db/.duckdb -> duckdb).
  std::string format;
  /// duckdb-native only: schema that contains the table named by `name`. Defaults
  /// to "main"; the catalog search path (current/USE'd database) still applies.
  std::string schema = "main";
};

struct PinTableFunctionData : public TableFunctionData {
  PinTableArgs args;
  bool finished = false;
};

namespace {

// Resolve the kept-column logical indices for a pin: the positions of the
// user-requested @p cols within @p schema_names (preserving requested order), or
// identity over all columns when @p cols is absent/empty.
std::vector<std::size_t> resolve_pin_kept_indices(
  std::vector<std::string> const& schema_names, std::optional<std::vector<std::string>> const& cols)
{
  std::vector<std::size_t> keep;
  if (cols && !cols->empty()) {
    std::unordered_map<std::string, std::size_t> pos;
    pos.reserve(schema_names.size());
    for (std::size_t i = 0; i < schema_names.size(); ++i) {
      pos.emplace(schema_names[i], i);
    }
    for (auto const& c : *cols) {
      auto it = pos.find(c);
      if (it == pos.end()) {
        throw InvalidInputException("pin_table: column '" + c + "' not found in table schema");
      }
      keep.push_back(it->second);
    }
  } else {
    keep.resize(schema_names.size());
    for (std::size_t i = 0; i < schema_names.size(); ++i) {
      keep[i] = i;
    }
  }
  return keep;
}

// Build the table_info for a parquet pin. It drives the ingestible read and is the
// source cache_entry_info::from reads to build the pinned entry's cache descriptor:
// it carries the FULL schema in names/returned_types (build_scan_plan indexes them
// by primary index) plus projection_ids when a column subset is pinned, from which
// cache_entry_info::from derives the column_ids-aligned names the gather needs.
std::unique_ptr<sirius::op::scan::parquet_ingestible_table_info> build_parquet_pin_info(
  sirius::scan_manager::sirius_scan_manager& scan_mgr,
  std::vector<std::string> const& file_paths,
  std::optional<std::vector<std::string>> const& cols,
  std::size_t batch_size,
  vector<LogicalType>& pinned_column_types)
{
  using sirius::op::scan::parquet_ingestible_table_info;
  auto desc = scan_mgr.describe_parquet(file_paths.front());
  std::vector<std::string> schema_names(desc.names.begin(), desc.names.end());
  auto keep            = resolve_pin_kept_indices(schema_names, cols);
  bool const is_subset = cols && !cols->empty();

  auto info                 = std::make_unique<parquet_ingestible_table_info>();
  info->resolved_file_paths = file_paths;
  info->bound_types         = desc.return_types;
  info->returned_types      = sirius::from_duckdb_vec(desc.return_types);  // full schema
  info->names               = desc.names;                                  // full schema
  for (auto idx : keep) {
    info->column_ids.emplace_back(duckdb::ColumnIndex(static_cast<duckdb::idx_t>(idx)));
    // Pin-time DuckDB type of each pinned column, in column_ids (batch-column)
    // order. Taken from the native DuckDB schema rather than round-tripped
    // through sirius::logical_type: the zone-map capture keys its type
    // allowlist on exact LogicalType identity (e.g. timestamp units).
    pinned_column_types.push_back(desc.return_types[idx]);
  }
  if (is_subset) {
    // Non-empty projection_ids forces scan_plan::is_projected() so the cudf reader
    // projects to exactly the pinned columns (identity into column_ids).
    for (std::size_t k = 0; k < keep.size(); ++k) {
      info->projection_ids.push_back(static_cast<duckdb::idx_t>(k));
    }
  }
  info->projected_output_count = keep.size();
  info->approximate_batch_size = batch_size;
  return info;
}

// A duckdb-native pin is a positional snapshot of the table's last-checkpointed
// disk image: a later checkpoint would compact tombstoned rows and flush transient
// appends, silently shifting rowids out from under the cache (and compressing the
// in-memory transient segments the query-time insert delta reads). Suppress both
// WAL auto-checkpoint triggers — the size threshold and the entry count — before
// the pin's metadata walk snapshots the on-disk row groups. The DBConfig is shared
// by every attached database, so this covers them all. Idempotent, and deliberately
// not restored on unpin (or when a later pin step fails): a restore would need pin
// refcounting to be safe against other pins taken meanwhile. Manual CHECKPOINT —
// and DETACH of the pinned database, whose close runs a shutdown checkpoint —
// while pinned are outside the supported contract.
void suppress_auto_checkpoint_for_pin(ClientContext& context)
{
  auto& config                       = DBConfig::GetConfig(context);
  config.options.checkpoint_wal_size = NumericLimits<idx_t>::Maximum();
  config.SetOptionByName("wal_autocheckpoint_entries", Value::UBIGINT(0));
}

// Resolve an attached duckdb table from the catalog and build its table_info for a
// pin. The .db must be ATTACHed. The pin captures the table's (catalog, schema,
// table) name from the resolved DuckTableEntry; that name tuple must match what a
// later query's scan derives, because it is the cache identity
// (cache_entry_info::can_serve_with_columns) — not the DataTable* pointer. A single
// info serves both the read and the cached entry.
std::unique_ptr<sirius::op::scan::duckdb_native_ingestible_table_info> build_duckdb_pin_info(
  ClientContext& context,
  std::string const& table_ref,
  std::string const& schema_override,
  std::optional<std::vector<std::string>> const& cols,
  std::size_t batch_size,
  vector<LogicalType>& pinned_column_types)
{
  using sirius::op::scan::duckdb_native_ingestible_table_info;

  // 'table_ref' is the (optionally schema/catalog-qualified) table name. Resolve it
  // through the catalog honoring the client's search path — so a bare name picks up
  // the current/USE'd database — yielding the same DataTable* a query-time scan binds.
  auto const qname   = duckdb::QualifiedName::Parse(table_ref);
  auto const catalog = qname.Catalog();  // empty => search path
  auto const schema  = !qname.Schema().empty() ? qname.Schema() : Identifier(schema_override);
  auto const& table  = qname.Name();

  // Non-template catalog lookup + Cast (mirroring the pipeline converter). The
  // templated Catalog::GetEntry<DuckTableEntry> would ODR-use DuckTableEntry::Name
  // (a static constexpr inherited from TableCatalogEntry), emitting a duplicate
  // symbol against libduckdb_static at link time.
  auto& entry_base = duckdb::Catalog::GetEntry(
    context, duckdb::CatalogType::TABLE_ENTRY, duckdb::QualifiedName(catalog, schema, table));
  auto& entry         = entry_base.Cast<duckdb::DuckTableEntry>();
  auto& storage       = entry.GetStorage();
  auto const& columns = entry.GetColumns();
  auto schema_names   = columns.GetColumnNames();  // logical order
  auto schema_types   = columns.GetColumnTypes();  // logical order

  auto keep            = resolve_pin_kept_indices(schema_names, cols);
  auto const canonical = storage.GetAttached().GetStorageManager().GetDBPath();

  // Fixed-size ARRAY columns pin only when their child is a fixed-width scalar.
  // DuckDB stores such a child as a flat StandardColumnData the delta and decoder
  // paths can stage. A varchar or nested child (VARCHAR[N], ARRAY of ARRAY/STRUCT)
  // has no such path, and a varchar child passes the StandardColumnData cast that
  // would stage zero-byte descriptors. Decline it up front so the error names the
  // column instead of surfacing deep in metadata decoding.
  for (auto col : keep) {
    auto const type = sirius::from_duckdb(schema_types[col]);
    if (type.is_array() && !type.array_child().is_fixed_width()) {
      throw InvalidInputException(
        "pin_table: column '%s' of table '%s' is an ARRAY with a %s child, which duckdb-native "
        "pins do not support (only fixed-width scalar children); pin a column subset without it "
        "(cols=[...])",
        schema_names[col],
        table_ref,
        type.array_child().to_string());
    }
  }

  // Update chains version values in place, invisibly to the DELETE
  // keep-masks — a pin would serve stale values to every query until the
  // chains are folded away. Refuse; CHECKPOINT folds the chains into the
  // base data.
  {
    std::vector<duckdb::storage_t> pinned_storage_cols(keep.begin(), keep.end());
    if (sirius::op::scan::any_update_chains(
          storage, pinned_storage_cols, static_cast<std::size_t>(storage.GetTotalRows()))) {
      throw InvalidInputException(
        "pin_table: table '%s' has in-memory update chains on a pinned column; run CHECKPOINT "
        "before pinning",
        table_ref);
    }
    // Committed-but-uncheckpointed appends live in transient (in-memory)
    // segments the pin's disk-image walk cannot stage; without this check the
    // failure would surface as a decoder byte-size error deep in the pin.
    // Bulk-flushed appends (>= row-group-sized inserts) are checkpoint-shaped
    // and not detectable here.
    if (sirius::op::scan::any_uncheckpointed_appends(storage, pinned_storage_cols)) {
      throw InvalidInputException(
        "pin_table: table '%s' has uncheckpointed rows; run CHECKPOINT before pinning", table_ref);
    }
  }

  auto info     = std::make_unique<duckdb_native_ingestible_table_info>();
  info->storage = &storage;
  info->context = &context;
  info->db_path = canonical;
  // Match the scan path by deriving the cache identity from the resolved entry.
  info->catalog_name           = entry.ParentCatalog().GetName().GetIdentifierName();
  info->schema_name            = entry.ParentSchema().name.GetIdentifierName();
  info->table_name             = entry.name.GetIdentifierName();
  info->table_identity         = {entry.oid, entry.GetStorage().GetRowGroupCollection()};
  info->approximate_batch_size = batch_size;
  // Full-schema names (logical order) so column_names() can derive the
  // column_ids-aligned view; the decoder itself ignores names.
  info->names.assign(schema_names.begin(), schema_names.end());
  info->returned_types = sirius::from_duckdb_vec(schema_types);
  for (auto col : keep) {
    info->column_ids.emplace_back(duckdb::ColumnIndex(static_cast<duckdb::idx_t>(col)));
    // Exact pin-time DuckDB type per pinned column (see build_parquet_pin_info).
    pinned_column_types.push_back(schema_types[col]);
    sirius::op::scan::projected_column pc;
    pc.is_rowid    = false;
    pc.storage_idx = duckdb::StorageIndex(static_cast<duckdb::idx_t>(col));
    info->projected_cols.push_back(pc);
    auto t = sirius::from_duckdb(schema_types[col]);
    info->projected_types.push_back(t);
    info->output_types.push_back(t);
  }
  info->projected_output_count = keep.size();
  return info;
}

}  // namespace

// DuckDB stores these settings in the client context; NULL leaves the engine's limit in force.
static void SetParquetFooterStatisticsReadLimit(ClientContext& /*context*/,
                                                SetScope /*scope*/,
                                                Value& parameter)
{
  if (!parameter.IsNull() && parameter.GetValue<int64_t>() < -1) {
    throw InvalidInputException(
      "A footer-statistics read limit is -1 (no limit), 0 (cached statistics only) or the most "
      "footers to read for one scan; got %s",
      parameter.ToString());
  }
}

// Session-only: a GLOBAL value could be reset away, and DuckDB then calls the option unrecognized.
static void add_footer_read_limit_option(DBConfig& config, char const* name, char const* files)
{
  ExtensionOption option(
    StringUtil::Format(
      "The most footers of %s files parquet_footer_statistics reads for one scan; a scan that "
      "needs more is planned without them. -1: no limit, 0: cached statistics only, NULL: "
      "sirius.operator_params.%s",
      files,
      name),
    LogicalType::BIGINT,
    SetParquetFooterStatisticsReadLimit,
    Value(LogicalType::BIGINT),
    SetScope::SESSION,
    /*is_debug=*/false,
    /*is_deprecated=*/false);
  option.supports_global = false;
  config.AddExtensionOption(name, std::move(option));
  // DuckDB keeps no value for a NULL default; reading the option then fails. Store the NULL.
  optional_ptr<const ConfigurationOption> builtin;
  auto const index = config.TryGetSettingIndex(name, builtin);
  if (index.IsValid() && !config.user_settings.IsSet(index.GetIndex())) {
    config.SetOption(index.GetIndex(), Value(LogicalType::BIGINT));
  }
}

static bool parquet_footer_statistics_enabled(ClientContext& context)
{
  Value setting;
  return context.TryGetCurrentSetting("parquet_footer_statistics", setting) && !setting.IsNull() &&
         setting.GetValue<bool>();
}

// Statistics are an optimization: a footer that cannot be read leaves its scans as they were,
// and the scan itself reports the file's error.
static std::size_t warm_parquet_footer_statistics(ClientContext& context,
                                                  std::vector<std::string> const& paths)
{
  if (!parquet_footer_statistics_enabled(context)) { return 0; }
  try {
    return sirius::transparent::read_parquet_footer_statistics(context, paths);
  } catch (std::exception const& e) {
    SIRIUS_LOG_DEBUG("No footer statistics read ahead: {}", e.what());
    return 0;
  }
}

unique_ptr<FunctionData> SiriusRegistration::PinTableBind(ClientContext& context,
                                                          TableFunctionBindInput& input,
                                                          vector<LogicalType>& return_types,
                                                          vector<Identifier>& names)
{
  auto result = make_uniq<PinTableFunctionData>();

  // The positional path is optional: parquet uses it (file/glob); duckdb takes no
  // positional (its table is named by 'name' and resolved from the catalog).
  if (!input.inputs.empty() && !input.inputs[0].IsNull()) {
    result->args.path = input.inputs[0].ToString();
  }

  auto tier_it = input.named_parameters.find("tier");
  if (tier_it == input.named_parameters.end() || tier_it->second.IsNull()) {
    throw BinderException("pin_table requires a 'tier' named parameter");
  }
  result->args.tier = tier_it->second.ToString();
  if (result->args.tier != "gpu" && result->args.tier != "host" && result->args.tier != "parquet") {
    throw NotImplementedException("pin_table tier='" + result->args.tier +
                                  "' is not supported (only 'gpu', 'host' and 'parquet')");
  }

  auto name_it = input.named_parameters.find("name");
  if (name_it == input.named_parameters.end() || name_it->second.IsNull()) {
    throw BinderException("pin_table requires a 'name' named parameter");
  }
  result->args.name = name_it->second.ToString();

  auto cols_it = input.named_parameters.find("cols");
  if (cols_it != input.named_parameters.end() && !cols_it->second.IsNull()) {
    vector<string> cols;
    for (auto& val : ListValue::GetChildren(cols_it->second)) {
      if (val.IsNull()) {
        throw BinderException("pin_table 'cols' list cannot contain NULL entries");
      }
      cols.push_back(val.ToString());
    }
    result->args.cols = std::move(cols);
  }

  auto compression_it = input.named_parameters.find("compression");
  if (compression_it != input.named_parameters.end() && !compression_it->second.IsNull()) {
    result->args.compression = compression_it->second.GetValue<bool>();
  }

  auto unique_cols_it = input.named_parameters.find("unique_cols");
  if (unique_cols_it != input.named_parameters.end() && !unique_cols_it->second.IsNull()) {
    for (auto const& value : ListValue::GetChildren(unique_cols_it->second)) {
      if (value.IsNull()) {
        throw BinderException("pin_table 'unique_cols' list cannot contain NULL entries");
      }
      result->args.declared_unique_columns.push_back(value.ToString());
    }
  }

  // Resolve the source format: an explicit 'format' parameter, else inferred from
  // the path extension (.parquet -> parquet, .db/.duckdb -> duckdb).
  auto to_lower = [](std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
  };
  auto ends_with = [](std::string const& s, std::string_view suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
  };
  auto format_it = input.named_parameters.find("format");
  if (format_it != input.named_parameters.end() && !format_it->second.IsNull()) {
    result->args.format = to_lower(format_it->second.ToString());
    if (result->args.format != "parquet" && result->args.format != "duckdb") {
      throw BinderException("pin_table 'format' must be 'parquet' or 'duckdb', got '" +
                            result->args.format + "'");
    }
  } else if (!result->args.path.empty()) {
    auto lowered = to_lower(result->args.path);
    if (ends_with(lowered, ".parquet")) {
      result->args.format = "parquet";
    } else if (ends_with(lowered, ".db") || ends_with(lowered, ".duckdb")) {
      result->args.format = "duckdb";
    } else {
      throw BinderException("pin_table: cannot infer format from path '" + result->args.path +
                            "'; pass format => 'parquet' or 'duckdb'");
    }
  } else {
    throw BinderException("pin_table: provide a positional path (parquet) or format => 'duckdb'");
  }

  if (result->args.format == "parquet") {
    if (result->args.path.empty()) {
      throw BinderException("pin_table: format 'parquet' requires a positional path argument");
    }
  } else {
    if (result->args.tier == "parquet") {
      // The tier pins undecoded parquet bytes, so there have to be some.
      throw BinderException(
        "pin_table tier='parquet' only applies to format 'parquet'; a duckdb-native table has "
        "no parquet column chunks to pin");
    }
    // duckdb: 'name' is the (optionally qualified) table to pin, resolved from the
    // catalog — no path needed. 'schema' is a SQL reserved word, so the optional
    // schema override is the 'schema_name' parameter.
    auto schema_it = input.named_parameters.find("schema_name");
    if (schema_it != input.named_parameters.end() && !schema_it->second.IsNull()) {
      result->args.schema = schema_it->second.ToString();
    }
  }

  if (!result->args.declared_unique_columns.empty() &&
      (result->args.format != "parquet" || result->args.tier == "parquet")) {
    throw BinderException(
      "pin_table 'unique_cols' requires format 'parquet' and tier 'gpu' or 'host'");
  }

  return_types.emplace_back(LogicalType::BOOLEAN);
  names.emplace_back("Success");
  return std::move(result);
}

void SiriusRegistration::PinTableFunction(ClientContext& context,
                                          TableFunctionInput& data_p,
                                          DataChunk& output)
{
  auto& data = data_p.bind_data->CastNoConst<PinTableFunctionData>();
  if (data.finished) { return; }

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw InvalidInputException("pin_table requires the Sirius context to be initialized");
  }

  // Pin materialization mutates the shared scan-manager registry and drives
  // the shared GPU runtime, so it runs inside its own execution window.
  // finish() at the end of this body quiesces any transient per-query state
  // the materialization created; the pinned entries themselves persist across
  // windows.
  duckdb::SiriusContext::StandaloneQueryScope window(
    *sirius_ctx, context, "pin_table", sirius::exec::query_admission::access::maintenance);
  auto const query_id = window.query_id();
  try {
    // The read is driven by sirius::materialize_all_batches (pin_table.cpp), which
    // round-robins the materialized batches across GPU memory spaces. Host pins continue
    // the scan manager's cursor across tables and interleave destination host spaces.
    // For tier='host' each materialized GPU table is
    // then converted to a host_data_representation (via the GPU<->HOST converter) so
    // the pinned data lives in pinned host memory.
    auto& memory_manager = sirius_ctx->get_memory_manager();
    auto gpu_spaces      = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    if (gpu_spaces.empty()) {
      throw InvalidInputException("pin_table: no GPU memory space available");
    }

    // For host tier, build a target_gpu_id -> NUMA-local host memory_space map.
    // Each round-robin GPU's host conversion should pin its data on the host
    // memory_space whose NUMA node matches the GPU. Fall back to host_spaces[0]
    // when the GPU's NUMA node is unknown or no matching host space exists.
    std::unordered_map<int, cucascade::memory::memory_space*> host_space_by_gpu;
    if (data.args.tier == "host") {
      auto host_spaces = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
      if (host_spaces.empty()) {
        throw InvalidInputException("pin_table: no HOST memory space available");
      }
      auto* fallback_host = const_cast<cucascade::memory::memory_space*>(host_spaces[0]);
      auto const& topo    = sirius_ctx->get_config().get_hw_topology();
      for (auto const* gpu_space : gpu_spaces) {
        int const gpu_id = gpu_space->get_device_id();
        int numa_node    = -1;
        if (static_cast<size_t>(gpu_id) < topo.gpus.size()) {
          numa_node = topo.gpus[gpu_id].numa_node;
        }
        cucascade::memory::memory_space* picked = fallback_host;
        if (numa_node >= 0) {
          for (auto* hs : host_spaces) {
            if (hs->get_device_id() == numa_node) {
              picked = const_cast<cucascade::memory::memory_space*>(hs);
              break;
            }
          }
        }
        host_space_by_gpu[gpu_id] = picked;
      }
    }

    auto& scan_mgr               = sirius_ctx->get_scan_manager();
    std::size_t const batch_size = duckdb::query_operator_options(context)->scan_task_batch_size;

    // materialize_all_batches round-robins reads across these GPUs and reports the
    // per-batch placement; insert_pinned_entry wants non-const memory_space*.
    std::vector<cucascade::memory::memory_space*> gpu_spaces_mut;
    gpu_spaces_mut.reserve(gpu_spaces.size());
    for (auto const* s : gpu_spaces) {
      gpu_spaces_mut.push_back(const_cast<cucascade::memory::memory_space*>(s));
    }

    // Build the ingestible (drives the metadata walk + decode) from one table_info.
    // duckdb-native has no standalone reader, so both formats go through their
    // gpu_ingestible — one read path.
    std::shared_ptr<sirius::op::scan::gpu_ingestible> ingestible;
    // Rows of the pinned table, which the automatic-plan size check extrapolates the first
    // chunk to; 0 when unknown. Called only when that check applies, since a parquet pin reads
    // every file's footer for it.
    std::function<std::size_t()> count_table_rows = [] { return std::size_t{0}; };
    // Pin-time DuckDB types of the pinned columns, in column_ids (batch-column)
    // order — the zone-map capture keys its type allowlist on these exact types.
    vector<LogicalType> pinned_column_types;
    // The pin transaction's MVCC fence on the pinned table's own AttachedDatabase;
    // meaningful only for format == "duckdb" (see duckdb_mvcc_metadata::v_base).
    transaction_t duckdb_pin_v_base               = 0;
    std::uint64_t duckdb_pin_checkpoint_iteration = 0;

    if (data.args.format == "duckdb") {
      auto info = build_duckdb_pin_info(
        context, data.args.name, data.args.schema, data.args.cols, batch_size, pinned_column_types);
      count_table_rows = [rows = static_cast<std::size_t>(info->storage->GetTotalRows())] {
        return rows;
      };
      // After the catalog resolution (so a bad table name fails without side
      // effects) but before make_ingestible snapshots the on-disk row groups.
      suppress_auto_checkpoint_for_pin(context);
      // Not the default database's counter: each AttachedDatabase has its own MVCC
      // start_time domain, and pins usually target an ATTACHed .db (the catalog
      // resolved by build_duckdb_pin_info), so read the fence off that catalog's
      // DuckTransaction.
      auto& pinned_catalog      = Catalog::GetCatalog(context, Identifier(info->catalog_name));
      duckdb_pin_v_base         = DuckTransaction::Get(context, pinned_catalog).start_time;
      auto& attached_database   = info->storage->GetAttached();
      auto const* block_manager = dynamic_cast<SingleFileBlockManager const*>(
        &attached_database.GetStorageManager().GetBlockManager());
      if (block_manager == nullptr) {
        throw InvalidInputException("pin_table: DuckDB-native pins require a single-file database");
      }
      ingestible = sirius::op::scan::make_ingestible(std::move(info));
      scan_mgr.acquire_checkpoint_key(query_id, attached_database);
      ingestible->ensure_metadata_prepared();
      sirius_ctx->observe_native_checkpoint_for_testing(
        context,
        "pin_prepared",
        std::static_pointer_cast<sirius::op::scan::duckdb_native_gpu_ingestible>(ingestible)
          ->checkpoint_iteration());
      duckdb_pin_checkpoint_iteration =
        std::static_pointer_cast<sirius::op::scan::duckdb_native_gpu_ingestible>(ingestible)
          ->checkpoint_iteration();
    } else {  // parquet
      auto& fs   = FileSystem::GetFileSystem(context);
      auto files = fs.GlobFiles(data.args.path);
      std::vector<std::string> file_paths;
      file_paths.reserve(files.size());
      for (auto& f : files) {
        file_paths.push_back(f.path);
      }
      if (file_paths.empty()) {
        throw InvalidInputException("pin_table: no parquet files matched path: " + data.args.path);
      }
      // GlobFiles returns local files in directory order, and pinned chunks pack several
      // files each, so a table stored sorted across numbered files (part.0, part.1, ...) would
      // pin into chunks whose rows are not in order. Sorting the names with digit runs compared
      // numerically (part.2 before part.10) keeps such tables sorted within and across chunks,
      // which lets sorted-key aggregation apply to their scans. The full paths are compared, not
      // the file names, so a glob spanning directories keeps each directory's files together.
      // Nothing relies on this order for correctness.
      std::sort(file_paths.begin(), file_paths.end(), [](auto const& lhs, auto const& rhs) {
        return strverscmp(lhs.c_str(), rhs.c_str()) < 0;
      });
      warm_parquet_footer_statistics(context, file_paths);
      count_table_rows = [&context, file_paths, name = data.args.name]() -> std::size_t {
        try {
          return sirius::transparent::parquet_files_row_count(context, file_paths);
        } catch (std::exception const& e) {
          SIRIUS_LOG_DEBUG("[pin_table] '{}': no row count: {}", name, e.what());
          return 0;
        }
      };

      // tier='parquet' pins the undecoded bytes and stops there: there is no
      // decode, no GPU materialisation and no pinned_entry, because the residency
      // it creates lives in the IO cache and the ordinary scan path finds it by
      // path and offset. Everything below this point is the decode-and-place
      // machinery the other two tiers need, so this returns rather than falls
      // through it.
      if (data.args.tier == "parquet") {
        scan_mgr.pin_parquet_ranges(data.args.name, file_paths, data.args.cols);
        std::move(window).finish();
        output.data[0].Append(Value::BOOLEAN(true));
        output.CheckCardinality(1);
        data.finished = true;
        return;
      }

      auto info = build_parquet_pin_info(
        scan_mgr, file_paths, data.args.cols, batch_size, pinned_column_types);
      ingestible = sirius::op::scan::make_ingestible(std::move(info));
    }

    auto pin_options               = duckdb::query_operator_options(context);
    auto const& pin_op_params      = *pin_options;
    bool const capture_chunk_stats = pin_op_params.enable_pinned_zone_map_pruning;
    // Read from the connection running the CALL, so a table pins with the carriers that
    // connection asked for rather than whatever another connection set last.
    bool const compressed_pin = duckdb::compressed_materialization_enabled(context);
    if (!capture_chunk_stats && !compressed_pin) { pinned_column_types.clear(); }

    // Build the cache descriptor (table identity + column layout) from the
    // ingestible; it is stored on the pinned entry in place of the heavyweight
    // ingestible_table_info and drives later cache-hit matching + the gather.
    auto cache_info = sirius::scan_manager::cache_entry_info::from(ingestible->table_info());

    // Normalize declarations to the cached spelling; the registry sorts and deduplicates them.
    for (auto& column : data.args.declared_unique_columns) {
      auto const& names = cache_info.column_names();
      auto const found  = std::find_if(names.begin(), names.end(), [&](auto const& name) {
        return StringUtil::CIEquals(name, column);
      });
      if (found == names.end()) {
        throw InvalidInputException("pin_table 'unique_cols' entry '" + column +
                                    "' is not a column this pin caches for '" + data.args.name +
                                    "'");
      }
      column = *found;
    }

    // Compression config (tier-agnostic): load the per-table plan DSL from the plan
    // directory (if configured), then resolve it into a compression_pin_config. Both
    // the host and GPU pin paths compress with this when enabled.
    const auto& comp_cfg  = duckdb::session_compression_config(context);
    auto const unique_cfg = duckdb::query_operator_options(context);
    bool const compression_requested =
      data.args.compression.value_or(comp_cfg.enable_pin_table_compression);
    std::optional<std::string> plan_dsl;
    if (compression_requested && !comp_cfg.input_plan_dir.empty()) {
      namespace fs = std::filesystem;
      std::error_code ec;
      for (fs::directory_iterator it(comp_cfg.input_plan_dir, ec), end; !ec && it != end;
           it.increment(ec)) {
        auto const& entry = *it;
        if (entry.path().stem() != data.args.name) continue;
        std::error_code status_error;
        auto const status = entry.status(status_error);
        if (status_error) {
          SIRIUS_LOG_WARN("[pin_table] cannot inspect plan file '{}': {}",
                          entry.path().string(),
                          status_error.message());
          continue;
        }
        if (!fs::is_regular_file(status)) continue;
        std::ifstream file(entry.path());
        if (!file.is_open()) {
          SIRIUS_LOG_WARN("[pin_table] cannot open plan file '{}'", entry.path().string());
          continue;
        }
        std::string dsl;
        std::array<char, 4096> buffer;
        while (file.read(buffer.data(), buffer.size()) || file.gcount() > 0) {
          dsl.append(buffer.data(), static_cast<std::size_t>(file.gcount()));
        }
        // A partial read must not become a seemingly valid, truncated plan.
        if (file.bad() || !file.eof()) {
          SIRIUS_LOG_WARN("[pin_table] cannot read plan file '{}'", entry.path().string());
          continue;
        }
        if (dsl.empty()) {
          SIRIUS_LOG_WARN("[pin_table] plan file '{}' is empty", entry.path().string());
          continue;
        }
        plan_dsl = std::move(dsl);
        break;
      }
      if (ec)
        SIRIUS_LOG_WARN(
          "[pin_table] cannot scan plan dir '{}': {}", comp_cfg.input_plan_dir, ec.message());
    }

    sirius::compression_pin_config pin_comp{};
    if (compression_requested) {
      pin_comp.enabled                 = true;
      pin_comp.min_batch_size_bytes    = comp_cfg.min_batch_size_bytes;
      pin_comp.max_compressed_fraction = comp_cfg.max_compressed_fraction;
      pin_comp.column_names            = cache_info.column_names();
      if (plan_dsl.has_value()) {
        // The plan file carries one block per full-table column (schema order). A pin
        // may cache only a subset, so select the blocks for the pinned columns by their
        // full-table index (cache_info.column_ids, in pinned order) — the result lines
        // up 1:1 with the pinned table that compress_with_plan sees.
        std::vector<std::size_t> col_indices;
        col_indices.reserve(cache_info.column_ids.size());
        for (auto const& cid : cache_info.column_ids) {
          col_indices.push_back(static_cast<std::size_t>(cid.GetPrimaryIndex()));
        }
        auto selected = sirius::compression::select_plan_blocks(*plan_dsl, col_indices);
        if (selected.has_value()) {
          pin_comp.plan_dsl = std::move(*selected);
          SIRIUS_LOG_INFO("[pin_table] '{}' tier={}: compressing with plan for {} column(s)",
                          data.args.name,
                          data.args.tier,
                          pin_comp.column_names.size());
        } else {
          pin_comp.enabled = false;
          SIRIUS_LOG_WARN(
            "[pin_table] '{}': plan file does not cover all pinned columns; pinning uncompressed",
            data.args.name);
        }
      } else {
        SIRIUS_LOG_INFO(
          "[pin_table] '{}' tier={}: automatically selecting compression plans for {} column(s)",
          data.args.name,
          data.args.tier,
          pin_comp.column_names.size());
        if (data.args.tier == "gpu" && comp_cfg.min_table_device_fraction > 0) {
          std::size_t gpu_capacity = 0;
          for (auto const* space : gpu_spaces_mut) {
            gpu_capacity += space->get_max_memory();
          }
          // Any finite fraction is accepted; one whose threshold exceeds size_t saturates, which
          // leaves every pin uncompressed.
          auto const min_pin_bytes =
            comp_cfg.min_table_device_fraction * static_cast<double>(gpu_capacity);
          auto constexpr max_bytes = std::numeric_limits<std::size_t>::max();
          pin_comp.min_pin_bytes   = min_pin_bytes >= static_cast<double>(max_bytes)
                                       ? max_bytes
                                       : static_cast<std::size_t>(min_pin_bytes);
          pin_comp.table_rows      = count_table_rows();
        }
      }
    }

    // Uniqueness probe: with pin_table_prove_unique_keys, every column of a parquet pin is
    // observed for whole-table distinctness, as a join-key candidate and for late materialization.
    // A native table's scan takes the planner's PRIMARY KEY branch and never reads pin facts for
    // joins, so its columns are observed only when late materialization is on and could use them;
    // otherwise it would only cost pin time and GPU memory. The names outlive cache_info, which
    // every insert path moves from.
    auto const pinned_column_names = cache_info.column_names();
    auto const probe_unique_columns =
      std::vector<bool>(pinned_column_names.size(),
                        unique_cfg->prove_unique_keys && (data.args.format == "parquet" ||
                                                          unique_cfg->enable_late_materialization));

    auto pin_metadata = [&](std::vector<sirius::late_mat::unique_verdict> const& verdicts,
                            std::vector<std::size_t> row_counts) {
      sirius::scan_manager::pinned_entry_metadata metadata;
      metadata.declared_unique_columns = data.args.declared_unique_columns;
      if (verdicts.size() == pinned_column_names.size()) {
        for (std::size_t i = 0; i < verdicts.size(); ++i) {
          if (verdicts[i] == sirius::late_mat::unique_verdict::proven)
            metadata.proven_unique_columns.push_back(pinned_column_names[i]);
        }
      }
      if (data.args.format == "duckdb") {
        metadata.mvcc = sirius::scan_manager::duckdb_mvcc_metadata{
          duckdb_pin_v_base, std::move(row_counts), duckdb_pin_checkpoint_iteration};
      }
      return metadata;
    };

    // Every tier materializes through the scan manager's ioctx rather than cuDF's bundled
    // file_source factory, which binds to a single CUDA context.
    // That is mandatory on multi-GPU.
    if (data.args.tier == "host") {
      // Stream each batch GPU->host: materialize one batch on its round-robin GPU, convert it
      // to a pinned host representation (compressed when it qualifies) on that GPU's NUMA-local
      // host space, then free the GPU table before materializing the next. Peak GPU residency
      // stays at ~one batch, so the whole table never needs to fit in GPU memory. On multi-GPU
      // the chunks land round-robin across NUMA nodes; the cached-serve path then reads each
      // chunk back on a NUMA-local GPU.
      auto host_result = sirius::materialize_pin_to_host(
        *ingestible,
        gpu_spaces_mut,
        host_space_by_gpu,
        scan_mgr.get_host_pin_placement(),
        *scan_mgr.io_ctx(),
        pinned_column_types,
        pin_comp,
        {.expression_policy                 = pin_op_params.expression_policy(),
         .capture_chunk_stats               = capture_chunk_stats,
         .enable_compressed_materialization = compressed_pin,
         .probe_unique_columns              = probe_unique_columns,
         .unique_exact_max_bytes            = unique_cfg->unique_exact_max_bytes});
      sirius_ctx->get_event_publisher().publish_compressed_materialization(
        sirius::event::compressed_materialization_activity::pin_columns_narrowed,
        count_narrowed_columns(host_result.column_storage));
      // entry.memory_space is metadata only; each host_chunk carries its own per-GPU
      // NUMA-local memory_space. Pass a representative (the first GPU's host space).
      int const first_gpu_id          = gpu_spaces_mut[0]->get_device_id();
      auto* representative_host_space = host_space_by_gpu.at(first_gpu_id);

      scan_mgr.insert_pinned_entry_host(
        data.args.name,
        std::move(cache_info),
        std::move(host_result.chunks),
        *representative_host_space,
        std::move(pinned_column_types),
        std::move(host_result.chunk_stats),
        std::move(host_result.column_storage),
        pin_metadata(host_result.unique_verdicts, std::move(host_result.base_row_count_per_chunk)));
    } else if (pin_comp.enabled) {
      // GPU tier, compression enabled: narrow each materialized batch (when narrowing is
      // on), then compress it when it qualifies, keeping the compressed payload in device
      // memory; batches that do not qualify are pinned uncompressed. Both forms land in
      // one ordered chunk vector, so a table that mixes them pins without special-casing.
      auto dev_result = sirius::materialize_all_batches_compressed(
        *ingestible,
        gpu_spaces_mut,
        *scan_mgr.io_ctx(),
        pinned_column_types,
        pin_comp,
        {.expression_policy                 = pin_op_params.expression_policy(),
         .capture_chunk_stats               = capture_chunk_stats,
         .enable_compressed_materialization = compressed_pin,
         .probe_unique_columns              = probe_unique_columns,
         .unique_exact_max_bytes            = unique_cfg->unique_exact_max_bytes});
      sirius_ctx->get_event_publisher().publish_compressed_materialization(
        sirius::event::compressed_materialization_activity::pin_columns_narrowed,
        count_narrowed_columns(dev_result.column_storage));

      if (pin_comp.plan_dsl.empty() &&
          std::ranges::none_of(dev_result.chunks,
                               [](auto const& chunk) { return chunk.compressed != nullptr; })) {
        // Raw-only results must retain ordinary column-major insertion: re-pinning
        // additional columns merges them, and cached zone maps remain available.
        // These columns are private to this result; moving their buffers makes this
        // normalization independent of payload size, without another GPU copy.
        std::vector<std::unique_ptr<cudf::table>> tables;
        std::vector<cucascade::memory::memory_space*> spaces;
        for (auto& chunk : dev_result.chunks) {
          std::vector<std::unique_ptr<cudf::column>> columns;
          for (auto& column : chunk.columns) {
            columns.push_back(std::make_unique<cudf::column>(std::move(*column)));
          }
          tables.push_back(std::make_unique<cudf::table>(std::move(columns)));
          spaces.push_back(chunk.memory_space);
        }
        std::ignore = scan_mgr.insert_pinned_entry(
          data.args.name,
          std::move(cache_info),
          std::move(tables),
          std::move(spaces),
          std::move(pinned_column_types),
          std::move(dev_result.chunk_stats),
          std::move(dev_result.column_storage),
          pin_metadata(dev_result.unique_verdicts, std::move(dev_result.base_row_count_per_chunk)));
      } else {
        scan_mgr.insert_pinned_entry_device(
          data.args.name,
          std::move(cache_info),
          std::move(dev_result.chunks),
          *gpu_spaces_mut[0],
          std::move(dev_result.column_storage),
          pin_metadata(dev_result.unique_verdicts, std::move(dev_result.base_row_count_per_chunk)),
          std::move(pinned_column_types),
          std::move(dev_result.chunk_stats));
      }
    } else {
      // GPU tier, uncompressed: materialize every batch as a GPU-resident cudf::table
      // (with its GPU placement) and pin them in place.
      auto mat = sirius::materialize_all_batches(
        *ingestible,
        gpu_spaces_mut,
        *scan_mgr.io_ctx(),
        pinned_column_types,
        {.expression_policy                 = pin_op_params.expression_policy(),
         .capture_chunk_stats               = capture_chunk_stats,
         .enable_compressed_materialization = compressed_pin,
         .probe_unique_columns              = probe_unique_columns,
         .unique_exact_max_bytes            = unique_cfg->unique_exact_max_bytes});
      sirius_ctx->get_event_publisher().publish_compressed_materialization(
        sirius::event::compressed_materialization_activity::pin_columns_narrowed,
        count_narrowed_columns(mat.column_storage));
      auto base_row_count_per_chunk = std::move(mat.base_row_count_per_chunk);
      std::ignore                   = scan_mgr.insert_pinned_entry(
        data.args.name,
        std::move(cache_info),
        std::move(mat.tables),
        std::move(mat.chunk_memory_spaces),
        std::move(pinned_column_types),
        std::move(mat.chunk_stats),
        std::move(mat.column_storage),
        pin_metadata(mat.unique_verdicts, std::move(base_row_count_per_chunk)));
    }

    output.data[0].Append(Value::BOOLEAN(true));
    output.CheckCardinality(1);
    data.finished = true;
    std::move(window).finish();
  } catch (...) {
    auto error = std::current_exception();
    sirius_ctx->get_query_lifecycle_registry().report_failure(error, query_id);
    throw;
  }
}

struct UnpinTableFunctionData : public TableFunctionData {
  std::string name;
  bool finished = false;
};

unique_ptr<FunctionData> SiriusRegistration::UnpinTableBind(ClientContext& context,
                                                            TableFunctionBindInput& input,
                                                            vector<LogicalType>& return_types,
                                                            vector<Identifier>& names)
{
  auto result = make_uniq<UnpinTableFunctionData>();

  if (input.inputs.empty() || input.inputs[0].IsNull()) {
    throw BinderException("unpin_table requires a non-null name argument");
  }
  result->name = input.inputs[0].ToString();

  return_types.emplace_back(LogicalType::BOOLEAN);
  names.emplace_back("Success");
  return std::move(result);
}

void SiriusRegistration::UnpinTableFunction(ClientContext& context,
                                            TableFunctionInput& data_p,
                                            DataChunk& output)
{
  auto& data = data_p.bind_data->CastNoConst<UnpinTableFunctionData>();
  if (data.finished) { return; }

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw InvalidInputException("unpin_table requires the Sirius context to be initialized");
  }
  {
    // Registry removal must be serialized against execution windows (plan
    // generation reads pinned entries); a maintenance permit also excludes writers. Unpin
    // creates no per-query runtime state to clean.
    duckdb::SiriusContext::SlotGuard slot(
      *sirius_ctx, context, sirius::exec::query_admission::access::maintenance);
    sirius_ctx->get_scan_manager().remove_pinned_entry(data.name);
  }

  output.data[0].Append(Value::BOOLEAN(true));
  output.CheckCardinality(1);
  data.finished = true;
}

struct ResetSiriusCacheFunctionData : public TableFunctionData {
  bool finished = false;
};

unique_ptr<FunctionData> SiriusRegistration::ResetSiriusCacheBind(ClientContext& context,
                                                                  TableFunctionBindInput& input,
                                                                  vector<LogicalType>& return_types,
                                                                  vector<Identifier>& names)
{
  return_types.emplace_back(LogicalType::BOOLEAN);
  names.emplace_back("Success");
  return make_uniq<ResetSiriusCacheFunctionData>();
}

void SiriusRegistration::ResetSiriusCacheFunction(ClientContext& context,
                                                  TableFunctionInput& data_p,
                                                  DataChunk& output)
{
  auto& data = data_p.bind_data->CastNoConst<ResetSiriusCacheFunctionData>();
  if (data.finished) { return; }

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw InvalidInputException("reset_sirius_cache requires the Sirius context to be initialized");
  }
  if (sirius_ctx->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE) {
    sirius_ctx->throw_runtime_unavailable();
  }
  {
    // The slot is what makes this safe rather than merely usually safe: dropping
    // a cache frees the chunk buffers a running query's prefetching handles
    // point at, so the reset has to be serialized against execution windows the
    // same way pinned-registry mutation is.  A lock-only guard suffices --
    // rebuilding a cache creates no per-query runtime state to clean up.
    duckdb::SiriusContext::SlotGuard slot(
      *sirius_ctx, context, sirius::exec::query_admission::access::maintenance);
    sirius_ctx->reset_caches();
  }

  output.data[0].Append(Value::BOOLEAN(true));
  output.CheckCardinality(1);
  data.finished = true;
}

struct SiriusAnalyzeParquetData : public TableFunctionData {
  std::string path;
};

struct SiriusAnalyzeParquetState : public GlobalTableFunctionState {
  bool finished = false;
};

static unique_ptr<GlobalTableFunctionState> SiriusAnalyzeParquetInit(ClientContext& context,
                                                                     TableFunctionInitInput& input)
{
  return make_uniq<SiriusAnalyzeParquetState>();
}

static unique_ptr<FunctionData> SiriusAnalyzeParquetBind(ClientContext& context,
                                                         TableFunctionBindInput& input,
                                                         vector<LogicalType>& return_types,
                                                         vector<Identifier>& names)
{
  if (input.inputs.empty() || input.inputs[0].IsNull()) {
    throw BinderException("sirius_analyze_parquet requires a non-NULL path or glob");
  }
  auto result  = make_uniq<SiriusAnalyzeParquetData>();
  result->path = input.inputs[0].ToString();
  return_types.push_back(LogicalType::UBIGINT);
  names.push_back("files");
  return std::move(result);
}

static void SiriusAnalyzeParquetFunction(ClientContext& context,
                                         TableFunctionInput& data_p,
                                         DataChunk& output)
{
  auto const& data = data_p.bind_data->Cast<SiriusAnalyzeParquetData>();
  auto& state      = data_p.global_state->Cast<SiriusAnalyzeParquetState>();
  if (state.finished) { return; }
  std::vector<std::string> paths;
  for (auto const& file : FileSystem::GetFileSystem(context).GlobFiles(data.path)) {
    paths.push_back(file.path);
  }
  auto const cached = sirius::transparent::read_parquet_footer_statistics(context, paths);
  output.data[0].Append(Value::UBIGINT(cached));
  output.CheckCardinality(1);
  state.finished = true;
}

struct SiriusSetQueryLabelData : public TableFunctionData {
  std::string label;
  bool finished = false;
};

static unique_ptr<FunctionData> SiriusSetQueryLabelBind(ClientContext& context,
                                                        TableFunctionBindInput& input,
                                                        vector<LogicalType>& return_types,
                                                        vector<Identifier>& names)
{
  if (input.inputs.empty() || input.inputs[0].IsNull()) {
    throw BinderException("sirius_set_query_label requires a non-NULL VARCHAR argument");
  }
  auto result   = make_uniq<SiriusSetQueryLabelData>();
  result->label = input.inputs[0].ToString();
  return_types.push_back(LogicalType::BOOLEAN);
  names.push_back("ok");
  return std::move(result);
}

static void SiriusSetQueryLabelFunction(ClientContext& context,
                                        TableFunctionInput& data_p,
                                        DataChunk& output)
{
  auto& data = data_p.bind_data->CastNoConst<SiriusSetQueryLabelData>();
  if (data.finished) { return; }

  if (auto conn_state = get_sirius_connection_state(context)) {
    conn_state->set_pending_query_label(data.label);
  }

  output.data[0].Append(Value::BOOLEAN(true));
  output.CheckCardinality(1);
  data.finished = true;
}

struct CreateAnnIndexData : public TableFunctionData {
  std::string table_name;
  std::string column_name;
  std::string index_type  = "ivf_flat";  ///< lowercased; only "ivf_flat" supported today
  std::string metric      = "l2";        ///< lowercased; one of l2 / cosine
  std::string schema_name = "main";
  int64_t n_lists         = 0;  ///< IVF-Flat list count; 0 = choose a default at build time
};

// Per-execution state
struct CreateAnnIndexGlobalState : public GlobalTableFunctionState {
  bool finished = false;
};

static unique_ptr<GlobalTableFunctionState> SiriusCreateAnnIndexInit(ClientContext& context,
                                                                     TableFunctionInitInput& input)
{
  return make_uniq<CreateAnnIndexGlobalState>();
}

static unique_ptr<FunctionData> SiriusCreateAnnIndexBind(ClientContext& context,
                                                         TableFunctionBindInput& input,
                                                         vector<LogicalType>& return_types,
                                                         vector<Identifier>& names)
{
  auto result = make_uniq<CreateAnnIndexData>();

  if (input.inputs.size() < 2 || input.inputs[0].IsNull() || input.inputs[1].IsNull()) {
    throw BinderException(
      "sirius_create_ann_index requires two non-NULL positional arguments: table and column");
  }
  result->table_name  = input.inputs[0].ToString();
  result->column_name = input.inputs[1].ToString();

  for (auto& kv : input.named_parameters) {
    auto const key = StringUtil::Lower(kv.first.GetIdentifierName());
    if (kv.second.IsNull()) {
      throw BinderException("sirius_create_ann_index: named parameter '" + kv.first +
                            "' cannot be NULL");
    }
    if (key == "metric") {
      result->metric = StringUtil::Lower(kv.second.ToString());
    } else if (key == "index_type") {
      result->index_type = StringUtil::Lower(kv.second.ToString());
    } else if (key == "n_lists") {
      result->n_lists = kv.second.GetValue<int64_t>();
    } else if (key == "schema_name") {
      result->schema_name = kv.second.ToString();
    }
  }

  if (result->index_type != "ivf_flat") {
    throw BinderException("sirius_create_ann_index: unsupported index_type '" + result->index_type +
                          "'; only 'ivf_flat' is supported");
  }
  if (result->metric != "l2" && result->metric != "cosine") {
    throw BinderException("sirius_create_ann_index: metric must be one of 'l2', 'cosine', got '" +
                          result->metric + "'");
  }
  if (result->n_lists < 0) {
    throw BinderException("sirius_create_ann_index: n_lists must be >= 0");
  }

  return_types.emplace_back(LogicalType::BOOLEAN);
  names.emplace_back("Success");
  return std::move(result);
}

// Map the (already-validated) index_type string to its cache index_kind.
static sirius::vss::index_kind ann_index_kind_from_type(const std::string& index_type)
{
  if (index_type == "ivf_flat") { return sirius::vss::index_kind::ivf_flat; }
  throw InvalidInputException("sirius_create_ann_index: unsupported index_type '" + index_type +
                              "'");
}

// Default IVF-Flat list count
static std::uint32_t default_ivf_n_lists(int64_t n_rows)
{
  auto const approx = static_cast<std::uint32_t>(std::sqrt(static_cast<double>(n_rows)));
  std::uint32_t n   = approx == 0 ? 1u : approx;
  return n > 1024u ? 1024u : n;
}

static void SiriusCreateAnnIndexFunction(ClientContext& context,
                                         TableFunctionInput& data_p,
                                         DataChunk& output)
{
  auto& data   = data_p.bind_data->CastNoConst<CreateAnnIndexData>();
  auto& gstate = data_p.global_state->Cast<CreateAnnIndexGlobalState>();
  if (gstate.finished) { return; }

  sirius::nvtx_scoped_range nvtx_range{"SiriusCreateAnnIndexFunction"};

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw InvalidInputException(
      "sirius_create_ann_index requires the Sirius context to be initialized");
  }

  // Required to hold the query-lifecycle slot for the whole build since the pinned entry is
  // non-owning. The slot also serializes the current-device-resource swap the build does.
  duckdb::SiriusContext::SlotGuard slot(
    *sirius_ctx, context, sirius::exec::query_admission::access::maintenance);

  // --- Resolve the vector column's fixed dimensionality from the catalog. ---
  auto const qname   = QualifiedName::Parse(data.table_name);
  auto const catalog = qname.Catalog();  // empty => search path
  auto const schema  = !qname.Schema().empty() ? qname.Schema() : Identifier(data.schema_name);
  auto const& table  = qname.Name();
  auto& entry_base =
    Catalog::GetEntry(context, CatalogType::TABLE_ENTRY, QualifiedName(catalog, schema, table));
  auto& entry             = entry_base.Cast<DuckTableEntry>();
  auto& entry_catalog     = entry.ParentCatalog().GetName().GetIdentifierName();
  auto& entry_schema      = entry.ParentSchema().name.GetIdentifierName();
  auto const& table_name  = entry.name.GetIdentifierName();
  auto const& columns     = entry.GetColumns();
  auto const schema_names = columns.GetColumnNames();
  auto const schema_types = columns.GetColumnTypes();

  std::size_t col_idx = schema_names.size();
  for (std::size_t i = 0; i < schema_names.size(); ++i) {
    if (schema_names[i] == data.column_name) {
      col_idx = i;
      break;
    }
  }
  if (col_idx == schema_names.size()) {
    throw InvalidInputException("sirius_create_ann_index: column '" + data.column_name +
                                "' not found in table '" + data.table_name + "'");
  }
  auto const& col_type = schema_types[col_idx];
  if (col_type.id() != LogicalTypeId::ARRAY ||
      ArrayType::GetChildType(col_type).id() != LogicalTypeId::FLOAT) {
    throw InvalidInputException("sirius_create_ann_index: column '" + data.column_name +
                                "' must be a FLOAT[N] array column");
  }
  auto const dim    = static_cast<int64_t>(ArrayType::GetSize(col_type));
  auto const metric = sirius::vss::ann_distance_type_from_metric(data.metric);

  // Get the vector column onto a single GPU as one contiguous column for one cuVS index
  auto& memory_manager = sirius_ctx->get_memory_manager();
  auto gpu_spaces      = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  if (gpu_spaces.empty()) {
    throw InvalidInputException("sirius_create_ann_index: no GPU memory space available");
  }
  auto* target_space   = const_cast<cucascade::memory::memory_space*>(gpu_spaces[0]);
  int const target_gpu = target_space->get_device_id();
  rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{target_gpu}};

  auto& scan_mgr = sirius_ctx->get_scan_manager();
  // OWNING: chunk_views below holds raw column views straight into pin's data for the whole
  // build, so pin_owner must outlive it — a concurrent unpin on another connection must not
  // invalidate the entry mid-build.
  std::shared_ptr<sirius::scan_manager::pinned_entry const> pin_owner =
    scan_mgr.find_pinned_entry_for_duckdb_table(
      entry_catalog,
      entry_schema,
      table_name,
      {entry.oid, entry.GetStorage().GetRowGroupCollection()});
  sirius::scan_manager::pinned_entry const* pin = pin_owner.get();
  if (pin == nullptr || pin->tier != cucascade::memory::Tier::GPU) {
    throw InvalidInputException("sirius_create_ann_index: table '" + data.table_name +
                                "' must be pinned on the GPU tier before building an index");
  }

  // Make sure the vector column is still pinned in case of a pin/unpin
  auto const& pinned_names = pin->cache_info.column_names();
  if (std::find(pinned_names.begin(), pinned_names.end(), data.column_name) == pinned_names.end()) {
    throw InvalidInputException("sirius_create_ann_index: vector column '" + data.column_name +
                                "' is not pinned on table '" + data.table_name + "';");
  }

  // Collect the vector column's batches as views:
  // a full coalesce of a large dataset overflows cudf's 2^31-element per-column limit
  // in the LIST child. The chunked builder feeds cuVS one chunk at a time via ivf_flat::extend.
  std::vector<cudf::column_view> chunk_views =
    sirius::vss::pinned_column_chunk_views(*pin, data.column_name, *target_space);

  int64_t n_rows = 0;
  for (auto const& v : chunk_views) {
    n_rows += static_cast<int64_t>(v.size());
  }
  if (n_rows <= 0) { throw InvalidInputException("sirius_create_ann_index: empty vector column"); }

  // Cap n_lists in 64-bit before narrowing to uint32
  int64_t n_lists64 =
    data.n_lists > 0 ? data.n_lists : static_cast<int64_t>(default_ivf_n_lists(n_rows));
  n_lists64          = std::min(n_lists64, n_rows);
  n_lists64          = std::min<int64_t>(n_lists64, std::numeric_limits<std::uint32_t>::max());
  auto const n_lists = static_cast<std::uint32_t>(n_lists64);

  // Reject when the largest batch is smaller than n_lists here so a bad n_lists never
  // removes the existing index.
  int64_t max_chunk_rows = 0;
  for (auto const& v : chunk_views) {
    max_chunk_rows = std::max(max_chunk_rows, static_cast<int64_t>(v.size()));
  }
  if (std::cmp_greater(n_lists, max_chunk_rows)) {
    throw InvalidInputException(
      "sirius_create_ann_index: n_lists=" + std::to_string(n_lists) +
      " exceeds the largest batch size (" + std::to_string(max_chunk_rows) +
      " rows) available to train IVF-Flat centroids; lower n_lists. The existing "
      "index for this column, if any, was left in place.");
  }

  // Index building footprint reservation
  std::size_t const footprint = sirius::vss::ivf_flat_reservation_bytes(n_rows, dim, n_lists);

  [[maybe_unused]] auto* pool =
    target_space->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  SIRIUS_LOG_DEBUG(
    "[ann_index] build begin, GPU:{} allocated={} bytes reserved={} bytes footprint={} bytes "
    "(rows={} dim={} n_lists={})",
    target_gpu,
    pool ? pool->get_total_allocated_bytes() : 0,
    pool ? pool->get_total_reserved_bytes() : 0,
    footprint,
    n_rows,
    dim,
    n_lists);

  auto& index_cache      = sirius_ctx->get_cuvs_index_cache();
  std::string index_name = sirius::vss::build_ann_index_cache_key(
    entry_catalog, entry_schema, table_name, data.column_name, data.metric);

  // Check if there's enough memory to build the index before releasing the current one
  auto reservation      = index_cache.reserve_index_memory(footprint, target_gpu);
  bool released_first   = false;
  bool removed_existing = false;
  // Destructive path: not enough memory to hold all indexes so release the current one first
  if (!reservation) {
    removed_existing = index_cache.erase_by_column(
                         entry_catalog, entry_schema, table_name, data.column_name, metric) > 0;
    released_first = true;
    reservation    = index_cache.reserve_index_memory(footprint, target_gpu);
    if (!reservation) {
      // Still not enough memory
      auto const avail = target_space->get_available_memory();
      std::string msg =
        "sirius_create_ann_index: not enough free GPU memory to build the index for '" +
        table_name + "." + data.column_name + "': need ~" + std::to_string(footprint >> 20) +
        " MiB, only ~" + std::to_string(avail >> 20) + " MiB free on GPU " +
        std::to_string(target_gpu) + ".";
      if (removed_existing) {
        msg += " The previous index for this column and metric was removed to make room.";
      }
      // Look for indexes on this same column under other metrics to inform users
      auto const others =
        index_cache.indexes_on_column(entry_catalog, entry_schema, table_name, data.column_name);
      if (!others.empty()) {
        std::size_t held_bytes = 0;
        std::string listed;
        for (auto const& o : others) {
          held_bytes += o.resident_bytes;
          if (!listed.empty()) { listed += ", "; }
          listed += std::string(sirius::vss::ann_metric_name(o.metric)) + " (~" +
                    std::to_string(o.resident_bytes >> 20) + " MiB)";
        }
        msg += " Other indexes on this column are still holding ~" +
               std::to_string(held_bytes >> 20) + " MiB of GPU memory [" + listed +
               "]; drop one with sirius_drop_ann_index('" + data.table_name + "', '" +
               data.column_name + "', metric => ...) to free it.";
      }
      throw InvalidInputException(msg);
    }
  }

  // Bind the reservation to the build stream for the build only. The reservation
  // is released after the build, so the index is just ordinary allocated GPU memory.
  rmm::cuda_stream build_stream;
  auto* allocator = reservation->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  if (allocator == nullptr ||
      !allocator->attach_reservation_to_tracker(build_stream, std::move(reservation))) {
    throw InvalidInputException(
      "sirius_create_ann_index: failed to bind the index build to its GPU reservation");
  }
  // Release the reservation whether the build succeeds or throws. On release the
  // arena hands back its unused slack and keeps the resident index accounted.
  absl::Cleanup reset_reservation = [allocator, &build_stream] {
    allocator->reset_stream_reservation(build_stream);
  };

  // Build IVF-Flat on the build stream
  std::unique_ptr<sirius::vss::any_cuvs_index> handle;
  try {
    handle = sirius::vss::build_ivf_flat_index_from_batches(
      chunk_views, dim, n_lists, metric, target_space->get_default_allocator(), build_stream);
  } catch (std::exception const& e) {
    if (removed_existing) {
      throw InvalidInputException(
        std::string("sirius_create_ann_index: failed to build the index for '") + table_name + "." +
        data.column_name +
        "' after the previous index was removed to make room, so this column and metric now has "
        "no index. Underlying error: " +
        e.what());
    }
    throw;
  }

  sirius::vss::index_metadata meta;
  meta.kind           = ann_index_kind_from_type(data.index_type);
  meta.catalog_name   = entry_catalog;
  meta.schema_name    = entry_schema;
  meta.table_name     = table_name;
  meta.table_identity = {entry.oid, entry.GetStorage().GetRowGroupCollection()};
  meta.pin_snapshot   = pin->snapshot_identity;
  meta.column_name    = data.column_name;
  meta.dim            = dim;
  meta.num_rows       = n_rows;
  meta.n_lists        = static_cast<int64_t>(n_lists);
  meta.metric         = metric;
  // Resident index footprint, read while the reservation still tracks the arena.
  meta.resident_bytes = allocator->get_allocated_bytes(build_stream);
  [[maybe_unused]] std::size_t const build_peak_bytes =
    allocator->get_peak_allocated_bytes(build_stream);

  // Release the reservation before the build stream moves into the cache.
  std::move(reset_reservation).Invoke();

  SIRIUS_LOG_DEBUG(
    "[ann_index] build end, GPU:{} allocated={} bytes reserved={} bytes index_footprint={} bytes "
    "build_peak={} bytes",
    target_gpu,
    allocator->get_total_allocated_bytes(),
    allocator->get_total_reserved_bytes(),
    meta.resident_bytes,
    build_peak_bytes);

  // Non-destructive path: remove the old one now that the new one is built
  if (!released_first) {
    index_cache.erase_by_column(entry_catalog, entry_schema, table_name, data.column_name, metric);
  }
  index_cache.insert(
    std::move(index_name), std::move(meta), std::move(handle), std::move(build_stream));

  output.data[0].Append(Value::BOOLEAN(true));
  output.CheckCardinality(1);
  gstate.finished = true;
}

struct DropAnnIndexData : public TableFunctionData {
  std::string table_name;
  std::string column_name;
  std::string schema_name = "main";
  std::string metric;       ///< lowercased l2 / cosine; only read when has_metric
  bool has_metric = false;  ///< true if a metric was given (drop just that one)
};

// Per-execution state
struct DropAnnIndexGlobalState : public GlobalTableFunctionState {
  bool finished = false;
};

static unique_ptr<GlobalTableFunctionState> SiriusDropAnnIndexInit(ClientContext& context,
                                                                   TableFunctionInitInput& input)
{
  return make_uniq<DropAnnIndexGlobalState>();
}

static unique_ptr<FunctionData> SiriusDropAnnIndexBind(ClientContext& context,
                                                       TableFunctionBindInput& input,
                                                       vector<LogicalType>& return_types,
                                                       vector<Identifier>& names)
{
  auto result = make_uniq<DropAnnIndexData>();

  if (input.inputs.size() < 2 || input.inputs[0].IsNull() || input.inputs[1].IsNull()) {
    throw BinderException(
      "sirius_drop_ann_index requires two non-NULL positional arguments: table and column");
  }
  result->table_name  = input.inputs[0].ToString();
  result->column_name = input.inputs[1].ToString();

  for (auto& kv : input.named_parameters) {
    auto const key = StringUtil::Lower(kv.first.GetIdentifierName());
    if (kv.second.IsNull()) {
      throw BinderException("sirius_drop_ann_index: named parameter '" + kv.first +
                            "' cannot be NULL");
    }
    if (key == "metric") {
      result->has_metric = true;
      result->metric     = StringUtil::Lower(kv.second.ToString());
    } else if (key == "schema_name") {
      result->schema_name = kv.second.ToString();
    }
  }

  // A given metric drops just that index; omitting it drops every metric on the column.
  if (result->has_metric && result->metric != "l2" && result->metric != "cosine") {
    throw BinderException("sirius_drop_ann_index: metric must be one of 'l2', 'cosine', got '" +
                          result->metric + "'");
  }

  return_types.emplace_back(LogicalType::BOOLEAN);
  names.emplace_back("Dropped");
  return std::move(result);
}

static void SiriusDropAnnIndexFunction(ClientContext& context,
                                       TableFunctionInput& data_p,
                                       DataChunk& output)
{
  auto& data   = data_p.bind_data->CastNoConst<DropAnnIndexData>();
  auto& gstate = data_p.global_state->Cast<DropAnnIndexGlobalState>();
  if (gstate.finished) { return; }

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw InvalidInputException(
      "sirius_drop_ann_index requires the Sirius context to be initialized");
  }

  // Hold the query-lifecycle slot while the registry is read and mutated
  duckdb::SiriusContext::SlotGuard slot(
    *sirius_ctx, context, sirius::exec::query_admission::access::maintenance);

  auto const qname   = QualifiedName::Parse(data.table_name);
  auto const catalog = qname.Catalog();  // empty => search path
  auto const schema  = !qname.Schema().empty() ? qname.Schema() : Identifier(data.schema_name);
  auto const& table  = qname.Name();
  auto& entry_base =
    Catalog::GetEntry(context, CatalogType::TABLE_ENTRY, QualifiedName(catalog, schema, table));
  auto& entry         = entry_base.Cast<DuckTableEntry>();
  auto& entry_catalog = entry.ParentCatalog().GetName().GetIdentifierName();
  auto& entry_schema  = entry.ParentSchema().name.GetIdentifierName();

  std::optional<cuvs::distance::DistanceType> metric;
  if (data.has_metric) { metric = sirius::vss::ann_distance_type_from_metric(data.metric); }

  auto& index_cache         = sirius_ctx->get_cuvs_index_cache();
  std::size_t const removed = index_cache.erase_by_column(
    entry_catalog, entry_schema, entry.name.GetIdentifierName(), data.column_name, metric);

  output.data[0].Append(Value::BOOLEAN(removed > 0));
  output.CheckCardinality(1);
  gstate.finished = true;
}

struct SiriusVectorSearchBindData : public TableFunctionData {
  sirius::vss::vector_search_request req;
  // Output column types + trailing distance, for the host_table_chunk_reader.
  duckdb::vector<sirius::logical_type> reader_types;
};

struct SiriusVectorSearchGlobalState : public GlobalTableFunctionState {
  std::unique_ptr<cucascade::host_data_representation> host_repr;
  std::unique_ptr<sirius::op::result::host_table_chunk_reader> reader;
};

// Pull the float components out of the query argument, accepting either a
// FLOAT[] ARRAY (e.g. [1,2,3]::FLOAT[3]) or a LIST of numbers.
static std::vector<float> vector_search_query_floats(const Value& query)
{
  auto const id                         = query.type().id();
  const duckdb::vector<Value>* children = nullptr;
  if (id == LogicalTypeId::ARRAY) {
    children = &ArrayValue::GetChildren(query);
  } else if (id == LogicalTypeId::LIST) {
    children = &ListValue::GetChildren(query);
  } else {
    throw BinderException(
      "sirius_knn_search: query (3rd argument) must be a FLOAT array, e.g. [..]::FLOAT[N]");
  }
  std::vector<float> out;
  out.reserve(children->size());
  for (auto const& child : *children) {
    if (child.IsNull()) {
      throw BinderException("sirius_knn_search: query vector must not contain NULLs");
    }
    out.push_back(child.GetValue<float>());
  }
  return out;
}

static unique_ptr<FunctionData> SiriusVectorSearchBind(ClientContext& context,
                                                       TableFunctionBindInput& input,
                                                       vector<LogicalType>& return_types,
                                                       vector<Identifier>& names)
{
  auto result = make_uniq<SiriusVectorSearchBindData>();
  auto& req   = result->req;

  // Required params
  if (input.inputs.size() < 3 || input.inputs[0].IsNull() || input.inputs[1].IsNull() ||
      input.inputs[2].IsNull()) {
    throw BinderException(
      "sirius_knn_search requires three non-NULL positional arguments: table, column, query");
  }
  req.table_name  = input.inputs[0].ToString();
  req.column_name = input.inputs[1].ToString();
  req.query       = vector_search_query_floats(input.inputs[2]);

  // Optional params' default values
  req.metric                    = "l2";
  req.k                         = 10;
  req.use_index                 = true;
  req.n_probes                  = 0;
  req.index_type                = "ivf_flat";
  std::string schema_name       = "main";
  bool output_columns_specified = false;
  for (auto& kv : input.named_parameters) {
    auto const key = StringUtil::Lower(kv.first.GetIdentifierName());
    if (kv.second.IsNull()) {
      throw BinderException("sirius_knn_search: named parameter '" + kv.first + "' cannot be NULL");
    }
    if (key == "k") {
      req.k = kv.second.GetValue<int64_t>();
    } else if (key == "metric") {
      req.metric = StringUtil::Lower(kv.second.ToString());
    } else if (key == "use_index") {
      req.use_index = kv.second.GetValue<bool>();
    } else if (key == "n_probes") {
      req.n_probes = kv.second.GetValue<int64_t>();
    } else if (key == "index_type") {
      req.index_type = StringUtil::Lower(kv.second.ToString());
    } else if (key == "schema_name") {
      schema_name = kv.second.ToString();
    } else if (key == "output_columns") {
      output_columns_specified = true;
      for (auto const& c : ListValue::GetChildren(kv.second)) {
        req.output_columns.push_back(c.ToString());
      }
    }
  }
  if (req.k <= 0) { throw BinderException("sirius_knn_search: k must be >= 1"); }
  if (req.n_probes < 0) { throw BinderException("sirius_knn_search: n_probes must be >= 0"); }
  if (req.metric != "l2" && req.metric != "cosine") {
    throw BinderException("sirius_knn_search: metric must be one of 'l2', 'cosine', got '" +
                          req.metric + "'");
  }
  if (req.index_type != "ivf_flat") {
    throw BinderException("sirius_knn_search: unsupported index_type '" + req.index_type + "'");
  }
  // NOTE: cuVS has a bug on approximate search over an IVF-Flat index with metric=cosine and
  // k>256. Remove this guard once it's fixed.
  if (req.use_index && req.index_type == "ivf_flat" && req.metric == "cosine" && req.k > 256) {
    throw BinderException(
      "sirius_knn_search: cosine ANN search with k > 256 is not supported; "
      "pass use_index => false to run exact, or chose a lower k (k <= 256).");
  }
  // An explicitly-passed empty list is a user error.
  if (output_columns_specified && req.output_columns.empty()) {
    throw BinderException(
      "sirius_knn_search: output_columns cannot be empty; omit it to default to the pinned "
      "columns");
  }

  // Resolve the vector column's dimensionality and each output column's type
  // from the catalog so the return schema and the host reader agree.
  auto const qname   = QualifiedName::Parse(req.table_name);
  auto const catalog = qname.Catalog();
  auto const schema  = !qname.Schema().empty() ? qname.Schema() : Identifier(schema_name);
  auto& entry_base   = Catalog::GetEntry(
    context, CatalogType::TABLE_ENTRY, QualifiedName(catalog, schema, qname.Name()));
  auto& entry = entry_base.Cast<DuckTableEntry>();
  req.catalog = entry.ParentCatalog().GetName().GetIdentifierName();
  req.schema  = entry.ParentSchema().name.GetIdentifierName();
  req.table_name =
    entry.name.GetIdentifierName();  // catalog-resolved name (matches query-side derivation)
  req.table_identity      = {entry.oid, entry.GetStorage().GetRowGroupCollection()};
  auto const& columns     = entry.GetColumns();
  auto const schema_names = columns.GetColumnNames();
  auto const schema_types = columns.GetColumnTypes();

  // The search gathers output columns from the pin.
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw InvalidInputException("sirius_knn_search requires the Sirius context to be initialized");
  }
  // The slot serializes the current-device-resource swap the build does. pin_owner keeps the
  // entry itself alive across the build regardless — a concurrent unpin on another connection
  // must not invalidate it mid-search.
  duckdb::SiriusContext::SlotGuard slot(
    *sirius_ctx, context, sirius::exec::query_admission::access::maintenance);
  auto pin_owner = sirius_ctx->get_scan_manager().find_pinned_entry_for_duckdb_table(
    req.catalog, req.schema, req.table_name, req.table_identity);
  const auto* pin = pin_owner.get();
  if (pin == nullptr) {
    throw BinderException("sirius_knn_search: table '" + req.table_name +
                          "' must be pinned before it can be searched");
  }
  auto const& pinned_names = pin->cache_info.column_names();
  auto is_pinned           = [&](const std::string& col) {
    return std::find(pinned_names.begin(), pinned_names.end(), col) != pinned_names.end();
  };

  // Make sure the vector column is still pinned in case of a pin/unpin
  if (!is_pinned(req.column_name)) {
    throw BinderException("sirius_knn_search: vector column '" + req.column_name +
                          "' is not pinned on table '" + req.table_name + "';");
  }

  if (req.output_columns.empty()) {
    // Default to the columns that are pinned and in catalog schema order.
    for (auto const& name : schema_names) {
      if (is_pinned(name)) { req.output_columns.push_back(name); }
    }
  } else {
    // Explicitly-pass: every column must exist and be pinned.
    for (auto const& col : req.output_columns) {
      bool const in_catalog =
        std::find(schema_names.begin(), schema_names.end(), col) != schema_names.end();
      if (!in_catalog) {
        throw BinderException("sirius_knn_search: column '" + col + "' not found in table '" +
                              req.table_name + "'");
      }
      if (!is_pinned(col)) {
        throw BinderException("sirius_knn_search: output column '" + col +
                              "' is not pinned on table '" + req.table_name +
                              "'; pin it (pin_table cols => [...]) or omit output_columns");
      }
    }
  }

  auto type_of = [&](const std::string& col) -> const LogicalType& {
    for (std::size_t i = 0; i < schema_names.size(); ++i) {
      if (schema_names[i] == col) { return schema_types[i]; }
    }
    throw BinderException("sirius_knn_search: column '" + col + "' not found in table '" +
                          req.table_name + "'");
  };

  auto const& vec_type = type_of(req.column_name);
  if (vec_type.id() != LogicalTypeId::ARRAY ||
      ArrayType::GetChildType(vec_type).id() != LogicalTypeId::FLOAT) {
    throw BinderException("sirius_knn_search: column '" + req.column_name +
                          "' must be a FLOAT[N] array column");
  }
  req.dim = static_cast<int64_t>(ArrayType::GetSize(vec_type));
  if (static_cast<int64_t>(req.query.size()) != req.dim) {
    throw BinderException("sirius_knn_search: query has " + std::to_string(req.query.size()) +
                          " elements but column '" + req.column_name + "' is FLOAT[" +
                          std::to_string(req.dim) + "]");
  }

  for (auto const& col : req.output_columns) {
    auto const& col_type = type_of(col);
    return_types.push_back(col_type);
    names.emplace_back(col);
    req.output_column_types.push_back(sirius::from_duckdb(col_type));
  }
  return_types.push_back(LogicalType::FLOAT);
  names.push_back("distance");

  result->reader_types = sirius::from_duckdb_vec(return_types);
  return std::move(result);
}

static unique_ptr<GlobalTableFunctionState> SiriusVectorSearchInit(ClientContext& context,
                                                                   TableFunctionInitInput& input)
{
  sirius::nvtx_scoped_range nvtx_range{"SiriusVectorSearchInit"};
  auto& bind_data = input.bind_data->Cast<SiriusVectorSearchBindData>();

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw InvalidInputException("sirius_knn_search requires the Sirius context to be initialized");
  }

  // Required to hold the query-lifecycle slot for the whole build since the pinned entry is
  // non-owning. The slot also serializes the current-device-resource swap the build does.
  duckdb::SiriusContext::SlotGuard slot(
    *sirius_ctx, context, sirius::exec::query_admission::access::maintenance);

  // A prepared table function can retain its bind data across DDL: the table
  // name is a string argument, not a bound table scan dependency. Compare with
  // the catalog visible to this execution before looking up either cache.
  // Do not just refresh req's identity: its output types and vector dimension
  // were also fixed at bind time and may no longer describe the current table.
  auto const& req = bind_data.req;
  auto& entry     = Catalog::GetEntry<TableCatalogEntry>(
    context,
    QualifiedName(Identifier(req.catalog), Identifier(req.schema), Identifier(req.table_name)));
  if (!entry.IsDuckTable() ||
      !req.table_identity.matches({entry.oid, entry.GetStorage().GetRowGroupCollection()})) {
    throw InvalidInputException(
      "sirius_knn_search: table '" + req.table_name +
      "' changed since the query was bound; re-pin the table and prepare the query again");
  }

  auto state       = make_uniq<SiriusVectorSearchGlobalState>();
  state->host_repr = sirius::vss::run_vector_search(*sirius_ctx, bind_data.req);
  state->reader    = std::make_unique<sirius::op::result::host_table_chunk_reader>(
    context, *state->host_repr, bind_data.reader_types);
  return std::move(state);
}

static void SiriusVectorSearchFunction(ClientContext& context,
                                       TableFunctionInput& data_p,
                                       DataChunk& output)
{
  auto& state = data_p.global_state->Cast<SiriusVectorSearchGlobalState>();
  state.reader->get_next_chunk(output);
}

// sirius_set_session_label('<label>'): sticky per-connection telemetry query
// group; '' reverts to the default session group.
static unique_ptr<FunctionData> SiriusSetSessionLabelBind(ClientContext& context,
                                                          TableFunctionBindInput& input,
                                                          vector<LogicalType>& return_types,
                                                          vector<Identifier>& names)
{
  if (input.inputs.empty() || input.inputs[0].IsNull()) {
    throw BinderException("sirius_set_session_label requires a non-NULL VARCHAR argument");
  }
  auto result   = make_uniq<SiriusSetQueryLabelData>();
  result->label = input.inputs[0].ToString();
  return_types.push_back(LogicalType::BOOLEAN);
  names.push_back("ok");
  return std::move(result);
}

static void SiriusSetSessionLabelFunction(ClientContext& context,
                                          TableFunctionInput& data_p,
                                          DataChunk& output)
{
  auto& data = data_p.bind_data->CastNoConst<SiriusSetQueryLabelData>();
  if (data.finished) { return; }

  if (auto conn_state = get_sirius_connection_state(context)) {
    conn_state->set_session_label(data.label);
  }

  output.data[0].Append(Value::BOOLEAN(true));
  output.CheckCardinality(1);
  data.finished = true;
}

void SiriusRegistration::RegisterGPUFunctions(DatabaseInstance& instance)
{
  // A fragment plan reads each of its input streams through sirius_stream_source(id). Register
  // it wherever Sirius is loaded, not just on the FFI's embedded DuckDB, so a fragment plan binds
  // on the transparent path too.
  sirius::exec::register_stream_source_function(instance);
  sirius::planner::register_lake_scan_function(instance);
  // sirius_generate(...): synthetic data produced on the GPU by the GENERATOR source.
  sirius::op::scan::generator::register_generate_function(instance);
  // COPY ... (FORMAT sirius_discard): runs a query and drops its rows.
  sirius::op::register_discard_copy_function(instance);

  auto transaction = CatalogTransaction::GetSystemTransaction(instance);
  auto& catalog    = Catalog::GetSystemCatalog(instance);

  TableFunction gpu_execution("gpu_execution",
                              {LogicalType::VARCHAR},
                              GPUExecutionFunction,
                              SiriusRegistration::GPUExecutionBind,
                              SiriusRegistration::GPUExecutionInitGlobal);
  gpu_execution.GetSignature().WithTypedKwargs("options", [](TypedKwargs& options) {
    options.Add(ENABLE_OPTIMIZER_PARAM_KEY, LogicalType::BOOLEAN);
    options.Add(QUERY_LABEL_PARAM_KEY, LogicalType::VARCHAR);
  });
  CreateTableFunctionInfo gpu_execution_info(gpu_execution);
  catalog.CreateTableFunction(transaction, gpu_execution_info);

  // Sirius-owned S3 parquet entry point. gpu_execution rewrites
  // read_parquet('s3://...') to this table function so the bind runs through
  // Sirius's footer-only S3 path instead of DuckDB's native read_parquet.
  // Registered so the rewrite's output binds, but INTERNAL — not a public
  // surface: users query S3 Parquet with read_parquet('s3://...'), not this.
  auto sirius_read_parquet = GetSiriusReadParquetFunction();
  CreateTableFunctionInfo sirius_read_parquet_info(sirius_read_parquet);
  catalog.CreateTableFunction(transaction, sirius_read_parquet_info);

  TableFunction analyze_parquet("sirius_analyze_parquet",
                                {LogicalType::VARCHAR},
                                SiriusAnalyzeParquetFunction,
                                SiriusAnalyzeParquetBind,
                                SiriusAnalyzeParquetInit);
  CreateTableFunctionInfo analyze_parquet_info(analyze_parquet);
  catalog.CreateTableFunction(transaction, analyze_parquet_info);

  TableFunction set_query_label("sirius_set_query_label",
                                {LogicalType::VARCHAR},
                                SiriusSetQueryLabelFunction,
                                SiriusSetQueryLabelBind);
  CreateTableFunctionInfo set_query_label_info(set_query_label);
  catalog.CreateTableFunction(transaction, set_query_label_info);

  TableFunction set_session_label("sirius_set_session_label",
                                  {LogicalType::VARCHAR},
                                  SiriusSetSessionLabelFunction,
                                  SiriusSetSessionLabelBind);
  CreateTableFunctionInfo set_session_label_info(set_session_label);
  catalog.CreateTableFunction(transaction, set_session_label_info);

  // Lets a distributed gateway restart this worker to join a new set of peers.
  if (distributed_options_enabled()) {
    sirius::exchange::register_worker_control_functions(instance);
  }

  sirius_duckdb::register_profiler_functions(catalog, transaction);

  // pin_table takes either a positional path (parquet) or no positional (duckdb,
  // where 'name' is the catalog table reference) — register both arities as a set.
  TableFunctionSet pin_table_set("pin_table");
  auto add_pin_table_overload = [&](vector<LogicalType> positional_args) {
    TableFunction pin_table(
      "pin_table", std::move(positional_args), PinTableFunction, PinTableBind);
    pin_table.GetSignature().WithTypedKwargs("options", [](TypedKwargs& options) {
      options.Add("tier", LogicalType::VARCHAR);
      options.Add("name", LogicalType::VARCHAR);
      options.Add("cols", LogicalType::LIST(LogicalType::VARCHAR));
      options.Add("unique_cols", LogicalType::LIST(LogicalType::VARCHAR));
      options.Add("compression", LogicalType::BOOLEAN);
      options.Add("format", LogicalType::VARCHAR);
      options.Add("schema_name", LogicalType::VARCHAR);
    });
    pin_table_set.AddFunction(std::move(pin_table));
  };
  add_pin_table_overload({LogicalType::VARCHAR});
  add_pin_table_overload({});
  CreateTableFunctionInfo pin_table_info(pin_table_set);
  catalog.CreateTableFunction(transaction, pin_table_info);

  TableFunction unpin_table(
    "unpin_table", {LogicalType::VARCHAR}, UnpinTableFunction, UnpinTableBind);
  CreateTableFunctionInfo unpin_table_info(unpin_table);
  catalog.CreateTableFunction(transaction, unpin_table_info);

  // sirius_create_ann_index(table, column, metric=>, index_type=>, n_lists=>, schema_name=>)
  TableFunction create_ann_index("sirius_create_ann_index",
                                 {LogicalType::VARCHAR, LogicalType::VARCHAR},
                                 SiriusCreateAnnIndexFunction,
                                 SiriusCreateAnnIndexBind,
                                 SiriusCreateAnnIndexInit);
  create_ann_index.GetSignature().WithTypedKwargs("options", [](TypedKwargs& options) {
    options.Add("metric", LogicalType::VARCHAR);
    options.Add("index_type", LogicalType::VARCHAR);
    options.Add("n_lists", LogicalType::BIGINT);
    options.Add("schema_name", LogicalType::VARCHAR);
  });
  CreateTableFunctionInfo create_ann_index_info(create_ann_index);
  catalog.CreateTableFunction(transaction, create_ann_index_info);

  // sirius_drop_ann_index(table, column, metric =>, schema_name =>)
  TableFunction drop_ann_index("sirius_drop_ann_index",
                               {LogicalType::VARCHAR, LogicalType::VARCHAR},
                               SiriusDropAnnIndexFunction,
                               SiriusDropAnnIndexBind,
                               SiriusDropAnnIndexInit);
  drop_ann_index.GetSignature().WithTypedKwargs("options", [](TypedKwargs& options) {
    options.Add("metric", LogicalType::VARCHAR);
    options.Add("schema_name", LogicalType::VARCHAR);
  });
  CreateTableFunctionInfo drop_ann_index_info(drop_ann_index);
  catalog.CreateTableFunction(transaction, drop_ann_index_info);

  // sirius_knn_search(table, column, query, k =>, output_columns =>, metric =>,
  // use_index =>, n_probes =>, index_type =>, schema_name =>)
  TableFunction vector_search("sirius_knn_search",
                              {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::ANY},
                              SiriusVectorSearchFunction,
                              SiriusVectorSearchBind,
                              SiriusVectorSearchInit);
  vector_search.GetSignature().WithTypedKwargs("options", [](TypedKwargs& options) {
    options.Add("k", LogicalType::BIGINT);
    options.Add("output_columns", LogicalType::LIST(LogicalType::VARCHAR));
    options.Add("metric", LogicalType::VARCHAR);
    options.Add("use_index", LogicalType::BOOLEAN);
    options.Add("n_probes", LogicalType::BIGINT);
    options.Add("index_type", LogicalType::VARCHAR);
    options.Add("schema_name", LogicalType::VARCHAR);
  });
  CreateTableFunctionInfo vector_search_info(vector_search);
  catalog.CreateTableFunction(transaction, vector_search_info);

  // Drop and rebuild the prefetching caches — a benchmark that wants each
  // iteration to pay its own IO has no other way to get a cold cache.
  TableFunction reset_sirius_cache(
    "reset_sirius_cache", {}, ResetSiriusCacheFunction, ResetSiriusCacheBind);
  CreateTableFunctionInfo reset_sirius_cache_info(reset_sirius_cache);
  catalog.CreateTableFunction(transaction, reset_sirius_cache_info);
}

// Process-global Config writes are refused once the Sirius runtime is
// latched unavailable (stable, session-preserving error). Connection-local
// settings (gpu_execution, enable_duckdb_fallback, fuse_merge_pipelines,
// like_swar_fastpath) and operator_params setters are not gated here; the latter
// use connection-local operator parameters instead.
static void throw_if_sirius_runtime_unavailable(ClientContext& context)
{
  if (auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
      sirius_ctx &&
      sirius_ctx->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE) {
    sirius_ctx->throw_runtime_unavailable();
  }
}

static void ApplyExpressionEvaluatorStrategy(ClientContext& context,
                                             SetScope scope,
                                             const std::string& value)
{
  sirius::expression_evaluator_strategy parsed;
  if (!sirius::string_to_strategy(value, parsed)) {
    throw InvalidInputException(
      "Invalid expression_evaluator_strategy '%s'. Valid values: materialize, ast_interpret, "
      "ast_jit, nvrtc_jit",
      value);
  }
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("expression_evaluator_strategy is a session setting");
  duckdb::session_operator_params(context).expression_strategy = parsed;
  SIRIUS_LOG_DEBUG("Updated session expression_evaluator_strategy to {}",
                   sirius::strategy_to_string(parsed));
}

static void SetExpressionEvaluatorStrategy(ClientContext& context, SetScope scope, Value& parameter)
{
  // The connection owns this policy; execution takes an immutable snapshot.
  ApplyExpressionEvaluatorStrategy(context, scope, StringValue::Get(parameter));
}

static void SetEnableDuckdbFallback(ClientContext& /*context*/,
                                    SetScope /*scope*/,
                                    Value& /*parameter*/)
{
  // No process-global mirror is kept.  DuckDB stores the value per-context and it
  // is read via duckdb_fallback_enabled() -> ClientContext::TryGetCurrentSetting,
  // so `SET enable_duckdb_fallback = ...` on one connection stays scoped to that
  // connection instead of leaking to every other connection (and, across the test
  // binary, to later test cases that create their own database).
}

static void SetEnableRegexJitImpl(ClientContext& context, SetScope scope, Value& parameter)
{
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("enable_regex_jit_impl is a session setting");
  duckdb::session_operator_params(context).enable_regex_jit = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated session enable_regex_jit_impl to {}", BooleanValue::Get(parameter));
}

static void SetNvrtcJitFuseMultiplyAdd(ClientContext& context, SetScope scope, Value& parameter)
{
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("nvrtc_jit_fuse_multiply_add is a session setting");
  duckdb::session_operator_params(context).nvrtc_jit_fuse_multiply_add =
    BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated session nvrtc_jit_fuse_multiply_add to {}",
                   BooleanValue::Get(parameter));
}

static void SetEnableLikeSwarFastpath(ClientContext& /*context*/,
                                      SetScope /*scope*/,
                                      Value& /*parameter*/)
{
  // DuckDB stores this setting in the client context.
}

static void SetFuseMergePipelines(ClientContext& /*context*/,
                                  SetScope /*scope*/,
                                  Value& /*parameter*/)
{
  // DuckDB stores this setting in the client context.
}

static sirius::operator_params* get_operator_params(ClientContext& context, SetScope scope)
{
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("Sirius query options are session settings");
  // Session state is created on demand; this returns a non-null pointer or throws.
  return &duckdb::session_operator_params(context);
}

static void SetDefaultScanTaskBatchSize(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const bytes = UBigIntValue::Get(parameter);
  if (bytes == 0) { throw InvalidInputException("scan_task_batch_size must be greater than zero"); }
  auto* params                 = get_operator_params(context, scope);
  params->scan_task_batch_size = bytes;
  SIRIUS_LOG_DEBUG("Updated config SCAN_TASK_BATCH_SIZE to {}", params->scan_task_batch_size);
}

static void SetMaxSortPartitionBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                     = get_operator_params(context, scope);
  params->max_sort_partition_bytes = UBigIntValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config max_sort_partition_bytes to {}",
                   params->max_sort_partition_bytes);
}

static void SetMaxSortPartitionMemoryFraction(ClientContext& context,
                                              SetScope scope,
                                              Value& parameter)
{
  auto* params          = get_operator_params(context, scope);
  const double fraction = parameter.GetValue<double>();
  if (fraction < 0.0 || fraction > 1.0) {
    throw InvalidInputException(
      "max_sort_partition_memory_fraction must be between 0.0 and 1.0, got %f", fraction);
  }
  params->max_sort_partition_memory_fraction = fraction;
  SIRIUS_LOG_DEBUG("Updated config MAX_SORT_PARTITION_MEMORY_FRACTION to {}",
                   params->max_sort_partition_memory_fraction);
}

static void SetSortMergeMode(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const value  = StringValue::Get(parameter);
  auto const parsed = sirius::parse_sort_merge_mode(value);
  if (!parsed) {
    throw InvalidInputException(
      "Invalid sort_merge_mode '%s'. Valid values: auto, windowed, one_shot", value);
  }
  auto* params                    = get_operator_params(context, scope);
  params->sort_merge_mode_setting = *parsed;
  SIRIUS_LOG_DEBUG("Updated config sort_merge_mode to {}", sirius::to_string(*parsed));
}

static void SetSortMergeWindowRows(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const rows = UBigIntValue::Get(parameter);
  if (rows != 0 && rows < sirius::config::MIN_SORT_MERGE_WINDOW_ROWS) {
    throw InvalidInputException("sort_merge_window_rows must be 0 (derive) or at least %s, got %s",
                                std::to_string(sirius::config::MIN_SORT_MERGE_WINDOW_ROWS),
                                std::to_string(rows));
  }
  auto* params                   = get_operator_params(context, scope);
  params->sort_merge_window_rows = rows;
  SIRIUS_LOG_DEBUG("Updated config sort_merge_window_rows to {}", params->sort_merge_window_rows);
}

static void SetSortMergeOutputBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const bytes = UBigIntValue::Get(parameter);
  if (bytes != 0 && bytes < sirius::config::MIN_SORT_MERGE_OUTPUT_BYTES) {
    throw InvalidInputException(
      "sort_merge_output_bytes must be 0 (derive) or at least 1 MiB (1048576), got %s",
      std::to_string(bytes));
  }
  auto* params                    = get_operator_params(context, scope);
  params->sort_merge_output_bytes = bytes;
  SIRIUS_LOG_DEBUG("Updated config sort_merge_output_bytes to {}", params->sort_merge_output_bytes);
}

static void SetSortMergeOneShotMaxFraction(ClientContext& context, SetScope scope, Value& parameter)
{
  const double fraction = parameter.GetValue<double>();
  // Written so that NaN is rejected too.
  if (!(fraction >= 0.0 && fraction <= 1.0)) {
    throw InvalidInputException(
      "sort_merge_one_shot_max_fraction must be 0 (derive) or in (0, 1], got %f", fraction);
  }
  auto* params                             = get_operator_params(context, scope);
  params->sort_merge_one_shot_max_fraction = fraction;
  SIRIUS_LOG_DEBUG("Updated config sort_merge_one_shot_max_fraction to {}",
                   params->sort_merge_one_shot_max_fraction);
}

static void SetSortMergeMaxFanIn(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const fan_in = UBigIntValue::Get(parameter);
  if (fan_in < 2) {
    throw InvalidInputException("sort_merge_max_fan_in must be at least 2, got %s",
                                std::to_string(fan_in));
  }
  auto* params                  = get_operator_params(context, scope);
  params->sort_merge_max_fan_in = fan_in;
  SIRIUS_LOG_DEBUG("Updated config sort_merge_max_fan_in to {}", params->sort_merge_max_fan_in);
}

static void SetSortMergeDisabledRules(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const rules = UBigIntValue::Get(parameter);
  if ((rules & ~sirius::config::sort_merge_rule::ALL) != 0) {
    throw InvalidInputException(
      "sort_merge_disabled_rules has an unknown rule bit: got %s, the valid bits are %s",
      std::to_string(rules),
      std::to_string(sirius::config::sort_merge_rule::ALL));
  }
  auto* params                      = get_operator_params(context, scope);
  params->sort_merge_disabled_rules = rules;
  SIRIUS_LOG_DEBUG("Updated config sort_merge_disabled_rules to {}",
                   params->sort_merge_disabled_rules);
}

static void SetSortKeyEncoding(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params              = get_operator_params(context, scope);
  params->sort_key_encoding = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config sort_key_encoding to {}", params->sort_key_encoding);
}

static void SetSortCoalesceRuns(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params               = get_operator_params(context, scope);
  params->sort_coalesce_runs = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config sort_coalesce_runs to {}", params->sort_coalesce_runs);
}

static void SetSortCoalesceMemoryFraction(ClientContext& context, SetScope scope, Value& parameter)
{
  const double fraction = parameter.GetValue<double>();
  // Written so that NaN is rejected too.
  if (!(fraction > 0.0 && fraction <= 1.0)) {
    throw InvalidInputException("sort_coalesce_memory_fraction must be in (0, 1], got %f",
                                fraction);
  }
  auto* params                          = get_operator_params(context, scope);
  params->sort_coalesce_memory_fraction = fraction;
  SIRIUS_LOG_DEBUG("Updated config sort_coalesce_memory_fraction to {}",
                   params->sort_coalesce_memory_fraction);
}

static void SetSortCoalesceConcurrentRuns(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                          = get_operator_params(context, scope);
  params->sort_coalesce_concurrent_runs = UBigIntValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config sort_coalesce_concurrent_runs to {}",
                   params->sort_coalesce_concurrent_runs);
}

static void SetSortInputBackpressure(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                    = get_operator_params(context, scope);
  params->sort_input_backpressure = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config sort_input_backpressure to {}", params->sort_input_backpressure);
}

static void SetSortCoalesceStringKeys(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                      = get_operator_params(context, scope);
  params->sort_coalesce_string_keys = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config sort_coalesce_string_keys to {}",
                   params->sort_coalesce_string_keys);
}

static void SetSortPartitionAutoSizing(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                       = get_operator_params(context, scope);
  params->sort_partition_auto_sizing = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config sort_partition_auto_sizing to {}",
                   params->sort_partition_auto_sizing);
}

static void SetExchangePeers(ClientContext& context, SetScope scope, Value& parameter)
{
  std::vector<std::string> peers;
  auto const list = StringValue::Get(parameter);
  for (std::size_t at = 0; at < list.size();) {
    auto const comma = std::min(list.find(',', at), list.size());
    auto peer        = list.substr(at, comma - at);
    StringUtil::Trim(peer);
    if (!peer.empty()) { peers.push_back(std::move(peer)); }
    at = comma + 1;
  }
  get_operator_params(context, scope)->exchange_peers = std::move(peers);
}

/// StringValue::Get of a NULL is an INTERNAL error, which invalidates the database, and
/// UBigIntValue::Get of one reads a number that was never set.
static void refuse_null(char const* name, Value const& parameter)
{
  if (parameter.IsNull()) { throw InvalidInputException("%s cannot be NULL: RESET it", name); }
}

static void SetExchangeHostStaging(ClientContext& context, SetScope scope, Value& parameter)
{
  refuse_null("sirius_exchange_host_staging", parameter);
  get_operator_params(context, scope)->exchange_host_staging =
    sirius::exchange::parse_host_staging(StringValue::Get(parameter));
}

static void SetExchangeMnnvl(ClientContext& context, SetScope scope, Value& parameter)
{
  refuse_null("sirius_exchange_mnnvl", parameter);
  get_operator_params(context, scope)->exchange_mnnvl =
    sirius::exchange::parse_mnnvl(StringValue::Get(parameter));
}

static void SetExchangeFrameBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  refuse_null("sirius_exchange_frame_bytes", parameter);
  auto const bytes = UBigIntValue::Get(parameter);
  if (bytes == 0 || bytes % 256 != 0 || bytes > sirius::exchange::max_frame_bytes) {
    throw InvalidInputException(
      "sirius_exchange_frame_bytes must be a positive multiple of 256 up to %llu, not %llu",
      static_cast<unsigned long long>(sirius::exchange::max_frame_bytes),
      bytes);
  }
  get_operator_params(context, scope)->exchange_frame_bytes = bytes;
}

/// Parses a frame count setting @p name: 1 to max_ring_frames.
static uint32_t ring_frames(char const* name, Value& parameter)
{
  refuse_null(name, parameter);
  auto const frames = UBigIntValue::Get(parameter);
  if (frames == 0 || frames > sirius::exchange::max_ring_frames) {
    throw InvalidInputException(
      "%s must be 1 to %u, not %llu", name, sirius::exchange::max_ring_frames, frames);
  }
  return static_cast<uint32_t>(frames);
}

static void SetExchangeSendFrames(ClientContext& context, SetScope scope, Value& parameter)
{
  get_operator_params(context, scope)->exchange_send_frames =
    ring_frames("sirius_exchange_send_frames", parameter);
}

static void SetExchangeTcpLanes(ClientContext& context, SetScope scope, Value& parameter)
{
  refuse_null("sirius_exchange_tcp_lanes", parameter);
  auto const lanes = UBigIntValue::Get(parameter);
  if (lanes > sirius::exchange::max_tcp_lanes) {
    throw InvalidInputException("sirius_exchange_tcp_lanes must be 0 (automatic) to %u, not %llu",
                                sirius::exchange::max_tcp_lanes,
                                lanes);
  }
  get_operator_params(context, scope)->exchange_tcp_lanes = static_cast<uint32_t>(lanes);
}

static void SetExchangeRecvFramesPerPeer(ClientContext& context, SetScope scope, Value& parameter)
{
  get_operator_params(context, scope)->exchange_recv_frames_per_peer =
    ring_frames("sirius_exchange_recv_frames_per_peer", parameter);
}

static void SetExchangeWorker(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const worker = UBigIntValue::Get(parameter);
  if (worker > std::numeric_limits<uint32_t>::max()) {
    throw InvalidInputException("sirius_exchange_worker %llu does not fit 32 bits", worker);
  }
  auto* params         = get_operator_params(context, scope);
  auto next            = *params;
  next.exchange_worker = static_cast<uint32_t>(worker);
  // Peers set first: connect now, during session setup, rather than inside the first
  // distributed query, which would otherwise wait for every peer's process to reach it. The worker
  // is kept only once that succeeds.
  if (next.distributed()) {
    if (auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state")) {
      static_cast<void>(sirius_ctx->get_exchange_service(next));
    }
  } else if (next.exchange_peers.size() == 1) {
    // A gateway's only worker connects to no peer, but it has served that gateway: it restarts
    // before it serves another set of workers, so that their DDL log replays into an empty catalog.
    sirius::exchange::note_exchange_joined();
  }
  params->exchange_worker = next.exchange_worker;
}

static void SetDistributedQueryId(ClientContext& context, SetScope scope, Value& parameter)
{
  get_operator_params(context, scope)->distributed_query_id = UBigIntValue::Get(parameter);
}

static void SetHashPartitionBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const bytes = UBigIntValue::Get(parameter);
  if (bytes == 0) { throw InvalidInputException("hash_partition_bytes must be greater than zero"); }
  auto* params                 = get_operator_params(context, scope);
  params->hash_partition_bytes = bytes;
  SIRIUS_LOG_DEBUG("Updated config HASH_PARTITION_BYTES to {}", params->hash_partition_bytes);
}

static void SetConcatBatchBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params               = get_operator_params(context, scope);
  params->concat_batch_bytes = UBigIntValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config CONCAT_BATCH_BYTES to {}", params->concat_batch_bytes);
}

static void SetCrossJoinTaskBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                  = get_operator_params(context, scope);
  params->cross_join_task_bytes = UBigIntValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config CROSS_JOIN_TASK_BYTES to {}", params->cross_join_task_bytes);
}

static void SetSortSampleBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params              = get_operator_params(context, scope);
  params->sort_sample_bytes = UBigIntValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config SORT_SAMPLE_BYTES to {}", params->sort_sample_bytes);
}

static void SetLogBackend(ClientContext& context, SetScope scope, Value& parameter)
{
  std::lock_guard log_lock(Config::logging_mutex);
  throw_if_sirius_runtime_unavailable(context);
  auto backend = StringValue::Get(parameter);
  if (backend != "duckdb" && backend != "spdlog" && backend != "noop") {
    throw InvalidInputException("Unknown sirius_log_backend '%s' (expected: duckdb, spdlog, noop)",
                                backend);
  }
  auto const previous_backend = Config::LOG_BACKEND;
  Config::LOG_BACKEND         = std::move(backend);
  try {
    install_configured_log_sink(context.db.get());
  } catch (...) {
    Config::LOG_BACKEND = previous_backend;
    throw;
  }
  SIRIUS_LOG_DEBUG("Updated config LOG_BACKEND to {}", Config::LOG_BACKEND);
}

static void SetLogLevel(ClientContext& context, SetScope scope, Value& parameter)
{
  std::lock_guard log_lock(Config::logging_mutex);
  throw_if_sirius_runtime_unavailable(context);
  auto level_name   = StringValue::Get(parameter);
  auto parsed_level = sirius::log::string_to_enum(level_name);
  if (!parsed_level) {
    throw InvalidInputException(
      "sirius_log_level must be one of: trace, debug, info, warn, error, critical, off; got '%s'",
      level_name);
  }
  Config::LOG_LEVEL = std::move(level_name);
  // Only re-targets the current sink and re-mirrors it onto cuCascade's gate; no
  // rebuild (the duckdb sink ignores the level, and so does the mirror for it).
  sirius::log::set_level(*parsed_level);
  SIRIUS_LOG_DEBUG("Updated config LOG_LEVEL to {}", Config::LOG_LEVEL);
}

static void SetLogDir(ClientContext& context, SetScope scope, Value& parameter)
{
  std::lock_guard log_lock(Config::logging_mutex);
  throw_if_sirius_runtime_unavailable(context);
  auto const previous_log_dir = Config::LOG_DIR;
  Config::LOG_DIR             = StringValue::Get(parameter);
  // log_dir only affects the spdlog backend; rebuild it when that one is active.
  try {
    if (Config::LOG_BACKEND == "spdlog") { install_configured_log_sink(context.db.get()); }
  } catch (...) {
    Config::LOG_DIR = previous_log_dir;
    throw;
  }
  SIRIUS_LOG_DEBUG("Updated config LOG_DIR to {}", Config::LOG_DIR);
}

static void SetLogFlushSeconds(ClientContext& context, SetScope scope, Value& parameter)
{
  std::lock_guard log_lock(Config::logging_mutex);
  throw_if_sirius_runtime_unavailable(context);
  auto const seconds = IntegerValue::Get(parameter);
  if (seconds < 0) {
    throw InvalidInputException(
      "sirius_log_flush_seconds must be non-negative; zero disables periodic flushing; got %d",
      seconds);
  }
  auto const previous_flush_seconds = Config::LOG_FLUSH_SECONDS;
  Config::LOG_FLUSH_SECONDS         = seconds;
  // The flush interval is fixed at spdlog-sink construction, so rebuild it (only
  // the spdlog backend uses it).
  try {
    if (Config::LOG_BACKEND == "spdlog") { install_configured_log_sink(context.db.get()); }
  } catch (...) {
    Config::LOG_FLUSH_SECONDS = previous_flush_seconds;
    throw;
  }
  SIRIUS_LOG_DEBUG("Updated config LOG_FLUSH_SECONDS to {}", Config::LOG_FLUSH_SECONDS);
}

static void SetMaxBuildHashTableBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                       = get_operator_params(context, scope);
  params->max_build_hash_table_bytes = UBigIntValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config MAX_BUILD_HASH_TABLE_BYTES to {}",
                   params->max_build_hash_table_bytes);
}

static void SetMaxBuildProbeResidentBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                           = get_operator_params(context, scope);
  params->max_build_probe_resident_bytes = UBigIntValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config MAX_BUILD_PROBE_RESIDENT_BYTES to {}",
                   params->max_build_probe_resident_bytes);
}

static void SetMaxBroadcastJoinSize(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                    = get_operator_params(context, scope);
  params->max_broadcast_join_size = UBigIntValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config MAX_BROADCAST_JOIN_SIZE to {}", params->max_broadcast_join_size);
}

static void SetMarkJoinBuildSwitchRatio(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params       = get_operator_params(context, scope);
  const double ratio = parameter.GetValue<double>();
  if (!(ratio >= 0.0)) {
    throw InvalidInputException("mark_join_build_switch_ratio must be >= 0.0, got %f", ratio);
  }
  params->mark_join_build_switch_ratio = ratio;
  SIRIUS_LOG_DEBUG("Updated config MARK_JOIN_BUILD_SWITCH_RATIO to {}",
                   params->mark_join_build_switch_ratio);
}

static void SetEnableGpuExecution(ClientContext& context, SetScope scope, Value& parameter)
{
  SIRIUS_LOG_DEBUG("Updated gpu_execution to {}", BooleanValue::Get(parameter));
}

static void SetEnablePinTableCompression(ClientContext& context, SetScope scope, Value& parameter)
{
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("Pin compression options are session settings");
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) { return; }
  duckdb::session_compression_config(context).enable_pin_table_compression =
    BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated pin_table_compression to {}", BooleanValue::Get(parameter));
}

static void SetEnableSpillCompression(ClientContext& context, SetScope scope, Value& parameter)
{
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) { return; }
  auto& compression_config                    = sirius_ctx->get_config().get_compression_config();
  compression_config.enable_spill_compression = BooleanValue::Get(parameter);
  sirius::compression::apply_spill_compression_config(compression_config);
  SIRIUS_LOG_DEBUG("Updated spill_compression to {}", BooleanValue::Get(parameter));
}

static void SetPinTableInputCompressionPlanDir(ClientContext& context,
                                               SetScope scope,
                                               Value& parameter)
{
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("Pin compression options are session settings");
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) { return; }
  duckdb::session_compression_config(context).input_plan_dir = StringValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated pin_table_input_compression_plan_dir");
}

static void SetPinTableCompressionMinBatchSizeBytes(ClientContext& context,
                                                    SetScope scope,
                                                    Value& parameter)
{
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("Pin compression options are session settings");
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) { return; }
  duckdb::session_compression_config(context).min_batch_size_bytes =
    static_cast<std::size_t>(UBigIntValue::Get(parameter));
  SIRIUS_LOG_DEBUG("Updated pin_table_compression_min_batch_size_bytes");
}

static void SetPinTableCompressionMaxCompressedFraction(ClientContext& context,
                                                        SetScope scope,
                                                        Value& parameter)
{
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("Pin compression options are session settings");
  const double fraction = DoubleValue::Get(parameter);
  if (!std::isfinite(fraction) || fraction < 0.0) {
    throw InvalidInputException(
      "pin_table_compression_max_compressed_fraction must be finite and non-negative, got %f",
      fraction);
  }
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) { return; }
  duckdb::session_compression_config(context).max_compressed_fraction = fraction;
  SIRIUS_LOG_DEBUG("Updated pin_table_compression_max_compressed_fraction");
}

static void SetPinTableCompressionMinTableDeviceFraction(ClientContext& context,
                                                         SetScope scope,
                                                         Value& parameter)
{
  if (scope == SetScope::GLOBAL)
    throw InvalidInputException("Pin compression options are session settings");
  const double fraction = DoubleValue::Get(parameter);
  if (!std::isfinite(fraction) || fraction < 0.0) {
    throw InvalidInputException(
      "pin_table_compression_min_table_device_fraction must be finite and non-negative, got %f",
      fraction);
  }
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) { return; }
  duckdb::session_compression_config(context).min_table_device_fraction = fraction;
  SIRIUS_LOG_DEBUG("Updated pin_table_compression_min_table_device_fraction");
}

static void SetPinTableProveUniqueKeys(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params              = get_operator_params(context, scope);
  params->prove_unique_keys = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated pin_table_prove_unique_keys to {}", params->prove_unique_keys);
}

static void SetPinTableUniqueExactMaxBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  // 0 is meaningful: it restores the derived cap (a share of GPU memory space capacity).
  auto* params                   = get_operator_params(context, scope);
  params->unique_exact_max_bytes = UBigIntValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated pin_table_unique_exact_max_bytes to {}",
                   params->unique_exact_max_bytes);
}

/// The value of one of the Iceberg key-bound limits, which have no NULL.
static uint64_t iceberg_key_bound_limit(Value const& parameter, char const* name)
{
  if (parameter.IsNull()) { throw InvalidInputException(std::string(name) + " cannot be NULL"); }
  return UBigIntValue::Get(parameter);
}

static void SetIcebergEqualityKeyBoundsMaxBytes(ClientContext& context,
                                                SetScope scope,
                                                Value& parameter)
{
  get_operator_params(context, scope)->iceberg_equality_key_bounds_max_bytes =
    iceberg_key_bound_limit(parameter, "iceberg_equality_key_bounds_max_bytes");
}

static void SetIcebergEqualityKeyBoundsMaxComparisons(ClientContext& context,
                                                      SetScope scope,
                                                      Value& parameter)
{
  get_operator_params(context, scope)->iceberg_equality_key_bounds_max_comparisons =
    iceberg_key_bound_limit(parameter, "iceberg_equality_key_bounds_max_comparisons");
}

static void SetIcebergEqualityKeyBoundMaxLength(ClientContext& context,
                                                SetScope scope,
                                                Value& parameter)
{
  get_operator_params(context, scope)->iceberg_equality_key_bound_max_length =
    iceberg_key_bound_limit(parameter, "iceberg_equality_key_bound_max_length");
}

static void SetIcebergPositionDeleteMaxFiles(ClientContext& context,
                                             SetScope scope,
                                             Value& parameter)
{
  refuse_null("iceberg_position_delete_max_files", parameter);
  auto const limit = UBigIntValue::Get(parameter);
  if (limit == 0) {
    throw InvalidInputException("iceberg_position_delete_max_files must be greater than zero");
  }
  get_operator_params(context, scope)->iceberg_position_delete_max_files = limit;
}

static void SetEnableRuntimeDistinctBuildProbe(ClientContext& context,
                                               SetScope scope,
                                               Value& parameter)
{
  auto* params                                = get_operator_params(context, scope);
  params->enable_runtime_distinct_build_probe = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_RUNTIME_DISTINCT_BUILD_PROBE to {}",
                   params->enable_runtime_distinct_build_probe);
}

static void SetEnableDenseCountJoin(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                    = get_operator_params(context, scope);
  params->enable_dense_count_join = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_DENSE_COUNT_JOIN to {}", params->enable_dense_count_join);
}

static void SetEnableDelimAggregateReuse(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                         = get_operator_params(context, scope);
  params->enable_delim_aggregate_reuse = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_DELIM_AGGREGATE_REUSE to {}",
                   params->enable_delim_aggregate_reuse);
}

static void SetEnableEqualJoinSharing(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                      = get_operator_params(context, scope);
  params->enable_equal_join_sharing = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_EQUAL_JOIN_SHARING to {}",
                   params->enable_equal_join_sharing);
}

static void SetEnableSubqueryAggregateReuse(ClientContext& context,
                                            SetScope scope,
                                            Value& parameter)
{
  auto* params                            = get_operator_params(context, scope);
  params->enable_subquery_aggregate_reuse = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_SUBQUERY_AGGREGATE_REUSE to {}",
                   params->enable_subquery_aggregate_reuse);
}

static void SetEnableExistsMinmaxRewrite(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                         = get_operator_params(context, scope);
  params->enable_exists_minmax_rewrite = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_EXISTS_MINMAX_REWRITE to {}",
                   params->enable_exists_minmax_rewrite);
}

static void SetEnablePartialAggregateBelowJoin(ClientContext& context,
                                               SetScope scope,
                                               Value& parameter)
{
  auto* params                                = get_operator_params(context, scope);
  params->enable_partial_aggregate_below_join = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_PARTIAL_AGGREGATE_BELOW_JOIN to {}",
                   params->enable_partial_aggregate_below_join);
}

static void SetPartialAggregateMinKeptShare(ClientContext& /*context*/,
                                            SetScope /*scope*/,
                                            Value& parameter)
{
  // DuckDB stores this setting in the client context.
  auto const share = DoubleValue::Get(parameter);
  if (!(share >= 0.0) || share > 1.0) {
    throw InvalidInputException("partial_aggregate_min_kept_share must be in [0.0, 1.0], got %f",
                                share);
  }
}

static void SetPartialAggregateMinRowsPerKey(ClientContext& /*context*/,
                                             SetScope /*scope*/,
                                             Value& parameter)
{
  // DuckDB stores this setting in the client context.
  auto const rows = DoubleValue::Get(parameter);
  if (!(rows >= 0.0)) {
    throw InvalidInputException("partial_aggregate_min_rows_per_key must be 0 or more, got %f",
                                rows);
  }
}

static void SetEnableSubqueryKeyCarry(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                      = get_operator_params(context, scope);
  params->enable_subquery_key_carry = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_SUBQUERY_KEY_CARRY to {}",
                   params->enable_subquery_key_carry);
}

static void SetEnableExistsFromAggregate(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                         = get_operator_params(context, scope);
  params->enable_exists_from_aggregate = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_EXISTS_FROM_AGGREGATE to {}",
                   params->enable_exists_from_aggregate);
}

static void SetStreamRightJoins(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params               = get_operator_params(context, scope);
  params->stream_right_joins = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config STREAM_RIGHT_JOINS to {}", params->stream_right_joins);
}

static void SetEnableNarrowingExpressionPushdown(ClientContext& context,
                                                 SetScope scope,
                                                 Value& parameter)
{
  auto* params                                 = get_operator_params(context, scope);
  params->enable_narrowing_expression_pushdown = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_NARROWING_EXPRESSION_PUSHDOWN to {}",
                   params->enable_narrowing_expression_pushdown);
}

static void SetEnableLateDimensionJoin(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                       = get_operator_params(context, scope);
  params->enable_late_dimension_join = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_LATE_DIMENSION_JOIN to {}",
                   params->enable_late_dimension_join);
}

static void SetEnableCompleteGroupHaving(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                         = get_operator_params(context, scope);
  params->enable_complete_group_having = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_COMPLETE_GROUP_HAVING to {}",
                   params->enable_complete_group_having);
}

static void SetDenseCountJoinMaxBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  // 0 is meaningful: it restores the derived budget (a share of GPU tier capacity).
  auto const bytes                   = UBigIntValue::Get(parameter);
  auto* params                       = get_operator_params(context, scope);
  params->dense_count_join_max_bytes = bytes;
  SIRIUS_LOG_DEBUG("Updated config DENSE_COUNT_JOIN_MAX_BYTES to {}",
                   params->dense_count_join_max_bytes);
}

static void SetDenseCountJoinMemoryFraction(ClientContext& context,
                                            SetScope scope,
                                            Value& parameter)
{
  auto const fraction = DoubleValue::Get(parameter);
  if (!(fraction > 0.0) || fraction > 1.0) {
    throw InvalidInputException("dense_count_join_memory_fraction must be in (0.0, 1.0], got %f",
                                fraction);
  }
  auto* params                             = get_operator_params(context, scope);
  params->dense_count_join_memory_fraction = fraction;
  SIRIUS_LOG_DEBUG("Updated config DENSE_COUNT_JOIN_MEMORY_FRACTION to {}",
                   params->dense_count_join_memory_fraction);
}

static void SetEnableDynamicFilter(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                  = get_operator_params(context, scope);
  params->enable_dynamic_filter = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_DYNAMIC_FILTER to {}", params->enable_dynamic_filter);
}

static void SetEnableDynamicZoneMapFilter(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                           = get_operator_params(context, scope);
  params->enable_dynamic_zone_map_filter = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_DYNAMIC_ZONE_MAP_FILTER to {}",
                   params->enable_dynamic_zone_map_filter);
}

static void SetEnableDynamicFilterRowGroupPruning(ClientContext& context,
                                                  SetScope scope,
                                                  Value& parameter)
{
  auto* params                                    = get_operator_params(context, scope);
  params->enable_dynamic_filter_row_group_pruning = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_DYNAMIC_FILTER_ROW_GROUP_PRUNING to {}",
                   params->enable_dynamic_filter_row_group_pruning);
}

static void SetEnableDynamicFilterMultiPartition(ClientContext& context,
                                                 SetScope scope,
                                                 Value& parameter)
{
  auto* params                                  = get_operator_params(context, scope);
  params->enable_dynamic_filter_multi_partition = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_DYNAMIC_FILTER_MULTI_PARTITION to {}",
                   params->enable_dynamic_filter_multi_partition);
}

static void SetDynamicFilterDomainCoverageThreshold(ClientContext& context,
                                                    SetScope scope,
                                                    Value& parameter)
{
  auto* params           = get_operator_params(context, scope);
  const double threshold = parameter.GetValue<double>();
  if (!sirius::config::valid_domain_coverage_threshold{}(threshold)) {
    throw InvalidInputException("dynamic_filter_domain_coverage_threshold %s, got %f",
                                sirius::config::valid_domain_coverage_threshold::description(),
                                threshold);
  }
  params->dynamic_filter_domain_coverage_threshold = threshold;
  SIRIUS_LOG_DEBUG("Updated config DYNAMIC_FILTER_DOMAIN_COVERAGE_THRESHOLD to {}",
                   params->dynamic_filter_domain_coverage_threshold);
}

static void SetDynamicFilterInlistMaxL2Fraction(ClientContext& context,
                                                SetScope scope,
                                                Value& parameter)
{
  auto* params          = get_operator_params(context, scope);
  const double fraction = parameter.GetValue<double>();
  if (!(fraction >= 0.0 && fraction <= 1.0)) {
    throw InvalidInputException(
      "dynamic_filter_inlist_max_l2_fraction must be in [0.0, 1.0], got %f", fraction);
  }
  params->dynamic_filter_inlist_max_l2_fraction = fraction;
  SIRIUS_LOG_DEBUG("Updated config DYNAMIC_FILTER_INLIST_MAX_L2_FRACTION to {}",
                   params->dynamic_filter_inlist_max_l2_fraction);
}

static void SetDynamicFilterKeepThreshold(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params           = get_operator_params(context, scope);
  const double threshold = parameter.GetValue<double>();
  if (!(threshold >= 0.0 && threshold <= 1.0)) {
    throw InvalidInputException("dynamic_filter_keep_threshold must be in [0.0, 1.0], got %f",
                                threshold);
  }
  params->dynamic_filter_keep_threshold = threshold;
  SIRIUS_LOG_DEBUG("Updated config DYNAMIC_FILTER_KEEP_THRESHOLD to {}",
                   params->dynamic_filter_keep_threshold);
}

static void SetEnablePinnedZoneMapPruning(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                           = get_operator_params(context, scope);
  params->enable_pinned_zone_map_pruning = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_PINNED_ZONE_MAP_PRUNING to {}",
                   params->enable_pinned_zone_map_pruning);
}

static void SetEnableDecimalSumStatsBound(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                           = get_operator_params(context, scope);
  params->enable_decimal_sum_stats_bound = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_DECIMAL_SUM_STATS_BOUND to {}",
                   params->enable_decimal_sum_stats_bound);
}

static void SetAdmissionBytesPerGpu(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const bytes                = UBigIntValue::Get(parameter);
  auto* params                    = get_operator_params(context, scope);
  params->admission_bytes_per_gpu = bytes;
  SIRIUS_LOG_DEBUG("Updated config ADMISSION_BYTES_PER_GPU to {}", params->admission_bytes_per_gpu);
}

static void SetAvgVariableColumnBytes(ClientContext& context, SetScope scope, Value& parameter)
{
  auto const bytes = UBigIntValue::Get(parameter);
  if (bytes == 0) {
    throw InvalidInputException("avg_variable_column_bytes must be greater than zero");
  }
  auto* params                      = get_operator_params(context, scope);
  params->avg_variable_column_bytes = bytes;
  SIRIUS_LOG_DEBUG("Updated config AVG_VARIABLE_COLUMN_BYTES to {}",
                   params->avg_variable_column_bytes);
}

static void SetEnableCompressedMaterialization(ClientContext& /*context*/,
                                               SetScope /*scope*/,
                                               Value& /*parameter*/)
{
  // Deliberately empty: DuckDB has already stored the value on the connection that ran the SET
  // by the time this hook runs. The hook exists only to copy that value somewhere else, and
  // there is nowhere else it belongs — planning and pinning read it straight back with
  // compressed_materialization_enabled(). A copy kept in shared state would answer for every
  // connection, so one connection's SET would redirect another's scans while that connection's
  // current_setting still reported the old value.
}

static void SetEnableDictionaryCarrier(ClientContext& /*context*/,
                                       SetScope /*scope*/,
                                       Value& /*parameter*/)
{
  // Empty for the reason SetEnableCompressedMaterialization is: planning reads the connection's
  // own value through dictionary_carrier_enabled().
}

static void SetEnableRuntimeSizeEstimation(ClientContext& context, SetScope scope, Value& parameter)
{
  auto* params                           = get_operator_params(context, scope);
  params->enable_runtime_size_estimation = BooleanValue::Get(parameter);
  SIRIUS_LOG_DEBUG("Updated config ENABLE_RUNTIME_SIZE_ESTIMATION to {}",
                   params->enable_runtime_size_estimation);
}

static double positive_fused_scan_threshold(Value& value, char const* name)
{
  if (value.IsNull()) {
    throw InvalidInputException("%s must be finite and greater than zero", name);
  }
  auto const threshold = value.GetValue<double>();
  if (!std::isfinite(threshold) || threshold <= 0.0) {
    throw InvalidInputException("%s must be finite and greater than zero", name);
  }
  return threshold;
}

void SiriusRegistration::InitialGPUConfigs(DBConfig& config,
                                           const sirius::operator_params& operator_defaults,
                                           const sirius::compression_config& compression_defaults)
{
  std::lock_guard log_lock(Config::logging_mutex);
  config.AddExtensionOption(
    "enable_late_materialization",
    "Defer eligible pinned column materialization until its consuming operator",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_late_materialization),
    [](ClientContext& context, SetScope scope, Value& value) {
      if (value.IsNull()) {
        throw InvalidInputException("enable_late_materialization must not be NULL");
      }
      get_operator_params(context, scope)->enable_late_materialization = BooleanValue::Get(value);
    });
  config.AddExtensionOption(
    "enable_fused_scan_filter",
    "Fuse eligible filters into compressed scan decoding",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_fused_scan_filter),
    [](ClientContext& context, SetScope scope, Value& value) {
      if (value.IsNull()) {
        throw InvalidInputException("enable_fused_scan_filter must not be NULL");
      }
      get_operator_params(context, scope)->enable_fused_scan_filter = BooleanValue::Get(value);
    });
  config.AddExtensionOption(
    "enable_low_cardinality_groupby",
    "Use the specialized grouped aggregation path when its eligibility checks succeed",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_low_cardinality_groupby),
    [](ClientContext& context, SetScope scope, Value& value) {
      if (value.IsNull()) {
        throw InvalidInputException("enable_low_cardinality_groupby must not be NULL");
      }
      get_operator_params(context, scope)->enable_low_cardinality_groupby =
        BooleanValue::Get(value);
    });
  config.AddExtensionOption(
    "late_materialization_min_boundaries",
    "Minimum port crossings saved by a late-materialization deferral",
    LogicalType::INTEGER,
    Value::INTEGER(operator_defaults.late_materialization_min_boundaries),
    [](ClientContext& context, SetScope scope, Value& value) {
      if (value.IsNull() || IntegerValue::Get(value) < 0) {
        throw InvalidInputException("late_materialization_min_boundaries must be nonnegative");
      }
      get_operator_params(context, scope)->late_materialization_min_boundaries =
        IntegerValue::Get(value);
    });
  config.AddExtensionOption(
    "late_materialization_min_value_x_boundaries",
    "Minimum net bytes per row times saved crossings for a late-materialization deferral",
    LogicalType::BIGINT,
    Value::BIGINT(operator_defaults.late_materialization_min_value_x_boundaries),
    [](ClientContext& context, SetScope scope, Value& value) {
      if (value.IsNull() || BigIntValue::Get(value) < 0) {
        throw InvalidInputException(
          "late_materialization_min_value_x_boundaries must be nonnegative");
      }
      get_operator_params(context, scope)->late_materialization_min_value_x_boundaries =
        BigIntValue::Get(value);
    });
  config.AddExtensionOption(
    "late_materialization_count_defer",
    "Allow null-free columns used only by COUNT to remain deferred",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.late_materialization_count_defer),
    [](ClientContext& context, SetScope scope, Value& value) {
      if (value.IsNull()) {
        throw InvalidInputException("late_materialization_count_defer must not be NULL");
      }
      get_operator_params(context, scope)->late_materialization_count_defer =
        BooleanValue::Get(value);
    });
  config.AddExtensionOption(
    "late_materialization_min_value_compressed",
    "Minimum deferred bytes per row for a compressed pinned origin",
    LogicalType::BIGINT,
    Value::BIGINT(operator_defaults.late_materialization_min_value_compressed),
    [](ClientContext& context, SetScope scope, Value& value) {
      if (value.IsNull() || BigIntValue::Get(value) < 0) {
        throw InvalidInputException(
          "late_materialization_min_value_compressed must be nonnegative");
      }
      get_operator_params(context, scope)->late_materialization_min_value_compressed =
        BigIntValue::Get(value);
    });
  config.AddExtensionOption(
    "fused_scan_diagnostics",
    "Promote fused-scan decision traces to INFO and enable decoder diagnostics",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.fused_scan.diagnostics),
    [](ClientContext& context, SetScope scope, Value& value) {
      if (value.IsNull()) {
        throw InvalidInputException("fused_scan_diagnostics must not be NULL");
      }
      get_operator_params(context, scope)->fused_scan.diagnostics = BooleanValue::Get(value);
    });
  config.AddExtensionOption(
    "fused_scan_max_selectivity",
    "Maximum surviving-row fraction for ordinary fused-scan compaction",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.fused_scan.max_selectivity),
    [](ClientContext& context, SetScope scope, Value& value) {
      auto const threshold = positive_fused_scan_threshold(value, "fused_scan_max_selectivity");
      get_operator_params(context, scope)->fused_scan.max_selectivity = threshold;
    });
  config.AddExtensionOption(
    "fused_scan_full_route_max_selectivity",
    "Maximum surviving-row fraction when fused scanning decodes full-width outputs",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.fused_scan.full_route_max_selectivity),
    [](ClientContext& context, SetScope scope, Value& value) {
      auto const threshold =
        positive_fused_scan_threshold(value, "fused_scan_full_route_max_selectivity");
      get_operator_params(context, scope)->fused_scan.full_route_max_selectivity = threshold;
    });
  config.AddExtensionOption(
    "fused_scan_index_walk_max_selectivity",
    "Maximum surviving-row fraction for the fused-scan survivor-index walk",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.fused_scan.index_walk_max_selectivity),
    [](ClientContext& context, SetScope scope, Value& value) {
      auto const threshold =
        positive_fused_scan_threshold(value, "fused_scan_index_walk_max_selectivity");
      get_operator_params(context, scope)->fused_scan.index_walk_max_selectivity = threshold;
    });
  config.AddExtensionOption(
    "fused_scan_max_membership_sources",
    "Maximum join-filter membership probes carried by one fused decode",
    LogicalType::BIGINT,
    Value::BIGINT(operator_defaults.fused_scan.max_membership_sources),
    [](ClientContext& context, SetScope scope, Value& value) {
      if (value.IsNull() || BigIntValue::Get(value) < 0) {
        throw InvalidInputException("fused_scan_max_membership_sources must be nonnegative");
      }
      get_operator_params(context, scope)->fused_scan.max_membership_sources =
        static_cast<std::size_t>(BigIntValue::Get(value));
    });
  config.AddExtensionOption(
    "expression_evaluator_strategy",
    "Strategy for the expression_evaluator: 'materialize', 'ast_interpret', 'ast_jit', or "
    "'nvrtc_jit'",
    LogicalType::VARCHAR,
    Value(std::string(sirius::strategy_to_string(operator_defaults.expression_strategy))),
    SetExpressionEvaluatorStrategy);

  config.AddExtensionOption(
    "sirius_s3_header_signing",
    "Sign S3 requests made with a DuckDB secret in the Authorization header instead of a "
    "presigned URL",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(false));

  add_sirius_option(
    config,
    option_visibility::user,
    "enable_duckdb_fallback",
    "Allow GPU-candidate statements to fall back to DuckDB on planning or execution failure; "
    "DuckDB-only statements are unaffected (GPU COPY never replays runtime failures)",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(true),  // literal default: never seed from a process-global that a
                           // prior connection's SET may have mutated (that leaked the
                           // fallback policy into every freshly-created database).
    SetEnableDuckdbFallback);

  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_gpu_task_oom",
                    "latched execution test injection",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_gpu_task_launch_error",
                    "latched execution test injection",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_gpu_task_retry_limit",
                    "latched execution test injection",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(100));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_gpu_task_retry_backoff_ms",
                    "latched execution test injection",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(50));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_override_read_only",
                    "latched execution test injection",
                    LogicalType::BOOLEAN,
                    Value());
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_transaction_mismatch",
                    "latched execution test injection",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_interrupt_before_replay",
                    "latched execution test injection",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_non_rollbackable_state",
                    "latched execution test injection",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_hold_footer_index",
                    "latched execution test injection",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_hold_published_batch",
                    "latched execution test injection",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));

  // Keep internal policy and test hooks out of the normal duckdb_settings() surface. The
  // unittest harness opts in before constructing a database. Centralizing visibility here keeps
  // option registration from growing scattered environment checks.
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_certification_delay_ms",
                    "Test-only inject_certification_delay_ms",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_certification_bytes",
                    "Test-only inject_certification_bytes",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_budget_declines",
                    "Test-only budget_declines",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_scan_verdict",
                    "Test-only inject_scan_verdict",
                    LogicalType::VARCHAR,
                    Value(""));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_iceberg_discovery",
                    "Test-only inject_iceberg_discovery",
                    LogicalType::VARCHAR,
                    Value(""));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_pause_after_certify_ms",
                    "Test-only pause_after_certify_ms",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_lineage_unmodelled",
                    "Test-only lineage_unmodelled",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_synthetic_parquet_codec",
                    "Test-only synthetic_parquet_codec",
                    LogicalType::VARCHAR,
                    Value(""));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_synthetic_native_segment",
                    "Test-only synthetic_native_segment",
                    LogicalType::VARCHAR,
                    Value(""));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_invalidate_pin_witness",
                    "Test-only invalidate resident query token before publication",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_strip_encryption_evidence",
                    "Test-only strip_encryption_evidence",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_pin_registry_change",
                    "simulate a pin or unpin landing between the finalize and execution windows",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_transparent_gpu_error",
                    "force transparent GPU execution to fail at runtime with this message",
                    LogicalType::VARCHAR,
                    Value(""));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_read_view_mismatch",
                    "inject finalize/execute read-view comparison failures",
                    LogicalType::VARCHAR,
                    Value("off"));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_pause_native_after_prepare_ms",
                    "pause before a native execution window is entered",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_pause_native_decode_ms",
                    "pause after native metadata preparation while its checkpoint key is held",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_native_walk_failure",
                    "fail a native metadata walk for '*' or the named table",
                    LogicalType::VARCHAR,
                    Value(""));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_native_decode_failure",
                    "fail native decode for '*' or the named table after its lease is taken",
                    LogicalType::VARCHAR,
                    Value(""));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_internal_start_mode",
                    "component-only internal transaction start probe: read_only or read_write",
                    LogicalType::VARCHAR,
                    Value("read_only"));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_sync_native_checkpoint",
                    "enable the native checkpoint test observer for this session",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_sync_cpu_replay",
                    "wait at the CPU replay test rendezvous after this window releases its slot",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_checkpoint_cleanup_failure",
                    "fail cleanup before scan-manager reset while checkpoint keys remain held",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_mark_runtime_unavailable_before_window",
                    "latch runtime unavailability immediately before execution-window entry",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_read_view_churn_path",
                    "path used by read-view churn integration tests",
                    LogicalType::VARCHAR,
                    Value(""));
  add_sirius_option(config,
                    option_visibility::internal,
                    "sirius_test_inject_provenance_failure",
                    "make connection provenance classification fail on this connection",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(false));
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_pinned_zone_map_pruning",
                    "disable automatic pinned-table zone-map capture and pruning",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_pinned_zone_map_pruning),
                    SetEnablePinnedZoneMapPruning);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_decimal_sum_stats_bound",
                    "decide decimal SUM widening from base-table statistics at plan time; off "
                    "measures every batch",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_decimal_sum_stats_bound),
                    SetEnableDecimalSumStatsBound);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_dynamic_filter",
                    "disable runtime dynamic-filter discovery for eligible hash joins "
                    "(probe-side scan and join-edge targets)",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_dynamic_filter),
                    SetEnableDynamicFilter);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_dynamic_zone_map_filter",
                    "enable the clustered-keyset dynamic zone-map path",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_dynamic_zone_map_filter),
                    SetEnableDynamicZoneMapFilter);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_dynamic_filter_row_group_pruning",
                    "skip Parquet row groups outside a dynamic filter's key range; false turns "
                    "the skip off",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_dynamic_filter_row_group_pruning),
                    SetEnableDynamicFilterRowGroupPruning);
  add_sirius_option(config,
                    option_visibility::internal,
                    "scan_task_batch_size",
                    "override the internally derived scan batch target",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(operator_defaults.scan_task_batch_size),
                    SetDefaultScanTaskBatchSize);
  add_sirius_option(config,
                    option_visibility::internal,
                    "fuse_merge_pipelines",
                    "toggle merge pipeline fusion",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(true),
                    SetFuseMergePipelines);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_runtime_distinct_build_probe",
                    "toggle the internal runtime distinct-build probe",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_runtime_distinct_build_probe),
                    SetEnableRuntimeDistinctBuildProbe);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_dense_count_join",
                    "runtime override for dense count-join planning",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_dense_count_join),
                    SetEnableDenseCountJoin);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_delim_aggregate_reuse",
                    "compute decorrelated subquery aggregates from the delim CTE's outer rows",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_delim_aggregate_reuse),
                    SetEnableDelimAggregateReuse);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_equal_join_sharing",
                    "compute two equal joins under one operator once, as a materialized CTE",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_equal_join_sharing),
                    SetEnableEqualJoinSharing);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_subquery_aggregate_reuse",
                    "reuse an IN subquery's per-key aggregates instead of scanning its rows again",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_subquery_aggregate_reuse),
                    SetEnableSubqueryAggregateReuse);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_exists_minmax_rewrite",
                    "runtime override for the correlated EXISTS MIN/MAX rewrite",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_exists_minmax_rewrite),
                    SetEnableExistsMinmaxRewrite);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_partial_aggregate_below_join",
                    "aggregate below a join that only adds group-by payload",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_partial_aggregate_below_join),
                    SetEnablePartialAggregateBelowJoin);
  sirius::planner::partial_aggregate_pushdown_options const pushdown_defaults;
  add_sirius_option(config,
                    option_visibility::internal,
                    "partial_aggregate_min_kept_share",
                    "share of its rows a joined scan must keep for an aggregate to go below the "
                    "join; 0 accepts any",
                    LogicalType::DOUBLE,
                    Value::DOUBLE(pushdown_defaults.min_kept_share),
                    SetPartialAggregateMinKeptShare);
  add_sirius_option(config,
                    option_visibility::internal,
                    "partial_aggregate_max_extra_keys",
                    "columns an aggregate below a join may group by beyond the join's keys",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(pushdown_defaults.max_extra_keys));
  add_sirius_option(config,
                    option_visibility::internal,
                    "partial_aggregate_min_rows_per_key",
                    "rows per group an aggregate below a join must be estimated to combine where "
                    "the query does not group by its keys; 0 never trusts the estimate",
                    LogicalType::DOUBLE,
                    Value::DOUBLE(pushdown_defaults.min_rows_per_key),
                    SetPartialAggregateMinRowsPerKey);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_subquery_key_carry",
                    "carry a correlated subquery's keys to the tables an equality ties to them",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_subquery_key_carry),
                    SetEnableSubqueryKeyCarry);
  add_sirius_option(
    config,
    option_visibility::internal,
    "enable_exists_from_aggregate",
    "answer a correlated EXISTS from a scalar aggregate subquery over the same rows",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_exists_from_aggregate),
    SetEnableExistsFromAggregate);
  add_sirius_option(config,
                    option_visibility::internal,
                    "stream_right_joins",
                    "runtime override for streaming the probe of RIGHT hash joins",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.stream_right_joins),
                    SetStreamRightJoins);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_narrowing_expression_pushdown",
                    "runtime override for computing narrowing expressions below inner joins",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_narrowing_expression_pushdown),
                    SetEnableNarrowingExpressionPushdown);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_late_dimension_join",
                    "runtime override for joining lookup tables after the aggregation",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_late_dimension_join),
                    SetEnableLateDimensionJoin);
  add_sirius_option(config,
                    option_visibility::internal,
                    "enable_complete_group_having",
                    "distributed: drop partial groups proven whole that fail the HAVING",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_complete_group_having),
                    SetEnableCompleteGroupHaving);
  add_sirius_option(config,
                    option_visibility::internal,
                    "dense_count_join_max_bytes",
                    "internal test hook for the dense count-join histogram budget",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(operator_defaults.dense_count_join_max_bytes),
                    SetDenseCountJoinMaxBytes);
  add_sirius_option(config,
                    option_visibility::internal,
                    "dense_count_join_memory_fraction",
                    "internal test hook for the derived dense count-join histogram budget",
                    LogicalType::DOUBLE,
                    Value::DOUBLE(operator_defaults.dense_count_join_memory_fraction),
                    SetDenseCountJoinMemoryFraction);
  add_sirius_option(config,
                    option_visibility::internal,
                    "concat_batch_bytes",
                    "override the derived CONCAT batch target and hash PARTITION input group",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(operator_defaults.concat_batch_bytes),
                    SetConcatBatchBytes);
  add_sirius_option(config,
                    option_visibility::internal,
                    "cross_join_task_bytes",
                    "override the internally derived output target of a cross product task",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(operator_defaults.cross_join_task_bytes),
                    SetCrossJoinTaskBytes);

  // Add in config options for special JIT implementation for regex
  add_sirius_option(config,
                    option_visibility::user,
                    "enable_regex_jit_impl",
                    "Whether to use special JIT implementation for particular regex evaluation",
                    LogicalType::BOOLEAN,
                    Value::BOOLEAN(operator_defaults.enable_regex_jit),
                    SetEnableRegexJitImpl);

  add_sirius_option(
    config,
    option_visibility::user,
    "nvrtc_jit_fuse_multiply_add",
    "Whether nvrtc_jit kernels may fuse a floating-point multiplication with an addition or "
    "subtraction of its product. Multiply-add chains run faster. The product is no longer rounded "
    "before the addition, so the sum can differ from DuckDB and from the other expression "
    "evaluator strategies, and where its terms cancel so can its sign, whether it is zero, and "
    "every comparison, cast or key computed from it",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.nvrtc_jit_fuse_multiply_add),
    SetNvrtcJitFuseMultiplyAdd);

  // Add in config option for the multi-literal LIKE SWAR fast path
  config.AddExtensionOption(
    "like_swar_fastpath",
    "Whether '%lit1%lit2%...%' LIKE patterns take the SWAR digram fast-path kernel instead of "
    "cudf::strings::like",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(true),
    SetEnableLikeSwarFastpath);

  config.AddExtensionOption(
    "parquet_footer_statistics",
    "Whether the footer-statistics pass gives DuckDB's optimizer merged statistics for eligible "
    "multi-file Parquet scans within their read limits",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(true));

  add_footer_read_limit_option(config, "parquet_footer_statistics_max_remote_reads", "remote");
  add_footer_read_limit_option(config, "parquet_footer_statistics_max_local_reads", "local");

  // Add in config option for sort partition size
  config.AddExtensionOption("max_sort_partition_bytes",
                            "Maximum bytes per sort partition (0 = auto based on "
                            "max_sort_partition_memory_fraction of GPU memory)",
                            LogicalType::UBIGINT,
                            Value::UBIGINT(operator_defaults.max_sort_partition_bytes),
                            SetMaxSortPartitionBytes);
  config.AddExtensionOption(
    "max_sort_partition_memory_fraction",
    "Fraction of available GPU memory per sort partition when max_sort_partition_bytes is 0",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.max_sort_partition_memory_fraction),
    SetMaxSortPartitionMemoryFraction);

  // Add in config options for the MERGE_SORT merge path
  config.AddExtensionOption(
    "sort_merge_mode",
    "Merge path for sorted runs: 'auto' (windowed under memory pressure or when any input is not "
    "on the GPU), 'windowed' (always the windowed k-way merge), or 'one_shot' (the "
    "concat-then-merge path)",
    LogicalType::VARCHAR,
    Value(std::string(sirius::to_string(operator_defaults.sort_merge_mode_setting))),
    SetSortMergeMode);
  config.AddExtensionOption(
    "sort_merge_window_rows",
    "Maximum rows per input window of the windowed merge (0 = derive from available GPU memory; "
    "otherwise at least 1024)",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.sort_merge_window_rows),
    SetSortMergeWindowRows);
  config.AddExtensionOption(
    "sort_merge_output_bytes",
    "Output chunk target in bytes per merge task (0 = derive from available GPU memory; "
    "otherwise at least 1 MiB)",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.sort_merge_output_bytes),
    SetSortMergeOutputBytes);
  config.AddExtensionOption(
    "sort_merge_one_shot_max_fraction",
    "Fraction of GPU memory above which sort_merge_mode = 'auto' takes the windowed path (0 = "
    "derive from the device's GPU memory size; otherwise in (0, 1])",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.sort_merge_one_shot_max_fraction),
    SetSortMergeOneShotMaxFraction);
  config.AddExtensionOption(
    "sort_merge_max_fan_in",
    "Most sorted runs one merge task reads; a partition with more runs is merged in passes (at "
    "least 2)",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.sort_merge_max_fan_in),
    SetSortMergeMaxFanIn);
  config.AddExtensionOption(
    "sort_merge_disabled_rules",
    "Bit set of merge sizing and planning rules to switch off, for measuring each one (0 = all in "
    "force; default 64): 1 Huffman pass plan, 2 budget floor, 4 budget per open partition, 8 "
    "in-place reservation, 16 output-sized rounds, 32 row-count guard, 64 one-shot cold-start "
    "estimate, 128 single-run passthrough, 256 STRING slot estimate, 512 one-shot fit",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.sort_merge_disabled_rules),
    SetSortMergeDisabledRules);

  // Add in config options for the local sort of ORDER BY
  config.AddExtensionOption(
    "sort_key_encoding",
    "Whether the local sort of ORDER BY orders string keys and multi-column keys by radix sorts "
    "over an encoding of the keys instead of cuDF's comparison sort (false: for A/B comparison)",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.sort_key_encoding),
    SetSortKeyEncoding);

  config.AddExtensionOption(
    "sort_coalesce_runs",
    "Sort groups of input batches as one run each in ORDER BY, so each range partition receives "
    "few large sorted runs instead of one per input batch",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.sort_coalesce_runs),
    SetSortCoalesceRuns);

  config.AddExtensionOption(
    "sort_coalesce_memory_fraction",
    "Share of one GPU's memory for the inputs of concurrently running local sorts: one coalesced "
    "run is at most this fraction of the GPU divided by sort_coalesce_concurrent_runs (in (0, 1])",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.sort_coalesce_memory_fraction),
    SetSortCoalesceMemoryFraction);

  config.AddExtensionOption(
    "sort_coalesce_concurrent_runs",
    "Full ORDER BY runs one GPU sorts at the same time (0 = one per GPU executor thread, with no "
    "bound on the sorts running at once)",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.sort_coalesce_concurrent_runs),
    SetSortCoalesceConcurrentRuns);

  config.AddExtensionOption(
    "sort_input_backpressure",
    "Schedule a coalescing local sort and the range partitioning of ORDER BY ahead of the tasks "
    "producing their input, and hold that producer back while input waits",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.sort_input_backpressure),
    SetSortInputBackpressure);

  config.AddExtensionOption("sort_coalesce_string_keys",
                            "Coalesce ORDER BY runs also when a sort key is a string (applies "
                            "only while sort_key_encoding is on)",
                            LogicalType::BOOLEAN,
                            Value::BOOLEAN(operator_defaults.sort_coalesce_string_keys),
                            SetSortCoalesceStringKeys);

  config.AddExtensionOption(
    "sort_partition_auto_sizing",
    "Choose the number of sort ranges of an ORDER BY from the GPU memory limit and the merge "
    "route (false = from the GPU memory free when the range boundaries are chosen)",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.sort_partition_auto_sizing),
    SetSortPartitionAutoSizing);

  // Logging configuration
  config.AddExtensionOption("sirius_log_backend",
                            "Logging backend for Sirius (duckdb, spdlog, noop)",
                            LogicalType::VARCHAR,
                            Value(Config::LOG_BACKEND),
                            SetLogBackend);
  config.AddExtensionOption("sirius_log_level",
                            "Log level for Sirius (trace, debug, info, warn, error, critical, off)",
                            LogicalType::VARCHAR,
                            Value(Config::LOG_LEVEL),
                            SetLogLevel);
  config.AddExtensionOption("sirius_log_dir",
                            "Directory for Sirius log files",
                            LogicalType::VARCHAR,
                            Value(Config::LOG_DIR),
                            SetLogDir);
  config.AddExtensionOption("sirius_log_flush_seconds",
                            "Interval in seconds between automatic log flushes (0 disables)",
                            LogicalType::INTEGER,
                            Value::INTEGER(Config::LOG_FLUSH_SECONDS),
                            SetLogFlushSeconds);

  add_sirius_option(config,
                    option_visibility::distributed,
                    "sirius_exchange_peers",
                    "Distributed execution: host:port of every worker's exchange listener, "
                    "comma-separated in worker order; empty runs in one process",
                    LogicalType::VARCHAR,
                    Value(""),
                    SetExchangePeers);
  add_sirius_option(config,
                    option_visibility::distributed,
                    "sirius_exchange_worker",
                    "Distributed execution: this process's position in sirius_exchange_peers",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0),
                    SetExchangeWorker);
  add_sirius_option(
    config,
    option_visibility::distributed,
    "sirius_exchange_host_staging",
    "Distributed execution: how the exchange's writes reach a peer; auto and never take the "
    "NVLink fabric first where it reaches (sirius_exchange_mnnvl). auto: over TCP lanes to "
    "workers on other hosts, and through a pinned shared-memory mirror to same-host GPUs without "
    "peer access, or, from a GPU without NVLink on a host of more than two workers, to same-host "
    "peers that keep a mirror; always: the mirror for every same-host peer; never: NIXL to "
    "every peer; remote: TCP lanes to every peer. Same on every worker; set before "
    "sirius_exchange_worker, which connects",
    LogicalType::VARCHAR,
    Value("auto"),
    SetExchangeHostStaging);
  add_sirius_option(
    config,
    option_visibility::distributed,
    "sirius_exchange_mnnvl",
    "Distributed execution: auto, require or off put the exchange's rings in fabric memory, so "
    "that GPUs on other nodes of the NVLink domain write them over NVLink. auto falls back to "
    "cudaMalloc with a warning; require fails instead. Same on every worker; set before "
    "sirius_exchange_worker",
    LogicalType::VARCHAR,
    Value("auto"),
    SetExchangeMnnvl);
  add_sirius_option(
    config,
    option_visibility::distributed,
    "sirius_exchange_frame_bytes",
    "Distributed execution: the exchange's frame size in bytes; one write covers up to half of "
    "the smaller of a peer's receive frames and the send frames (one frame over TCP lanes). Same "
    "on every worker; set before sirius_exchange_worker",
    LogicalType::UBIGINT,
    Value::UBIGINT(8ull << 20),
    SetExchangeFrameBytes);
  add_sirius_option(
    config,
    option_visibility::distributed,
    "sirius_exchange_send_frames",
    "Distributed execution: send frames, shared by all peers; they bound the bytes in flight. "
    "Same on every worker; set before sirius_exchange_worker",
    LogicalType::UBIGINT,
    Value::UBIGINT(16),
    SetExchangeSendFrames);
  add_sirius_option(
    config,
    option_visibility::distributed,
    "sirius_exchange_tcp_lanes",
    "Distributed execution: TCP lanes (connections, each with its own thread) per worker to "
    "workers "
    "on other hosts; 0 shares 16 among the workers on this host. Set before sirius_exchange_worker",
    LogicalType::UBIGINT,
    Value::UBIGINT(0),
    SetExchangeTcpLanes);
  add_sirius_option(
    config,
    option_visibility::distributed,
    "sirius_exchange_recv_frames_per_peer",
    "Distributed execution: receive frames (credits) each peer may fill; GPU memory grows with "
    "it times the peers, and a TCP lane carries one. Same on every worker; set before "
    "sirius_exchange_worker",
    LogicalType::UBIGINT,
    Value::UBIGINT(8),
    SetExchangeRecvFramesPerPeer);
  add_sirius_option(config,
                    option_visibility::distributed,
                    "sirius_distributed_query_id",
                    "Distributed execution: number of the next distributed query, set by "
                    "a gateway; must increase. 0 numbers queries per process",
                    LogicalType::UBIGINT,
                    Value::UBIGINT(0),
                    SetDistributedQueryId);

  config.AddExtensionOption("hash_partition_bytes",
                            "Target size in bytes per hash partition",
                            LogicalType::UBIGINT,
                            Value::UBIGINT(operator_defaults.hash_partition_bytes),
                            SetHashPartitionBytes);

  config.AddExtensionOption("sort_sample_bytes",
                            "Bytes of sorted input to see before choosing sort range boundaries "
                            "(0 = all input; one scan batch for a sort whose rows are exchanged "
                            "between workers)",
                            LogicalType::UBIGINT,
                            Value::UBIGINT(operator_defaults.sort_sample_bytes),
                            SetSortSampleBytes);

  config.AddExtensionOption("max_build_hash_table_bytes",
                            "Maximum per-GPU estimated BUILD_PROBE hash-table bytes (measured "
                            "build rows x 16 B) for a hash join to build a reusable hash table "
                            "(i.e. BUILD_PROBE mode)",
                            LogicalType::UBIGINT,
                            Value::UBIGINT(operator_defaults.max_build_hash_table_bytes),
                            SetMaxBuildHashTableBytes);

  config.AddExtensionOption(
    "max_build_probe_resident_bytes",
    "Maximum per-GPU decoded folded build-side bytes a BUILD_PROBE hash join may "
    "keep GPU-resident (un-spillable) for the whole probe stream",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.max_build_probe_resident_bytes),
    SetMaxBuildProbeResidentBytes);

  config.AddExtensionOption("max_broadcast_join_size",
                            "Maximum build-side size in bytes for a broadcast join, where the "
                            "(small) build table is replicated to every GPU instead of "
                            "hash-partitioned across GPUs",
                            LogicalType::UBIGINT,
                            Value::UBIGINT(operator_defaults.max_broadcast_join_size),
                            SetMaxBroadcastJoinSize);

  config.AddExtensionOption(
    "mark_join_build_switch_ratio",
    "For STANDARD-mode MARK joins, build on the left/output side via cudf::mark_join when the "
    "right (probe) side has at least this many times more rows than the left side (0 disables). "
    "Hardware-dependent — recalibrate per GPU.",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.mark_join_build_switch_ratio),
    SetMarkJoinBuildSwitchRatio);

  config.AddExtensionOption(
    "gpu_execution",
    "Whether to transparently intercept SQL queries and execute them on GPU",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(true),
    SetEnableGpuExecution);

#ifdef SIRIUS_WITH_MELD_UNITS
  sirius::meld::add_meld_units_option(config);
#endif
  config.AddExtensionOption(
    "pin_table_compression",
    "Default for pin_table calls that omit the compression named "
    "parameter. Enabled by default; automatically selects plans when no table plan is supplied",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(compression_defaults.enable_pin_table_compression),
    SetEnablePinTableCompression);

  config.AddExtensionOption(
    "spill_compression",
    "Store batches spilled to the host or disk tier Simpatico-compressed, and decode them on "
    "their way back to the GPU. Applies to the whole process, not just this session",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(compression_defaults.enable_spill_compression),
    SetEnableSpillCompression);

  config.AddExtensionOption(
    "pin_table_input_compression_plan_dir",
    "Directory containing per-table Simpatico plan files for pin_table compression. "
    "Files are named '<table_name>.<ext>'; their contents are the multi-column plan DSL. "
    "A readable, nonempty matching file overrides automatic plan selection. "
    "An empty directory setting or missing file uses the spill-selection heuristic; "
    "a selected plan that does not cover pinned columns leaves the pin uncompressed. "
    "No effect on spill compression.",
    LogicalType::VARCHAR,
    Value(compression_defaults.input_plan_dir),
    SetPinTableInputCompressionPlanDir);

  config.AddExtensionOption(
    "pin_table_compression_min_batch_size_bytes",
    "Minimum uncompressed batch size in bytes below which active pin_table compression is skipped; "
    "applies to automatic plans and explicit table plans when compression is enabled",
    LogicalType::UBIGINT,
    Value::UBIGINT(compression_defaults.min_batch_size_bytes),
    SetPinTableCompressionMinBatchSizeBytes);

  config.AddExtensionOption(
    "pin_table_compression_max_compressed_fraction",
    "Discard the compressed form and pin uncompressed when the compressed size exceeds this "
    "finite, non-negative fraction of the batch's original size (values above 1 permit "
    "expansion); applies to automatic plans and explicit table plans when compression is enabled",
    LogicalType::DOUBLE,
    Value::DOUBLE(compression_defaults.max_compressed_fraction),
    SetPinTableCompressionMaxCompressedFraction);

  config.AddExtensionOption(
    "pin_table_compression_min_table_device_fraction",
    "Select compression plans automatically for a GPU-tier pin only when its uncompressed size "
    "is at least this finite, non-negative fraction of its GPUs' memory, and pin a smaller one "
    "uncompressed; host pins are not gated; 0 disables the gate",
    LogicalType::DOUBLE,
    Value::DOUBLE(compression_defaults.min_table_device_fraction),
    SetPinTableCompressionMinTableDeviceFraction);

  config.AddExtensionOption(
    "pin_table_prove_unique_keys",
    "Prove pinned parquet columns distinct at pin time, and let joins whose build key was proven "
    "distinct take the single-pass distinct hash join, as for a PRIMARY KEY",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.prove_unique_keys),
    SetPinTableProveUniqueKeys);

  config.AddExtensionOption(
    "pin_table_unique_exact_max_bytes",
    "Cap in bytes on one column in pin_table's exact uniqueness check (a sort of the whole column; "
    "peak GPU use is about three times the cap). 0 = 10% of the GPU memory space capacity",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.unique_exact_max_bytes),
    SetPinTableUniqueExactMaxBytes);

  config.AddExtensionOption(
    "iceberg_equality_key_bounds_max_bytes",
    "Host bytes of Iceberg equality-delete key bounds one scan's plan keeps; a plan that would "
    "keep more prunes no delete file. 0 turns the pruning off",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.iceberg_equality_key_bounds_max_bytes),
    SetIcebergEqualityKeyBoundsMaxBytes);

  config.AddExtensionOption(
    "iceberg_equality_key_bounds_max_comparisons",
    "Times one plan compares the bounds of a key between an Iceberg equality-delete file and a "
    "data file; past it delete files stay on the lists they were not compared for. 0 turns the "
    "pruning off",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.iceberg_equality_key_bounds_max_comparisons),
    SetIcebergEqualityKeyBoundsMaxComparisons);

  config.AddExtensionOption(
    "iceberg_equality_key_bound_max_length",
    "Longest Iceberg equality-delete key bound, in bytes, a plan keeps and compares; a longer "
    "one counts as not recorded. 0 turns the pruning off",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.iceberg_equality_key_bound_max_length),
    SetIcebergEqualityKeyBoundMaxLength);

  config.AddExtensionOption(
    "iceberg_position_delete_max_files",
    "Maximum Iceberg position-delete files per batch, subject to DuckDB's thread and file limits",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.iceberg_position_delete_max_files),
    SetIcebergPositionDeleteMaxFiles);

  add_sirius_option(
    config,
    option_visibility::internal,
    "enable_dynamic_filter_multi_partition",
    "Enable Bloom accumulation for eligible non-broadcast hash builds with more than one "
    "partition; requires enable_dynamic_filter",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_dynamic_filter_multi_partition),
    SetEnableDynamicFilterMultiPartition);

  config.AddExtensionOption(
    "dynamic_filter_domain_coverage_threshold",
    "Skip publishing a key's dynamic filters when the hash-join build covers at least this "
    "fraction of the key's domain; values above 1.0 disable the gate",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.dynamic_filter_domain_coverage_threshold),
    SetDynamicFilterDomainCoverageThreshold);

  config.AddExtensionOption(
    "dynamic_filter_inlist_max_l2_fraction",
    "Maximum estimated cuco-set size for the exact hash IN-list dynamic filter, as a fraction of "
    "the smallest probe-GPU L2 cache, in [0, 1]; larger sets publish a Bloom filter, 0 always "
    "publishes the Bloom when supported, and 1.0 reproduces the legacy L2-fit rule",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.dynamic_filter_inlist_max_l2_fraction),
    SetDynamicFilterInlistMaxL2Fraction);

  config.AddExtensionOption(
    "dynamic_filter_keep_threshold",
    "Disable a probe scan's post-decode dynamic filtering once a measured split keeps more than "
    "this fraction of its rows (too unselective to repay the mask kernel); in [0.0, 1.0], 1.0 "
    "keeps filtering always on",
    LogicalType::DOUBLE,
    Value::DOUBLE(operator_defaults.dynamic_filter_keep_threshold),
    SetDynamicFilterKeepThreshold);

  // Default from the YAML-loaded params, so a sirius.yaml value is what connections inherit.
  config.AddExtensionOption(
    "enable_compressed_materialization",
    "Keep eligible integer and fixed-point DECIMAL columns in value-preserving narrow cuDF "
    "carriers selected from exact pin-time bounds; restore native carriers at type-sensitive "
    "boundaries (on by default)",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_compressed_materialization),
    SetEnableCompressedMaterialization);

  config.AddExtensionOption(
    "enable_dictionary_carrier",
    "Keep dictionary-encoded VARCHAR columns (Simpatico pins, Parquet, DuckDB-native storage) as "
    "DICTIONARY32 carriers past the scan, so grouped aggregates group on the codes (off by "
    "default)",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_dictionary_carrier),
    SetEnableDictionaryCarrier);

  config.AddExtensionOption(
    "admission_bytes_per_gpu",
    "Target projected input bytes per GPU at admission; 0 disables the estimate and "
    "leaves the allocation to topology.gpus_per_query",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.admission_bytes_per_gpu),
    SetAdmissionBytesPerGpu);

  config.AddExtensionOption(
    "avg_variable_column_bytes",
    "Per-row width assumed for variable-width columns (VARCHAR, LIST, STRUCT) when "
    "estimating input bytes; must be greater than zero",
    LogicalType::UBIGINT,
    Value::UBIGINT(operator_defaults.avg_variable_column_bytes),
    SetAvgVariableColumnBytes);

  config.AddExtensionOption(
    "enable_runtime_size_estimation",
    "Let a grouped aggregation's PARTITION size itself from a projected input total instead of "
    "waiting for its whole input, turning that hard barrier into a partial one. Off by default",
    LogicalType::BOOLEAN,
    Value::BOOLEAN(operator_defaults.enable_runtime_size_estimation),
    SetEnableRuntimeSizeEstimation);
}

// Publish the transparent optimizer mask once at extension load, unioned
// into any user-preset entries. DBConfig::options.disabled_optimizers is
// DB-global and read locklessly by every connection's optimizer, so the old
// per-query save/modify/restore was an unprotected concurrent write.
// Supported precondition: LOAD runs while the DatabaseInstance is quiescent
// (existing connections may exist, but no concurrent queries, optimizer runs
// or config changes). A later user SET replacing the set is likewise a
// serial, quiescent override — concurrent optimizer runs while it changes
// are unsupported; transparent execution then falls back to CPU on the
// affected plan shapes instead of re-inserting.
// Tells the sirius loader that the runtime initialized, so transparent execution is active. The
// loader looks the key up by name.
struct SiriusRuntimeReady : ObjectCacheEntry {
  static constexpr char const* KEY = "sirius_runtime_ready";
  std::string GetObjectType() override { return KEY; }
  optional_idx GetEstimatedCacheMemory() const override { return optional_idx(); }
};

static void publish_transparent_optimizer_mask(DBConfig& config)
{
  auto& live = config.options.disabled_optimizers;
  // Build the UNION on a local copy and publish with a single no-throw swap:
  // an allocation failure mid-insert must not leave a partial mask behind
  // (exception-atomic publication).
  auto updated = live;
  // The InClauseRewriter converts large IN clauses into a mark join against a
  // ColumnDataCollection; COMPRESSED_MATERIALIZATION introduces DuckDB-internal
  // compressed shapes — neither is executable by the rebind path.
  updated.insert(OptimizerType::IN_CLAUSE);
  updated.insert(OptimizerType::COMPRESSED_MATERIALIZATION);
  updated.insert(sirius::planner::unsupported_optimizers.begin(),
                 sirius::planner::unsupported_optimizers.end());
  // LATE_MATERIALIZATION rewrites `ORDER BY ... LIMIT N` over a scan into a
  // self-RIGHT_SEMI_JOIN keyed on parquet virtual columns the Sirius scan path
  // drops (src/op/scan/scan_plan.cpp), so the join's key columns would not
  // exist at runtime. See PR #732 comment 3242605041.
  updated.insert(OptimizerType::LATE_MATERIALIZATION);
  live.swap(updated);
}

// CUDA 12.8+ builds call cudaMemcpyBatchAsync, which older drivers lack. Keep this guard in sync
// with the `CUDART_VERSION >= 12080` batch-copy paths (device_transfer.cpp,
// duckdb_native_decoder.cpp, spill_chunked_converters.cpp). The sirius loader checks this too,
// but a backend loaded directly bypasses it.
static void check_cuda_driver_version()
{
#if CUDART_VERSION >= 12080 && CUDART_VERSION < 13000
  int version = 0;
  if (cudaDriverGetVersion(&version) != cudaSuccess || version == 0) {
    throw InvalidInputException(
      "Sirius requires an NVIDIA driver supporting CUDA 12.8 or newer: no driver found");
  }
  if (version < 12080) {
    throw InvalidInputException(
      "Sirius requires an NVIDIA driver supporting CUDA 12.8 or newer: reported CUDA version %d.%d",
      version / 1000,
      (version % 1000) / 10);
  }
#endif
}

static void LoadInternal(ExtensionLoader& loader)
{
  logging_load_transaction logging_transaction;
  sirius::util::install_segfault_backtrace_handler();

  auto& db     = loader.GetDatabaseInstance();
  auto& config = DBConfig::GetConfig(db);

  // DuckDB may run LOAD on a worker it pinned to one core. The configuration plans CPU
  // placement from the calling thread's mask and every Sirius thread inherits it, so read the
  // configuration and start the runtime with the process's affinity instead.
  sirius::exec::scoped_process_affinity const process_affinity;

  // SIRIUS_DISABLE means: no Sirius runtime initialization and no mask
  // publication (the extension binary itself may still be loaded).
  auto callback              = make_shared_ptr<duckdb::SiriusContextExtensionCallback>(&db);
  auto* callback_ptr         = callback.get();
  bool const sirius_disabled = callback_ptr->is_disabled();

  if (!sirius_disabled) {
    check_cuda_driver_version();
    // Config parsing above must remain NVTX-free. initialize_context creates Quent
    // before resolving hardware or constructing any instrumented runtime objects.
    callback_ptr->initialize_context();
  }
  config.GetCallbackManager().Register(std::move(callback));

  // The callback constructor above already read sirius.yaml, so its params are the defaults the
  // per-connection options register with.
  SiriusRegistration::InitialGPUConfigs(
    config, callback_ptr->get_operator_defaults(), callback_ptr->get_compression_defaults());
  SiriusRegistration::RegisterGPUFunctions(db);
  if (!sirius_disabled) { sirius::planner::register_scan_source_callbacks(db); }

  // SIRIUS_S3 is Sirius's S3 secret type. Registering it here lets clients use
  // CREATE SECRET without installing DuckDB's httpfs extension.
  sirius::io::s3::register_sirius_s3_secret(SecretManager::Get(db));

  // Register the s3:// FileSystem so DuckDB's native read_parquet('s3://') binds
  // by reading the parquet footer through Sirius's routed REST ioctx. This makes
  // the transparent form work — SET gpu_execution=true; SELECT ... FROM
  // read_parquet('s3://...') — with the captured scan run on GPU. sirius_httpfs
  // is read-only and GPU-only: it serves the bind-time footer read, never a CPU
  // data path (a query that reads s3:// and fails on GPU still surfaces a clear
  // "S3 CPU fallback is not supported" error; local reads fall back to CPU).
  db.GetFileSystem().RegisterSubSystem(make_uniq<sirius::io::s3::sirius_httpfs>());

  // Register optimizer extension for transparent GPU execution. The post-hook
  // captures the optimized plan; the pre-hook classifies the query while every
  // scan is still in the plan. (The optimizer mask
  // an earlier pre-hook used to write per query is published once at load — see
  // publish_transparent_optimizer_mask above.)
  OptimizerExtension opt_ext;
  opt_ext.pre_optimize_function = sirius::transparent::sirius_pre_optimizer_hook;
  opt_ext.optimize_function     = sirius::transparent::sirius_optimizer_hook;
  OptimizerExtension::Register(config, std::move(opt_ext));

  // Register SiriusContext on connections that were opened before the extension
  // was loaded (e.g. when loaded via LOAD in Python or the CLI).
  for (auto& ctx : ConnectionManager::Get(db).GetConnectionList()) {
    callback_ptr->OnConnectionOpened(*ctx);
  }

  // Publish the optimizer mask last, only after every initialization step
  // above succeeded, so a failed load leaves no mask behind. SIRIUS_DISABLE
  // means no Sirius runtime initialization and no mask publication (the
  // extension binary itself may still be loaded).
  if (!sirius_disabled) {
    publish_transparent_optimizer_mask(config);
    db.GetObjectCache().Put(SiriusRuntimeReady::KEY, make_shared_ptr<SiriusRuntimeReady>());
  }
  logging_transaction.commit();
}

}  // namespace duckdb

namespace sirius {

void register_duckdb_extension(duckdb::ExtensionLoader& loader) { duckdb::LoadInternal(loader); }

}  // namespace sirius
