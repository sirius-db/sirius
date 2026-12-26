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

#include "sirius_context.hpp"

#include "compression/spill_compression.hpp"
#include "config.hpp"
#include "cucascade/memory/memory_reservation_manager.hpp"
#include "cuda/gpu_completion.hpp"
#include "data/sirius_converter_registry.hpp"
#include "data/spill_io_stats.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry.hpp"
#include "duckdb/common/helper.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/planner.hpp"
#include "exchange/distributed_session.hpp"
#include "exchange/exchange_runtime.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/worker_control.hpp"
#include "exec/stream_bind_catalog.hpp"
#include "exec/thread_util.hpp"
#include "helper/transaction_utils.hpp"
#include "log/duckdb_sink.hpp"
#include "log/logging.hpp"
#include "log/noop_sink.hpp"
#include "log/spdlog_owning_sink.hpp"
#include "memory/numa_small_pinned_mr.hpp"
#include "memory/resource_ref_utils.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "memory/topology_index.hpp"
#include "op/discard_copy_function.hpp"
#include "planner/distributed_plan.hpp"
#include "planner/paimon_connector.hpp"
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "planner/paimon_resources.hpp"
#endif
#include "planner/paimon_sql.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "sirius/exception.hpp"
#include "sirius_sql_rewrite.hpp"
#include "transparent/connection_provenance.hpp"
#include "transparent/gpu_plan_validation.hpp"
#include "transparent/physical_sirius_execution.hpp"
#include "transparent/plan_source_policy.hpp"
#include "transparent/read_view_registry.hpp"
#include "transparent/sirius_optimizer_extension.hpp"
#include "util/duckdb_error_message.hpp"
#include "util/scoped_process_affinity.hpp"
#include "vss/cuvs_index_cache.hpp"

#include <cudf/utilities/pinned_memory.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <cucascade/cudf/disk_io_context.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/memory/small_pinned_host_memory_resource.hpp>
#include <duckdb/common/allocator.hpp>
#include <duckdb/common/enums/prepared_statement_mode.hpp>
#include <duckdb/common/string_util.hpp>
#include <duckdb/execution/execution_context.hpp>
#include <duckdb/execution/executor.hpp>
#include <duckdb/execution/operator/helper/physical_execute.hpp>
#include <duckdb/execution/operator/helper/physical_prepare.hpp>
#include <duckdb/execution/operator/helper/physical_result_collector.hpp>
#include <duckdb/execution/operator/persistent/physical_copy_to_file.hpp>
#include <duckdb/execution/operator/persistent/physical_insert.hpp>
#include <duckdb/execution/operator/persistent/physical_merge_into.hpp>
#include <duckdb/execution/operator/persistent/physical_update.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/main/connection.hpp>
#include <duckdb/parallel/pipeline.hpp>
#include <duckdb/transaction/meta_transaction.hpp>
#include <unistd.h>  // for isatty/fileno

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdio>   // for fprintf/fileno (fallback banner)
#include <cstdlib>  // for std::getenv
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace duckdb {

namespace {

static constexpr std::string_view CONFIG_FILE_NAME     = "sirius.yaml";
static constexpr std::string_view CONFIG_FILE_DIR      = ".sirius";
static constexpr std::string_view CONFIG_FILE_ENV_NAME = "SIRIUS_CONFIG_FILE";
/// Where 1 (or true, on, yes) in SIRIUS_WRITE_EFFECTIVE_CONFIG writes the configuration Sirius
/// runs with, under ~/.sirius.
static constexpr std::string_view EFFECTIVE_CONFIG_FILE_NAME = "effective_config.yaml";
/// Unset, empty or 0 (false, off, no): Sirius writes no effective configuration. 1 (true, on,
/// yes): ~/.sirius/effective_config.yaml. Any other value is the path to write it to.
static constexpr std::string_view EFFECTIVE_CONFIG_ENV_NAME = "SIRIUS_WRITE_EFFECTIVE_CONFIG";

optional_ptr<TableCatalogEntry> find_update_target(PhysicalOperator const& op)
{
  switch (op.type) {
    case PhysicalOperatorType::UPDATE: return &op.Cast<PhysicalUpdate>().tableref;
    case PhysicalOperatorType::INSERT: {
      auto const& insert = op.Cast<PhysicalInsert>();
      if (insert.action_type == OnConflictAction::UPDATE && insert.insert_table) {
        return insert.insert_table.get_mutable();
      }
      break;
    }
    case PhysicalOperatorType::MERGE_INTO: {
      auto const& merge = op.Cast<PhysicalMergeInto>();
      for (auto const& action : merge.actions) {
        if (action->action_type == MergeActionType::MERGE_UPDATE && action->op) {
          return find_update_target(*action->op);
        }
      }
      break;
    }
    default: break;
  }
  for (auto const& child : op.GetChildren()) {
    if (auto target = find_update_target(child.get())) { return target; }
  }
  return nullptr;
}

/// Find the pin for this table incarnation. A recreated same-name table does not match.
std::optional<std::string> pinned_name_for_table(
  sirius::scan_manager::sirius_scan_manager const& scan_manager, TableCatalogEntry& table)
{
  if (!table.IsDuckTable()) { return std::nullopt; }
  sirius::duckdb_table_identity const identity{table.oid,
                                               table.GetStorage().GetRowGroupCollection()};
  std::optional<std::string> result;
  scan_manager.visit_pinned_entries([&](std::string_view name, auto const& entry) {
    if (!entry.cache_info.matches_duckdb_table(table.ParentCatalog().GetName().GetIdentifierName(),
                                               table.ParentSchema().name.GetIdentifierName(),
                                               table.name.GetIdentifierName(),
                                               identity)) {
      return true;
    }
    result = name;
    return false;
  });
  return result;
}

void reject_update_to_pinned_table(SiriusContext& sirius_context,
                                   ClientContext& context,
                                   PreparedStatementData& prepared)
{
  switch (prepared.statement_type) {
    case StatementType::UPDATE_STATEMENT:
    case StatementType::INSERT_STATEMENT:
    case StatementType::MERGE_INTO_STATEMENT:
    case StatementType::EXECUTE_STATEMENT: break;
    default: return;
  }
  if (!prepared.physical_plan) { return; }
  auto target = find_update_target(prepared.physical_plan->Root());
  if (!target) { return; }

  auto connection_state = get_sirius_connection_state(context);
  if (!connection_state) {
    throw InternalException("Sirius connection state is unavailable while guarding UPDATE");
  }

  sirius::exec::query_admission::permit update_guard;
  if (!connection_state->has_pinned_update_guard()) {
    update_guard = sirius_context.acquire_pinned_update_guard(context);
  }
  {
    auto pinned_name = pinned_name_for_table(sirius_context.get_scan_manager(), *target);
    if (pinned_name) {
      throw InvalidInputException(
        "Sirius does not support UPDATE on pinned DuckDB table '%s'. Run CALL "
        "unpin_table('%s') before updating it",
        target->name.GetIdentifierName(),
        *pinned_name);
    }
  }

  if (update_guard) { connection_state->set_pinned_update_guard(std::move(update_guard)); }
}

/// Resolve the config file path. Search order:
///   1. SIRIUS_CONFIG_FILE environment variable (explicit path)
///   2. ./sirius.yaml in the current working directory
///   3. ~/.sirius/sirius.yaml in the user's home directory
/// $HOME/.sirius, or std::nullopt when HOME is unset or not an absolute path (an empty HOME
/// would otherwise resolve against the working directory).
std::optional<std::filesystem::path> sirius_home_dir()
{
  const char* home = std::getenv("HOME");
  if (home == nullptr) { return std::nullopt; }
  std::filesystem::path dir(home);
  if (!dir.is_absolute()) { return std::nullopt; }
  return dir / std::string(CONFIG_FILE_DIR);
}

/// Returns std::nullopt if none of the candidates exist.
std::optional<std::string> get_config_file_path()
{
  // 1. Explicit env var — return as-is (caller checks existence)
  const char* env = std::getenv(std::string(CONFIG_FILE_ENV_NAME).c_str());
  if (env != nullptr) { return std::string(env); }

  // 2. Current working directory
  auto cwd_path = std::filesystem::current_path() / std::string(CONFIG_FILE_NAME);
  if (std::filesystem::exists(cwd_path)) { return cwd_path.string(); }

  // 3. Home directory
  if (auto const dir = sirius_home_dir()) {
    auto home_path = *dir / std::string(CONFIG_FILE_NAME);
    if (std::filesystem::exists(home_path)) { return home_path.string(); }
  }

  return std::nullopt;
}

/// Record what Sirius runs with where SIRIUS_WRITE_EFFECTIVE_CONFIG asks; nothing when it is
/// unset. A failure to write is logged, never fatal.
void write_effective_config_file(const sirius::sirius_config& resolved,
                                 const sirius::config::user_config& user)
{
  auto const* write = std::getenv(std::string(EFFECTIVE_CONFIG_ENV_NAME).c_str());
  if (write == nullptr) { return; }
  std::string value(write);
  std::ranges::transform(value, value.begin(), [](unsigned char c) { return std::tolower(c); });
  if (value.empty() || value == "0" || value == "false" || value == "off" || value == "no") {
    return;
  }
  std::filesystem::path path;
  if (value != "1" && value != "true" && value != "on" && value != "yes") { path = write; }
  if (path.empty()) {
    auto const dir = sirius_home_dir();
    if (!dir) {
      SIRIUS_LOG_INFO("HOME is not an absolute path; not writing the effective configuration");
      return;
    }
    path = *dir / std::string(EFFECTIVE_CONFIG_FILE_NAME);
  }
  try {
    sirius::write_effective_config(path, resolved, user);
    SIRIUS_LOG_INFO("Wrote the effective configuration to {}", path.string());
  } catch (const std::exception& e) {
    SIRIUS_LOG_WARN(
      "Could not write the effective configuration to {}: {}", path.string(), e.what());
  }
}

bool sirius_disabled_by_env()
{
  auto const* value = std::getenv("SIRIUS_DISABLE");
  return value != nullptr && std::string_view{value} != "0";
}

}  // namespace

// ================= sirius_context ================= //

SiriusContext::SiriusContext() = default;

SiriusContext::~SiriusContext() noexcept
{
  release_resources();
  event_publisher_->stop();
}

// Log host and GPU memory pool stats at a labeled point.
// Lets us verify that allocated bytes return to baseline at the end of each
// query — the leak signature is "QueryEnd allocated != QueryBegin allocated".
void SiriusContext::log_pool_stats(std::string_view tag) const
{
  if (!memory_manager_) { return; }

  // Host pinned pool (fixed_size_host_memory_resource).
  for (auto const* space :
       memory_manager_->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST)) {
    auto* fs_mr =
      space->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>();
    if (fs_mr) {
      SIRIUS_LOG_INFO("[host_pool] HOST:{} {} allocated={} bytes peak={} bytes free_blocks={}",
                      space->get_id().device_id,
                      tag,
                      fs_mr->get_total_allocated_bytes(),
                      fs_mr->get_peak_total_allocated_bytes(),
                      fs_mr->get_free_blocks());
    }
  }

  // GPU device memory pools (reservation_aware_resource_adaptor), one line per GPU.
  for (auto const* space :
       memory_manager_->get_memory_spaces_for_tier(cucascade::memory::Tier::GPU)) {
    auto* ra_mr =
      space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    if (!ra_mr) { continue; }
    SIRIUS_LOG_INFO("[gpu_pool] GPU:{} {} allocated={} bytes peak={} bytes reserved={} bytes",
                    space->get_device_id(),
                    tag,
                    ra_mr->get_total_allocated_bytes(),
                    ra_mr->get_peak_total_allocated_bytes(),
                    ra_mr->get_total_reserved_bytes());
  }
}

void SiriusContext::QueryBegin(ClientContext& context)
{
  // Suppress logging for internal connections (e.g. internal metadata lookups).
  if (is_internal_query_active(context)) { return; }

  // Advance the per-connection query ordinal FIRST, before any best-effort
  // observation: even if the SQL capture or logging below fails, the next
  // execution window must see a FRESH ordinal — a stale one would correlate
  // that window to the PREVIOUS query's SQL line instead of standing alone as
  // a window without SQL. next_query_ordinal() is noexcept.
  shared_ptr<SiriusConnectionState> conn_state;
  uint64_t query_ordinal = 0;
  try {
    conn_state = get_sirius_connection_state(context);
  } catch (...) {  // resolution failure: fall through to keyless logging
  }
  if (conn_state) { query_ordinal = conn_state->next_query_ordinal(); }

  // The statement holds the number that a gateway gave its connection, for sirius_worker_cancel:
  // read here, on the connection's own thread.
  auto const number = conn_state && conn_state->operator_overrides
                        ? conn_state->operator_overrides->distributed_query_id
                        : 0;
  if (number != 0 || distributed()) {
    distributed_session_for_use().begin_statement(context.GetConnectionId(), number);
  }

  // Beyond that, QueryBegin holds no lock and mutates no shared state: slot ownership is
  // scope-bound (StandaloneQueryScope/SlotGuard) and the begin mutations run
  // inside the execution window. Everything below is observation only and
  // best-effort; a logging or allocation failure must not fail the query it
  // decorates.
  try {
    auto query = context.GetCurrentQuery();
    // The literals of CREATE SECRET and ATTACH are credentials: log the kind, not the text.
    if (auto const kind = sirius::credential_statement_kind(query); !kind.empty()) {
      query = std::string(kind) + " <text withheld: may hold credentials>";
    }
    // Collapse every run of whitespace (incl. newlines/tabs) to a single space,
    // trim leading/trailing whitespace, and log the full normalized query so
    // log_analysis tools can correlate by SQL text without truncation.
    std::string normalized_query;
    normalized_query.reserve(query.size());
    bool in_ws = true;  // skip leading whitespace
    for (char c : query) {
      bool is_ws = std::isspace(static_cast<unsigned char>(c)) != 0;
      if (is_ws) {
        if (!in_ws) { normalized_query.push_back(' '); }
        in_ws = true;
      } else {
        normalized_query.push_back(c);
        in_ws = false;
      }
    }
    if (!normalized_query.empty() && normalized_query.back() == ' ') {
      normalized_query.pop_back();
    }
    // ONE line carrying both the correlation key and the SQL (two separate lines
    // could interleave with another connection's logging); execution windows and
    // pool lines carry the same instance/connection key. The trailing
    // "SQL: <sql>" form is preserved for log-analyzer text correlation.
    if (conn_state) {
      SIRIUS_LOG_INFO("QueryBegin: instance={} connection={} query={} SQL: {}",
                      static_cast<const void*>(this),
                      conn_state->connection_id(),
                      query_ordinal,
                      normalized_query);
    } else {
      SIRIUS_LOG_INFO("QueryBegin: SQL: {}", normalized_query);
    }
  } catch (...) {  // best-effort observability
  }
}

void SiriusContext::QueryEnd()
{
  // The DuckDB query-end callback releases no slot or repository state: slot ownership is
  // scope-bound and the mandatory cleanup runs inside the execution window
  // (StandaloneQueryScope::finish), before the result is exposed.
}

void SiriusContext::QueryEnd(ClientContext& context)
{
  if (is_internal_query_active(context)) { return; }
  if (auto* session = distributed()) {
    // A SET that was cancelled spends its number, as a describe does: no statement follows, and
    // a cancel that comes late must not reach the connection's next SET.
    auto const connection = context.GetConnectionId();
    session->end_statement(connection,
                           /*spent=*/!session->is_setting(connection) || context.IsInterrupted());
  }
  QueryEnd();
}

void SiriusContext::QueryEnd(ClientContext& context, optional_ptr<ErrorData> error)
{
  // A statement that fails while it holds a gateway's number fails that query on every worker.
  // It may have failed before its query was numbered here (a bind error on this worker only),
  // and a peer would wait for this worker in the all-gather of descriptions. Before the
  // statement ends, while it holds the number; a no-op for a query that already ended.
  if (error && error->HasError() && !is_internal_query_active(context)) {
    try {
      auto* session    = distributed();
      auto const query = session ? session->held(context.GetConnectionId()) : std::nullopt;
      if (auto const service = query ? session->service() : nullptr) {
        service->abort(*query, error->RawMessage());
        // The query may have no window here to retire it, as when its plan was refused.
        service->forget(*query);
      }
    } catch (...) {  // best effort: the statement ends anyway
    }
  }
  QueryEnd(context);
}

bool SiriusContext::is_internal_query_active(ClientContext& context) noexcept
{
  auto conn_state = get_sirius_connection_state(context);
  return conn_state && conn_state->is_internal_query_active();
}

std::optional<sirius::query_id_t> SiriusContext::active_query_for(ClientContext const& outer) const
{
  std::lock_guard lock(window_completions_mutex_);
  for (auto const& [id, window] : active_windows_) {
    if (window.outer == &outer) return window.query_id;
  }
  return std::nullopt;
}

void SiriusContext::InternalQueryGuard::before_transaction_start(ClientContext& outer,
                                                                 AttachedDatabase const& database,
                                                                 bool read_only)
{
  if (read_only) { return; }
  auto ctx = outer.registered_state->Get<SiriusContext>("sirius_state");
  if (!ctx) { return; }
  auto query_id = ctx->active_query_for(outer);
  // Snapshot first: never nest the window mutex with the scan-manager key mutex.
  // This gate enforces transaction ordering, not ClientContext thread safety.
  if (query_id && ctx->get_scan_manager().holds_checkpoint_key(*query_id, database)) {
    throw NotImplementedException(
      "Sirius internal non-read-only transaction start rejected: query/window=%llu "
      "database=%s holds a checkpoint key",
      static_cast<unsigned long long>(sirius::value_of(*query_id)),
      database.GetName());
  }
}

struct SiriusContext::internal_connection::implementation {
  implementation(ClientContext& outer, AttachedDatabase& database, bool read_only)
    : connection(*outer.db), guard(*connection.context)
  {
    if (auto state = get_sirius_connection_state(*connection.context)) {
      state->set_internal_outer(outer.shared_from_this());
    }
    auto result = connection.Query(read_only ? "BEGIN TRANSACTION READ ONLY" : "BEGIN TRANSACTION");
    if (!read_only) {
      if (!result || result->HasError()) {
        throw InvalidInputException("Sirius test internal read-write probe could not start");
      }
      // Component-only probe: BEGIN is lazy, so enter the database manager too.
      // Never expose a writable internal_connection, even to a test caller.
      MetaTransaction::Get(*connection.context).GetTransaction(database);
      throw InvalidInputException(
        "Sirius test internal read-write probe completed; "
        "internal connections must be read-only");
    }
    if (!result || result->HasError()) {
      throw InvalidInputException(
        "Sirius internal connection could not start a read-only transaction: " +
        string(result ? result->GetError() : "null result"));
    }
    if (!connection.context->transaction.HasActiveTransaction() ||
        !MetaTransaction::Get(*connection.context).IsReadOnly()) {
      throw InvalidInputException(
        "Sirius internal connection did not enter a read-only transaction");
    }
    transaction_open = true;
  }

  ~implementation() noexcept
  {
    if (!transaction_open || !connection.context->transaction.HasActiveTransaction()) { return; }
    try {
      auto result = connection.Query("COMMIT");
      if (!result || result->HasError()) { connection.Query("ROLLBACK"); }
    } catch (...) {
      try {
        connection.Query("ROLLBACK");
      } catch (...) {
      }
    }
  }

  unique_ptr<SQLStatement> parse(const string& sql)
  {
    auto& context = *connection.context;
    if (!context.transaction.HasActiveTransaction() ||
        !MetaTransaction::Get(context).IsReadOnly()) {
      throw InvalidInputException("Sirius internal connection lost its read-only transaction");
    }
    Parser parser(context);
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1 ||
        (parser.statements[0]->type != StatementType::SELECT_STATEMENT &&
         parser.statements[0]->type != StatementType::SET_STATEMENT)) {
      throw InvalidInputException("Sirius internal connection accepts one SELECT or SET statement");
    }
    return std::move(parser.statements[0]);
  }

  Connection connection;
  InternalQueryGuard guard;
  bool transaction_open = false;
};

SiriusContext::internal_connection::internal_connection(unique_ptr<implementation> impl) noexcept
  : impl_(std::move(impl))
{
}

SiriusContext::internal_connection::internal_connection(internal_connection&&) noexcept = default;
SiriusContext::internal_connection& SiriusContext::internal_connection::operator=(
  internal_connection&&) noexcept                                   = default;
SiriusContext::internal_connection::~internal_connection() noexcept = default;

unique_ptr<QueryResult> SiriusContext::internal_connection::Query(const string& sql)
{
  return impl_->connection.Query(impl_->parse(sql));
}

unique_ptr<QueryResult> SiriusContext::internal_connection::Submit(const string& sql)
{
  // Keep the same read-only transaction and statement restrictions while the
  // caller drains chunks under this connection's InternalQueryGuard.
  return impl_->connection.Submit(impl_->parse(sql));
}

SiriusContext::internal_connection SiriusContext::open_internal_connection(ClientContext& outer)
{
  bool read_only = true;
  if (auto ctx = outer.registered_state->Get<SiriusContext>("sirius_state")) {
    std::lock_guard lock(ctx->window_completions_mutex_);
    for (auto const& [id, window] : ctx->active_windows_) {
      if (window.outer == &outer) {
        read_only = window.internal_start_read_only;
        break;
      }
    }
  }
  // These lookups inspect the committed database map and search path only; using
  // GetDatabase(outer, name) here could start a transaction before the gate.
  auto database = sirius::helper::find_default_global_database(outer);
  if (!database) {
    throw InvalidInputException("Sirius internal connection target database is unavailable");
  }
  InternalQueryGuard::before_transaction_start(outer, *database, read_only);
  return internal_connection(
    make_uniq<internal_connection::implementation>(outer, *database, read_only));
}

void SiriusContext::observe_native_checkpoint_for_testing(ClientContext& context,
                                                          std::string_view phase,
                                                          uint64_t iteration)
{
  if (!native_checkpoint_hook_for_testing) { return; }
  Value enabled;
  if (context.TryGetCurrentSetting("sirius_test_sync_native_checkpoint", enabled) &&
      !enabled.IsNull() && enabled.GetValue<bool>()) {
    native_checkpoint_hook_for_testing(context, phase, iteration);
  }
}

void SiriusContext::before_cpu_replay_for_testing(ClientContext& context)
{
  Value enabled;
  if (context.TryGetCurrentSetting("sirius_test_sync_cpu_replay", enabled) && !enabled.IsNull() &&
      enabled.GetValue<bool>()) {
    if (!cpu_replay_hook_for_testing)
      throw InvalidInputException("Missing CPU replay test rendezvous");
    cpu_replay_hook_for_testing();
  }
}

void SiriusContext::throw_runtime_unavailable() const
{
  // IS-A ExecutorException: deliberately non-invalidating (INTERNAL/FATAL
  // would invalidate the whole DatabaseInstance and defeat "CPU queries
  // continue"). Typed so entry points can classify it without text matching.
  std::string message =
    "Sirius GPU runtime is unavailable after a mandatory cleanup failure or fatal device error; "
    "CPU execution continues. Restart the process to restore GPU execution.";
  auto cause = query_lifecycle_.runtime_failure_message();
  if (!cause.empty()) message += " First GPU runtime failure: " + cause;
  throw SiriusRuntimeUnavailableException(message);
}

void SiriusContext::retire_query_work(sirius::query_id_t query_id, query_retirement_mode mode)
{
  // Publication must settle before producers stop and queues drain. A snapshot check alone
  // cannot prevent an already-admitted publisher inserting behind a completed drain.
  query_lifecycle_.quiesce_and_wait_for_submissions(query_id);
  if (scan_manager_) { scan_manager_->quiesce(query_id); }

  if (mode == query_retirement_mode::completed && task_scheduler_) {
    task_scheduler_->validate_query_complete(query_id);
  }
  // Creator hints can be redundant at completion. Dispose of them before the work barrier,
  // including on partial initialization where there is no scheduler yet.
  if (task_creator_) { task_creator_->discard_pending_tasks(query_id); }
  if (mode == query_retirement_mode::cancelled && task_scheduler_) {
    task_scheduler_->discard_query_tasks(query_id);
  }
  // The sole query-wide work barrier: includes manager-held tasks, callbacks and spill victims.
  query_lifecycle_.wait_for_work(query_id);
  // The exchange may still hold batches this worker sent, until their last frame is staged; they
  // must be freed before the query's memory is released.
  if (auto* session = distributed()) { session->retire(sirius::value_of(query_id)); }
}

std::size_t SiriusContext::run_mandatory_cleanup(sirius::query_id_t query_id,
                                                 std::string_view end_tag,
                                                 bool inject_failure)
{
  try {
    SIRIUS_LOG_INFO("QueryEnd");
  } catch (...) {
  }
  // Keep completion through resource release. A close failure may arrive during retirement
  // after the query future already delivered an unrelated error.
  auto completion = window_completion(query_id);
  retire_query_work(query_id, query_retirement_mode::cancelled);
  // A query whose own GPU completion is unconfirmed keeps its resources and checkpoint keys.
  // Every other query confirmed its work, so it still releases them and may replay on the CPU.
  if (auto failure = query_lifecycle_.unconfirmed_completion(query_id)) {
    throw std::runtime_error("Sirius retains this query's GPU resources: " +
                             sirius::exec::query_lifecycle_registry::describe(*failure));
  }
  // Finish physical retirement, then retain checkpoint keys if a reader failed to close.
  if (completion) completion->throw_if_preparation_cleanup_failed();
  auto const keys_released = release_query_state(query_id, inject_failure);
  sirius::log::log_noexcept([&] { log_pool_stats(end_tag); });
  return keys_released;
}

std::size_t SiriusContext::release_query_state(sirius::query_id_t query_id, bool inject_failure)
{
  // All asynchronous users have retired. Keep the retained plan alive until scan state is
  // released, since that state borrows its scan operators. Existing readers
  // keep their owners if a retirement barrier throws; no release phase is entered in that case.
  if (task_creator_) { task_creator_->reset(query_id); }

  // Drop THIS query's data repositories, leaving any other in-flight query's untouched.
  // Any batches still present are leaked — operators should have popped everything.
  // Safe to clear after the closed gate and work barrier: no spill borrower can retain a raw
  // data_repository* into this query's manager.
  {
    auto leaked = data_repository_registry_.erase(query_id);
    if (auto completion = window_completion(query_id); completion && completion->has_error()) {
      for (auto const& info : leaked) {
        discarded_speculative_work_.fetch_add(info.count, std::memory_order_relaxed);
      }
    }
    try {
      for (auto const& info : leaked) {
        SIRIUS_LOG_WARN(
          "SiriusContext::release_query_state: query {} operator {} port '{}' still had {} "
          "un-consumed data batch(es) (memory leak).",
          query_id,
          info.operator_id,
          info.port_id,
          info.count);
      }
    } catch (...) {  // best-effort observability
    }
  }

  // Drop scan-manager providers for this query. Repositories are already
  // cleared above, so downstream data_batches that referenced sliced
  // host_data_representation are gone before the providers go away.
  if (inject_failure && scan_manager_ && scan_manager_->checkpoint_key_count(query_id) != 0) {
    throw std::runtime_error("injected checkpoint cleanup failure before scan-manager reset");
  }
  auto const keys_released = scan_manager_ ? scan_manager_->checkpoint_key_count(query_id) : 0;
  if (scan_manager_) { scan_manager_->reset(query_id); }
  query_lifecycle_.release_resources(query_id);

  // task_creator_->reset(query_id) already ran before releasing the plan. That reset is
  // what drops duckdb_scan_task_global_state, which transitively owns a
  // duckdb::DuckTableScanState referencing BufferManager-owned BlockHandles; leaving it alive
  // past the window would release those handles during ~task_creator at DB teardown (~DBConfig
  // fires ~SiriusContext mid-DB destruction), which SIGSEGVs in ~BlockMemory.

  // Every drain has run; the window is over, so forget the query rather than leaving a tombstone
  // that would grow the map for the life of the process.
  query_lifecycle_.close(query_id);
  return keys_released;
}

void SiriusContext::run_mandatory_cleanup_backstop(sirius::query_id_t query_id,
                                                   std::string_view end_tag) noexcept
{
  try {
    (void)run_mandatory_cleanup(query_id, end_tag);
  } catch (std::exception& e) {
    mark_runtime_unavailable();
    drop_query_runtime_state_best_effort(query_id);
    try {
      SIRIUS_LOG_ERROR(
        "Mandatory per-query cleanup failed during unwind; marking the Sirius runtime "
        "unavailable: {}",
        e.what());
    } catch (...) {
    }
  } catch (...) {
    mark_runtime_unavailable();
    drop_query_runtime_state_best_effort(query_id);
    try {
      SIRIUS_LOG_ERROR(
        "Mandatory per-query cleanup failed during unwind (unknown exception); marking the "
        "Sirius runtime unavailable");
    } catch (...) {
    }
  }
}

void SiriusContext::drop_query_runtime_state_best_effort(sirius::query_id_t query_id) noexcept
{
  // Stop borrowers without retrying a partially failed release. Remaining query resources,
  // including checkpoint keys, stay registered until shutdown stops all shared workers.
  try {
    retire_query_work(query_id, query_retirement_mode::cancelled);
  } catch (...) {
    // Health was latched by the caller. Resources remain owned until release_resources().
  }
}

SiriusContext::SlotGuard::SlotGuard(SiriusContext& ctx,
                                    ClientContext& context,
                                    sirius::exec::query_admission::access kind)
  : permit_(ctx.acquire_query_lifecycle_slot(&context, kind))
{
}
SiriusContext::SlotGuard::~SlotGuard() noexcept = default;

struct SiriusContext::WindowRegistration {
  struct ConnectionBinding {
    ConnectionBinding(SiriusContext& runtime, ClientContext& host, sirius::query_id_t id)
      : runtime(runtime), host(host), id(id), state(get_sirius_connection_state(host))
    {
    }

    void attach()
    {
      Value mode;
      if (host.TryGetCurrentSetting("sirius_test_internal_start_mode", mode)) {
        auto value = mode.ToString();
        if (value != "read_only" && value != "read_write")
          throw InvalidInputException(
            "sirius_test_internal_start_mode must be read_only or read_write");
        read_only = value == "read_only";
      }

      attached = true;
      if (state) {
        state->execution_window_active = true;
        state->active_window           = sirius::value_of(id);
      }
      {
        std::lock_guard lock(runtime.window_completions_mutex_);
        runtime.active_windows_.emplace(sirius::value_of(id),
                                        active_execution_window{&host, id, read_only});
      }
      if (state) {
        state->execution_options.reset();
        state->execution_options = query_operator_options(host);
      }
    }

    ~ConnectionBinding() noexcept
    {
      if (!attached) return;
      {
        std::lock_guard lock(runtime.window_completions_mutex_);
        runtime.active_windows_.erase(sirius::value_of(id));
      }
      if (state) {
        state->execution_window_active = false;
        state->active_window           = 0;
        state->execution_options.reset();
      }
    }

    SiriusContext& runtime;
    ClientContext& host;
    sirius::query_id_t id;
    shared_ptr<SiriusConnectionState> state;
    bool read_only = true;
    bool attached  = false;
  };

  WindowRegistration(SiriusContext& ctx,
                     sirius::exec::query_admission::permit permit,
                     std::function<bool()> interrupted)
    : runtime(ctx),
      permit(std::move(permit)),
      id(sirius::make_query_id(static_cast<std::uint32_t>(this->permit.ticket()))),
      completion(std::make_shared<sirius::pipeline::completion_handler>(
        ctx.window_task_counter(), [&ctx, id = id](std::exception_ptr error) {
          ctx.get_query_lifecycle_registry().report_failure(error, id);
          ctx.abort_distributed_query(id, error);
        }))
  {
    completion->interrupted = std::move(interrupted);
  }

  uint64_t bind_host(ClientContext& host)
  {
    binding.emplace(runtime, host, id);
    if (!binding->state) return 0;
    connection_id = binding->state->connection_id();
    query_ordinal = binding->state->current_query_ordinal();
    return std::exchange(binding->state->planned_distributed_query, 0);
  }

  void configure_host(ClientContext& host)
  {
    Value inject;
    inject_cleanup_failure =
      host.TryGetCurrentSetting("sirius_test_inject_checkpoint_cleanup_failure", inject) &&
      !inject.IsNull() && inject.GetValue<bool>();
    completion->injections = sirius::transparent::latch_replay_injections(host);
    if (completion->injections) runtime.record_certification_budget(false, false, 10);
    completion->non_rollbackable_state =
      completion->injections && completion->injections->non_rollbackable_state;
  }

  ~WindowRegistration() noexcept
  {
    if (auto* session = runtime.distributed()) session->forget_window(sirius::value_of(id));
    std::lock_guard lock(runtime.window_completions_mutex_);
    runtime.window_completions_.erase(sirius::value_of(id));
    // The connection binding detaches before the permit releases the slot.
  }

  void log_event(const char* event, const char* outcome) const noexcept
  {
    sirius::log::log_noexcept([&] {
      SIRIUS_LOG_INFO("[window] {} instance={} connection={} window={} query={} outcome={}",
                      event,
                      static_cast<const void*>(&runtime),
                      connection_id,
                      id,
                      query_ordinal,
                      outcome);
    });
  }

  void log_end(const char* outcome, bool opened = true) const noexcept
  {
    // Take once after cleanup (including any best-effort drain), even if INFO is disabled.
    // A failed admission that never opened a window must leave other windows' traffic alone.
    if (opened) {
      auto const spill_io = sirius::spill::io_stats::get().take();
      if (spill_io != sirius::spill::io_totals{}) {
        sirius::log::log_noexcept([&] { SIRIUS_LOG_INFO("[spill_io] {} {}", end_tag, spill_io); });
      }
    }
    log_event("end", outcome);
  }

  void format_tag(char (&tag)[192], const char* event) const noexcept
  {
    std::snprintf(tag,
                  sizeof(tag),
                  "%s instance=%p connection=%llu window=%llu query=%llu",
                  event,
                  static_cast<const void*>(&runtime),
                  static_cast<unsigned long long>(connection_id),
                  static_cast<unsigned long long>(sirius::value_of(id)),
                  static_cast<unsigned long long>(query_ordinal));
  }

  SiriusContext& runtime;
  sirius::exec::query_admission::permit permit;
  sirius::query_id_t id;
  std::shared_ptr<sirius::pipeline::completion_handler> completion;
  std::optional<ConnectionBinding> binding;
  uint64_t connection_id      = 0;
  uint64_t query_ordinal      = 0;
  char end_tag[192]           = {};
  bool inject_cleanup_failure = false;
};

SiriusContext::AdmittedQuery SiriusContext::AdmittedQuery::acquire(
  SiriusContext& runtime, std::function<bool()> interrupted)
{
  runtime.throw_if_not_initialized();
  auto permit =
    runtime.acquire_window_permit(sirius::exec::query_admission::access::query, interrupted);
  return AdmittedQuery(runtime, std::move(permit), std::move(interrupted));
}

SiriusContext::ActiveQuery SiriusContext::AdmittedQuery::open(std::string_view label) &&
{
  return std::move(*this).open(label, nullptr);
}

SiriusContext::StandaloneQueryScope::StandaloneQueryScope(
  SiriusContext& ctx,
  ClientContext& context,
  std::string_view label,
  sirius::exec::query_admission::access kind,
  std::optional<sirius::exec::cancel_token> token)
  : ActiveQuery(
      AdmittedQuery(ctx,
                    ctx.acquire_query_lifecycle_slot(&context, kind, token ? &*token : nullptr),
                    [&context, token]() noexcept {
                      return context.IsInterrupted() || (token && token->cancelled());
                    })
        .open(label, &context))
{
}

SiriusContext::StandaloneQueryScope::StandaloneQueryScope(AdmittedQuery&& admitted,
                                                          ClientContext& context,
                                                          std::string_view label)
  : ActiveQuery(std::move(admitted).open(label, &context))
{
}

SiriusContext::ActiveQuery SiriusContext::AdmittedQuery::open(std::string_view label,
                                                              ClientContext* host) &&
{
  if (!permit_) throw std::logic_error("query admission has already been consumed");
  auto permit = std::move(permit_);
  struct Opening {
    std::unique_ptr<WindowRegistration> registration;
    bool gate_open = false;
    std::exception_ptr failure;
    const char* outcome = "begin_failed";
    ~Opening() noexcept
    {
      if (!registration) return;  // Committed to ActiveQuery.
      auto& window = *registration;
      if (failure) {
        window.runtime.query_lifecycle_.report_failure(failure, window.id);
        if (auto* session = window.runtime.distributed())
          session->fail_window_begin(sirius::value_of(window.id), failure);
      }
      if (gate_open) window.runtime.run_mandatory_cleanup_backstop(window.id, window.end_tag);
      window.log_end(outcome, gate_open);
    }
  } opening{
    std::make_unique<WindowRegistration>(runtime_, std::move(permit), std::move(interrupted_)),
    false,
    {}};
  auto& window       = *opening.registration;
  auto const planned = host ? window.bind_host(*host) : 0;
  char begin_tag[192];
  window.format_tag(begin_tag, "QueryBegin");
  window.format_tag(window.end_tag, "QueryEnd");
  window.log_event("begin", "-");
  try {
    if (planned) {
      if (auto* session = runtime_.distributed())
        session->tie(sirius::value_of(window.id), planned);
    }
    auto check_health = [&] {
      if (runtime_.get_runtime_health() == runtime_health::UNAVAILABLE)
        runtime_.throw_runtime_unavailable();
    };
    check_health();
    // A permit may have been held or transferred between acquisition and open.
    if (window.completion->interrupted && window.completion->interrupted())
      throw InterruptException();
    if (window.binding) {
      try {
        window.configure_host(*host);
        window.binding->attach();
      } catch (...) {
        check_health();
        throw;
      }
    }
    {
      std::lock_guard lock(runtime_.window_completions_mutex_);
      runtime_.window_completions_.emplace(sirius::value_of(window.id), window.completion);
    }
    sirius::log::log_noexcept([&] {
      runtime_.log_pool_stats(begin_tag);
      SIRIUS_LOG_INFO("QueryBegin: {}", label);
    });
    check_health();
    try {
      runtime_.query_lifecycle_.open_query(window.id);
    } catch (sirius::exec::query_lifecycle_registry::runtime_unavailable_error const&) {
      runtime_.throw_runtime_unavailable();
    }
    opening.gate_open = true;
    runtime_.data_repository_registry_.create_for_query(window.id);
    if (runtime_.window_repository_hook_for_testing)
      runtime_.window_repository_hook_for_testing(window.id);
    runtime_.task_creator_->register_query(window.id, runtime_.telemetry_context_);
    return ActiveQuery(std::move(opening.registration));
  } catch (...) {
    opening.failure = std::current_exception();
    try {
      throw;
    } catch (SiriusRuntimeUnavailableException&) {
      opening.outcome = "unavailable";
      throw;
    } catch (InterruptException&) {
      opening.outcome = "interrupted";
      throw;
    } catch (const std::exception& e) {
      throw SiriusBeginWindowFailureException(
        string("Sirius execution-window initialization failed: ") + e.what());
    } catch (...) {
      throw SiriusBeginWindowFailureException(
        "Sirius execution-window initialization failed: unknown exception");
    }
  }
}

SiriusContext::ActiveQuery::ActiveQuery(std::unique_ptr<WindowRegistration> registration) noexcept
  : registration_(std::move(registration))
{
}
SiriusContext::ActiveQuery::ActiveQuery(ActiveQuery&&) noexcept = default;

SiriusContext::WindowRegistration& SiriusContext::ActiveQuery::registration() const
{
  if (!registration_) throw std::logic_error("active query has already been consumed");
  return *registration_;
}

sirius::query_id_t SiriusContext::ActiveQuery::query_id() const { return registration().id; }
SiriusContext& SiriusContext::ActiveQuery::runtime() const { return registration().runtime; }
void SiriusContext::ActiveQuery::report_failure(std::exception_ptr error) const
{
  auto& window = registration();
  window.completion->report_error(error);
  // A later fatal report still affects admission after the query has a terminal winner. The
  // completion handler invokes its error callback only for that winner, so report here as well,
  // attributed to this query and even when the runtime has already failed: an unconfirmed GPU
  // completion must be recorded for this query or its cleanup would release its resources. The
  // registry keeps the runtime's first cause.
  window.runtime.query_lifecycle_.report_failure(error, window.id);
}
sirius::transparent::failure_cause SiriusContext::StandaloneQueryScope::failure() const
{
  return registration().completion->failure();
}
bool SiriusContext::StandaloneQueryScope::non_rollbackable_state() const
{
  return registration().completion->non_rollbackable_state;
}
std::shared_ptr<sirius::op::scan::test_injections const>
SiriusContext::StandaloneQueryScope::injections() const
{
  return registration().completion->injections;
}

SiriusContext::RetiredQuery SiriusContext::StandaloneQueryScope::finish() &&
{
  try {
    return std::move(static_cast<ActiveQuery&>(*this)).finish();
  } catch (sirius::query_interrupted const&) {
    // Cleanup can rethrow the original cancellation after a later reader close failure.
    throw InterruptException();
  }
}

SiriusContext::RetiredQuery SiriusContext::ActiveQuery::finish() &&
{
  auto& window = registration();
  // Consume the owner before cleanup. Even a throwing finish must detach and release exactly once.
  auto owner = std::move(registration_);
  std::size_t keys;
  try {
    keys = window.runtime.run_mandatory_cleanup(
      window.id, window.end_tag, window.inject_cleanup_failure);
  } catch (...) {
    window.runtime.mark_runtime_unavailable();
    window.runtime.drop_query_runtime_state_best_effort(window.id);
    window.log_end("cleanup_failed");
    throw;
  }
  window.log_end("ok");
  return RetiredQuery(
    keys,
    window.completion->has_error() ? std::optional(window.completion->failure()) : std::nullopt);
}

SiriusContext::ActiveQuery::~ActiveQuery() noexcept
{
  if (registration_) {
    auto& window = *registration_;
    window.runtime.run_mandatory_cleanup_backstop(window.id, window.end_tag);
    window.log_end("unwind");
  }
}

void SiriusContext::restore_cudf_pinned_memory_resource() noexcept
{
  // Called by release_resources() during rollback and destruction. The guard makes
  // restoration a no-op before installation and after the first restoration.
  if (!prev_pinned_mr_.has_value()) { return; }
  cudf::set_pinned_memory_resource(*prev_pinned_mr_);
  cudf::set_allocate_host_as_pinned_threshold(prev_pinned_threshold_);
  prev_pinned_mr_.reset();
}

void SiriusContext::initialize(const sirius::config::user_config& config)
{
  initialize(sirius::parsed_sirius_config::from_user_config(config));
}

void SiriusContext::initialize(const sirius::parsed_sirius_config& config)
{
  if (is_initialized_) { throw std::runtime_error("Sirius context is already initialized."); }
  if (query_lifecycle_.runtime_failed()) {
    throw std::runtime_error("Cannot reinitialize a context after a fatal runtime failure");
  }

  // Keep rollback inside the startup affinity scope as well.
  std::optional<cucascade::exec::thread_util::scoped_thread_affinity> startup_affinity;
  // Roll back even when initialize() is called on an existing engine object.
  struct initialization_guard {
    SiriusContext* self;
    bool owns_converter_registry = false;
    bool committed               = false;
    ~initialization_guard()
    {
      if (committed) { return; }
      self->release_resources();
      if (owns_converter_registry) { sirius::converter_registry::shutdown(); }
    }
  } rollback{this};

  auto quent_context = sirius::telemetry::make_quent_context(config.get_telemetry_config());
  cucascade::memory::topology_discovery discovery;
  if (!discovery.discover(cucascade::memory::NetworkDeviceVerification::EXISTS_ACTIVE_IP,
                          /*with_runtime_attributes=*/true)) {
    throw std::runtime_error("SiriusContext::initialize: failed to discover hardware topology");
  }
  if (discovery.get_topology().num_gpus == 0) {
    throw std::runtime_error("SiriusContext::initialize: no GPUs discovered");
  }
  config_ = config.resolve(discovery.get_topology());
  startup_affinity.emplace(config_.get_worker_startup_cpus());
  // The spill converters run on downgrade threads with no client context, so they
  // read process-wide settings rather than this configuration.
  sirius::compression::apply_spill_compression_config(config_.get_compression_config());
  admission_ = sirius::exec::query_admission{};
  admission_.configure(config_.max_concurrent_queries());
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  paimon_admission_ = std::make_unique<sirius::exec::query_admission>();
  paimon_admission_->configure(config_.max_concurrent_queries());
  paimon_grant_ = std::make_unique<sirius::exec::query_admission>();
  paimon_grant_->configure(1);
#endif
  if (config_.max_concurrent_queries() > 1) {
    for (auto const& space : config_.get_memory_space_configs()) {
      if (auto gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&space);
          gpu && gpu->per_stream_reservation)
        throw std::invalid_argument(
          "Concurrent Sirius queries require per_stream_reservation: false (the default); "
          "per-stream trackers cannot safely follow conversions across worker streams");
    }
  }

  rollback.owns_converter_registry = sirius::converter_registry::initialize(
    config_.get_downgrade_executor_config().copy_chunk_bytes);

  // Discovery is shared by all subsystems; execution GPU ids come from the
  // configured memory manager built below.
  auto const& topo = config_.get_hw_topology();
  SIRIUS_LOG_INFO("SiriusContext: topology summary — {} GPU(s), {} NUMA node(s), host='{}'",
                  topo.num_gpus,
                  topo.num_numa_nodes,
                  topo.hostname);
  for (auto const& gpu : topo.gpus) {
    SIRIUS_LOG_INFO(
      "  GPU {}: {} (numa={}, pci={})", gpu.id, gpu.name, gpu.numa_node, gpu.pci_bus_id);
  }

  // cuFile's registered arenas live outside RMM for the life of the process. Take them
  // before the GPU pools claim the devices, rather than from what the pools leave free:
  // for cuFile scans, and for spills to a DISK space that adopts cuCascade's shared cuFile
  // context (it allows GDS on a GDS mount), which would otherwise take them at the first spill.
  {
    std::vector<int> gpu_ids;
    std::vector<std::size_t> pool_bytes;
    bool spills_through_cufile = false;
    for (auto const& space : config_.get_memory_space_configs()) {
      if (auto const* gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&space)) {
        gpu_ids.push_back(gpu->device_id);
        pool_bytes.push_back(gpu->memory_capacity);
      }
      auto const* disk = std::get_if<cucascade::memory::disk_memory_space_config>(&space);
      if (disk == nullptr || disk->io_context != nullptr || !disk->allow_gds ||
          spills_through_cufile) {
        continue;
      }
      try {
        spills_through_cufile = cucascade::disk_mount_uses_gds(disk->mount_paths);
      } catch (std::exception const& e) {
        SIRIUS_LOG_WARN(
          "SiriusContext: cannot tell whether DISK mount '{}' serves GPUDirect Storage ({}); no "
          "cuFile arena is reserved for its spills ahead of the GPU memory pools",
          disk->mount_paths,
          e.what());
      }
    }
    sirius::scan_manager::reserve_cufile_arenas(
      config_.get_scan_manager_config(), gpu_ids, spills_through_cufile, pool_bytes);
  }

  memory_manager_ = std::make_unique<sirius::memory::sirius_memory_reservation_manager>(
    config_.get_memory_space_configs());

  // Session cache for pinned GPU-resident cuVS ANN indexes. Takes the memory
  // manager so an index build can reserve its GPU footprint through Sirius.
  cuvs_index_cache_ = std::make_unique<sirius::vss::cuvs_index_cache>(*memory_manager_);

  // Declare one telemetry device group per GPU so thread/queue telemetry can
  // nest under its device instead of piling up flat under the engine.
  telemetry_context_ = sirius::telemetry::telemetry_context::create(
    std::move(quent_context), config_.get_telemetry_config(), memory_manager_.get());

  {
    auto disk_spaces = memory_manager_->get_memory_spaces_for_tier(cucascade::memory::Tier::DISK);
    if (disk_spaces.empty()) {
      SIRIUS_LOG_WARN(
        "SiriusContext: disk memory space is not configured; spilling GPU or HOST data to disk is "
        "disabled. If queries run out of GPU/HOST memory, downgrades to disk will not be "
        "possible.");
    }
  }

  // Verify cucascade built one host memory space per NUMA node. Warn rather
  // than throw — non-NUMA CI hosts legitimately report num_numa_nodes == 0.
  {
    auto const mgpu05_host_spaces =
      memory_manager_->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    SIRIUS_LOG_INFO("SiriusContext: {} host memory space(s) created for {} NUMA node(s)",
                    mgpu05_host_spaces.size(),
                    topo.num_numa_nodes);
    if (topo.num_numa_nodes > 0 &&
        mgpu05_host_spaces.size() != static_cast<size_t>(topo.num_numa_nodes)) {
      SIRIUS_LOG_WARN(
        "SiriusContext: host space count ({}) != NUMA node count ({}) — "
        "expected one host space per NUMA domain. Check "
        "sirius_config apply_defaults (.use_numa_id_as_host_id()) or YAML host "
        "configuration.",
        mgpu05_host_spaces.size(),
        topo.num_numa_nodes);
    }
  }

  // Build the single GPU<->NUMA topology index now that the memory manager's
  // GPU/HOST spaces exist. Every NUMA-aware component below (small-pinned
  // allocator, downgrade executors, task_creator, scan_manager) shares this one
  // index by shared_ptr copy instead of rebuilding its own device<->NUMA map.
  topology_index_ = std::make_shared<const sirius::memory::topology_index>(
    config_.get_hw_topology(), *memory_manager_);

  // cucascade topology exposes hw-decompression availability as a runtime attribute populated
  // only when discovery is asked to touch the CUDA driver. Context initialization requests
  // with_runtime_attributes=true, so an unpopulated optional here is a real "not supported".
  auto enable_hw_decompression =
    config_.get_operator_params().use_hw_decompression && topo.num_gpus > 0 &&
    std::all_of(topo.gpus.begin(), topo.gpus.end(), [](auto const& gpu) {
      return gpu.runtime_attributes.has_value() && gpu.runtime_attributes->hw_decomp;
    });
  if (enable_hw_decompression) {
    hw_decompression_env_guard_.emplace("LIBCUDF_HW_DECOMPRESSION", "ON");
    SIRIUS_LOG_INFO(
      "SiriusContext: hardware decompression supported on all {} GPU(s); "
      "exported LIBCUDF_HW_DECOMPRESSION=ON",
      topo.num_gpus);
  }

  // Configure cuDF to use our pinned slab allocator for small internal host buffers
  // (e.g. column_device_view metadata arrays in cudf::concatenate).  This eliminates
  // the pageable H2D transfers that cuDF issues by default.
  {
    auto host_spaces = memory_manager_->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    if (!host_spaces.empty()) {
      std::unordered_map<int, std::unique_ptr<cucascade::memory::small_pinned_host_memory_resource>>
        per_node_pools;
      int fallback_node = -1;
      for (auto* host_space : host_spaces) {
        auto* fsmr =
          host_space->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>();
        if (fsmr == nullptr) { continue; }
        // Key each pool by the host space's NUMA node verbatim (-1 is the
        // "unknown" sentinel), matching topology_index::numa_node_of() so the
        // allocator's device->node lookups resolve to the right pool.
        int node = host_space->get_device_id();
        if (fallback_node < 0) { fallback_node = node; }
        per_node_pools.emplace(
          node, std::make_unique<cucascade::memory::small_pinned_host_memory_resource>(*fsmr));
      }
      if (!per_node_pools.empty()) {
        if (fallback_node < 0) { fallback_node = per_node_pools.begin()->first; }
        small_pinned_allocator_ = std::make_unique<sirius::memory::numa_small_pinned_mr>(
          std::move(per_node_pools), topology_index_, fallback_node);
        small_pinned_allocator_view_.emplace(
          sirius::memory::make_host_device_resource_view_checked(small_pinned_allocator_.get()));
        prev_pinned_threshold_ = cudf::get_allocate_host_as_pinned_threshold();
        prev_pinned_mr_        = cudf::set_pinned_memory_resource(
          ::cuda::mr::host_device_resource_ref{*small_pinned_allocator_view_});
        cudf::set_allocate_host_as_pinned_threshold(
          cucascade::memory::small_pinned_host_memory_resource::MAX_SLAB_SIZE);
        SIRIUS_LOG_INFO(
          "SiriusContext: cuDF pinned memory resource configured (NUMA-aware, max slab {} B, "
          "fallback node={})",
          cucascade::memory::small_pinned_host_memory_resource::MAX_SLAB_SIZE,
          fallback_node);
      }
    } else {
      throw std::runtime_error(
        "SiriusContext: no HOST memory space configured; pinned memory for small cuDF buffers is "
        "disabled. This may cause performance degradation due to increased pageable H2D transfers. "
        "To fix this, add a HOST memory space to the Sirius config.");
    }
  }

  // Managers are created per execution window (AdmittedQuery::open), not here; the registry
  // starts empty and only ever holds entries for in-flight queries.

  // Create the downgrade executors BEFORE task_scheduler, so pointers are available for
  // injection into gpu_pipeline_executors: one per GPU memory space (spills GPU -> HOST/DISK)
  // and one per HOST memory space (spills HOST -> DISK). HOST executors also reclaim local
  // fs_cache staging buffers, even when no DISK spill tier is configured.
  //
  // Per-GPU NUMA-aware downgrade: each GPU's downgrade_executor gets its own copy of
  // downgrade_executor_config with preferred_numa_node populated from
  // hw_topology().gpus[device_id].numa_node, so processing_loop orders the NUMA-local host
  // memory_space first in its target list.
  auto create_executors_for_tier = [&](cucascade::memory::Tier tier) {
    auto spaces          = memory_manager_->get_memory_spaces_for_tier(tier);
    auto const& base_cfg = config_.get_downgrade_executor_config();
    for (auto* space : spaces) {
      // Copy the base downgrade_executor_config so we can attach a per-GPU NUMA preference
      // without mutating the shared config owned by sirius_config.
      sirius::exec::downgrade_executor_config dg_cfg = base_cfg;
      if (tier == cucascade::memory::Tier::GPU) {
        // NUMA-local host space to prefer for GPU->HOST downgrade. -1 ("unknown",
        // e.g. single-NUMA hosts) selects the host space with device_id -1.
        dg_cfg.preferred_numa_node = topology_index_->numa_node_of(space->get_device_id());
      }
      auto executor = std::make_unique<sirius::parallel::downgrade_executor>(
        query_lifecycle_,
        dg_cfg,
        data_repository_registry_,
        space->get_id(),
        const_cast<cucascade::memory::memory_space*>(space),
        *memory_manager_);
      // NOTE: do not call executor->start() here -- deferred until after
      // task_scheduler_ and task_creator_ are constructed.
      downgrade_executors_.push_back(std::move(executor));
    }
  };
  create_executors_for_tier(cucascade::memory::Tier::GPU);
  create_executors_for_tier(cucascade::memory::Tier::HOST);

  task_scheduler_ =
    std::make_unique<sirius::pipeline::task_scheduler>(query_lifecycle_,
                                                       config_.get_gpu_pipeline_executor_config(),
                                                       *memory_manager_,
                                                       telemetry_context_,
                                                       &config_.get_hw_topology(),
                                                       &downgrade_executors_);

  task_creator_ = std::make_unique<sirius::creator::task_creator>(
    query_lifecycle_, config_.get_task_creator_config(), *memory_manager_, topology_index_);
  task_creator_->set_task_scheduler(*task_scheduler_);
  task_scheduler_->set_task_creator(*task_creator_);

  query_event_publisher_ = std::make_shared<sirius::event::query_event_publisher>();
  task_creator_->set_query_event_publisher(*query_event_publisher_);
  task_scheduler_->set_query_event_publisher(*query_event_publisher_);
  scan_manager_ =
    std::make_unique<sirius::scan_manager::sirius_scan_manager>(query_lifecycle_,
                                                                config_.get_scan_manager_config(),
                                                                *memory_manager_,
                                                                topology_index_,
                                                                physical_counters_);
  scan_manager_->set_query_event_publisher(*query_event_publisher_);

  // Wire the pipeline task queue into downgrade executors now that task_scheduler_
  // has been constructed.
  for (auto& executor : downgrade_executors_) {
    executor->set_pipeline_task_queue(task_scheduler_->get_pipeline_task_queue());
  }

  // Only the default local ioctx cache participates in HOST downgrade reclaim. Routed remote
  // caches are deliberately outside this binding's scope.
  rebind_fs_cache_on_host_executors();

  // Start everything -- downgrade executors deferred until now
  for (auto& executor : downgrade_executors_) {
    executor->start();
  }
  task_creator_->start_thread_pool();
  scan_manager_->start();
  task_scheduler_->start();

  runtime_unavailable_.store(false, std::memory_order_release);
  is_initialized_    = true;
  rollback.committed = true;
}

void SiriusContext::release_resources() noexcept
{
  // A failed initialization has admitted no queries and must remain retryable.
  if (is_initialized_) {
    if (paimon_admission_) paimon_admission_->close();
    if (paimon_grant_) paimon_grant_->close();
    admission_.close();
    mark_runtime_unavailable();
    admission_.wait_until_idle();
    // Drains every active and waiting prepare_paimon stack frame before
    // tearing down runtime members; statement_permit_ owners attached to
    // retained HOST grants drain below once scan_manager_ and repositories reset.
    if (paimon_grant_) paimon_grant_->wait_until_idle();
    query_lifecycle_.quiesce_all();
  }
  // Keep independent cleanup stages running if one reports an error.
  auto cleanup = [](auto&& action) noexcept {
    try {
      action();
    } catch (const std::exception& e) {
      try {
        SIRIUS_LOG_ERROR("SiriusContext teardown failed: {}", e.what());
      } catch (...) {
      }
    } catch (...) {
      try {
        SIRIUS_LOG_ERROR("SiriusContext teardown failed with an unknown error");
      } catch (...) {
      }
    }
  };
  // Restore LIBCUDF_HW_DECOMPRESSION to its prior state (unset it if we exported it). Paired with
  // the emplace in initialize(); the RAII env_guard would also restore on destruction, but reset
  // here keeps the variable scoped to the initialized lifetime so a re-initialize starts clean.
  hw_decompression_env_guard_.reset();

  // Before the reporters, so nothing published during teardown reaches a
  // subscriber whose subject is already half gone; the publish_* calls below this
  // point are no-ops.
  if (query_event_publisher_) { query_event_publisher_->stop(); }

  // Stop every producer and every borrower BEFORE destroying the task_scheduler.
  // Creation workers and downgrade executors borrow the scheduler and its task queue.
  if (task_scheduler_) { task_scheduler_->stop(); }
  if (scan_manager_) { scan_manager_->stop_workers(); }
  if (task_creator_) { task_creator_->stop_thread_pool(); }
  for (auto& executor : downgrade_executors_) {
    executor->stop();
  }
  // The exchange's engine thread lands batches in memory_manager_'s spaces and calls into sources
  // and the components above: stop it while they all still exist. Plans can hold the service past
  // terminate() (a prepared statement), so dropping this reference alone would not stop it.
  shutdown_exchange();
  if (query_lifecycle_.unsafe_completion()) {
    sirius::log::log_noexcept([&] {
      SIRIUS_LOG_ERROR("GPU shutdown waits after earlier completion failure: {}",
                       query_lifecycle_.runtime_failure_message());
    });
  }
  // Synchronize every managed GPU, then the caller's device, as a completion check: record and
  // log each failed step and continue with the remaining devices.
  // rmm::cuda_set_device_raii discards CUDA statuses in Release builds, so selection and
  // restoration are explicit and a wait on the previous device is never credited to the
  // requested one.
  auto synchronize_gpus = [&] {
    if (!memory_manager_) return;
    int current = -1;
    auto failed = [&](sirius::unjoined_gpu_work const& error, int device, char const* step) {
      query_lifecycle_.report_failure(std::make_exception_ptr(error));
      sirius::log::log_noexcept([&] {
        SIRIUS_LOG_ERROR(
          "GPU shutdown completion unconfirmed: {} on device {} failed: {}; the calling "
          "thread's current device is {}",
          step,
          device,
          cudaGetErrorName(error.error_code()),
          current);
      });
    };
    auto shutdown_error = [](cudaError_t status) {
      return sirius::unjoined_gpu_work{status, sirius::gpu_completion_point::shutdown};
    };
    auto wait_for_current_device = [&](int device) {
      auto const status = cudaDeviceSynchronize();
      auto completion =
        sirius::observe_gpu_completion(status, sirius::gpu_completion_point::shutdown);
      if (!completion) failed(completion.error, device, "wait");
    };
    int caller               = -1;
    auto const caller_status = cudaGetDevice(&caller);
    current                  = caller;
    if (caller_status != cudaSuccess) {
      failed(shutdown_error(caller_status), caller, "query current device");
    }
    for (auto const* space :
         memory_manager_->get_memory_spaces_for_tier(cucascade::memory::Tier::GPU)) {
      int const device = space->get_device_id();
      if (auto const status = cudaSetDevice(device); status != cudaSuccess) {
        failed(shutdown_error(status), device, "select");
        continue;
      }
      current = device;
      wait_for_current_device(device);
    }
    if (caller_status == cudaSuccess) {
      if (auto const status = cudaSetDevice(caller); status != cudaSuccess) {
        // The thread leaves teardown on the last GPU it selected.
        failed(shutdown_error(status), caller, "restore");
      } else {
        current = caller;
        wait_for_current_device(caller);
      }
    }
  };
  // An earlier failure on one GPU does not finish work already submitted to the others, so
  // every wait still runs. The registry keeps the first recorded cause.
  synchronize_gpus();
  if (scan_manager_) { scan_manager_->reset_all(); }
  // Drop any per-query state a window failed to clean up (e.g. a latched-unavailable path whose
  // best-effort reset threw). Doing it here, rather than letting ~task_creator do it, keeps the
  // DuckTableScanState/BlockHandle releases inside the window where DuckDB is still intact.
  if (task_creator_) {
    cleanup([&] { task_creator_->reset_all(); });
  }
  // Outstanding leases make resource destruction unsafe; failure here must be fatal.
  query_lifecycle_.clear();
  // HOST downgrade executors borrow the scan manager's default ioctx cache, and both they and
  // the creator borrow the scheduler: destroy the borrowers first.
  task_creator_.reset();
  downgrade_executors_.clear();
  scan_manager_.reset();

  // Release indexes and reservations while the memory manager is still alive.
  // Shutdown keeps the existing release order even if completion was unconfirmed.
  cuvs_index_cache_.reset();

  // Drop any remaining per-query repositories while the memory manager is still alive. The
  // downgrade executors (the only other holders of a manager reference) were destroyed above,
  // so no borrower can outlive this.
  data_repository_registry_.clear();
  // Every prepare_paimon waiter already exited at paimon_grant_->wait_until_idle()
  // above, and query_lifecycle_.clear(), scan_manager_.reset(), and
  // data_repository_registry_.clear() ran outside cleanup(...) and released every
  // retained HOST reservation backing (including its attached statement_permit_).
  if (paimon_admission_) {
    auto const remaining = paimon_admission_->snapshot();
    if (remaining.active_queries || remaining.queued_queries) {
      cleanup([&] {
        SIRIUS_LOG_WARN(
          "SiriusContext teardown waiting for Paimon statement permits (active={}, queued={})",
          remaining.active_queries,
          remaining.queued_queries);
      });
    }
    paimon_admission_->wait_until_idle();
  }

  // The GPU executors own the task streams. Outputs and batches released above enqueue their
  // frees on those streams, so the scheduler goes after them.
  task_scheduler_.reset();
  telemetry_context_.reset();

  // The asynchronous frees the destructors above submitted are joined when memory_manager_ is
  // destroyed: it synchronizes each managed GPU before releasing its pools, as on main.

  // Restore the previous cuDF pinned memory resource and threshold before destroying the
  // slab allocator — cuDF holds a non-owning reference and would dangle after reset().
  restore_cudf_pinned_memory_resource();

  // Release the slab allocator before tearing down the memory manager, since
  // its owned_allocations_ will return blocks back to the fixed_size_host_memory_resource.
  small_pinned_allocator_view_.reset();
  small_pinned_allocator_.reset();

  memory_manager_.reset();

  // Owns only a topology copy (no device resources); drop after the components
  // that held shared_ptr copies of it are gone.
  topology_index_.reset();

  is_initialized_ = false;
}

sirius::exchange::distributed_session& SiriusContext::distributed_session_for_use()
{
  if (auto* session = distributed()) { return *session; }
  std::lock_guard lock{distributed_create_mutex_};
  if (!distributed_owner_) {
    distributed_owner_ = std::make_unique<sirius::exchange::distributed_session>();
    distributed_.store(distributed_owner_.get(), std::memory_order_release);
  }
  return *distributed_owner_;
}

uint64_t SiriusContext::next_distributed_query(ClientContext& context, uint64_t assigned)
{
  // The connection state is read outside the session's lock, which never nests DuckDB's.
  auto const query = distributed_session_for_use().next_query(context.GetConnectionId(), assigned);
  if (auto state = get_sirius_connection_state(context)) {
    if (state->active_window != 0) {
      distributed()->tie(state->active_window, query);
    } else {
      state->planned_distributed_query = query;
    }
  }
  return query;
}

void SiriusContext::release_distributed_connection(ClientContext& context)
{
  if (auto* session = distributed()) { session->release_connection(context.GetConnectionId()); }
}

void SiriusContext::shutdown_exchange()
{
  if (auto* session = distributed()) { session->shutdown(); }
}

void SiriusContext::set_exchange_service_for_testing(
  std::shared_ptr<sirius::exchange::exchange_service> service)
{
  distributed_session_for_use().set_service_for_testing(std::move(service));
}

namespace {

// A statement is described as its run plans it, which is with GPU execution on: both optimizer
// hooks and the S3 file system read the setting. The caller of sirius_worker_describe has it off,
// to keep its own statement with DuckDB. The connection has its own setting back when this goes
// out of scope.
class scoped_gpu_execution {
 public:
  explicit scoped_gpu_execution(ClientContext& context) : context_(context)
  {
    auto& db_config = DBConfig::GetConfig(context);
    optional_ptr<ConfigurationOption const> option;
    index_   = db_config.TryGetSettingIndex("gpu_execution", option).GetIndex();
    was_set_ = context.config.user_settings.IsSet(index_);
    if (was_set_) {
      context.config.user_settings.TryGetSetting(db_config.user_settings, index_, previous_);
    }
    context.config.user_settings.SetUserSetting(index_, Value::BOOLEAN(true));
  }
  ~scoped_gpu_execution()
  {
    if (was_set_) {
      context_.config.user_settings.SetUserSetting(index_, previous_);
    } else {
      context_.config.user_settings.ClearSetting(index_);
    }
  }
  scoped_gpu_execution(scoped_gpu_execution const&)            = delete;
  scoped_gpu_execution& operator=(scoped_gpu_execution const&) = delete;

 private:
  ClientContext& context_;
  idx_t index_ = 0;
  Value previous_;
  bool was_set_ = false;
};

}  // namespace

std::string SiriusContext::describe_distributed_plan(ClientContext& context, std::string const& sql)
{
  if (!query_operator_options(context)->distributed()) {
    throw InvalidInputException(
      "sirius_worker_describe: this connection runs no distributed queries; "
      "sirius_exchange_peers is not set on it");
  }
  auto const conn_state = get_sirius_connection_state(context);
  scoped_gpu_execution const gpu_execution{context};
  std::optional<SiriusConnectionState::nested_planning> nested;
  if (conn_state) { nested.emplace(*conn_state); }
  auto const plan_statement = [&] {
    Parser parser(context);
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1) {
      throw InvalidInputException(
        "sirius_worker_describe takes one statement, and this text holds %d",
        parser.statements.size());
    }
    Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    // DuckDB plans a statement with a parameter that has no value only once the value is given.
    if (!planner.plan) {
      throw InvalidInputException(
        "sirius_worker_describe: the statement has a parameter without a value");
    }
    Optimizer optimizer(*planner.binder, context);
    return optimizer.Optimize(std::move(planner.plan));
  };
  // As OnFinalizePrepare gets the plan of a statement that runs: the one the optimizer hook
  // captured while DuckDB planned the statement, else the statement planned again from its text.
  unique_ptr<LogicalOperator> logical_plan;
  std::shared_ptr<sirius::planner::delim_cte_proofs const> cte_reader_proofs;
  if (conn_state) {
    plan_statement();
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    // Do not copy or replan a local binding for a distributed description.
    if (conn_state->has_bound_paimon())
      throw NotImplementedException("Paimon native scans require local execution");
#endif
    // No distributed plan to describe: the statement stays with DuckDB when it runs, too
    // (should_use_duckdb decides both). The empty description says so: encode() never returns
    // one.
    if (conn_state->attempt_declined()) { return {}; }
    logical_plan = conn_state->take_captured_plan_if_current();
    if (logical_plan) {
      cte_reader_proofs = conn_state->take_captured_cte_reader_proofs_if_current();
    }
  }
  if (!logical_plan) {
    InternalQueryGuard guard(context);  // suppress recursive optimizer hooks
    logical_plan = plan_statement();
  }
  // The run lowers a copy of the plan, where the plan can be copied.
  unique_ptr<LogicalOperator> copy;
  try {
    copy = sirius::transparent::copy_logical_plan(*logical_plan, context);
  } catch (NotImplementedException&) {
  }
  SlotGuard plan_window(*this, context, sirius::exec::query_admission::access::planning);
  auto planner = conn_state
                   ? std::make_unique<sirius::planner::sirius_physical_plan_generator>(
                       context,
                       sirius::planner::scan_contract_provenance{std::nullopt,
                                                                 conn_state->planning_generation()})
                   : std::make_unique<sirius::planner::sirius_physical_plan_generator>(context);
  sirius::planner::plan_description description;
  planner->cte_reader_proofs = std::move(cte_reader_proofs);
  planner->describe_into     = &description;
  planner->create_plan(copy ? std::move(copy) : std::move(logical_plan));
  return sirius::planner::encode(description);
}

void SiriusContext::adopt_distributed_query(ClientContext& context, uint64_t query)
{
  if (query == 0) { return; }
  auto* session = distributed();
  if (!session) { return; }
  auto state = get_sirius_connection_state(context);
  if (!state || state->active_window == 0) { return; }
  session->tie(state->active_window, query);
}

uint64_t SiriusContext::distributed_query_of(sirius::query_id_t window)
{
  auto* session = distributed();
  return session ? session->query_of(sirius::value_of(window)) : 0;
}

void SiriusContext::abort_distributed_query(sirius::query_id_t window,
                                            std::exception_ptr const& error) noexcept
{
  if (auto* session = distributed()) { session->abort(sirius::value_of(window), error); }
}

std::shared_ptr<sirius::exchange::exchange_service> SiriusContext::get_exchange_service(
  sirius::operator_params const& params)
{
  return distributed_session_for_use().service(
    sirius::exchange::distributed_session::settings::from(params), [&] {
      if (params.exchange_worker >= params.exchange_peers.size()) {
        throw sirius::invalid_input_exception("sirius_exchange_worker {} of {} peers",
                                              params.exchange_worker,
                                              params.exchange_peers.size());
      }
      auto& memory = get_memory_manager();
      // The exchange's rings and fabric are on the first GPU only, and a worker that runs tasks
      // on several GPUs has not been validated.
      if (auto const gpus = memory.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU).size();
          gpus != 1) {
        throw sirius::invalid_input_exception(
          "a distributed worker runs on one GPU, but this process has {}: start one worker per GPU "
          "(CUDA_VISIBLE_DEVICES)",
          gpus);
      }
      auto* gpu  = memory.get_memory_space(cucascade::memory::Tier::GPU, 0);
      auto* host = memory.get_memory_space(cucascade::memory::Tier::HOST, 0);
      sirius::exchange::nixl_exchange_options opts;
      opts.staging              = params.exchange_host_staging;
      opts.mnnvl                = params.exchange_mnnvl;
      opts.frame_bytes          = params.exchange_frame_bytes;
      opts.send_frames          = params.exchange_send_frames;
      opts.tcp_lanes            = params.exchange_tcp_lanes;
      opts.recv_frames_per_peer = params.exchange_recv_frames_per_peer;
      // A batch with no room asks the GPU's downgrade executor for it, as a task would.
      // terminate() shuts the exchange down before the executors go.
      opts.transport_options.request_room = [&downgrade = get_downgrade_executor(gpu->get_id()),
                                             gpu](std::size_t bytes) {
        static_cast<void>(downgrade.request_downgrade(
          [gpu, bytes] { return gpu->get_available_memory() >= bytes; }));
      };
      // SET sirius_exchange_worker can run on a DuckDB thread pinned to one CPU, and the threads
      // made here inherit its CPU set. The transport's engine thread and NIXL's listener
      // busy-poll: pinned there, they starve the DuckDB workers pinned to that CPU, and a query
      // waits forever on a task one of those workers holds.
      cucascade::exec::thread_util::scoped_thread_affinity startup_affinity(
        config_.get_worker_startup_cpus());
      auto exchange = sirius::exchange::make_nixl_exchange(
        params.exchange_worker, params.exchange_peers, *gpu, host, opts);
      sirius::exchange::note_exchange_joined();
      return exchange;
    });
}

sirius::memory::sirius_memory_reservation_manager& SiriusContext::get_memory_manager()
{
  throw_if_not_initialized();
  return *memory_manager_;
}

const sirius::memory::sirius_memory_reservation_manager& SiriusContext::get_memory_manager() const
{
  throw_if_not_initialized();
  return *memory_manager_;
}

sirius::data::data_repository_manager_registry::manager_ptr
SiriusContext::get_data_repository_manager(sirius::query_id_t query_id) const
{
  throw_if_not_initialized();
  return data_repository_registry_.get(query_id);
}

sirius::data::data_repository_manager_registry& SiriusContext::get_data_repository_registry()
{
  throw_if_not_initialized();
  return data_repository_registry_;
}

sirius::pipeline::task_scheduler& SiriusContext::get_task_scheduler()
{
  throw_if_not_initialized();
  return *task_scheduler_;
}

const sirius::pipeline::task_scheduler& SiriusContext::get_task_scheduler() const
{
  throw_if_not_initialized();
  return *task_scheduler_;
}

sirius::parallel::downgrade_executor& SiriusContext::get_downgrade_executor(
  cucascade::memory::memory_space_id space_id)
{
  throw_if_not_initialized();
  for (auto& executor : downgrade_executors_) {
    if (executor->get_space_id() == space_id) { return *executor; }
  }
  throw std::runtime_error("No downgrade executor for the requested memory space");
}

const sirius::parallel::downgrade_executor& SiriusContext::get_downgrade_executor(
  cucascade::memory::memory_space_id space_id) const
{
  throw_if_not_initialized();
  for (auto& executor : downgrade_executors_) {
    if (executor->get_space_id() == space_id) { return *executor; }
  }
  throw std::runtime_error("No downgrade executor for the requested memory space");
}

const std::vector<std::unique_ptr<sirius::parallel::downgrade_executor>>&
SiriusContext::get_downgrade_executors() const
{
  throw_if_not_initialized();
  return downgrade_executors_;
}

sirius::creator::task_creator& SiriusContext::get_task_creator()
{
  throw_if_not_initialized();
  return *task_creator_;
}

const sirius::creator::task_creator& SiriusContext::get_task_creator() const
{
  throw_if_not_initialized();
  return *task_creator_;
}

sirius::scan_manager::sirius_scan_manager& SiriusContext::get_scan_manager()
{
  throw_if_not_initialized();
  return *scan_manager_;
}

const sirius::scan_manager::sirius_scan_manager& SiriusContext::get_scan_manager() const
{
  throw_if_not_initialized();
  return *scan_manager_;
}

void SiriusContext::rebind_fs_cache_on_host_executors()
{
  auto* io_ctx = scan_manager_ ? scan_manager_->io_ctx() : nullptr;
  auto* cache  = io_ctx ? io_ctx->cache() : nullptr;
  for (auto& executor : downgrade_executors_) {
    if (executor->get_space_id().tier == cucascade::memory::Tier::HOST) {
      executor->set_fs_cache(cache);
    }
  }
}

void SiriusContext::reset_caches()
{
  throw_if_not_initialized();

  std::vector<sirius::parallel::downgrade_executor*> paused;
  paused.reserve(downgrade_executors_.size());
  std::exception_ptr reset_error;
  try {
    for (auto& executor : downgrade_executors_) {
      if (executor->get_space_id().tier == cucascade::memory::Tier::HOST) {
        // Pause first: both processing and monitoring may still be reading the old cache.
        executor->pause();
        paused.push_back(executor.get());
        executor->set_fs_cache(nullptr);
      }
    }
    scan_manager_->reset_caches();
  } catch (...) {
    reset_error = std::current_exception();
  }

  // A rebuild can fail after destroying the old cache. Restore only borrowers this call
  // successfully paused: a later pause failure leaves the other executors running, with
  // their original cache still valid. Attempt every rebind and resume on either path.
  auto* io_ctx = scan_manager_->io_ctx();
  auto* cache  = io_ctx ? io_ctx->cache() : nullptr;
  std::exception_ptr restore_error;
  for (auto* executor : paused) {
    try {
      executor->set_fs_cache(cache);
    } catch (...) {
      if (!restore_error) { restore_error = std::current_exception(); }
    }
  }
  for (auto* executor : paused) {
    try {
      executor->resume();
    } catch (...) {
      if (!restore_error) { restore_error = std::current_exception(); }
    }
  }
  if (restore_error) { mark_runtime_unavailable(); }
  if (reset_error) { std::rethrow_exception(reset_error); }
  if (restore_error) { std::rethrow_exception(restore_error); }
}

sirius::vss::cuvs_index_cache& SiriusContext::get_cuvs_index_cache()
{
  throw_if_not_initialized();
  return *cuvs_index_cache_;
}

const sirius::vss::cuvs_index_cache& SiriusContext::get_cuvs_index_cache() const
{
  throw_if_not_initialized();
  return *cuvs_index_cache_;
}

sirius::exec::query_admission::permit SiriusContext::acquire_pinned_update_guard(
  ClientContext& context)
{
  return acquire_query_lifecycle_slot(&context, sirius::exec::query_admission::access::writer);
}

std::shared_ptr<const sirius::telemetry::telemetry_context> SiriusContext::get_telemetry_context()
  const
{
  throw_if_not_initialized();
  return telemetry_context_;
}

duckdb::shared_ptr<sirius::planner::query> SiriusContext::create_query(
  std::vector<std::shared_ptr<sirius::pipeline::sirius_pipeline>> pipelines,
  sirius::query_id_t query_id,
  std::shared_ptr<sirius::pipeline::completion_handler> handler,
  sirius::telemetry::query_telemetry_info telemetry_info,
  std::function<bool()> interrupted)
{
  throw_if_not_initialized();
  auto query = duckdb::make_shared_ptr<sirius::planner::query>(
    std::move(pipelines), telemetry_context_->context(), query_id, telemetry_info);
  // Pushed down to the subsystems that need it; neither retains the query itself (they extract
  // pipelines and raw operator pointers, both owned by the caller's plan). Returned rather than
  // stored so ownership sits with the sirius_engine, whose plan the query indexes.
  task_creator_->prepare_for_query(*query, handler);
  // Reads this query's admitted subset back off task_creator, so this must run after
  // initialize_internal has set it — otherwise scan_manager gets an empty (unnarrowed) set.
  scan_manager_->prepare_for_query(
    *query,
    query->get_pipelines().empty()
      ? true
      : query->get_pipelines().front()->get_operator_params().enable_pinned_zone_map_pruning,
    task_creator_->get_active_gpu_ids(query_id),
    handler,
    [this, interrupted = std::move(interrupted)] {
      if (get_runtime_health() == runtime_health::UNAVAILABLE) throw_runtime_unavailable();
      return interrupted && interrupted();
    });
  return query;
}

bool SiriusContext::is_query_lifecycle_active() const noexcept
{
  auto counts = admission_.snapshot();
  return counts.active_queries || counts.planners || counts.maintenance_active;
}

SiriusConnectionState::SiriusConnectionState()
{
  static std::atomic<uint64_t> next_connection_id{0};
  connection_id_ = next_connection_id.fetch_add(1, std::memory_order_relaxed) + 1;
}

void SiriusConnectionState::record_cpu_replay_error(ErrorData error, string query)
{
  if (error.Type() == ExceptionType::INTERRUPT) { return; }  // a real cancellation stays one
  std::lock_guard lock(cpu_replay_error_mutex_);
  if (!cpu_replay_error_) { cpu_replay_error_.emplace(std::move(error), std::move(query)); }
}

void SiriusConnectionState::QueryEnd(ClientContext& context, optional_ptr<ErrorData> error)
{
  std::optional<cpu_replay_error> replay;
  {
    std::lock_guard lock(cpu_replay_error_mutex_);
    replay = std::exchange(cpu_replay_error_, std::nullopt);
  }
  if (replay && error && error->HasError() && error->Type() == ExceptionType::INTERRUPT) {
    try {
      // Finish the error as DuckDB does for a query error (FailQueryInternal).
      context.ProcessError(replay->error, replay->query);
      *error = std::move(replay->error);
    } catch (...) {
      // Keep the interrupt: DuckDB must still end the query.
    }
  }
  ClientContextState::QueryEnd(context, error);
}

shared_ptr<SiriusConnectionState> get_sirius_connection_state(ClientContext& context)
{
  // Callers include noexcept per-query paths (QueryBegin/QueryEnd, the guard
  // constructors); a lookup failure must degrade to "no per-connection state"
  // (plain CPU behavior), never escape into a noexcept frame.
  try {
    static const string key = "sirius_connection_state";
    return context.registered_state->Get<SiriusConnectionState>(key);
  } catch (...) {
    return nullptr;
  }
}

SiriusContext::transparent_execution_stats SiriusContext::get_transparent_execution_stats()
  const noexcept
{
  auto snapshot = transparent_execution_stats{
    .successful_rebinds     = transparent_rebind_success_count_.load(std::memory_order_relaxed),
    .fallbacks              = transparent_fallback_count_.load(std::memory_order_relaxed),
    .executions             = transparent_execution_count_.load(std::memory_order_relaxed),
    .runtime_fallbacks      = transparent_runtime_fallback_count_.load(std::memory_order_relaxed),
    .fallback_replans       = transparent_fallback_replan_count_.load(std::memory_order_relaxed),
    .exists_minmax_rewrites = exists_minmax_rewrite_count_.load(std::memory_order_relaxed),
    .partial_aggregate_pushdowns =
      partial_aggregate_pushdown_count_.load(std::memory_order_relaxed),
    .equal_join_shares         = equal_join_share_count_.load(std::memory_order_relaxed),
    .subquery_aggregate_reuses = subquery_aggregate_reuse_count_.load(std::memory_order_relaxed),
    .provider_internal_skips =
      transparent_provider_internal_skip_count_.load(std::memory_order_relaxed),
    .hidden_catalog_skips = transparent_hidden_catalog_skip_count_.load(std::memory_order_relaxed),
    .classification_failures =
      transparent_classification_failure_count_.load(std::memory_order_relaxed),
    .read_view_mismatches = transparent_read_view_mismatch_count_.load(std::memory_order_relaxed),
    .certificate_mismatches =
      transparent_certificate_mismatch_count_.load(std::memory_order_relaxed),
    .certificate_incompletes =
      transparent_certificate_incomplete_count_.load(std::memory_order_relaxed),
    .execution_rebuilds = transparent_execution_rebuild_count_.load(std::memory_order_relaxed),
    .checkpoint_revalidation_failures =
      checkpoint_revalidation_failure_count_.load(std::memory_order_relaxed),
    .lease_held_at_replay = lease_held_at_replay_count_.load(std::memory_order_relaxed),
  };
  for (std::size_t i = 0; i < snapshot.semantic_declines.size(); ++i) {
    snapshot.semantic_declines[i] = semantic_decline_counts_[i].load(std::memory_order_relaxed);
  }
  std::lock_guard<std::mutex> lock(certification_stats_mutex_);
  snapshot.semantic_verdicts               = certification_stats_.semantic_verdicts;
  snapshot.certification_added_time_us_sum = certification_stats_.certification_added_time_us_sum;
  snapshot.certification_added_time_us_max = certification_stats_.certification_added_time_us_max;
  snapshot.certification_added_bytes       = certification_stats_.certification_added_bytes;
  snapshot.inherited_capture_bytes         = certification_stats_.inherited_capture_bytes;
  snapshot.certification_borrowed_files    = certification_stats_.certification_borrowed_files;
  snapshot.delete_preparation_time_us      = certification_stats_.delete_preparation_time_us;
  snapshot.budget_exceeded                 = certification_stats_.budget_exceeded;
  snapshot.setting_lookups_per_attempt     = certification_stats_.setting_lookups_per_attempt;
  snapshot.scan_lowerings                  = certification_stats_.scan_lowerings;
  for (size_t i = 0; i < snapshot.late_failures.size(); ++i) {
    snapshot.late_failures[i] = late_failures_[i].load(std::memory_order_relaxed);
    snapshot.late_replays[i]  = late_replays_[i].load(std::memory_order_relaxed);
  }
  for (size_t i = 0; i < snapshot.late_failure_no_replay.size(); ++i) {
    snapshot.late_failure_no_replay[i] = late_failure_no_replay_[i].load(std::memory_order_relaxed);
  }
  snapshot.late_replay_not_read_only  = late_replay_not_read_only_.load(std::memory_order_relaxed);
  snapshot.discarded_speculative_work = discarded_speculative_work_.load(std::memory_order_relaxed);
  snapshot.window_tasks_started       = window_tasks_started_->load(std::memory_order_relaxed);
  {
    std::lock_guard lock(physical_counters_->units_mutex);
    snapshot.parquet_reader_calls  = physical_counters_->parquet_reader_calls;
    snapshot.native_decoder_calls  = physical_counters_->native_decoder_calls;
    snapshot.publications_by_query = physical_counters_->publications_by_query;
    for (auto const& [query, publication] : snapshot.publications_by_query) {
      for (auto const& [file, count] : publication.readahead_registrations)
        snapshot.readahead_registrations[file] += count;
      snapshot.prefetcher_conversions += publication.prefetcher_conversions;
    }
  }
  snapshot.iceberg_manifest_walks =
    physical_counters_->iceberg_manifest_walks.load(std::memory_order_relaxed);
  snapshot.iceberg_dv_manifest_reads =
    physical_counters_->iceberg_dv_manifest_reads.load(std::memory_order_relaxed);
  snapshot.iceberg_delete_payload_loads =
    physical_counters_->iceberg_delete_payload_loads.load(std::memory_order_relaxed);
  snapshot.iceberg_delete_reader_io_failures =
    physical_counters_->iceberg_delete_reader_io_failures.load(std::memory_order_relaxed);
  snapshot.iceberg_delete_identity_failures =
    physical_counters_->iceberg_delete_identity_failures.load(std::memory_order_relaxed);
  snapshot.descriptor_mismatches =
    physical_counters_->descriptor_mismatches.load(std::memory_order_relaxed);
  snapshot.iceberg_delete_corrupt_inputs =
    physical_counters_->iceberg_delete_corrupt_inputs.load(std::memory_order_relaxed);
  snapshot.iceberg_inventory_bytes_peak =
    physical_counters_->iceberg_inventory_bytes_peak.load(std::memory_order_relaxed);
  snapshot.split_physical_checks = physical_counters_->checks.load(std::memory_order_relaxed);
  snapshot.key_range_row_groups_tested =
    physical_counters_->key_range_row_groups_tested.load(std::memory_order_relaxed);
  snapshot.key_range_row_groups_skipped =
    physical_counters_->key_range_row_groups_skipped.load(std::memory_order_relaxed);
  snapshot.split_flushed_for_schema =
    physical_counters_->split_flushed_for_schema.load(std::memory_order_relaxed);
  snapshot.arrow_schema_drift_refusals =
    physical_counters_->arrow_schema_drift_refusals.load(std::memory_order_relaxed);
  snapshot.parquet_type_mismatch_observed =
    physical_counters_->type_mismatches.load(std::memory_order_relaxed);
  snapshot.parquet_type_refusals =
    physical_counters_->type_refusals.load(std::memory_order_relaxed);
  if (scan_manager_) {
    auto const metadata                       = scan_manager_->metadata_cache_statistics();
    snapshot.metadata_cache_entries           = metadata.entries;
    snapshot.metadata_cache_hits              = metadata.hits;
    snapshot.metadata_cache_misses            = metadata.misses;
    snapshot.metadata_cache_replacements      = metadata.replacements;
    snapshot.metadata_cache_bypasses          = metadata.bypasses;
    snapshot.metadata_cache_joined            = metadata.joined;
    snapshot.metadata_cache_builds            = metadata.builds;
    snapshot.metadata_cache_failures          = metadata.failures;
    snapshot.metadata_cache_cancelled_waiters = metadata.cancelled_waiters;
    snapshot.metadata_cache_stale             = metadata.stale;
  }
  snapshot.metadata_provenance_mismatches =
    physical_counters_->metadata_provenance_mismatches.load(std::memory_order_relaxed);
  for (std::size_t i = 0; i < snapshot.split_physical_rejections.size(); ++i)
    snapshot.split_physical_rejections[i] =
      physical_counters_->rejections[i].load(std::memory_order_relaxed);
  return snapshot;
}

std::shared_ptr<sirius::pipeline::completion_handler> SiriusContext::window_completion(
  sirius::query_id_t id) const
{
  std::lock_guard lock(window_completions_mutex_);
  auto found = window_completions_.find(sirius::value_of(id));
  return found == window_completions_.end() ? nullptr : found->second;
}

void SiriusContext::record_late_failure(sirius::transparent::late_failure_cause cause) noexcept
{
  late_failures_[static_cast<size_t>(cause)].fetch_add(1, std::memory_order_relaxed);
}
void SiriusContext::record_late_replay(sirius::transparent::late_failure_cause cause,
                                       bool read_only) noexcept
{
  late_replays_[static_cast<size_t>(cause)].fetch_add(1, std::memory_order_relaxed);
  if (!read_only) late_replay_not_read_only_.fetch_add(1, std::memory_order_relaxed);
}
void SiriusContext::record_late_refusal(
  sirius::transparent::late_failure_condition condition) noexcept
{
  late_failure_no_replay_[static_cast<size_t>(condition)].fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_scan_certification(sirius::op::scan::eligibility_certificate const& cert)
{
  using sirius::op::scan::eligibility_verdict;
  if (cert.verdict == eligibility_verdict::not_evaluated) return;
  std::lock_guard<std::mutex> lock(certification_stats_mutex_);
  auto& stats = certification_stats_;
  ++stats.semantic_verdicts.at(static_cast<std::size_t>(cert.verdict) - 1);
  stats.certification_added_time_us_sum += cert.cost.added_time_us;
  stats.certification_added_time_us_max =
    std::max(stats.certification_added_time_us_max, cert.cost.added_time_us);
  stats.certification_added_bytes += cert.cost.added_bytes;
  stats.inherited_capture_bytes += cert.cost.inherited_capture_bytes;
  stats.certification_borrowed_files += cert.cost.borrowed_files;
  stats.delete_preparation_time_us += cert.cost.delete_preparation_time_us;
}

void SiriusContext::record_certification_budget(bool time, bool bytes, uint64_t lookups)
{
  std::lock_guard<std::mutex> lock(certification_stats_mutex_);
  certification_stats_.budget_exceeded[0] += time;
  certification_stats_.budget_exceeded[1] += bytes;
  certification_stats_.setting_lookups_per_attempt += lookups;
  if (time || bytes)
    SIRIUS_LOG_INFO("Scan certification budget exceeded: time={} bytes={}", time, bytes);
}

void SiriusContext::record_delete_preparation(uint64_t elapsed_us)
{
  std::lock_guard<std::mutex> lock(certification_stats_mutex_);
  certification_stats_.delete_preparation_time_us += elapsed_us;
}

void SiriusContext::record_scan_lowering(uint64_t contract)
{
  auto const* enabled = std::getenv("SIRIUS_ENABLE_TEST_OPTIONS");
  if (!enabled || std::string_view(enabled) != "1") return;
  std::lock_guard<std::mutex> lock(certification_stats_mutex_);
  ++certification_stats_.scan_lowerings[contract];
}

void SiriusContext::record_semantic_decline(sirius::op::scan::verdict_reason reason) noexcept
{
  auto const index = static_cast<std::size_t>(reason);
  if (index == 0 || index >= semantic_decline_counts_.size()) return;
  semantic_decline_counts_[index].fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_transparent_decline(sirius::transparent::decline_reason reason) noexcept
{
  using sirius::transparent::decline_reason;
  switch (reason) {
    case decline_reason::provider_internal:
      transparent_provider_internal_skip_count_.fetch_add(1, std::memory_order_relaxed);
      break;
    case decline_reason::hidden_catalog:
      transparent_hidden_catalog_skip_count_.fetch_add(1, std::memory_order_relaxed);
      break;
    case decline_reason::classification_failed:
      transparent_classification_failure_count_.fetch_add(1, std::memory_order_relaxed);
      break;
    case decline_reason::none: break;
  }
}

void SiriusContext::record_transparent_fallback_replan() noexcept
{
  transparent_fallback_replan_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_transparent_rebind_success() noexcept
{
  transparent_rebind_success_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_transparent_fallback() noexcept
{
  transparent_fallback_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_transparent_execution() noexcept
{
  transparent_execution_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_transparent_runtime_fallback() noexcept
{
  transparent_runtime_fallback_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_exists_minmax_rewrites(uint64_t count) noexcept
{
  exists_minmax_rewrite_count_.fetch_add(count, std::memory_order_relaxed);
}

void SiriusContext::record_partial_aggregate_pushdowns(uint64_t count) noexcept
{
  partial_aggregate_pushdown_count_.fetch_add(count, std::memory_order_relaxed);
}

void SiriusContext::record_equal_join_shares(uint64_t count) noexcept
{
  equal_join_share_count_.fetch_add(count, std::memory_order_relaxed);
}

void SiriusContext::record_subquery_aggregate_reuses(uint64_t count) noexcept
{
  subquery_aggregate_reuse_count_.fetch_add(count, std::memory_order_relaxed);
}

void SiriusContext::record_transparent_certificate_incomplete() noexcept
{
  transparent_certificate_incomplete_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_transparent_certificate_mismatch() noexcept
{
  transparent_certificate_mismatch_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_transparent_read_view_mismatch() noexcept
{
  transparent_read_view_mismatch_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_transparent_execution_rebuild() noexcept
{
  transparent_execution_rebuild_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_checkpoint_revalidation_failure() noexcept
{
  checkpoint_revalidation_failure_count_.fetch_add(1, std::memory_order_relaxed);
}

void SiriusContext::record_lease_held_at_replay() noexcept
{
  lease_held_at_replay_count_.fetch_add(1, std::memory_order_relaxed);
}

namespace {

// COPY FROM (including IMPORT DATABASE), CSV and single-file exports are
// DuckDB-only operations, not failed GPU attempts. Keep this eligibility gate
// separate from the option/schema validation of a GPU multipart Parquet COPY.
// The discard format writes nothing: the planner ends its query in a discard sink.
bool is_gpu_copy_candidate(PreparedStatementData const& prepared)
{
  if (!prepared.physical_plan) return false;
  auto const* root = &prepared.physical_plan->Root();
  while (root->type == PhysicalOperatorType::EXECUTE)
    root = &root->Cast<PhysicalExecute>().plan;
  if (root->type != PhysicalOperatorType::COPY_TO_FILE) return false;
  auto const& copy = root->Cast<PhysicalCopyToFile>();
  if (copy.function.name == sirius::op::kDiscardCopyFormat) return true;
  return copy.per_thread_output &&
         StringUtil::Lower(copy.function.name.GetIdentifierName()) == "parquet";
}

bool needs_limit_rebind(LogicalOperator const& op)
{
  if (op.type == LogicalOperatorType::LOGICAL_LIMIT) {
    auto const& limit = op.Cast<LogicalLimit>();
    auto const type   = limit.limit_val.Type();
    // A bound offset cannot make a percentage limit eligible.
    if (type == LimitNodeType::EXPRESSION_VALUE ||
        ((type == LimitNodeType::CONSTANT_VALUE || type == LimitNodeType::UNSET) &&
         limit.offset_val.Type() == LimitNodeType::EXPRESSION_VALUE)) {
      return true;
    }
  }
  return std::any_of(op.children.begin(), op.children.end(), [](auto const& child) {
    return needs_limit_rebind(*child);
  });
}

// With enable_duckdb_fallback off, surface a GPU plan-generation failure as a
// normal query error. Sanitize INTERNAL/FATAL (which would invalidate the whole
// database) to ExecutorException; keep other exception types as-is.
[[noreturn]] void rethrow_gpu_error_no_fallback(std::exception& e, const std::string& prefix)
{
  duckdb::ErrorData err(e);
  if (err.Type() == duckdb::ExceptionType::INTERNAL || err.Type() == duckdb::ExceptionType::FATAL) {
    throw duckdb::ExecutorException(prefix + err.RawMessage());
  }
  err.Throw(prefix);
}

enum class plan_decline_stage { replan, validation };

void apply_plan_decline_policy(std::exception_ptr error,
                               plan_decline_stage stage,
                               sirius::transparent::plan_source_policy const& source_policy,
                               std::string const& sql,
                               ClientContext& context,
                               SiriusContext& sirius_context)
{
  try {
    std::rethrow_exception(error);
  } catch (InterruptException&) {
    // Cancellation is never a fallback candidate — propagate as-is.
    throw;
  } catch (SiriusRuntimeUnavailableException& e) {
    // Keep the typed error for Sirius-owned S3 reads; replay local queries only when permitted.
    if (source_policy.reads_sirius_owned_s3() || sirius::references_sirius_owned_s3_parquet(sql)) {
      throw;
    }
    if (!duckdb_fallback_enabled(context)) { throw; }
    sirius::transparent::require_non_s3_cpu_replay(source_policy, sirius::sanitized_message(e));
    sirius_context.record_transparent_fallback();
    SIRIUS_LOG_INFO("Transparent execution fallback (runtime unavailable): {}",
                    sirius::sanitized_message(e));
  } catch (NotImplementedException& e) {
    auto const message = sirius::sanitized_message(e);
    sirius::transparent::require_s3_cpu_replay(source_policy, sql, message);
    if (!duckdb_fallback_enabled(context)) {
      rethrow_gpu_error_no_fallback(e, "GPU plan generation failed: ");
    }
    sirius::transparent::require_non_s3_cpu_replay(source_policy, message);
    sirius_context.record_transparent_fallback();
    if (stage == plan_decline_stage::replan) {
      SIRIUS_LOG_INFO("Transparent execution fallback (replan unsupported): {}", message);
    } else if (!message.starts_with("read-view mismatch:")) {
      SIRIUS_LOG_INFO("Transparent execution fallback (unsupported): {}", message);
    }
  } catch (sirius::not_implemented_exception& e) {
    auto const message = sirius::sanitized_message(e);
    sirius::transparent::require_s3_cpu_replay(source_policy, sql, message);
    if (!duckdb_fallback_enabled(context)) {
      throw NotImplementedException("GPU plan generation failed: " + message);
    }
    sirius::transparent::require_non_s3_cpu_replay(source_policy, message);
    sirius_context.record_transparent_fallback();
    if (stage == plan_decline_stage::replan) {
      SIRIUS_LOG_INFO("Transparent execution fallback (replan unsupported): {}", message);
    } else if (!message.starts_with("read-view mismatch:")) {
      SIRIUS_LOG_INFO("Transparent execution fallback (unsupported): {}", message);
    }
  } catch (std::exception& e) {
    auto const message = sirius::sanitized_message(e);
    sirius::transparent::require_s3_cpu_replay(source_policy, sql, message);
    if (!duckdb_fallback_enabled(context)) {
      rethrow_gpu_error_no_fallback(e, "GPU plan generation failed: ");
    }
    sirius::transparent::require_non_s3_cpu_replay(source_policy, message);
    sirius_context.record_transparent_fallback();
    if (stage == plan_decline_stage::replan) {
      SIRIUS_LOG_INFO("Transparent execution fallback (replan failed): {}", message);
    } else {
      SIRIUS_LOG_INFO("Transparent execution fallback: {}", message);
    }
  }
}

}  // namespace

bool duckdb_fallback_enabled(ClientContext& context)
{
  Value setting;
  if (context.TryGetCurrentSetting("enable_duckdb_fallback", setting) && !setting.IsNull()) {
    return setting.GetValue<bool>();
  }
  return true;
}

bool like_swar_fastpath_enabled(ClientContext& context)
{
  Value setting;
  if (context.TryGetCurrentSetting("like_swar_fastpath", setting) && !setting.IsNull()) {
    return setting.GetValue<bool>();
  }
  return true;
}

bool compressed_materialization_enabled(ClientContext& context)
{
  Value setting;
  if (context.TryGetCurrentSetting("enable_compressed_materialization", setting) &&
      !setting.IsNull()) {
    return setting.GetValue<bool>();
  }
  // Reached only when the extension option is not registered, which is every caller that runs
  // without a loaded Sirius extension.
  return sirius::operator_params{}.enable_compressed_materialization;
}

bool dictionary_carrier_enabled(ClientContext& context)
{
  // The exchange wire cannot send a dictionary, and decoding one at the exchange would leave the
  // operators above it planned for the carrier.
  if (query_operator_options(context)->distributed()) { return false; }
  Value setting;
  if (context.TryGetCurrentSetting("enable_dictionary_carrier", setting) && !setting.IsNull()) {
    return setting.GetValue<bool>();
  }
  return sirius::operator_params{}.enable_dictionary_carrier;
}

void print_cpu_fallback_banner(std::string_view reason)
{
  const bool tty  = ::isatty(::fileno(stdout)) != 0;
  const char* red = tty ? "\033[1;31m" : "";
  const char* off = tty ? "\033[0m" : "";
  std::string line(reason);
  std::replace(line.begin(), line.end(), '\n', ' ');
  std::replace(line.begin(), line.end(), '\r', ' ');
  std::fprintf(stdout,
               "%s=============================================\n"
               "Error in Sirius GPU execution, fallback to DuckDB\n"
               "Reason: %s\n"
               "=============================================%s\n",
               red,
               line.c_str(),
               off);
  std::fflush(stdout);
}

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
static void permit_original_paimon(sirius::transparent::plan_source_policy& source_policy)
{
  // No takeover or native execution occurred. Running the original bound
  // DuckDB plan here cannot replay a native scan or rebind its snapshot.
  // Preserve every other source veto, including mixed-plan restrictions.
  for (auto& scan : source_policy.scans) {
    if (scan.source == sirius::transparent::byte_source_class::native_reader &&
        scan.function_name == "paimon_scan") {
      scan.permits_cpu_replay = true;
      scan.reason.clear();
    }
  }
}

std::optional<SiriusContext::AdmittedQuery> SiriusContext::prepare_paimon(
  ExecutionContext& execution, const sirius::transparent::PhysicalSiriusExecution& op)
{
  auto& context = execution.client;
  auto conn     = get_sirius_connection_state(context);
  auto logical  = std::move(op.logical_plan_);
  if (!logical || !conn || !conn->all_paimon_inputs_verified() || !op.logical_original_views_ ||
      op.logical_original_views_->planning_generation != conn->planning_generation() ||
      !op.cpu_fallback_prepared_ || op.plan_rewritten_ ||
      op.captured_transaction_id_ != context.transaction.ActiveTransaction().global_transaction_id)
    throw InvalidInputException("Paimon validated plan expired; refusing SQL rebind");
  if (conn->execution_window_active || conn->has_pinned_update_guard())
    throw InvalidInputException("Nested Paimon admission is unsupported");

  // Never wait for execution capacity while holding a HOST reservation.
  // DuckDB installs the result buffer before launching tasks. Close clears
  // it under the executor mutex before draining workers, without setting
  // the client interrupt flag. Check the actual collector: a custom hook
  // can return DuckDB's default sink even if Close already cleared its buffer.
  auto& executor      = Executor::Get(context);
  auto sink           = execution.pipeline ? execution.pipeline->GetSink() : nullptr;
  bool const buffered = sink && sink->type == PhysicalOperatorType::RESULT_COLLECTOR &&
                        !sink->Cast<PhysicalResultCollector>().BuildsOwnResult();
  auto check_cancel = [&] {
    context.BlockingInterruptCheck();
    if (buffered && !executor.GetResultBuffer()) throw InterruptException();
  };
  auto check_wait = [&] {
    if (get_runtime_health() == runtime_health::UNAVAILABLE) throw_runtime_unavailable();
    check_cancel();
  };
  using admission = sirius::exec::query_admission;
  // Track the full prepare_paimon stack frame on paimon_grant_ without
  // limiting concurrency, so release_resources() drains threads waiting on
  // paimon_admission_ before destroying SiriusContext members.
  auto prepare_scope = paimon_grant_->acquire(admission::access::planning, check_wait);
  auto permit_owner  = std::make_shared<admission::permit>(
    paimon_admission_->acquire(admission::access::query, check_wait));
  // This permit also excludes maintenance. A second planning or query
  // acquire could deadlock behind maintenance waiting for this very permit.
  admission::permit execution_slot;
  try {
    using clock = std::chrono::steady_clock;
    std::optional<clock::time_point> host_deadline;
    execution_slot = admission_.acquire(admission::access::query, check_wait);
    for (;;) {
      auto grant_owner = std::make_shared<admission::permit>(
        paimon_grant_->acquire(admission::access::query, check_wait));
      check_cancel();
      if (get_scan_manager().pin_registry_epoch() != op.validated_plan_pin_epoch_)
        throw InvalidInputException("Paimon validated plan expired; refusing SQL rebind");
      try {
        sirius::planner::admit_paimon_query(*logical,
                                            conn->paimon_input_count(),
                                            context,
                                            buffered,
                                            permit_owner,
                                            std::move(grant_owner));
        break;
      } catch (sirius::planner::paimon_host_contention const& pressure) {
        // The failed call already dropped the grant. Keep only FIFO position and
        // shutdown protection, so maintenance and executing queries can free HOST.
        execution_slot.reset();
        check_wait();
        if (!host_deadline) {
          // BlockingInterruptCheck owns both local and outer DuckDB deadlines.
          // With neither, preserve the old backoff sum (2+4+8+16+7*25 ms) as one
          // compatibility grace period, never restarted by partial releases.
          bool const timed =
            context.query_deadline.IsValid() ||
            (context.base_context && context.base_context->query_deadline.IsValid());
          host_deadline =
            timed ? clock::time_point::max() : clock::now() + std::chrono::milliseconds{205};
        }

        // cuCascade's blocking reservation cannot be interrupted and would
        // reserve twice. Sample the same block pool without taking a slot.
        auto hosts = get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
        if (hosts.empty()) throw;
        auto check_retry = [&] {
          check_wait();
          if (clock::now() >= *host_deadline) throw;
        };
        // Start at the old cancellation cadence for short holds, then back
        // off to the SDK wait cadence without re-entering execution admission.
        auto poll = std::chrono::milliseconds{1};
        while (hosts.front()->get_available_memory() < pressure.minimum_available) {
          std::this_thread::sleep_until(std::min(*host_deadline, clock::now() + poll));
          check_retry();
          poll = std::min(poll * 2, sirius::planner::paimon_interrupt_poll);
        }
        // acquire checks synchronously on entry and again before granting.
        execution_slot = admission_.acquire(admission::access::query, check_retry);
      }
    }
    permit_owner.reset();
    auto validated = sirius::transparent::validate_gpu_plan(*this,
                                                            context,
                                                            *op.cpu_fallback_prepared_,
                                                            std::move(logical),
                                                            op.logical_plan_origin_,
                                                            &*op.logical_original_views_,
                                                            op.cte_reader_proofs_,
                                                            op.query_sql_,
                                                            conn.get());
    check_cancel();
    // Only the DuckDB task may check deadlines and the result buffer during
    // open, startup and await. Scan workers only observe the interrupt flag.
    auto interrupted = [&context, &executor, buffered, owner = std::this_thread::get_id()] {
      if (std::this_thread::get_id() != owner) return context.IsInterrupted();
      context.BlockingInterruptCheck();
      return buffered && !executor.GetResultBuffer();
    };
    AdmittedQuery admitted(*this, std::move(execution_slot), interrupted);
    op.validated_sirius_plan_ = std::move(validated.plan);
    return admitted;
  } catch (std::exception& error) {
    // Keep the native replay veto intact for execution. Only a rolled-back
    // eligibility refusal or an unsupported parent before preparation can
    // run the original bound plan, after dropping all admission and grant owners.
    logical.reset();
    execution_slot.reset();
    permit_owner.reset();
    auto policy = op.source_policy_;
    if (conn->paimon_request() &&
        (dynamic_cast<sirius::planner::paimon_read_plan_declined*>(&error) ||
         (!conn->paimon_request()->preparation_started &&
          (dynamic_cast<NotImplementedException*>(&error) ||
           dynamic_cast<sirius::not_implemented_exception*>(&error))))) {
      // Recheck before replay, without masking an earlier terminal failure
      // when a deadline passes during cleanup.
      check_cancel();
      permit_original_paimon(policy);
    }
    apply_plan_decline_policy(std::current_exception(),
                              plan_decline_stage::validation,
                              policy,
                              op.query_sql_,
                              context,
                              *this);
    return std::nullopt;
  }
}
#endif

RebindQueryInfo SiriusContext::OnFinalizePrepare(ClientContext& context,
                                                 PreparedStatementData& statement,
                                                 PreparedStatementMode mode)
{
  auto* target = &statement;
  if (statement.statement_type == StatementType::PREPARE_STATEMENT && statement.physical_plan &&
      statement.physical_plan->Root().type == PhysicalOperatorType::PREPARE) {
    auto& inner = statement.physical_plan->Root().Cast<PhysicalPrepare>().prepared;
    if (inner->physical_plan) target = inner.get();
  }
  auto& prepared = *target;
  if (!is_internal_query_active(context)) {
    reject_update_to_pinned_table(*this, context, prepared);
  }
  if (is_internal_query_active(context)) { return RebindQueryInfo::DO_NOT_REBIND; }
  // A gateway sends settings between a query's number and its statement (gpu_execution): a SET
  // leaves the number it holds to the connection's next statement. It holds it until it ends,
  // not until here: a SET VARIABLE can run a query, which a cancel of the number must reach.
  if (statement.statement_type == StatementType::SET_STATEMENT) {
    if (auto* session = distributed()) { session->mark_setting(context.GetConnectionId()); }
  }
  auto conn_state = get_sirius_connection_state(context);

  // DuckDB has already built its CPU plan, from the logical plan the pre-optimize hook may have
  // rewritten for the GPU. When Sirius then leaves such a query to DuckDB, have DuckDB plan the
  // statement once more: `replan_for_cpu` keeps both optimizer hooks out of that pass, and DuckDB
  // does not call this function again, so the query runs the plan DuckDB makes alone.
  auto const leave_to_duckdb = [&]() {
    if (!conn_state || !conn_state->plan_rewritten()) { return RebindQueryInfo::DO_NOT_REBIND; }
    conn_state->replan_for_cpu();
    record_transparent_fallback_replan();
    SIRIUS_LOG_INFO("Transparent execution: planning again without the GPU rewrites");
    return RebindQueryInfo::ATTEMPT_TO_REBIND;
  };

  // If the optimizer hook captured a plan FOR THIS planning attempt, use it.
  // A generation mismatch (e.g. a leftover from Connection::ExtractPlan, which
  // never reaches finalize) is dropped rather than consumed — a stale plan can
  // bind different objects than the current statement (search path / catalog
  // drift) and must never be executed. Otherwise (no capture, or a LogicalGet
  // whose bind_data isn't serializable so plan->Copy() failed), re-plan from
  // the unbound SQL statement — this is what gpu_execution(...) does
  // internally and it works even when LogicalGet::Copy can't.
  //
  // Consume the capture before deciding so a declined attempt leaves none behind.
  // Binder properties retain hidden catalog references even when hooks are disabled
  // or optimization removes scans. Decide before the GPU gate and SQL replan.
  unique_ptr<LogicalOperator> logical_plan;
  std::optional<sirius::op::scan::logical_bound_read_view_capture> logical_original_views;
  std::shared_ptr<sirius::planner::delim_cte_proofs const> cte_reader_proofs;
  bool declined_attempt = false;
  if (conn_state) {
    logical_plan           = conn_state->take_captured_plan_if_current();
    logical_original_views = conn_state->take_captured_original_views_if_current();
    cte_reader_proofs      = conn_state->take_captured_cte_reader_proofs_if_current();
    using sirius::transparent::decline_reason;
    auto reason = sirius::transparent::should_use_duckdb(context, nullptr, &prepared.properties);
    declined_attempt = reason != decline_reason::none;
    // A failed classification is not proof of a safe CPU predicate. Preserve
    // internal connection isolation and never attempt a GPU plan on this path.
    if (declined_attempt && (reason == decline_reason::provider_internal ||
                             !sirius::planner::paimon_sql_request::enabled(context)))
      return leave_to_duckdb();
  }
  auto const candidate_source = logical_plan ? sirius::transparent::candidate_origin::copy
                                             : sirius::transparent::candidate_origin::replan;
  // The proofs describe the captured plan only; a plan replanned from SQL gets none.
  if (candidate_source != sirius::transparent::candidate_origin::copy) {
    cte_reader_proofs.reset();
  }
  // Mirror the optimizer hook's gpu_execution gate: when transparent execution
  // is disabled (e.g. compare_gpu_vs_cpu's CPU run after SET gpu_execution=false),
  // never rewrite the physical plan even if we could.
  {
    duckdb::Value setting;
    auto have_setting = context.TryGetCurrentSetting("gpu_execution", setting);
    if (!have_setting || setting.IsNull() || !setting.GetValue<bool>()) {
      return RebindQueryInfo::DO_NOT_REBIND;
    }
  }
  if (!is_initialized_) { return RebindQueryInfo::DO_NOT_REBIND; }

  // In v2, SQL and C++ prepared executions both have an EXECUTE wrapper.
  auto const* underlying = &prepared;
  if (prepared.statement_type == StatementType::EXECUTE_STATEMENT && prepared.physical_plan &&
      prepared.physical_plan->Root().type == PhysicalOperatorType::EXECUTE) {
    underlying = prepared.physical_plan->Root().Cast<PhysicalExecute>().prepared.get();
  }
  auto const statement_type = underlying->statement_type;
  bool const sirius_runs_it =
    statement_type == StatementType::SELECT_STATEMENT ||
    (statement_type == StatementType::COPY_STATEMENT && is_gpu_copy_candidate(prepared));
  if (!sirius_runs_it) {
    // A plain EXPLAIN keeps a rewritten plan: it describes what the GPU is given and executes
    // nothing. A statement that executes (EXPLAIN ANALYZE, DML with RETURNING, a COPY Sirius does
    // not take) gets the plan DuckDB makes alone.
    bool const plain_explain = statement_type == StatementType::EXPLAIN_STATEMENT &&
                               !(prepared.physical_plan && prepared.physical_plan->Root().type ==
                                                             PhysicalOperatorType::EXPLAIN_ANALYZE);
    // CTAS, CSV COPY and EXPLAIN ANALYZE can execute a filtered scan even
    // when the extension optimizer never saw it. Do not publish opaque rows.
    if (!plain_explain && prepared.physical_plan &&
        (!conn_state || !conn_state->all_paimon_inputs_verified()) &&
        sirius::planner::paimon_sql_request::enabled(context) &&
        sirius::transparent::contains_paimon_scan(
          sirius::transparent::derive_plan_source_policy(prepared.physical_plan->Root(), context)))
      throw InvalidInputException("Cannot verify Paimon predicates outside transparent planning");
    return plain_explain ? RebindQueryInfo::DO_NOT_REBIND : leave_to_duckdb();
  }
  // Try to capture the SQL string while the active query context is alive —
  // PreparedStatementData::unbound_statement isn't populated until *after*
  // OnFinalizePrepare returns (see ClientContext::PrepareInternal in DuckDB).
  // ClientContext::GetCurrentQuery() unconditionally derefs active_query;
  // outside a query lifecycle (e.g. plain Prepare()) it would throw, so guard
  // it. When the SQL is unavailable we still proceed with the captured plan
  // (which covers the common cases including prepared statements).
  std::string current_query_sql;
  try {
    current_query_sql = context.GetCurrentQuery();
  } catch (std::exception&) {
    current_query_sql.clear();
  }
  auto source_policy = prepared.physical_plan ? sirius::transparent::derive_plan_source_policy(
                                                  prepared.physical_plan->Root(), context)
                                              : sirius::transparent::plan_source_policy{{}, false};

  // Rebinding SQL or copying the table function can select a newer snapshot.
  // EXECUTE only names the statement. Before a SQL replan, check the saved syntax
  // too, in case DuckDB eliminated the scan with extension hooks disabled.
  auto const physical_paimon = sirius::transparent::contains_paimon_scan(source_policy);
  if (declined_attempt && !physical_paimon && (!conn_state || !conn_state->has_bound_paimon()))
    return leave_to_duckdb();
  bool retained_paimon = false;
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  retained_paimon =
    !declined_attempt && physical_paimon && conn_state &&
    conn_state->all_paimon_inputs_verified() && !query_operator_options(context)->distributed() &&
    logical_plan && logical_original_views && !conn_state->plan_rewritten() &&
    mode == PreparedStatementMode::PREPARE_AND_EXECUTE &&
    statement.statement_type == StatementType::SELECT_STATEMENT &&
    source_policy.discovery_complete &&
    source_policy.scans.size() == conn_state->paimon_request()->inputs.size() &&
    std::all_of(source_policy.scans.begin(), source_policy.scans.end(), [](auto const& scan) {
      return scan.source == sirius::transparent::byte_source_class::native_reader;
    });
#endif
  if (!retained_paimon &&
      ((conn_state && conn_state->has_bound_paimon()) || physical_paimon ||
       (!logical_plan && underlying->unbound_statement &&
        sirius::transparent::contains_paimon_scan(*underlying->unbound_statement)))) {
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    permit_original_paimon(source_policy);
#endif
    auto const allow_fallback = duckdb_fallback_enabled(context);
    sirius::transparent::require_bound_paimon_fallback(
      source_policy,
      current_query_sql,
      allow_fallback,
      !allow_fallback && conn_state ? conn_state->paimon_diagnostic() : std::string{});
    if (conn_state && conn_state->plan_rewritten()) {
      throw NotImplementedException("Cannot replay a rewritten Paimon plan");
    }
    auto const captured = conn_state ? conn_state->paimon_input_count() : 0;
    if ((physical_paimon || captured) &&
        (!conn_state || !conn_state->all_paimon_inputs_verified()) &&
        sirius::planner::paimon_sql_request::enabled(context)) {
      auto const scans =
        std::count_if(source_policy.scans.begin(), source_policy.scans.end(), [](auto const& scan) {
          return StringUtil::CIEquals(scan.function_name, "paimon_scan");
        });
      sirius::transparent::require_safe_paimon_predicates(context,
                                                          underlying->unbound_statement.get(),
                                                          current_query_sql,
                                                          std::max<size_t>(scans, captured));
      // A search-path macro can hide a filtered, aliased scan behind the
      // very same name. Resolve its catalog kind without rebinding the scan.
      if (Catalog::GetEntry(
            context, CatalogType::TABLE_FUNCTION_ENTRY, QualifiedName(Identifier("paimon_scan")))
            .type != CatalogType::TABLE_FUNCTION_ENTRY)
        throw InvalidInputException("Cannot verify Paimon predicates through a table macro");
    }
    record_transparent_fallback();
    return RebindQueryInfo::DO_NOT_REBIND;
  }

  if (!logical_plan) {
    if (current_query_sql.empty()) { return leave_to_duckdb(); }
    try {
      InternalQueryGuard guard(context);  // suppress recursive optimizer hooks
      duckdb::Value churn_setting;
      if (context.TryGetCurrentSetting("sirius_test_read_view_churn_path", churn_setting) &&
          !churn_setting.IsNull() && !churn_setting.ToString().empty()) {
        auto const destination = std::filesystem::path(churn_setting.ToString());
        std::optional<std::filesystem::path> source;
        for (auto const& entry : std::filesystem::directory_iterator(destination.parent_path())) {
          if (entry.is_regular_file() && entry.path() != destination &&
              entry.path().extension() == ".parquet") {
            source = entry.path();
            break;
          }
        }
        if (!source) {
          throw std::runtime_error("read-view churn hook found no source parquet file");
        }
        std::filesystem::copy_file(*source, destination);
      }
      Parser parser(context);
      parser.ParseQuery(current_query_sql);
      if (parser.statements.size() != 1) { return leave_to_duckdb(); }
      if (sirius::transparent::contains_paimon_scan(*parser.statements[0])) {
        throw NotImplementedException("Table function 'paimon_scan' is not supported in Sirius");
      }
      Planner planner(context);
      planner.CreatePlan(std::move(parser.statements[0]));
      if (!planner.plan) { throw ExecutorException("replan produced no logical plan"); }
      Optimizer optimizer(*planner.binder, context);
      logical_plan = optimizer.Optimize(std::move(planner.plan));
    } catch (std::exception&) {
      apply_plan_decline_policy(std::current_exception(),
                                plan_decline_stage::replan,
                                source_policy,
                                current_query_sql,
                                context,
                                *this);
      return leave_to_duckdb();
    }
    if (!logical_plan) { return leave_to_duckdb(); }
  }

  // In DuckDB v2, both SQL PREPARE and C++ Connection::Prepare use a PREPARE wrapper.
  // DuckDB can fold a parameter out of a LIMIT expression but leave it tagged as an
  // expression. OnRebindPreparedStatement requests a plan with bound values at EXECUTE.
  if (statement.statement_type == StatementType::PREPARE_STATEMENT && !prepared.value_map.empty() &&
      needs_limit_rebind(*logical_plan)) {
    return leave_to_duckdb();
  }

  bool took_over = false;
  try {
    // Copy can rebind table functions, whose bind callbacks may acquire maintenance access.
    // Finish it before taking a planning permit so maintenance cannot wait on our own permit.
    duckdb::unique_ptr<duckdb::LogicalOperator> validation_plan;
    // An execution that cannot use the validated plan plans a parameterless SELECT again from its
    // text, through the optimizer hooks, so that statement needs no template. Retained Paimon
    // defers validation to first execution and hands logical_plan directly to the operator.
    bool const replannable = !retained_paimon &&
                             candidate_source == sirius::transparent::candidate_origin::copy &&
                             statement.statement_type == StatementType::SELECT_STATEMENT &&
                             prepared.value_map.empty() && !current_query_sql.empty();
    bool plan_is_copyable = !retained_paimon && !replannable;
    if (plan_is_copyable) {
      try {
        validation_plan = sirius::transparent::copy_logical_plan(*logical_plan, context);
      } catch (NotImplementedException&) {
        plan_is_copyable = false;
      }
    }

    // Protect pin-registry reads and GPU plan validation against maintenance. Both SQL
    // replanning and logical-plan copying must finish before entering this window.
    // Keep acquisition inside this try so runtime-unavailable errors use the fallback below.
    SlotGuard plan_window(*this, context, sirius::exec::query_admission::access::planning);
    // Without a copy, validation consumes the logical plan. An execution that cannot use the
    // validated plan then plans from SQL again.
    // Submit can return without driving the source. Keep the one-shot bound plan
    // but no HOST grant or admission while another connection uses this thread.
    sirius::transparent::validated_gpu_plan validated{};
    if (retained_paimon) {
      validated.pin_epoch = get_scan_manager().pin_registry_epoch();
    } else {
      validated = sirius::transparent::validate_gpu_plan(
        *this,
        context,
        prepared,
        std::move(plan_is_copyable ? validation_plan : logical_plan),
        candidate_source,
        logical_original_views ? &*logical_original_views : nullptr,
        cte_reader_proofs,
        current_query_sql,
        conn_state.get());
    }
    if (context.IsInterrupted()) {
      // The plan never runs. Its query, if numbered, fails on every worker and retires here, as
      // when distribute_plan throws: a peer would wait for this worker.
      auto* session = validated.distributed_query != 0 ? distributed() : nullptr;
      if (auto const service = session ? session->service() : nullptr) {
        try {
          service->abort(validated.distributed_query, "interrupted while planning");
          service->forget(validated.distributed_query);
        } catch (...) {  // best effort: the interrupt goes on
        }
      }
      throw InterruptException();
    }

    // Stash DuckDB's CPU plan before overwriting it, wrapped in a minimal
    // PreparedStatementData. On a runtime GPU failure PhysicalSiriusExecution runs
    // it on a private Executor in the same transaction. It's collector-free here —
    // exactly what GetResultCollector expects at execute time.
    auto cpu_fallback           = make_shared_ptr<PreparedStatementData>(statement_type);
    cpu_fallback->types         = prepared.types;
    cpu_fallback->names         = prepared.names;
    cpu_fallback->properties    = prepared.properties;
    cpu_fallback->physical_plan = std::move(prepared.physical_plan);

    // Create a new DuckDB PhysicalPlan containing our custom operator.
    auto new_physical_plan = make_uniq<PhysicalPlan>(Allocator::Get(context));
    auto& sirius_op        = new_physical_plan->Make<sirius::transparent::PhysicalSiriusExecution>(
      std::move(logical_plan),
      candidate_source,
      std::move(logical_original_views),
      std::move(validated.physical_original_views),
      current_query_sql,
      prepared.types,
      prepared.names,
      std::move(cpu_fallback),
      source_policy,
      0,
      std::move(validated.plan),
      validated.pin_epoch,
      context.transaction.ActiveTransaction().global_transaction_id,
      std::move(cte_reader_proofs),
      validated.distributed_query,
      conn_state && conn_state->plan_rewritten());
    new_physical_plan->SetRoot(sirius_op);

    // Replace the DuckDB CPU physical plan.
    prepared.physical_plan = std::move(new_physical_plan);
    took_over              = true;
    record_transparent_rebind_success();

    SIRIUS_LOG_INFO("Transparent execution: physical plan replaced with GPU operator");
  } catch (std::exception&) {
    apply_plan_decline_policy(std::current_exception(),
                              plan_decline_stage::validation,
                              source_policy,
                              current_query_sql,
                              context,
                              *this);
  }

  return took_over ? RebindQueryInfo::DO_NOT_REBIND : leave_to_duckdb();
}

RebindQueryInfo SiriusContext::OnRebindPreparedStatement(ClientContext& context,
                                                         BindPreparedStatementCallbackInfo& info,
                                                         RebindQueryInfo current_rebind)
{
  if (is_internal_query_active(context)) { return current_rebind; }
  auto& prepared = info.prepared_statement;
  // A rebind can change the target table. Finalize validates the new physical plan.
  if (current_rebind == RebindQueryInfo::DO_NOT_REBIND) {
    reject_update_to_pinned_table(*this, context, prepared);
  }

  // Bind parameter values before GPU planning, including values whose types match
  // the cached CPU plan and therefore do not trigger DuckDB's own rebind.
  Value enabled;
  if ((prepared.statement_type == StatementType::SELECT_STATEMENT ||
       prepared.statement_type == StatementType::COPY_STATEMENT) &&
      !prepared.value_map.empty() && is_initialized_ &&
      context.TryGetCurrentSetting("gpu_execution", enabled) && !enabled.IsNull() &&
      enabled.GetValue<bool>()) {
    return RebindQueryInfo::ATTEMPT_TO_REBIND;
  }
  // Only Sirius-backed statements need an extra rebind to recheck GPU eligibility
  // after data changes. Retain DuckDB's normal caching for CPU and table-function plans.
  if (!prepared.unbound_statement || !prepared.physical_plan) return current_rebind;
  auto& root = prepared.physical_plan->Root();
  if (root.type == sirius::transparent::PhysicalSiriusExecution::TYPE &&
      dynamic_cast<sirius::transparent::PhysicalSiriusExecution*>(&root) != nullptr) {
    return RebindQueryInfo::ATTEMPT_TO_REBIND;
  }
  return current_rebind;
}

void SiriusContext::throw_if_not_initialized() const
{
  if (!is_initialized_) { throw std::runtime_error("Sirius context is not initialized."); }
}

sirius::exec::query_admission::permit SiriusContext::acquire_query_lifecycle_slot(
  ClientContext* context,
  sirius::exec::query_admission::access kind,
  const sirius::exec::cancel_token* token)
{
  const sirius::exec::query_admission::permit* writer = nullptr;
  if (context) {
    auto state = get_sirius_connection_state(*context);
    if (state && state->execution_window_active)
      throw InvalidInputException(
        "Nested Sirius execution windows are unsupported; concurrent FFI fragments require "
        "separate execution contexts");
    if (state && state->has_pinned_update_guard()) {
      if (kind == sirius::exec::query_admission::access::maintenance)
        throw InvalidInputException(
          "Sirius maintenance cannot run inside a guarded update-producing statement");
      writer = &state->pinned_update_guard();
    }
  }
  return acquire_window_permit(
    kind,
    [context, token]() noexcept {
      return (context && context->IsInterrupted()) || (token && token->cancelled());
    },
    writer);
}

sirius::exec::query_admission::permit SiriusContext::acquire_window_permit(
  sirius::exec::query_admission::access kind,
  const std::function<bool()>& interrupted,
  const sirius::exec::query_admission::permit* writer)
{
  return admission_.acquire(
    kind,
    [&] {
      if (get_runtime_health() == runtime_health::UNAVAILABLE) throw_runtime_unavailable();
      if (interrupted && interrupted()) throw InterruptException();
    },
    writer);
}

// ================= Free Functions ================= //

sirius::operator_params& session_operator_params(ClientContext& context)
{
  auto state   = get_sirius_connection_state(context);
  auto runtime = context.registered_state->Get<SiriusContext>("sirius_state");
  if (!state)
    state = context.registered_state->GetOrCreate<SiriusConnectionState>("sirius_connection_state");
  if (!state->operator_overrides)
    state->operator_overrides =
      runtime ? runtime->get_config().get_operator_params() : sirius::operator_params{};
  return *state->operator_overrides;
}

sirius::compression_config& session_compression_config(ClientContext& context)
{
  auto state   = get_sirius_connection_state(context);
  auto runtime = context.registered_state->Get<SiriusContext>("sirius_state");
  if (!state)
    state = context.registered_state->GetOrCreate<SiriusConnectionState>("sirius_connection_state");
  if (!state->compression_overrides)
    state->compression_overrides =
      runtime ? runtime->get_config().get_compression_config() : sirius::compression_config{};
  return *state->compression_overrides;
}

std::shared_ptr<const sirius::operator_params> query_operator_options(ClientContext& context)
{
  auto state = get_sirius_connection_state(context);
  if (state && state->execution_options) return state->execution_options;
  auto options = std::make_shared<sirius::operator_params>(session_operator_params(context));
  options->like_swar_fastpath = like_swar_fastpath_enabled(context);
  return options;
}

void install_configured_log_sink(DatabaseInstance* db)
{
  std::lock_guard log_lock(Config::logging_mutex);
  auto parsed_level = sirius::log::string_to_enum(Config::LOG_LEVEL);
  auto lvl          = parsed_level.value_or(sirius::log::level::info);

  const std::string& backend = Config::LOG_BACKEND;
  if (backend == "spdlog") {
    auto flush =
      Config::LOG_FLUSH_SECONDS <= 0
        ? std::nullopt
        : std::optional<std::chrono::milliseconds>{std::chrono::seconds{Config::LOG_FLUSH_SECONDS}};
    auto sink = sirius::log::make_spdlog_owning_sink({Config::LOG_DIR, flush});
    sirius::log::set_sink(std::move(sink), lvl);
    // Warn only once the sink is installed, so the message actually reaches it.
    if (!parsed_level) {
      SIRIUS_LOG_WARN("Unknown log level '{}', defaulting to info", Config::LOG_LEVEL);
    }
  } else if (backend == "noop") {
    // The noop sink accepts nothing, so the mirror mutes cuCascade's gate as well.
    sirius::log::set_sink(sirius::log::make_noop_sink());
  } else if (backend == "duckdb") {
    // Needs a DatabaseInstance; with none, defer and leave the current sink.
    // DuckDB applies its own level to Sirius and cuCascade records alike; see
    // duckdb_sink::min_accepted_level.
    if (db) { sirius::log::set_sink(sirius::log::make_duckdb_sink(*db), lvl); }
  } else if (db) {
    // Only report a bad backend on the db path; the db-less call is best-effort
    // and must not throw.
    throw InvalidInputException("Unknown sirius_log_backend '%s' (expected: duckdb, spdlog, noop)",
                                backend);
  }
}

logging_load_transaction::logging_load_transaction()
  : log_lock_(Config::logging_mutex),
    previous_sink_(sirius::log::get_sink()),
    previous_backend_(Config::LOG_BACKEND),
    previous_dir_(Config::LOG_DIR),
    previous_level_(Config::LOG_LEVEL)
{
}

logging_load_transaction::~logging_load_transaction()
{
  if (committed_) { return; }
  Config::LOG_BACKEND = std::move(previous_backend_);
  Config::LOG_DIR     = std::move(previous_dir_);
  Config::LOG_LEVEL   = std::move(previous_level_);
  try {
    if (sirius::log::get_sink() != previous_sink_) { sirius::log::set_sink(previous_sink_); }
  } catch (...) {
    // Flushing the discarded sink failed; the load's own error is the one to report.
  }
}

SiriusContextExtensionCallback::SiriusContextExtensionCallback(DatabaseInstance* db)
  : disabled_(sirius_disabled_by_env())
{
  std::lock_guard log_lock(Config::logging_mutex);
  auto const previous_log_backend = Config::LOG_BACKEND;
  auto const previous_log_dir     = Config::LOG_DIR;
  auto const previous_log_level   = Config::LOG_LEVEL;
  auto const* backend_env         = std::getenv("SIRIUS_LOG_BACKEND");
  auto const* log_dir_env         = std::getenv("SIRIUS_LOG_DIR");
  auto const* level_env           = std::getenv("SIRIUS_LOG_LEVEL");
  if (backend_env) {
    std::string_view const backend{backend_env};
    if (backend != "duckdb" && backend != "spdlog" && backend != "noop") {
      throw InvalidInputException(
        "SIRIUS_LOG_BACKEND must be one of: duckdb, spdlog, noop; got '%s'", backend_env);
    }
  }
  if (level_env && !sirius::log::string_to_enum(level_env)) {
    throw InvalidInputException(
      "SIRIUS_LOG_LEVEL must be one of: trace, debug, info, warn, error, critical, off; got '%s'",
      level_env);
  }
  if (backend_env) { Config::LOG_BACKEND = backend_env; }
  if (log_dir_env) { Config::LOG_DIR = log_dir_env; }
  if (level_env) { Config::LOG_LEVEL = level_env; }
  // Install now so the sink captures the logs emitted by read_config_file_if_exists() below.
  try {
    install_configured_log_sink(db);
  } catch (...) {
    Config::LOG_BACKEND = previous_log_backend;
    Config::LOG_DIR     = previous_log_dir;
    Config::LOG_LEVEL   = previous_log_level;
    throw;
  }
  read_config_file_if_exists();
}

void SiriusContextExtensionCallback::initialize_context()
{
  if (disabled_ || context_) { return; }

  auto context = duckdb::make_shared_ptr<SiriusContext>();
  // Every pool Sirius owns is started in here, on whatever thread runs the LOAD.
  sirius::util::scoped_process_affinity const affinity;
  if (affinity.changed()) {
    SIRIUS_LOG_INFO(
      "SiriusContext: initializing with the main thread's CPU set; "
      "new threads inherit that set");
  }
  context->initialize(config_);
  write_effective_config_file(context->get_config(), config_.get_user_config());
  context_ = std::move(context);
}

void SiriusContextExtensionCallback::OnConnectionOpened(ClientContext& context)
{
  SIRIUS_LOG_INFO("Connection opened.");
  if (context_) {
    context.registered_state->Insert("sirius_state", context_);
    // Each connection gets its OWN per-connection state (planning generation,
    // capture, label, guard depths) — unlike the shared SiriusContext above.
    context.registered_state->Insert("sirius_connection_state",
                                     duckdb::make_shared_ptr<SiriusConnectionState>());
    // sirius_stream_source's bind, and any streaming_fragment built on this connection, resolve
    // declared-stream schemas through a per-connection catalog — without this, both fail
    // immediately on every normal (transparent) connection instead of just the FFI's own.
    context.registered_state->Insert(sirius::exec::stream_bind_catalog::kStateKey,
                                     duckdb::make_shared_ptr<sirius::exec::stream_bind_catalog>());
  }
}

void SiriusContextExtensionCallback::OnConnectionClosed(ClientContext& context)
{
  SIRIUS_LOG_INFO("Connection closed.");
  if (context_) { context_->release_distributed_connection(context); }
  // remove the context from the registered state
  context.registered_state->Remove("sirius_state");
  context.registered_state->Remove("sirius_connection_state");
  context.registered_state->Remove(sirius::exec::stream_bind_catalog::kStateKey);
}

void SiriusContextExtensionCallback::OnExtensionLoaded(DatabaseInstance& db, const string& name)
{
  SIRIUS_LOG_INFO("Extension loaded: {}", name);
}

void SiriusContextExtensionCallback::OnBeginExtensionLoad(DatabaseInstance& db, const string& name)
{
  SIRIUS_LOG_INFO("Beginning to load extension: {}", name);
}

void SiriusContextExtensionCallback::OnExtensionLoadFail(DatabaseInstance& db,
                                                         const string& name,
                                                         const ErrorData& error)
{
  SIRIUS_LOG_ERROR("Failed to load extension: {}. Error: {}", name, error.RawMessage());
}

void SiriusContextExtensionCallback::read_config_file_if_exists()
{
  // Check for explicit disable (used by benchmarks/tests that need pure CPU execution)
  if (disabled_) {
    SIRIUS_LOG_INFO("Sirius disabled via SIRIUS_DISABLE environment variable.");
    return;
  }

  auto config_path = get_config_file_path();
  if (config_path && std::filesystem::exists(*config_path)) {
    config_ = sirius::parsed_sirius_config::from_file(*config_path);
    SIRIUS_LOG_INFO("Loaded Sirius configuration from file: {}", *config_path);
  } else if (config_path) {
    // SIRIUS_CONFIG_FILE was explicitly set but points to a non-existent file — error
    auto msg = "SIRIUS_CONFIG_FILE points to non-existent file: " + *config_path;
    SIRIUS_LOG_ERROR("{}", msg);
    throw std::runtime_error(msg);
  } else {
    SIRIUS_LOG_INFO(
      "No sirius.yaml found (checked $SIRIUS_CONFIG_FILE, ./sirius.yaml, "
      "~/.sirius/sirius.yaml). Using defaults.");
  }
}

}  // namespace duckdb
