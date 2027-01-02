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

// Implementation of sirius/ffi.hpp. This translation unit sees the heavy internal types so
// consumers (e.g. the Rust bindings) never include sirius_context.hpp.

#include "config.hpp"                                    // duckdb::Config::LOG_*
#include "core_functions_extension.hpp"                  // duckdb::CoreFunctionsExtension
#include "duckdb/common/enums/optimizer_type.hpp"        // duckdb::OptimizerType
#include "duckdb/execution/column_binding_resolver.hpp"  // duckdb::ColumnBindingResolver
#include "duckdb/main/client_context.hpp"                // duckdb::ClientContext
#include "duckdb/main/config.hpp"                        // duckdb::DBConfig
#include "duckdb/main/connection.hpp"                    // duckdb::Connection
#include "duckdb/main/database.hpp"                      // duckdb::DuckDB
#include "duckdb/main/prepared_statement_data.hpp"       // duckdb::PreparedStatementData
#include "duckdb/main/query_result.hpp"                  // duckdb::QueryResult
#include "duckdb/main/relation.hpp"                      // duckdb::Relation
#include "duckdb/main/settings.hpp"
#include "duckdb/optimizer/optimizer.hpp"                  // duckdb::Optimizer
#include "duckdb/parser/statement/relation_statement.hpp"  // duckdb::RelationStatement
#include "duckdb/planner/planner.hpp"                      // duckdb::Planner
#include "exec/arrow_result_stream.hpp"
#include "exec/cancel_token.hpp"
#include "exec/stream_bind_catalog.hpp"   // sirius::exec::stream_bind_catalog
#include "exec/stream_plan_bindings.hpp"  // sirius::exec::register_stream_source_function
#include "exec/streaming_fragment.hpp"    // sirius::exec::streaming_fragment, fragment_spec
#include "ffi_shared_admission.hpp"
#include "from_substrait.hpp"           // duckdb::SubstraitToDuckDB (compiled into libsirius)
#include "helper/type_conversions.hpp"  // sirius::from_duckdb
#include "log/logging.hpp"              // SIRIUS_LOG_INFO
#include "object_store_scope/registry.hpp"
#include "object_store_scope/scope.hpp"
#include "object_store_scope/settings.hpp"
#include "object_store_scope/validation.hpp"
#include "parquet_extension.hpp"              // duckdb::ParquetExtension
#include "planner/lake_scan_source.hpp"       // sirius::planner::register_lake_scan_function
#include "planner/substrait_scan_ranges.hpp"  // sirius::planner::scan_byte_ranges_state
#include "planner/unsupported_optimizers.hpp"
#include "sirius/ffi.hpp"
#include "sirius/message_exception.hpp"
#include "sirius_config.hpp"   // sirius::sirius_config
#include "sirius_context.hpp"  // duckdb::SiriusContext
#include "sirius_ffi_testing.hpp"
#include "transparent/replay_admission.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sirius::ffi {

namespace {

constexpr const char* kSiriusStateKey   = "sirius_state";
constexpr duckdb::idx_t kArrowBatchSize = 1u << 20;

// DuckDB view name a plan uses to read input stream `id`.
std::string stream_view_name_of(std::uint64_t id) { return "sirius_stream_" + std::to_string(id); }

// The embedded DuckDB never loads the Sirius extension, so nothing on this path reads the
// SIRIUS_LOG_{BACKEND,DIR,LEVEL} environment the transparent path honors
// (SiriusContextExtensionCallback) — the engine would run with the noop sink and no log would
// reach the embedder. Install the same sink here when the embedder asks for one; without any
// of the variables the sink is left untouched (noop by default).
void install_log_sink_from_env()
{
  auto const* backend_env = std::getenv("SIRIUS_LOG_BACKEND");
  auto const* log_dir_env = std::getenv("SIRIUS_LOG_DIR");
  auto const* level_env   = std::getenv("SIRIUS_LOG_LEVEL");
  if (!backend_env && !log_dir_env && !level_env) { return; }
  // Serialize the complete settings update, including rollback if sink creation fails.
  std::lock_guard log_lock(duckdb::Config::logging_mutex);
  auto previous_backend = duckdb::Config::LOG_BACKEND;
  auto previous_log_dir = duckdb::Config::LOG_DIR;
  auto previous_level   = duckdb::Config::LOG_LEVEL;
  try {
    if (backend_env) { duckdb::Config::LOG_BACKEND = backend_env; }
    if (log_dir_env) { duckdb::Config::LOG_DIR = log_dir_env; }
    if (level_env) { duckdb::Config::LOG_LEVEL = level_env; }
    // With no database, an unknown backend leaves the current sink in place.
    duckdb::install_configured_log_sink(nullptr);
  } catch (...) {
    // Sink construction can throw (for example, if LOG_DIR cannot be created).
    // It happens before set_sink(), so the previous sink is still active.
    duckdb::Config::LOG_BACKEND.swap(previous_backend);
    duckdb::Config::LOG_DIR.swap(previous_log_dir);
    duckdb::Config::LOG_LEVEL.swap(previous_level);
    throw;
  }
}

double elapsed_ms(std::chrono::steady_clock::time_point since)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since)
    .count();
}

// --- Test-only capture pause seam --------------------------------------------------------------

// The installed callable is held through an owning handle so that the mutex only ever guards
// a pointer copy/swap: constructing, copying, invoking and destroying the callable (all of which
// may run user code that installs or clears hooks) happen outside the lock.
std::mutex capture_pause_mutex;
std::shared_ptr<const std::function<void()>> capture_pause_hook;

std::mutex transaction_entry_mutex;
std::shared_ptr<const std::function<void()>> transaction_entry_hook;

// Runs the installed hook (if any) outside the hook mutex, so the hook may itself install or
// clear hooks or touch the Context's thread-safe members.
void run_hook(std::mutex& mutex, std::shared_ptr<const std::function<void()>> const& slot)
{
  std::shared_ptr<const std::function<void()>> hook;
  {
    std::lock_guard lock(mutex);
    hook = slot;
  }
  if (hook) { (*hook)(); }
}

void run_capture_pause_hook() { run_hook(capture_pause_mutex, capture_pause_hook); }
void run_transaction_entry_hook() { run_hook(transaction_entry_mutex, transaction_entry_hook); }

// --- ObjectStoreConfig checks ------------------------------------------------------------------
//
// Run at put_object_store() and at the object-store factory without object-store network
// access or backend-resource creation. CA readability may access the local filesystem.
// Errors name the field and a fixed reason, never its value. Authentication, TLS and
// network failures are reported when a snapshot is used.

// Options the IO backend cannot honor are refused rather than ignored. At this tree the only
// registered backend is the Sirius stack (uring + REST), whatever the configuration selects: no
// S3-over-RDMA backend exists.
constexpr sirius::object_store_scope::capabilities kBackendCapabilities{};

sirius::object_store_scope::settings to_settings(const ObjectStoreConfig& cfg)
{
  return {.endpoint       = cfg.endpoint,
          .region         = cfg.region,
          .access_key     = cfg.access_key,
          .secret_key     = cfg.secret_key,
          .session_token  = cfg.session_token,
          .transport      = static_cast<std::uint32_t>(cfg.transport),
          .signing_mode   = static_cast<std::uint32_t>(cfg.signing_mode),
          .ca_bundle_path = cfg.ca_bundle_path,
          .uri_prefix     = cfg.uri_prefix};
}

[[noreturn]] void throw_violation(const sirius::object_store_scope::violation& refused)
{
  throw std::invalid_argument("ObjectStoreConfig." + std::string{refused.field} + ": " +
                              sirius::object_store_scope::describe(refused));
}

void check_object_store(const ObjectStoreConfig& cfg)
{
  if (auto const refused =
        sirius::object_store_scope::check_settings(to_settings(cfg), kBackendCapabilities)) {
    throw_violation(*refused);
  }
}

// Publishes `cfg` on `registry` for the scope its uri_prefix names; a refused field throws. The
// registry keeps `cfg` itself as the owner of the entry, so a lookup returns the published
// pointer. The caller keeps its own reference across the call.
void publish_snapshot(sirius::object_store_scope::registry& registry,
                      const std::shared_ptr<ObjectStoreConfig>& cfg)
{
  auto const result = registry.publish(
    std::make_shared<const sirius::object_store_scope::settings>(to_settings(*cfg)),
    cfg,
    kBackendCapabilities);
  if (result.refused) { throw_violation(*result.refused); }
}

// The FFI texts of the refusals; each starts with the stable reason token.
[[noreturn]] void throw_refusal(const sirius::object_store_scope::refusal& refused)
{
  using sirius::object_store_scope::refusal_kind;
  switch (refused.kind) {
    case refusal_kind::unconfigured:
      throw sirius::invalid_input_exception(
        "object_store_unconfigured: the plan reads '{}' from an object store or through an Iceberg "
        "metadata path, but this Context has no object-store snapshot (Context::put_object_store)",
        refused.item);
    case refusal_kind::unmatchable_key:
      throw sirius::invalid_input_exception(
        "object_store_scope: '{}' names a key segment that cannot be matched byte-for-byte "
        "against the published uri_prefix set",
        refused.item);
    case refusal_kind::out_of_scope:
      throw sirius::invalid_input_exception(
        "object_store_scope: the plan reads '{}', outside every published uri_prefix",
        refused.item);
    case refusal_kind::route_unavailable:
      throw sirius::invalid_input_exception(
        "object_store_route_unavailable: the plan reads '{}' from an object store; native "
        "object-store reads are not yet served on the FFI path",
        refused.item);
  }
  throw sirius::invalid_input_exception(
    std::string{sirius::object_store_scope::token_of(refused.kind)});
}

// A plan that reads from an object store is refused here, before DuckDB's consumer can bind the
// read: without a snapshot there is nothing to serve it with; outside the snapshot's namespace
// the read is out of scope; and until the native object-store route lands, a configured context
// refuses too rather than letting the read reach a legacy path/default route. An offending S3
// item is shown as `s3://<redacted>`, any other item in redacted form; no secret lookup and no
// network access happen. Each message starts with a stable reason token.
void refuse_remote_reads(const std::vector<std::string>& remote_paths,
                         const sirius::object_store_scope::scope_set& set)
{
  if (auto const refused = sirius::object_store_scope::classify_remote_reads(set, remote_paths)) {
    throw_refusal(*refused);
  }
}

// Lower a Substrait plan to a bound+optimized DuckDB LogicalOperator. `scopes` is the set of
// object-store snapshots the execution captured when its binding began (empty = none).
sirius::exec::bound_plan lower_substrait(duckdb::Connection& conn,
                                         const std::string& substrait_plan,
                                         const sirius::object_store_scope::scope_set& scopes)
{
  auto& client = *conn.context;

  // Byte-ranged parquet splits ride the plan's LocalFiles items, but DuckDB's consumer and
  // parquet binding cannot carry them — extract into a per-plan state the physical plan
  // generator consumes. Always replaced (and removed when this plan has none), so a stale
  // registry can never leak a previous plan's ranges into this one. The same parse lists the
  // plan's remote reads, which are refused or scoped before anything binds them.
  client.registered_state->Remove(sirius::planner::scan_byte_ranges_state::kStateKey);
  auto inputs = sirius::planner::inspect_scan_plan_inputs(substrait_plan);
  refuse_remote_reads(inputs.remote_paths, scopes);
  if (!inputs.byte_ranges.empty()) {
    client.registered_state->Insert(
      sirius::planner::scan_byte_ranges_state::kStateKey,
      duckdb::make_shared_ptr<sirius::planner::scan_byte_ranges_state>(
        std::move(inputs.byte_ranges)));
  }

  duckdb::SubstraitToDuckDB transformer(conn.context, substrait_plan, /*json=*/false);
  auto relation = transformer.TransformPlan();

  duckdb::Planner planner(client);
  planner.CreatePlan(duckdb::make_uniq<duckdb::RelationStatement>(relation));

  auto prepared =
    duckdb::make_shared_ptr<duckdb::PreparedStatementData>(duckdb::StatementType::SELECT_STATEMENT);
  prepared->names     = planner.names;
  prepared->types     = planner.types;
  prepared->value_map = std::move(planner.value_map);

  auto logical_plan = std::move(planner.plan);
  if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(client)) {
    duckdb::Optimizer optimizer(*planner.binder, client);
    logical_plan = optimizer.Optimize(std::move(logical_plan));
  }
  logical_plan->ResolveOperatorTypes();
  // Keep the bindings until the fragment's physical planner has chosen join sides. A swap
  // would invalidate positions resolved here.
  duckdb::ColumnBindingResolver verifier(true);
  verifier.VisitOperator(*logical_plan);

  return {std::move(logical_plan), std::move(prepared)};
}

// The body invokes commit after its work succeeds and before exposing its result.
// Roll back a still-open transaction without replacing the original error.
template <typename Body>
void in_transaction(duckdb::Connection& conn, Body&& body)
{
  if (conn.HasActiveTransaction() || !conn.IsAutoCommit())
    throw sirius::invalid_input_exception("FFI transaction requires an idle connection");
  try {
    conn.BeginTransaction();
    body([&] {
      sirius::exec::check_fragment_transaction(*conn.context);
      conn.Commit();
    });
  } catch (...) {
    try {
      // This owner has exclusive use of the connection. The statement path can fail
      // allocating its lock before it clears the transaction. Use the worker's rollback
      // path, which detaches the transaction before invoking fallible cleanup.
      if (conn.HasActiveTransaction()) conn.context->transaction.Rollback(nullptr);
      if (!conn.IsAutoCommit()) conn.SetAutoCommit(true);
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
    throw;
  }
}

}  // namespace

// PIMPL: holds the engine + embedded DuckDB using DuckDB's own smart pointers
// (duckdb::shared_ptr, so the SiriusContext can register as a ClientContextState).
struct Context::Impl {
  duckdb::shared_ptr<duckdb::SiriusContext> context;
  duckdb::unique_ptr<duckdb::DuckDB> db;
  duckdb::unique_ptr<duckdb::Connection> conn;
  // Serialize binding through commit, including the single-transaction direct API.
  std::mutex conn_mutex;
  // The published scope set. An execution captures the current set when its binding begins,
  // inside the connection transaction; object-store I/O routing is not implemented here. No
  // registry lock is held while conn_mutex is taken.
  sirius::object_store_scope::registry object_store;

  template <typename Body>
  void bind_transaction(duckdb::Connection& connection, Body&& body)
  {
    run_transaction_entry_hook();
    std::lock_guard lock(conn_mutex);
    in_transaction(connection, [&](auto commit) {
      std::forward<Body>(body)();
      commit();
    });
  }

  void bring_up(const sirius::parsed_sirius_config& config)
  {
    install_log_sink_from_env();
    context = duckdb::make_shared_ptr<duckdb::SiriusContext>();
    context->initialize(config);

    // Substrait lowering uses core functions and resolves local_files reads to parquet_scan.
    db = duckdb::make_uniq<duckdb::DuckDB>(nullptr);
    db->LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db->LoadStaticExtension<duckdb::ParquetExtension>();
    // Cache parquet footers across binds. The Substrait consumer builds the plan through the
    // Relation API, which re-binds the whole subtree at every level, so a read of one file is
    // bound once per operator above it; with the cache off each bind re-parses the footer and
    // re-derives the column statistics (~0.5 s per bind for a 25 GB, 5k-row-group TPC-H SF100
    // lineitem: Q21 spent 10 s lowering against 4.6 s executing). Set the option at the
    // database level so every connection on this private DuckDB instance inherits it.
    // This DuckDB instance is private to the engine, and the cache validates file mtimes.
    duckdb::DBConfig::GetConfig(*db->instance)
      .SetOptionByName("parquet_metadata_cache", duckdb::Value::BOOLEAN(true));
    sirius::exec::register_stream_source_function(*db->instance);
    sirius::planner::register_lake_scan_function(*db->instance);
    // Optimizer exclusions belong to the database. Set them once before publishing the engine.
    conn           = open_connection();
    auto& disabled = duckdb::DBConfig::GetConfig(*db->instance).options.disabled_optimizers;
    disabled.insert(duckdb::OptimizerType::IN_CLAUSE);
    disabled.insert(duckdb::OptimizerType::COMPRESSED_MATERIALIZATION);
    disabled.insert(sirius::planner::unsupported_optimizers.begin(),
                    sirius::planner::unsupported_optimizers.end());
    // Keep this FFI-only restriction until its no-fallback execution path has
    // dedicated GPU_VALUES coverage.
    disabled.insert(duckdb::OptimizerType::STATISTICS_PROPAGATION);
    disabled.insert(duckdb::OptimizerType::COLUMN_LIFETIME);
    // Rewrites an ORDER BY ... LIMIT parquet scan into a semi-join on virtual
    // file_index/file_row_number columns the GPU scan drops.
    disabled.insert(duckdb::OptimizerType::LATE_MATERIALIZATION);
  }

  duckdb::unique_ptr<duckdb::Connection> open_connection()
  {
    auto connection = duckdb::make_uniq<duckdb::Connection>(*db);
    auto& client    = *connection->context;
    client.registered_state->Insert(kSiriusStateKey, context);
    client.registered_state->Insert("sirius_connection_state",
                                    duckdb::make_shared_ptr<duckdb::SiriusConnectionState>());
    client.registered_state->Insert(sirius::exec::stream_bind_catalog::kStateKey,
                                    duckdb::make_shared_ptr<sirius::exec::stream_bind_catalog>());
    duckdb::Settings::Set<duckdb::EnableOptimizerSetting>(
      client, duckdb::SetScope::LOCAL, duckdb::Value::BOOLEAN(true));
    return connection;
  }
};

Context::Context() : impl_(std::make_unique<Impl>())
{
  sirius::parsed_sirius_config config;
  impl_->bring_up(config);
}

Context::Context(const std::string& config_path) : impl_(std::make_unique<Impl>())
{
  auto config = sirius::parsed_sirius_config::from_file(config_path);
  impl_->bring_up(config);
}

Context::Context(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

std::shared_ptr<ObjectStoreConfig> Context::object_store_config_for(std::string_view uri) const
{
  auto const resolved = impl_->object_store.lookup(uri);
  if (resolved.refused) { throw_refusal(*resolved.refused); }
  if (!resolved.hit) { return nullptr; }
  return std::static_pointer_cast<ObjectStoreConfig>(resolved.hit->owner);
}

void Context::put_object_store(std::shared_ptr<ObjectStoreConfig> cfg) const
{
  if (!cfg) { throw std::invalid_argument("object_store: put_object_store requires a snapshot"); }
  publish_snapshot(impl_->object_store, cfg);
  SIRIUS_LOG_INFO("[sirius_ffi] object store snapshot published for {} scope",
                  cfg->uri_prefix.empty() ? "the default" : "a prefixed");
}

void Context::drop_object_store(std::string_view uri_prefix) const
{
  auto const result = impl_->object_store.drop(uri_prefix);
  if (result.refused) { throw_violation(*result.refused); }
  if (result.published) {
    SIRIUS_LOG_INFO("[sirius_ffi] object store snapshot dropped for {} scope",
                    uri_prefix.empty() ? "the default" : "a prefixed");
  }
}

std::shared_ptr<ObjectStoreConfig> ObjectStoreConfig::with_credentials(
  const std::string& new_access_key,
  const std::string& new_secret_key,
  const std::string& new_session_token) const
{
  return std::make_shared<ObjectStoreConfig>(ObjectStoreConfig{.endpoint       = endpoint,
                                                               .region         = region,
                                                               .access_key     = new_access_key,
                                                               .secret_key     = new_secret_key,
                                                               .session_token  = new_session_token,
                                                               .transport      = transport,
                                                               .signing_mode   = signing_mode,
                                                               .ca_bundle_path = ca_bundle_path,
                                                               .uri_prefix     = uri_prefix});
}

// Defined here, where the heavy types are complete: destroying `impl_` tears down
// the embedded DuckDB and the initialized engine.
Context::~Context() = default;

void Context::execute_substrait(const std::string& plan, std::uintptr_t out_stream_addr)
{
  auto& client = *impl_->conn->context;

  // Binding (catalog lookups), optimization, and GPU execution all need an active
  // transaction: scans read DuckDB MVCC state through it. GPU execution is eager (the result
  // is materialized), so the transaction can close before the Arrow stream is consumed.
  duckdb::unique_ptr<duckdb::QueryResult> result;
  // Phase timings (lowering / physical planning / GPU execution), logged per query: the embedder
  // only sees the total, and the query window in the telemetry covers execution alone.
  double lower_ms = 0, plan_ms = 0, execute_ms = 0;
  std::shared_ptr<const sirius::object_store_scope::scope_set> snapshot;
  impl_->bind_transaction(*impl_->conn, [&] {
    // Captured once the transaction is held and before any binding consumes credentials: a
    // call still queued before this boundary may observe a later publication.
    snapshot = impl_->object_store.capture();
    run_capture_pause_hook();
    // The same result path as a zero-output Fragment.
    sirius::exec::fragment_spec spec;
    spec.plan_source = [&](duckdb::ClientContext&) {
      auto const lower_started = std::chrono::steady_clock::now();
      auto bound               = lower_substrait(*impl_->conn, plan, *snapshot);
      lower_ms                 = elapsed_ms(lower_started);
      return bound;
    };
    sirius::exec::streaming_fragment fragment(client, std::move(spec));
    auto const plan_started = std::chrono::steady_clock::now();
    fragment.build();
    plan_ms = elapsed_ms(plan_started) - lower_ms;

    auto const execute_started = std::chrono::steady_clock::now();
    fragment.run();
    result     = fragment.take_result();
    execute_ms = elapsed_ms(execute_started);
  });
  SIRIUS_LOG_INFO(
    "[sirius_ffi] execute_substrait: lower {:.1f} ms, plan {:.1f} ms, execute {:.1f} ms",
    lower_ms,
    plan_ms,
    execute_ms);

  sirius::exec::export_arrow_result(
    std::move(result), *reinterpret_cast<ArrowArrayStream*>(out_stream_addr), kArrowBatchSize);
}

std::unique_ptr<Context> make_context() { return std::make_unique<Context>(); }

std::unique_ptr<Context> make_context_from_config(const std::string& config_path)
{
  return std::make_unique<Context>(config_path);
}

std::unique_ptr<Context> make_context_from_config(const std::string& config_path,
                                                  std::shared_ptr<ObjectStoreConfig> cfg)
{
  // Reject invalid settings before bring_up(). Publication rechecks them afterward,
  // so a CA file that changes during bring-up can still cause a later rejection.
  auto config = config_path.empty() ? sirius::parsed_sirius_config{}
                                    : sirius::parsed_sirius_config::from_file(config_path);
  if (cfg) { check_object_store(*cfg); }
  auto impl = std::make_unique<Context::Impl>();
  impl->bring_up(config);
  if (cfg) { publish_snapshot(impl->object_store, cfg); }
  return std::unique_ptr<Context>(new Context(std::move(impl)));
}

// ---------------------------------------------------------------------------
// Fragment
// ---------------------------------------------------------------------------

struct Cancellation::Impl {
  exec::cancel_token token;
};

Cancellation::Cancellation() : impl_(std::make_unique<Impl>()) {}
Cancellation::~Cancellation() = default;
void Cancellation::cancel() const noexcept { impl_->token.cancel(); }

// PIMPL around one streaming_fragment.
struct Fragment::Impl {
  explicit Impl(Context::Impl& ctx) : ctx(ctx), conn(ctx.open_connection()) {}

  Context::Impl& ctx;
  std::shared_ptr<detail::execution_state> shared;

  ~Impl()
  {
    // Join before retiring a shared reservation. The control can outlive this connection.
    fragment.reset();
    if (shared) shared->release(true);
  }

  detail::execution_state& shared_state() const
  {
    if (!shared) throw std::logic_error("requires a shared fragment");
    return *shared;
  }
  duckdb::unique_ptr<duckdb::Connection> conn;
  std::string error;
  WaitOrigin origin{WaitOrigin::kOther};

  void require_idle() const
  {
    if (fragment && fragment->joinable()) {
      throw sirius::invalid_input_exception("Fragment: call wait() before using the fragment");
    }
  }

  // An input stream declared before build(). type_names are parsed at build(), inside a
  // transaction, because parsing may need a catalog lookup.
  struct declared_input {
    std::vector<std::string> names;
    std::vector<std::string> type_names;
    std::set<sirius::exec::sender_id_t> expected_senders;
    std::optional<std::uint64_t> estimated_rows;
  };

  std::map<sirius::exec::stream_id_t, declared_input> inputs;
  std::vector<sirius::exec::stream_id_t> outputs;
  bool broadcast_outputs{false};
  std::vector<int> hash_key_columns;

  // Scope set captured for this execution. An empty set is unconfigured; a null handle
  // means no capture has been stored.
  std::shared_ptr<const sirius::object_store_scope::scope_set> object_store;
  // Destruction stops and joins the worker before releasing the snapshot or connection.
  std::unique_ptr<sirius::exec::streaming_fragment> fragment;

  void require_not_built(const char* what) const
  {
    if (fragment) {
      throw sirius::invalid_input_exception(std::string("Fragment: ") + what +
                                            " must be called before build()");
    }
  }

  void require_built(const char* what) const
  {
    require_idle();
    if (!fragment) {
      throw sirius::invalid_input_exception(std::string("Fragment: build() must run before ") +
                                            what);
    }
  }

  std::map<sirius::exec::stream_id_t, sirius::exec::stream_input_spec> resolve_inputs() const
  {
    std::map<sirius::exec::stream_id_t, sirius::exec::stream_input_spec> resolved;
    for (const auto& [id, declared] : inputs) {
      sirius::exec::stream_input_spec spec;
      spec.names = declared.names;
      spec.types.reserve(declared.type_names.size());
      for (const auto& type_name : declared.type_names) {
        spec.types.push_back(
          sirius::from_duckdb(duckdb::TransformStringToLogicalType(type_name, *conn->context)));
      }
      spec.expected_senders = declared.expected_senders;
      if (spec.expected_senders.empty()) { spec.expected_senders.insert(0); }
      spec.estimated_rows = declared.estimated_rows;
      resolved.emplace(id, std::move(spec));
    }
    return resolved;
  }

  // CREATE OR REPLACE VIEW sirius_stream_<id> AS SELECT * FROM sirius_stream_source(<id>)
  // Needs an open transaction, and the ids declared in the stream_bind_catalog so the view's
  // SELECT binds: call it from the plan source, which streaming_fragment::build() runs after
  // declaring them.
  void create_stream_views()
  {
    for (const auto& [id, _] : inputs) {
      const auto view_name = stream_view_name_of(id);
      // A shared builder must not hold the primary connection lock while waiting on
      // another attempt. Keep its stream names local even for identical stream ids.
      const auto sql = (shared ? "CREATE OR REPLACE TEMP VIEW " : "CREATE OR REPLACE VIEW main.") +
                       view_name + " AS SELECT * FROM " +
                       std::string(sirius::exec::kStreamSourceFunctionName) + "(" +
                       std::to_string(id) + ")";
      auto res = conn->Query(sql);
      if (res->HasError()) { res->ThrowError(); }
    }
  }
};

Fragment::Fragment(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Fragment::~Fragment() = default;

std::unique_ptr<SharedAttempt> FragmentFactory::shared_attempt(
  AttemptKey key, std::chrono::steady_clock::time_point deadline) const
{
  return std::unique_ptr<SharedAttempt>(
    new SharedAttempt(context_,
                      std::make_shared<detail::attempt_state>(
                        key, context_.context->make_shared_deadline(deadline))));
}

void SharedAttempt::admit() const { state_->admit(*context_.context); }

std::unique_ptr<Fragment> SharedAttempt::fragment(std::uint32_t worker) const
{
  {
    std::lock_guard lock(state_->mutex);
    state_->check();
  }
  auto impl    = std::make_unique<Fragment::Impl>(context_);
  impl->shared = std::make_shared<detail::execution_state>(state_, worker);
  return std::unique_ptr<Fragment>(new Fragment(std::move(impl)));
}

AttemptKey Fragment::attempt_key() const { return impl_->shared_state().attempt->key; }
std::uint32_t Fragment::worker() const { return impl_->shared_state().worker; }

std::unique_ptr<ExecutionControl> Fragment::execution_control() const
{
  impl_->shared_state();
  return std::unique_ptr<ExecutionControl>(new ExecutionControl(impl_->shared));
}

void Fragment::require_route(std::function<bool()> ready)
{
  auto& state = impl_->shared_state();
  if (!ready) throw std::invalid_argument("missing route readiness probe");
  auto route = std::make_shared<const detail::execution_state::probe>(std::move(ready));
  std::lock_guard lock(state.attempt->mutex);
  state.check();
  if (state.route || state.submitted) throw std::logic_error("route already fixed");
  state.route = std::move(route);
}

BuildState Fragment::prepare_shared(const std::string& substrait_plan)
{
  auto& state = impl_->shared_state();
  impl_->require_not_built("prepare_shared");
  state.reserve();
  try {
    build_impl(substrait_plan);
    return BuildState::kBuilt;
  } catch (const detail::admission::maintenance_pending& pending) {
    // Late registration fires immediately if maintenance ended during rollback.
    state.planning_watch.emplace(pending.retry,
                                 detail::execution_state::planning_wake{*state.attempt});
    state.release(false);
    return BuildState::kPendingMaintenance;
  } catch (...) {
    state.release(false);
    throw;
  }
}

void Fragment::submit_parked()
{
  auto state = impl_->shared;
  auto& a    = *impl_->shared_state().attempt;
  impl_->require_built("submit_parked()");
  // The new worker first takes this same mutex. Its stop source, callback and gate
  // are all installed before publication. A synchronous rejection owns no worker.
  std::lock_guard lock(a.mutex);
  state->check();
  if (state->submitted) throw std::logic_error("shared fragment already submitted");
  impl_->fragment->start([state](std::exception_ptr) noexcept { state->complete(); });
  state->submitted = true;
  a.notify();
}

void Fragment::declare_input_column(std::uint64_t stream_id,
                                    const std::string& name,
                                    const std::string& type)
{
  impl_->require_not_built("declare_input_column");
  auto& d = impl_->inputs[stream_id];
  d.names.push_back(name);
  d.type_names.push_back(type);
}

void Fragment::declare_input_sender(std::uint64_t stream_id, std::uint32_t sender_id)
{
  impl_->require_not_built("declare_input_sender");
  impl_->inputs[stream_id].expected_senders.insert(sender_id);
}

void Fragment::declare_input_cardinality(std::uint64_t stream_id, std::uint64_t rows)
{
  impl_->require_not_built("declare_input_cardinality");
  impl_->inputs[stream_id].estimated_rows = rows;
}

void Fragment::declare_output(std::uint64_t stream_id)
{
  impl_->require_not_built("declare_output");
  auto& outs = impl_->outputs;
  if (std::find(outs.begin(), outs.end(), stream_id) != outs.end()) {
    throw sirius::invalid_input_exception("Fragment: duplicate output stream id " +
                                          std::to_string(stream_id));
  }
  outs.push_back(stream_id);
}

void Fragment::declare_output_broadcast()
{
  impl_->require_not_built("declare_output_broadcast");
  if (!impl_->hash_key_columns.empty()) {
    throw sirius::invalid_input_exception(
      "Fragment: broadcast and hash-partitioned output are mutually exclusive");
  }
  impl_->broadcast_outputs = true;
}

void Fragment::declare_output_hash_key(std::uint32_t column_index)
{
  impl_->require_not_built("declare_output_hash_key");
  if (impl_->broadcast_outputs) {
    throw sirius::invalid_input_exception(
      "Fragment: broadcast and hash-partitioned output are mutually exclusive");
  }
  impl_->hash_key_columns.push_back(static_cast<int>(column_index));
}

void Fragment::build(const std::string& substrait_plan)
{
  if (impl_->shared) throw std::logic_error("use prepare_shared for a shared fragment");
  build_impl(substrait_plan);
}

void Fragment::build_impl(const std::string& substrait_plan)
{
  impl_->require_not_built("build");

  std::unique_ptr<sirius::exec::streaming_fragment> fragment;
  // The attempt owns its capture and its partial fragment: both outlive the transaction below
  // and are committed to the Fragment only after it succeeds, so a failed attempt never leaves
  // a stored capture behind and nothing captured earlier is released under conn_mutex.
  std::shared_ptr<const sirius::object_store_scope::scope_set> captured;
  // Type-name parsing, CREATE VIEW, and Substrait lowering all need an active transaction. A
  // failure rolls back the views, so a half-declared fragment leaves nothing behind.
  auto make_spec = [&] {
    // Captured once the transaction is held and before any binding consumes credentials.
    captured = impl_->ctx.object_store.capture();
    run_capture_pause_hook();
    sirius::exec::fragment_spec spec;
    spec.inputs      = impl_->resolve_inputs();
    spec.outputs     = impl_->outputs;
    spec.plan_source = [this, &substrait_plan, captured](duckdb::ClientContext&) {
      impl_->create_stream_views();
      return lower_substrait(*impl_->conn, substrait_plan, *captured);
    };
    // streaming_fragment rejects a partition mode on fewer than two outputs.
    if (impl_->broadcast_outputs) {
      sirius::op::partition_spec broadcast;
      broadcast.mode    = sirius::op::partition_mode::broadcast;
      spec.partitioning = std::move(broadcast);
    } else if (!impl_->hash_key_columns.empty()) {
      // key_cast_types left empty. streaming_fragment::build() fills them from output types.
      sirius::op::partition_spec hash;
      hash.mode         = sirius::op::partition_mode::hash;
      hash.key_columns  = impl_->hash_key_columns;
      spec.partitioning = std::move(hash);
    }

    return spec;
  };
  if (auto state = impl_->shared) {
    in_transaction(*impl_->conn, [&](auto commit) {
      fragment = sirius::exec::streaming_fragment::prepare_parked(
        *impl_->conn->context,
        state->planning_handle(),
        make_spec,
        [&] { state->planning_handle(); },
        [state](std::stop_token stop) { return state->await_activation(stop); });
      state->planning_handle();
      commit();
    });
  } else {
    impl_->ctx.bind_transaction(*impl_->conn, [&] {
      fragment =
        std::make_unique<sirius::exec::streaming_fragment>(*impl_->conn->context, make_spec());
      fragment->build();
    });
  }
  impl_->object_store = std::move(captured);
  impl_->fragment     = std::move(fragment);
}

std::size_t Fragment::relay_from(Fragment& source,
                                 std::uint64_t source_stream_id,
                                 std::uint64_t input_stream_id,
                                 std::uint32_t sender_id)
{
  impl_->require_built("relay_from()");
  source.impl_->require_idle();
  if (&source.impl_->ctx != &impl_->ctx) {
    throw sirius::invalid_input_exception("Fragment: relay_from() requires the same Context");
  }
  // Independent fragments have no owner. Compare live identities before
  // consuming any batch or closing the sender, even if the host reused a key.
  auto owner = [](const auto& state) { return state ? state->attempt.get() : nullptr; };
  if (owner(impl_->shared) != owner(source.impl_->shared)) {
    throw sirius::invalid_input_exception(
      "Fragment: relay_from() requires the same shared attempt");
  }
  if (!source.impl_->fragment) {
    throw sirius::invalid_input_exception(
      "Fragment: relay_from() requires the source fragment to have been built");
  }
  return impl_->fragment->relay_from(*source.impl_->fragment,
                                     source_stream_id,
                                     input_stream_id,
                                     sender_id,
                                     exec::streaming_fragment::relay_scope::runtime);
}

void Fragment::close_input(std::uint64_t stream_id, std::uint32_t sender_id)
{
  impl_->require_built("close_input()");
  impl_->fragment->close_input(stream_id, sender_id);
}

void Fragment::run()
{
  if (impl_->shared) throw std::logic_error("use submit_parked for a shared fragment");
  impl_->require_built("run()");
  // Scans read DuckDB MVCC state through the active transaction.
  run_transaction_entry_hook();
  in_transaction(*impl_->conn, [&](auto commit) { impl_->fragment->run(commit); });
}

std::unique_ptr<Cancellation> Fragment::start()
{
  if (impl_->shared) throw std::logic_error("use submit_parked for a shared fragment");
  impl_->require_built("start()");
  // Thread creation commits submission. Only nonthrowing operations may follow it.
  auto handle = std::unique_ptr<Cancellation>(new Cancellation());
  impl_->fragment->start({}, handle->impl_->token);
  return handle;
}

namespace {

// Admission, transaction boundaries and a failed open can precede a window verdict.
transparent::late_failure_cause exception_cause(std::exception_ptr error)
{
  using enum transparent::late_failure_cause;
  try {
    std::rethrow_exception(error);
  } catch (const sirius::query_interrupted&) {
    return cancelled;
  } catch (const duckdb::OutOfMemoryException&) {
    return allocation_failure;
  } catch (...) {
    return transparent::classify_failure(error).cause;
  }
}

}  // namespace

ExecutionStatus Fragment::wait()
{
  if (!impl_->fragment) {
    throw sirius::invalid_input_exception("Fragment: wait() needs an outstanding start()");
  }
  auto [error, open_error, commit_failed, cause] = impl_->fragment->join();
  if (impl_->shared) impl_->shared->release(false);
  impl_->origin = detail::shared_wait_origin(open_error ? open_error : error);
  if (!open_error && commit_failed && impl_->origin == WaitOrigin::kOther)
    impl_->origin = WaitOrigin::kCommit;
  if (open_error) error = std::move(open_error);
  if (!error) { return ExecutionStatus::kSuccess; }
  try {
    std::rethrow_exception(error);
  } catch (const std::exception& e) {
    try {
      impl_->error = e.what();
    } catch (...) {  // Diagnostics must never replace the execution outcome.
    }
  } catch (...) {  // An untyped exception can still have a window verdict.
  }

  using enum transparent::late_failure_cause;
  if (cause == other) cause = exception_cause(error);
  switch (cause) {
    case cancelled: return ExecutionStatus::kCancelled;
    case oom_exhausted:
    case allocation_failure: return ExecutionStatus::kAllocationFailure;
    case physical_input:
    case reader_io:
    case object_changed: return ExecutionStatus::kSourceError;
    default: return ExecutionStatus::kFailed;
  }
}

WaitOrigin Fragment::wait_origin() const noexcept { return impl_->origin; }

const std::string& Fragment::execution_error() const noexcept { return impl_->error; }

void Fragment::result_to_arrow(std::uintptr_t out_stream_addr)
{
  impl_->require_built("result_to_arrow()");
  auto result = impl_->fragment->take_result();
  sirius::exec::export_arrow_result(
    std::move(result), *reinterpret_cast<ArrowArrayStream*>(out_stream_addr), kArrowBatchSize);
}

std::size_t Fragment::output_batch_count(std::uint64_t stream_id) const
{
  impl_->require_idle();
  if (!impl_->fragment) { return 0; }
  return impl_->fragment->output_batch_count(stream_id);
}

std::uint64_t Fragment::output_row_count(std::uint64_t stream_id) const
{
  impl_->require_built("output_row_count()");
  return impl_->fragment->output_row_count(stream_id);
}

std::unique_ptr<std::vector<std::string>> Fragment::output_types() const
{
  impl_->require_built("output_types()");
  if (impl_->fragment->is_result()) {
    throw sirius::invalid_input_exception(
      "Fragment: output_types() is only valid on an intermediate fragment with output streams");
  }
  auto types = std::make_unique<std::vector<std::string>>();
  types->reserve(impl_->fragment->sink_types().size());
  for (const auto& type : impl_->fragment->sink_types()) {
    types->push_back(type.to_string());
  }
  return types;
}

std::unique_ptr<Fragment> make_fragment(Context& context)
{
  return std::unique_ptr<Fragment>(new Fragment(std::make_unique<Fragment::Impl>(*context.impl_)));
}

std::unique_ptr<std::string> stream_view_name(std::uint64_t stream_id)
{
  return std::make_unique<std::string>(stream_view_name_of(stream_id));
}

namespace testing {

duckdb::ClientContext& context_access::client(Fragment& fragment)
{
  return *fragment.impl_->conn->context;
}

void set_capture_pause_hook(std::function<void()> hook)
{
  std::shared_ptr<const std::function<void()>> replacement;
  if (hook) { replacement = std::make_shared<const std::function<void()>>(std::move(hook)); }
  {
    std::lock_guard lock(capture_pause_mutex);
    capture_pause_hook.swap(replacement);
  }
  // `replacement` now owns the retired callable and releases it here, after the lock.
}

void set_transaction_entry_hook(std::function<void()> hook)
{
  auto next = hook ? std::make_shared<const std::function<void()>>(std::move(hook)) : nullptr;
  std::shared_ptr<const std::function<void()>> retired;
  {
    std::lock_guard lock(transaction_entry_mutex);
    retired = std::exchange(transaction_entry_hook, std::move(next));
  }
}

}  // namespace testing

}  // namespace sirius::ffi
