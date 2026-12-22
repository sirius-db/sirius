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
#include "duckdb/catalog/catalog.hpp"                    // duckdb::Catalog
#include "duckdb/catalog/entry_lookup_info.hpp"          // duckdb::EntryLookupInfo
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
#include "exec/stream_bind_catalog.hpp"   // sirius::exec::stream_bind_catalog
#include "exec/stream_plan_bindings.hpp"  // sirius::exec::register_stream_source_function
#include "exec/streaming_fragment.hpp"    // sirius::exec::streaming_fragment, fragment_spec
#include "from_substrait.hpp"             // duckdb::SubstraitToDuckDB (compiled into libsirius)
#include "helper/type_conversions.hpp"    // sirius::from_duckdb
#include "log/logging.hpp"                // SIRIUS_LOG_INFO
#include "object_store_scope/registry.hpp"
#include "object_store_scope/scope.hpp"
#include "object_store_scope/settings.hpp"
#include "object_store_scope/validation.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "parquet_extension.hpp"              // duckdb::ParquetExtension
#include "planner/lake_scan_occurrences.hpp"  // sirius::planner::collect_lake_occurrences
#include "planner/lake_scan_source.hpp"       // sirius::planner::register_lake_scan_function
#include "planner/substrait_scan_ranges.hpp"  // sirius::planner::scan_byte_ranges_state
#include "planner/unsupported_optimizers.hpp"
#include "sirius/detail/ffi_binding.hpp"
#include "sirius/ffi.hpp"
#include "sirius_config.hpp"   // sirius::sirius_config
#include "sirius_context.hpp"  // duckdb::SiriusContext
#include "sirius_ffi_testing.hpp"
#include "transparent/read_view_registry.hpp"  // sirius::transparent::read_view_registry

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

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

// Refuse ordinary remote reads before installing any declaration or creating a view.
template <typename CheckNames>
auto admit_scan_inputs(duckdb::ClientContext& client,
                       const std::string& plan,
                       const sirius::object_store_scope::scope_set& scopes,
                       CheckNames&& check_names)
{
  client.registered_state->Remove(sirius::planner::scan_byte_ranges_state::kStateKey);
  auto inputs = sirius::planner::inspect_scan_plan_inputs(plan);
  check_names(inputs.named_tables);
  refuse_remote_reads(inputs.remote_paths, scopes);
  return std::move(inputs.byte_ranges);
}

sirius::exec::bound_plan lower_substrait(
  duckdb::Connection& conn,
  const std::string& substrait_plan,
  std::map<std::string, std::vector<sirius::planner::scan_byte_range>> ranges)
{
  auto& client = *conn.context;

  // DuckDB's Parquet binding cannot carry LocalFiles ranges to the physical planner.
  if (!ranges.empty()) {
    client.registered_state->Insert(
      sirius::planner::scan_byte_ranges_state::kStateKey,
      duckdb::make_shared_ptr<sirius::planner::scan_byte_ranges_state>(std::move(ranges)));
  }

  // Capture only refusals that escape binding. A host statement must still see its own errors.
  duckdb::Planner planner(client);
  {
    sirius::op::scan::lake::bind_refusal_capture capture(client);
    try {
      duckdb::SubstraitToDuckDB transformer(conn.context, substrait_plan, /*json=*/false);
      auto relation = transformer.TransformPlan();
      planner.CreatePlan(duckdb::make_uniq<duckdb::RelationStatement>(relation));
    } catch (sirius::op::scan::lake::bind_refusal_signal const& refused) {
      throw sirius::op::scan::lake::lake_scan_error(
        refused.reason, refused.phase, "the plan reads a declared scan whose bind was refused");
    }
  }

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

// --- Lake scans ----------------------------------------------------------------------------

namespace lake = sirius::op::scan::lake;

constexpr auto kMaxLakeScanId =
  static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());

// Wire values must match rust/crates/sirius-ffi/src/lake.rs.
template <typename E>
constexpr bool numbered(E value, int number) noexcept
{
  return static_cast<int>(value) == number;
}
static_assert(numbered(lake::profile::parquet_files, 0) && numbered(lake::profile::iceberg, 1));
static_assert(numbered(lake::missing_policy::required, 0) &&
              numbered(lake::missing_policy::null_if_absent, 1));
static_assert(numbered(lake::version_kind::strong_etag, 0) &&
              numbered(lake::version_kind::object_version_id, 1));
static_assert(numbered(lake::delete_kind::position, 0) &&
              numbered(lake::delete_kind::equality, 1) &&
              numbered(lake::delete_kind::deletion_vector, 2));
static_assert(numbered(lake::visibility::not_declared, 0) &&
              numbered(lake::visibility::proved_empty, 1) && numbered(lake::visibility::listed, 2));
static_assert(numbered(sirius::type_id::BOOLEAN, 2) && numbered(sirius::type_id::TINYINT, 3) &&
              numbered(sirius::type_id::SMALLINT, 4) && numbered(sirius::type_id::INTEGER, 5) &&
              numbered(sirius::type_id::BIGINT, 6) && numbered(sirius::type_id::UTINYINT, 8) &&
              numbered(sirius::type_id::USMALLINT, 9) && numbered(sirius::type_id::UINTEGER, 10) &&
              numbered(sirius::type_id::UBIGINT, 11) && numbered(sirius::type_id::FLOAT, 13) &&
              numbered(sirius::type_id::DOUBLE, 14) && numbered(sirius::type_id::VARCHAR, 20));
static_assert(numbered(lake::outcome_class::invalid, 0) &&
              numbered(lake::outcome_class::unsupported, 1) &&
              numbered(lake::outcome_class::failed, 2) &&
              numbered(lake::outcome_class::cancelled, 3));
static_assert(numbered(lake::phase::construction, 1) && numbered(lake::phase::validation, 2) &&
              numbered(lake::phase::preparation, 3) && numbered(lake::phase::execution, 4));

struct lake_cause {
  lake::reason reason;
  lake::phase phase;
};

[[noreturn]] void refuse_lake(lake::reason why, lake::phase when, char const* what)
{
  throw lake::lake_scan_error(why, when, what);
}

void fill_lake_status(LakeStatus& status, lake::lake_scan_error const& e) noexcept
{
  status.present = true;
  status.cls     = static_cast<std::uint8_t>(e.cls());
  status.reason  = static_cast<std::uint16_t>(e.reason());
  status.phase   = static_cast<std::uint8_t>(e.phase());
}

template <typename Body>
decltype(auto) with_lake_status(LakeStatus& status, Body&& body)
{
  status = {};
  try {
    return body();
  } catch (lake::lake_scan_error const& e) {
    fill_lake_status(status, e);
    throw;
  }
}

void bounded(std::size_t size, std::size_t limit, char const* what)
{
  if (size > limit) {
    refuse_lake(lake::reason::lake_structural_limit, lake::phase::construction, what);
  }
}

template <typename E>
E known_tag(std::uint8_t value, E last, char const* what)
{
  if (value > static_cast<std::uint8_t>(last)) {
    refuse_lake(lake::reason::lake_invalid_field, lake::phase::construction, what);
  }
  return static_cast<E>(value);
}

sirius::logical_type scalar_column_type(std::uint8_t type)
{
  auto const id = known_tag(type, sirius::type_id::DECIMAL, "unknown column type");
  switch (id) {
    case sirius::type_id::STRUCT:
    case sirius::type_id::LIST:
    case sirius::type_id::ARRAY:
    case sirius::type_id::DECIMAL:
      refuse_lake(lake::reason::lake_invalid_field,
                  lake::phase::construction,
                  "a column type that needs parameters this call does not carry");
    default: return sirius::logical_type::make(id);
  }
}

void declared_text(std::string_view value, bool required, char const* what)
{
  if ((required && value.empty()) || value.find('\0') != std::string_view::npos) {
    refuse_lake(lake::reason::lake_invalid_field, lake::phase::construction, what);
  }
}

void check_version(bool present, std::uint8_t kind, std::string_view value)
{
  if (!present) {
    if (!value.empty()) {
      refuse_lake(lake::reason::lake_invalid_field,
                  lake::phase::construction,
                  "a version that is absent has a value");
    }
    return;
  }
  (void)known_tag(kind, lake::version_kind::object_version_id, "unknown version kind");
  bounded(value.size(), lake::lake_limits::max_name_bytes, "version value too long");
  declared_text(value, true, "version value is empty or holds a NUL");
}

// Validate borrowed inputs before grow() or any copy. The builder still checks the complete
// request, including overlaps that only become adjacent after sorting.
struct lake_scan_draft {
  lake::request_builder builder;
  std::shared_ptr<lake::request const> request;
  bool failed{false};
  std::size_t columns{0};
  std::size_t delete_files{0};
  std::size_t files{0};

  template <typename Grow>
  void begin(std::uint8_t profile,
             std::uint32_t profile_version,
             std::string_view selector,
             std::string_view label,
             Grow&& grow)
  {
    auto const tag = known_tag(profile, lake::profile::iceberg, "unknown profile");
    bounded(selector.size(), lake::lake_limits::max_name_bytes, "selector too long");
    bounded(label.size(), lake::lake_limits::max_label_bytes, "label too long");
    declared_text(selector, false, "selector holds a NUL");
    declared_text(label, false, "label holds a NUL");
    lake::header header;
    header.profile         = tag;
    header.profile_version = profile_version;
    grow(selector.size() + label.size());
    header.selector.assign(selector);
    header.label.assign(label);
    builder.set_header(std::move(header));
  }

  template <typename Grow>
  void add_column(std::string_view name,
                  std::uint8_t type,
                  bool nullable,
                  bool has_field_id,
                  std::int32_t field_id,
                  std::uint8_t missing,
                  Grow&& grow)
  {
    lake::column column;
    column.type    = scalar_column_type(type);
    column.missing = known_tag(missing, lake::missing_policy::null_if_absent, "unknown policy");
    bounded(columns + 1, lake::lake_limits::max_columns, "too many columns");
    bounded(name.size(), lake::lake_limits::max_name_bytes, "column name too long");
    declared_text(name, true, "column name is empty or holds a NUL");
    if (has_field_id && field_id <= 0) {
      refuse_lake(lake::reason::lake_invalid_schema,
                  lake::phase::construction,
                  "a field id that is present is not positive");
    }
    column.nullable = nullable;
    column.field_id = has_field_id ? field_id : 0;
    grow(name.size());
    column.name.assign(name);
    builder.add_column(std::move(column));
    ++columns;
  }

  template <typename Grow>
  std::uint32_t add_delete_file(std::uint8_t kind,
                                std::string_view location,
                                std::uint64_t size,
                                bool has_version,
                                std::uint8_t version_kind,
                                std::string_view version,
                                Grow&& grow)
  {
    lake::delete_file file;
    file.kind = known_tag(kind, lake::delete_kind::deletion_vector, "unknown delete kind");
    bounded(delete_files + 1, lake::lake_limits::max_delete_files, "too many delete files");
    bounded(location.size(), lake::lake_limits::max_location_bytes, "location too long");
    check_version(has_version, version_kind, version);
    declared_text(location, true, "delete location is empty or holds a NUL");
    if (size == 0) {
      refuse_lake(
        lake::reason::lake_invalid_field, lake::phase::construction, "delete file size is zero");
    }
    file.size = size;
    grow(location.size() + version.size());
    file.location.assign(location);
    if (has_version) {
      file.version =
        lake::object_version{static_cast<lake::version_kind>(version_kind), std::string(version)};
    }
    auto const index = builder.add_delete_file(std::move(file));
    ++delete_files;
    return index;
  }

  static void check_file(std::size_t files,
                         std::string_view location,
                         std::uint64_t size,
                         bool has_version,
                         std::uint8_t version_kind,
                         std::string_view version,
                         bool ranged,
                         std::size_t ranges,
                         std::size_t range_lengths,
                         std::string_view delete_key,
                         std::uint8_t visibility,
                         std::size_t delete_refs)
  {
    if (ranged ? ranges == 0 || ranges != range_lengths : ranges != 0 || range_lengths != 0) {
      refuse_lake(lake::reason::lake_invalid_range,
                  lake::phase::construction,
                  "a file is whole, or has as many range starts as range lengths, at least one");
    }
    bounded(files, lake::lake_limits::max_files - 1, "too many files");
    bounded(ranges, lake::lake_limits::max_ranges_per_file, "too many byte ranges");
    bounded(delete_refs, lake::lake_limits::max_references_per_file, "too many delete references");
    bounded(location.size(), lake::lake_limits::max_location_bytes, "location too long");
    bounded(delete_key.size(), lake::lake_limits::max_location_bytes, "delete key too long");
    check_version(has_version, version_kind, version);
    declared_text(location, true, "location is empty or holds a NUL");
    declared_text(delete_key, false, "delete key holds a NUL");
    if (size == 0) {
      refuse_lake(lake::reason::lake_invalid_field, lake::phase::construction, "file size is zero");
    }
    (void)known_tag(visibility, lake::visibility::listed, "unknown visibility");
  }

  static void check_range(std::uint64_t size,
                          std::uint64_t start,
                          std::uint64_t length,
                          bool has_previous,
                          std::uint64_t previous_start,
                          std::uint64_t previous_end)
  {
    auto const refuse_range = [](char const* what) {
      refuse_lake(lake::reason::lake_invalid_range, lake::phase::construction, what);
    };
    if (length == 0 || start > std::numeric_limits<std::uint64_t>::max() - length) {
      refuse_range("a byte range is empty or ends beyond the largest offset");
    }
    if (start + length > size) { refuse_range("a byte range ends beyond the declared size"); }
    if (has_previous && start >= previous_start && start < previous_end) {
      refuse_range("byte ranges overlap");
    }
  }

  template <typename Grow>
  void add_file(std::string_view location,
                std::uint64_t size,
                bool has_version,
                std::uint8_t version_kind,
                std::string_view version,
                bool ranged,
                std::span<const std::uint64_t> range_starts,
                std::span<const std::uint64_t> range_lengths,
                bool has_row_count,
                std::uint64_t row_count,
                std::string_view delete_key,
                std::uint8_t visibility,
                std::span<const std::uint32_t> delete_refs,
                Grow&& grow)
  {
    check_file(files,
               location,
               size,
               has_version,
               version_kind,
               version,
               ranged,
               range_starts.size(),
               range_lengths.size(),
               delete_key,
               visibility,
               delete_refs.size());
    for (std::size_t i = 0; i < range_starts.size(); ++i) {
      check_range(size,
                  range_starts[i],
                  range_lengths[i],
                  i > 0,
                  i > 0 ? range_starts[i - 1] : 0,
                  i > 0 ? range_starts[i - 1] + range_lengths[i - 1] : 0);
    }
    lake::data_file file;
    file.visibility = static_cast<lake::visibility>(visibility);
    file.size       = size;
    if (has_row_count) { file.row_count = row_count; }
    grow(location.size() + version.size() + delete_key.size() +
         range_starts.size() * sizeof(lake::byte_range) +
         delete_refs.size() * sizeof(std::uint32_t));
    file.location.assign(location);
    file.delete_key.assign(delete_key);
    if (has_version) {
      file.version =
        lake::object_version{static_cast<lake::version_kind>(version_kind), std::string(version)};
    }
    if (ranged) {
      auto& ranges = file.ranges.emplace();
      ranges.reserve(range_starts.size());
      for (std::size_t i = 0; i < range_starts.size(); ++i) {
        ranges.push_back({range_starts[i], range_lengths[i]});
      }
    }
    file.deletes.assign(delete_refs.begin(), delete_refs.end());
    builder.add_file(std::move(file));
    ++files;
  }

  void end() { request = std::make_shared<lake::request const>(std::move(builder).build()); }
};

void refuse_reserved_reads(const std::vector<sirius::planner::named_table_read>& named_tables)
{
  for (auto const& table : named_tables) {
    if (sirius::planner::classify_lake_read(table.names).form !=
        sirius::planner::lake_read_form::ordinary) {
      refuse_lake(lake::reason::lake_reserved_read,
                  lake::phase::validation,
                  "the plan reads a name that is reserved for declared scans");
    }
  }
}

struct lake_generation {
  lake::scan_generation declared;
  // Fragment ID -> connection ID, in the same order as the installed batch.
  std::map<std::uint64_t, std::int64_t> ids;
};

struct lake_source {
  std::shared_ptr<sirius::transparent::read_view_registry> read_views;
  sirius::op::scan::scan_contract_id contract_id = 0;
};

// A provider key covers the request, not the columns selected by the optimizer. The marker
// evaluates no predicates: filters must remain above it.
void check_lake_slots(const sirius::op::scan::bound_table_scan& contract,
                      const lake::request& request)
{
  auto const refuse = [](char const* what) {
    refuse_lake(lake::reason::lake_occurrence, lake::phase::validation, what);
  };
  auto const columns = request.columns();
  auto const& bound  = *contract.view->identity;
  if (bound.bound_names.size() != columns.size() || bound.bound_types.size() != columns.size()) {
    refuse("the source of a declared scan is not bound to the declared columns");
  }
  for (std::size_t i = 0; i < columns.size(); ++i) {
    if (bound.bound_names[i] != columns[i].name ||
        bound.bound_types[i] != sirius::to_duckdb(columns[i].type)) {
      refuse("the source of a declared scan is not bound to the declared columns");
    }
  }
  auto const& ids = contract.columns.column_ids;
  if (contract.columns.requires_row_id || !contract.columns.virtual_columns.empty()) {
    refuse("the source of a declared scan reads a column the scan does not declare");
  }
  for (auto const& id : ids) {
    if (!id.HasPrimaryIndex() || id.IsVirtualColumn() || id.HasChildren() ||
        id.GetPrimaryIndex() >= columns.size()) {
      refuse("the source of a declared scan reads a column the scan does not declare");
    }
  }
  auto const& projection = contract.columns.projection_ids;
  auto const outputs     = projection.empty() ? ids.size() : projection.size();
  if (contract.output_types.size() != outputs) {
    refuse("the source of a declared scan does not give the columns it reads");
  }
  for (std::size_t slot = 0; slot < outputs; ++slot) {
    auto const read = projection.empty() ? slot : static_cast<std::size_t>(projection[slot]);
    if (read >= ids.size() || contract.output_types[slot] !=
                                sirius::to_duckdb(columns[ids[read].GetPrimaryIndex()].type)) {
      refuse("the source of a declared scan gives a column of another type than it declares");
    }
  }
  if (!contract.predicates.static_filter_fingerprint.empty()) {
    refuse("the source of a declared scan carries a predicate, which it does not evaluate");
  }
}

// A macro on the caller's search path must not shadow a generated view's source.
std::string system_function(std::string_view name)
{
  return std::string(SYSTEM_CATALOG "." DEFAULT_SCHEMA ".") + std::string(name);
}

struct commit_policy {
  bool lake{false};
  lake::phase phase{lake::phase::validation};
  bool* fail{nullptr};
};

// Run `body` in a transaction on `conn`; a failed rollback does not replace body's error.
// `serial` is held throughout because every Fragment of a Context shares `conn`, and a second
// BEGIN on it fails (and invalidates the open transaction) instead of waiting.
template <typename Body>
void in_transaction(std::mutex& serial,
                    duckdb::Connection& conn,
                    Body&& body,
                    commit_policy policy = {})
{
  run_transaction_entry_hook();
  std::lock_guard<std::mutex> lock(serial);
  conn.BeginTransaction();
  try {
    body();
  } catch (...) {
    try {
      conn.Rollback();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
    throw;
  }
  try {
    if (policy.fail != nullptr && std::exchange(*policy.fail, false)) {
      conn.Rollback();
      throw std::runtime_error("the commit failed");
    }
    conn.Commit();
  } catch (...) {
    if (!policy.lake) { throw; }
    refuse_lake(lake::reason::lake_commit, policy.phase, "the commit of the call failed");
  }
}

}  // namespace

// PIMPL: holds the engine + embedded DuckDB using DuckDB's own smart pointers
// (duckdb::shared_ptr, so the SiriusContext can register as a ClientContextState).
struct Context::Impl {
  duckdb::shared_ptr<duckdb::SiriusContext> context;
  duckdb::unique_ptr<duckdb::DuckDB> db;
  duckdb::unique_ptr<duckdb::Connection> conn;
  // Serializes transactions on `conn`; see in_transaction().
  std::mutex conn_mutex;
  // Ordinary inputs capture this registry inside the transaction. Declared scans use
  // only the set designated for their build attempt.
  sirius::object_store_scope::registry object_store;
  bool fail_next_build_commit{false};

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
    conn = duckdb::make_uniq<duckdb::Connection>(*db);
    // Register the engine on the connection and disable DuckDB optimizer rewrites this
    // no-fallback FFI path cannot safely execute.
    auto& client = *conn->context;
    client.registered_state->Insert(kSiriusStateKey, context);
    // Per-connection Sirius state (guard depths, capture bookkeeping) for the
    // embedded connection, mirroring OnConnectionOpened on the transparent path.
    client.registered_state->Insert("sirius_connection_state",
                                    duckdb::make_shared_ptr<duckdb::SiriusConnectionState>());

    // Fragment bind path: register catalog + sirius_stream_source before any plan binds.
    client.registered_state->Insert(sirius::exec::stream_bind_catalog::kStateKey,
                                    duckdb::make_shared_ptr<sirius::exec::stream_bind_catalog>());
    sirius::exec::register_stream_source_function(*db->instance);
    sirius::planner::register_lake_scan_function(*db->instance);
    duckdb::Settings::Set<duckdb::EnableOptimizerSetting>(
      client, duckdb::SetScope::LOCAL, duckdb::Value::BOOLEAN(true));
    auto& disabled = duckdb::DBConfig::GetConfig(client).options.disabled_optimizers;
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
  in_transaction(impl_->conn_mutex, *impl_->conn, [&] {
    // Captured once the transaction is held and before any binding consumes credentials: a
    // call still queued before this boundary may observe a later publication.
    snapshot = impl_->object_store.capture();
    run_capture_pause_hook();
    // The same result path as a zero-output Fragment.
    sirius::exec::fragment_spec spec;
    spec.plan_source = [&](duckdb::ClientContext&) {
      auto const lower_started = std::chrono::steady_clock::now();
      auto ranges              = admit_scan_inputs(client, plan, *snapshot, refuse_reserved_reads);
      auto bound               = lower_substrait(*impl_->conn, plan, std::move(ranges));
      lower_ms                 = elapsed_ms(lower_started);
      return bound;
    };
    // A view can hide a declared scan from the raw-plan check.
    spec.finished_plan = [](duckdb::unique_ptr<sirius::op::sirius_physical_operator>& finished) {
      if (!sirius::planner::collect_lake_occurrences(*finished).empty()) {
        refuse_lake(lake::reason::lake_occurrence,
                    lake::phase::validation,
                    "the plan reads a declared scan, which this entry does not carry");
      }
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

// --- ObjectStoreSet ----------------------------------------------------------------------------

class ObjectStoreSet {
 public:
  explicit ObjectStoreSet(std::shared_ptr<const lake::store_set> stores)
    : stores_(std::move(stores))
  {
  }
  [[nodiscard]] const std::shared_ptr<const lake::store_set>& stores() const noexcept
  {
    return stores_;
  }

 private:
  std::shared_ptr<const lake::store_set> stores_;
};

std::shared_ptr<const ObjectStoreSet> make_object_store_set(
  std::span<const std::shared_ptr<ObjectStoreConfig>> configs)
{
  std::vector<sirius::object_store_scope::settings> settings;
  settings.reserve(configs.size());
  for (auto const& cfg : configs) {
    if (!cfg) {
      throw std::invalid_argument("object_store: make_object_store_set requires every snapshot");
    }
    settings.push_back(to_settings(*cfg));
  }
  return std::make_shared<const ObjectStoreSet>(lake::make_store_set(settings));
}

bool object_store_sets_equal(const ObjectStoreSet& a, const ObjectStoreSet& b) noexcept
{
  auto const same = [](const sirius::object_store_scope::settings& x,
                       const sirius::object_store_scope::settings& y) {
    return x.endpoint == y.endpoint && x.region == y.region && x.access_key == y.access_key &&
           x.secret_key == y.secret_key && x.session_token == y.session_token &&
           x.transport == y.transport && x.signing_mode == y.signing_mode &&
           x.ca_bundle_path == y.ca_bundle_path && x.uri_prefix == y.uri_prefix;
  };
  auto const& left  = *a.stores();
  auto const& right = *b.stores();
  if (left.size() != right.size()) { return false; }
  // A set holds each prefix once, so equal sizes and every entry found make the sets equal.
  for (std::size_t i = 0; i < left.size(); ++i) {
    bool found = false;
    for (std::size_t j = 0; j < right.size() && !found; ++j) {
      found = same(left.settings_of(i), right.settings_of(j));
    }
    if (!found) { return false; }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Fragment
// ---------------------------------------------------------------------------

struct Fragment::Impl {
  explicit Impl(Context::Impl& ctx) : ctx(ctx) {}

  Context::Impl& ctx;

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

  // One streaming_fragment for both terminals. Empty outputs is a RESULT_COLLECTOR.
  std::unique_ptr<sirius::exec::streaming_fragment> fragment;
  // Scope set captured for this execution. An empty set is unconfigured; a null handle
  // means no capture has been stored.
  std::shared_ptr<const sirius::object_store_scope::scope_set> object_store;

  void require_not_built(const char* what) const
  {
    if (fragment) {
      throw sirius::invalid_input_exception(std::string("Fragment: ") + what +
                                            " must be called before build()");
    }
  }

  void require_built(const char* what) const
  {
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
          sirius::from_duckdb(duckdb::TransformStringToLogicalType(type_name, *ctx.conn->context)));
      }
      spec.expected_senders = declared.expected_senders;
      if (spec.expected_senders.empty()) { spec.expected_senders.insert(0); }
      spec.estimated_rows = declared.estimated_rows;
      resolved.emplace(id, std::move(spec));
    }
    return resolved;
  }

  // CREATE OR REPLACE VIEW sirius_stream_<id> AS
  //   SELECT * FROM system.main.sirius_stream_source(<id>)
  // Needs an open transaction, and the ids declared in the stream_bind_catalog so the view's
  // SELECT binds: call it from the plan source, which streaming_fragment::build() runs after
  // declaring them.
  void create_stream_views()
  {
    for (const auto& [id, _] : inputs) {
      const auto view_name = stream_view_name_of(id);
      const auto sql       = "CREATE OR REPLACE VIEW main." + view_name + " AS SELECT * FROM " +
                       system_function(sirius::exec::kStreamSourceFunctionName) + "(" +
                       std::to_string(id) + ")";
      auto res = ctx.conn->Query(sql);
      if (res->HasError()) { res->ThrowError(); }
    }
  }

  std::map<std::uint64_t, lake_scan_draft> lake_scans;
  // Each attempt consumes its designation, including on failure.
  std::shared_ptr<const ObjectStoreSet> designated_stores;
  std::shared_ptr<const ObjectStoreSet> lake_stores;
  std::shared_ptr<lake::statement_report> lake_report;
  std::map<std::uint64_t, lake_source> lake_sources;
  // A commit callback can inspect parked output. It must never wait for its own commit.
  enum class lake_run : std::uint8_t { none, undecided, committed, failed };
  std::atomic<lake_run> lake_state{lake_run::none};
  // Published by the store of lake_run::failed.
  lake_cause lake_failure{lake::reason::lake_executor, lake::phase::execution};
  // A failed declaration could not be marked by ID. Reject the entire fragment.
  bool declarations_failed{false};
  std::uint64_t declared_bytes{0};

  // Test seams (sirius_ffi_testing.hpp).
  std::shared_ptr<lake::scan_observer> lake_observer;
  bool fail_run_commit{false};
  std::atomic<bool> fail_export{false};
  std::atomic<bool> fail_detail_allocation{false};
  std::optional<std::size_t> fail_declaring_allocation;
  std::optional<std::uint64_t> substitute_source;
  std::optional<std::uint64_t> substitute_binding;

  [[nodiscard]] bool declares_scans() const noexcept { return !lake_scans.empty(); }

  template <typename Body>
  decltype(auto) reporting(LakeStatus& status, Body&& body)
  {
    status = {};
    try {
      return body();
    } catch (lake::lake_scan_error const& e) {
      fill_lake_status(status, e);
      if (fail_detail_allocation.exchange(false)) {
        throw lake::lake_scan_error(e.reason(), e.phase(), static_cast<char const*>(nullptr));
      }
      throw;
    }
  }

  void require_declaring() const
  {
    if (!ctx.context->get_config().get_lake_scan_config().enabled) {
      refuse_lake(lake::reason::lake_disabled,
                  lake::phase::construction,
                  "declared scans are not enabled (lake_scan.enabled)");
    }
    if (fragment) {
      refuse_lake(lake::reason::lake_call_order,
                  lake::phase::construction,
                  "a scan is declared before build()");
    }
    if (declarations_failed) {
      refuse_lake(lake::reason::lake_invalid_field,
                  lake::phase::construction,
                  "an earlier declaring call of the fragment failed");
    }
  }

  template <typename Body>
  decltype(auto) declaring(std::uint64_t scan_id, LakeStatus& status, Body&& body)
  {
    return reporting(status, [&]() -> decltype(auto) {
      require_declaring();
      if (scan_id > kMaxLakeScanId) {
        // There is no representable ID to mark. Do not let a later build accept a prefix.
        declarations_failed = true;
        refuse_lake(lake::reason::lake_invalid_field,
                    lake::phase::construction,
                    "a scan id is above the largest id a plan can name");
      }
      try {
        return body();
      } catch (std::bad_alloc const&) {
        fail_scan(scan_id);
        refuse_lake(lake::reason::lake_allocation,
                    lake::phase::construction,
                    "a declaring call could not allocate");
      } catch (...) {
        fail_scan(scan_id);
        throw;
      }
    });
  }

  // Even recording the failed ID can run out of memory.
  void fail_scan(std::uint64_t scan_id) noexcept
  {
    try {
      lake_scans[scan_id].failed = true;
    } catch (...) {
      declarations_failed = true;
    }
  }

  lake_scan_draft& open_scan(std::uint64_t scan_id)
  {
    auto const refuse = [](char const* what) {
      refuse_lake(lake::reason::lake_invalid_field, lake::phase::construction, what);
    };
    auto found = lake_scans.find(scan_id);
    if (found == lake_scans.end()) { refuse("the scan was not begun"); }
    if (found->second.failed) { refuse("an earlier call for the scan failed"); }
    if (found->second.request) { refuse("the scan is ended"); }
    return found->second;
  }

  void owned_growth(std::size_t bytes)
  {
    if (bytes > std::numeric_limits<std::uint64_t>::max() - declared_bytes) {
      refuse_lake(lake::reason::lake_structural_limit,
                  lake::phase::construction,
                  "declared input byte count overflow");
    }
    if (fail_declaring_allocation) {
      if (*fail_declaring_allocation == 0) {
        fail_declaring_allocation.reset();
        throw std::bad_alloc();
      }
      --*fail_declaring_allocation;
    }
    declared_bytes += bytes;
  }

  // The consumer binds equal-width schemas positionally and ignores emit and enhancements
  // on a read. Validate these before lowering loses the evidence.
  void check_lake_reads(const std::vector<sirius::planner::named_table_read>& named_tables) const
  {
    auto const refuse = [](char const* what) {
      refuse_lake(lake::reason::lake_occurrence, lake::phase::validation, what);
    };
    std::map<std::uint64_t, std::size_t> reads;
    for (auto const& table : named_tables) {
      auto const read = sirius::planner::classify_lake_read(table.names);
      if (read.form == sirius::planner::lake_read_form::forbidden) {
        refuse_lake(lake::reason::lake_reserved_read,
                    lake::phase::validation,
                    "the plan reads a reserved name in a form a plan may not use");
      }
      if (read.form != sirius::planner::lake_read_form::exact) { continue; }
      ++reads[read.scan_id];
      auto const declared = lake_scans.find(read.scan_id);
      if (declared == lake_scans.end()) { continue; }
      if (table.has_emit || table.has_enhancement) {
        refuse(
          "the read of a declared scan carries an output mapping or an enhancement, which "
          "the plan's consumer does not apply to a read");
      }
      auto const columns = declared->second.request->columns();
      if (!table.has_schema || table.columns.size() != columns.size() ||
          table.types.size() != columns.size()) {
        refuse("the read of a declared scan does not state the scan's columns");
      }
      for (std::size_t i = 0; i < columns.size(); ++i) {
        if (table.columns[i] != columns[i].name ||
            !sirius::planner::states_declared_type(table.types[i], columns[i].type)) {
          refuse("the read of a declared scan states another column than the scan declares");
        }
      }
    }
    for (auto const& [id, count] : reads) {
      if (!lake_scans.contains(id)) {
        refuse("the plan reads a scan the fragment does not declare");
      }
      if (count != 1) { refuse("the plan reads a declared scan more than once"); }
    }
    for (auto const& [id, scan] : lake_scans) {
      if (!reads.contains(id)) { refuse("the plan does not read a declared scan"); }
    }
  }

  // Host IDs are fragment-local. A connection ID can never be reused, even after rollback.
  void declare_lake_scans(duckdb::ClientContext& client,
                          const std::shared_ptr<const ObjectStoreSet>& stores,
                          lake_generation& owned) const
  {
    if (lake_scans.empty()) { return; }
    std::vector<lake::declared_scan> batch;
    batch.reserve(lake_scans.size());
    auto const first = lake::next_scan_id(client);
    if (static_cast<std::uint64_t>(first) > kMaxLakeScanId - (lake_scans.size() - 1)) {
      refuse_lake(lake::reason::lake_duplicate_scan,
                  lake::phase::validation,
                  "the connection has too few scan ids left");
    }
    // Use an offset: incrementing a final ID of INT64_MAX would overflow.
    std::int64_t place = 0;
    for (auto const& [id, scan] : lake_scans) {
      auto const declared = first + place;
      owned.ids.emplace(id, declared);
      batch.push_back({declared, scan.request});
      ++place;
    }
    lake::declare_options options;
    options.observer = lake_observer;
    options.stores   = stores ? stores->stores() : nullptr;
    owned.declared   = lake::declare_scan_generation(client, batch, lake::lake_limits{}, options);
  }

  void create_lake_views(duckdb::ClientContext& client,
                         const lake_generation& owned,
                         std::vector<std::string>& views)
  {
    for (auto const& [id, declared_id] : owned.ids) {
      duckdb::EntryLookupInfo lookup(
        duckdb::CatalogType::TABLE_ENTRY,
        duckdb::QualifiedName(duckdb::Identifier(sirius::planner::lake_scan_table_name(id))));
      if (duckdb::Catalog::GetEntry(client, lookup, duckdb::OnEntryNotFound::RETURN_NULL)) {
        refuse_lake(lake::reason::lake_namespace_collision,
                    lake::phase::validation,
                    "an object of the connection has the reserved name of a declared scan");
      }
    }
    views.reserve(owned.ids.size());
    for (auto const& [id, declared_id] : owned.ids) {
      auto name = sirius::planner::lake_scan_table_name(id);
      auto res  = ctx.conn->Query("CREATE VIEW main." + name + " AS SELECT * FROM " +
                                 system_function(sirius::planner::k_lake_scan_function) + "(" +
                                 std::to_string(declared_id) + "::BIGINT)");
      if (res->HasError()) { res->ThrowError(); }
      views.push_back(std::move(name));
    }
  }

  void drop_lake_views(const std::vector<std::string>& views)
  {
    for (auto const& name : views) {
      auto res = ctx.conn->Query("DROP VIEW main." + name);
      if (res->HasError()) { res->ThrowError(); }
    }
  }

  // Optimization can eliminate or duplicate a source even when the raw reads match.
  void check_lake_occurrences(duckdb::unique_ptr<sirius::op::sirius_physical_operator>& plan,
                              const lake_generation& owned,
                              std::map<std::uint64_t, lake_source>& sources)
  {
    auto const refuse = [](char const* what) {
      refuse_lake(lake::reason::lake_occurrence, lake::phase::validation, what);
    };
    if (auto const id = std::exchange(substitute_source, std::nullopt)) {
      if (!sirius::planner::replace_lake_occurrence(plan, owned.declared.id(), owned.ids.at(*id))) {
        throw std::logic_error("no lake source to substitute");
      }
    }
    auto occurrences = sirius::planner::collect_lake_occurrences(*plan);
    if (auto const id = std::exchange(substitute_binding, std::nullopt)) {
      auto const target = owned.ids.at(*id);
      auto const found =
        std::find_if(occurrences.begin(), occurrences.end(), [&](auto const& item) {
          return item.declaration && item.declaration->entry.scan_id == target &&
                 item.declaration->entry.generation == owned.declared.id();
        });
      if (found == occurrences.end()) throw std::logic_error("no lake binding to substitute");
      found->declaration = std::make_shared<lake::bound_declaration const>(*found->declaration);
    }
    auto const installed = owned.declared.declarations();
    if (installed.size() != owned.ids.size() || occurrences.size() != installed.size()) {
      refuse("the plan does not have one source per declared scan");
    }
    std::map<std::int64_t, const sirius::planner::lake_occurrence*> by_id;
    for (auto const& occurrence : occurrences) {
      if (!occurrence.declaration) { refuse("a declared scan has no binding"); }
      auto const& entry = occurrence.declaration->entry;
      if (entry.generation != owned.declared.id()) {
        refuse("the plan reads a declared scan that is not the fragment's");
      }
      if (!by_id.emplace(entry.scan_id, &occurrence).second) {
        refuse("a declared scan has more than one source in the plan");
      }
    }
    // Installation copies the request. Only the installed binding proves ownership;
    // canonical bytes alone do not identify a generation or its stores.
    std::size_t ordinal = 0;
    for (auto const& [id, declared_id] : owned.ids) {
      auto const& expected = installed[ordinal++];
      if (!expected || !expected->entry.value ||
          expected->entry.generation != owned.declared.id() ||
          expected->entry.scan_id != declared_id) {
        refuse("the installed declaration does not match its assigned scan id");
      }
      auto const found = by_id.find(declared_id);
      if (found == by_id.end()) { refuse("a declared scan has no source in the plan"); }
      auto const& occurrence = *found->second;
      if (occurrence.declaration != expected || !occurrence.read_views ||
          occurrence.typed_empty != expected->entry.value->files().empty()) {
        refuse("the source does not match the installed declaration");
      }
      auto const& contract = occurrence.read_views->entry(occurrence.contract_id).contract;
      auto const& view     = contract.view;
      if (contract.contract_id != occurrence.contract_id || !view || !view->identity ||
          view->identity->source.kind != sirius::op::scan::source_kind::lake_scan) {
        refuse("the source is not registered as a declared scan");
      }
      auto const* provider =
        std::get_if<sirius::op::scan::provider_read_identity>(&view->identity->data_view);
      auto const& request = lake_scans.at(id).request;
      auto const identity = lake::canonical_identity(*request);
      if (provider == nullptr || provider->key.size() != identity.size() ||
          !std::equal(
            identity.begin(), identity.end(), provider->key.begin(), [](std::byte b, char c) {
              return b == static_cast<std::byte>(c);
            })) {
        refuse("the source of a declared scan does not have its identity");
      }
      check_lake_slots(contract, *request);
      sources.emplace(id, lake_source{occurrence.read_views, occurrence.contract_id});
    }
  }

  void end_with(lake_cause cause) noexcept
  {
    fragment->fail_after_run(std::make_exception_ptr(lake::lake_scan_error(
      cause.reason, cause.phase, "the fragment that produced this output failed")));
    lake_failure = cause;
    lake_state.store(lake_run::failed);
  }

  void rethrow_terminal() const
  {
    if (lake_state.load() == lake_run::failed) {
      refuse_lake(lake_failure.reason, lake_failure.phase, "the fragment failed before");
    }
  }

  [[nodiscard]] bool published() const
  {
    if (!declares_scans()) { return true; }
    rethrow_terminal();
    return lake_state.load() == lake_run::committed;
  }

  void require_published(char const* call, bool typed) const
  {
    if (published()) { return; }
    if (typed) {
      refuse_lake(lake::reason::lake_call_order,
                  lake::phase::execution,
                  "the call needs a run of the fragment whose commit succeeded");
    }
    throw sirius::invalid_input_exception(std::string("Fragment: ") + call +
                                          " needs a run of the fragment whose commit succeeded");
  }

  void require_output(std::uint64_t stream_id) const
  {
    if (std::find(outputs.begin(), outputs.end(), stream_id) == outputs.end()) {
      throw sirius::invalid_input_exception("streaming_fragment: no output stream with id " +
                                            std::to_string(stream_id));
    }
  }

  void build(const std::string& substrait_plan);
  void run(bool& entered);
  std::size_t relay(Impl& source,
                    std::uint64_t source_stream_id,
                    std::uint64_t input_stream_id,
                    std::uint32_t sender_id);
  void export_result(std::uintptr_t out_stream_addr, bool typed);
};

Fragment::Fragment(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Fragment::~Fragment() = default;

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
  impl_->require_not_built("build");
  impl_->build(substrait_plan);
}

void Fragment::build(const std::string& substrait_plan, LakeStatus& status)
{
  impl_->reporting(status, [&] {
    if (impl_->fragment) {
      refuse_lake(lake::reason::lake_call_order,
                  lake::phase::validation,
                  "build() was called on a built fragment");
    }
    impl_->build(substrait_plan);
  });
}

void Fragment::Impl::build(const std::string& substrait_plan)
{
  auto stores = std::exchange(designated_stores, nullptr);
  if (declarations_failed) {
    refuse_lake(lake::reason::lake_invalid_field,
                lake::phase::construction,
                "build() needs every declaring call of the fragment to have succeeded");
  }
  for (auto const& [id, scan] : lake_scans) {
    if (scan.failed || !scan.request) {
      refuse_lake(lake::reason::lake_invalid_field,
                  lake::phase::construction,
                  "build() needs every declared scan ended, without a failed call");
    }
  }

  auto& client = *ctx.conn->context;
  std::unique_ptr<sirius::exec::streaming_fragment> built;
  // Keep attempt owners through unlock. Only a successful commit transfers them to the Fragment.
  std::shared_ptr<const sirius::object_store_scope::scope_set> captured;
  std::shared_ptr<lake::statement_report> report;
  std::map<std::uint64_t, lake_source> sources;
  lake_generation owned;
  std::vector<std::string> views;
  // Type-name parsing, CREATE VIEW, and Substrait lowering all need an active transaction. A
  // failure rolls back the views, so a half-declared fragment leaves nothing behind.
  in_transaction(
    ctx.conn_mutex,
    *ctx.conn,
    [&] {
      // Unlike the views, catalog entries are not transactional. Detach before rollback.
      struct detach_on_exit {
        lake_generation& owned;
        ~detach_on_exit() { owned.declared.detach(); }
      } const detach{owned};
      // Captured once the transaction is held and before any binding consumes credentials.
      captured = ctx.object_store.capture();
      run_capture_pause_hook();
      sirius::exec::fragment_spec spec;
      spec.inputs      = resolve_inputs();
      spec.outputs     = outputs;
      spec.plan_source = [&](duckdb::ClientContext&) {
        auto ranges = admit_scan_inputs(
          client, substrait_plan, *captured, [&](auto const& names) { check_lake_reads(names); });
        declare_lake_scans(client, stores, owned);
        create_lake_views(client, owned, views);
        create_stream_views();
        // The scans are lowered outside a statement: they report into the fragment's own report.
        if (declares_scans()) { report = lake::begin_statement_report(client); }
        return lower_substrait(*ctx.conn, substrait_plan, std::move(ranges));
      };
      spec.finished_plan = [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator>& plan) {
        check_lake_occurrences(plan, owned, sources);
      };
      if (broadcast_outputs) {
        sirius::op::partition_spec broadcast;
        broadcast.mode    = sirius::op::partition_mode::broadcast;
        spec.partitioning = std::move(broadcast);
      } else if (!hash_key_columns.empty()) {
        // key_cast_types left empty. streaming_fragment::build() fills them from output types.
        sirius::op::partition_spec hash;
        hash.mode         = sirius::op::partition_mode::hash;
        hash.key_columns  = hash_key_columns;
        spec.partitioning = std::move(hash);
      }

      built = std::make_unique<sirius::exec::streaming_fragment>(client, std::move(spec));
      built->build();
      drop_lake_views(views);
    },
    commit_policy{.lake  = declares_scans(),
                  .phase = lake::phase::validation,
                  .fail  = &ctx.fail_next_build_commit});
  object_store = std::move(captured);
  fragment     = std::move(built);
  lake_stores  = std::move(stores);
  lake_report  = std::move(report);
  lake_sources = std::move(sources);
}

std::size_t Fragment::relay_from(Fragment& source,
                                 std::uint64_t source_stream_id,
                                 std::uint64_t input_stream_id,
                                 std::uint32_t sender_id)
{
  impl_->require_built("relay_from()");
  if (!source.impl_->fragment) {
    throw sirius::invalid_input_exception(
      "Fragment: relay_from() requires the source fragment to have been built");
  }
  return impl_->relay(*source.impl_, source_stream_id, input_stream_id, sender_id);
}

std::size_t Fragment::relay_from(Fragment& source,
                                 std::uint64_t source_stream_id,
                                 std::uint64_t input_stream_id,
                                 std::uint32_t sender_id,
                                 LakeStatus& status)
{
  return impl_->reporting(status, [&] {
    if (!impl_->fragment || !source.impl_->fragment) {
      refuse_lake(lake::reason::lake_call_order,
                  lake::phase::execution,
                  "relay_from() needs both fragments built");
    }
    source.impl_->rethrow_terminal();
    impl_->rethrow_terminal();
    source.impl_->require_published("relay_from()", /*typed=*/true);
    try {
      impl_->fragment->check_relay(
        *source.impl_->fragment, source_stream_id, input_stream_id, sender_id);
    } catch (sirius::invalid_input_exception const&) {
      refuse_lake(lake::reason::lake_call_order,
                  lake::phase::execution,
                  "relay_from() cannot move this stream between these fragments now");
    }
    // A closed input can reject a batch after the pull. That is not a precondition failure.
    return impl_->relay(*source.impl_, source_stream_id, input_stream_id, sender_id);
  });
}

std::size_t Fragment::Impl::relay(Impl& source,
                                  std::uint64_t source_stream_id,
                                  std::uint64_t input_stream_id,
                                  std::uint32_t sender_id)
{
  source.rethrow_terminal();
  rethrow_terminal();
  source.require_published("relay_from()", /*typed=*/false);
  return fragment->relay_from(*source.fragment, source_stream_id, input_stream_id, sender_id);
}

void Fragment::close_input(std::uint64_t stream_id, std::uint32_t sender_id)
{
  impl_->require_built("close_input()");
  impl_->fragment->close_input(stream_id, sender_id);
}

void Fragment::run()
{
  impl_->require_built("run()");
  bool entered = false;
  impl_->run(entered);
}

void Fragment::run(LakeStatus& status)
{
  impl_->reporting(status, [&] {
    if (!impl_->fragment) {
      refuse_lake(
        lake::reason::lake_call_order, lake::phase::execution, "run() was called before build()");
    }
    bool entered = false;
    try {
      impl_->run(entered);
    } catch (sirius::invalid_input_exception const&) {
      if (entered) { throw; }
      refuse_lake(lake::reason::lake_call_order,
                  lake::phase::execution,
                  "run() needs a built fragment that has not run, with every input closed");
    }
  });
}

void Fragment::Impl::run(bool& entered)
{
  entered = false;
  rethrow_terminal();
  // Decide entry under conn_mutex: another caller may have run the fragment while we waited.
  auto const enter = [&] {
    rethrow_terminal();
    auto const was_runnable = fragment->runnable();
    if (was_runnable && declares_scans()) { lake_state.store(lake_run::undecided); }
    try {
      fragment->run();
    } catch (...) {
      entered = was_runnable && !fragment->runnable();
      if (was_runnable && !entered && declares_scans()) { lake_state.store(lake_run::none); }
      throw;
    }
    entered = true;
  };
  if (!declares_scans()) {
    // Scans read DuckDB MVCC state through the active transaction.
    in_transaction(ctx.conn_mutex, *ctx.conn, enter);
    return;
  }
  try {
    in_transaction(
      ctx.conn_mutex,
      *ctx.conn,
      [&] {
        enter();
        if (lake_report && lake_report->stop_requested()) {
          refuse_lake(lake::reason::lake_cancelled,
                      lake::phase::execution,
                      "the caller stopped a declared scan");
        }
      },
      commit_policy{.lake = true, .phase = lake::phase::execution, .fail = &fail_run_commit});
  } catch (...) {
    if (!entered) { throw; }
    // A later stop or executor error must not replace a recorded scan failure.
    lake_cause cause{lake::reason::lake_executor, lake::phase::execution};
    try {
      throw;
    } catch (lake::lake_scan_error const& e) {
      cause = {e.reason(), e.phase()};
      if (e.reason() != lake::reason::lake_commit && lake_report && lake_report->has_cause()) {
        auto const first = lake_report->result();
        cause            = {first.reason, first.phase};
      }
    } catch (...) {
      if (lake_report) {
        auto const first = lake_report->result();
        cause            = {first.reason, first.phase};
      }
    }
    end_with(cause);
    refuse_lake(cause.reason, cause.phase, "a fragment that reads declared scans failed");
  }
  lake_state.store(lake_run::committed);
}

void Fragment::prepare(LakeStatus& status)
{
  impl_->reporting(status, [&] {
    if (!impl_->fragment) {
      refuse_lake(lake::reason::lake_call_order,
                  lake::phase::preparation,
                  "prepare() was called before build()");
    }
    impl_->rethrow_terminal();
  });
}

void Fragment::result_to_arrow(std::uintptr_t out_stream_addr)
{
  impl_->require_built("result_to_arrow()");
  impl_->export_result(out_stream_addr, /*typed=*/false);
}

void Fragment::result_to_arrow(std::uintptr_t out_stream_addr, LakeStatus& status)
{
  impl_->reporting(status, [&] {
    if (!impl_->fragment) {
      refuse_lake(lake::reason::lake_call_order,
                  lake::phase::execution,
                  "result_to_arrow() was called before build()");
    }
    impl_->export_result(out_stream_addr, /*typed=*/true);
  });
}

void Fragment::Impl::export_result(std::uintptr_t out_stream_addr, bool typed)
{
  rethrow_terminal();
  require_published("result_to_arrow()", typed);
  duckdb::unique_ptr<duckdb::QueryResult> result;
  try {
    result = fragment->take_result();
  } catch (sirius::invalid_input_exception const&) {
    if (!typed) { throw; }
    refuse_lake(lake::reason::lake_call_order,
                lake::phase::execution,
                "result_to_arrow() needs a result fragment that ran, once");
  }
  auto& out = *reinterpret_cast<ArrowArrayStream*>(out_stream_addr);
  if (!declares_scans()) {
    sirius::exec::export_arrow_result(std::move(result), out, kArrowBatchSize);
    return;
  }
  try {
    if (fail_export.exchange(false)) { throw std::runtime_error("the export failed"); }
    sirius::exec::export_arrow_result(std::move(result), out, kArrowBatchSize);
  } catch (...) {
    // The export is a boundary of its own: its failure is not the fragment's cause.
    refuse_lake(
      lake::reason::lake_export, lake::phase::execution, "the export of the result failed");
  }
}

// --- Declared scans ----------------------------------------------------------------------------

void Fragment::scan_begin(std::uint64_t scan_id,
                          std::uint8_t profile,
                          std::uint32_t profile_version,
                          std::string_view selector,
                          std::string_view label,
                          LakeStatus& status)
{
  impl_->declaring(scan_id, status, [&] {
    if (impl_->lake_scans.contains(scan_id)) {
      refuse_lake(lake::reason::lake_invalid_field,
                  lake::phase::construction,
                  "a scan is declared once per fragment");
    }
    lake_scan_draft scan;
    scan.begin(profile, profile_version, selector, label, [&](std::size_t bytes) {
      impl_->owned_growth(bytes);
    });
    impl_->lake_scans.emplace(scan_id, std::move(scan));
  });
}

void Fragment::scan_add_column(std::uint64_t scan_id,
                               std::string_view name,
                               std::uint8_t type,
                               bool nullable,
                               bool has_field_id,
                               std::int32_t field_id,
                               std::uint8_t missing,
                               LakeStatus& status)
{
  impl_->declaring(scan_id, status, [&] {
    impl_->open_scan(scan_id).add_column(
      name, type, nullable, has_field_id, field_id, missing, [&](std::size_t bytes) {
        impl_->owned_growth(bytes);
      });
  });
}

std::uint32_t Fragment::scan_add_delete_file(std::uint64_t scan_id,
                                             std::uint8_t kind,
                                             std::string_view location,
                                             std::uint64_t size,
                                             bool has_version,
                                             std::uint8_t version_kind,
                                             std::string_view version,
                                             LakeStatus& status)
{
  return impl_->declaring(scan_id, status, [&] {
    return impl_->open_scan(scan_id).add_delete_file(
      kind, location, size, has_version, version_kind, version, [&](std::size_t bytes) {
        impl_->owned_growth(bytes);
      });
  });
}

void Fragment::scan_add_file(std::uint64_t scan_id,
                             std::string_view location,
                             std::uint64_t size,
                             bool has_version,
                             std::uint8_t version_kind,
                             std::string_view version,
                             bool ranged,
                             std::span<const std::uint64_t> range_starts,
                             std::span<const std::uint64_t> range_lengths,
                             bool has_row_count,
                             std::uint64_t row_count,
                             std::string_view delete_key,
                             std::uint8_t visibility,
                             std::span<const std::uint32_t> delete_refs,
                             LakeStatus& status)
{
  impl_->declaring(scan_id, status, [&] {
    impl_->open_scan(scan_id).add_file(location,
                                       size,
                                       has_version,
                                       version_kind,
                                       version,
                                       ranged,
                                       range_starts,
                                       range_lengths,
                                       has_row_count,
                                       row_count,
                                       delete_key,
                                       visibility,
                                       delete_refs,
                                       [&](std::size_t bytes) { impl_->owned_growth(bytes); });
  });
}

void Fragment::scan_end(std::uint64_t scan_id, LakeStatus& status)
{
  impl_->declaring(scan_id, status, [&] { impl_->open_scan(scan_id).end(); });
}

void Fragment::bind_object_stores(std::shared_ptr<const ObjectStoreSet> set, LakeStatus& status)
{
  impl_->reporting(status, [&] {
    impl_->require_declaring();
    if (!set) {
      refuse_lake(lake::reason::lake_invalid_field,
                  lake::phase::construction,
                  "bind_object_stores() requires a set");
    }
    if (impl_->designated_stores) {
      refuse_lake(lake::reason::lake_call_order,
                  lake::phase::construction,
                  "a set is designated once for a build attempt");
    }
    impl_->designated_stores = std::move(set);
  });
}

std::size_t Fragment::output_batch_count(std::uint64_t stream_id) const
{
  if (!impl_->fragment) { return 0; }
  if (!impl_->published()) {
    impl_->require_output(stream_id);
    return 0;
  }
  return impl_->fragment->output_batch_count(stream_id);
}

std::uint64_t Fragment::output_row_count(std::uint64_t stream_id) const
{
  impl_->require_built("output_row_count()");
  if (!impl_->published()) {
    impl_->require_output(stream_id);
    return 0;
  }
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

std::span<const LakeReasonInfo> lake_reason_catalog() noexcept
{
  // The first call must work even when the allocator is failing.
  static std::array<LakeReasonInfo, lake::reason_count> const catalog = []() noexcept {
    std::array<LakeReasonInfo, lake::reason_count> rows{};
    auto const reasons = lake::all_reasons();
    for (std::size_t i = 0; i < rows.size(); ++i) {
      rows[i] = {static_cast<std::uint16_t>(reasons[i]),
                 lake::reason_name(reasons[i]),
                 static_cast<std::uint8_t>(lake::class_of(reasons[i]))};
    }
    return rows;
  }();
  return catalog;
}

std::unique_ptr<std::string> lake_scan_name(std::uint64_t scan_id, LakeStatus& status)
{
  return with_lake_status(status, [&] {
    if (scan_id > kMaxLakeScanId) {
      refuse_lake(lake::reason::lake_invalid_field,
                  lake::phase::construction,
                  "a scan id is above the largest id a plan can name");
    }
    return std::make_unique<std::string>(sirius::planner::lake_scan_table_name(scan_id));
  });
}

extern "C" std::uint32_t sirius_lake_abi_version_v1() noexcept { return 1; }

// --- For the Rust binding (sirius/detail/ffi_binding.hpp) ---------------------------------------

namespace detail {

struct LakeScanDraft::Impl {
  lake_scan_draft scan;
  bool begun{false};

  // Shape inspection uses the same constructor without installing a declaration.
  template <typename Body>
  decltype(auto) call(LakeStatus& status, bool begins, Body&& body)
  {
    return with_lake_status(status, [&]() -> decltype(auto) {
      auto const refuse = [](char const* what) {
        refuse_lake(lake::reason::lake_invalid_field, lake::phase::construction, what);
      };
      try {
        if (scan.failed) { refuse("an earlier call for the scan failed"); }
        if (scan.request) { refuse("the scan is ended"); }
        if (begins == begun) {
          refuse(begins ? "the scan is begun once" : "the scan was not begun");
        }
        return body();
      } catch (std::bad_alloc const&) {
        scan.failed = true;
        refuse_lake(lake::reason::lake_allocation,
                    lake::phase::construction,
                    "a declaring call could not allocate");
      } catch (...) {
        scan.failed = true;
        throw;
      }
    });
  }

  [[nodiscard]] const lake::data_file& file(std::size_t index) const
  {
    if (!scan.request || index >= scan.request->files().size()) {
      throw std::out_of_range("LakeScanDraft: no such file of an ended scan");
    }
    return scan.request->files()[index];
  }
};

LakeScanDraft::LakeScanDraft() : impl_(std::make_unique<Impl>()) {}
LakeScanDraft::~LakeScanDraft() = default;

std::unique_ptr<LakeScanDraft> make_lake_scan_draft() { return std::make_unique<LakeScanDraft>(); }

void LakeScanDraft::begin(std::uint8_t profile,
                          std::uint32_t profile_version,
                          std::string_view selector,
                          std::string_view label,
                          LakeStatus& status)
{
  impl_->call(status, /*begins=*/true, [&] {
    impl_->scan.begin(profile, profile_version, selector, label, [](std::size_t) {});
    impl_->begun = true;
  });
}

void LakeScanDraft::add_column(std::string_view name,
                               std::uint8_t type,
                               bool nullable,
                               bool has_field_id,
                               std::int32_t field_id,
                               std::uint8_t missing,
                               LakeStatus& status)
{
  impl_->call(status, /*begins=*/false, [&] {
    impl_->scan.add_column(
      name, type, nullable, has_field_id, field_id, missing, [](std::size_t) {});
  });
}

std::uint32_t LakeScanDraft::add_delete_file(std::uint8_t kind,
                                             std::string_view location,
                                             std::uint64_t size,
                                             bool has_version,
                                             std::uint8_t version_kind,
                                             std::string_view version,
                                             LakeStatus& status)
{
  return impl_->call(status, /*begins=*/false, [&] {
    return impl_->scan.add_delete_file(
      kind, location, size, has_version, version_kind, version, [](std::size_t) {});
  });
}

void LakeScanDraft::add_file(std::string_view location,
                             std::uint64_t size,
                             bool has_version,
                             std::uint8_t version_kind,
                             std::string_view version,
                             bool ranged,
                             std::span<const std::uint64_t> range_starts,
                             std::span<const std::uint64_t> range_lengths,
                             bool has_row_count,
                             std::uint64_t row_count,
                             std::string_view delete_key,
                             std::uint8_t visibility,
                             std::span<const std::uint32_t> delete_refs,
                             LakeStatus& status)
{
  impl_->call(status, /*begins=*/false, [&] {
    impl_->scan.add_file(location,
                         size,
                         has_version,
                         version_kind,
                         version,
                         ranged,
                         range_starts,
                         range_lengths,
                         has_row_count,
                         row_count,
                         delete_key,
                         visibility,
                         delete_refs,
                         [](std::size_t) {});
  });
}

void LakeScanDraft::end(LakeStatus& status)
{
  impl_->call(status, /*begins=*/false, [&] { impl_->scan.end(); });
}

std::size_t LakeScanDraft::file_count() const
{
  return impl_->scan.request ? impl_->scan.request->files().size() : 0;
}

bool LakeScanDraft::file_ranged(std::size_t file) const
{
  return impl_->file(file).ranges.has_value();
}

std::size_t LakeScanDraft::file_range_count(std::size_t file) const
{
  auto const& ranges = impl_->file(file).ranges;
  return ranges ? ranges->size() : 0;
}

std::uint64_t LakeScanDraft::file_range_start(std::size_t file, std::size_t range) const
{
  return impl_->file(file).ranges.value().at(range).start;
}

std::uint64_t LakeScanDraft::file_range_length(std::size_t file, std::size_t range) const
{
  return impl_->file(file).ranges.value().at(range).length;
}

std::span<const std::uint32_t> LakeScanDraft::file_delete_refs(std::size_t file) const
{
  return impl_->file(file).deletes;
}

std::uint64_t LakeScanDraft::identity_bytes() const
{
  return impl_->scan.request ? impl_->scan.request->identity_bytes() : 0;
}

void check_lake_file(std::size_t files,
                     std::string_view location,
                     std::uint64_t size,
                     bool has_version,
                     std::uint8_t version_kind,
                     std::string_view version,
                     bool ranged,
                     std::size_t ranges,
                     std::string_view delete_key,
                     std::uint8_t visibility,
                     std::size_t delete_refs,
                     LakeStatus& status)
{
  with_lake_status(status, [&] {
    lake_scan_draft::check_file(files,
                                location,
                                size,
                                has_version,
                                version_kind,
                                version,
                                ranged,
                                ranges,
                                ranges,
                                delete_key,
                                visibility,
                                delete_refs);
  });
}

void check_lake_file_range(std::uint64_t size,
                           std::uint64_t start,
                           std::uint64_t length,
                           bool has_previous,
                           std::uint64_t previous_start,
                           std::uint64_t previous_end,
                           LakeStatus& status)
{
  with_lake_status(status, [&] {
    lake_scan_draft::check_range(size, start, length, has_previous, previous_start, previous_end);
  });
}

}  // namespace detail

std::unique_ptr<std::string> stream_view_name(std::uint64_t stream_id)
{
  return std::make_unique<std::string>(stream_view_name_of(stream_id));
}

struct testing_access {
  static Context::Impl& of(Context& context) { return *context.impl_; }
  static Fragment::Impl& of(Fragment& fragment) { return *fragment.impl_; }
  static const Fragment::Impl& of(const Fragment& fragment) { return *fragment.impl_; }
};

namespace testing {

void with_connection(Context& context, std::function<void(duckdb::Connection&)> body)
{
  auto& impl = testing_access::of(context);
  std::lock_guard<std::mutex> lock(impl.conn_mutex);
  body(*impl.conn);
}

std::string lake_provider_key(const Fragment& fragment, std::uint64_t scan_id)
{
  auto const& source = testing_access::of(fragment).lake_sources.at(scan_id);
  auto const& view   = source.read_views->entry(source.contract_id).contract.view;
  return std::get<sirius::op::scan::provider_read_identity>(view->identity->data_view).key;
}

void fail_next_build_commit(Context& context)
{
  testing_access::of(context).fail_next_build_commit = true;
}

void fail_next_run_commit(Fragment& fragment)
{
  testing_access::of(fragment).fail_run_commit = true;
}

void fail_next_export(Fragment& fragment) { testing_access::of(fragment).fail_export = true; }

void fail_next_detail_allocation(Fragment& fragment)
{
  testing_access::of(fragment).fail_detail_allocation = true;
}

void fail_declaring_allocation_after(Fragment& fragment, std::size_t allocations)
{
  testing_access::of(fragment).fail_declaring_allocation = allocations;
}

void substitute_lake_source_once(Fragment& fragment, std::uint64_t scan_id)
{
  testing_access::of(fragment).substitute_source = scan_id;
}

void substitute_lake_binding_once(Fragment& fragment, std::uint64_t scan_id)
{
  testing_access::of(fragment).substitute_binding = scan_id;
}

void set_lake_observer(Fragment& fragment, std::shared_ptr<lake::scan_observer> observer)
{
  testing_access::of(fragment).lake_observer = std::move(observer);
}

void set_context_lake_observer(Context& context, std::shared_ptr<lake::scan_observer> observer)
{
  auto& manager = testing_access::of(context).context->get_scan_manager();
  if (!observer) {
    manager.observe_io_context_requests_for_testing({});
    return;
  }
  manager.observe_io_context_requests_for_testing([observer](std::string_view) {
    observer->factory_requests.fetch_add(1, std::memory_order_relaxed);
  });
}

std::uint64_t declared_bytes_copied(const Fragment& fragment)
{
  return testing_access::of(fragment).declared_bytes;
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
