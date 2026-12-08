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

#pragma once

#include "op/scan/lake/lake_scan_limits.hpp"
#include "op/scan/lake/lake_scan_outcome.hpp"
#include "op/scan/lake/lake_scan_request.hpp"
#include "op/scan/lake/lake_store_route.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace duckdb {
class ClientContext;
}  // namespace duckdb

namespace sirius::op::scan::lake {

struct declared_scan {
  std::int64_t scan_id = -1;  ///< 0 to INT64_MAX: what the marker's BIGINT argument can name.
  std::shared_ptr<lake::request const> value;
};

struct declared_entry {
  std::uint64_t generation = 0;
  std::int64_t scan_id     = -1;
  std::shared_ptr<lake::request const> value;
};

/// Reports what the scans of one generation do. Tests install it; it never decides an outcome.
struct scan_observer {
  /// Every attempt to open a data or delete object, counted before it can succeed.
  std::atomic<std::uint64_t> open_attempts{0};
  /// The probes the scans issue: the open of a remote object probes it — a HEAD, or the suffix
  /// read that also brings the footer — and is counted here as well as an open, before it can
  /// succeed. A local open is not a probe, and what a file system does is not counted.
  std::atomic<std::uint64_t> stat_attempts{0};
  /// Footer resolutions, from a cache or from the object.
  std::atomic<std::uint64_t> footers{0};
  /// Successful data decodes.
  std::atomic<std::uint64_t> decodes{0};
  /// Attempts to run the marker on the CPU, or to replay a statement that reads it there.
  std::atomic<std::uint64_t> cpu_attempts{0};
  /// Comparisons made by range-ownership lookups. Normalizing the ranges is not counted.
  std::atomic<std::uint64_t> ownership_comparisons{0};
  /// Every request for an I/O context of a file of the scans, local or remote, whether or not
  /// it got one. Binding makes none.
  std::atomic<std::uint64_t> factory_requests{0};
  /// Called once when a statement that reads this generation fails. What it throws is dropped.
  std::function<void(outcome const&)> on_failure;
  /// At each factory request, once it is decided: the endpoint of the backend it got, empty for
  /// the local backend and for a request that got none.
  std::function<void(std::string_view backend_endpoint)> on_factory_request;
  /// Before an open is issued, with the endpoint of the backend that was selected for the file;
  /// empty for the local backend and when none was selected. It may block: the thread that
  /// would issue the open waits in it.
  std::function<void(std::string_view location, std::string_view backend_endpoint)> before_open;
  /// The open has returned, or has failed as the open of a remote object. Not told when the open
  /// fails with an allocation failure, or fails for a local file. Nothing is in flight when it
  /// is told.
  std::function<void(std::string_view location)> after_open_issued;
  /// The opened object passed its size and validator checks.
  std::function<void(std::string_view location, std::uint64_t handle)> after_verified_open;
  /// Before the first read through a verified handle of a remote object whose validator is
  /// strong. The backend conditions every read of such an object on that validator and issues
  /// them out of the scan's sight, so this is told once per handle. It may block.
  std::function<void(std::string_view location, std::uint64_t handle)> before_conditional_read;
  /// Before a fresh handle is opened for a path that was opened already. It may block. A scan
  /// opens each data file once, so nothing in this build calls it.
  std::function<void(std::string_view location)> before_reopen;
};

struct declare_options {
  std::shared_ptr<scan_observer> observer;
  /// The stores of the scans' remote locations. Null: every `s3://` location is refused.
  std::shared_ptr<store_set const> stores;
  /// The caller's stop for the statements that read these scans. The default never stops.
  std::stop_token stop;
  /// For tests: the routes to treat as available.
  route_capabilities capabilities;
};

/// A declaration with its observer, as one bind took them. A statement holds it from its bind
/// on, also after its generation is retired.
struct bound_declaration {
  declared_entry entry;
  std::shared_ptr<scan_observer> observer;    ///< May be null.
  std::shared_ptr<route_table const> routes;  ///< Of every location of the declaration's batch.
  std::stop_token stop;
};

/// The cause a failing statement reports for the declared scans it reads: the first one noted.
/// Scan tasks note it where the typed cause is known; the statement's end reports it.
class statement_report {
 public:
  /// Keeps the cause when it is the first.
  void note(reason why, phase when) noexcept;
  /// A scan of the statement was lowered: a failure from now on arose in execution.
  void mark_lowered() noexcept { _lowered.store(true, std::memory_order_relaxed); }
  /// Has check_statement_stop() end the statement when @p stop is requested.
  void watch(std::stop_token stop);
  /// Whether a watched stop is requested.
  [[nodiscard]] bool stop_requested() const noexcept;
  /// The first cause; without one, an executor failure after lowering and an internal one before.
  [[nodiscard]] outcome result() const noexcept;

 private:
  std::atomic<std::uint32_t> _first{0};  // reason and phase; 0 = none
  std::atomic<bool> _lowered{false};
  mutable std::mutex _mutex;
  std::vector<std::stop_token> _stops;  // of the callers of the scans the statement lowered
};

/// What this engine build reads.
[[nodiscard]] lake_capabilities engine_capabilities() noexcept;

/**
 * @brief Admits the declared scans of one build as one generation, or none of them
 *
 * Checks, in this order: every id is at least 0 and every value is set; validate() of every
 * request against engine_capabilities(); validate_statement() over all of them; bind_routes()
 * over every data and delete location; no id is repeated, and every id is above every id
 * declared on this connection before. Opens and stats nothing.
 *
 * Ids only grow, so an id names one declaration for the life of its connection: a statement that
 * is created now and bound later — a prepared handle DuckDB binds when it runs — reads the
 * declaration its id named, or is refused once that is retired.
 *
 * @return The generation, for retire_scans().
 * @throws lake_scan_error in phase validation; nothing of the call is live afterwards and
 * earlier generations are unchanged.
 */
[[nodiscard]] std::uint64_t declare_scans(duckdb::ClientContext& context,
                                          std::span<declared_scan const> scans,
                                          lake_limits const& limits,
                                          declare_options const& options = {});

/// Removes a generation. Idempotent. A statement that has bound a scan keeps its request; the
/// ids of the generation are never declared again.
void retire_scans(duckdb::ClientContext& context, std::uint64_t generation) noexcept;

/// The live declaration of @p scan_id; nullopt stands for SQL NULL.
/// @throws lake_scan_error lake_scan_undeclared for NULL, a negative id or an id that is not live
[[nodiscard]] declared_entry find_declared_scan(duckdb::ClientContext& context,
                                                std::optional<std::int64_t> scan_id);

/// What the marker's bind takes: the live declaration of @p scan_id and its observer, read
/// together.
/// @throws lake_scan_error lake_scan_undeclared, through refuse_bind()
[[nodiscard]] std::shared_ptr<bound_declaration const> bind_declared_scan(
  duckdb::ClientContext& context, std::optional<std::int64_t> scan_id);

/// Refuses the marker's bind: gives the refusal to the report of on_bind_refusal(), then throws.
[[noreturn]] void refuse_bind(duckdb::ClientContext& context, reason why, char const* what);

/// The report of the statement @p context is running. A scan keeps it while it reads.
[[nodiscard]] std::shared_ptr<statement_report> statement_report_of(duckdb::ClientContext& context);

/// Has the marker's bind on this connection report a refusal — an id that is NULL, negative or
/// not live, or a statement that is being prepared — with its class, reason and phase before
/// the host's binder replaces the error. An empty function removes the report. What the report
/// throws is dropped.
void on_bind_refusal(duckdb::ClientContext& context, std::function<void(outcome const&)> report);

/// Notes @p why, in phase execution, as the cause of the running statement when it reads a
/// declared scan. For a cause that is known only where the statement's failure is handled.
void note_statement_cause(duckdb::ClientContext& context, reason why) noexcept;

/// Ends the running statement as cancelled when the caller of a declared scan it reads has
/// requested its stop. The engine calls it once, when it has returned from executing the
/// statement and before it returns a result or finalizes an export: a stop that is requested by
/// then is honoured, also for a scan that read nothing, and a later one is not. A statement that
/// reads no declared scan is not affected.
/// @throws lake_scan_error lake_cancelled in phase execution, after noting it
void check_statement_stop(duckdb::ClientContext& context);

/// Has the running statement report its failure to @p observer. Null is ignored, and so is a
/// call outside a statement: nothing would report.
void observe_statement(duckdb::ClientContext& context,
                       std::shared_ptr<scan_observer> const& observer);

/// The local path a routed location names: an absolute path as it is, or the decoded path of a
/// `file:` URI without an authority. Empty for every other location, and for a URI whose path
/// has a malformed escape, an escaped NUL or slash, a query or a fragment.
[[nodiscard]] std::string local_path_of(std::string const& location);

}  // namespace sirius::op::scan::lake
