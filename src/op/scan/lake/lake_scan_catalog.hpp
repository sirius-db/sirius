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
#include <exception>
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

class position_visibility;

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
  /// Where the scans of this batch find the visibility of their files once the build's
  /// position deletes are prepared. Null for a batch that lists no delete.
  std::shared_ptr<position_visibility const> visibility;
};

/// A declaration with its observer, as one bind took them. A statement holds it from its bind
/// on, also after its generation is retired.
struct bound_declaration {
  declared_entry entry;
  std::shared_ptr<scan_observer> observer;    ///< May be null.
  std::shared_ptr<route_table const> routes;  ///< Of every location of the declaration's batch.
  std::stop_token stop;
  std::shared_ptr<position_visibility const> visibility;  ///< May be null.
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
  /// Whether a cause was noted.
  [[nodiscard]] bool has_cause() const noexcept
  {
    return _first.load(std::memory_order_relaxed) != 0;
  }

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

/// The lowest id declare_scans() accepts on this connection now: one above every id declared on
/// it before. For a caller that assigns the ids of its scans itself, as a Fragment's build does.
/// @throws lake_scan_error lake_duplicate_scan in phase validation when no id is left
[[nodiscard]] std::int64_t next_scan_id(duckdb::ClientContext& context);

/// Removes a generation. Idempotent. A statement that has bound a scan keeps its request; the
/// ids of the generation are never declared again.
void retire_scans(duckdb::ClientContext& context, std::uint64_t generation) noexcept;

/// One generation, held by the caller that declared it, with what is needed to take it off its
/// connection again: the connection's catalog and a reference to each of its declarations, both
/// taken when it was declared. For a caller that removes a generation while it holds a lock.
class scan_generation {
 public:
  scan_generation() noexcept;
  ~scan_generation();
  scan_generation(scan_generation&&) noexcept;
  scan_generation& operator=(scan_generation&&) noexcept;

  /// The generation; 0 when this holds none.
  [[nodiscard]] std::uint64_t id() const noexcept;

  /// Takes the generation off its connection: no declaration of it is found afterwards.
  /// Idempotent. It looks nothing up and allocates nothing, so it does not fail where memory is
  /// short. The declarations stay alive until this object is destroyed: a caller detaches while
  /// it holds a lock and lets go of them after it released the lock.
  void detach() noexcept;

 private:
  struct state;
  std::unique_ptr<state> _state;
  friend scan_generation declare_scan_generation(duckdb::ClientContext&,
                                                 std::span<declared_scan const>,
                                                 lake_limits const&,
                                                 declare_options const&);
};

/// As declare_scans(), and returns the generation as a scan_generation.
[[nodiscard]] scan_generation declare_scan_generation(duckdb::ClientContext& context,
                                                      std::span<declared_scan const> scans,
                                                      lake_limits const& limits,
                                                      declare_options const& options = {});

/// The live declaration of @p scan_id; nullopt stands for SQL NULL.
/// @throws lake_scan_error lake_scan_undeclared for NULL, a negative id or an id that is not live
[[nodiscard]] declared_entry find_declared_scan(duckdb::ClientContext& context,
                                                std::optional<std::int64_t> scan_id);

/// What the marker's bind takes: the live declaration of @p scan_id and its observer, read
/// together.
/// @throws as refuse_bind() does, with lake_scan_undeclared
[[nodiscard]] std::shared_ptr<bound_declaration const> bind_declared_scan(
  duckdb::ClientContext& context, std::optional<std::int64_t> scan_id);

/// A refusal of the marker's bind on its way to the owner of a bind_refusal_capture. It is not
/// a std::exception, on purpose: the host's binder replaces every std::exception that leaves
/// the marker's bind by an error of its own, which takes memory and keeps only a text. No
/// handler of the host takes this one, so it arrives as it was raised.
struct bind_refusal_signal {
  lake::reason reason;
  lake::phase phase;
};

/// Refuses the marker's bind: gives the refusal to the report of on_bind_refusal(), then throws.
/// @throws bind_refusal_signal where a bind_refusal_capture lives on the connection that was
///         taken while no query of the host was running, none has begun on the connection
///         since, and the transaction is the caller's
/// @throws lake_scan_error everywhere else
[[noreturn]] void refuse_bind(duckdb::ClientContext& context, reason why, char const* what);

/// The report of the statement @p context is running. A scan keeps it while it reads.
[[nodiscard]] std::shared_ptr<statement_report> statement_report_of(duckdb::ClientContext& context);

/// Starts the report of the scans this connection lowers next and returns it. For a caller that
/// lowers scans outside a statement, as a Fragment's build does: its scans note their causes in
/// the returned report, which the caller keeps. A statement that begins later has its own.
[[nodiscard]] std::shared_ptr<statement_report> begin_statement_report(
  duckdb::ClientContext& context);

/// Has the marker's bind on this connection report a refusal — an id that is NULL, negative or
/// not live, or a statement that is being prepared — with its class, reason and phase before
/// the host's binder replaces the error. An empty function removes the report. What the report
/// throws is dropped.
void on_bind_refusal(duckdb::ClientContext& context, std::function<void(outcome const&)> report);

/// For a caller that binds a plan through the host outside a statement, as a Fragment's build
/// does. While one lives on a connection, a refusal of the marker's bind reaches that caller as
/// a bind_refusal_signal (see refuse_bind()) instead of as the text of an error of the host's.
/// The caller catches the signal around what it binds and serializes the connection while the
/// capture lives. A query of the host that begins under a capture ends that for the rest of the
/// capture's life: from then on, and inside that query, the marker's bind throws a
/// lake_scan_error as it does without a capture, so that the host's own handling of the query
/// sees an error it knows. on_bind_refusal() is told as before. Captures nest; the innermost is
/// the connection's.
///
/// A capture is for the code that holds the connection, taken between calls of the host. One
/// that is taken inside a callback of a host call is not supported: the host has no state that
/// tells the last callbacks of a query from the time after it.
class bind_refusal_capture {
 public:
  explicit bind_refusal_capture(duckdb::ClientContext& context);
  ~bind_refusal_capture();
  bind_refusal_capture(bind_refusal_capture const&)            = delete;
  bind_refusal_capture& operator=(bind_refusal_capture const&) = delete;

  /// A refusal of the marker's bind. Its class follows from its reason.
  struct refusal {
    lake::reason reason;
    lake::phase phase;
  };
  /// The refusal @p failure is: one that the marker's bind raised as a lake_scan_error while
  /// this capture was the connection's. nullopt for every other failure. Only the type of
  /// @p failure is looked at: nothing is built, and nothing is thrown.
  [[nodiscard]] std::optional<refusal> refusal_of(std::exception const& failure) const noexcept;

 private:
  struct state;
  std::unique_ptr<state> _state;
};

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
