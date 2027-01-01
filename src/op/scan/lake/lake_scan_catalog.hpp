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
  /// Includes failed opens.
  std::atomic<std::uint64_t> open_attempts{0};
  /// One per remote open, not per HTTP request. Local opens issue no probe.
  std::atomic<std::uint64_t> stat_attempts{0};
  /// Cached or freshly parsed footers accepted for the opened object.
  std::atomic<std::uint64_t> footers{0};
  std::atomic<std::uint64_t> decodes{0};
  /// Calls to the marker's rejecting DuckDB body.
  std::atomic<std::uint64_t> cpu_attempts{0};
  /// Comparisons made by range-ownership lookups. Normalizing the ranges is not counted.
  std::atomic<std::uint64_t> ownership_comparisons{0};
  /// Counts decisions, including hits and failures. An empty endpoint means local or failed.
  std::atomic<std::uint64_t> factory_requests{0};
  /// Called once when a statement that reads this generation fails. What it throws is dropped.
  std::function<void(outcome const&)> on_failure;
  std::function<void(std::string_view backend_endpoint)> on_factory_request;
  /// May block the opening thread. Reports the actual selection, not the declared endpoint.
  std::function<void(std::string_view location, std::string_view backend_endpoint)> before_open;
  /// Once after an issued remote open returns or throws, including allocation failures.
  /// Also called on local success. Not a verification or a network receipt.
  std::function<void(std::string_view location)> after_open_issued;
  std::function<void(std::string_view location, std::uint64_t handle)> after_verified_open;
  /// Once before reading a verified remote handle with a strong validator, not once per GET.
  std::function<void(std::string_view location, std::uint64_t handle)> before_conditional_read;
  /// Reserved for a reopen of the same binding. Duplicating the datasource shares its handle.
  std::function<void(std::string_view location)> before_reopen;
};

struct declare_options {
  std::shared_ptr<scan_observer> observer;
  std::shared_ptr<store_set const> stores;
  std::stop_token stop;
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
  void note(reason why, phase when) noexcept;
  void mark_lowered() noexcept { _lowered.store(true, std::memory_order_relaxed); }
  void watch(std::stop_token stop);
  [[nodiscard]] bool stop_requested() const noexcept;
  /// The first cause; without one, an executor failure after lowering and an internal one before.
  [[nodiscard]] outcome result() const noexcept;

 private:
  std::atomic<std::uint32_t> _first{0};  // reason and phase; 0 = none
  std::atomic<bool> _lowered{false};
  mutable std::mutex _mutex;
  std::vector<std::stop_token> _stops;
};

[[nodiscard]] lake_capabilities engine_capabilities() noexcept;

/**
 * @brief Installs a batch as one generation or leaves the catalog unchanged.
 *
 * Checks requests and batch limits without opening files. Routes bind to an immutable copy
 * of each request. IDs may be unordered within a batch, distinct and above the connection's prior
 * maximum. A handle bound after retirement must not resolve an old ID to a different request.
 *
 * @return The generation, for retire_scans().
 * @throws lake_scan_error on a validation refusal.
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

/// Report a refusal before the host binder replaces the error. An empty callback removes
/// the handler. A throwing handler cannot replace the refusal.
void on_bind_refusal(duckdb::ClientContext& context, std::function<void(outcome const&)> report);

/// Notes @p why, in phase execution, as the cause of the running statement when it reads a
/// declared scan. For a cause that is known only where the statement's failure is handled.
void note_statement_cause(duckdb::ClientContext& context, reason why) noexcept;

/// Final caller-stop check after execution, before returning results or finalizing COPY.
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
