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

#include "op/scan/lake/lake_scan_catalog.hpp"

#include "op/scan/lake/lake_position_deletes.hpp"
#include "op/scan/lake/lake_scan_validation.hpp"

#include <duckdb/common/error_data.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/client_context_state.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <limits>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::op::scan::lake {

namespace {

[[noreturn]] void refuse(reason why, char const* what)
{
  throw lake_scan_error(why, phase::validation, what);
}

using refusal_report = std::function<void(outcome const&)>;

/// The bind_refusal_capture that is a connection's, by value: its token (0: none), how many
/// queries of the host had begun on the connection when it was taken, and whether none was
/// running then.
struct live_capture {
  std::uint64_t token         = 0;
  std::uint64_t queries_begun = 0;
  bool idle                   = false;
};

/// The declarations of one connection and the report of its running statement.
class scan_catalog : public duckdb::ClientContextState {
 public:
  static constexpr char const* state_key = "sirius_lake_scan_catalog";

  std::mutex mutex;
  std::uint64_t next_generation = 1;
  std::unordered_map<std::int64_t, std::shared_ptr<bound_declaration const>> scans;
  // Ids only grow, so an id names one declaration for the life of the connection. A statement
  // that is created now and bound later cannot be given another declaration than its id named.
  std::int64_t highest_declared = -1;
  std::shared_ptr<refusal_report const> bind_refusal;
  // Of the running statement. A scan task may outlive its statement, so each has its own report.
  std::shared_ptr<statement_report> report;
  std::vector<std::shared_ptr<scan_observer>> watching;
  bool in_statement = false;
  // The bind_refusal_capture that lives on the connection; its token is 0 when none does.
  live_capture capture;
  // The queries of the host that have begun on the connection.
  std::uint64_t queries_begun = 0;

  void QueryBegin(duckdb::ClientContext&) override
  {
    try {
      std::lock_guard lock(mutex);
      ++queries_begun;
    } catch (...) {
    }
  }

  void StatementBegin(duckdb::ClientContext&) override
  {
    try {
      std::lock_guard lock(mutex);
      report.reset();
      watching.clear();
      in_statement = true;
    } catch (...) {
    }
  }

  // The statement's own end, not the query's: a query can run several statements, and its end
  // can carry the error of a commit.
  void StatementEnd(duckdb::ClientContext&, duckdb::optional_ptr<duckdb::ErrorData> error) override
  {
    try {
      std::shared_ptr<statement_report> ended;
      std::vector<std::shared_ptr<scan_observer>> observers;
      {
        std::lock_guard lock(mutex);
        ended.swap(report);
        observers.swap(watching);
        in_statement = false;
      }
      if (!error || !error->HasError()) return;
      auto const cause = ended ? ended->result() : statement_report{}.result();
      for (auto const& observer : observers) {
        try {
          if (observer->on_failure) observer->on_failure(cause);
        } catch (...) {
        }
      }
    } catch (...) {
    }
  }
};

duckdb::shared_ptr<scan_catalog> existing_catalog(duckdb::ClientContext& context)
{
  return context.registered_state->Get<scan_catalog>(scan_catalog::state_key);
}

/// Whether @p location begins with @p scheme. A scheme's case does not matter.
bool has_scheme(std::string const& location, std::string_view scheme) noexcept
{
  if (location.size() < scheme.size()) return false;
  for (std::size_t i = 0; i < scheme.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(location[i])) !=
        static_cast<unsigned char>(scheme[i]))
      return false;
  }
  return true;
}

int hex_value(char digit) noexcept
{
  if (digit >= '0' && digit <= '9') return digit - '0';
  if (digit >= 'a' && digit <= 'f') return digit - 'a' + 10;
  if (digit >= 'A' && digit <= 'F') return digit - 'A' + 10;
  return -1;
}

/// The file path a URI's path component names, escapes decoded; empty when it names none.
std::string decoded_uri_path(std::string_view path)
{
  std::string decoded;
  decoded.reserve(path.size());
  for (std::size_t i = 0; i < path.size(); ++i) {
    auto const c = path[i];
    if (c == '?' || c == '#') return {};
    if (c != '%') {
      decoded.push_back(c);
      continue;
    }
    if (path.size() - i < 3) return {};
    auto const high = hex_value(path[i + 1]);
    auto const low  = hex_value(path[i + 2]);
    if (high < 0 || low < 0) return {};
    auto const byte = static_cast<char>(high * 16 + low);
    // Neither can be part of a file name, so the URI names no file.
    if (byte == '\0' || byte == '/') return {};
    decoded.push_back(byte);
    i += 2;
  }
  return decoded;
}

}  // namespace

void statement_report::note(reason why, phase when) noexcept
{
  std::uint32_t none = 0;
  _first.compare_exchange_strong(
    none, (static_cast<std::uint32_t>(why) << 8) | static_cast<std::uint32_t>(when));
}

void statement_report::watch(std::stop_token stop)
{
  if (!stop.stop_possible()) return;
  std::lock_guard lock(_mutex);
  if (std::find(_stops.begin(), _stops.end(), stop) == _stops.end())
    _stops.push_back(std::move(stop));
}

bool statement_report::stop_requested() const noexcept
{
  std::lock_guard lock(_mutex);
  return std::any_of(
    _stops.begin(), _stops.end(), [](auto const& stop) { return stop.stop_requested(); });
}

outcome statement_report::result() const noexcept
{
  auto const first = _first.load();
  if (first != 0) {
    auto const why = static_cast<reason>(first >> 8);
    return {class_of(why), why, static_cast<phase>(first & 0xff), {}};
  }
  if (_lowered.load(std::memory_order_relaxed))
    return {outcome_class::failed, reason::lake_executor, phase::execution, {}};
  return {outcome_class::failed, reason::lake_internal, phase::validation, {}};
}

lake_capabilities engine_capabilities() noexcept
{
  lake_capabilities serves;
  serves.iceberg                 = true;
  serves.position_deletes        = true;
  serves.ranged_position_deletes = true;
  return serves;
}

std::string local_path_of(std::string const& location)
{
  // A path is taken as it is: only in a URI does `%20` stand for a space.
  if (!location.empty() && location.front() == '/') return location;
  if (!has_scheme(location, "file:")) return {};
  std::string_view rest(location);
  rest.remove_prefix(5);
  // An empty authority, `file:///a`, or none, `file:/a`. A host names another machine's file.
  if (rest.starts_with("///")) {
    rest.remove_prefix(2);
  } else if (!rest.starts_with("/") || rest.starts_with("//")) {
    return {};
  }
  return decoded_uri_path(rest);
}

namespace {

// The Iceberg request grammar admits more types than this reader supports.
bool executes(sirius::logical_type const& type) noexcept
{
  switch (type.id()) {
    case sirius::type_id::BOOLEAN:
    case sirius::type_id::INTEGER:
    case sirius::type_id::BIGINT:
    case sirius::type_id::FLOAT:
    case sirius::type_id::DOUBLE:
    case sirius::type_id::VARCHAR: return true;
    default: return false;
  }
}

void check_execution(request const& request)
{
  if (request.header().profile != profile::iceberg) return;
  for (auto const& column : request.columns())
    if (!executes(column.type))
      refuse(reason::lake_column_type, "the iceberg profile does not execute this column type");
}

/// What declaring a generation leaves with its caller.
struct declared_generation {
  duckdb::shared_ptr<scan_catalog> catalog;
  std::uint64_t generation = 0;
  std::vector<std::shared_ptr<bound_declaration const>> declarations;
};

declared_generation declare(duckdb::ClientContext& context,
                            std::span<declared_scan const> scans,
                            lake_limits const& limits,
                            declare_options const& options)
{
  std::vector<request const*> requests;
  requests.reserve(scans.size());
  for (auto const& scan : scans) {
    if (scan.scan_id < 0 || !scan.value)
      refuse(reason::lake_invalid_field, "a scan id below 0 or a declaration without a request");
    requests.push_back(scan.value.get());
  }
  auto const serves = engine_capabilities();
  for (auto const* request : requests) {
    validate(*request, limits, serves);
    check_execution(*request);
    if (!options.visibility && !request->delete_files().empty())
      refuse(reason::lake_position_deletes,
             "a listed position delete needs the preparation of a build");
  }
  validate_statement(requests, limits);
  auto routes = bind_routes(requests, options.stores, options.capabilities, options.observer.get());
  // Visibility is keyed by the read path, not the spelling in the declaration.
  for (auto const* request : requests) {
    if (request->delete_files().empty()) continue;
    std::unordered_set<std::string> paths;
    for (auto const& file : request->files())
      if (!paths.insert(read_path_of(*routes, file.location)).second)
        refuse(reason::lake_duplicate_file,
               "two files of a scan that lists a delete are read by one path");
  }

  declared_generation made;
  made.catalog = context.registered_state->GetOrCreate<scan_catalog>(scan_catalog::state_key);
  // The declarations are built before installation; a failed insertion erases the installed
  // prefix.
  made.declarations.reserve(scans.size());
  auto& catalog = *made.catalog;
  std::lock_guard lock(catalog.mutex);
  std::unordered_set<std::int64_t> ids;
  auto highest = catalog.highest_declared;
  for (auto const& scan : scans) {
    if (scan.scan_id <= catalog.highest_declared || !ids.insert(scan.scan_id).second)
      refuse(reason::lake_duplicate_scan,
             "a scan id is repeated, or not above every id declared on this connection");
    highest = std::max(highest, scan.scan_id);
  }
  made.generation = catalog.next_generation;
  for (auto const& scan : scans) {
    made.declarations.push_back(std::make_shared<bound_declaration const>(
      bound_declaration{{made.generation, scan.scan_id, scan.value},
                        options.observer,
                        routes,
                        options.stop,
                        options.visibility}));
  }
  std::size_t installed = 0;
  try {
    for (auto const& declaration : made.declarations) {
      catalog.scans.emplace(declaration->entry.scan_id, declaration);
      ++installed;
    }
  } catch (...) {
    for (std::size_t i = 0; i < installed; ++i)
      catalog.scans.erase(made.declarations[i]->entry.scan_id);
    throw;
  }
  catalog.highest_declared = highest;
  ++catalog.next_generation;
  return made;
}

}  // namespace

std::uint64_t declare_scans(duckdb::ClientContext& context,
                            std::span<declared_scan const> scans,
                            lake_limits const& limits,
                            declare_options const& options)
{
  return declare(context, scans, limits, options).generation;
}

struct scan_generation::state {
  declared_generation made;
  bool detached = false;
};

scan_generation::scan_generation() noexcept                  = default;
scan_generation::scan_generation(scan_generation&&) noexcept = default;

scan_generation& scan_generation::operator=(scan_generation&& other) noexcept
{
  if (this != &other) {
    detach();
    _state = std::move(other._state);
  }
  return *this;
}

scan_generation::~scan_generation() { detach(); }

std::uint64_t scan_generation::id() const noexcept { return _state ? _state->made.generation : 0; }

void scan_generation::detach() noexcept
{
  if (!_state || _state->detached || !_state->made.catalog) return;
  auto& catalog = *_state->made.catalog;
  std::lock_guard lock(catalog.mutex);
  // Each entry is found and erased where it is: nothing is looked up by a key that has to be
  // built, and the declaration an entry held is kept alive by this object.
  for (auto const& declaration : _state->made.declarations) {
    auto const found = catalog.scans.find(declaration->entry.scan_id);
    if (found != catalog.scans.end() && found->second == declaration) catalog.scans.erase(found);
  }
  _state->detached = true;
}

scan_generation declare_scan_generation(duckdb::ClientContext& context,
                                        std::span<declared_scan const> scans,
                                        lake_limits const& limits,
                                        declare_options const& options)
{
  // Made before the generation is declared: nothing is declared that cannot be held. A
  // declaration that is refused leaves nothing to hold.
  auto state  = std::make_unique<scan_generation::state>();
  state->made = declare(context, scans, limits, options);
  scan_generation held;
  held._state = std::move(state);
  return held;
}

std::int64_t next_scan_id(duckdb::ClientContext& context)
{
  auto catalog = context.registered_state->GetOrCreate<scan_catalog>(scan_catalog::state_key);
  std::lock_guard lock(catalog->mutex);
  if (catalog->highest_declared == std::numeric_limits<std::int64_t>::max()) {
    throw lake_scan_error(
      reason::lake_duplicate_scan, phase::validation, "every scan id of the connection is used");
  }
  return catalog->highest_declared + 1;
}

void retire_scans(duckdb::ClientContext& context, std::uint64_t generation) noexcept
{
  try {
    auto catalog = existing_catalog(context);
    if (!catalog) return;
    std::lock_guard lock(catalog->mutex);
    std::erase_if(catalog->scans,
                  [&](auto const& scan) { return scan.second->entry.generation == generation; });
  } catch (...) {
  }
}

declared_entry find_declared_scan(duckdb::ClientContext& context,
                                  std::optional<std::int64_t> scan_id)
{
  if (scan_id && *scan_id >= 0) {
    if (auto catalog = existing_catalog(context)) {
      std::lock_guard lock(catalog->mutex);
      auto const found = catalog->scans.find(*scan_id);
      if (found != catalog->scans.end()) return found->second->entry;
    }
  }
  refuse(reason::lake_scan_undeclared, "no declared scan has this id");
}

std::shared_ptr<bound_declaration const> bind_declared_scan(duckdb::ClientContext& context,
                                                            std::optional<std::int64_t> scan_id)
{
  if (scan_id && *scan_id >= 0) {
    if (auto catalog = existing_catalog(context)) {
      std::lock_guard lock(catalog->mutex);
      auto const found = catalog->scans.find(*scan_id);
      if (found != catalog->scans.end()) return found->second;
    }
  }
  refuse_bind(context, reason::lake_scan_undeclared, "no declared scan has this id");
}

namespace {

std::atomic<std::uint64_t> next_capture_token{1};

/// A refusal of the marker's bind as a lake_scan_error, with the token of the capture that was
/// the connection's when it was raised; 0 when none was.
class captured_refusal final : public lake_scan_error {
 public:
  captured_refusal(lake::reason why, char const* what, std::uint64_t capture) noexcept
    : lake_scan_error(why, lake::phase::validation, what), capture(capture)
  {
  }

  std::uint64_t capture;
};

/// Whether a query of the host is running on the connection. The host numbers a query before
/// it tells any participant that the query began, and takes the number back when the query
/// ends; without a transaction there is no query.
bool query_running(duckdb::ClientContext& context) noexcept
{
  try {
    return context.transaction.HasActiveTransaction() &&
           context.transaction.GetActiveQuery() != duckdb::MAXIMUM_QUERY_ID;
  } catch (...) {
    return true;
  }
}

}  // namespace

void refuse_bind(duckdb::ClientContext& context, reason why, char const* what)
{
  std::shared_ptr<refusal_report const> report;
  live_capture capture;
  std::uint64_t queries_begun = 0;
  auto const catalog          = existing_catalog(context);
  if (catalog) {
    std::lock_guard lock(catalog->mutex);
    report        = catalog->bind_refusal;
    capture       = catalog->capture;
    queries_begun = catalog->queries_begun;
  }
  captured_refusal const refusal(why, what, capture.token);
  if (report) {
    try {
      (*report)({refusal.cls(), refusal.reason(), refusal.phase(), {}});
    } catch (...) {
    }
    // The report is the host's code: it may have run a query on the connection or ended the
    // capture. What it left is what counts. The catalog is the one read above: nothing is looked
    // up and nothing is allocated here.
    std::lock_guard lock(catalog->mutex);
    if (catalog->capture.token != capture.token) capture = live_capture{};
    queries_begun = catalog->queries_begun;
  }
  // Under a capture the refusal goes to the capture's owner as a signal that no handler of the
  // host takes: the host's binder would replace a std::exception by an error of its own, which
  // takes memory and keeps only a text. That is right only where the host has nothing of its
  // own to undo for the failure: the transaction is the caller's, and no query of the host is
  // running. The host's number covers a query from before its first callback until it ends;
  // the callbacks of its end come after that, so a capture also stops signalling for good once
  // a query has begun under it, and never signals when it was taken during one. Nothing is
  // allocated between here and the owner's handler.
  if (capture.token != 0 && capture.idle && capture.queries_begun == queries_begun &&
      !context.transaction.IsAutoCommit() && context.transaction.HasActiveTransaction() &&
      !query_running(context)) {
    throw bind_refusal_signal{refusal.reason(), refusal.phase()};
  }
  throw refusal;
}

std::shared_ptr<statement_report> statement_report_of(duckdb::ClientContext& context)
{
  auto catalog = context.registered_state->GetOrCreate<scan_catalog>(scan_catalog::state_key);
  std::lock_guard lock(catalog->mutex);
  if (!catalog->report) catalog->report = std::make_shared<statement_report>();
  return catalog->report;
}

std::shared_ptr<statement_report> begin_statement_report(duckdb::ClientContext& context)
{
  auto fresh   = std::make_shared<statement_report>();
  auto catalog = context.registered_state->GetOrCreate<scan_catalog>(scan_catalog::state_key);
  std::lock_guard lock(catalog->mutex);
  catalog->report = fresh;
  return fresh;
}

void on_bind_refusal(duckdb::ClientContext& context, std::function<void(outcome const&)> report)
{
  // Kept as one object, so that a report with state sees every refusal.
  auto installed = report ? std::make_shared<refusal_report const>(std::move(report)) : nullptr;
  auto catalog   = context.registered_state->GetOrCreate<scan_catalog>(scan_catalog::state_key);
  std::lock_guard lock(catalog->mutex);
  catalog->bind_refusal = std::move(installed);
}

void note_statement_cause(duckdb::ClientContext& context, reason why) noexcept
{
  try {
    auto catalog = existing_catalog(context);
    if (!catalog) return;
    std::lock_guard lock(catalog->mutex);
    if (catalog->report) catalog->report->note(why, phase::execution);
  } catch (...) {
  }
}

void check_statement_stop(duckdb::ClientContext& context)
{
  auto catalog = existing_catalog(context);
  if (!catalog) return;
  std::shared_ptr<statement_report> report;
  {
    std::lock_guard lock(catalog->mutex);
    report = catalog->report;
  }
  if (!report || !report->stop_requested()) return;
  report->note(reason::lake_cancelled, phase::execution);
  throw lake_scan_error(reason::lake_cancelled, phase::execution, "the caller stopped the scan");
}

struct bind_refusal_capture::state {
  duckdb::shared_ptr<scan_catalog> catalog;
  live_capture held;
  // The capture whose place this one took, to put back.
  live_capture outer;
};

bind_refusal_capture::bind_refusal_capture(duckdb::ClientContext& context)
  : _state(std::make_unique<state>())
{
  _state->catalog    = context.registered_state->GetOrCreate<scan_catalog>(scan_catalog::state_key);
  _state->held.token = next_capture_token.fetch_add(1, std::memory_order_relaxed);
  _state->held.idle  = !query_running(context);
  std::lock_guard lock(_state->catalog->mutex);
  _state->held.queries_begun = _state->catalog->queries_begun;
  _state->outer              = _state->catalog->capture;
  _state->catalog->capture   = _state->held;
}

bind_refusal_capture::~bind_refusal_capture()
{
  // Through the catalog this capture took when it began: nothing is looked up, nothing is
  // allocated, and the connection is left as the capture found it.
  std::lock_guard lock(_state->catalog->mutex);
  if (_state->catalog->capture.token == _state->held.token) {
    _state->catalog->capture = _state->outer;
  }
}

std::optional<bind_refusal_capture::refusal> bind_refusal_capture::refusal_of(
  std::exception const& failure) const noexcept
{
  auto const* raised = dynamic_cast<captured_refusal const*>(&failure);
  if (!raised || raised->capture != _state->held.token) return std::nullopt;
  return refusal{raised->reason(), raised->phase()};
}

void observe_statement(duckdb::ClientContext& context,
                       std::shared_ptr<scan_observer> const& observer)
{
  if (!observer) return;
  auto catalog = context.registered_state->GetOrCreate<scan_catalog>(scan_catalog::state_key);
  std::lock_guard lock(catalog->mutex);
  if (!catalog->in_statement) return;
  if (std::find(catalog->watching.begin(), catalog->watching.end(), observer) ==
      catalog->watching.end())
    catalog->watching.push_back(observer);
}

}  // namespace sirius::op::scan::lake
