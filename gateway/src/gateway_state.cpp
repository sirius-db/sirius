#include "gateway_state.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/parsed_data/create_info.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/statement/attach_statement.hpp"
#include "duckdb/parser/statement/create_statement.hpp"
#include "duckdb/parser/statement/explain_statement.hpp"
#include "duckdb/parser/statement/set_statement.hpp"
#include "statement_facts.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <random>
#include <regex>
#include <set>
#include <string_view>
#include <thread>

namespace sirius_gateway {

using duckdb::ClientContext;
using duckdb::Connection;
using duckdb::InvalidInputException;
using duckdb::IOException;
using duckdb::KeywordHelper;
using std::chrono::steady_clock;
using namespace std::chrono_literals;

namespace {

std::string random_token()
{
  std::random_device device;
  std::string token;
  for (int i = 0; i < 4; ++i) {
    token += duckdb::StringUtil::Format("%08x", static_cast<uint32_t>(device()));
  }
  return token;
}

std::string setting(ClientContext& context, char const* name, std::string fallback)
{
  duckdb::Value value;
  if (context.TryGetCurrentSetting(name, value) && !value.IsNull()) { return value.ToString(); }
  return fallback;
}

/// Words in setting and option names that hold credentials.
constexpr std::array<char const*, 7> credential_words{
  "secret", "token", "password", "key_id", "access_key", "connection_string", "credential"};

/// Whether a fresh worker must see the effect of @p stmt again: everything but a read. A SELECT
/// is no read when one of its CTEs is DML or a COPY, and neither is an EXPLAIN ANALYZE of a
/// statement that changes state, which runs it.
bool changes_state(duckdb::SQLStatement& stmt)
{
  switch (stmt.type) {
    case duckdb::StatementType::SELECT_STATEMENT: try { return facts_of(stmt).writes;
      } catch (duckdb::NotImplementedException&) {
        return true;  // a tree that cannot be walked may hold a write
      }
    case duckdb::StatementType::EXPLAIN_STATEMENT: {
      auto& explain = stmt.Cast<duckdb::ExplainStatement>();
      return explain.explain_type == duckdb::ExplainType::EXPLAIN_ANALYZE &&
             changes_state(*explain.stmt);
    }
    case duckdb::StatementType::TRANSACTION_STATEMENT: return false;
    default: return true;
  }
}

bool changes_state(std::string const& sql)
{
  duckdb::Parser parser{duckdb::ParserOptions::Builtin()};
  try {
    parser.ParseQuery(sql);
  } catch (std::exception&) {
    return false;
  }
  return std::any_of(parser.statements.begin(), parser.statements.end(), [](auto const& stmt) {
    return changes_state(*stmt);
  });
}

bool holds_credentials(duckdb::Parser const& parser)
{
  auto const secret_like = [](std::string name) {
    name = duckdb::StringUtil::Lower(name);
    return std::any_of(std::begin(credential_words), std::end(credential_words), [&](auto word) {
      return name.find(word) != std::string::npos;
    });
  };
  return std::any_of(parser.statements.begin(), parser.statements.end(), [&](auto const& parsed) {
    // An EXPLAIN ANALYZE runs its inner statement, and is logged for it.
    auto const* stmt = parsed.get();
    while (stmt->type == duckdb::StatementType::EXPLAIN_STATEMENT) {
      stmt = stmt->template Cast<duckdb::ExplainStatement>().stmt.get();
    }
    switch (stmt->type) {
      case duckdb::StatementType::CREATE_STATEMENT:
        return stmt->template Cast<duckdb::CreateStatement>().info->type ==
               duckdb::CatalogType::SECRET_ENTRY;
      case duckdb::StatementType::SET_STATEMENT:
        return secret_like(stmt->template Cast<duckdb::SetStatement>().name.GetIdentifierName());
      case duckdb::StatementType::ATTACH_STATEMENT: {
        // The parser keeps a constant option, such as TOKEN 'x', in options, and any other
        // expression in parsed_options.
        auto const& info  = *stmt->template Cast<duckdb::AttachStatement>().info;
        auto const secret = [&](auto const& option) { return secret_like(option.first); };
        return std::any_of(info.options.begin(), info.options.end(), secret) ||
               std::any_of(info.parsed_options.begin(), info.parsed_options.end(), secret);
      }
      default: return false;
    }
  });
}

/// Reject multiple statements. Return whether the SQL can appear in telemetry and the DDL log.
/// Workers report parse errors, so hide any text the gateway cannot inspect.
bool validate_statement(std::string const& sql)
{
  duckdb::Parser parser{duckdb::ParserOptions::Builtin()};
  try {
    parser.ParseQuery(sql);
  } catch (std::exception&) {
    return false;
  }

  // Workers commit each statement separately. A partial commit could split the cluster.
  if (auto const count = parser.statements.size(); count > 1) {
    throw InvalidInputException(
      "sirius_gateway_run takes one statement, and this text holds %d: call it once for each",
      count);
  }
  return !parser.statements.empty() && !holds_credentials(parser);
}

/// Creates @p dir for this user alone, or takes one that is there when this user owns it: its
/// files hold the workers' tokens and the SQL they replay, and whoever owns the directory can
/// replace them.
void create_private(std::filesystem::path const& dir)
{
  if (std::filesystem::create_directories(dir)) {
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
    return;
  }
  // The name too, not only what it leads to: a link of another user can lead elsewhere later.
  struct stat found{};
  struct stat name{};
  if (stat(dir.c_str(), &found) != 0 || lstat(dir.c_str(), &name) != 0 ||
      found.st_uid != geteuid() || name.st_uid != geteuid()) {
    throw IOException("%s belongs to another user: the gateway's directories must be its own",
                      dir.string());
  }
}

/// The DDL log file: `<sirius_gateway_state_dir>/ddl.sql`, or empty when that is not set.
/// Each entry follows a line "-- entry <bytes>", so multi-line statements read back exactly, and
/// ends with ";".
std::filesystem::path ddl_file(ClientContext& context)
{
  auto const dir = setting(context, "sirius_gateway_state_dir", "");
  return dir.empty() ? std::filesystem::path{} : std::filesystem::path{dir} / "ddl.sql";
}

constexpr std::string_view entry_mark     = "-- entry ";
constexpr std::string_view REDACTED_LABEL = "[redacted]";

/// Replaces @p file with @p log, less the entries that carry credentials: written to a new
/// file, mode 600, then renamed, so a crash leaves the old log or the new one.
void save_ddl_log(std::filesystem::path const& file, std::vector<log_entry> const& log)
{
  std::string text =
    "-- The sirius_gateway DDL log, replayed on every start of the workers. Statements with "
    "credentials are not saved.\n";
  for (auto const& entry : log) {
    if (entry.secret) { continue; }
    text += std::string{entry_mark} + std::to_string(entry.sql.size()) + "\n" + entry.sql + ";\n";
  }
  create_private(file.parent_path());
  auto const temp = file.string() + ".tmp";
  int const fd    = open(temp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0) { throw IOException("cannot write %s: %s", temp, std::strerror(errno)); }
  bool written = fchmod(fd, 0600) == 0;
  for (std::size_t at = 0; written && at < text.size();) {
    auto const n = write(fd, text.data() + at, text.size() - at);
    written      = n > 0;
    at += written ? static_cast<std::size_t>(n) : 0;
  }
  written = fsync(fd) == 0 && written;
  close(fd);
  if (!written || rename(temp.c_str(), file.c_str()) != 0) {
    auto const error = errno;
    unlink(temp.c_str());
    throw IOException("cannot write %s: %s", file.string(), std::strerror(error));
  }
}

std::vector<log_entry> load_ddl_log(std::filesystem::path const& file)
{
  std::ifstream in(file, std::ios::binary);
  if (!in) { throw IOException("cannot read %s: %s", file.string(), std::strerror(errno)); }
  std::string const text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  if (in.bad()) { throw IOException("cannot read %s", file.string()); }
  std::vector<log_entry> log;
  for (std::size_t at = 0; at < text.size();) {
    auto const end = std::min(text.find('\n', at), text.size());
    std::string_view const line{text.data() + at, end - at};
    at = end + 1;
    if (line.substr(0, entry_mark.size()) != entry_mark) { continue; }
    std::size_t bytes = 0;
    try {
      bytes = std::stoull(std::string{line.substr(entry_mark.size())});
    } catch (std::exception&) {
      throw IOException("%s: bad entry line \"%s\"", file.string(), std::string{line});
    }
    if (at + bytes + 2 > text.size() || text.compare(at + bytes, 2, ";\n") != 0) {
      throw IOException("%s: entry %d is cut short", file.string(), log.size() + 1);
    }
    log.push_back({text.substr(at, bytes), false});
    at += bytes + 2;
  }
  return log;
}

/// Saves @p log to @p file, if set. Its statements already ran on every worker, so a failure to
/// save is reported, not thrown: returns the error, also written to the gateway's stderr.
std::string try_save_ddl_log(std::filesystem::path const& file, std::vector<log_entry> const& log)
{
  if (file.empty()) { return {}; }
  try {
    save_ddl_log(file, log);
    return {};
  } catch (std::exception& e) {
    auto const error = "cannot save the DDL log: " + duckdb::ErrorData(e).RawMessage();
    std::fprintf(stderr, "sirius_gateway: %s\n", error.c_str());
    return error;
  }
}

/// Whether @p sql only reads the catalog: SELECTs that write nothing and whose every source, at
/// any depth, is a `duckdb_*()`, `pragma_*()` or `sirius_worker_info()` table function or one of
/// the statement's CTEs. Quack sends such reads on every client's ATTACH. @p touches is set when
/// one of those functions is read, which `SELECT 1` does not.
bool reads_only_catalog(std::string const& sql, bool* touches = nullptr)
{
  duckdb::Parser parser{duckdb::ParserOptions::Builtin()};
  try {
    parser.ParseQuery(sql);
  } catch (std::exception&) {
    return false;
  }
  if (parser.statements.empty()) { return false; }
  for (auto& stmt : parser.statements) {
    if (stmt->type != duckdb::StatementType::SELECT_STATEMENT) { return false; }
    statement_facts facts;
    try {
      facts = facts_of(*stmt);
    } catch (std::exception&) {
      return false;
    }
    if (facts.reads_table || facts.writes) { return false; }
    for (auto const& name : facts.table_functions) {
      if (!duckdb::StringUtil::StartsWith(name, "duckdb_") &&
          !duckdb::StringUtil::StartsWith(name, "pragma_") && name != "sirius_worker_info") {
        return false;
      }
      if (touches) { *touches = true; }
    }
  }
  return true;
}

std::shared_ptr<worker_result> collect(duckdb::QueryResult& query)
{
  auto result   = std::make_shared<worker_result>();
  result->types = query.GetTypes();
  for (auto const& name : query.GetNames()) {
    result->names.push_back(name.GetIdentifierName());
  }
  while (auto chunk = query.Fetch()) {
    if (chunk->size() > 0) { result->chunks.push_back(std::move(chunk)); }
  }
  return result;
}

/// The worker another worker's error names as the one that failed first, if any: peers see a
/// worker's failure as "exchange: query K failed on worker R: ..." or "exchange: worker R failed:
/// ...".
std::optional<uint32_t> blamed_worker(std::string const& message)
{
  // At most 9 digits, so that the number always fits.
  static std::regex const query_failed{R"(failed on worker (\d{1,9}))"};
  static std::regex const worker_failed{R"(exchange: worker (\d{1,9}) failed)"};
  std::smatch match;
  if (std::regex_search(message, match, query_failed) ||
      std::regex_search(message, match, worker_failed)) {
    return static_cast<uint32_t>(std::stoul(match[1].str()));
  }
  return std::nullopt;
}

/// The error to report, prefixed with its worker: following each error's "failed on worker R" to
/// the worker whose own error does not blame another one. @p errors has one entry per worker.
duckdb::ErrorData root_cause(std::vector<std::optional<duckdb::ErrorData>> const& errors)
{
  uint32_t at = 0;
  while (at < errors.size() && !errors[at]) {
    ++at;
  }
  for (std::size_t hops = 0; hops < errors.size(); ++hops) {
    auto const blamed = blamed_worker(errors[at]->RawMessage());
    if (!blamed || *blamed == at || *blamed >= errors.size() || !errors[*blamed]) { break; }
    at = *blamed;
  }
  return duckdb::ErrorData(errors[at]->Type(),
                           "worker " + std::to_string(at) + ": " + errors[at]->RawMessage());
}

/// Whether @p message reports that the exchange itself failed on a worker: its transport is gone
/// for every later query, so the workers must restart.
bool transport_failed(std::string const& message)
{
  static constexpr std::array<char const*, 4> markers{
    "exchange: the transport to the other workers failed",
    "exchange: no progress for",
    "exchange: a write to a peer failed",
    "exchange: shut down with the Sirius context"};
  static std::regex const worker_failed{R"(exchange: worker \d+ failed:)"};
  return std::any_of(
           markers.begin(),
           markers.end(),
           [&](char const* marker) { return message.find(marker) != std::string::npos; }) ||
         std::regex_search(message, worker_failed);
}

/// Whether @p message says the gateway could not reach the worker at all: its process or its
/// forwarded port is gone, so the worker is lost.
bool worker_unreachable(std::string const& message)
{
  return message.find("Failed to send message") != std::string::npos ||
         message.find("Invalid connection id") != std::string::npos;
}

/// Whether @p message is a worker's connect giving up on peers it never heard from: what the other
/// workers report when one worker was refused before it listened, so never the cause when another
/// error is at hand.
bool waited_for_peers(std::string const& message)
{
  return message.find("exchange NIXL: worker ") != std::string::npos &&
         message.find(" peers in ") != std::string::npos;
}

/// One fan-out's calls, shared with the threads that run them so a call the gateway gives up on
/// can finish on its own.
struct fan_out_shared {
  struct call {
    std::shared_ptr<Connection> channel;
    std::vector<std::string> statements;
    std::unique_ptr<duckdb::QueryResult> result;
    std::optional<duckdb::ErrorData> error;
    bool done = false;  // under mutex
  };
  explicit fan_out_shared(std::size_t workers) : calls(workers), remaining(workers) {}

  std::vector<call> calls;
  /// Set once the statement is cancelled: no worker starts another statement of its list.
  std::atomic<bool> cancel{false};
  std::mutex mutex;
  std::condition_variable changed;
  std::size_t remaining;
};

void run_call(fan_out_shared& shared, std::size_t index)
{
  auto& call = shared.calls[index];
  std::unique_ptr<duckdb::QueryResult> result;
  std::optional<duckdb::ErrorData> error;
  try {
    for (auto const& sql : call.statements) {
      if (shared.cancel) {
        error = duckdb::ErrorData(duckdb::ExceptionType::INTERRUPT,
                                  "cancelled before this worker started it");
        break;
      }
      result = call.channel->Query(sql);
      if (result->HasError()) {
        error = result->GetErrorObject();
        break;
      }
    }
  } catch (std::exception& e) {
    error = duckdb::ErrorData(e);
  }
  std::lock_guard lock{shared.mutex};
  call.result = std::move(result);
  call.error  = std::move(error);
  call.done   = true;
  --shared.remaining;
  shared.changed.notify_all();
}

/// Sends quack_cancel every 100 ms to one worker while its call is still running, until told to
/// stop. A cancel to a worker that does not answer blocks, so each worker has its own, apart from
/// the fan-out, which never waits on them for long.
struct canceller {
  std::shared_ptr<fan_out_shared> shared;
  std::size_t index = 0;  // of the worker's call in shared->calls
  std::string catalog;
  std::string session;  // the worker session's Quack connection id
  std::atomic<bool> stop{false};
  std::mutex mutex;
  std::condition_variable finished_cv;
  bool finished = false;
};

void run_canceller(duckdb::DatabaseInstance& db, std::shared_ptr<canceller> self)
{
  try {
    Connection control{db};
    while (!self->stop) {
      {
        std::lock_guard lock{self->shared->mutex};
        if (self->shared->calls[self->index].done) { break; }
      }
      control.Query("FROM quack_cancel(" + KeywordHelper::WriteQuoted(self->catalog) + ", " +
                    KeywordHelper::WriteQuoted(self->session) + ")");
      std::this_thread::sleep_for(100ms);
    }
  } catch (std::exception& e) {  // the fan-out's grace period still bounds the statement
    std::fprintf(
      stderr, "sirius_gateway: the cancel of %s stopped: %s\n", self->catalog.c_str(), e.what());
  }
  std::lock_guard lock{self->mutex};
  self->finished = true;
  self->finished_cv.notify_all();
}

}  // namespace

char const* to_string(cluster_state state)
{
  switch (state) {
    case cluster_state::stopped: return "stopped";
    case cluster_state::starting: return "starting";
    case cluster_state::ready: return "ready";
    case cluster_state::failed: return "failed";
  }
  return "unknown";
}

std::vector<std::string> worker_setup_sql(start_options const& options,
                                          std::string const& peers,
                                          uint32_t index)
{
  std::vector<std::string> sql;
  if (!options.sirius_extension.empty()) {
    sql.push_back("SET enable_duckdb_fallback = false");
    // The same on every worker: two workers that would reach each other in different ways never
    // finish connecting. With 'auto', workers tell other hosts apart by boot id and reach them
    // over the NVLink fabric where it reaches, else over TCP lanes.
    sql.push_back("SET sirius_exchange_host_staging = " +
                  KeywordHelper::WriteQuoted(options.host_staging));
    sql.push_back("SET sirius_exchange_tcp_lanes = " + std::to_string(options.tcp_lanes));
    sql.push_back("SET sirius_exchange_mnnvl = " + KeywordHelper::WriteQuoted(options.mnnvl));
    sql.push_back("SET sirius_exchange_frame_bytes = " + std::to_string(options.frame_bytes));
    sql.push_back("SET sirius_exchange_send_frames = " + std::to_string(options.send_frames));
    sql.push_back("SET sirius_exchange_recv_frames_per_peer = " +
                  std::to_string(options.recv_frames));
    sql.push_back("SET sirius_exchange_peers = " + KeywordHelper::WriteQuoted(peers));
    sql.push_back("SET sirius_exchange_worker = " + std::to_string(index));
  }
  if (!options.worker_init.empty()) { sql.push_back(options.worker_init); }
  return sql;
}

void read_settings(ClientContext& context, start_options& options)
{
  options.duckdb_binary    = setting(context, "sirius_gateway_duckdb_binary", "");
  options.sirius_extension = setting(context, "sirius_gateway_sirius_extension", "");
  options.worker_init      = setting(context, "sirius_gateway_worker_init", "");
  options.host_staging     = setting(context, "sirius_gateway_exchange_host_staging", "auto");
  options.tcp_lanes =
    static_cast<uint32_t>(std::stoull(setting(context, "sirius_gateway_exchange_tcp_lanes", "0")));
  options.mnnvl = setting(context, "sirius_gateway_exchange_mnnvl", "auto");
  options.frame_bytes =
    std::stoull(setting(context, "sirius_gateway_exchange_frame_bytes", "8388608"));
  options.send_frames = static_cast<uint32_t>(
    std::stoull(setting(context, "sirius_gateway_exchange_send_frames", "16")));
  options.recv_frames = static_cast<uint32_t>(
    std::stoull(setting(context, "sirius_gateway_exchange_recv_frames_per_peer", "8")));
  options.log_dir     = setting(context, "sirius_gateway_log_dir", "");
  options.boot_id_sql = setting(context, "sirius_gateway_worker_boot_id_sql", "");
  options.joined_sql  = setting(context, "sirius_gateway_worker_joined_sql", "");
  options.exit_sql    = setting(context, "sirius_gateway_worker_exit_sql", "");
  if (options.log_dir.empty()) {
    options.log_dir =
      (std::filesystem::temp_directory_path() / ("sirius_gateway_" + std::to_string(getpid())))
        .string();
  }
}

void gateway_state::fail_locked(std::string reason)
{
  if (state_ == cluster_state::failed) { return; }
  state_  = cluster_state::failed;
  reason_ = std::move(reason);
}

/// A place in the FIFO of statements; the holder runs alone. Leaving the line on interrupt
/// keeps a cancelled client from blocking those behind it.
class gateway_state::turn {
 public:
  turn(gateway_state& gateway, ClientContext& context) : gateway_(gateway)
  {
    std::unique_lock lock{gateway_.queue_mutex_};
    ticket_ = gateway_.next_ticket_++;
    gateway_.queue_.push_back(ticket_);
    while (gateway_.queue_.front() != ticket_) {
      gateway_.queue_cv_.wait_for(lock, 100ms);
      if (context.IsInterrupted()) {
        leave();
        throw duckdb::InterruptException();
      }
    }
  }
  ~turn()
  {
    std::lock_guard lock{gateway_.queue_mutex_};
    leave();
  }

 private:
  void leave()
  {
    auto& queue = gateway_.queue_;
    queue.erase(std::find(queue.begin(), queue.end(), ticket_));
    gateway_.queue_cv_.notify_all();
  }

  gateway_state& gateway_;
  uint64_t ticket_;
};

void gateway_state::start(ClientContext& context, start_options options, bool replay_saved)
{
  turn t{*this, context};
  // A start that is refused changes neither the start policy nor the options.
  static_cast<void>(plan_workers(options));
  {
    std::lock_guard lock{state_mutex_};
    auto_start_ = false;
    if (replay_saved) {
      options_             = options;
      saved_log_discarded_ = false;  // an earlier fresh start that failed left the file there
    }
  }
  workers_cv_.notify_all();
  // A launch script restarts a gateway whose spawned workers died with it: the saved log is the
  // only record of their catalog, so it is replayed, not discarded.
  if (replay_saved) {
    recover_locked(context);
    return;
  }
  start_locked(context, std::move(options), /*discard_log=*/true);
}

void gateway_state::stop(ClientContext& context)
{
  turn t{*this, context};
  stop_locked();
  {
    std::lock_guard lock{state_mutex_};
    state_      = cluster_state::stopped;
    reason_     = "stopped: CALL sirius_gateway_start(<workers>) or sirius_gateway_restart()";
    auto_start_ = false;
  }
  workers_cv_.notify_all();
}

void gateway_state::restart(ClientContext& context)
{
  turn t{*this, context};
  {
    // No start yet (registered workers, before the first statement): take the settings, as
    // auto_start_locked does. read_settings always sets log_dir.
    std::lock_guard lock{state_mutex_};
    if (options_.log_dir.empty()) { read_settings(context, options_); }
  }
  recover_locked(context);
}

std::shared_ptr<worker_result> gateway_state::run(ClientContext& context, std::string const& sql)
{
  auto const source =
    validate_statement(sql) ? statement_source::client : statement_source::redacted;

  // Include both worker availability and FIFO admission in the Query's initial state.
  auto query_trace = telemetry_->begin_query(
    context, source == statement_source::client ? std::string_view(sql) : REDACTED_LABEL);
  wait_for_workers(context, sql);
  turn t{*this, context};

  // Worker errors and result collection can still fail after fan_out returns.
  auto result = run_locked(context, sql, source, query_trace);
  query_trace.finished(query_outcome::success);
  return result;
}

void gateway_state::wait_for_workers(ClientContext& context, std::string const& sql)
{
  auto const min_workers = std::stoull(setting(context, "sirius_gateway_min_workers", "1"));
  // Clamped to a year: a larger wait (the setting is UBIGINT) overflows the time point, which
  // would put the deadline in the past and fail the statement at once.
  auto const wait_s = std::min<uint64_t>(
    std::stoull(setting(context, "sirius_gateway_join_wait", "600")), 365ULL * 24 * 3600);
  auto const deadline = steady_clock::now() + std::chrono::seconds(wait_s);
  std::unique_lock lock{state_mutex_};
  auto const missing = [&] {
    return auto_start_ && workers_.empty() && registered_.size() < min_workers;
  };
  if (!missing()) { return; }
  lock.unlock();
  // run_locked answers a client's ATTACH from the gateway's own catalog.
  bool touches = false;
  if (reads_only_catalog(sql, &touches) && touches) { return; }
  lock.lock();
  ++join_waiters_;
  join_min_workers_ = min_workers;
  struct leave {
    std::size_t& waiters;
    ~leave() { --waiters; }
  } left{join_waiters_};
  while (missing() && steady_clock::now() < deadline) {
    workers_cv_.wait_for(lock, 100ms);
    if (context.IsInterrupted()) { throw duckdb::InterruptException(); }
  }
}

gateway_state::worker_plan gateway_state::plan_workers(start_options const& options)
{
  std::vector<worker_spec> registered;
  {
    std::lock_guard lock{state_mutex_};
    registered = registered_;
  }
  // By name, so that which worker is worker 0 does not depend on the order the nodes registered.
  std::sort(registered.begin(), registered.end(), [](auto const& a, auto const& b) {
    return a.name < b.name;
  });
  if (options.workers == 0 && registered.empty()) {
    throw InvalidInputException(
      "sirius_gateway_start needs at least one worker, or workers added with "
      "sirius_gateway_add_worker");
  }
  if (!options.gpus.empty() && options.gpus.size() != options.workers) {
    throw InvalidInputException(
      "gpus lists %d GPUs for %d workers", options.gpus.size(), options.workers);
  }
  if (options.workers > 0 && options.duckdb_binary.empty()) {
    throw InvalidInputException(
      "SET sirius_gateway_duckdb_binary to the DuckDB that runs each worker");
  }
  if (options.workers > 0 && (options.quack_base_port == 0 || options.exchange_base_port == 0 ||
                              std::max(options.quack_base_port, options.exchange_base_port) +
                                  uint64_t{options.workers} - 1 >
                                65535)) {
    throw InvalidInputException("the base ports of %d workers must stay within 1 to 65535",
                                options.workers);
  }
  // Sirius workers refuse this pair when they connect to a peer, after the running workers stopped.
  if (!options.sirius_extension.empty() && options.workers + registered.size() > 1 &&
      options.mnnvl == "require" &&
      (options.host_staging == "always" || options.host_staging == "remote")) {
    throw InvalidInputException(
      "sirius_gateway_exchange_mnnvl is require, but sirius_gateway_exchange_host_staging = %s "
      "stages every peer",
      options.host_staging);
  }

  // With no gpus argument, Sirius workers stay inside the gateway's own CUDA_VISIBLE_DEVICES.
  std::vector<std::string> visible;
  auto const* mask = std::getenv("CUDA_VISIBLE_DEVICES");
  if (options.gpus.empty() && !options.sirius_extension.empty() && mask != nullptr &&
      *mask != '\0') {
    visible = duckdb::StringUtil::Split(mask, ',');
    if (visible.size() < options.workers) {
      throw InvalidInputException(
        "CUDA_VISIBLE_DEVICES lists %d GPUs for %d workers", visible.size(), options.workers);
    }
  }

  worker_plan plan;
  plan.token    = random_token();
  auto& workers = plan.workers;
  workers.resize(options.workers + registered.size());
  for (uint32_t i = 0; i < options.workers; ++i) {
    auto& r         = workers[i];
    r.index         = i;
    r.name          = "worker_" + std::to_string(i);
    r.token         = plan.token;
    r.gpu           = !options.gpus.empty() ? options.gpus[i]
                      : !visible.empty()    ? visible[i]
                                            : std::to_string(i);
    r.host          = "127.0.0.1";
    r.quack_host    = r.host;
    r.quack_port    = options.quack_base_port + i;
    r.exchange_port = options.exchange_base_port + i;
    r.uri           = "quack:127.0.0.1:" + std::to_string(r.quack_port);
  }
  // Registered workers follow the spawned ones.
  for (uint32_t j = 0; j < registered.size(); ++j) {
    auto& r         = workers[options.workers + j];
    auto const& s   = registered[j];
    r.index         = options.workers + j;
    r.name          = s.name;
    r.registered    = true;
    r.host          = s.exchange_host;
    r.quack_host    = s.quack_host;
    r.exchange_port = s.exchange_port;
    r.quack_port    = s.quack_port;
    r.token         = s.token;
    r.fingerprint   = s.fingerprint;
    r.uri           = "quack:" + s.quack_host + ":" + std::to_string(s.quack_port);
  }
  // A loopback exchange address reaches only its own host's workers, and NIXL then waits two
  // minutes for the others; refuse the mix at once.
  auto const loopback = [](std::string const& host) {
    return host == "localhost" || host == "::1" || host.rfind("127.", 0) == 0;
  };
  for (auto& r : workers) {
    r.host = numeric_address(r.host);
  }
  for (auto const& r : workers) {
    if (loopback(r.host) && !std::all_of(workers.begin(), workers.end(), [&](worker const& other) {
          return loopback(other.host);
        })) {
      throw InvalidInputException(
        "worker %s's exchange address %s is a loopback address, which the other workers cannot "
        "reach",
        r.name,
        r.host);
    }
  }
  for (auto& r : workers) {
    r.catalog = "sirius_worker_" + std::to_string(r.index);
    plan.peers += (r.index ? "," : "") + r.host + ":" + std::to_string(r.exchange_port);
  }
  return plan;
}

void gateway_state::start_locked(ClientContext& context, start_options options, bool discard_log)
{
  // Up to stop_locked() this only checks and prepares: a start that is refused there leaves the
  // running workers, the state and the DDL log as they were.
  auto plan = plan_workers(options);
  create_private(options.log_dir);
  stop_locked();
  {
    std::lock_guard lock{state_mutex_};
    state_ = cluster_state::starting;
    reason_.clear();
    if (discard_log) {
      ddl_log_.clear();
      saved_log_pending_   = false;
      saved_log_discarded_ = true;
    }
  }
  try {
    {
      std::lock_guard lock{state_mutex_};
      workers_ = std::move(plan.workers);
      options_ = options;
      for (auto& r : workers_) {
        if (!r.registered) { spawn_worker(options_, plan.token, r); }
      }
    }
    workers_cv_.notify_all();
    // Each join may wait minutes for a worker to start, so they run in parallel. The first error
    // ends the other joins' retries, and is the one reported.
    std::atomic<bool> give_up{false};
    std::exception_ptr first;
    worker const* first_failed = nullptr;
    std::vector<std::future<void>> joins;
    for (auto& r : workers_) {
      joins.push_back(std::async(std::launch::async, [&, this] {
        try {
          connect_worker(r, options_, 600s, true, give_up);
        } catch (...) {
          if (give_up.exchange(true)) { return; }
          first        = std::current_exception();
          first_failed = &r;
        }
      }));
    }
    for (auto& join : joins) {
      while (join.wait_for(100ms) != std::future_status::ready) {
        if (context.IsInterrupted()) { give_up = true; }
      }
    }
    if (first) {
      try {
        std::rethrow_exception(first);
      } catch (std::exception& e) {
        std::lock_guard lock{state_mutex_};
        last_errors_[first_failed->name] = duckdb::ErrorData(e).RawMessage();
        throw;
      }
    }
    if (give_up) { throw duckdb::InterruptException(); }

    // Each session's setup. With Sirius, SET sirius_exchange_worker connects NIXL and waits for
    // every peer, so the workers run it in parallel.
    std::vector<std::vector<std::string>> setup(workers_.size());
    for (auto& r : workers_) {
      setup[r.index] = worker_setup_sql(options_, plan.peers, r.index);
    }
    auto const setup_done = fan_out(context, setup, client_policy(context));
    // A worker refused at connect (several GPUs, no fabric memory under 'require') answers at once
    // and never listens, so every other worker waits out its connect timeout: report the refusal.
    // A worker whose call the gateway cancelled (timeout, interrupt) is not the cause either.
    std::string earliest;
    std::string cause;
    for (uint32_t i = 0; i < setup_done.outcomes.size(); ++i) {
      if (!setup_done.outcomes[i].error) { continue; }
      auto const& message = setup_done.outcomes[i].error->RawMessage();
      auto const what     = "worker " + std::to_string(i) + " failed its session setup: " + message;
      std::lock_guard lock{state_mutex_};
      last_errors_[workers_[i].name] = what;
      if (earliest.empty()) { earliest = what; }
      if (cause.empty() && !setup_done.outcomes[i].cancelled && !waited_for_peers(message)) {
        cause = what;
      }
    }
    if (!earliest.empty()) { throw IOException(cause.empty() ? earliest : cause); }
    std::lock_guard lock{state_mutex_};
    state_ = cluster_state::ready;
  } catch (std::exception& e) {
    stop_locked();
    std::lock_guard lock{state_mutex_};
    state_  = cluster_state::failed;
    reason_ = duckdb::ErrorData(e).RawMessage();
    throw;
  }
  // Only once the new workers run: a start that fails keeps the saved log on disk, for a gateway
  // that restarts, but this gateway does not load it again.
  bool discarded = false;
  {
    std::lock_guard lock{state_mutex_};
    discarded            = saved_log_discarded_;
    saved_log_discarded_ = false;
  }
  if (auto const file = ddl_file(context); discarded && !file.empty()) {
    std::filesystem::remove(file);
  }
}

std::vector<std::string> gateway_state::worker_connect_sql(start_options const& options,
                                                           std::string const& name) const
{
  constexpr auto probe = "SELECT 1";
  auto const id        = telemetry_->engine_id();
  if (options.sirius_extension.empty() || id.empty()) { return {probe}; }

  // Binding reads the tag. Probing first would give the worker its own Engine.
  return {"SET sirius_telemetry_worker_tag = " + duckdb::Value(name).ToSQLString(),
          "SET sirius_telemetry_engine_uuid = " + duckdb::Value(id).ToSQLString(),
          probe};
}

void gateway_state::connect_worker(worker& r,
                                   start_options const& options,
                                   std::chrono::seconds patience,
                                   bool join,
                                   std::atomic<bool> const& give_up)
{
  Connection admin{db_};
  auto attach = "ATTACH " + KeywordHelper::WriteQuoted(r.uri) + " AS " + r.catalog + " (TOKEN " +
                KeywordHelper::WriteQuoted(r.token);
  if (!r.fingerprint.empty()) {
    attach += ", SSL_FINGERPRINT " + KeywordHelper::WriteQuoted(r.fingerprint);
    // Quack's TLS client reads http_timeout (30 s by default) for every call, so a longer
    // statement would fail; its plain client waits a day. The statement timeout bounds both.
    // Only raised: an operator's longer value stays.
    duckdb::Value current;
    if (!admin.context->TryGetCurrentSetting("http_timeout", current) || current.IsNull() ||
        current.GetValue<uint64_t>() < 86400) {
      if (auto const set = admin.Query("SET GLOBAL http_timeout = 86400"); set->HasError()) {
        throw IOException("worker %d: cannot raise http_timeout: %s", r.index, set->GetError());
      }
    }
  }
  attach += ")";
  auto const connect_sql = worker_connect_sql(options, r.name);
  auto const deadline    = steady_clock::now() + patience;
  std::string exit_error;
  for (;;) {
    {
      std::lock_guard lock{state_mutex_};
      if (worker_exited(r)) {
        throw IOException(
          "worker %d exited during start; see %s", r.index, log_path(options, r.index));
      }
    }
    auto channel  = std::make_shared<Connection>(db_);
    auto attached = admin.Query(attach);
    auto result =
      attached->HasError() ? std::move(attached) : channel->Query("CONNECT " + r.catalog);
    for (auto const& sql : connect_sql) {
      if (result->HasError()) { break; }
      result = channel->Query(sql);
    }
    // A registered worker's exchange peers are fixed once it joins. While it still runs the
    // process the gateway last saw, and that process has joined, ask it to exit; its launcher
    // starts a new one. A process that never joined serves as it is.
    std::string retiring;
    if (!result->HasError() && join && r.registered) {
      auto boot = channel->Query(options.boot_id_sql);
      std::string id;
      if (boot->HasError()) {
        result = std::move(boot);
      } else {
        auto chunk = boot->Fetch();
        if (!chunk || chunk->size() == 0) {
          throw IOException("worker %s: %s returned no row", r.name, options.boot_id_sql);
        }
        id = chunk->GetValue(0, 0).ToString();
        std::lock_guard lock{state_mutex_};
        auto* spec = find_registered(r.name);
        if (spec && spec->boot_id == id) {
          retiring = id;
        } else if (spec) {
          spec->boot_id = id;
        }
      }
      if (!retiring.empty() && !options.joined_sql.empty()) {
        auto joined = channel->Query(options.joined_sql);
        if (joined->HasError()) {
          result = std::move(joined);
          retiring.clear();
        } else {
          auto chunk = joined->Fetch();
          if (!chunk || chunk->size() == 0 || !chunk->GetValue(0, 0).GetValue<bool>()) {
            retiring.clear();
          }
        }
      }
      if (!retiring.empty()) {
        // An exit that worked drops the connection, so it reports an error too: this one is
        // only shown if the process is still there at the deadline.
        auto const exited = channel->Query(options.exit_sql);
        exit_error        = exited->HasError() ? ": " + exited->GetError() : std::string{};
      }
    }
    if (!result->HasError() && retiring.empty()) {
      auto id =
        admin.Query("SELECT quack_connection_id(" + KeywordHelper::WriteQuoted(r.catalog) + ")");
      if (id->HasError()) { throw IOException("worker %d: %s", r.index, id->GetError()); }
      std::lock_guard lock{state_mutex_};
      r.session = id->Fetch()->GetValue(0, 0).ToString();
      r.channel = std::move(channel);
      return;
    }
    if (give_up || steady_clock::now() >= deadline) {
      channel.reset();
      admin.Query("DETACH DATABASE IF EXISTS " + r.catalog);
      if (!retiring.empty()) {
        throw IOException("worker %d (%s) still runs the process the gateway asked to exit (%s)%s",
                          r.index,
                          r.name,
                          retiring,
                          exit_error);
      }
      throw IOException(
        "worker %d (%s) did not answer at %s: %s", r.index, r.name, r.uri, result->GetError());
    }
    channel.reset();
    admin.Query("DETACH DATABASE IF EXISTS " + r.catalog);
    std::this_thread::sleep_for(200ms);
  }
}

worker_spec* gateway_state::find_registered(std::string const& name)
{
  auto it = std::find_if(
    registered_.begin(), registered_.end(), [&](auto const& s) { return s.name == name; });
  return it == registered_.end() ? nullptr : &*it;
}

void gateway_state::add_worker(ClientContext& context, worker_spec spec)
{
  // A node registers its worker again after every restart: the same worker is no change, and does
  // not wait for the turn, which a running statement holds.
  auto const known_as_is = [&] {
    std::lock_guard lock{state_mutex_};
    auto const* known = find_registered(spec.name);
    return known && known->quack_host == spec.quack_host && known->quack_port == spec.quack_port &&
           known->exchange_host == spec.exchange_host &&
           known->exchange_port == spec.exchange_port && known->token == spec.token &&
           known->fingerprint == spec.fingerprint;
  };
  if (known_as_is()) { return; }
  turn t{*this, context};
  if (known_as_is()) { return; }
  // Fail now, with Quack's own error, on a wrong address, token or fingerprint. The probe
  // records the worker's boot id: the first join uses that process, unless it has already joined.
  start_options options;
  read_settings(context, options);
  worker probe;
  probe.name        = spec.name;
  probe.registered  = true;
  probe.uri         = "quack:" + spec.quack_host + ":" + std::to_string(spec.quack_port);
  probe.catalog     = "sirius_probe";
  probe.token       = spec.token;
  probe.fingerprint = spec.fingerprint;
  connect_worker(probe, options, 10s, false, std::atomic<bool>{false});
  auto boot = probe.channel->Query(options.boot_id_sql);
  probe.channel.reset();
  Connection{db_}.Query("DETACH DATABASE IF EXISTS sirius_probe");
  if (boot->HasError()) {
    throw IOException("worker %s: %s: %s", spec.name, options.boot_id_sql, boot->GetError());
  }
  auto chunk = boot->Fetch();
  if (!chunk || chunk->size() == 0) {
    throw IOException("worker %s: %s returned no row", spec.name, options.boot_id_sql);
  }
  spec.boot_id = chunk->GetValue(0, 0).ToString();

  {
    std::lock_guard lock{state_mutex_};
    auto* known = find_registered(spec.name);
    // One process under two names would get two worker numbers, and can hold one.
    for (auto const& other : registered_) {
      if (&other != known &&
          (other.boot_id == spec.boot_id ||
           (other.quack_host == spec.quack_host && other.quack_port == spec.quack_port))) {
        throw InvalidInputException(
          "worker %s is the process registered as %s: drop that name first", spec.name, other.name);
      }
    }
    auto const replaced = known != nullptr;
    if (replaced) {
      *known = spec;
    } else {
      registered_.push_back(spec);
    }
    if (state_ != cluster_state::stopped) {
      fail_locked("membership changed: " + std::string(replaced ? "replaced " : "added ") +
                  spec.name + ", so the gateway restarts the workers before the next statement");
    }
  }
  workers_cv_.notify_all();
}

void gateway_state::drop_worker(ClientContext& context, std::string const& name)
{
  turn t{*this, context};
  bool none_left = false;
  {
    std::lock_guard lock{state_mutex_};
    auto* spec = find_registered(name);
    if (!spec) { throw InvalidInputException("no worker named %s was added", name); }
    registered_.erase(registered_.begin() + (spec - registered_.data()));
    if (state_ != cluster_state::stopped) {
      fail_locked("membership changed: dropped " + name +
                  ", so the gateway restarts the workers before the next statement");
    }
    none_left = registered_.empty() && options_.workers == 0;
  }
  // No worker is left to start: the next statement's restart would be refused before it ended
  // these sessions, and so would every statement after it, also the catalog reads of an ATTACH,
  // which a node needs to register its worker.
  if (none_left) { stop_locked(); }
  workers_cv_.notify_all();
}

void gateway_state::stop_locked()
{
  Connection admin{db_};
  std::lock_guard lock{state_mutex_};
  for (auto& r : workers_) {
    r.channel.reset();
    admin.Query("DETACH DATABASE IF EXISTS " + r.catalog);
    // Every spawned worker is told to end before the first is waited for.
    if (!r.registered && r.stdin_fd >= 0) {
      close(r.stdin_fd);
      r.stdin_fd = -1;
    }
  }
  for (auto& r : workers_) {
    end_worker(r);
  }
  workers_.clear();
}

void gateway_state::recover_locked(ClientContext& context)
{
  std::vector<log_entry> log;
  bool from_file = false;
  bool discarded = false;
  {
    std::lock_guard lock{state_mutex_};
    log = ddl_log_;
    // Still the saved log if an earlier attempt to replay it did not finish.
    from_file = saved_log_pending_;
    discarded = saved_log_discarded_;
  }
  // A gateway that restarted has an empty log: its workers replay the one it saved.
  auto const file = ddl_file(context);
  if (log.empty() && !discarded && !file.empty() && std::filesystem::exists(file)) {
    log = load_ddl_log(file);
    std::lock_guard lock{state_mutex_};
    ddl_log_           = log;
    saved_log_pending_ = from_file = true;
  }
  start_locked(context, options_);
  std::vector<log_entry> kept;
  std::string skipped;
  for (std::size_t i = 0; i < log.size(); ++i) {
    try {
      // In-memory logs retain credentials for replay. Only the trace label is redacted.
      auto query_trace =
        telemetry_->begin_replay(log[i].secret ? REDACTED_LABEL : std::string_view(log[i].sql));
      run_locked(context, log[i].sql, statement_source::replay, query_trace);
      query_trace.finished(query_outcome::success);
      kept.push_back(log[i]);
    } catch (std::exception& e) {
      auto const error = duckdb::ErrorData(e).RawMessage();
      std::lock_guard lock{state_mutex_};
      // A saved entry can fail for a reason outside the log: a file deleted since, or a secret,
      // which is never saved. Failing on it would fail every later statement too, including the
      // one that fixes it, so it is dropped, provided it failed alike on every worker (the cluster
      // is still ready) and not because the client cancelled it.
      bool const cancelled =
        context.IsInterrupted() || error.find("cancelled on every worker") != std::string::npos;
      if (from_file && state_ == cluster_state::ready && !cancelled) {
        skipped += (skipped.empty() ? "" : "; ") + std::string{"skipped saved DDL entry "} +
                   std::to_string(i + 1) + ": " + error;
        continue;
      }
      state_  = cluster_state::failed;
      reason_ = "replaying \"" + log[i].sql + "\" failed: " + error;
      throw IOException(reason_);
    }
  }
  if (skipped.empty()) {
    std::lock_guard lock{state_mutex_};
    saved_log_pending_ = false;
    return;
  }
  std::fprintf(stderr, "sirius_gateway: %s\n", skipped.c_str());
  auto const save_error = try_save_ddl_log(file, kept);
  std::lock_guard lock{state_mutex_};
  ddl_log_           = std::move(kept);
  saved_log_pending_ = false;
  // Shown in sirius_gateway_status's error column until the next state change or start.
  reason_ = skipped + (save_error.empty() ? "" : "; " + save_error);
}

void gateway_state::auto_start_locked(ClientContext& context)
{
  std::size_t registered = 0;
  {
    std::lock_guard lock{state_mutex_};
    if (!auto_start_) { return; }
    registered = registered_.size();
  }
  if (registered == 0) { return; }
  // wait_for_workers gave up: the workers that are missing register through this same turn.
  uint64_t const min_workers = std::stoull(setting(context, "sirius_gateway_min_workers", "1"));
  if (registered < min_workers) {
    throw IOException(
      "the gateway starts once %d workers are registered (sirius_gateway_min_workers); %d are",
      min_workers,
      static_cast<uint64_t>(registered));
  }
  start_options options;
  read_settings(context, options);
  {
    std::lock_guard lock{state_mutex_};
    options_ = std::move(options);
  }
  // Also after a start that failed, which leaves no workers: replay what ran before it.
  recover_locked(context);
}

std::shared_ptr<worker_result> gateway_state::run_locked(ClientContext& context,
                                                         std::string const& sql,
                                                         statement_source source,
                                                         gateway_query& query_trace)
{
  bool const replay = source == statement_source::replay;
  bool touches      = false;
  if (workers_.empty() && !replay && reads_only_catalog(sql, &touches) && touches) {
    // No workers run: the gateway answers a client's ATTACH from its own catalog, so that a node
    // can attach to register its worker, and attaching starts no workers.

    // Local catalog reads bypass distributed query ID assignment.
    query_trace.running();
    Connection local{db_};
    auto read = local.Query(sql);
    if (read->HasError()) { read->ThrowError(); }
    return collect(*read);
  }
  if (workers_.empty() && !replay) { auto_start_locked(context); }
  if (workers_.empty() && !replay) {
    // A recovery that failed leaves no workers. They are started again here, also the registered
    // ones of an explicit sirius_gateway_start, which auto_start_locked leaves alone; a cluster
    // that was stopped stays stopped.
    bool retry = false;
    {
      std::lock_guard lock{state_mutex_};
      retry = state_ == cluster_state::failed && (options_.workers > 0 || !registered_.empty());
    }
    if (retry) { recover_locked(context); }
  }
  if (workers_.empty()) {
    std::lock_guard lock{state_mutex_};
    throw IOException(reason_.empty()
                        ? "the gateway has no workers: CALL sirius_gateway_start(<workers>), "
                          "or register workers with sirius_gateway_add_worker"
                        : reason_);
  }
  // A registered worker has no process here: one whose port takes no connection is found before
  // the statement. One that its launcher already restarted on that port is not: the statement
  // fails on the old session, and the next one restarts the workers.
  bool ready = false;
  {
    std::lock_guard lock{state_mutex_};
    ready = state_ == cluster_state::ready;
  }
  auto const dead = ready && !replay ? unreachable_registered(2s) : std::vector<uint32_t>{};
  bool failed     = false;
  {
    std::lock_guard lock{state_mutex_};
    for (auto const i : dead) {
      auto const& r        = workers_[i];
      last_errors_[r.name] = "lost: " + r.uri + " took no connection";
      fail_locked("worker " + std::to_string(i) + " (" + r.name + ") does not answer at " + r.uri +
                  ", so the gateway restarts the workers");
    }
    for (auto& r : workers_) {
      if (worker_exited(r)) {
        auto const what =
          "worker " + std::to_string(r.index) + " exited; see " + log_path(options_, r.index);
        last_errors_[r.name] = what;
        fail_locked(what);
      }
    }
    failed = state_ == cluster_state::failed;
  }
  if (failed) {
    if (replay) {
      std::lock_guard lock{state_mutex_};
      throw IOException(reason_);
    }
    recover_locked(context);
  }
  uint64_t query = 0;
  {
    std::lock_guard lock{state_mutex_};
    query             = ++query_id_;
    running_query_id_ = query;
  }
  struct not_running {
    gateway_state& gateway;
    ~not_running()
    {
      std::lock_guard lock{gateway.state_mutex_};
      gateway.running_query_id_ = 0;
    }
  } clear_running{*this};
  // Recovery is complete and this statement now owns the distributed query ID.
  query_trace.running();

  // Catalog reads run on DuckDB alone: Sirius cannot plan some of them, and with fallback off
  // that would fail every client's ATTACH. The workers' catalogs are the same, so worker 0's answer
  // is still everyone's.
  bool const on_cpu = !options_.sirius_extension.empty() && reads_only_catalog(sql);
  auto const id_setting =
    setting(context, "sirius_gateway_query_id_setting", "sirius_distributed_query_id");
  std::vector<std::vector<std::string>> statements(workers_.size());
  auto const uuid = query_trace.uuid();
  for (auto& sql_of_worker : statements) {
    if (!uuid.empty() && !options_.sirius_extension.empty()) {
      // All Sirius workers parent their WorkerQuery to the same gateway Query.
      sql_of_worker.push_back("SET sirius_telemetry_query_uuid = " +
                              duckdb::Value(uuid).ToSQLString());
    }
    if (!id_setting.empty()) {
      sql_of_worker.push_back("SET " + id_setting + " = " + std::to_string(query));
    }
    if (on_cpu) { sql_of_worker.push_back("SET gpu_execution = false"); }
    sql_of_worker.push_back(sql);
  }
  auto const policy   = client_policy(context);
  auto ran            = fan_out(context, statements, policy);
  auto const prefix   = "query " + std::to_string(query) + ": ";
  auto const restarts = ", so the gateway restarts the workers before the next statement";
  // Not after a kill: the cluster is failed then, and the restore would wait behind the call
  // that is stuck.
  if (on_cpu && ran.killed.empty()) {
    // Runs even after a cancel: the client's interrupt must not leave GPU execution off. A
    // grace period of 0 is no timeout, so the restore gets one second at least.
    auto const restored =
      fan_out(context,
              std::vector<std::vector<std::string>>(workers_.size(), {"SET gpu_execution = true"}),
              fan_out_policy{false, std::max<uint64_t>(policy.grace_s, 1), policy.grace_s});
    for (uint32_t i = 0; i < restored.outcomes.size(); ++i) {
      if (!restored.outcomes[i].error) { continue; }
      std::lock_guard lock{state_mutex_};
      fail_locked("worker " + std::to_string(i) + " could not turn gpu_execution back on: " +
                  restored.outcomes[i].error->RawMessage());
    }
  }

  auto& outcomes = ran.outcomes;
  std::vector<std::optional<duckdb::ErrorData>> errors(outcomes.size());
  std::size_t failures = 0;
  std::string failed_workers;
  std::set<uint32_t> lost;
  bool transport = false;
  for (uint32_t i = 0; i < outcomes.size(); ++i) {
    if (!outcomes[i].error) { continue; }
    errors[i] = outcomes[i].error;
    ++failures;
    auto const& message = outcomes[i].error->RawMessage();
    transport           = transport || transport_failed(message);
    if (outcomes[i].abandoned || worker_unreachable(message)) { lost.insert(i); }
    failed_workers += (failed_workers.empty() ? "" : "; ") + std::string("worker ") +
                      std::to_string(i) + ": " + message;
  }
  {
    std::lock_guard lock{state_mutex_};
    for (auto& r : workers_) {
      if (worker_exited(r)) { lost.insert(r.index); }
    }
    for (auto const i : lost) {
      last_errors_[workers_[i].name] =
        "lost in query " + std::to_string(query) + ": " +
        (errors[i] ? errors[i]->RawMessage() : std::string{"the process exited"});
    }
  }
  // Fail-stop, in order: a killed worker, a lost one, a broken exchange, then a state change only
  // some workers made. Each leaves the workers out of step.
  std::string fatal;
  if (!ran.killed.empty()) {
    std::string killed;
    for (auto const i : ran.killed) {
      killed += (killed.empty() ? "" : ", ") + std::to_string(i);
    }
    fatal = prefix + ran.cancelled + "; worker " + killed + " did not stop within " +
            std::to_string(policy.grace_s) + " s of the cancel";
  } else if (!lost.empty()) {
    std::string names;
    for (auto const i : lost) {
      names += (names.empty() ? "" : ", ") + std::to_string(i);
    }
    fatal = prefix + "lost worker " + names + " (" + failed_workers + ")";
  } else if (transport) {
    fatal = prefix + "the exchange between the workers failed (" + failed_workers + ")";
  } else if (failures != 0 && failures != outcomes.size() && (replay || changes_state(sql))) {
    fatal =
      prefix + "the workers disagree on a statement that changes state (" + failed_workers + ")";
  }
  if (!fatal.empty()) {
    std::lock_guard lock{state_mutex_};
    fail_locked(fatal + restarts);
    throw IOException(reason_);
  }
  if (!ran.cancelled.empty() && failures != 0) {
    throw IOException("%s; cancelled on every worker", ran.cancelled);
  }
  if (failures == outcomes.size()) { root_cause(errors).Throw(); }
  if (failures != 0) {
    // A read changes nothing, and every worker has retired the query: the workers keep serving.
    throw IOException("%sthe workers disagree (%s)", prefix, failed_workers);
  }
  bool const logged = !replay && changes_state(sql);
  bool const secret = source == statement_source::redacted;
  auto const file   = ddl_file(context);
  std::vector<log_entry> log;
  {
    std::lock_guard lock{state_mutex_};
    if (state_ == cluster_state::failed) { throw IOException(reason_); }
    if (logged) {
      ddl_log_.push_back({sql, secret});
      if (!file.empty()) { log = ddl_log_; }
    }
  }
  if (logged) {
    // The statement took effect on every worker, so it succeeds even if the log cannot be saved.
    // The error (or, once saved, none) replaces an earlier note of a skipped entry or a save
    // that failed.
    auto const save_error = try_save_ddl_log(file, log);
    std::lock_guard lock{state_mutex_};
    if (state_ == cluster_state::ready) { reason_ = save_error; }
  }

  // Only worker 0's answer is returned: the others are released before it is collected.
  for (std::size_t i = 1; i < outcomes.size(); ++i) {
    outcomes[i].result.reset();
  }
  return collect(*outcomes[0].result);
}

gateway_state::fan_out_policy gateway_state::client_policy(ClientContext& context)
{
  // Clamped to a year, as sirius_gateway_join_wait is: a larger value overflows the time
  // arithmetic.
  constexpr uint64_t year = 365ULL * 24 * 3600;
  return fan_out_policy{
    true,
    std::min<uint64_t>(std::stoull(setting(context, "sirius_gateway_statement_timeout", "3600")),
                       year),
    std::min<uint64_t>(std::stoull(setting(context, "sirius_gateway_cancel_grace", "30")), year)};
}

gateway_state::fan_out_result gateway_state::fan_out(
  ClientContext& context,
  std::vector<std::vector<std::string>> const& statements,
  fan_out_policy policy)
{
  auto shared = std::make_shared<fan_out_shared>(workers_.size());
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < workers_.size(); ++i) {
    shared->calls[i].channel    = workers_[i].channel;
    shared->calls[i].statements = statements[i];
  }
  threads.reserve(workers_.size());
  try {
    for (std::size_t i = 0; i < workers_.size(); ++i) {
      threads.emplace_back([shared, i] { run_call(*shared, i); });
    }
  } catch (...) {
    // Some workers already run the statement and the others never will.
    shared->cancel = true;
    for (auto& started : threads) {
      started.join();
    }
    std::lock_guard lock{state_mutex_};
    fail_locked(
      "could not start the statement on every worker, so the gateway restarts the workers "
      "before the next statement");
    throw;
  }

  fan_out_result out;
  std::vector<std::shared_ptr<canceller>> cancelling;
  std::vector<bool> running_at_cancel(workers_.size(), false);
  auto const started = steady_clock::now();
  std::optional<steady_clock::time_point> cancelled_at;
  std::optional<steady_clock::time_point> killed_at;
  for (;;) {
    {
      std::unique_lock lock{shared->mutex};
      if (shared->changed.wait_for(lock, 100ms, [&] { return shared->remaining == 0; })) { break; }
    }
    auto const now = steady_clock::now();
    if (!cancelled_at) {
      if (policy.watch_client && context.IsInterrupted()) {
        out.cancelled = "interrupted";
      } else if (policy.timeout_s != 0 && now - started > std::chrono::seconds(policy.timeout_s)) {
        out.cancelled = "timed out after " + std::to_string(policy.timeout_s) + " s";
      } else {
        continue;
      }
      cancelled_at   = now;
      shared->cancel = true;
      {
        std::lock_guard lock{shared->mutex};
        for (std::size_t i = 0; i < workers_.size(); ++i) {
          running_at_cancel[i] = !shared->calls[i].done;
        }
      }
      for (auto const& r : workers_) {
        auto one     = std::make_shared<canceller>();
        one->shared  = shared;
        one->index   = r.index;
        one->catalog = r.catalog;
        one->session = r.session;
        cancelling.push_back(one);
        std::thread(run_canceller, std::ref(db_), std::move(one)).detach();
      }
    } else if (!killed_at && now - *cancelled_at > std::chrono::seconds(policy.grace_s)) {
      // A spawned worker's process is the gateway's own: killing it ends the call. A registered
      // one is left to the cluster's failure, which the next statement's restart handles.
      killed_at = now;
      std::lock_guard state_lock{state_mutex_};
      std::lock_guard lock{shared->mutex};
      for (uint32_t i = 0; i < workers_.size(); ++i) {
        if (shared->calls[i].done) { continue; }
        out.killed.push_back(i);
        if (workers_[i].pid > 0) { kill(workers_[i].pid, SIGKILL); }
      }
    } else if (killed_at && now - *killed_at > 10s) {
      break;  // the calls still stuck are abandoned
    }
  }

  auto const cancel_deadline = steady_clock::now() + 5s;
  for (auto& one : cancelling) {
    one->stop = true;
  }
  for (auto& one : cancelling) {
    std::unique_lock lock{one->mutex};
    one->finished_cv.wait_until(lock, cancel_deadline, [&] { return one->finished; });
  }
  std::lock_guard lock{shared->mutex};
  out.outcomes.resize(workers_.size());
  for (std::size_t i = 0; i < workers_.size(); ++i) {
    auto& call                = shared->calls[i];
    out.outcomes[i].cancelled = running_at_cancel[i];
    if (call.done) {
      threads[i].join();
      out.outcomes[i].result = std::move(call.result);
      out.outcomes[i].error  = std::move(call.error);
    } else {
      threads[i].detach();
      out.outcomes[i].abandoned = true;
      out.outcomes[i].error     = duckdb::ErrorData(
        duckdb::ExceptionType::IO, "worker " + std::to_string(i) + " did not answer; abandoned");
    }
  }
  return out;
}

std::vector<uint32_t> gateway_state::unreachable_registered(std::chrono::milliseconds patience)
{
  std::vector<std::pair<uint32_t, std::future<bool>>> probes;
  {
    std::lock_guard lock{state_mutex_};
    for (auto const& r : workers_) {
      if (!r.registered) { continue; }
      probes.emplace_back(
        r.index,
        std::async(std::launch::async, [host = r.quack_host, port = r.quack_port, patience] {
          return accepts_connections(host, port, patience);
        }));
    }
  }
  std::vector<uint32_t> dead;
  for (auto& [index, open] : probes) {
    if (!open.get()) { dead.push_back(index); }
  }
  return dead;
}

void gateway_state::signal_worker(uint32_t index, int signal)
{
  std::lock_guard lock{state_mutex_};
  if (index >= workers_.size()) { throw InvalidInputException("no running worker %d", index); }
  auto* process = &workers_[index];
  if (process->registered) {
    auto const server = std::find_if(test_servers_.begin(),
                                     test_servers_.end(),
                                     [&](worker const& s) { return s.uri == process->uri; });
    process           = server == test_servers_.end() ? nullptr : &*server;
  }
  if (!process || process->pid <= 0) { throw InvalidInputException("no running worker %d", index); }
  kill(process->pid, signal);
  // A killed worker is gone before this returns, so the next statement finds it gone.
  for (int i = 0; signal == SIGKILL && i < 500 && !worker_exited(*process); ++i) {
    std::this_thread::sleep_for(10ms);
  }
}

void gateway_state::test_serve(start_options const& options,
                               uint32_t port,
                               std::string const& token,
                               std::string const& init_sql)
{
  create_private(options.log_dir);
  worker server;
  server.index = port;
  server.uri   = "quack:127.0.0.1:" + std::to_string(port);
  spawn_worker(options, token, server, init_sql);
  std::lock_guard lock{state_mutex_};
  test_servers_.push_back(std::move(server));
}

uint64_t gateway_state::running_query_id()
{
  std::lock_guard lock{state_mutex_};
  return running_query_id_;
}

std::vector<gateway_state::worker_status> gateway_state::status()
{
  std::lock_guard lock{state_mutex_};
  auto const reason     = join_waiters_ > 0 && workers_.empty()
                            ? "waiting for " + std::to_string(join_min_workers_) +
                            " workers (sirius_gateway_min_workers); " +
                            std::to_string(registered_.size()) + " are registered"
                            : reason_;
  auto const last_error = [&](std::string const& name) {
    auto const it = last_errors_.find(name);
    return it == last_errors_.end() ? std::string{} : it->second;
  };
  std::vector<worker_status> rows;
  for (auto const& r : workers_) {
    auto const up = r.registered ? r.channel != nullptr : r.pid >= 0;
    rows.push_back({r.index,
                    r.name,
                    r.registered,
                    r.pid,
                    r.gpu,
                    r.host,
                    r.uri,
                    up ? "up" : "exited",
                    state_,
                    reason,
                    last_error(r.name)});
  }
  // Added since the workers last started: they join on the next statement.
  for (auto const& spec : registered_) {
    if (std::none_of(
          workers_.begin(), workers_.end(), [&](worker const& r) { return r.name == spec.name; })) {
      rows.push_back({0,
                      spec.name,
                      true,
                      -1,
                      "",
                      spec.exchange_host,
                      "quack:" + spec.quack_host + ":" + std::to_string(spec.quack_port),
                      "registered",
                      state_,
                      reason,
                      last_error(spec.name)});
    }
  }
  if (rows.empty() && state_ != cluster_state::ready) {
    rows.push_back({0, "", false, -1, "", "", "", to_string(state_), state_, reason, ""});
  }
  return rows;
}

uint64_t gateway_state::last_query_id()
{
  std::lock_guard lock{state_mutex_};
  return query_id_;
}

uint64_t gateway_state::waiting()
{
  std::lock_guard lock{queue_mutex_};
  return queue_.size();
}

std::vector<log_entry> gateway_state::ddl_log()
{
  std::lock_guard lock{state_mutex_};
  return ddl_log_;
}

}  // namespace sirius_gateway
