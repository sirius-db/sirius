#include "gateway_state.hpp"

#include "coordinator.hpp"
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
#include <utility>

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

/// The number of statements in @p sql; 0 for a text that does not parse, which every worker
/// refuses.
duckdb::idx_t statement_count(std::string const& sql)
{
  duckdb::Parser parser{duckdb::ParserOptions::Builtin()};
  try {
    parser.ParseQuery(sql);
  } catch (std::exception&) {
    return 0;
  }
  return parser.statements.size();
}

/// Whether @p sql is one SELECT. A transaction statement and an EXPLAIN change nothing either,
/// but worker 0 describes the plan of a SELECT only.
bool is_select(std::string const& sql)
{
  duckdb::Parser parser{duckdb::ParserOptions::Builtin()};
  try {
    parser.ParseQuery(sql);
  } catch (std::exception&) {
    return false;
  }
  return parser.statements.size() == 1 &&
         parser.statements[0]->type == duckdb::StatementType::SELECT_STATEMENT;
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

/// Whether an error of @p type is the statement's own: one that it gives on every worker,
/// whichever worker plans it.
bool statement_mistake(duckdb::ExceptionType type)
{
  return type == duckdb::ExceptionType::PARSER || type == duckdb::ExceptionType::BINDER ||
         type == duckdb::ExceptionType::CATALOG;
}

/// The error of a read with the coordinator on whose plan the workers do not share. It did not
/// run: no worker plans such a read alone unless the operator asks for that.
std::string no_shared_plan(uint64_t query, std::string const& why)
{
  return "query " + std::to_string(query) + ": " + why +
         ". The read did not run. To run it with each worker's own plan, SET GLOBAL "
         "sirius_gateway_coordinator = false on the gateway's console, and run it again";
}

/// Why @p answer, a worker's answer to the statement that gives it a plan, does not say that the
/// worker keeps @p bytes bytes of a plan for query @p query; empty if it says so.
std::string not_stored(duckdb::QueryResult& answer, uint64_t query, std::size_t bytes)
{
  std::optional<uint64_t> kept_for;
  std::optional<uint64_t> kept;
  try {
    auto const& columns = answer.GetNames();
    auto const row      = answer.Fetch();
    for (duckdb::idx_t c = 0; row && row->size() == 1 && c < columns.size(); ++c) {
      if (row->GetValue(c, 0).IsNull()) { continue; }
      if (columns[c].GetIdentifierName() == "query") {
        kept_for = row->GetValue(c, 0).GetValue<uint64_t>();
      } else if (columns[c].GetIdentifierName() == "bytes") {
        kept = row->GetValue(c, 0).GetValue<uint64_t>();
      }
    }
  } catch (std::exception& e) {
    return duckdb::ErrorData(e).RawMessage();
  }
  if (kept_for == query && kept == bytes) { return {}; }
  auto const said = [](std::optional<uint64_t> const& value) {
    return value ? std::to_string(*value) : std::string{"none"};
  };
  return "it answered query " + said(kept_for) + " and bytes " + said(kept) +
         " where the gateway gave it " + std::to_string(bytes) + " bytes for query " +
         std::to_string(query);
}

/// What a call to a worker left: its result, or why it has none.
struct call_answer {
  std::unique_ptr<duckdb::QueryResult> result;
  std::string error;
};

/// Runs @p call on a thread of its own and waits for it until @p deadline, or until @p give_up is
/// set: a worker that does not answer keeps that thread, not the caller.
/// @return Nothing if the call has not returned by then.
std::optional<call_answer> answer_by(steady_clock::time_point deadline,
                                     std::atomic<bool> const& give_up,
                                     std::function<call_answer()> call)
{
  struct waiting {
    std::mutex mutex;
    std::condition_variable arrived;
    std::optional<call_answer> answer;
  };
  auto const waited = std::make_shared<waiting>();
  std::thread([waited, call = std::move(call)] {
    call_answer answer;
    try {
      answer = call();
    } catch (std::exception& e) {
      answer.error = duckdb::ErrorData(e).RawMessage();
    }
    std::lock_guard lock{waited->mutex};
    waited->answer = std::move(answer);
    waited->arrived.notify_all();
  }).detach();
  std::unique_lock lock{waited->mutex};
  while (!waited->answer && !give_up && steady_clock::now() < deadline) {
    waited->arrived.wait_until(lock, std::min(deadline, steady_clock::now() + 100ms));
  }
  return std::move(waited->answer);
}

std::optional<call_answer> answer_by(steady_clock::time_point deadline,
                                     std::function<call_answer()> call)
{
  return answer_by(deadline, std::atomic<bool>{false}, std::move(call));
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
  // The gateway turns GPU execution off and on again around a describe and a catalog read, so
  // the setting is its own: on, whatever the init statement left.
  if (!options.sirius_extension.empty()) { sql.push_back("SET gpu_execution = true"); }
  return sql;
}

char const* to_string(failure why)
{
  switch (why) {
    case failure::none: return "none";
    case failure::statement_error: return "statement_error";
    case failure::worker_lost: return "worker_lost";
    case failure::partial_change: return "partial_change";
    case failure::cancelled: return "cancelled";
    case failure::refused: return "refused";
  }
  return "unknown";
}

bool reads_only_catalog(std::string const& sql, bool* touches)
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

bool reads_only_worker_info(std::string const& sql)
{
  duckdb::Parser parser{duckdb::ParserOptions::Builtin()};
  try {
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1 ||
        parser.statements[0]->type != duckdb::StatementType::SELECT_STATEMENT) {
      return false;
    }
    auto const facts = facts_of(*parser.statements[0]);
    return !facts.reads_table && !facts.writes && !facts.functions.empty() &&
           std::all_of(facts.functions.begin(), facts.functions.end(), [](auto const& name) {
             return name == "sirius_worker_info";
           });
  } catch (std::exception&) {
    return false;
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

bool explains_only(std::string const& sql)
{
  duckdb::Parser parser{duckdb::ParserOptions::Builtin()};
  try {
    parser.ParseQuery(sql);
  } catch (std::exception&) {
    return false;
  }
  return parser.statements.size() == 1 &&
         parser.statements[0]->type == duckdb::StatementType::EXPLAIN_STATEMENT &&
         parser.statements[0]->Cast<duckdb::ExplainStatement>().explain_type !=
           duckdb::ExplainType::EXPLAIN_ANALYZE;
}

void refuse_several_statements(std::string const& sql)
{
  if (auto const count = statement_count(sql); count > 1) {
    throw InvalidInputException(
      "sirius_gateway_run takes one statement, and this text holds %d: call it once for each",
      count);
  }
}

bool holds_credentials(std::string const& sql)
{
  duckdb::Parser parser{duckdb::ParserOptions::Builtin()};
  try {
    parser.ParseQuery(sql);
  } catch (std::exception&) {
    return false;
  }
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

gateway_state::gateway_state(duckdb::DatabaseInstance& db)
  : db_(db),
    calls_(std::make_unique<worker_calls>(db,
                                          state_mutex_,
                                          [this](uint32_t index, std::string const& sql) {
                                            std::string why;
                                            auto const answer = control_call(index, sql, 2s, why);
                                            return answer && answer->HasError() ? answer->GetError()
                                                                                : why;
                                          })),
    dispatcher_(std::make_unique<statement_dispatcher>(*calls_))
{
}

gateway_state::~gateway_state() = default;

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

gateway_state::turn::turn(gateway_state& gateway, ClientContext& context) : gateway_(gateway)
{
  std::unique_lock lock{gateway_.queue_mutex_};
  ticket_ = gateway_.next_ticket_++;
  gateway_.queue_.push_back(ticket_);
  while (gateway_.queue_.front() != ticket_) {
    // A console statement whose second passed-on read starts while its first still holds the
    // turn: the second would wait for the statement timeout.
    if (gateway_.turn_holder_ == &context) {
      leave();
      throw duckdb::InvalidInputException(
        "this statement already reads a result that the gateway passes on, and that read holds "
        "the turn until the statement ends: run the two reads as two statements");
    }
    gateway_.queue_cv_.wait_for(lock, 100ms);
    if (context.IsInterrupted()) {
      leave();
      throw duckdb::InterruptException();
    }
  }
  gateway_.turn_holder_ = &context;
}

gateway_state::turn::~turn()
{
  {
    std::lock_guard lock{gateway_.state_mutex_};
    gateway_.running_query_id_ = 0;
    // A statement that was not sent kept no worker busy: a worker that gave no health answer
    // meanwhile was silent for that time too.
    if (std::exchange(gateway_.sent_, false)) { gateway_.turn_ended_ = steady_clock::now(); }
  }
  std::lock_guard lock{gateway_.queue_mutex_};
  gateway_.turn_holder_ = nullptr;
  leave();
}

void gateway_state::turn::leave()
{
  auto& queue = gateway_.queue_;
  queue.erase(std::find(queue.begin(), queue.end(), ticket_));
  gateway_.queue_cv_.notify_all();
}

void gateway_state::start(ClientContext& context, start_options options, bool replay_saved)
{
  turn t{*this, context};
  // A start that is refused changes neither the start policy nor the options.
  static_cast<void>(plan_workers(options));
  {
    std::lock_guard lock{state_mutex_};
    auto_start_ = false;
    if (replay_saved) {
      // The catalog copy starts from the init statement: another one is another log.
      if (options.worker_init != options_.worker_init) { ++log_generation_; }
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
    if (options_.log_dir.empty()) {
      auto const init = options_.worker_init;
      read_settings(context, options_);
      if (options_.worker_init != init) { ++log_generation_; }
    }
  }
  recover_locked(context);
}

query gateway_state::begin_query(ClientContext& context, std::string const& sql) const
{
  if (!telemetry_->enabled()) { return query{sql}; }

  // Never export text the gateway cannot inspect for credentials.
  auto const redact = statement_count(sql) != 1 || holds_credentials(sql);
  return query{sql,
               telemetry_->begin_query(context, redact ? REDACTED_LABEL : std::string_view(sql))};
}

std::shared_ptr<worker_result> gateway_state::run(ClientContext& context, std::string const& sql)
{
  auto q = begin_query(context, sql);
  refuse_several_statements(sql);
  wait_for_workers(context, sql);
  q.telemetry.queued();
  turn t{*this, context};
  q.telemetry.running();
  client_sink out{context};
  auto const ran = run_locked(context, q, false, out);
  if (ran.error) { ran.error->Throw(); }
  q.telemetry.finished(true);
  return out.result;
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
    // With the generation: a bind between the two would start the copy from the old init
    // statement under the new generation, and would not be made again.
    if (discard_log || options.worker_init != options_.worker_init) { ++log_generation_; }
    options_ = options;
    health_.clear();
    lost_.clear();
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
    client_sink client{context};
    auto limits = run_settings_of(context);
    limits.cancel_sql.clear();  // the setup has no query number
    auto const setup_done = calls_->send(workers_, setup, limits, &client);
    // A worker refused at connect (several GPUs, no fabric memory under 'require') answers at once
    // and never listens, so every other worker waits out its connect timeout: report the refusal.
    // A worker whose call the gateway cancelled (timeout, interrupt) is not the cause either.
    std::string earliest;
    std::string cause;
    for (uint32_t i = 0; i < setup_done.workers.size(); ++i) {
      if (!setup_done.workers[i].error) { continue; }
      auto const& message = setup_done.workers[i].error->RawMessage();
      auto const what     = "worker " + std::to_string(i) + " failed its session setup: " + message;
      std::lock_guard lock{state_mutex_};
      last_errors_[workers_[i].name] = what;
      if (earliest.empty()) { earliest = what; }
      if (cause.empty() && !setup_done.workers[i].cancelled && !waited_for_peers(message)) {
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
  auto admin  = std::make_shared<Connection>(db_);
  auto attach = "ATTACH " + KeywordHelper::WriteQuoted(r.uri) + " AS " + r.catalog + " (TOKEN " +
                KeywordHelper::WriteQuoted(r.token);
  if (!r.fingerprint.empty()) {
    attach += ", SSL_FINGERPRINT " + KeywordHelper::WriteQuoted(r.fingerprint);
    // Quack's TLS client reads http_timeout (30 s by default) for every call, so a longer
    // statement would fail; its plain client waits a day. The statement timeout bounds both.
    // Only raised: an operator's longer value stays.
    duckdb::Value current;
    if (!admin->context->TryGetCurrentSetting("http_timeout", current) || current.IsNull() ||
        current.GetValue<uint64_t>() < 86400) {
      if (auto const set = admin->Query("SET GLOBAL http_timeout = 86400"); set->HasError()) {
        throw IOException("worker %d: cannot raise http_timeout: %s", r.index, set->GetError());
      }
    }
  }
  attach += ")";
  // A registered worker that is stopped takes a connection and answers nothing. Each call to the
  // worker has a thread of its own. A worker that still closes a cancelled query answers late,
  // so a call waits as long as the join can, and 10 s at least, as a control call has, or until
  // another join fails or the client leaves. One that gets no answer keeps its connection, and
  // ends the join.
  auto const connect_sql = worker_connect_sql(options, r.name);
  auto const deadline    = steady_clock::now() + patience;
  auto const ask = [&](std::shared_ptr<Connection>& on, std::string const& sql, char const* what) {
    auto answer = answer_by(std::max(deadline, steady_clock::now() + 10s), give_up, [on, sql] {
      call_answer left;
      left.result = on->Query(sql);
      return left;
    });
    if (answer && answer->result) { return std::move(answer->result); }
    on = std::make_shared<Connection>(db_);
    throw IOException("worker %d (%s) at %s: %s: %s",
                      r.index,
                      r.name,
                      r.uri,
                      what,
                      answer ? answer->error : std::string{"no answer before the join ended"});
  };
  // Also made once the join has ended, so with 10 s of its own. The error at hand says more than
  // its own, or else the next ATTACH.
  auto const detach = [&] {
    auto const detached =
      answer_by(steady_clock::now() + 10s, [admin, sql = "DETACH DATABASE IF EXISTS " + r.catalog] {
        call_answer left;
        left.result = admin->Query(sql);
        return left;
      });
    if (!detached) { admin = std::make_shared<Connection>(db_); }
  };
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
    auto attached = ask(admin, attach, "ATTACH");
    auto result =
      attached->HasError() ? std::move(attached) : ask(channel, "CONNECT " + r.catalog, "CONNECT");
    for (auto const& sql : connect_sql) {
      if (result->HasError()) { break; }
      result = ask(channel, sql, "worker connection setup");
    }
    // A registered worker's exchange peers are fixed once it joins. While it still runs the
    // process the gateway last saw, and that process has joined, ask it to exit; its launcher
    // starts a new one. A process that never joined serves as it is.
    std::string retiring;
    if (!result->HasError() && join && r.registered) {
      auto boot = ask(channel, options.boot_id_sql, "its boot id");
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
        auto joined = ask(channel, options.joined_sql, "whether it joined");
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
        auto const exited = ask(channel, options.exit_sql, "its exit");
        exit_error        = exited->HasError() ? ": " + exited->GetError() : std::string{};
      }
    }
    if (!result->HasError() && retiring.empty()) {
      auto id =
        admin->Query("SELECT quack_connection_id(" + KeywordHelper::WriteQuoted(r.catalog) + ")");
      if (id->HasError()) { throw IOException("worker %d: %s", r.index, id->GetError()); }
      std::lock_guard lock{state_mutex_};
      r.session = id->Fetch()->GetValue(0, 0).ToString();
      r.channel = std::move(channel);
      return;
    }
    if (give_up || steady_clock::now() >= deadline) {
      channel.reset();
      detach();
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
    detach();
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
  // The name of a worker that the gateway starts: its health record and its process would be
  // taken for this one's.
  static std::regex const spawned{"worker_[0-9]+"};
  if (std::regex_match(spec.name, spawned)) {
    throw InvalidInputException(
      "%s is the name of a worker that the gateway starts: register this one under another name",
      spec.name);
  }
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
  ++stops_;
  for (auto& r : workers_) {
    r.channel.reset();
    admin.Query("DETACH DATABASE IF EXISTS " + r.catalog);
    // A call still stuck on a second session keeps it: its catalog then stays attached.
    for (auto const which : {&worker::control, &worker::reads}) {
      auto const session = std::exchange(r.*which, nullptr);
      if (!session) { continue; }
      std::lock_guard held{session->mutex};
      if (session->calling) { continue; }
      session->connection.reset();
      admin.Query("DETACH DATABASE IF EXISTS " + session->catalog);
    }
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
  // Until the log is replayed, a catalog read on a second session would see a part of it.
  struct replay {
    gateway_state& gateway;
    explicit replay(gateway_state& g) : gateway(g)
    {
      std::lock_guard lock{gateway.state_mutex_};
      gateway.replaying_ = true;
    }
    ~replay()
    {
      std::lock_guard lock{gateway.state_mutex_};
      gateway.replaying_ = false;
    }
  } replaying{*this};
  start_locked(context, options_);
  std::vector<log_entry> kept;
  std::string skipped;
  for (std::size_t i = 0; i < log.size(); ++i) {
    auto why = failure::none;
    try {
      // Replay has its own QueryGroup and never inherits the client's attempt.
      auto const label = log[i].secret ? REDACTED_LABEL : std::string_view(log[i].sql);
      query replayed{log[i].sql, telemetry_->begin_replay(label)};
      replayed.telemetry.running();
      client_sink unread{context};
      auto const ran = run_locked(context, replayed, true, unread);
      why            = ran.why;
      if (ran.error) { ran.error->Throw(); }
      replayed.telemetry.finished(true);
      kept.push_back(log[i]);
    } catch (std::exception& e) {
      auto const error = duckdb::ErrorData(e).RawMessage();
      std::lock_guard lock{state_mutex_};
      // A saved entry can fail for a reason outside the log: a file deleted since, or a secret,
      // which is never saved. Failing on it would fail every later statement too, including the
      // one that fixes it, so it is dropped, provided it failed alike on every worker (the cluster
      // is still ready) and not because the client cancelled it.
      bool const cancelled = context.IsInterrupted() || why == failure::cancelled;
      if (from_file && state_ == cluster_state::ready && !cancelled) {
        skipped += (skipped.empty() ? "" : "; ") + std::string{"skipped saved DDL entry "} +
                   std::to_string(i + 1) + ": " + error;
        continue;
      }
      state_ = cluster_state::failed;
      reason_ =
        "replaying " +
        (log[i].secret ? std::string{"a statement that carries credentials, and is not shown,"}
                       : "\"" + log[i].sql + "\"") +
        " failed: " + error;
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
  ddl_log_ = std::move(kept);
  ++log_generation_;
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
    // The catalog copy starts from the init statement: another one is another log.
    if (options.worker_init != options_.worker_init) { ++log_generation_; }
    options_ = std::move(options);
  }
  // Also after a start that failed, which leaves no workers: replay what ran before it.
  recover_locked(context);
}

bool gateway_state::answer_from_gateway(std::string const& sql, chunk_sink& out)
{
  bool touches = false;
  if (!workers_.empty() || !reads_only_catalog(sql, &touches) || !touches) { return false; }
  Connection local{db_};
  auto read = local.Query(sql);
  if (read->HasError()) { read->ThrowError(); }
  out.take(std::move(read));
  return true;
}

void gateway_state::make_ready(ClientContext& context, bool replay)
{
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
}

verdict gateway_state::await_closed_result(std::chrono::seconds grace)
{
  if (workers_.empty() || !workers_[0].channel) { return {}; }
  // On a thread of its own: the check takes the connection's lock, and a close holds that lock
  // while it waits for a worker that does not answer.
  auto const until  = steady_clock::now() + std::max<std::chrono::seconds>(grace, 5s);
  auto const closed = answer_by(until, [until, channel = workers_[0].channel] {
    call_answer left;
    for (;;) {
      try {
        channel->context->VerifyNoOpenResult();
        return left;
      } catch (duckdb::ResourceInUseException&) {
      }
      if (steady_clock::now() > until) {
        left.error = "open";
        return left;
      }
      std::this_thread::sleep_for(1ms);
    }
  });
  if (closed && closed->error.empty()) { return {}; }
  std::lock_guard lock{state_mutex_};
  fail_locked(
    "worker 0 still holds the result of the statement before, so the gateway restarts "
    "the workers before the next statement");
  // As after a cancel that a worker ignores: a spawned worker that does not let go of a result
  // would hold up the restart as well.
  if (!workers_.empty() && workers_[0].pid > 0) { kill(workers_[0].pid, SIGKILL); }
  return {failure::worker_lost, duckdb::ErrorData(duckdb::ExceptionType::IO, reason_)};
}

verdict gateway_state::share_plan(query& q, chunk_sink& watch)
{
  auto const restarts = ", so the gateway restarts the workers before the next statement";
  auto const io       = [](std::string const& message) {
    return duckdb::ErrorData(duckdb::ExceptionType::IO, message);
  };
  if (q.description.empty()) {
    q.telemetry.describing_plan();
    run_outcome described;
    try {
      described = dispatcher_->describe(q, workers_, watch, !options_.sirius_extension.empty());
    } catch (...) {
      // Worker 0 may have GPU execution off still.
      std::lock_guard lock{state_mutex_};
      fail_locked("could not ask worker 0 for the plan of a statement" + std::string{restarts});
      throw;
    }
    if (!described.broken.empty()) {
      std::lock_guard lock{state_mutex_};
      fail_locked("query " + std::to_string(q.number) + ": " + described.broken + restarts);
      return {failure::worker_lost, io(reason_)};
    }
    // A cancel or a lost worker 0 ends the statement, as one does while the read runs.
    auto stopped    = classify(described, q, false);
    bool const ends = !described.cancelled.empty() || stopped.why == failure::worker_lost;
    if (stopped.error && ends) { return stopped; }
    // So does any other error of the describe: no worker plans a read alone that worker 0 could
    // not describe. A statement that does not parse or bind there fails with that error, as it
    // does when it runs: each worker's own plan fails alike.
    if (auto const& failed = described.workers[0].error) {
      if (statement_mistake(failed->Type())) {
        return {failure::statement_error,
                duckdb::ErrorData(failed->Type(), "worker 0: " + failed->RawMessage())};
      }
      return {failure::statement_error,
              io(no_shared_plan(q.number,
                                "worker 0 gave no plan for this read: " + failed->RawMessage()))};
    }
  }
  // Worker 0's word that the read has no distributed plan: it runs as any statement does.
  if (q.description.empty()) { return {}; }
  q.telemetry.sharing_plan();
  static char const digits[] = "0123456789abcdef";
  std::string hex;
  hex.reserve(q.description.size() * 2);
  for (unsigned char const byte : q.description) {
    hex += digits[byte >> 4];
    hex += digits[byte & 15];
  }
  auto const sql = duckdb::StringUtil::Replace(
    duckdb::StringUtil::Replace(q.settings.use_plan_sql, "{query}", std::to_string(q.number)),
    "{description}",
    "from_hex('" + hex + "')");
  // The statement's timeout counts for these calls too.
  auto const timeout = std::chrono::seconds(q.settings.timeout_s);
  auto patience      = std::chrono::milliseconds{10s};
  if (q.settings.timeout_s != 0) {
    // Rounded up: a call that got no answer in that time ends at or after the timeout.
    patience = std::clamp(
      std::chrono::ceil<std::chrono::milliseconds>(timeout - (steady_clock::now() - q.started)),
      std::chrono::milliseconds{1},
      patience);
  }
  // Each call's answer is why the worker did not take the description; empty if it did. A
  // worker that took it says which query it keeps the plan for, and how many bytes of it: that
  // is stored, not built.
  std::vector<std::future<std::string>> calls;
  // The read is not sent while it waits here, so it excuses no worker's missed health call.
  struct waiting {
    gateway_state& gateway;
    explicit waiting(gateway_state& g) : gateway(g) { set(true); }
    ~waiting() { set(false); }
    void set(bool value)
    {
      std::lock_guard lock{gateway.state_mutex_};
      gateway.giving_plan_ = value;
    }
  };
  std::optional<waiting> gives{std::in_place, *this};
  for (uint32_t i = 0; i < workers_.size(); ++i) {
    calls.push_back(std::async(std::launch::async, [this, i, &sql, patience, &q] {
      std::string why;
      // A health call that got no answer has the session until it returns: the worker may only
      // have been slow for that call, so this one waits its own time for it.
      auto const answer =
        control_call(i, sql, patience, why, &worker::control, /*waits_out_silence=*/true);
      if (!answer || answer->HasError()) { return answer ? answer->GetError() : why; }
      return not_stored(*answer, q.number, q.description.size());
    }));
  }
  std::optional<uint32_t> refused;
  std::string reason;
  for (uint32_t i = 0; i < calls.size(); ++i) {
    auto why = calls[i].get();
    if (why.empty() || refused) { continue; }
    refused = i;
    reason  = std::move(why);
  }
  gives.reset();
  // While the workers were given the description.
  if (auto stopped = stopped_before_send(q, watch); stopped.error) { return stopped; }
  // Told as a round of health calls tells it: a worker that refused, or only answered late, is
  // still there.
  bool const gone = refused && (worker_unreachable(reason) || !still_there(*refused, 2s));
  std::lock_guard lock{state_mutex_};
  if (!refused) {
    q.shared_plan = true;
    return {};
  }
  auto const who = "worker " + std::to_string(*refused);
  // A worker that is gone is lost, as when the read loses it while it runs: a read runs again.
  if (gone) {
    last_errors_[workers_[*refused].name] =
      "lost in query " + std::to_string(q.number) + ": " + reason;
    fail_locked("query " + std::to_string(q.number) + ": lost " + who + " (" + reason + ")" +
                restarts);
    return {failure::worker_lost, io(reason_)};
  }
  // The read is not sent: the workers that took the description would follow it, and this one
  // would plan alone. A worker drops a description when it plans a later query.
  return {failure::statement_error,
          io(no_shared_plan(q.number, who + " did not take worker 0's plan: " + reason))};
}

verdict gateway_state::stopped_before_send(query const& q, chunk_sink& watch)
{
  auto const io = [](std::string const& message) {
    return duckdb::ErrorData(duckdb::ExceptionType::IO, message);
  };
  if (watch.closed()) {
    return {failure::cancelled, io("interrupted; the statement was not sent to the workers")};
  }
  if (q.settings.timeout_s != 0 &&
      steady_clock::now() - q.started >= std::chrono::seconds(q.settings.timeout_s)) {
    return {failure::cancelled,
            io("timed out after " + std::to_string(q.settings.timeout_s) +
               " s; the statement was not sent to the workers")};
  }
  std::lock_guard lock{state_mutex_};
  // The monitor lost a worker after the workers were made ready. Its cancel found no statement
  // to stop, and no other follows, so a read would wait for the lost worker.
  if (state_ == cluster_state::failed) { return {failure::worker_lost, io(reason_)}; }
  return {};
}

run_outcome gateway_state::dispatch(query& q, chunk_sink& out)
{
  {
    std::lock_guard lock{state_mutex_};
    sent_ = true;
  }
  try {
    auto ran = dispatcher_->run(q, workers_, out);
    if (!ran.broken.empty()) {
      std::lock_guard lock{state_mutex_};
      fail_locked(ran.broken);
    }
    return ran;
  } catch (...) {
    // Some workers already run the statement and the others never will.
    std::lock_guard lock{state_mutex_};
    fail_locked(
      "could not start the statement on every worker, so the gateway restarts the workers "
      "before the next statement");
    throw;
  }
}

verdict gateway_state::classify(run_outcome const& ran, query const& q, bool changes)
{
  auto const& outcomes = ran.workers;
  auto const prefix    = "query " + std::to_string(q.number) + ": ";
  std::vector<std::optional<duckdb::ErrorData>> errors(outcomes.size());
  std::size_t failures = 0;
  std::string failed_workers;
  std::set<uint32_t> lost;
  // A round of health calls found a worker lost, and cancelled the query for it.
  bool watched   = false;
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
    watched = !lost_.empty();
    lost.insert(lost_.begin(), lost_.end());
    for (auto const i : lost) {
      last_errors_[workers_[i].name] =
        "lost in query " + std::to_string(q.number) + ": " +
        (errors[i] ? errors[i]->RawMessage() : std::string{"the process exited"});
    }
  }
  auto const numbers = [](auto const& workers) {
    std::string list;
    for (auto const i : workers) {
      list += (list.empty() ? "" : ", ") + std::to_string(i);
    }
    return list;
  };
  // Fail-stop, in order: a killed worker, a lost one, a broken exchange, then a state change only
  // some workers made. Each leaves the workers out of step.
  auto why = failure::none;
  std::string fatal;
  if (watched) {
    why   = failure::worker_lost;
    fatal = prefix + "lost worker " + numbers(lost) + " (" + failed_workers + ")";
  } else if (!ran.killed.empty()) {
    why   = failure::cancelled;
    fatal = prefix + ran.cancelled + "; worker " + numbers(ran.killed) + " did not stop within " +
            std::to_string(q.settings.grace_s) + " s of the cancel";
  } else if (!lost.empty()) {
    why   = failure::worker_lost;
    fatal = prefix + "lost worker " + numbers(lost) + " (" + failed_workers + ")";
  } else if (transport) {
    why   = failure::worker_lost;
    fatal = prefix + "the exchange between the workers failed (" + failed_workers + ")";
  } else if (failures != 0 && failures != outcomes.size() && changes) {
    why = failure::partial_change;
    fatal =
      prefix + "the workers disagree on a statement that changes state (" + failed_workers + ")";
  }
  auto const io = [](std::string const& message) {
    return duckdb::ErrorData(duckdb::ExceptionType::IO, message);
  };
  if (!fatal.empty()) {
    std::lock_guard lock{state_mutex_};
    fail_locked(fatal + ", so the gateway restarts the workers before the next statement");
    return {why, io(reason_)};
  }
  if (!ran.cancelled.empty() && failures != 0) {
    return {failure::cancelled, io(ran.cancelled + "; cancelled on every worker")};
  }
  if (failures == outcomes.size()) { return {failure::statement_error, root_cause(errors)}; }
  if (failures != 0) {
    // A read changes nothing, and every worker has retired the query: the workers keep serving.
    return {failure::statement_error, io(prefix + "the workers disagree (" + failed_workers + ")")};
  }
  return {};
}

void gateway_state::log_change(ClientContext& context, std::string const& sql, bool logged)
{
  bool const secret = logged && holds_credentials(sql);
  auto const file   = ddl_file(context);
  std::vector<log_entry> log;
  {
    std::lock_guard lock{state_mutex_};
    // Every worker made the change, so the restart replays it.
    if (!logged && state_ == cluster_state::failed) { throw IOException(reason_); }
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
}

verdict gateway_state::run_locked(ClientContext& context, query& q, bool replay, chunk_sink& out)
{
  // No workers run: the gateway answers a client's ATTACH from its own catalog, so that a node
  // can attach to register its worker, and attaching starts no workers.
  if (!replay && answer_from_gateway(q.sql, out)) { return {}; }
  make_ready(context, replay);
  if (!replay) {
    std::optional<std::tuple<uint32_t, int, std::chrono::milliseconds>> armed;
    {
      std::lock_guard lock{state_mutex_};
      armed = std::exchange(armed_signal_, std::nullopt);
    }
    if (armed) { signal_worker(std::get<0>(*armed), std::get<1>(*armed), std::get<2>(*armed)); }
  }
  {
    std::lock_guard lock{state_mutex_};
    q.number          = ++query_id_;
    running_query_id_ = q.number;
  }
  q.settings               = run_settings_of(context);
  q.settings.sirius_worker = !options_.sirius_extension.empty();
  q.settings.on_cpu        = q.settings.sirius_worker && reads_only_catalog(q.sql);
  // A worker without Sirius has no sirius_worker_cancel, and one that is not sent the query's
  // number has no statement that the cancel could name.
  bool const numbered = q.settings.sirius_worker && !q.settings.number_setting.empty();
  if (q.settings.cancel_sql == "auto") {
    q.settings.cancel_sql = numbered ? "CALL sirius_worker_cancel({query})" : "";
  }
  // Nor has it a plan to describe, or a number to keep one for.
  if (q.settings.describe_sql == "auto") {
    q.settings.describe_sql =
      numbered ? "SELECT description FROM sirius_worker_describe({sql})" : "";
  }
  q.begin_attempt();
  struct on_workers {
    gateway_state& gateway;
    on_workers(gateway_state& g, query& q) : gateway(g)
    {
      std::lock_guard lock{gateway.state_mutex_};
      gateway.running_ = &q;
      gateway.calls_->forget_cancel();
    }
    ~on_workers()
    {
      std::lock_guard lock{gateway.state_mutex_};
      gateway.running_ = nullptr;
      // The next send may be the session setup of a restart, which the cancel is not for.
      gateway.calls_->forget_cancel();
    }
  };
  bool const changes = q.planned ? !q.planned->read_only : changes_state(q.sql);
  // One worker decides the plan of a read, and the others build it: no worker decides a plan of
  // its own, and they compare what they built before any of them runs.
  bool const shares = q.coordinated && !changes && is_select(q.sql) && !reads_only_catalog(q.sql) &&
                      workers_.size() > 1 && !q.settings.describe_sql.empty() &&
                      !q.settings.use_plan_sql.empty() && !q.settings.number_setting.empty();
  q.shared_plan = false;
  // One deadline for the statement: a read that runs again has the time that is left of its
  // timeout, not a new one.
  if (q.attempts() == 1) { q.started = steady_clock::now(); }
  run_outcome ran;
  {
    on_workers shown{*this, q};
    if (auto stopped = await_closed_result(std::chrono::seconds(q.settings.grace_s));
        stopped.error) {
      return stopped;
    }
    // The wait above takes time of the statement.
    if (auto stopped = stopped_before_send(q, out); stopped.error) { return stopped; }
    if (shares) {
      if (auto stopped = share_plan(q, out); stopped.error) { return stopped; }
    }
    q.telemetry.executing();
    ran = dispatch(q, out);
  }
  auto const io = [](std::string const& message) {
    return duckdb::ErrorData(duckdb::ExceptionType::IO, message);
  };
  if (auto failed = classify(ran, q, replay || changes); failed.error) { return failed; }
  // A worker that could not turn GPU execution on again after a catalog read is unfit, as after a
  // describe: the read runs again on restarted workers.
  if (!ran.broken.empty() && !replay && !changes) {
    std::lock_guard lock{state_mutex_};
    return {failure::worker_lost, io(reason_)};
  }
  // Worker 0 answered a passed-on read before its cancel reached it. Its rows can stop at any
  // point, so they are not handed on.
  if (out.lazy() && !changes && !ran.cancelled.empty()) {
    return {failure::cancelled, io(ran.cancelled + "; cancelled on every worker")};
  }
  log_change(context, q.sql, !replay && changes);
  return {};
}

std::unique_ptr<duckdb::QueryResult> gateway_state::control_call(
  uint32_t index,
  std::string const& sql,
  std::chrono::milliseconds patience,
  std::string& why,
  std::shared_ptr<control_session> worker::* which,
  bool waits_out_silence)
{
  std::shared_ptr<control_session> session;
  std::string attach;
  bool gpu = false;
  {
    std::lock_guard lock{state_mutex_};
    if (index >= workers_.size() || !workers_[index].channel) {
      why = "no worker " + std::to_string(index) + " runs";
      return nullptr;
    }
    auto& r    = workers_[index];
    auto& kept = r.*which;
    if (!kept) {
      kept = std::make_shared<control_session>();
      kept->catalog =
        "sirius_control_" + std::to_string(index) + "_" + std::to_string(control_serial_++);
    }
    session = kept;
    attach =
      "ATTACH " + KeywordHelper::WriteQuoted(r.uri) + " AS " + session->catalog + " (TOKEN " +
      KeywordHelper::WriteQuoted(r.token) +
      (r.fingerprint.empty() ? std::string{}
                             : ", SSL_FINGERPRINT " + KeywordHelper::WriteQuoted(r.fingerprint)) +
      ")";
    gpu = !options_.sirius_extension.empty();
  }
  auto const deadline = steady_clock::now() + patience;
  auto const in_time  = "no answer within " + std::to_string(patience.count()) + " ms";
  uint64_t mine       = 0;
  // The session's one call at a time. After a call that got no answer, none starts until that
  // one returns: a worker that stays silent keeps one thread, and its callers do not wait.
  {
    std::unique_lock lock{session->mutex};
    session->returned.wait_until(
      lock, deadline, [&] { return !session->calling || (session->silent && !waits_out_silence); });
    if (session->calling) {
      why = session->silent ? "no answer to an earlier call, which has not returned" : in_time;
      return nullptr;
    }
    session->calling = true;
    mine             = ++session->calls;
  }
  auto const release = [session] {
    {
      std::lock_guard lock{session->mutex};
      session->calling = session->silent = false;
    }
    session->returned.notify_all();
  };
  std::optional<call_answer> answer;
  try {
    answer = answer_by(deadline, [&db = db_, session, attach, gpu, sql, release] {
      call_answer left;
      try {
        if (!session->connection) {
          Connection admin{db};
          auto connection = std::make_shared<Connection>(db);
          auto opened     = admin.Query(attach);
          if (!opened->HasError()) { opened = connection->Query("CONNECT " + session->catalog); }
          if (!opened->HasError() && gpu) {
            opened = connection->Query("SET gpu_execution = false");
          }
          if (opened->HasError()) {
            left.error = opened->GetError();
            connection.reset();
            admin.Query("DETACH DATABASE IF EXISTS " + session->catalog);
          } else {
            session->connection = std::move(connection);
            auto id             = admin.Query("SELECT quack_connection_id(" +
                                  KeywordHelper::WriteQuoted(session->catalog) + ")");
            if (!id->HasError()) {
              auto const row = id->Fetch();
              std::lock_guard lock{session->mutex};
              if (row && row->size() > 0) { session->quack_id = row->GetValue(0, 0).ToString(); }
            }
          }
        }
        if (session->connection) { left.result = session->connection->Query(sql); }
      } catch (std::exception& e) {
        left.error = duckdb::ErrorData(e).RawMessage();
      }
      release();
      return left;
    });
  } catch (...) {  // no thread
    release();
    throw;
  }
  if (answer) {
    why = answer->error;
    return std::move(answer->result);
  }
  {
    // The call may have returned since, and another may have the session: that one is not silent.
    std::lock_guard lock{session->mutex};
    if (session->calling && session->calls == mine) { session->silent = true; }
  }
  // The callers that wait for this call give up now.
  session->returned.notify_all();
  why = in_time;
  return nullptr;
}

void gateway_state::check_workers(std::string const& sql,
                                  std::chrono::milliseconds patience,
                                  std::chrono::seconds lost_after)
{
  std::vector<std::pair<uint32_t, std::string>> names;
  uint64_t stops = 0;
  {
    std::lock_guard lock{state_mutex_};
    if (state_ != cluster_state::ready) { return; }
    stops = stops_;
    for (auto const& r : workers_) {
      names.emplace_back(r.index, r.name);
    }
  }
  for (auto const& [index, name] : names) {
    std::string why;
    auto answer    = control_call(index, sql, patience, why);
    auto const now = steady_clock::now();
    uint64_t query = 0;
    std::string boot;
    bool answered = answer != nullptr;
    if (answer && answer->HasError()) {
      why = answer->GetErrorObject().RawMessage();
      // Not an answer of the worker: the session behind the call is gone.
      answered = !worker_unreachable(why);
    } else if (answer) {
      // A health statement of the operator's whose columns do not convert fails this call only:
      // the worker answered, and the round goes on to the others.
      try {
        auto const& columns = answer->GetNames();
        auto const chunk    = answer->Fetch();
        for (duckdb::idx_t c = 0; chunk && chunk->size() > 0 && c < columns.size(); ++c) {
          if (chunk->GetValue(c, 0).IsNull()) { continue; }
          if (columns[c].GetIdentifierName() == "query") {
            query = chunk->GetValue(c, 0).GetValue<uint64_t>();
          } else if (columns[c].GetIdentifierName() == "boot_id") {
            boot = chunk->GetValue(c, 0).ToString();
          }
        }
      } catch (std::exception& e) {
        why = duckdb::ErrorData(e).RawMessage();
      }
    }
    // No answer: a worker that is still there is busy, not gone. Asked outside the lock.
    bool const gone = !answered && (worker_unreachable(why) || !still_there(index, patience));
    // Written to the gateway's stderr once the lock is released.
    struct note {
      std::string line;
      ~note()
      {
        if (!line.empty()) { std::fprintf(stderr, "sirius_gateway: %s\n", line.c_str()); }
      }
    } said;
    std::lock_guard lock{state_mutex_};
    // The workers stopped or restarted meanwhile: the answers are of the old ones.
    if (state_ != cluster_state::ready || stops_ != stops || index >= workers_.size() ||
        workers_[index].name != name) {
      return;
    }
    auto const known = health_.find(name) != health_.end();
    auto& kept       = health_[name];
    if (!known) { kept.answered = now; }
    kept.query = query;
    // A registered worker that its launcher restarted answers on the same port, as a process that
    // has none of what the gateway's sessions set, and no place among the other workers' peers.
    auto const* spec = workers_[index].registered ? find_registered(name) : nullptr;
    // The id it joined with is from sirius_gateway_worker_boot_id_sql, and this one from the
    // health call: a pair that never agreed is two kinds of id, not two processes.
    kept.paired          = kept.paired || (spec && boot == spec->boot_id);
    bool const restarted = spec && kept.paired && !boot.empty() && boot != spec->boot_id;
    auto const silent    = std::chrono::duration_cast<std::chrono::seconds>(now - kept.answered);
    if (answered) {
      if (std::exchange(kept.late, false)) {
        said.line = "worker " + std::to_string(index) + " answers again after " +
                    std::to_string(silent.count()) + " s";
      }
      kept.answered = now;
      kept.text     = restarted     ? "restarted: another process than the one that joined"
                      : why.empty() ? "ok"
                                    : "the health call failed: " + why;
      if (!restarted || lost_after.count() == 0) { continue; }
    } else {
      // A worker whose port still takes a connection is late, not gone.
      kept.text =
        gone ? "no answer: " + why : "late: no answer for " + std::to_string(silent.count()) + " s";
      // A statement runs until its turn ends: worker 0 may still compute a result that is passed
      // on, which running_ does not tell. Not a read that waits for a worker to take the plan:
      // it keeps no worker busy, and reads that keep arriving would excuse a worker that
      // gives no answer for ever.
      bool const busy = running_query_id_ != 0 && !giving_plan_;
      if (busy) { kept.excused = now; }
      // The statement timeout bounds a statement. The health timeout bounds an idle worker, and
      // counts no time before the last round that a statement saw, or before the last turn ended.
      if (lost_after.count() == 0 ||
          (!gone &&
           (busy || now - std::max({kept.answered, kept.excused, turn_ended_}) < lost_after))) {
        if (!gone && !std::exchange(kept.late, true)) {
          said.line =
            "worker " + std::to_string(index) + " is " + kept.text +
            (busy ? "; query " + std::to_string(running_query_id_) + " continues" : std::string{});
        }
        continue;
      }
    }
    auto const what = "worker " + std::to_string(index) + " (" + name + ") " +
                      (restarted ? "restarted: its process " + boot +
                                     " is not the one that joined, " + spec->boot_id
                                 : "does not answer its health call (" + why + ")");
    last_errors_[name] = "lost: " + what;
    lost_.insert(index);
    fail_locked(what + ", so the gateway restarts the workers before the next statement");
    // As after a cancel that a worker ignores: a spawned worker's process is the gateway's own,
    // and one that does not answer would hold up the restart as well.
    if (workers_[index].pid > 0) { kill(workers_[index].pid, SIGKILL); }
    if (running_) { dispatcher_->cancel(*running_, workers_); }
    return;
  }
}

bool gateway_state::still_there(uint32_t index, std::chrono::milliseconds patience)
{
  std::string host;
  uint32_t port = 0;
  {
    std::lock_guard lock{state_mutex_};
    if (index >= workers_.size()) { return false; }
    auto& r = workers_[index];
    if (!r.registered) { return !worker_exited(r); }
    host = r.quack_host;
    port = r.quack_port;
  }
  return accepts_connections(host, port, patience);
}

bool gateway_state::lost(uint32_t index)
{
  std::lock_guard lock{state_mutex_};
  return lost_.count(index) != 0;
}

std::shared_ptr<worker_result> gateway_state::read_catalog(ClientContext& context,
                                                           std::string const& sql)
{
  uint64_t stops = 0;
  {
    std::lock_guard lock{state_mutex_};
    if (state_ != cluster_state::ready || workers_.empty() || replaying_) { return nullptr; }
    stops = stops_;
  }
  // Within the statement's timeout, and no longer once the client left.
  auto const timeout  = run_settings_of(context).timeout_s;
  auto const patience = timeout != 0
                          ? std::min<std::chrono::milliseconds>(10s, std::chrono::seconds(timeout))
                          : std::chrono::milliseconds{10s};
  std::string why;
  auto read = control_call(0, sql, patience, why, &worker::reads);
  // A read that gave no answer still runs on worker 0, where neither the statement's timeout
  // nor its client's cancel reaches that session: it is cancelled here. The statement runs
  // again through the turn.
  if (!read) {
    std::shared_ptr<control_session> session;
    {
      std::lock_guard lock{state_mutex_};
      if (!workers_.empty()) { session = workers_[0].reads; }
    }
    std::string id;
    if (session) {
      std::lock_guard lock{session->mutex};
      if (session->calling) { id = session->quack_id; }
    }
    if (!id.empty()) {
      // A cancel to a worker that does not answer blocks, so it has a thread of its own.
      answer_by(steady_clock::now() + 2s, [&db = db_, catalog = session->catalog, id] {
        Connection admin{db};
        admin.Query("FROM quack_cancel(" + KeywordHelper::WriteQuoted(catalog) + ", " +
                    KeywordHelper::WriteQuoted(id) + ")");
        return call_answer{};
      });
    }
  }
  if (context.IsInterrupted()) { throw duckdb::InterruptException(); }
  // An error is left to the turn's way, which reports it as the workers give it.
  if (!read || read->HasError()) { return nullptr; }
  {
    // The workers stopped meanwhile: the answer may be of a worker 0 that replays the log.
    std::lock_guard lock{state_mutex_};
    if (stops_ != stops) { return nullptr; }
  }
  client_sink out{context};
  out.take(std::move(read));
  return out.result;
}

verdict gateway_state::stream_broke(query const& q, duckdb::ErrorData const& error)
{
  run_outcome ran;
  ran.workers.resize(workers_.size());
  ran.workers[0].error = error;
  return classify(ran, q, false);
}

run_settings run_settings_of(ClientContext& context)
{
  // Clamped to a year, as sirius_gateway_join_wait is: a larger value overflows the time
  // arithmetic.
  constexpr uint64_t year = 365ULL * 24 * 3600;
  run_settings settings;
  settings.timeout_s = std::min<uint64_t>(
    std::stoull(setting(context, "sirius_gateway_statement_timeout", "3600")), year);
  settings.grace_s =
    std::min<uint64_t>(std::stoull(setting(context, "sirius_gateway_cancel_grace", "30")), year);
  settings.number_setting =
    setting(context, "sirius_gateway_query_id_setting", "sirius_distributed_query_id");
  settings.read_retries = std::stoull(setting(context, "sirius_gateway_read_retries", "1"));
  settings.cancel_sql   = setting(context, "sirius_gateway_worker_cancel_sql", "auto");
  settings.describe_sql = setting(context, "sirius_gateway_worker_describe_sql", "auto");
  settings.use_plan_sql = setting(context,
                                  "sirius_gateway_worker_use_plan_sql",
                                  "CALL sirius_worker_use_plan({query}, {description})");
  return settings;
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

void gateway_state::signal_worker(uint32_t index,
                                  int signal,
                                  std::chrono::milliseconds resume_after)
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
  if (resume_after.count() > 0) {
    std::thread([pid = process->pid, resume_after] {
      std::this_thread::sleep_for(resume_after);
      kill(pid, SIGCONT);
    }).detach();
  }
  // A killed worker is gone before this returns, so the next statement finds it gone.
  for (int i = 0; signal == SIGKILL && i < 500 && !worker_exited(*process); ++i) {
    std::this_thread::sleep_for(10ms);
  }
}

void gateway_state::signal_worker_at_next_statement(uint32_t index,
                                                    int signal,
                                                    std::chrono::milliseconds resume_after)
{
  std::lock_guard lock{state_mutex_};
  armed_signal_ = std::tuple{index, signal, resume_after};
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
    if (auto const it = health_.find(r.name); it != health_.end()) {
      rows.back().health       = it->second.text;
      rows.back().worker_query = it->second.query;
    }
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

gateway_state::log_view gateway_state::ddl_log_from(log_position seen)
{
  std::lock_guard lock{state_mutex_};
  auto const from =
    seen.generation == log_generation_ ? std::min(seen.entries, ddl_log_.size()) : 0;
  return {{log_generation_, ddl_log_.size()},
          {ddl_log_.begin() + static_cast<std::ptrdiff_t>(from), ddl_log_.end()},
          options_.worker_init};
}

log_position gateway_state::ddl_log_end()
{
  std::lock_guard lock{state_mutex_};
  return {log_generation_, ddl_log_.size()};
}

bool gateway_state::never_started()
{
  std::lock_guard lock{state_mutex_};
  // read_settings always sets log_dir.
  return options_.log_dir.empty();
}

}  // namespace sirius_gateway
