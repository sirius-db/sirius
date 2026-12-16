#include "coordinator.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/main/query_result_stream.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <utility>

namespace sirius_gateway {

using std::chrono::steady_clock;
using namespace std::chrono_literals;

char const* to_string(phase at)
{
  switch (at) {
    case phase::received: return "received";
    case phase::bound: return "bound";
    case phase::queued: return "queued";
    case phase::running: return "running";
    case phase::done: return "done";
    case phase::failed: return "failed";
    case phase::cancelled: return "cancelled";
  }
  return "unknown";
}

void client_sink::take(std::unique_ptr<duckdb::QueryResult> taken)
{
  result        = std::make_shared<worker_result>();
  result->types = taken->GetTypes();
  for (auto const& name : taken->GetNames()) {
    result->names.push_back(name.GetIdentifierName());
  }
  while (auto chunk = taken->Fetch()) {
    if (chunk->size() > 0) { result->chunks.push_back(std::move(chunk)); }
  }
}

bool client_sink::closed() { return context_.IsInterrupted(); }

void whole_result::open(duckdb::ClientContext&) { offset_ = 0; }

void whole_result::next(duckdb::ClientContext&, duckdb::DataChunk& out)
{
  if (offset_ < result_->chunks.size()) { out.Reference(*result_->chunks[offset_++]); }
}

/// Shows the statement in queries() from its arrival: among the live ones until it ends, then
/// among the ended ones.
class coordinator::record {
 public:
  record(coordinator& owner, query& q) : owner_(owner), q_(q), changes_(changes_state(q.sql))
  {
    std::lock_guard lock{owner_.mutex_};
    arrival_ = owner_.arrivals_++;
    owner_.live_.emplace(arrival_, row());
  }
  /// A statement that is dropped before its end: the client left a result that it had not read.
  ~record() { end(failure::cancelled); }

  void move(phase at)
  {
    switch (at) {
      case phase::bound: q_.telemetry.bound(); break;
      case phase::queued: q_.telemetry.queued(); break;
      case phase::running: q_.telemetry.running(); break;
      default: break;  // Creation and end() own the initial and terminal events.
    }
    q_.at = at;
    std::lock_guard lock{owner_.mutex_};
    owner_.live_[arrival_] = row();
  }

  /// The statement's end; a second end changes nothing.
  void end(failure why)
  {
    if (ended_) { return; }
    q_.telemetry.finished(why == failure::none);
    ended_                     = true;
    q_.why                     = why;
    q_.at                      = why == failure::none        ? phase::done
                                 : why == failure::cancelled ? phase::cancelled
                                                             : phase::failed;
    constexpr std::size_t kept = 32;
    std::lock_guard lock{owner_.mutex_};
    owner_.live_.erase(arrival_);
    try {
      owner_.ended_.push_front(row());
      if (owner_.ended_.size() > kept) { owner_.ended_.pop_back(); }
    } catch (std::exception&) {  // no memory for the history: the statement has ended all the same
    }
  }

  /// Whether a statement that arrived before this one, and has not ended, may change what this
  /// one binds to.
  bool behind_a_change() const
  {
    std::lock_guard lock{owner_.mutex_};
    return std::any_of(owner_.live_.begin(), owner_.live_.find(arrival_), [](auto const& ahead) {
      return ahead.second.changes;
    });
  }

 private:
  query_status row() const
  {
    return {q_.number,
            q_.at,
            q_.attempts(),
            q_.why,
            q_.sql,
            q_.unbound,
            changes_,
            q_.shared_plan,
            q_.error};
  }

  coordinator& owner_;
  query& q_;
  bool changes_;
  bool ended_            = false;
  std::uint64_t arrival_ = 0;
};

/// A statement from accept() to its end. A read that the gateway planned outlives accept(): it
/// runs when its result is opened, is the sink of its own run, and holds the turn until its rows
/// are read.
class coordinator::accepted final : public statement, private chunk_sink {
 public:
  accepted(coordinator& owner, query q)
    : owner_(owner), q_(std::move(q)), shown_(owner, q_)
  {
    q_.coordinated = true;
  }
  ~accepted() override { finish(failure::cancelled); }

  /// Binds and plans the statement, and runs it unless it is a read that can wait for open().
  /// @return Its whole result if it ran; null if it waits.
  std::shared_ptr<worker_result> admit(duckdb::ClientContext& context)
  {
    std::shared_ptr<worker_result> whole;
    guarded([&] {
      refuse_several_statements(q_.sql);
      // A statement ahead may define what this one lacks, so only the turn can tell. Asked
      // before the bind: a statement that ends between the two has changed what the bind saw.
      bool const behind = shown_.behind_a_change();
      refusal_          = bind();
      // A catalog read needs no turn: worker 0 answers it beside the statement that runs. Not
      // one that the bind shows to change state, such as a nextval(): every worker runs that. Nor
      // one that did not bind, since the copy cannot tell what it changes, but for a plain read
      // of sirius_worker_info(), which the copy does not have.
      bool touches        = false;
      bool const harmless = q_.planned ? q_.planned->read_only : reads_only_worker_info(q_.sql);
      if (harmless && reads_only_catalog(q_.sql, &touches) && touches) {
        if ((whole = owner_.gateway_.read_catalog(context, q_.sql))) {
          finish(failure::none);
          return;
        }
      }
      if (refusal_ && !behind) { refusal_->Throw(); }
      // A statement that changes state must run to its end whatever the client does with its
      // result, and a catalog read may run with GPU execution off, which is turned on again
      // on the same session. A NULL type is one the gateway cannot know: a variable that only
      // the workers have set.
      streamed_ = !refusal_ && q_.planned && q_.planned->read_only && q_.planned->returns_rows &&
                  !reads_only_catalog(q_.sql) &&
                  std::none_of(q_.planned->types.begin(), q_.planned->types.end(), [](auto& type) {
                    return type.id() == duckdb::LogicalTypeId::SQLNULL;
                  });
      if (streamed_) {
        types_ = q_.planned->types;
        names_ = q_.planned->names;
        return;
      }
      client_sink out{context};
      run(context, out);
      finish(failure::none);
      whole = std::move(out.result);
    });
    return whole;
  }

  duckdb::vector<duckdb::LogicalType> const& types() const override { return types_; }
  std::vector<std::string> const& names() const override { return names_; }

  void open(duckdb::ClientContext& context) override
  {
    if (opened_) {
      throw duckdb::InvalidInputException(
        "this result was read already: the gateway passes it on as worker 0 sends it, and "
        "keeps no copy");
    }
    opened_ = true;
    guarded([&] {
      client_ = &context;
      run(context, *this);
      if (!rows_) {
        fail(failure::statement_error,
             duckdb::ErrorData(duckdb::IOException(
               "query %d: worker 0's result cannot be read: %s", q_.number, stream_open_error_)));
      }
      if (rows_->ColumnCount() != types_.size()) {
        fail(failure::statement_error,
             duckdb::ErrorData(duckdb::IOException(
               "query %d: worker 0 returned %d columns where the gateway planned %d: the "
               "gateway's copy of the catalog is not the workers'",
               q_.number,
               rows_->ColumnCount(),
               types_.size())));
      }
      // The client was told the copy's names and types, and worker 0's must be those. The copy
      // can lack a table or a variable of the workers; a type that it then only guessed is not
      // one to cast to, since a cast can round or cut. Quack numbers a name that repeats, so the
      // planned names are numbered the same way.
      duckdb::vector<std::string> planned(names_.begin(), names_.end());
      duckdb::QueryResult::DeduplicateColumns(planned);
      for (duckdb::idx_t column = 0; column < types_.size(); ++column) {
        auto const& sent = rows_->GetTypes()[column];
        auto const& name = rows_->ColumnName(column).GetIdentifierName();
        if (duckdb::StringUtil::CIEquals(name, planned[column]) && sent == types_[column]) {
          continue;
        }
        fail(failure::statement_error,
             duckdb::ErrorData(duckdb::IOException(
               "query %d: worker 0 returned column %d as %s where the gateway planned %s %s: the "
               "gateway's copy of the catalog is not the workers'. A cast of the column in the "
               "statement gives it one type on both",
               q_.number,
               column + 1,
               name + " " + sent.ToString(),
               names_[column],
               types_[column].ToString())));
      }
      q_.telemetry.streaming();
      // The run's own cancel ladder has ended: from here the monitor watches the result too.
      std::lock_guard lock{owner_.reading_mutex_};
      owner_.reading_ = this;
    });
  }

  void next(duckdb::ClientContext& context, duckdb::DataChunk& out) override
  {
    guarded([&] {
      for (std::chrono::microseconds wait = 50us;;) {
        // On a reference of its own: the monitor may end the result meanwhile.
        std::shared_ptr<stream> rows;
        {
          std::lock_guard lock{mutex_};
          if (stopped_) { stopped_->Throw(); }
          rows = rows_;
        }
        if (!rows) { return; }
        duckdb::unique_ptr<duckdb::DataChunk> chunk;
        auto const state = rows->TryFetch(chunk);
        // No chunk yet: a task of the result runs here, so that the read does not wait for a
        // thread of the gateway's scheduler.
        auto const ran = duckdb::IsObservable(state) ? state : rows->ExecuteTask();
        std::optional<duckdb::ErrorData> error;
        if (state == duckdb::QueryResultState::EXECUTION_ERROR) { error = rows->GetErrorObject(); }
        {
          std::lock_guard lock{mutex_};
          if (rows_ == rows) { rows.reset(); }
        }
        // Left only if the monitor ended the result meanwhile: this reference then closes it.
        close_apart(std::move(rows));
        if (state == duckdb::QueryResultState::READY) {
          if (chunk->size() == 0) { continue; }
          out.Move(*chunk);
          return;
        }
        if (state == duckdb::QueryResultState::FINISHED) {
          finish(failure::none);
          return;
        }
        if (state == duckdb::QueryResultState::EXECUTION_ERROR) {
          verdict broke;
          {
            // The verdict is the turn's holder's to give, and the monitor may have ended that.
            std::lock_guard lock{mutex_};
            if (!turn_) { continue; }
            broke = owner_.gateway_.stream_broke(q_, *error);
          }
          fail(broke.why, *broke.error);
        }
        // No chunk yet. The run's own cancel ladder has ended, so the client is watched here.
        if (context.IsInterrupted()) { throw duckdb::InterruptException(); }
        end_if_overdue();
        if (ran == duckdb::QueryResultState::BLOCKED ||
            ran == duckdb::QueryResultState::NO_TASKS_AVAILABLE) {
          std::this_thread::sleep_for(wait);
          wait = std::min<std::chrono::microseconds>(wait * 2, 5ms);
        }
      }
    });
  }

  void close() override
  {
    if (opened_) { finish(failure::cancelled); }
  }

  /// Ends a result that lost worker 0, or that is still open past the statement's deadline: the
  /// next read of it throws why. By the reader, and by the monitor, for a client that stopped
  /// reading and so holds the turn.
  void end_if_overdue()
  {
    auto const io = [](std::string const& message) {
      return duckdb::ErrorData(duckdb::ExceptionType::IO, message);
    };
    if (owner_.gateway_.lost(0)) {
      end(failure::worker_lost,
          io(duckdb::StringUtil::Format("query %d: lost worker 0 while its result was read",
                                        q_.number)));
    } else if (q_.settings.timeout_s != 0 &&
               steady_clock::now() - q_.started > std::chrono::seconds(q_.settings.timeout_s)) {
      end(failure::cancelled,
          io(duckdb::StringUtil::Format("query %d: timed out after %d s, while its result was read",
                                        q_.number,
                                        q_.settings.timeout_s)));
    }
  }

 private:
  bool lazy() const override { return true; }
  void take(std::unique_ptr<duckdb::QueryResult> result) override
  {
    // A run that lost a worker after worker 0 answered left its result here.
    close_apart(std::move(rows_));
    try {
      rows_ = std::make_shared<stream>(duckdb::unique_ptr<duckdb::QueryResult>(result.release()));
    } catch (std::exception& e) {
      stream_open_error_ = duckdb::ErrorData(e).RawMessage();
    }
  }
  bool closed() override { return client_->IsInterrupted(); }

  /// Binds the statement as the DDL log now stands, and plans it if it binds.
  /// @return The error, if the statement is one that every worker would refuse.
  std::optional<duckdb::ErrorData> bind()
  {
    auto found = owner_.bind(q_.sql, stood_);
    q_.planned.reset();
    q_.unbound = found.error ? found.error->Message() : std::string{};
    if (found.bound) {
      q_.planned = plan(std::move(*found.bound), q_.sql);
      shown_.move(phase::bound);
    }
    return found.refuses ? std::move(found.error) : std::nullopt;
  }

  /// Queues the statement, takes the turn and runs it on the workers; throws its error.
  void run(duckdb::ClientContext& context, chunk_sink& out)
  {
    owner_.gateway_.wait_for_workers(context, q_.sql);
    shown_.move(phase::queued);
    turn_ = std::make_unique<gateway_state::turn>(owner_.gateway_, context);
    // The statements that were ahead are in the DDL log now: if it changed, so may have what
    // this one binds to.
    if (owner_.gateway_.ddl_log_end() != stood_) {
      refusal_ = bind();
      // The client was told the schema of the first bind, and reads the rows as they come.
      if (streamed_ && !(q_.planned && q_.planned->read_only && q_.planned->types == types_ &&
                         q_.planned->names == names_)) {
        throw duckdb::InvalidInputException(
          "the catalog changed while the statement waited, and its result is no longer the one "
          "that the client was told: run it again");
      }
    }
    if (refusal_) { refusal_->Throw(); }
    for (;;) {
      shown_.move(phase::running);
      auto const ran = owner_.gateway_.run_locked(context, q_, false, out);
      if (!ran.error) { return; }
      // A read left nothing behind on the workers, so it can run again. The workers are failed
      // now: the next run restarts them and replays the DDL log first, under this same turn.
      bool const read = q_.planned ? q_.planned->read_only : !changes_state(q_.sql);
      if (ran.why != failure::worker_lost || !read || q_.attempts() > q_.settings.read_retries ||
          out.closed()) {
        fail(ran.why, *ran.error);
      }
      // Recovery and replay belong to neither execution attempt.
      q_.telemetry.finish_attempt(false);
      shown_.move(phase::queued);
    }
  }

  /// The statement's end, by its own thread; a second end changes nothing.
  /// @param error What its client is told, for its record.
  void finish(failure why, std::string error = {})
  {
    {
      std::lock_guard lock{owner_.reading_mutex_};
      if (owner_.reading_ == this) { owner_.reading_ = nullptr; }
    }
    end(why, std::nullopt, std::move(error));
  }

  /// Ends the statement with @p error and throws it: the record keeps what the client is told.
  void fail(failure why, duckdb::ErrorData const& error)
  {
    finish(why, error.RawMessage());
    error.Throw();
  }

  /// The statement's end, by its own thread or the monitor's; a second end changes nothing.
  /// @param stopped What the next read of the result throws.
  /// @param error What its client is told, if not @p stopped.
  void end(failure why,
           std::optional<duckdb::ErrorData> stopped = std::nullopt,
           std::string error                        = {})
  {
    std::shared_ptr<stream> unread;
    std::unique_ptr<gateway_state::turn> held;
    {
      std::lock_guard lock{mutex_};
      if (std::exchange(ended_, true)) { return; }
      stopped_ = std::move(stopped);
      q_.error = stopped_ ? stopped_->RawMessage() : std::move(error);
      // A result that was not read to its end is closed, which asks worker 0 to cancel it.
      if (why != failure::none) { unread = std::move(rows_); }
      rows_.reset();
      // The turn first: nothing after it may keep the next statement waiting.
      held = std::move(turn_);
      shown_.end(why);
    }
    // The close starts before the turn passes on: the next statement must not find worker 0's
    // result still open.
    close_apart(std::move(unread));
  }

  /// Runs @p body; an exception that leaves it ends the statement.
  template <class Body>
  void guarded(Body&& body)
  {
    try {
      body();
    } catch (duckdb::InterruptException& e) {
      finish(failure::cancelled, duckdb::ErrorData(e).RawMessage());
      throw;
    } catch (std::exception& e) {
      // Thrown, not given as a verdict: the gateway refused it, no workers could run it, or the
      // cluster failed right after it ran. A statement that fail() ended has ended already.
      finish(q_.attempts() == 0 ? failure::refused : failure::worker_lost,
             duckdb::ErrorData(e).RawMessage());
      throw;
    } catch (...) {
      finish(q_.attempts() == 0 ? failure::refused : failure::worker_lost);
      throw;
    }
  }

  using stream = duckdb::QueryResultStream<>;

  coordinator& owner_;
  query q_;
  record shown_;
  /// The DDL log position of the last bind.
  log_position stood_;
  /// The gateway's refusal, held until the turn if a statement ahead may lift it.
  std::optional<duckdb::ErrorData> refusal_;
  bool streamed_ = false;
  bool opened_   = false;
  duckdb::vector<duckdb::LogicalType> types_;
  std::vector<std::string> names_;
  duckdb::ClientContext* client_ = nullptr;
  /// Guards the four fields below once the result is open: the monitor may end it.
  std::mutex mutex_;
  bool ended_ = false;
  /// Set if the monitor ended the result: what the next read of it throws.
  std::optional<duckdb::ErrorData> stopped_;
  std::unique_ptr<gateway_state::turn> turn_;
  /// Worker 0's result while it is read; `stream_open_error_` says why it could not be opened.
  std::shared_ptr<stream> rows_;
  std::string stream_open_error_;
};

bind_result coordinator::bind(std::string const& sql, log_position& stood)
{
  // Before the first start the copy has neither the workers' init statement nor a saved DDL log,
  // so it is not their catalog yet: the statement is theirs to bind.
  if (gateway_.never_started()) {
    bind_result out;
    out.error = duckdb::ErrorData(duckdb::ExceptionType::IO,
                                  "the gateway binds nothing before it has started its workers");
    return out;
  }
  std::lock_guard lock{shadow_mutex_};
  stood = shadow_.sync(gateway_.ddl_log_from(shadow_.at()));
  return shadow_.bind(sql);
}

planned_query coordinator::plan(bound_statement bound, std::string const& sql)
{
  planned_query planned;
  // The parser's answer stands; the bind adds what only it can see, such as a nextval(). Not for
  // an EXPLAIN that runs nothing: the bind tells what the explained statement would change.
  planned.read_only    = (bound.read_only || explains_only(sql)) && !changes_state(sql);
  planned.returns_rows = bound.returns_rows;
  planned.types        = std::move(bound.types);
  planned.names        = std::move(bound.names);
  return planned;
}

coordinator::~coordinator()
{
  {
    std::lock_guard lock{monitor_mutex_};
    stopping_ = true;
  }
  monitor_wake_.notify_all();
  if (monitor_.joinable()) { monitor_.join(); }
}

void coordinator::watch()
{
  // The global settings, read without a connection: a connection would keep the database open,
  // and this thread must not be the one that closes it.
  auto const setting = [&](char const* name, duckdb::Value fallback) {
    duckdb::Value value;
    return db_.TryGetCurrentSetting(name, value) && !value.IsNull() ? value : fallback;
  };
  std::unique_lock lock{monitor_mutex_};
  auto last_round = steady_clock::now();
  while (!stopping_) {
    // Each second, for a read whose client holds its result open. The rounds of health calls
    // have their interval, and none are made if it is 0 or there is no health statement.
    monitor_wake_.wait_for(lock, 1s, [&] { return stopping_; });
    if (stopping_) { break; }
    auto const interval =
      setting("sirius_gateway_health_interval", duckdb::Value::UBIGINT(5)).GetValue<uint64_t>();
    auto const sql = setting("sirius_gateway_worker_health_sql", duckdb::Value("")).ToString();
    bool const on =
      interval != 0 && !sql.empty() &&
      setting("sirius_gateway_coordinator", duckdb::Value::BOOLEAN(true)).GetValue<bool>() &&
      steady_clock::now() - last_round >= std::chrono::seconds(std::min<uint64_t>(interval, 3600));
    auto const lost_after = std::chrono::seconds(std::min<uint64_t>(
      setting("sirius_gateway_health_timeout", duckdb::Value::UBIGINT(60)).GetValue<uint64_t>(),
      365ULL * 24 * 3600));
    lock.unlock();
    if (on) {
      last_round = steady_clock::now();
      try {
        gateway_.check_workers(sql, 2s, lost_after);
      } catch (std::exception&) {  // the next round tries again
      }
    }
    try {
      std::lock_guard held{reading_mutex_};
      if (reading_) { reading_->end_if_overdue(); }
    } catch (std::exception&) {  // the next second tries again
    }
    lock.lock();
  }
}

void coordinator::start_monitor()
{
  std::lock_guard lock{monitor_mutex_};
  if (!monitor_.joinable() && !stopping_) {
    monitor_ = std::thread([this] { watch(); });
  }
}

std::shared_ptr<statement> coordinator::accept(duckdb::ClientContext& context,
                                               std::string const& sql)
{
  start_monitor();
  auto taken = std::make_shared<accepted>(*this, gateway_.begin_query(context, sql));
  if (auto whole = taken->admit(context)) {
    return std::make_shared<whole_result>(std::move(whole));
  }
  return taken;
}

std::vector<query_status> coordinator::queries()
{
  std::lock_guard lock{mutex_};
  std::vector<query_status> rows;
  for (auto const& [arrival, row] : live_) {
    rows.push_back(row);
  }
  // The number of the one that runs is the gateway's to give: a read that runs again has a new
  // one, which its row does not have yet.
  auto const running = gateway_.running_query_id();
  for (auto& row : rows) {
    if (row.at == phase::running && running != 0) { row.number = running; }
  }
  rows.insert(rows.end(), ended_.begin(), ended_.end());
  return rows;
}

}  // namespace sirius_gateway
