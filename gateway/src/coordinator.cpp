#include "coordinator.hpp"

#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/main/query_result_stream.hpp"

#include <algorithm>
#include <chrono>
#include <thread>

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
    q_.at = at;
    std::lock_guard lock{owner_.mutex_};
    owner_.live_[arrival_] = row();
  }

  /// The statement's end; a second end changes nothing.
  void end(failure why)
  {
    if (ended_) { return; }
    ended_                     = true;
    q_.why                     = why;
    q_.at                      = why == failure::none        ? phase::done
                                 : why == failure::cancelled ? phase::cancelled
                                                             : phase::failed;
    constexpr std::size_t kept = 32;
    std::lock_guard lock{owner_.mutex_};
    owner_.live_.erase(arrival_);
    owner_.ended_.push_front(row());
    if (owner_.ended_.size() > kept) { owner_.ended_.pop_back(); }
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
    return {q_.number, q_.at, q_.attempts, q_.why, q_.sql, q_.unbound, changes_, q_.shared_plan};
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
  accepted(coordinator& owner, std::string const& sql)
    : owner_(owner), q_{0, sql}, shown_(owner, q_)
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
      // A catalog read needs no turn: worker 0 answers it beside the statement that runs.
      bool touches = false;
      if (reads_only_catalog(q_.sql, &touches) && touches) {
        if ((whole = owner_.gateway_.read_catalog(context, q_.sql))) {
          finish(failure::none);
          return;
        }
      }
      refusal_ = bind();
      // A statement ahead may define what this one lacks, so only the turn can tell.
      if (refusal_ && !shown_.behind_a_change()) { refusal_->Throw(); }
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
        finish(failure::statement_error);
        throw duckdb::IOException(
          "query %d: worker 0's result cannot be read: %s", q_.number, unread_);
      }
      if (rows_->ColumnCount() != types_.size()) {
        auto const columns = rows_->ColumnCount();
        finish(failure::statement_error);
        throw duckdb::IOException(
          "query %d: worker 0 returned %d columns where the gateway planned %d: the gateway's "
          "copy of the catalog is not the workers'",
          q_.number,
          columns,
          types_.size());
      }
    });
  }

  void next(duckdb::ClientContext& context, duckdb::DataChunk& out) override
  {
    if (!rows_) { return; }
    guarded([&] {
      auto const timeout = std::chrono::seconds(q_.settings.timeout_s);
      for (std::chrono::microseconds wait = 50us;;) {
        duckdb::unique_ptr<duckdb::DataChunk> chunk;
        auto const state = rows_->TryFetch(chunk);
        if (state == duckdb::QueryResultState::READY) {
          if (chunk->size() == 0) { continue; }
          emit(context, *chunk, out);
          return;
        }
        if (state == duckdb::QueryResultState::FINISHED) {
          finish(failure::none);
          return;
        }
        if (state == duckdb::QueryResultState::EXECUTION_ERROR) {
          auto const broke = owner_.gateway_.stream_broke(q_, rows_->GetErrorObject());
          finish(broke.why);
          broke.error->Throw();
        }
        // No chunk yet. The run's own cancel ladder has ended, so the client and the timeout
        // are watched here.
        if (context.IsInterrupted()) { throw duckdb::InterruptException(); }
        if (owner_.gateway_.lost(0)) {
          finish(failure::worker_lost);
          throw duckdb::IOException("query %d: lost worker 0 while its result was read", q_.number);
        }
        if (q_.settings.timeout_s != 0 && steady_clock::now() - started_ > timeout) {
          finish(failure::cancelled);
          throw duckdb::IOException("query %d: timed out after %d s, while its result was read",
                                    q_.number,
                                    q_.settings.timeout_s);
        }
        std::this_thread::sleep_for(wait);
        wait = std::min<std::chrono::microseconds>(wait * 2, 5ms);
      }
    });
  }

 private:
  bool lazy() const override { return true; }
  void take(std::unique_ptr<duckdb::QueryResult> result) override
  {
    try {
      rows_ = std::make_unique<duckdb::QueryResultStream<>>(
        duckdb::unique_ptr<duckdb::QueryResult>(result.release()));
    } catch (std::exception& e) {
      unread_ = duckdb::ErrorData(e).RawMessage();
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
    if (owner_.gateway_.ddl_log_end() != stood_) { refusal_ = bind(); }
    if (refusal_) { refusal_->Throw(); }
    started_ = steady_clock::now();
    for (;;) {
      shown_.move(phase::running);
      auto const ran = owner_.gateway_.run_locked(context, q_, false, out);
      if (!ran.error) { return; }
      // A read left nothing behind on the workers, so it can run again. The workers are failed
      // now: the next run restarts them and replays the DDL log first, under this same turn.
      bool const read = q_.planned ? q_.planned->read_only : !changes_state(q_.sql);
      if (ran.why != failure::worker_lost || !read || q_.attempts > q_.settings.read_retries ||
          out.closed()) {
        finish(ran.why);
        ran.error->Throw();
      }
      shown_.move(phase::queued);
    }
  }

  /// Moves @p chunk into @p out, cast to the types the client was told if worker 0 sent others:
  /// the gateway plans without the workers' own settings and variables.
  void emit(duckdb::ClientContext& context, duckdb::DataChunk& chunk, duckdb::DataChunk& out)
  {
    if (chunk.GetTypes() == types_) {
      out.Move(chunk);
      return;
    }
    for (duckdb::idx_t column = 0; column < types_.size(); ++column) {
      duckdb::VectorOperations::Cast(context, chunk.data[column], out.data[column], chunk.size());
    }
    out.SetChildCardinality(chunk.size());
  }

  /// The statement's end; a second end changes nothing.
  void finish(failure why)
  {
    if (rows_ && why != failure::none) {
      // Closing a result that was not read to its end asks worker 0 to cancel it. A worker that
      // does not answer must not hold the turn meanwhile.
      try {
        std::thread([rows = std::move(rows_)]() mutable { rows.reset(); }).detach();
      } catch (std::exception&) {  // no thread: closed here, as rows_ is reset below
      }
    }
    rows_.reset();
    shown_.end(why);
    turn_.reset();
  }

  /// Runs @p body; an exception that leaves it ends the statement.
  template <class Body>
  void guarded(Body&& body)
  {
    try {
      body();
    } catch (duckdb::InterruptException&) {
      finish(failure::cancelled);
      throw;
    } catch (...) {
      // Thrown, not given as a verdict: the gateway refused it, no workers could run it, or the
      // cluster failed right after it ran.
      finish(q_.attempts == 0 ? failure::refused : failure::worker_lost);
      throw;
    }
  }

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
  std::unique_ptr<gateway_state::turn> turn_;
  duckdb::ClientContext* client_ = nullptr;
  steady_clock::time_point started_;
  /// Worker 0's result while it is read; `unread_` says why it could not be opened.
  std::unique_ptr<duckdb::QueryResultStream<>> rows_;
  std::string unread_;
};

bind_result coordinator::bind(std::string const& sql, log_position& stood)
{
  std::lock_guard lock{shadow_mutex_};
  stood = shadow_.sync(gateway_.ddl_log_from(shadow_.at()));
  return shadow_.bind(sql);
}

planned_query coordinator::plan(bound_statement bound, std::string const& sql)
{
  planned_query planned;
  // The parser's answer stands; the bind adds what only it can see, such as a nextval().
  planned.read_only    = bound.read_only && !changes_state(sql);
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
  while (!stopping_) {
    auto const interval =
      setting("sirius_gateway_health_interval", duckdb::Value::UBIGINT(5)).GetValue<uint64_t>();
    auto const sql = setting("sirius_gateway_worker_health_sql", duckdb::Value("")).ToString();
    bool const on =
      interval != 0 && !sql.empty() &&
      setting("sirius_gateway_coordinator", duckdb::Value::BOOLEAN(true)).GetValue<bool>();
    monitor_wake_.wait_for(lock,
                           std::chrono::seconds(on ? std::min<uint64_t>(interval, 3600) : 1),
                           [&] { return stopping_; });
    if (stopping_ || !on) { continue; }
    auto const lost_after = std::chrono::seconds(std::min<uint64_t>(
      setting("sirius_gateway_health_timeout", duckdb::Value::UBIGINT(0)).GetValue<uint64_t>(),
      365ULL * 24 * 3600));
    lock.unlock();
    try {
      gateway_.check_workers(sql, 2s, lost_after);
    } catch (std::exception&) {  // the next round tries again
    }
    lock.lock();
  }
}

std::shared_ptr<statement> coordinator::accept(duckdb::ClientContext& context,
                                               std::string const& sql)
{
  {
    std::lock_guard lock{monitor_mutex_};
    if (!monitor_.joinable() && !stopping_) {
      monitor_ = std::thread([this] { watch(); });
    }
  }
  auto taken = std::make_shared<accepted>(*this, sql);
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
  // The number of the one that runs is the gateway's to give.
  for (auto& row : rows) {
    if (row.at == phase::running && row.number == 0) { row.number = gateway_.running_query_id(); }
  }
  rows.insert(rows.end(), ended_.begin(), ended_.end());
  return rows;
}

}  // namespace sirius_gateway
