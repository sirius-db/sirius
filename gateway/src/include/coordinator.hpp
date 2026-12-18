#pragma once

#include "gateway_state.hpp"
#include "gateway_telemetry.hpp"
#include "shadow_catalog.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sirius_gateway {

/// Where a statement is in its life.
enum class phase { received, bound, queued, running, done, failed, cancelled };
char const* to_string(phase at);

/// What the gateway knows of a statement that it bound, before a worker runs it.
struct planned_query {
  /// Neither the bind nor the parser found anything that it changes.
  bool read_only = false;
  /// Its result is rows, with this schema; otherwise a count, or nothing.
  bool returns_rows = false;
  duckdb::vector<duckdb::LogicalType> types;
  std::vector<std::string> names;
};

/// One statement of a client, from its text to its end.
struct query {
  query() = default;
  explicit query(std::string text, query_telemetry trace = {})
    : sql(std::move(text)), telemetry(std::move(trace))
  {
  }

  // Retry limits depend on the count even when telemetry is disabled.
  void begin_attempt() { telemetry.begin_attempt(number, ++attempts_); }
  [[nodiscard]] std::uint32_t attempts() const noexcept { return attempts_; }

  /// Gateway-wide execution number K. All workers share it for one attempt.
  /// Each retry gets a new K. Zero until the first attempt.
  std::uint64_t number = 0;
  std::string sql;
  query_telemetry telemetry;
  phase at = phase::received;
  /// Empty: the statement names something the gateway does not keep, and `unbound` says what.
  /// It runs all the same: the workers bind it, and worker 0's result gives its schema.
  std::optional<planned_query> planned;
  std::string unbound;
  failure why = failure::none;
  /// Why it failed or was cancelled, as its client was told; empty if it did not, or was told
  /// nothing.
  std::string error;
  run_settings settings;
  /// The coordinator runs it: it is neither a replay of the DDL log nor a statement that runs
  /// with the coordinator off.
  bool coordinated = false;
  /// Worker 0's description of its plan of the statement, which each run gives to every worker;
  /// empty if worker 0 gave none.
  std::string description;
  /// Whether every worker took that description for the last run: each keeps it then, and
  /// builds it when it plans the run.
  bool shared_plan = false;
  /// When its first run started: the describe, the statement and a run after a lost worker
  /// count the timeout from here.
  std::chrono::steady_clock::time_point started;

 private:
  std::uint32_t attempts_ = 0;
};

/// Where worker 0's result goes.
class chunk_sink {
 public:
  virtual ~chunk_sink() = default;
  /// Whether it reads the result after the run, chunk by chunk as worker 0 sends them. The
  /// dispatcher then hands it a result that worker 0 has started, not one read to its end.
  virtual bool lazy() const { return false; }
  /// Takes the result, with its chunks still to read. It must not throw.
  virtual void take(std::unique_ptr<duckdb::QueryResult> result) = 0;
  /// Whether the client gave up on the statement.
  virtual bool closed() = 0;
};

/// Closes a result that was not read to its end, which asks its worker to cancel it, on a thread
/// of its own: a worker that does not answer must hold neither the caller nor the turn.
void close_apart(std::shared_ptr<void> result);

/// Reads the whole result as it takes it, for a statement that runs at bind time; closed once
/// the client interrupts.
class client_sink final : public chunk_sink {
 public:
  explicit client_sink(duckdb::ClientContext& context) : context_(context) {}
  void take(std::unique_ptr<duckdb::QueryResult> result) override;
  bool closed() override;

  std::shared_ptr<worker_result> result;

 private:
  duckdb::ClientContext& context_;
};

/// The statements that go to the workers' first sessions, each worker's on a thread of its own,
/// and the cancel of those still running. Every dispatcher sends through it, and so does the
/// setup of the workers' sessions.
class worker_calls {
 public:
  /// Runs a statement on a worker's second session, and does not wait long for it.
  /// @return Why it did not run or failed; empty if it ran.
  using second_session = std::function<std::string(uint32_t worker, std::string const& sql)>;

  /// @param workers_mutex Guards the workers' processes against the readers of their state.
  /// @param control Carries the cancel of a query by its number.
  worker_calls(duckdb::DatabaseInstance& db, std::mutex& workers_mutex, second_session control);
  ~worker_calls();

  /// Runs @p statements on every worker, each worker's in order, workers in parallel. If @p watch
  /// is closed or the timeout passes, no worker starts another statement, and the cancel is sent
  /// every 100 ms to each worker still running: @p settings' cancel statement on the worker's
  /// second session, or quack_cancel if it has none. A worker still running after the grace
  /// period is killed, and a call still stuck after that is abandoned. Worker 0 counts as running
  /// while it computes a lazy result.
  /// @param watch The client's sink, or null for calls that no client can cancel.
  /// @param lazy Worker 0's last statement is submitted, and its result left to read as a stream.
  /// @param started When the timeout started to count, for calls that share one with earlier ones.
  run_outcome send(
    std::vector<worker>& workers,
    std::vector<std::vector<std::string>> const& statements,
    run_settings const& settings,
    chunk_sink* watch,
    bool lazy                                     = false,
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now());
  /// Starts the cancel of the send in progress, which then returns as cancelled, and of each
  /// send that follows, until forget_cancel(): a statement is cancelled between its sends too.
  void cancel(std::vector<worker>& workers);
  /// At the start and the end of a statement's span on the workers: a cancel is of that span.
  void forget_cancel();

 private:
  struct calls;
  struct canceller;
  /// Under running_mutex_: starts the cancel of the calls that still run, once.
  void cancel_running(std::vector<worker>& workers);

  duckdb::DatabaseInstance& db_;
  std::mutex& workers_mutex_;
  second_session control_;
  /// Guards the three fields below, which cancel() reads from another thread.
  std::mutex running_mutex_;
  /// The calls of the send in progress, or null.
  std::shared_ptr<calls> running_;
  /// Set by cancel(): the next send is cancelled as it starts.
  bool cancelled_ = false;
  std::vector<std::shared_ptr<canceller>> cancelling_;
};

/// How a query runs on the workers. This branch has one way; a dispatcher of stages is the
/// follow-up, and changes nothing in a query's life. The gateway knows a dispatcher by this
/// interface only.
class dispatcher {
 public:
  virtual ~dispatcher() = default;
  /// Before the run of a read whose plan the workers are to share: gets the description of that
  /// plan and keeps it as @p q's. Nothing runs. An empty description is worker 0's word that the
  /// read has no plan to share. A call that fails, or that returns anything but one description,
  /// leaves worker 0's outcome with the error.
  /// @param watch The client's sink: closed, it cancels the call.
  /// @param on_cpu The workers have Sirius, which would take the call for a query to run: GPU
  ///        execution is off around it.
  virtual run_outcome describe(query& q,
                               std::vector<worker>& workers,
                               chunk_sink& watch,
                               bool on_cpu) = 0;
  /// Runs @p q on @p workers and waits for every worker's answer. @p out takes worker 0's result
  /// once every worker has answered without an error. A closed @p out cancels the run.
  virtual run_outcome run(query& q, std::vector<worker>& workers, chunk_sink& out) = 0;
  /// Asks every worker that still runs @p q to stop; run() then returns as cancelled.
  virtual void cancel(query const& q, std::vector<worker>& workers) = 0;
};

/// Sends the same statement to each worker, which plans it.
class statement_dispatcher final : public dispatcher {
 public:
  explicit statement_dispatcher(worker_calls& calls) : calls_(calls) {}

  /// Asks worker 0 how it plans @p q, with @p q's describe statement on the session that
  /// statements run on, which holds @p q's number meanwhile: the call is cancelled as a run is.
  run_outcome describe(query& q,
                       std::vector<worker>& workers,
                       chunk_sink& watch,
                       bool on_cpu) override;
  run_outcome run(query& q, std::vector<worker>& workers, chunk_sink& out) override;
  void cancel(query const& q, std::vector<worker>& workers) override;

 private:
  /// Turns GPU execution on again on the first @p count workers, after a send that had it off.
  /// A worker that cannot leaves @p ran broken.
  void restore_gpu(std::vector<worker>& workers,
                   std::size_t count,
                   run_settings limits,
                   run_outcome& ran);

  worker_calls& calls_;
};

/// One row of sirius_gateway_queries().
struct query_status {
  std::uint64_t number = 0;
  phase at             = phase::received;
  unsigned attempts    = 0;
  failure why          = failure::none;
  std::string sql;
  /// Why the gateway did not bind it; empty if it did.
  std::string unbound;
  /// Whether it may change what a later statement binds to.
  bool changes = false;
  /// Whether every worker took worker 0's plan for its last run.
  bool shared_plan = false;
  /// Why it failed or was cancelled, as its client was told; empty if it did not.
  std::string error;
};

/// A statement in the coordinator's hands, until its result is read.
class statement {
 public:
  virtual ~statement() = default;
  /// The result's schema; no column for a statement that returns none.
  virtual duckdb::vector<duckdb::LogicalType> const& types() const = 0;
  virtual std::vector<std::string> const& names() const            = 0;
  /// Starts a read of the result from its first chunk. A statement that did not run when it was
  /// accepted runs here, and its result can be read once.
  virtual void open(duckdb::ClientContext& context) = 0;
  /// Moves the next chunk into @p out; when none is left, @p out stays empty.
  virtual void next(duckdb::ClientContext& context, duckdb::DataChunk& out) = 0;
  /// Ends a read that was opened and has not ended: its turn passes on.
  virtual void close() {}
};

/// A result that is whole: its statement ran before the client read it.
class whole_result final : public statement {
 public:
  explicit whole_result(std::shared_ptr<worker_result> result) : result_(std::move(result)) {}
  duckdb::vector<duckdb::LogicalType> const& types() const override { return result_->types; }
  std::vector<std::string> const& names() const override { return result_->names; }
  void open(duckdb::ClientContext& context) override;
  void next(duckdb::ClientContext& context, duckdb::DataChunk& out) override;

 private:
  std::shared_ptr<worker_result> result_;
  std::size_t offset_ = 0;
};

/// The life of each client statement: its record, its place in the queue, its run on the workers
/// and its end. The gateway keeps the workers; the coordinator decides what a statement needs of
/// them.
class coordinator {
 public:
  coordinator(gateway_state& gateway, duckdb::DatabaseInstance& db) : gateway_(gateway), db_(db) {}
  /// Stops the monitor.
  ~coordinator();

  /// Takes @p sql into its life: binds and plans it, and refuses it if it has an error of its own.
  /// A read that the gateway planned runs when its result is opened, and its rows come as worker 0
  /// sends them. Any other statement runs here, to its end.
  std::shared_ptr<statement> accept(duckdb::ClientContext& context, std::string const& sql);
  /// The statements that have not ended, in order of arrival, then the last ones that have,
  /// newest first.
  std::vector<query_status> queries();
  /// Starts the monitor's thread, if it does not run: when the workers start, and with a statement.
  void start_monitor();

 private:
  /// A statement's row in queries() until it ends.
  class record;
  class accepted;
  /// Binds @p sql against the gateway's copy of the workers' catalog, brought up to the DDL log.
  /// @param stood Receives the log position of the bind.
  bind_result bind(std::string const& sql, log_position& stood);
  static planned_query plan(bound_statement bound, std::string const& sql);

  /// The monitor's thread: every `sirius_gateway_health_interval` seconds, one round of health
  /// calls on the workers' second sessions; every second, it ends the result in `reading_` if
  /// that lost worker 0 or is open past its statement's deadline. start_monitor() starts it.
  void watch();

  gateway_state& gateway_;
  duckdb::DatabaseInstance& db_;
  std::mutex monitor_mutex_;
  std::condition_variable monitor_wake_;
  bool stopping_ = false;
  std::thread monitor_;
  /// Guards reading_, and keeps its statement alive for the monitor.
  std::mutex reading_mutex_;
  /// The read that holds the turn while its client reads the result, or null.
  accepted* reading_ = nullptr;
  std::mutex mutex_;
  std::uint64_t arrivals_ = 0;
  std::map<std::uint64_t, query_status> live_;
  std::deque<query_status> ended_;
  /// Guards shadow_: one bind at a time.
  std::mutex shadow_mutex_;
  shadow_catalog shadow_;
};

}  // namespace sirius_gateway
