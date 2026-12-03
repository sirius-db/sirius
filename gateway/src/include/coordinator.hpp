#pragma once

#include "gateway_state.hpp"
#include "shadow_catalog.hpp"

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sirius_gateway {

/// Where a statement is in its life.
enum class phase { received, bound, queued, running, done, failed, cancelled };
char const* to_string(phase at);

/// One statement of a client, from its text to its end.
struct query {
  /// K, the same on each worker; 0 until the query runs.
  std::uint64_t number = 0;
  std::string sql;
  phase at = phase::received;
  /// The statement as the gateway bound it. Empty: it names something the gateway does not keep,
  /// and `unbound` says what; it runs all the same, and the workers bind it.
  std::optional<bound_statement> bound;
  std::string unbound;
  /// How many times it ran on the workers.
  unsigned attempts = 0;
  failure why       = failure::none;
  run_settings settings;
};

/// Where worker 0's result goes.
class chunk_sink {
 public:
  virtual ~chunk_sink() = default;
  /// Takes the result, with its chunks still to read.
  virtual void take(std::unique_ptr<duckdb::QueryResult> result) = 0;
  /// Whether the client gave up on the statement.
  virtual bool closed() = 0;
};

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

/// How a query runs on the workers. This branch has one way; a dispatcher of stages is the
/// follow-up, and changes nothing in a query's life.
class dispatcher {
 public:
  virtual ~dispatcher() = default;
  /// Runs @p q on @p workers and waits for every worker's answer. @p out takes worker 0's result
  /// once every worker has answered without an error. A closed @p out cancels the run.
  virtual run_outcome run(query& q, std::vector<worker>& workers, chunk_sink& out) = 0;
  /// Asks every worker that still runs @p q to stop; run() then returns as cancelled.
  virtual void cancel(query const& q, std::vector<worker>& workers) = 0;
};

/// Sends the same statement to each worker, which plans it.
class statement_dispatcher final : public dispatcher {
 public:
  /// @param workers_mutex Guards the workers' processes against the readers of their state.
  statement_dispatcher(duckdb::DatabaseInstance& db, std::mutex& workers_mutex);
  ~statement_dispatcher() override;

  run_outcome run(query& q, std::vector<worker>& workers, chunk_sink& out) override;
  void cancel(query const& q, std::vector<worker>& workers) override;

  /// Runs @p statements on every worker, each worker's in order, workers in parallel. If @p watch
  /// is closed or the timeout passes, no worker starts another statement, and quack_cancel is
  /// sent every 100 ms to each worker still running; a worker still running after the grace period
  /// is killed, and a call still stuck after that is abandoned.
  /// @param watch The client's sink, or null for calls that no client can cancel.
  run_outcome send(std::vector<worker>& workers,
                   std::vector<std::vector<std::string>> const& statements,
                   run_settings const& settings,
                   chunk_sink* watch);

 private:
  struct calls;
  struct canceller;
  /// Under running_mutex_: starts the cancel of the calls that still run, once.
  void cancel_running(std::vector<worker>& workers);

  duckdb::DatabaseInstance& db_;
  std::mutex& workers_mutex_;
  /// Guards the two fields below, which cancel() reads from another thread.
  std::mutex running_mutex_;
  /// The calls of the send in progress, or null.
  std::shared_ptr<calls> running_;
  std::vector<std::shared_ptr<canceller>> cancelling_;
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
};

/// The life of each client statement: its record, its place in the queue, its run on the workers
/// and its end. The gateway keeps the workers; the coordinator decides what a statement needs of
/// them.
class coordinator {
 public:
  explicit coordinator(gateway_state& gateway) : gateway_(gateway) {}

  /// Takes @p sql from its text to its end, and returns worker 0's result.
  std::shared_ptr<worker_result> accept(duckdb::ClientContext& context, std::string const& sql);
  /// The statements that have not ended, in order of arrival, then the last ones that have,
  /// newest first.
  std::vector<query_status> queries();

 private:
  /// A statement's row in queries() while accept() runs it.
  class record;
  /// Binds @p q against the gateway's copy of the workers' catalog, brought up to the DDL log.
  /// @param stood Receives the log position of the bind.
  /// @return The error, if the statement is one that every worker would refuse.
  std::optional<duckdb::ErrorData> bind(query& q, log_position& stood);

  gateway_state& gateway_;
  std::mutex mutex_;
  std::uint64_t arrivals_ = 0;
  std::map<std::uint64_t, query_status> live_;
  std::deque<query_status> ended_;
  /// Guards shadow_: one bind at a time.
  std::mutex shadow_mutex_;
  shadow_catalog shadow_;
};

}  // namespace sirius_gateway
