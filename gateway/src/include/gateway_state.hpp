#pragma once

#include "duckdb.hpp"
#include "gateway_telemetry.hpp"

#include <sys/types.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace sirius_gateway {

struct query;
class chunk_sink;
class dispatcher;
class worker_calls;

/// Where the workers stand as a whole. Fail-stop: anything that may leave the workers out of step
/// (a lost or killed worker, a broken exchange, a state change some workers missed) is `failed`,
/// and the next statement restarts every worker and replays the DDL log first.
enum class cluster_state { stopped, starting, ready, failed };
char const* to_string(cluster_state state);

/// How to start the workers; filled from `sirius_gateway_start`'s arguments and the
/// `sirius_gateway_*` settings.
struct start_options {
  uint32_t workers = 0;
  /// `CUDA_VISIBLE_DEVICES` per worker; empty: worker i on entry i of the gateway's own
  /// `CUDA_VISIBLE_DEVICES`, or on GPU i when that is not set.
  std::vector<std::string> gpus;
  uint32_t exchange_base_port = 27000;
  uint32_t quack_base_port    = 9500;
  std::string duckdb_binary;
  /// Empty: CPU workers without Sirius, for tests.
  std::string sirius_extension;
  /// SQL every worker's session runs after the exchange settings.
  std::string worker_init;
  /// The exchange settings every worker takes before it connects (`sirius_gateway_exchange_*`).
  std::string host_staging = "auto";
  uint32_t tcp_lanes       = 0;
  std::string mnnvl        = "auto";
  uint64_t frame_bytes     = 8ull << 20;
  uint32_t send_frames     = 16;
  uint32_t recv_frames     = 8;
  std::string log_dir;
  /// How a registered worker names its process, whether that process already joined a set of
  /// workers, and how it is asked to exit for its launcher to restart it
  /// (`sirius_gateway_worker_boot_id_sql`, `sirius_gateway_worker_joined_sql`,
  /// `sirius_gateway_worker_exit_sql`). An empty joined_sql counts every process as joined.
  std::string boot_id_sql;
  std::string joined_sql;
  std::string exit_sql;
};

/// A worker started outside the gateway, by a launcher that restarts it whenever it exits;
/// added with `sirius_gateway_add_worker`.
struct worker_spec {
  std::string name;
  std::string quack_host;
  uint32_t quack_port = 0;
  std::string exchange_host;
  uint32_t exchange_port = 0;
  std::string token;
  /// The worker's TLS certificate, pinned; empty: plain TCP, for a worker on this host.
  std::string fingerprint;
  /// The process the gateway last saw: if it has joined, the next join asks it to exit, and
  /// waits for a new one.
  std::string boot_id;
};

/// A second session on a worker, for the calls that must neither wait for the statement running
/// on the worker's first session nor end it: a statement that starts on a Quack session ends the
/// one before it. GPU execution is off on it. Opened by its first call. One call runs on it at a
/// time, on a thread of its own, and the next one waits for it. After a call that got no answer
/// in its caller's time, the next ones get none at once, until that call returns: a worker that
/// stays silent keeps one thread.
struct control_session {
  std::string catalog;
  /// Guards the two flags below.
  std::mutex mutex;
  std::condition_variable returned;
  bool calling = false;
  bool silent  = false;
  /// Counts the calls that took the session: a call that got no answer marks only itself silent.
  uint64_t calls = 0;
  /// The running call's alone.
  std::shared_ptr<duckdb::Connection> connection;
  /// The session's Quack connection id, which `quack_cancel` takes. Empty until it is connected.
  std::string quack_id;
};

/// One worker process and the gateway's sessions on it.
struct worker {
  uint32_t index = 0;
  std::string name;
  /// Started outside the gateway (a worker_spec); otherwise spawned by sirius_gateway_start.
  bool registered        = false;
  uint32_t quack_port    = 0;
  uint32_t exchange_port = 0;
  std::string token;
  std::string fingerprint;
  pid_t pid = -1;
  /// The worker reads its stdin until EOF, so closing this ends it.
  int stdin_fd = -1;
  std::string gpu;
  /// Exchange address, numeric.
  std::string host;
  std::string quack_host;
  std::string uri;
  std::string catalog;
  /// The only user of `catalog`, CONNECTed to it: the worker's persistent session. Shared with
  /// the call running on it, which may outlive the statement if the gateway gives up on it.
  std::shared_ptr<duckdb::Connection> channel;
  /// That session's Quack connection id, which `quack_cancel` takes.
  std::string session;
  /// For health calls, cancels and plan descriptions. Null until a call needs it.
  std::shared_ptr<control_session> control;
  /// For catalog reads, which must not wait for those, nor those for them.
  std::shared_ptr<control_session> reads;
};

/// Worker 0's result of one statement.
struct worker_result {
  duckdb::vector<duckdb::LogicalType> types;
  std::vector<std::string> names;
  std::vector<std::unique_ptr<duckdb::DataChunk>> chunks;
};

/// Why a statement did not succeed.
enum class failure {
  none,
  /// It failed as a statement, alike on every worker or on a read: the workers keep serving.
  statement_error,
  /// A worker, or the exchange between the workers, was lost: the workers restart.
  worker_lost,
  /// Only some workers made its state change: the workers restart.
  partial_change,
  /// The client or the statement timeout cancelled it. The workers restart if one had to be
  /// killed.
  cancelled,
  /// The gateway refused it before it reached a worker.
  refused
};
char const* to_string(failure why);

/// What became of one run of a statement: nothing wrong, or the error for the client and its kind.
struct verdict {
  failure why = failure::none;
  /// Set unless `why` is none.
  std::optional<duckdb::ErrorData> error;
};

/// One worker's part of a run.
struct worker_outcome {
  std::unique_ptr<duckdb::QueryResult> result;
  std::optional<duckdb::ErrorData> error;
  /// The gateway gave up on the call, so the worker is lost.
  bool abandoned = false;
  /// The call was still running when the send cancelled its calls, so its error can be the
  /// cancel's own.
  bool cancelled = false;
};

/// What a run on the workers left.
struct run_outcome {
  /// One per worker.
  std::vector<worker_outcome> workers;
  /// Why the calls were cancelled; empty if they were not.
  std::string cancelled;
  /// Workers killed because they did not stop within the grace period after the cancel.
  std::vector<uint32_t> killed;
  /// Why the workers cannot take another statement as they are; empty if they can.
  std::string broken;
};

/// How a statement runs, read from the client's settings when it starts.
struct run_settings {
  /// Seconds before it is cancelled on every worker; 0 is none.
  uint64_t timeout_s = 0;
  /// Seconds a cancelled worker gets to stop before the gateway kills it.
  uint64_t grace_s = 30;
  /// The setting that carries the query number to each worker; empty sends none.
  std::string number_setting;
  /// Only Sirius workers accept the telemetry settings.
  bool sirius_worker = false;
  /// How many times a read that lost a worker runs again.
  uint64_t read_retries = 0;
  /// The statement that cancels the query on a worker, run on the worker's second session, with
  /// `{query}` for the query's number. Empty: quack_cancel on the first session, which has no
  /// number and stops whatever runs there.
  std::string cancel_sql;
  /// GPU execution is off while it runs: a catalog read on GPU workers.
  bool on_cpu = false;
  /// The statement that asks worker 0 for its plan of a read, with `{sql}` for the read as a
  /// string literal. Empty: every worker plans the read itself.
  std::string describe_sql;
  /// The statement that gives a worker the plan to follow, on the worker's second session, with
  /// `{query}` for the query's number and `{description}` for the plan as a BLOB.
  std::string use_plan_sql;
};
run_settings run_settings_of(duckdb::ClientContext& context);

/// One DDL log entry. `secret`: it carries credentials, so it is replayed, but neither saved nor
/// shown.
struct log_entry {
  std::string sql;
  bool secret = false;
};

/// A place in the DDL log: the log's generation, which is new whenever the log lost entries or
/// the workers' init SQL changed, and a number of entries.
struct log_position {
  uint64_t generation = 0;
  std::size_t entries = 0;
  bool operator==(log_position const& other) const
  {
    return generation == other.generation && entries == other.entries;
  }
  bool operator!=(log_position const& other) const { return !(*this == other); }
};

/// Per-database gateway: the workers, the FIFO of statements, the query number K and the DDL log.
/// Every statement, and every start, stop and restart, takes the one turn in arrival order.
class gateway_state {
 public:
  explicit gateway_state(duckdb::DatabaseInstance& db);
  ~gateway_state();

  /// Starts the workers afresh. Without @p replay_saved, clears the DDL log and, once the workers
  /// run, deletes the saved one; with it, keeps the log and replays it as recover_locked does.
  void start(duckdb::ClientContext& context, start_options options, bool replay_saved = false);
  /// Registers a worker started outside the gateway; the next statement rebuilds the workers with
  /// it. Registering the same worker again, with the same addresses and credentials, changes
  /// nothing, without waiting for the turn; with others, it replaces the worker of that name.
  void add_worker(duckdb::ClientContext& context, worker_spec spec);
  /// Unregisters a worker added with add_worker; the next statement rebuilds the workers without
  /// it.
  void drop_worker(duckdb::ClientContext& context, std::string const& name);
  void stop(duckdb::ClientContext& context);
  void restart(duckdb::ClientContext& context);
  /// Runs @p sql on every worker and returns worker 0's result.
  std::shared_ptr<worker_result> run(duckdb::ClientContext& context, std::string const& sql);

  /// A place in the FIFO of statements; the holder runs alone. Leaving the line on interrupt
  /// keeps a cancelled client from blocking those behind it.
  class turn {
   public:
    turn(gateway_state& gateway, duckdb::ClientContext& context);
    ~turn();
    turn(turn const&)            = delete;
    turn& operator=(turn const&) = delete;

   private:
    void leave();

    gateway_state& gateway_;
    uint64_t ticket_;
  };
  /// Start the trace before admission so it includes time spent waiting.
  query begin_query(duckdb::ClientContext& context, std::string const& sql) const;
  /// Before a statement takes its turn, while the registered workers wait to start: waits until
  /// `sirius_gateway_min_workers` are registered, for at most `sirius_gateway_join_wait` seconds,
  /// or until the client interrupts. Registering takes the turn, so the wait must not hold it.
  void wait_for_workers(duckdb::ClientContext& context, std::string const& sql);
  /// One run of @p q, by the holder of the turn, in phases: answer_from_gateway, make_ready, the
  /// query number, share_plan, dispatch, classify, log_change. Worker 0's result goes to @p out.
  /// @param replay Whether @p q comes from the DDL log, so is neither logged nor recovered.
  /// @throws duckdb::IOException if no workers can run it.
  verdict run_locked(duckdb::ClientContext& context, query& q, bool replay, chunk_sink& out);
  /// Runs @p sql on a second session of worker @p index and waits @p patience for the answer,
  /// the wait for the session's call before it included. A call that gets none is left to end on
  /// its own, and keeps the session until it does.
  /// @param why Receives why there is no answer: no such worker, no connection, or no answer in
  ///        time.
  /// @param session Which of the worker's second sessions.
  /// @param waits_out_silence Whether the call also waits, within @p patience, for an earlier
  ///        call that got no answer. Otherwise it gives up at once behind such a call.
  /// @return The result, which may hold the worker's error; null if there is no answer.
  std::unique_ptr<duckdb::QueryResult> control_call(
    uint32_t index,
    std::string const& sql,
    std::chrono::milliseconds patience,
    std::string& why,
    std::shared_ptr<control_session> worker::* session = &worker::control,
    bool waits_out_silence                             = false);
  /// One round of health calls: runs @p sql on every worker's second session, and keeps each
  /// answer for status(): whether the worker answered, and the `query` column if the answer has
  /// one.
  /// @param patience How long one call waits, and then the question whether a worker that gave
  ///        no answer is still there.
  /// @param lost_after A worker that is gone (it cannot be reached, its process exited, or its
  ///        Quack port takes no connection), or one that is there and has given no answer for
  ///        this long while no statement had the turn, is lost: the cluster fails, and the
  ///        statement that runs is cancelled as one that lost a worker. A worker that is there
  ///        and gives no answer while a statement has the turn is late: it is reported, and the
  ///        statement goes on. A registered worker whose answer has a `boot_id` column with
  ///        another value than the process that joined is lost too: its launcher restarted it.
  ///        0 only reports.
  void check_workers(std::string const& sql,
                     std::chrono::milliseconds patience,
                     std::chrono::seconds lost_after);
  /// Whether a round of health calls found worker @p index lost since the workers started.
  bool lost(uint32_t index);
  /// Answers a catalog read from a second session of worker 0, without the turn. The workers'
  /// catalogs are the same, but that session is not the one statements run on: it has neither
  /// their temporary objects nor the settings and variables they set.
  /// @return Null if the workers are not ready, still replay the DDL log after a start, or worker
  ///         0 does not answer: the read then takes the turn like any statement.
  std::shared_ptr<worker_result> read_catalog(duckdb::ClientContext& context,
                                              std::string const& sql);
  /// What an error means that came while worker 0's result was read, after every worker had
  /// answered. By the holder of the turn.
  verdict stream_broke(query const& q, duckdb::ErrorData const& error);

  struct worker_status {
    uint32_t index;
    std::string name;
    bool registered;
    int64_t pid;
    std::string gpu;
    std::string host;
    std::string uri;
    /// The worker's process: up or exited.
    std::string state;
    cluster_state cluster;
    /// Why the cluster is stopped, failed, or waiting for workers; while it is ready, a saved DDL
    /// entry skipped on replay or a failure to save the DDL log.
    std::string error;
    /// The worker's last failure to join, to answer, or to keep running; empty if none.
    std::string last_error;
    /// The worker's last answer to the health call: "ok", for how long it has been late, or why
    /// it gave none; empty before the first call.
    std::string health;
    /// The distributed query the worker said it runs, or 0.
    uint64_t worker_query = 0;
  };
  std::vector<worker_status> status();
  uint64_t last_query_id();
  /// The query number of the statement running now, or 0.
  uint64_t running_query_id();
  /// Test hook (`sirius_gateway_test_signal`): sends @p signal to worker @p index's process, or for
  /// a registered worker, to the sirius_gateway_test_serve process that serves it.
  /// @param resume_after If not 0, SIGCONT follows that long after: a stopped worker goes on.
  void signal_worker(uint32_t index, int signal, std::chrono::milliseconds resume_after = {});
  /// Test hook: the signal is sent when the next statement is about to go to the workers, so that
  /// the statement loses the worker, or with @p resume_after waits for it.
  void signal_worker_at_next_statement(uint32_t index,
                                       int signal,
                                       std::chrono::milliseconds resume_after = {});
  /// Test hook (`sirius_gateway_test_serve`): starts a DuckDB that runs @p init_sql, then serves
  /// Quack on 127.0.0.1:@p port, for tests to register as a worker. It ends with the gateway.
  void test_serve(start_options const& options,
                  uint32_t port,
                  std::string const& token,
                  std::string const& init_sql);
  uint64_t waiting();
  std::vector<log_entry> ddl_log();
  [[nodiscard]] std::vector<std::string> worker_connect_sql(start_options const& options,
                                                            std::string const& name) const;
  /// The DDL log for a reader that keeps a copy of what it defines.
  struct log_view {
    log_position end;
    /// The entries the reader has not seen: all of them if its generation is old.
    std::vector<log_entry> entries;
    std::string worker_init;
  };
  /// @param seen Where the reader stands.
  log_view ddl_log_from(log_position seen);
  log_position ddl_log_end();
  /// True until a start took the settings: the workers' init statement and a saved DDL log are
  /// not known before.
  bool never_started();

 private:
  struct worker_plan {
    std::vector<worker> workers;
    std::string token;  ///< the spawned workers' Quack token
    std::string peers;  ///< every worker's exchange address, for sirius_exchange_peers
  };
  /// The workers that a start with @p options runs: the spawned ones, then the registered ones by
  /// name. Only checks and prepares.
  /// @throws duckdb::InvalidInputException for options or registered workers that a start refuses.
  worker_plan plan_workers(start_options const& options);
  void start_locked(duckdb::ClientContext& context,
                    start_options options,
                    bool discard_log = false);
  /// Attaches to @p r and opens its session, retrying until @p patience runs out or @p give_up
  /// is set. With @p join, a registered worker still running the process the gateway last saw is
  /// asked to exit if that process has joined, and its replacement waited for.
  void connect_worker(worker& r,
                      start_options const& options,
                      std::chrono::seconds patience,
                      bool join,
                      std::atomic<bool> const& give_up);
  /// Workers whose Quack port takes no connection within @p patience; probed in parallel, outside
  /// state_mutex_. Spawned workers are left to worker_exited.
  std::vector<uint32_t> unreachable_registered(std::chrono::milliseconds patience);
  /// Whether worker @p index is still there: a spawned worker by its process, a registered one by
  /// its Quack port, which gets @p patience to take a connection, outside state_mutex_.
  bool still_there(uint32_t index, std::chrono::milliseconds patience);
  /// Under state_mutex_: the registered worker named @p name, or null.
  worker_spec* find_registered(std::string const& name);
  void stop_locked();
  /// With no workers running, answers a catalog read from the gateway's own catalog.
  /// @return Whether it did; false for any other statement.
  bool answer_from_gateway(std::string const& sql, chunk_sink& out);
  /// Leaves the workers ready for a statement: starts them if none run, and restarts them all if
  /// the cluster is failed or a worker is gone. A replay does neither.
  void make_ready(duckdb::ClientContext& context, bool replay);
  /// Before the dispatch of a read: worker 0 describes its plan, once per query, and every worker
  /// is given the description for @p q's number, so that none decides a plan of its own. A read
  /// that worker 0 says has no distributed plan (an empty description) runs as without this.
  /// @param watch The client's sink: closed, it cancels the describe.
  /// @return The error that ends the run: the describe was cancelled, failed, returned no
  ///         description or left the workers unfit, or a worker did not take the description
  ///         (the read is not sent, and the workers keep serving). A worker that is gone is
  ///         lost: the cluster fails, and the read can run again.
  verdict share_plan(query& q, chunk_sink& watch);
  /// Before any call of a statement: the result that the statement before passed on is closed on
  /// a thread of its own, and DuckDB refuses a statement on a connection whose result is open.
  /// Waits for worker 0's connection to have none.
  /// @param grace The cancel grace of the statement; the wait is that long, and 5 s at least.
  /// @return The error, if the result is still open after the wait: the workers are then failed.
  verdict await_closed_result(std::chrono::seconds grace);
  /// Whether @p q may still be sent: not if the client left, its timeout passed, or the workers
  /// failed meanwhile, such as in a round of health calls.
  /// @return The error that ends the run, if it may not.
  verdict stopped_before_send(query const& q, chunk_sink& watch);
  /// Hands @p q to the dispatcher, and fails the cluster if the run left the workers unfit.
  run_outcome dispatch(query& q, chunk_sink& out);
  /// What the workers' outcomes amount to; `why` is none if every worker succeeded. Fails the
  /// cluster for the kinds that leave the workers out of step.
  /// @param changes Whether the statement changes state.
  verdict classify(run_outcome const& ran, query const& q, bool changes);
  /// Appends a statement that every worker ran to the DDL log, if @p logged, and saves the log.
  /// A logged statement is kept also if the cluster failed since: the restart replays it.
  /// @throws duckdb::IOException if the cluster failed since a statement that is not logged ran.
  void log_change(duckdb::ClientContext& context, std::string const& sql, bool logged);
  /// Under state_mutex_: the cluster is failed for @p reason, unless it already was.
  void fail_locked(std::string reason);
  /// Starts fresh workers with the last options and replays the DDL log on them; an empty log is
  /// first loaded from `sirius_gateway_state_dir`, as a gateway that restarted has. An entry
  /// from the in-memory log that fails fails the cluster; one loaded from the file that fails on
  /// every worker is dropped from the log and the file, and named in the status error column.
  void recover_locked(duckdb::ClientContext& context);
  /// Before any sirius_gateway_start or sirius_gateway_stop, and with no workers running: starts
  /// the registered workers with the current settings and replays the DDL log, as
  /// sirius_gateway_start(0) followed by a restart would. Throws while fewer than
  /// `sirius_gateway_min_workers` workers are registered, once wait_for_workers gave up.
  void auto_start_locked(duckdb::ClientContext& context);

  duckdb::DatabaseInstance& db_;
  std::shared_ptr<const telemetry_context> telemetry_ = telemetry_context::create();
  /// The calls on the workers' first sessions: the dispatcher's, and the session setup's.
  std::unique_ptr<worker_calls> calls_;
  /// How a query runs on the workers.
  std::unique_ptr<dispatcher> dispatcher_;

  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<uint64_t> queue_;
  uint64_t next_ticket_ = 0;
  /// The client session of the turn's holder, if any.
  duckdb::ClientContext const* turn_holder_ = nullptr;

  /// Guards the fields below for readers that do not hold the turn.
  std::mutex state_mutex_;
  /// Signalled when workers are registered or dropped, and when auto start ends.
  std::condition_variable workers_cv_;
  /// Statements in wait_for_workers, and the sirius_gateway_min_workers they wait for.
  std::size_t join_waiters_  = 0;
  uint64_t join_min_workers_ = 0;
  /// Per worker name: its last failure, for sirius_gateway_status.
  std::map<std::string, std::string> last_errors_;
  std::vector<worker> workers_;
  std::vector<worker_spec> registered_;
  std::vector<worker> test_servers_;
  start_options options_;
  cluster_state state_ = cluster_state::stopped;
  /// The workers replay the DDL log after a start: their catalog is not whole yet.
  bool replaying_ = false;
  /// Whether a statement with no workers running starts the registered ones itself; an explicit
  /// sirius_gateway_start or sirius_gateway_stop clears it.
  bool auto_start_ = true;
  std::string reason_;
  /// Per worker name: its last answer to the health call, when it last answered at all, when it
  /// last gave no answer while a statement ran, and whether it has been late since it answered.
  struct health {
    std::string text;
    uint64_t query = 0;
    std::chrono::steady_clock::time_point answered;
    std::chrono::steady_clock::time_point excused;
    bool late = false;
    /// The boot id of a health answer was once the one the worker joined with: the two come from
    /// two settings, and only ids that can agree tell a restart.
    bool paired = false;
  };
  std::map<std::string, health> health_;
  /// Workers that a round of health calls found lost, since the workers started.
  std::set<uint32_t> lost_;
  /// Set by signal_worker_at_next_statement until the next statement takes it.
  std::optional<std::tuple<uint32_t, int, std::chrono::milliseconds>> armed_signal_;
  /// The query on the workers now, for a round of health calls to cancel; null if none.
  query* running_          = nullptr;
  uint64_t control_serial_ = 0;
  /// Counts the stops of the workers: an answer of a call that began under another count is of
  /// workers that are gone.
  uint64_t stops_ = 0;
  /// When the last statement that was sent to the workers gave its turn back.
  std::chrono::steady_clock::time_point turn_ended_;
  /// Whether the statement that has the turn waits for the workers to take worker 0's plan.
  bool giving_plan_ = false;
  /// Whether the statement that has the turn was sent to the workers.
  bool sent_                 = false;
  uint64_t query_id_         = 0;
  uint64_t running_query_id_ = 0;
  std::vector<log_entry> ddl_log_;
  uint64_t log_generation_ = 0;
  /// ddl_log_ was read from the state directory and no replay of it has finished: its entries
  /// may fail for reasons outside the log, and are then skipped rather than fatal.
  bool saved_log_pending_ = false;
  /// A fresh start discarded the log and no start has succeeded since: the saved file is still
  /// there, and is not loaded.
  bool saved_log_discarded_ = false;
};

/// @throws duckdb::InvalidInputException for a text of several statements: a worker commits each
/// on its own, so if a later one failed the earlier ones would stay, and nothing would log them.
void refuse_several_statements(std::string const& sql);
/// Whether a fresh worker must see the effect of @p sql again: everything but a read. Parse only;
/// a text that does not parse changes nothing.
bool changes_state(std::string const& sql);
/// Whether @p sql is one EXPLAIN that runs nothing: any but an EXPLAIN ANALYZE.
bool explains_only(std::string const& sql);
/// Whether @p sql only reads the catalog: SELECTs that write nothing and whose every source, at
/// any depth, is a `duckdb_*()`, `pragma_*()` or `sirius_worker_info()` table function or one of
/// the statement's CTEs. Quack sends such reads on every client's ATTACH. @p touches is set when
/// one of those functions is read, which `SELECT 1` does not.
bool reads_only_catalog(std::string const& sql, bool* touches = nullptr);
/// Whether @p sql is one SELECT that calls sirius_worker_info() and no other function, and reads
/// nothing else: a read that changes nothing, which the gateway's copy cannot bind.
bool reads_only_worker_info(std::string const& sql);
/// Whether @p sql carries credentials (CREATE SECRET, a secret-like setting, an ATTACH token),
/// which the gateway neither saves nor shows.
bool holds_credentials(std::string const& sql);

/// Fills @p options from the `sirius_gateway_*` settings of @p context.
void read_settings(duckdb::ClientContext& context, start_options& options);

/// The SQL worker @p index's session runs to join the exchange of @p peers ("host:port" of every
/// worker, by worker): with Sirius, the exchange settings, then the peers, then the worker, which
/// connects; last, options.worker_init.
std::vector<std::string> worker_setup_sql(start_options const& options,
                                          std::string const& peers,
                                          uint32_t index);

/// Worker process lifecycle; `worker_supervisor.cpp`.
/// Runs the DuckDB binary on this host; @p init_sql runs before the worker serves Quack.
void spawn_worker(start_options const& options,
                  std::string const& token,
                  worker& r,
                  std::string const& init_sql = {});
/// @p host as an IPv4 address: NIXL takes only numeric peer addresses.
std::string numeric_address(std::string const& host);
/// Whether a TCP connection to @p host:@p port opens within @p patience.
bool accepts_connections(std::string const& host,
                         uint32_t port,
                         std::chrono::milliseconds patience);
/// Closes the worker's stdin, waits briefly for it to exit, then kills it.
void end_worker(worker& r);
/// Whether the worker's process is gone; reaps it. A registered worker has no process here, and is
/// never gone by this test.
bool worker_exited(worker& r);
std::string log_path(start_options const& options, uint32_t index);

}  // namespace sirius_gateway
