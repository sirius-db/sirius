#pragma once

#include "duckdb.hpp"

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
#include <string>
#include <vector>

namespace sirius_gateway {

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

/// One worker process and the gateway's one session on it.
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
  cancelled
};

/// What became of one run of a statement: nothing wrong, or the error for the client and its kind.
struct verdict {
  failure why = failure::none;
  /// Set unless `why` is none.
  std::optional<duckdb::ErrorData> error;
};

/// One DDL log entry. `secret`: it carries credentials, so it is replayed, but neither saved nor
/// shown.
struct log_entry {
  std::string sql;
  bool secret = false;
};

/// Per-database gateway: the workers, the FIFO of statements, the query number K and the DDL log.
/// Every statement, and every start, stop and restart, takes the one turn in arrival order.
class gateway_state {
 public:
  explicit gateway_state(duckdb::DatabaseInstance& db) : db_(db) {}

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
  };
  std::vector<worker_status> status();
  uint64_t last_query_id();
  /// The query number of the statement running now, or 0.
  uint64_t running_query_id();
  /// Test hook (`sirius_gateway_test_signal`): sends @p signal to worker @p index's process, or for
  /// a registered worker, to the sirius_gateway_test_serve process that serves it.
  void signal_worker(uint32_t index, int signal);
  /// Test hook (`sirius_gateway_test_serve`): starts a DuckDB that runs @p init_sql, then serves
  /// Quack on 127.0.0.1:@p port, for tests to register as a worker. It ends with the gateway.
  void test_serve(start_options const& options,
                  uint32_t port,
                  std::string const& token,
                  std::string const& init_sql);
  uint64_t waiting();
  std::vector<log_entry> ddl_log();

 private:
  class turn;
  struct outcome {
    std::unique_ptr<duckdb::QueryResult> result;
    std::optional<duckdb::ErrorData> error;
    /// The gateway gave up on the call, so the worker is lost.
    bool abandoned = false;
    /// The call was still running when the fan-out cancelled its calls, so its error can be the
    /// cancel's own.
    bool cancelled = false;
  };
  /// When a fan-out cancels its calls: the client interrupting, and the statement timeout.
  struct fan_out_policy {
    bool watch_client  = true;
    uint64_t timeout_s = 0;
    uint64_t grace_s   = 30;
  };
  struct fan_out_result {
    std::vector<outcome> outcomes;
    /// Why the calls were cancelled; empty if they were not.
    std::string cancelled;
    /// Workers killed because they did not stop within the grace period after the cancel.
    std::vector<uint32_t> killed;
  };

  /// Before a statement takes its turn, while the registered workers wait to start: waits until
  /// `sirius_gateway_min_workers` are registered, for at most `sirius_gateway_join_wait` seconds,
  /// or until the client interrupts. Registering takes the turn, so the wait must not hold it.
  void wait_for_workers(duckdb::ClientContext& context, std::string const& sql);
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
  /// Under state_mutex_: the registered worker named @p name, or null.
  worker_spec* find_registered(std::string const& name);
  void stop_locked();
  /// One run of @p sql, in phases: answer_from_gateway, make_ready, the query number, dispatch,
  /// classify, log_change, then worker 0's result.
  /// @param replay Whether @p sql comes from the DDL log, so is neither logged nor recovered.
  /// @param result If not null, receives worker 0's result when the verdict has no error.
  /// @throws duckdb::IOException if no workers can run it.
  verdict run_locked(duckdb::ClientContext& context,
                     std::string const& sql,
                     bool replay,
                     std::shared_ptr<worker_result>* result = nullptr);
  /// With no workers running, a catalog read's answer from the gateway's own catalog; null for
  /// any other statement.
  std::shared_ptr<worker_result> answer_from_gateway(std::string const& sql);
  /// Leaves the workers ready for a statement: starts them if none run, and restarts them all if
  /// the cluster is failed or a worker is gone. A replay does neither.
  void make_ready(duckdb::ClientContext& context, bool replay);
  /// Sends @p sql to every worker as query @p query; a catalog read runs with GPU execution off.
  fan_out_result dispatch(duckdb::ClientContext& context,
                          std::string const& sql,
                          uint64_t query,
                          fan_out_policy policy);
  /// What the workers' outcomes amount to; `why` is none if every worker succeeded. Fails the
  /// cluster for the kinds that leave the workers out of step.
  /// @param changes Whether the statement changes state.
  verdict classify(fan_out_result const& ran, uint64_t query, fan_out_policy policy, bool changes);
  /// Appends a statement that every worker ran to the DDL log, if @p logged, and saves the log.
  /// @throws duckdb::IOException if the cluster failed since the statement ran.
  void log_change(duckdb::ClientContext& context, std::string const& sql, bool logged);
  /// Runs @p statements on every worker, each worker's in order, workers in parallel. If @p context
  /// is interrupted or the timeout passes, no worker starts another statement, and quack_cancel is
  /// sent every 100 ms to each worker still running; a worker still running after the grace period
  /// is killed, and a call still stuck after that is abandoned.
  fan_out_result fan_out(duckdb::ClientContext& context,
                         std::vector<std::vector<std::string>> const& statements,
                         fan_out_policy policy);
  fan_out_policy client_policy(duckdb::ClientContext& context);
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

  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<uint64_t> queue_;
  uint64_t next_ticket_ = 0;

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
  /// Whether a statement with no workers running starts the registered ones itself; an explicit
  /// sirius_gateway_start or sirius_gateway_stop clears it.
  bool auto_start_ = true;
  std::string reason_;
  uint64_t query_id_         = 0;
  uint64_t running_query_id_ = 0;
  std::vector<log_entry> ddl_log_;
  /// ddl_log_ was read from the state directory and no replay of it has finished: its entries
  /// may fail for reasons outside the log, and are then skipped rather than fatal.
  bool saved_log_pending_ = false;
  /// A fresh start discarded the log and no start has succeeded since: the saved file is still
  /// there, and is not loaded.
  bool saved_log_discarded_ = false;
};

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
