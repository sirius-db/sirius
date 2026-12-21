#include "coordinator.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/parser/keyword_helper.hpp"

#include <signal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <optional>
#include <thread>
#include <utility>

namespace sirius_gateway {

using duckdb::Connection;
using duckdb::KeywordHelper;
using std::chrono::steady_clock;
using namespace std::chrono_literals;

/// One send's calls, shared with the threads that run them so a call the gateway gives up on can
/// finish on its own.
struct worker_calls::calls {
  struct call {
    std::shared_ptr<Connection> channel;
    std::vector<std::string> statements;
    std::unique_ptr<duckdb::QueryResult> result;
    std::optional<duckdb::ErrorData> error;
    /// The last statement is submitted, not run to its end: its result is read as a stream.
    bool lazy = false;
    bool done = false;  // under mutex
    /// Under mutex: whether the worker may still run its statements. A lazy call that returned
    /// left a result that worker 0 still computes, until the send hands it on.
    bool running() const { return !done || (lazy && result && !error); }
  };
  explicit calls(std::size_t workers) : each(workers), remaining(workers) {}
  /// Runs the statements of worker @p index, on a thread of its own.
  void run(std::size_t index);

  std::vector<call> each;
  /// Set once the statement is cancelled: no worker starts another statement of its list.
  std::atomic<bool> cancel{false};
  /// The statement that cancels these calls' query by its number; empty: quack_cancel.
  std::string cancel_sql;
  std::mutex mutex;
  std::condition_variable changed;
  std::size_t remaining;
};

/// Sends the cancel every 100 ms to one worker while its call is still running, until told to
/// stop: the query's own cancel statement on the worker's second session, or quack_cancel on the
/// first, which has no number. A cancel to a worker that does not answer blocks, so each worker
/// has its own, apart from the send, which never waits on them for long.
struct worker_calls::canceller {
  std::shared_ptr<calls> shared;
  std::size_t index = 0;  // of the worker's call in shared->each
  std::string catalog;
  std::string session;  // the worker session's Quack connection id
  std::atomic<bool> stop{false};
  std::mutex mutex;
  std::condition_variable finished_cv;
  bool finished = false;

  static void run(duckdb::DatabaseInstance& db,
                  second_session const& control,
                  std::shared_ptr<canceller> self);
};

void worker_calls::calls::run(std::size_t index)
{
  auto& call = each[index];
  std::unique_ptr<duckdb::QueryResult> result;
  std::optional<duckdb::ErrorData> error;
  try {
    for (auto const& sql : call.statements) {
      if (cancel) {
        error = duckdb::ErrorData(duckdb::ExceptionType::INTERRUPT,
                                  "cancelled before this worker started it");
        break;
      }
      result = call.lazy && &sql == &call.statements.back() ? call.channel->Submit(sql)
                                                            : call.channel->Query(sql);
      if (result->HasError()) {
        error = result->GetErrorObject();
        break;
      }
    }
  } catch (std::exception& e) {
    error = duckdb::ErrorData(e);
  }
  std::lock_guard lock{mutex};
  call.result = std::move(result);
  call.error  = std::move(error);
  call.done   = true;
  --remaining;
  changed.notify_all();
}

void worker_calls::canceller::run(duckdb::DatabaseInstance& db,
                                  second_session const& control,
                                  std::shared_ptr<canceller> self)
{
  try {
    Connection admin{db};
    bool reported = false;
    // Once at least: worker 0 gets the cancel of a lazy call even if the send ends at once.
    do {
      {
        std::lock_guard lock{self->shared->mutex};
        if (!self->shared->each[self->index].running()) { break; }
      }
      if (self->shared->cancel_sql.empty()) {
        admin.Query("FROM quack_cancel(" + KeywordHelper::WriteQuoted(self->catalog) + ", " +
                    KeywordHelper::WriteQuoted(self->session) + ")");
      } else if (auto const why =
                   control(static_cast<uint32_t>(self->index), self->shared->cancel_sql);
                 !why.empty() && !std::exchange(reported, true)) {
        std::fprintf(stderr,
                     "sirius_gateway: the cancel on worker %zu's second session failed: %s\n",
                     self->index,
                     why.c_str());
      }
      std::this_thread::sleep_for(100ms);
    } while (!self->stop);
  } catch (std::exception& e) {  // the send's grace period still bounds the statement
    std::fprintf(
      stderr, "sirius_gateway: the cancel of %s stopped: %s\n", self->catalog.c_str(), e.what());
  }
  std::lock_guard lock{self->mutex};
  self->finished = true;
  self->finished_cv.notify_all();
}

worker_calls::worker_calls(duckdb::DatabaseInstance& db,
                           std::mutex& workers_mutex,
                           second_session control)
  : db_(db), workers_mutex_(workers_mutex), control_(std::move(control))
{
}

worker_calls::~worker_calls() = default;

void close_apart(std::shared_ptr<void> result)
{
  if (!result) { return; }
  try {
    std::thread([result = std::move(result)]() mutable { result.reset(); }).detach();
  } catch (std::exception&) {  // no thread: closed here, with the thread's function
  }
}

run_outcome statement_dispatcher::run(query& q, std::vector<worker>& workers, chunk_sink& out)
{
  std::vector<std::string> statements;
  if (!q.settings.number_setting.empty()) {
    statements.push_back("SET " + q.settings.number_setting + " = " + std::to_string(q.number));
  }
  // Catalog reads run on DuckDB alone: Sirius cannot plan some of them, and with fallback off
  // that would fail every client's ATTACH. The workers' catalogs are the same, so worker 0's answer
  // is still everyone's.
  if (q.settings.on_cpu) { statements.push_back("SET gpu_execution = false"); }
  if (q.settings.sirius_worker) {
    // Each retry keeps the query UUID and replaces the attempt UUID on every worker.
    auto const attempt = q.telemetry.attempt_uuid();
    if (!attempt.empty()) {
      statements.push_back("SET sirius_telemetry_query_uuid = " +
                           duckdb::Value(q.telemetry.query_uuid()).ToSQLString());
      statements.push_back("SET sirius_telemetry_query_attempt_uuid = " +
                           duckdb::Value(attempt).ToSQLString());
    }
  }
  statements.push_back(q.sql);
  // The cancel names this query, so one that comes late finds nothing to stop.
  auto limits = q.settings;
  limits.cancel_sql =
    duckdb::StringUtil::Replace(limits.cancel_sql, "{query}", std::to_string(q.number));
  auto ran = calls_.send(workers,
                         std::vector<std::vector<std::string>>(workers.size(), statements),
                         limits,
                         &out,
                         out.lazy(),
                         q.started);
  if (q.settings.on_cpu) { restore_gpu(workers, workers.size(), limits, ran); }
  bool const answered = std::none_of(
    ran.workers.begin(), ran.workers.end(), [](auto const& one) { return one.error.has_value(); });
  if (answered) {
    // Only worker 0's answer is returned: the others are released before it is read.
    for (std::size_t i = 1; i < ran.workers.size(); ++i) {
      ran.workers[i].result.reset();
    }
    out.take(std::move(ran.workers[0].result));
  } else if (out.lazy()) {
    // Worker 0's result is one that nobody reads.
    close_apart(std::shared_ptr<duckdb::QueryResult>(std::move(ran.workers[0].result)));
  }
  return ran;
}

void statement_dispatcher::restore_gpu(std::vector<worker>& workers,
                                       std::size_t count,
                                       run_settings limits,
                                       run_outcome& ran)
{
  // Not after a kill: the cluster is failed then, and the restore would wait behind the call
  // that is stuck.
  if (!ran.killed.empty()) { return; }
  // Runs even after a cancel: the client's interrupt must not leave GPU execution off. A
  // grace period of 0 is no timeout, so the restore gets one second at least.
  limits.timeout_s = std::max<uint64_t>(limits.grace_s, 1);
  std::vector<std::vector<std::string>> statements(workers.size());
  std::fill_n(statements.begin(), count, std::vector<std::string>{"SET gpu_execution = true"});
  auto const restored = calls_.send(workers, statements, limits, nullptr);
  for (uint32_t i = 0; i < restored.workers.size() && ran.broken.empty(); ++i) {
    if (!restored.workers[i].error) { continue; }
    ran.broken = "worker " + std::to_string(i) + " could not turn gpu_execution back on: " +
                 restored.workers[i].error->RawMessage();
  }
}

run_outcome statement_dispatcher::describe(query& q,
                                           std::vector<worker>& workers,
                                           chunk_sink& watch,
                                           bool on_cpu)
{
  // Worker 0 alone, on its first session: it plans with the settings of the session that the
  // statement then runs on.
  std::vector<std::vector<std::string>> statements(workers.size());
  // The session holds the query's number meanwhile, so the cancel of that number finds the call.
  if (!q.settings.number_setting.empty()) {
    statements[0].push_back("SET " + q.settings.number_setting + " = " + std::to_string(q.number));
  }
  if (on_cpu) { statements[0].push_back("SET gpu_execution = false"); }
  statements[0].push_back(duckdb::StringUtil::Replace(
    q.settings.describe_sql, "{sql}", KeywordHelper::WriteQuoted(q.sql)));
  auto limits = q.settings;
  limits.cancel_sql =
    duckdb::StringUtil::Replace(limits.cancel_sql, "{query}", std::to_string(q.number));
  auto ran = calls_.send(workers, statements, limits, &watch, false, q.started);
  if (on_cpu) { restore_gpu(workers, 1, limits, ran); }
  auto& answer = ran.workers[0];
  if (answer.error) { return ran; }
  // The answer is one row with one BLOB. An empty BLOB is worker 0's word that the read has no
  // distributed plan. Anything else is no description, and no leave to run the read without one.
  auto const row = answer.result ? answer.result->Fetch() : nullptr;
  auto const bytes =
    row && row->size() == 1 && row->ColumnCount() == 1 ? row->GetValue(0, 0) : duckdb::Value();
  if (bytes.IsNull() || bytes.type().id() != duckdb::LogicalTypeId::BLOB) {
    answer.error = duckdb::ErrorData(
      duckdb::ExceptionType::IO,
      "the describe statement did not return one row with one BLOB, which is the plan's "
      "description");
    return ran;
  }
  q.description = duckdb::StringValue::Get(bytes);
  return ran;
}

void statement_dispatcher::cancel(query const&, std::vector<worker>& workers)
{
  calls_.cancel(workers);
}

void worker_calls::cancel(std::vector<worker>& workers)
{
  std::lock_guard lock{running_mutex_};
  cancelled_ = true;
  cancel_running(workers);
}

void worker_calls::forget_cancel()
{
  std::lock_guard lock{running_mutex_};
  cancelled_ = false;
}

void worker_calls::cancel_running(std::vector<worker>& workers)
{
  if (!running_ || running_->cancel.exchange(true)) { return; }
  for (auto const& r : workers) {
    auto one     = std::make_shared<canceller>();
    one->shared  = running_;
    one->index   = r.index;
    one->catalog = r.catalog;
    one->session = r.session;
    cancelling_.push_back(one);
    std::thread(canceller::run, std::ref(db_), control_, std::move(one)).detach();
  }
}

run_outcome worker_calls::send(std::vector<worker>& workers,
                               std::vector<std::vector<std::string>> const& statements,
                               run_settings const& settings,
                               chunk_sink* watch,
                               bool lazy,
                               steady_clock::time_point started)
{
  auto shared          = std::make_shared<calls>(workers.size());
  shared->each[0].lazy = lazy;
  shared->cancel_sql   = settings.cancel_sql;
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < workers.size(); ++i) {
    shared->each[i].channel    = workers[i].channel;
    shared->each[i].statements = statements[i];
  }
  threads.reserve(workers.size());
  {
    // A cancel that came between the statement's sends: no call of this one starts.
    std::lock_guard lock{running_mutex_};
    if (cancelled_) { shared->cancel = true; }
  }
  try {
    for (std::size_t i = 0; i < workers.size(); ++i) {
      threads.emplace_back([shared, i] { shared->run(i); });
    }
  } catch (...) {
    // Some workers already run the statement and the others never will: the caller fails the
    // cluster.
    shared->cancel = true;
    for (auto& started : threads) {
      started.join();
    }
    throw;
  }
  {
    std::lock_guard lock{running_mutex_};
    running_ = shared;
    // The cancel came when the statement had no calls to stop.
    if (cancelled_) { cancel_running(workers); }
  }

  run_outcome out;
  std::optional<steady_clock::time_point> cancelled_at;
  std::optional<steady_clock::time_point> killed_at;
  // The calls that the cancel found running: their errors can be the cancel's own.
  std::vector<bool> running_at_cancel(workers.size(), false);
  for (;;) {
    {
      std::unique_lock lock{shared->mutex};
      if (shared->changed.wait_for(lock, 100ms, [&] { return shared->remaining == 0; })) { break; }
    }
    auto const now = steady_clock::now();
    if (!cancelled_at) {
      if (watch && watch->closed()) {
        out.cancelled = "interrupted";
      } else if (settings.timeout_s != 0 &&
                 now - started > std::chrono::seconds(settings.timeout_s)) {
        out.cancelled = "timed out after " + std::to_string(settings.timeout_s) + " s";
      } else if (shared->cancel) {
        out.cancelled = "cancelled";
      } else {
        continue;
      }
      cancelled_at = now;
      {
        std::lock_guard lock{shared->mutex};
        for (std::size_t i = 0; i < workers.size(); ++i) {
          running_at_cancel[i] = shared->each[i].running();
        }
      }
      std::lock_guard lock{running_mutex_};
      cancel_running(workers);
    } else if (!killed_at && now - *cancelled_at > std::chrono::seconds(settings.grace_s)) {
      // A spawned worker's process is the gateway's own: killing it ends the call. A registered
      // one is left to the cluster's failure, which the next statement's restart handles.
      killed_at = now;
      std::lock_guard workers_lock{workers_mutex_};
      std::lock_guard lock{shared->mutex};
      for (uint32_t i = 0; i < workers.size(); ++i) {
        if (!shared->each[i].running()) { continue; }
        out.killed.push_back(i);
        if (workers[i].pid > 0) { kill(workers[i].pid, SIGKILL); }
      }
    } else if (killed_at && now - *killed_at > 10s) {
      break;  // the calls still stuck are abandoned
    }
  }

  std::vector<std::shared_ptr<canceller>> cancelling;
  {
    std::lock_guard lock{running_mutex_};
    running_.reset();
    cancelling.swap(cancelling_);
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
  out.workers.resize(workers.size());
  for (std::size_t i = 0; i < workers.size(); ++i) {
    auto& call               = shared->each[i];
    out.workers[i].cancelled = running_at_cancel[i];
    if (call.done) {
      threads[i].join();
      out.workers[i].result = std::move(call.result);
      out.workers[i].error  = std::move(call.error);
    } else {
      threads[i].detach();
      out.workers[i].abandoned = true;
      out.workers[i].error     = duckdb::ErrorData(
        duckdb::ExceptionType::IO, "worker " + std::to_string(i) + " did not answer; abandoned");
    }
  }
  return out;
}

}  // namespace sirius_gateway
