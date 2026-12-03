#include "coordinator.hpp"

namespace sirius_gateway {

char const* to_string(phase at)
{
  switch (at) {
    case phase::received: return "received";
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

/// Shows the statement in queries() from its arrival: among the live ones until it ends, then
/// among the ended ones.
class coordinator::record {
 public:
  record(coordinator& owner, query& q) : owner_(owner), q_(q)
  {
    std::lock_guard lock{owner_.mutex_};
    arrival_ = owner_.arrivals_++;
    owner_.live_.emplace(arrival_, row());
  }
  ~record()
  {
    // Left by an exception before the statement ended: the client interrupted it in the queue, or
    // no workers could run it.
    if (q_.at != phase::done && q_.at != phase::failed && q_.at != phase::cancelled) {
      q_.at = phase::failed;
    }
    constexpr std::size_t kept = 32;
    std::lock_guard lock{owner_.mutex_};
    owner_.live_.erase(arrival_);
    owner_.ended_.push_front(row());
    if (owner_.ended_.size() > kept) { owner_.ended_.pop_back(); }
  }

  void move(phase at)
  {
    q_.at = at;
    std::lock_guard lock{owner_.mutex_};
    owner_.live_[arrival_] = row();
  }

  void end(failure why)
  {
    q_.why = why;
    q_.at  = why == failure::none        ? phase::done
             : why == failure::cancelled ? phase::cancelled
                                         : phase::failed;
  }

 private:
  query_status row() const { return {q_.number, q_.at, q_.attempts, q_.why, q_.sql}; }

  coordinator& owner_;
  query& q_;
  std::uint64_t arrival_ = 0;
};

std::shared_ptr<worker_result> coordinator::accept(duckdb::ClientContext& context,
                                                   std::string const& sql)
{
  query q;
  q.sql = sql;
  record shown{*this, q};
  try {
    refuse_several_statements(sql);
    gateway_.wait_for_workers(context, sql);
    shown.move(phase::queued);
    gateway_state::turn turn{gateway_, context};
    shown.move(phase::running);
    client_sink out{context};
    auto const ran = gateway_.run_locked(context, q, false, out);
    shown.end(ran.why);
    if (ran.error) { ran.error->Throw(); }
    return out.result;
  } catch (duckdb::InterruptException&) {
    shown.end(failure::cancelled);
    throw;
  } catch (...) {
    // Thrown, not returned as a verdict: no worker ran it, or the cluster failed right after.
    if (q.why == failure::none) {
      shown.end(q.attempts == 0 ? failure::refused : failure::worker_lost);
    }
    throw;
  }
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
