/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sirius::spill_provenance {

/**
 * @brief Accounting of which producer pipelines' batches get spilled and restored.
 *
 * Enabled with SIRIUS_SPILL_PROVENANCE=1 (or SIRIUS_SPILL_TRACE_DIR); prints one summary line
 * per producer label to stderr when a query finishes. Batches are tagged when a sink publishes
 * them, keyed by the producer pipeline's operator chain; spills and GPU restores look the tag up by
 * batch id.
 */
inline bool enabled()
{
  static bool const on = [] {
    char const* v = std::getenv("SIRIUS_SPILL_PROVENANCE");
    return (v != nullptr && v[0] == '1') || std::getenv("SIRIUS_SPILL_TRACE_DIR") != nullptr;
  }();
  return on;
}

struct label_stats {
  std::uint64_t produced_batches      = 0;
  std::uint64_t produced_bytes        = 0;
  std::uint64_t spill_events          = 0;
  std::uint64_t spilled_bytes         = 0;
  std::uint64_t spill_ns              = 0;
  std::uint64_t restore_events        = 0;
  std::uint64_t restored_bytes        = 0;
  std::uint64_t restore_ns            = 0;
  std::uint64_t producer_tasks        = 0;
  std::uint64_t producer_task_ns      = 0;
  std::uint64_t producer_output_bytes = 0;
  std::unordered_set<std::uint64_t> spilled_batch_ids;
};

class registry {
 public:
  static registry& get()
  {
    static registry r;
    return r;
  }

  void record_produced(std::uint64_t batch_id, std::string const& label, std::uint64_t bytes)
  {
    std::lock_guard lock(_mutex);
    _batch_label[batch_id] = label;
    auto& s                = _stats[label];
    s.produced_batches++;
    s.produced_bytes += bytes;
  }

  void record_producer_task(std::string const& label, std::uint64_t ns, std::uint64_t out_bytes)
  {
    std::lock_guard lock(_mutex);
    auto& s = _stats[label];
    s.producer_tasks++;
    s.producer_task_ns += ns;
    s.producer_output_bytes += out_bytes;
  }

  void record_spilled(std::uint64_t batch_id, std::uint64_t bytes, std::uint64_t ns)
  {
    std::lock_guard lock(_mutex);
    auto& s = _stats[label_of(batch_id)];
    s.spill_events++;
    s.spilled_bytes += bytes;
    s.spill_ns += ns;
    s.spilled_batch_ids.insert(batch_id);
  }

  void record_restored(std::uint64_t batch_id, std::uint64_t bytes, std::uint64_t ns)
  {
    std::lock_guard lock(_mutex);
    auto& s = _stats[label_of(batch_id)];
    s.restore_events++;
    s.restored_bytes += bytes;
    s.restore_ns += ns;
  }

  void report_and_reset(std::uint64_t query_id)
  {
    std::lock_guard lock(_mutex);
    for (auto const& [label, s] : _stats) {
      if (s.spill_events == 0 && s.restore_events == 0 && s.produced_batches == 0) { continue; }
      std::fprintf(stderr,
                   "[spill_provenance] query=%llu label=\"%s\" produced_batches=%llu "
                   "produced_bytes=%llu spill_events=%llu spilled_distinct_batches=%zu "
                   "spilled_bytes=%llu spill_ms=%.3f restore_events=%llu restored_bytes=%llu "
                   "restore_ms=%.3f producer_tasks=%llu producer_task_ms=%.3f "
                   "producer_output_bytes=%llu\n",
                   static_cast<unsigned long long>(query_id),
                   label.c_str(),
                   static_cast<unsigned long long>(s.produced_batches),
                   static_cast<unsigned long long>(s.produced_bytes),
                   static_cast<unsigned long long>(s.spill_events),
                   s.spilled_batch_ids.size(),
                   static_cast<unsigned long long>(s.spilled_bytes),
                   s.spill_ns / 1e6,
                   static_cast<unsigned long long>(s.restore_events),
                   static_cast<unsigned long long>(s.restored_bytes),
                   s.restore_ns / 1e6,
                   static_cast<unsigned long long>(s.producer_tasks),
                   s.producer_task_ns / 1e6,
                   static_cast<unsigned long long>(s.producer_output_bytes));
    }
    std::fflush(stderr);
    _stats.clear();
    _batch_label.clear();
  }

 private:
  std::string const& label_of(std::uint64_t batch_id)
  {
    static std::string const unregistered = "unregistered";
    auto it                               = _batch_label.find(batch_id);
    return it == _batch_label.end() ? unregistered : it->second;
  }

  std::mutex _mutex;
  std::map<std::string, label_stats> _stats;
  std::unordered_map<std::uint64_t, std::string> _batch_label;
};

inline std::uint64_t elapsed_ns(std::chrono::steady_clock::time_point start)
{
  return static_cast<std::uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
      .count());
}

inline std::uint64_t now_ns()
{
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count());
}

/// Why the current downgrade worker is converting: 'M' monitor request, 'X' any other request;
/// and where the candidate came from: 'R' data repository, 'T' queued task.
struct spill_context {
  char kind   = '?';
  char source = '?';
};
inline thread_local spill_context tl_spill_context;

/// The pipeline task running on this thread, if any.
struct task_context {
  std::int64_t pipeline_id = -1;
  std::int64_t task_id     = -1;
  std::int64_t first_op_id = -1;
};
inline thread_local task_context tl_task_context;

/**
 * @brief Per-query event trace of batch production, consumption, spills and restores.
 *
 * Enabled with SIRIUS_SPILL_TRACE_DIR=<dir>; each query writes <dir>/q<query_id>_<pid>.tsv with
 * one tab-separated event per line, timestamps in steady-clock nanoseconds.
 */
class trace {
 public:
  static trace& get()
  {
    static trace t;
    return t;
  }

  static char const* dir()
  {
    static char const* const d = std::getenv("SIRIUS_SPILL_TRACE_DIR");
    return d;
  }

  static bool on() { return dir() != nullptr; }

  void emit(std::string line)
  {
    std::lock_guard lock(_mutex);
    _lines.push_back(std::move(line));
  }

  void flush(std::uint64_t query_id)
  {
    std::vector<std::string> lines;
    {
      std::lock_guard lock(_mutex);
      lines.swap(_lines);
    }
    std::string path = std::string(dir()) + "/q" + std::to_string(query_id) + "_" +
                       std::to_string(static_cast<long long>(::getpid())) + ".tsv";
    if (std::FILE* f = std::fopen(path.c_str(), "w")) {
      for (auto const& l : lines) {
        std::fputs(l.c_str(), f);
        std::fputc('\n', f);
      }
      std::fclose(f);
    }
  }

 private:
  std::mutex _mutex;
  std::vector<std::string> _lines;
};

inline std::string to_field(std::string const& s) { return s; }
inline std::string to_field(char const* s) { return s; }
inline std::string to_field(char c) { return std::string(1, c); }
template <typename T>
  requires(std::is_arithmetic_v<T> && !std::is_same_v<T, char>)
inline std::string to_field(T v)
{
  return std::to_string(v);
}

/// Every event line is `<now_ns> <kind>` followed by the kind's fields:
///   P produce:   batch, bytes, source pipeline, dest operator id, dest name, port, port type,
///                partition (-1 if unpartitioned), producer label
///   C consume:   batch, tier at lock (G/H/D), pipeline, task, first operator id
///   S spill:     batch, bytes, ns, from tier, to tier, request kind (M/X), source (R/T)
///   R restore:   batch, bytes, ns, then either pipeline and task (restored by a task taking its
///                inputs) or from/to tier, kind and source (moved back to the GPU by a downgrade)
///   D demand:    start ns, pipeline, task, bytes needed, shortfall, bytes freed
///   E task end:  pipeline, task, 1 if it ended by exception
///   Q queue:     0, queued tasks, tasks with GPU inputs, their GPU bytes, GPU bytes in use,
///                GPU capacity, 1 if above the downgrade trigger (sampled every monitor period)
template <typename... Args>
inline void trace_event(char const* ev, Args const&... fields)
{
  if (!trace::on()) { return; }
  std::string line = std::to_string(now_ns()) + "\t" + ev;
  ((line += "\t", line += to_field(fields)), ...);
  trace::get().emit(std::move(line));
}

}  // namespace sirius::spill_provenance
