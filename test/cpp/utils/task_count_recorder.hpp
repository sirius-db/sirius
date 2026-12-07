/*
 * Copyright 2026, Sirius Contributors.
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

#include "event/query_event_subscriber.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace sirius::test {

/// How many tasks the task creator made for each operator while a recorder was alive.
struct task_counts {
  struct per_operator {
    op::SiriusPhysicalOperatorType type{};
    std::size_t tasks = 0;
  };
  /// Keyed by operator id.
  std::map<std::size_t, per_operator> by_operator;

  /// Tasks made for all operators of @p type together.
  [[nodiscard]] std::size_t total(op::SiriusPhysicalOperatorType type) const
  {
    std::size_t sum = 0;
    for (auto const& [id, entry] : by_operator) {
      if (entry.type == type) { sum += entry.tasks; }
    }
    return sum;
  }

  /// The fewest tasks any one operator of @p type got; 0 when no such operator got a task.
  [[nodiscard]] std::size_t fewest(op::SiriusPhysicalOperatorType type) const
  {
    std::size_t fewest = 0;
    bool found         = false;
    for (auto const& [id, entry] : by_operator) {
      if (entry.type != type) { continue; }
      fewest = found ? std::min(fewest, entry.tasks) : entry.tasks;
      found  = true;
    }
    return fewest;
  }

  /// The most tasks any one operator of @p type got; 0 when no such operator got a task.
  [[nodiscard]] std::size_t most(op::SiriusPhysicalOperatorType type) const
  {
    std::size_t most = 0;
    for (auto const& [id, entry] : by_operator) {
      if (entry.type == type) { most = std::max(most, entry.tasks); }
    }
    return most;
  }
};

/// Counts the tasks created per operator from the engine's `task_created` events. Only tests
/// aggregate these events. Construct before the query being measured and call finish() after it
/// has returned; a retried task is not created again, so it is counted once.
class task_count_recorder {
 public:
  explicit task_count_recorder(event::query_event_publisher& publisher)
    : _subscriber(std::make_unique<subscriber>(publisher, _counts))
  {
    if (!_subscriber->is_subscribed()) {
      throw std::runtime_error("task_count_recorder: the event publisher is stopped");
    }
  }

  task_count_recorder(task_count_recorder const&)            = delete;
  task_count_recorder& operator=(task_count_recorder const&) = delete;

  /// Stops recording, after every queued event has been counted, and returns the counts.
  task_counts finish()
  {
    _subscriber->stop();
    if (_subscriber->failed()) {
      throw std::runtime_error("task_count_recorder: event delivery incomplete");
    }
    return _counts;
  }

 private:
  class subscriber : public event::query_event_subscriber {
   public:
    subscriber(event::query_event_publisher& publisher, task_counts& counts)
      : query_event_subscriber(
          publisher, {event::event_type::task_created}, /*drain_on_stop=*/true),
        _counts(counts)
    {
      start();
    }
    ~subscriber() override { stop(); }
    std::string_view name() const noexcept override { return "task-count-test"; }
    bool failed() const noexcept { return delivery_failed(); }

    void on_task_created(event::event_id_t,
                         event::timestamp_t,
                         query_id_t,
                         std::size_t operator_id,
                         op::SiriusPhysicalOperatorType operator_type,
                         exec::queue_priority) noexcept override
    {
      auto& entry = _counts.by_operator[operator_id];
      entry.type  = operator_type;
      ++entry.tasks;
    }

   private:
    task_counts& _counts;
  };

  task_counts _counts;
  // Destroyed first, so its worker joins before the counts go away.
  std::unique_ptr<subscriber> _subscriber;
};

}  // namespace sirius::test
