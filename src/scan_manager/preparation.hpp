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
#include "op/scan/table_scan/scan_contract.hpp"
#include "scan_manager/coordinator_pool.hpp"
#include "transparent/replay_admission.hpp"

#include <cucascade/cudf/datasource.hpp>

#include <bitset>
#include <compare>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <utility>

namespace sirius::scan_manager {
enum class preparation_execution_domain { metadata_worker, query_owner, native_reader };
enum class required_input : uint8_t { footer, segments, visibility, checkpoint_iteration };
using required_input_set = std::bitset<4>;
enum class unit_state : uint8_t { pending, ready, failed, cancelled };
struct unit_key {
  op::scan::scan_contract_id contract;
  uint64_t unit_id;
  auto operator<=>(unit_key const&) const = default;
};
struct preparation_failure {
  transparent::late_failure_cause cause;
  std::optional<op::scan::verdict_reason> reason;
  std::string detail;
  std::exception_ptr original;
  void validate() const;
};
struct unit_record {
  unit_state state = unit_state::pending;
  required_input_set completed;
  std::shared_ptr<op::scan::split_dependencies const> deps;
  std::optional<preparation_failure> failure;
};
struct footer_input {
  std::shared_ptr<cudf::io::parquet::FileMetaData const> footer;
  std::shared_ptr<op::scan::parquet_input_approval const> approval;
  std::shared_ptr<cucascade::io::datasource> datasource;
};
struct segments_input {
  std::shared_ptr<op::scan::physical_profile_table> profiles;
};
struct visibility_input {
  std::shared_ptr<op::scan::prepared_visibility const> value;
};
struct checkpoint_input {
  uint64_t iteration;
};

struct preparation_gate {
  class callback_use {
   public:
    callback_use()                        = default;
    callback_use(callback_use&&) noexcept = default;
    ~callback_use();
    callback_use(callback_use const&)            = delete;
    callback_use& operator=(callback_use const&) = delete;
    // Activate while holding the gate; destroy after detached payloads and locks.
    void activate_under_gate(std::shared_ptr<preparation_gate> const& gate) noexcept;

   private:
    std::shared_ptr<preparation_gate> gate_;
  };
  std::mutex mutex;
  std::condition_variable cv;
  // Protected by mutex; captures notifications that arrive during unlocked callbacks.
  uint64_t wake_generation = 0;
  // Lock order is gate -> pool. This only schedules a step, never executes it inline.
  coordinator_pool::wakeup pool_wakeup;
  void notify_under_lock() noexcept
  {
    ++wake_generation;
    cv.notify_all();
    pool_wakeup();
  }
  // Bound before arm; callers hold mutex while checking admission or publication.
  std::function<bool()> interrupted;
  void check_interrupted();
  bool closed      = false;
  size_t callbacks = 0;
  std::function<void(std::exception_ptr)> report_error;
  std::function<void(preparation_failure const&)> report_failure;
  // Set by the attempt before sources are registered.
  std::stop_token reader_stop;
};
// A resource owner can signal readiness and observe reader stop. Standard stop
// callbacks may run synchronously in the thread requesting stop.
class preparation_wakeup {
 public:
  preparation_wakeup() = default;
  explicit preparation_wakeup(std::weak_ptr<preparation_gate> gate) : gate_(std::move(gate)) {}
  // A reader can observe the attempt stop as soon as it binds its wakeup.
  std::stop_token reader_stop_token() const noexcept
  {
    if (auto gate = gate_.lock()) return gate->reader_stop;
    return {};
  }
  void operator()() const noexcept
  {
    if (auto gate = gate_.lock()) {
      std::lock_guard lock(gate->mutex);
      gate->notify_under_lock();
    }
  }

 private:
  std::weak_ptr<preparation_gate> gate_;
};
// The attempt owns registration; workers receive only this unit and independent inputs.
// Readiness is not publication: the attempt's publication gate is checked separately.
class preparation_unit {
 public:
  preparation_unit(unit_key key,
                   required_input_set required,
                   std::shared_ptr<preparation_gate> gate = {});
  unit_key key() const noexcept { return key_; }
  required_input_set required() const noexcept { return required_; }
  bool complete_input(footer_input);
  bool complete_input(segments_input);
  bool complete_input(visibility_input);
  bool complete_input(checkpoint_input);
  bool fail(preparation_failure);
  bool cancel();
  unit_record record() const;

 private:
  friend class preparation_coordinator;
  bool cancel_under_gate(op::scan::split_dependencies& retired);
  bool accept(required_input);
  void finish_input(required_input);
  std::shared_ptr<preparation_gate> gate_;
  unit_key key_;
  required_input_set required_;
  mutable std::mutex mutex_;
  unit_record record_;
  op::scan::split_dependencies deps_;
};
// Map only actual dependencies; a connector explicitly contributes its visibility membership
// closure.
required_input_set required_inputs(op::scan::later_check_set const&, bool needs_visibility);
transparent::failure_cause classify_failure(preparation_failure const&);
}  // namespace sirius::scan_manager
