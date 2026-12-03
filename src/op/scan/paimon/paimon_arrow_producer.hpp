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
#include "op/scan/arrow/arrow_input_copy.hpp"
#include "op/scan/paimon/paimon_batch_cursor.hpp"
namespace sirius::op::scan {
// The factory owns separately admitted native planning and read resources. It is
// invoked at most once on the native reader lane, on the first read that reaches
// open. Its cursor must return plain Arrow fields in bound stable-ID order,
// without extension semantics.
// A null cursor or one reporting EOF ends the stream. A live zero-row batch is
// still a batch. Set arrow_import_binding::emit_empty_source = false so EOF
// does not publish a synthetic batch. The producer charges detached data and staging.
//
// The coordinator token and driver retirement use operation_canceled when
// observed by the producer. The coordinator suppresses this status on normal EOF.
// cancel() is a thread-neutral hook reserved for independent callers. The SQL
// adapter uses the coordinator token. A cancellation recorded while the token is live
// raises arrow_producer_interrupted (DuckDB INTERRUPT, which blocks replay),
// including when the factory or cursor later throws operation_canceled.
// A returned SDK Cancelled status is a classified execution failure with reason
// paimon_sdk_cancelled. Close the cursor on the native lane.
class paimon_arrow_producer final : public arrow_batch_producer {
 public:
  using read_factory = std::function<std::unique_ptr<paimon_batch_cursor>(
    int64_t max_rows, scan_manager::preparation_stop_token)>;
  paimon_arrow_producer(materialization_program, arrow_copy_limits, read_factory);
  ~paimon_arrow_producer() override;
  scan_manager::preparation_execution_domain execution_domain() const noexcept override;
  arrow_producer_limits limits() const override;
  void preflight() override;
  arrow_readiness readiness() const noexcept override;
  void bind_wakeup(scan_manager::preparation_wakeup) override;
  arrow_production next(admitted_arrow_input, scan_manager::preparation_stop_token) override;
  void check_status() const override;
  void check_status_after_stop() const override;
  void close() override;
  void cancel() noexcept override;
  void stop_from_driver() noexcept override;

 private:
  struct impl;
  std::unique_ptr<impl> impl_;
};
}  // namespace sirius::op::scan
