// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief The plans of one execution that one process runs, as its host hands them over.
 *
 * A host gets the plans of an execution one at a time and in no fixed order. It adds each to an
 * execution, states when the set is complete, and waits for the run.
 */
#pragma once

#include "exec/streaming_fragment.hpp"
#include "plan/prepare.hpp"

#include <sirius-c/plan/plan.h>

#include <memory>
#include <optional>
#include <vector>

namespace sirius::plan {

class execution {
 public:
  /// @p context outlives the execution. @p bindings are those of every plan of the execution
  /// on this process.
  execution(duckdb::ClientContext& context, execution_bindings bindings);

  /// Holds @p plan and starts nothing. The plans can be added in any order. The execution
  /// retains @p plan, so the caller can release its own reference at once.
  /// @throws sirius::invalid_input_exception after complete().
  void add(const sirius_plan& plan);

  /// The host has added every plan of the execution that this process runs: prepares them as
  /// one fragment (prepare()) and builds it.
  /// @return The first node of the plans that the engine cannot run. The execution then takes
  ///         no further plan and cannot run.
  /// @throws sirius::invalid_input_exception without a plan, which leaves the execution open,
  ///         and when called again.
  /// @throws what prepare() and exec::streaming_fragment::build() throw. The execution then
  ///         takes no further plan and cannot run.
  [[nodiscard]] std::optional<unsupported> complete();

  /// Runs the fragment and blocks until it has returned, then ends the execution on the
  /// exchange of the bindings (exchange::end_query()), whether the run succeeded or failed: the
  /// fragment is all of the execution on this process.
  /// @throws sirius::invalid_input_exception before complete() has built the fragment.
  /// @throws what exec::streaming_fragment::run() throws, also when called again.
  void wait();

  /// The rows of the plan that has the execution's result, once, after wait().
  /// @throws sirius::invalid_input_exception before complete() has built the fragment.
  /// @throws what exec::streaming_fragment::take_result() throws: before wait() has returned,
  ///         when no plan of this process has a result, and when called again.
  duckdb::unique_ptr<duckdb::QueryResult> take_result();

 private:
  struct plan_release {
    void operator()(const sirius_plan* plan) const noexcept;
  };

  duckdb::ClientContext& _context;
  execution_bindings _bindings;
  std::vector<std::unique_ptr<const sirius_plan, plan_release>> _plans;
  bool _complete = false;
  // The exchange and the number of the execution on it, of a fragment that has ports.
  std::optional<exec::exchange_edges> _edges;
  std::unique_ptr<exec::streaming_fragment> _fragment;
};

}  // namespace sirius::plan
