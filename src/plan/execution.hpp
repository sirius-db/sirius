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
  /// on this process. Where they state a query group, the execution's fragment is its one
  /// member, whatever number of members they state.
  execution(duckdb::ClientContext& context, execution_bindings bindings);

  /// Ends the execution on the exchange of the bindings, where complete() gave it ports that
  /// neither wait() nor its query group has closed.
  ~execution();

  execution(const execution&)            = delete;
  execution& operator=(const execution&) = delete;

  /// Holds @p plan and starts nothing. The plans can be added in any order. The execution
  /// retains @p plan, so the caller can release its own reference at once.
  /// @throws sirius::invalid_input_exception after complete().
  void add(const sirius_plan& plan);

  /// The host has added every plan of the execution that this process runs: compares the two
  /// ends of every edge of which it holds a sink and one or more sources (port_difference()),
  /// then prepares the plans as one fragment (prepare()) and builds it. The ends of an edge that
  /// other processes hold are not compared.
  /// @return The first node of the plans that the engine cannot run. The execution then takes
  ///         no further plan and cannot run.
  /// @throws sirius::invalid_input_exception without a plan, which leaves the execution open,
  ///         when called again, and on a sink and a source of one edge that state different
  ///         contracts, with the edge and the difference.
  /// @throws what prepare() and exec::streaming_fragment::build() throw. The execution then
  ///         takes no further plan and cannot run.
  [[nodiscard]] std::optional<unsupported> complete();

  /// Runs the fragment and blocks until it has returned. The execution has then ended on the
  /// exchange of the bindings, whether the run succeeded or failed: the fragment is all of the
  /// execution on this process. Its query group ends it there when the fragment's run is over;
  /// the execution does where the bindings state no group, or the group refused the fragment.
  /// Either way it ends there once, here or in the destructor, and its host never calls
  /// exchange::end_query().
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

  void close_ports();

  duckdb::ClientContext& _context;
  execution_bindings _bindings;
  std::vector<std::unique_ptr<const sirius_plan, plan_release>> _plans;
  bool _complete = false;
  // The exchange and the number of the execution on it, from the fragment that has ports until
  // the execution has seen it end there.
  std::optional<exec::exchange_edges> _open_ports;
  std::unique_ptr<exec::streaming_fragment> _fragment;
};

}  // namespace sirius::plan
