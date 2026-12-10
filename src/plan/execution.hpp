// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief The plans of one execution that one process runs, as its host hands them over.
 *
 * A host gets the plans of an execution one at a time and in no fixed order. It adds each to an
 * execution, states when the set is complete, and waits for the run.
 */
#pragma once

#include "exec/query_group.hpp"
#include "exec/streaming_fragment.hpp"
#include "plan/prepare.hpp"

#include <sirius-c/plan/plan.h>

#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace sirius::plan {

/// How the plans of one execution run on this process. The host chooses it when it makes the
/// execution.
enum class run_unit {
  /// The plans are held until the set is complete, then run as one fragment (prepare()). A plan
  /// added after that runs as a fragment of its own.
  fused,
  /// Each plan runs as a fragment of its own, started when it is added.
  per_plan,
};

/// The fragments of an execution whose bindings state a query group are the members of that
/// group (exec::query_group_registry): the engine admits them once, the first failure of one
/// stops the others, the group's timeout is their one deadline, and the group ends the
/// execution on the exchange of the bindings when the last of them is over. The execution seals
/// the group, so the number of members that the bindings state is not used.
///
/// A plan that runs as a fragment of its own runs on a connection of its own to the database of
/// the execution's context, since a connection has one execution window at a time. Such a
/// fragment is prepared alone, so a runtime filter whose other end is in another plan is
/// `unsupported` when the plan is added.
///
/// add() may be called while another thread is in wait(). No other two calls may overlap. With
/// run_unit::fused nothing states that no more plans come, so a plan added after complete() must
/// come before wait() has seen the last fragment end: before wait(), or while a fragment that
/// reads from it or sends to it still runs.
///
/// A group without a timeout has no deadline: fragments that wait for a plan the host never
/// adds run until the execution is destroyed.
class execution {
 public:
  /// @p context outlives the execution. @p bindings are those of every plan of the execution
  /// on this process.
  /// @throws sirius::invalid_input_exception on run_unit::per_plan with bindings that state no
  ///         query group, and on a group where Sirius is not registered on @p context.
  execution(duckdb::ClientContext& context,
            execution_bindings bindings,
            run_unit unit = run_unit::fused);

  /// Stops the fragments that still run, as a failure of the execution, and ends the execution
  /// on the exchange of the bindings where it has ports that neither wait() nor its query group
  /// has closed.
  ~execution();

  execution(const execution&)            = delete;
  execution& operator=(const execution&) = delete;

  /// With run_unit::fused, before complete(): holds @p plan and starts nothing.
  ///
  /// With run_unit::per_plan, and with run_unit::fused after complete(): compares the ports of
  /// @p plan with those of the plans added before (port_difference()), prepares it alone,
  /// builds it and starts its run, which waits neither for admission nor for rows. A plan that
  /// cannot run, as a throw or as the value returned, stops the fragments that run, and wait()
  /// throws it.
  ///
  /// The plans can be added in any order. The execution retains @p plan, so the caller can
  /// release its own reference at once.
  /// @return The first node of @p plan that the engine cannot run in a fragment of its own.
  ///         Always empty for a plan that is only held.
  /// @throws sirius::invalid_input_exception with run_unit::per_plan after complete(), with
  ///         run_unit::fused after a complete() that built no fragment or where the bindings
  ///         state no query group, after wait() has seen the last fragment end, on a second plan
  ///         with a result, on a second plan that sends on one edge, and on a sink and a source
  ///         of one edge that state different contracts.
  /// @throws what prepare(), exec::streaming_fragment::build() and
  ///         exec::streaming_fragment::start() throw. start() also refuses a plan added after
  ///         the host ended the execution; that is no failure where the end was a normal one.
  std::optional<unsupported> add(const sirius_plan& plan);

  /// The host has added every plan of the execution that this process runs. With
  /// run_unit::fused it compares the two ends of every edge of which it holds a sink and one or
  /// more sources (port_difference()), then prepares the plans as one fragment (prepare()) and
  /// builds it. The ends of an edge that other processes hold are not compared. With
  /// run_unit::per_plan no more plans come.
  /// @return With run_unit::fused, the first node of the plans that the engine cannot run. The
  ///         execution then takes no further plan and cannot run.
  /// @throws sirius::invalid_input_exception without a plan, which leaves the execution open,
  ///         when called again, and on a sink and a source of one edge that state different
  ///         contracts, with the edge and the difference.
  /// @throws what prepare() and exec::streaming_fragment::build() throw. The execution then
  ///         takes no further plan and cannot run.
  [[nodiscard]] std::optional<unsupported> complete();

  /// Runs the fused fragment, if there is one, and blocks until every fragment is over, those
  /// added meanwhile too. The execution has then ended on the exchange of the bindings, whether
  /// the run succeeded or failed. Its query group ends it there when the last fragment is over;
  /// the execution does where the bindings state no group, or no fragment joined the group.
  /// Either way it ends there once, here or in the destructor, and its host never calls
  /// exchange::end_query(). Returns normally where the host ended the execution normally
  /// (exec::query_group_registry::cancel()); there are then no rows to take.
  /// @throws sirius::invalid_input_exception before a complete() that succeeded.
  /// @throws the failure that stopped the run: the plan that could not run when it was added,
  ///         or else what exec::streaming_fragment::wait() throws. With a fused fragment also
  ///         what exec::streaming_fragment::start() throws when called again.
  void wait();

  /// The rows of the plan that has the execution's result, once, after wait(). Rows of a plan
  /// that ran as a fragment of its own were made on that fragment's connection: read them while
  /// the execution lives.
  /// @throws sirius::invalid_input_exception before a complete() that succeeded.
  /// @throws what exec::streaming_fragment::take_result() throws: before wait() has returned,
  ///         when no plan of this process has a result, and when called again.
  duckdb::unique_ptr<duckdb::QueryResult> take_result();

 private:
  struct plan_release {
    void operator()(const sirius_plan* plan) const noexcept;
  };
  struct alone;

  // With _mutex held.
  void hold(const sirius_plan& plan);
  void check_ports() const;
  std::optional<unsupported> start_alone(const sirius_plan& plan);
  void stop_unless_ended(std::exception_ptr failure);
  [[nodiscard]] exec::streaming_fragment* with_result() const;

  void close_ports();

  duckdb::ClientContext& _context;
  // Without their group: the execution's fragments join it as _group states it.
  execution_bindings _bindings;
  const run_unit _unit;
  std::optional<exec::group_membership> _group;
  exec::query_group_registry* _groups = nullptr;

  // Guards what follows: add() may come while wait() blocks.
  std::mutex _mutex;
  // Every plan added, for the life of the execution: the ports of a later plan are compared
  // with theirs.
  std::vector<std::unique_ptr<const sirius_plan, plan_release>> _plans;
  bool _complete = false;
  bool _waited   = false;
  // wait() has seen the last fragment end.
  bool _over = false;
  // Why the first plan that could not run when it was added could not.
  std::exception_ptr _failure;
  // The exchange and the number of the execution on it, from the first fragment that has ports
  // until the execution has seen it end there.
  std::optional<exec::exchange_edges> _open_ports;
  std::unique_ptr<exec::streaming_fragment> _fragment;
  std::vector<std::unique_ptr<alone>> _alone;
};

}  // namespace sirius::plan
