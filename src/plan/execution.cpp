// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "plan/execution.hpp"

#include "c_api/plan_internal.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/fragment_edges.hpp"
#include "plan/port_contract.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <duckdb/main/connection.hpp>
#include <duckdb/main/query_result.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <utility>
#include <variant>

namespace sirius::plan {
namespace {

namespace ir = sirius::c_api::plan;

void sources_of(const sirius_plan_node& node, std::vector<const sirius_plan_node*>& sources)
{
  if (std::holds_alternative<ir::exchange_source>(node.value)) { sources.push_back(&node); }
  if (auto* right = sirius_plan_node_right_input(&node)) { sources_of(*right, sources); }
  if (auto* input = sirius_plan_node_input(&node)) { sources_of(*input, sources); }
}

}  // namespace

void execution::plan_release::operator()(const sirius_plan* plan) const noexcept
{
  sirius_plan_release(const_cast<sirius_plan*>(plan));
}

/// A fragment on a connection of its own, in a transaction that lasts as long as the fragment.
struct execution::alone {
  alone(duckdb::DatabaseInstance& database, exec::fragment_spec spec) : connection(database)
  {
    connection.BeginTransaction();
    fragment = std::make_unique<exec::streaming_fragment>(*connection.context, std::move(spec));
  }

  // Destroyed after the fragment, and rolls its transaction back then.
  duckdb::Connection connection;
  std::unique_ptr<exec::streaming_fragment> fragment;
};

execution::execution(duckdb::ClientContext& context, execution_bindings bindings, run_unit unit)
  : _context(context), _bindings(std::move(bindings)), _unit(unit)
{
  if (!_bindings.group) {
    if (unit == run_unit::per_plan) {
      throw sirius::invalid_input_exception(
        "execution: a run per plan needs a query group in the bindings");
    }
    return;
  }
  auto sirius = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius) {
    throw sirius::invalid_input_exception("execution: Sirius is not registered on this connection");
  }
  _groups = &sirius->query_groups();
  // The execution seals the group: it alone knows when every plan has been added.
  _group = exec::group_membership{_bindings.group->id, {0, _bindings.group->options.timeout}};
  _bindings.group.reset();
}

execution::~execution()
{
  if (_group) {
    try {
      // Nothing to do for a group that has ended.
      _groups->cancel(_group->id,
                      std::make_exception_ptr(
                        sirius::invalid_input_exception("execution: destroyed before it was over")),
                      false);
    } catch (...) {  // NOLINT(bugprone-empty-catch) the fragments' destructors stop their runs
    }
  }
  // A fragment that never ran still reads its edges: it lets go of them before they end.
  _alone.clear();
  _fragment.reset();
  close_ports();
}

void execution::close_ports()
{
  std::optional<exec::exchange_edges> ports;
  {
    std::lock_guard lock(_mutex);
    ports = std::exchange(_open_ports, std::nullopt);
  }
  // A query group that a fragment joined has ended the execution there.
  if (ports && !ports->service->has_retired(ports->query)) {
    exchange::end_query(*ports->service, ports->query);
  }
}

void execution::hold(const sirius_plan& plan)
{
  sirius_plan_retain(const_cast<sirius_plan*>(&plan));
  _plans.push_back(std::unique_ptr<const sirius_plan, plan_release>(&plan));
}

void execution::check_ports() const
{
  std::map<std::uint32_t, const sirius_plan_node*> sinks;
  std::vector<const sirius_plan_node*> sources;
  for (const auto& plan : _plans) {
    if (auto sink = std::get_if<ir::exchange_sink>(&plan->root->value)) {
      // prepare() sees this in a fused set only: plans that run alone are prepared apart.
      if (!sinks.emplace(sink->port.edge_id, plan->root.get()).second) {
        throw sirius::invalid_input_exception("execution: two plans send on edge {}",
                                              sink->port.edge_id);
      }
    }
    sources_of(*plan->root, sources);
  }
  for (const auto* source : sources) {
    auto const edge = std::get<ir::exchange_source>(source->value).port.edge_id;
    auto const sink = sinks.find(edge);
    if (sink == sinks.end()) { continue; }
    if (auto const difference = port_difference(*sink->second, *source)) {
      throw sirius::invalid_input_exception(
        "execution: the sink and a source of edge {} state different contracts: {}",
        edge,
        *difference);
    }
  }
}

exec::streaming_fragment* execution::with_result() const
{
  if (_fragment && _fragment->is_result()) { return _fragment.get(); }
  for (const auto& added : _alone) {
    if (added->fragment->is_result()) { return added->fragment.get(); }
  }
  return nullptr;
}

void execution::stop_unless_ended(std::exception_ptr failure)
{
  // The execution cannot succeed without the plan, unless its host has ended it: a plan that
  // comes after a normal end is no failure.
  if (_groups->ended_normally(_group->id)) { return; }
  if (!_failure) { _failure = std::move(failure); }
  _groups->cancel(_group->id, _failure, false);
}

std::optional<unsupported> execution::start_alone(const sirius_plan& plan)
{
  try {
    hold(plan);
    check_ports();
    const sirius_plan* one[] = {&plan};
    auto result              = prepare(one, _bindings);
    if (auto* refused = std::get_if<unsupported>(&result)) {
      stop_unless_ended(std::make_exception_ptr(sirius::invalid_input_exception(
        "execution: the engine cannot run {} of a plan as a fragment of its own: {}",
        refused->node,
        refused->reason)));
      return std::move(*refused);
    }
    auto spec  = std::move(std::get<prepared>(result).spec);
    spec.group = _group;
    auto ports = spec.edges;
    auto added = std::make_unique<alone>(*_context.db, std::move(spec));
    if (ports) { _open_ports = std::move(ports); }
    if (added->fragment->is_result() && with_result()) {
      throw sirius::invalid_input_exception("execution: a second plan with a result");
    }
    added->fragment->build();
    added->fragment->start();
    _alone.push_back(std::move(added));
    return std::nullopt;
  } catch (...) {
    stop_unless_ended(std::current_exception());
    throw;
  }
}

std::optional<unsupported> execution::add(const sirius_plan& plan)
{
  std::lock_guard lock(_mutex);
  if (_unit == run_unit::fused && !_complete) {
    hold(plan);
    return std::nullopt;
  }
  if (_unit == run_unit::per_plan && _complete) {
    throw sirius::invalid_input_exception("execution: a plan was added after complete()");
  }
  if (_unit == run_unit::fused && !_fragment) {
    throw sirius::invalid_input_exception(
      "execution: complete() built no fragment, so the execution takes no further plan");
  }
  if (!_group) {
    throw sirius::invalid_input_exception(
      "execution: a plan added after complete() needs a query group in the bindings");
  }
  if (_over) {
    throw sirius::invalid_input_exception(
      "execution: a plan was added after the execution ended on this process");
  }
  return start_alone(plan);
}

std::optional<unsupported> execution::complete()
{
  std::lock_guard lock(_mutex);
  if (_complete) {
    throw sirius::invalid_input_exception("execution: complete() was called twice");
  }
  if (_plans.empty()) {
    throw sirius::invalid_input_exception("execution: complete() without a plan");
  }
  _complete = true;
  if (_unit == run_unit::per_plan) {
    _groups->seal(_group->id);
    return std::nullopt;
  }
  check_ports();
  std::vector<const sirius_plan*> plans;
  for (const auto& plan : _plans) {
    plans.push_back(plan.get());
  }
  auto result = prepare(plans, _bindings);
  if (auto* refused = std::get_if<unsupported>(&result)) { return std::move(*refused); }
  auto spec     = std::move(std::get<prepared>(result).spec);
  spec.group    = _group;
  auto ports    = spec.edges;
  auto fragment = std::make_unique<exec::streaming_fragment>(_context, std::move(spec));
  // The fragment took the ports, so the execution ends on the exchange even if build() fails.
  _open_ports = std::move(ports);
  fragment->build();
  _fragment = std::move(fragment);
  return std::nullopt;
}

void execution::wait()
{
  exec::streaming_fragment* fused = nullptr;
  std::exception_ptr failure;
  bool again = false;
  {
    std::lock_guard lock(_mutex);
    if (!_complete || (_unit == run_unit::fused && !_fragment)) {
      throw sirius::invalid_input_exception("execution: wait() needs a complete() that succeeded");
    }
    fused   = _fragment.get();
    failure = _failure;
    again   = std::exchange(_waited, true);
  }
  auto const wait_for = [&failure](exec::streaming_fragment& fragment) {
    try {
      fragment.wait();
    } catch (...) {
      if (!failure) { failure = std::current_exception(); }
    }
  };
  if (fused) {
    try {
      fused->start();
    } catch (...) {
      // A start that the group refused is a run that is over, and the fragment's wait() says
      // how. A second wait() reports the refusal of its second start.
      if (again && !failure) { failure = std::current_exception(); }
    }
    wait_for(*fused);
  }
  for (std::size_t next = 0;; ++next) {
    exec::streaming_fragment* fragment = nullptr;
    {
      std::lock_guard lock(_mutex);
      if (next == _alone.size()) {
        _over = true;
        // A plan that could not run when it was added while the fragments here ended well.
        if (!failure) { failure = _failure; }
        break;
      }
      fragment = _alone[next]->fragment.get();
    }
    wait_for(*fragment);
  }
  if (_group) { _groups->seal(_group->id); }
  close_ports();
  if (failure) { std::rethrow_exception(failure); }
}

duckdb::unique_ptr<duckdb::QueryResult> execution::take_result()
{
  std::lock_guard lock(_mutex);
  if (!_complete || (_unit == run_unit::fused && !_fragment)) {
    throw sirius::invalid_input_exception(
      "execution: take_result() needs a complete() that succeeded");
  }
  if (auto* fragment = with_result()) { return fragment->take_result(); }
  // A fused fragment without a result refuses in its own words.
  if (_fragment) { return _fragment->take_result(); }
  throw sirius::invalid_input_exception("execution: no plan of this process has a result");
}

}  // namespace sirius::plan
