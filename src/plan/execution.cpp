// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "plan/execution.hpp"

#include "c_api/plan_internal.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/fragment_edges.hpp"
#include "plan/port_contract.hpp"
#include "sirius/exception.hpp"

#include <duckdb/main/query_result.hpp>

#include <cstdint>
#include <exception>
#include <map>
#include <span>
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

/// @throws sirius::invalid_input_exception on a sink and a source of one edge among @p plans
///         that state different contracts.
void check_port_contracts(std::span<const sirius_plan* const> plans)
{
  std::map<std::uint32_t, const sirius_plan_node*> sinks;
  std::vector<const sirius_plan_node*> sources;
  for (const auto* plan : plans) {
    if (auto sink = std::get_if<ir::exchange_sink>(&plan->root->value)) {
      sinks.emplace(sink->port.edge_id, plan->root.get());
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

}  // namespace

void execution::plan_release::operator()(const sirius_plan* plan) const noexcept
{
  sirius_plan_release(const_cast<sirius_plan*>(plan));
}

execution::execution(duckdb::ClientContext& context, execution_bindings bindings)
  : _context(context), _bindings(std::move(bindings))
{
  if (_bindings.group) { _bindings.group->options.expected_members = 1; }
}

execution::~execution()
{
  // A fragment that never ran still reads its edges: it lets go of them before they end.
  _fragment.reset();
  close_ports();
}

void execution::close_ports()
{
  auto const ports = std::exchange(_open_ports, std::nullopt);
  // A query group that the fragment joined has ended the execution there.
  if (ports && !ports->service->has_retired(ports->query)) {
    exchange::end_query(*ports->service, ports->query);
  }
}

void execution::add(const sirius_plan& plan)
{
  if (_complete) {
    throw sirius::invalid_input_exception("execution: a plan was added after complete()");
  }
  sirius_plan_retain(const_cast<sirius_plan*>(&plan));
  _plans.push_back(std::unique_ptr<const sirius_plan, plan_release>(&plan));
}

std::optional<unsupported> execution::complete()
{
  if (_complete) {
    throw sirius::invalid_input_exception("execution: complete() was called twice");
  }
  if (_plans.empty()) {
    throw sirius::invalid_input_exception("execution: complete() without a plan");
  }
  _complete = true;
  std::vector<const sirius_plan*> plans;
  for (const auto& plan : _plans) {
    plans.push_back(plan.get());
  }
  check_port_contracts(plans);
  auto result = prepare(plans, _bindings);
  // A spec holds what it needs of the plans.
  _plans.clear();
  if (auto* refused = std::get_if<unsupported>(&result)) { return std::move(*refused); }
  auto spec     = std::move(std::get<prepared>(result).spec);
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
  if (!_fragment) {
    throw sirius::invalid_input_exception("execution: wait() needs a complete() that succeeded");
  }
  std::exception_ptr failure;
  try {
    _fragment->run();
  } catch (...) {
    failure = std::current_exception();
  }
  close_ports();
  if (failure) { std::rethrow_exception(failure); }
}

duckdb::unique_ptr<duckdb::QueryResult> execution::take_result()
{
  if (!_fragment) {
    throw sirius::invalid_input_exception(
      "execution: take_result() needs a complete() that succeeded");
  }
  return _fragment->take_result();
}

}  // namespace sirius::plan
