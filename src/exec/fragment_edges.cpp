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

#include "exec/fragment_edges.hpp"

#include "sirius/exception.hpp"

#include <algorithm>

namespace sirius::exec {
namespace {

exchange::input_port input_for(fragment_edges const& consumer, exchange::edge_id edge)
{
  auto const input = std::ranges::find(consumer.inputs, edge, &exchange::exchange_input::edge);
  if (input == consumer.inputs.end()) {
    throw invalid_input_exception("worker {} has no input for edge {}", consumer.worker, edge);
  }
  return {consumer.execution, consumer.worker, *input};
}

// A validated Gather has a single target. The two ports here share the same execution.
bool sends_to(exchange::exchange_output const& output, exchange::input_port input)
{
  return output.edge == input.contract.edge && output.targets.front() == input.receiver;
}

std::vector<exchange::sender_claim> local_claims(fragment_edges const& consumer,
                                                 exchange::input_port input)
{
  auto const* out = std::get_if<exchange::exchange_output>(&consumer.output);
  if (out && sends_to(*out, input)) { return {{out->slot, consumer.worker}}; }
  return {};
}

// A self-send can expose two views of one inbox. Neither view can relax the other's layout.
void check_shared_inbox(fragment_edges const& producer,
                        exchange::input_port port,
                        exchange::resolved_members const* members)
{
  if (producer.execution != port.execution || producer.worker != port.receiver) { return; }
  auto const& input = port.contract;
  auto const local =
    std::ranges::find(producer.inputs, input.edge, &exchange::exchange_input::edge);
  if (local == producer.inputs.end()) { return; }

  if (local->expected_count != input.expected_count) {
    throw invalid_input_exception("edge {} has conflicting sender counts {} and {}",
                                  input.edge,
                                  local->expected_count,
                                  input.expected_count);
  }
  if (!local->logical_slots) { return; }
  if (input.logical_slots) {
    // Both validated layouts have the same number of distinct slots.
    std::set<exchange::worker_t> slots(local->logical_slots->begin(), local->logical_slots->end());
    for (auto slot : *input.logical_slots) {
      if (!slots.contains(slot)) {
        throw invalid_input_exception(
          "edge {} has conflicting sender layouts at slot {}", input.edge, slot);
      }
    }
  } else if (members) {
    // Only the producer knows which slots the roster must cover.
    (void)exchange::validate_members({producer.execution, producer.worker, *local}, *members);
  }
}

}  // namespace

void validate_fragment_edges(fragment_edges const& fragment)
{
  if (fragment.execution == exchange::execution_id{}) {
    throw invalid_input_exception("fragment has reserved execution id {0, 0}");
  }
  auto const* out = std::get_if<exchange::exchange_output>(&fragment.output);
  if (out) { exchange::validate_output({fragment.execution, fragment.worker, *out}); }

  std::set<exchange::edge_id> edges;
  for (auto const& input : fragment.inputs) {
    if (!edges.insert(input.edge).second) {
      throw invalid_input_exception(
        "duplicate input edge {} on worker {}", input.edge, fragment.worker);
    }
    exchange::input_port const port{fragment.execution, fragment.worker, input};
    if (out && sends_to(*out, port)) {
      (void)exchange::match_exchange({fragment.execution, fragment.worker, *out}, port);
    } else {
      exchange::validate_input(port);
    }
  }
}

std::set<exchange::worker_t> validate_fragment_members(fragment_edges const& consumer,
                                                       exchange::resolved_members const& members)
{
  validate_fragment_edges(consumer);
  auto const port = input_for(consumer, members.inbox.edge);
  return exchange::validate_members(port, members, local_claims(consumer, port));
}

std::optional<exchange::stream_key> match_fragment_edge(fragment_edges const& producer,
                                                        fragment_edges const& consumer,
                                                        exchange::resolved_members const* members)
{
  validate_fragment_edges(producer);
  validate_fragment_edges(consumer);
  auto const* out = std::get_if<exchange::exchange_output>(&producer.output);
  if (!out) { throw invalid_input_exception("worker {} has no Exchange output", producer.worker); }
  auto const port = input_for(consumer, out->edge);
  check_shared_inbox(producer, port, members);
  return exchange::match_exchange(
    {producer.execution, producer.worker, *out}, port, members, local_claims(consumer, port));
}

}  // namespace sirius::exec
