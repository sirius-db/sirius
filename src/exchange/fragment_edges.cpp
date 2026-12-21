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

#include "exchange/fragment_edges.hpp"

#include "sirius/exception.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>

namespace sirius::exchange {
namespace {

// Nested fields need a richer schema, including child nullability.
bool supported_type(logical_type const& type)
{
  if (type.is_decimal()) {
    return type.decimal_precision() > 0 &&
           type.decimal_precision() <= logical_type::decimal_max_precision_int128 &&
           type.decimal_scale() <= type.decimal_precision();
  }
  return type.is_numeric() || type.is_temporal() || type.is_varchar() ||
         type.id() == type_id::BOOLEAN;
}

void validate_schema(edge_id edge, exchange_schema const& schema)
{
  if (schema.empty()) { throw invalid_input_exception("edge {} has no columns", edge); }
  std::set<std::uint32_t> ids;
  for (auto const& [id, type, nullable] : schema) {
    if (!ids.insert(id).second) {
      throw invalid_input_exception("edge {} has duplicate column {}", edge, id);
    }
    if (!supported_type(type)) {
      throw invalid_input_exception(
        "edge {} column {} has unsupported type {}", edge, id, type.to_string());
    }
  }
}

void check_edge_contract(exchange_input const& input, exchange_output const& output)
{
  if (input.schema.size() != output.schema.size()) {
    throw invalid_input_exception(
      "edge {} expected {} columns, got {}", input.edge, input.schema.size(), output.schema.size());
  }
  for (std::size_t i = 0; i < input.schema.size(); ++i) {
    auto const& expected = input.schema[i];
    auto const& actual   = output.schema[i];
    if (expected != actual) {
      throw invalid_input_exception(
        "edge {} column {} expected id {} {} nullable={}, got id {} {} nullable={}",
        input.edge,
        i,
        expected.id,
        expected.type.to_string(),
        expected.nullable,
        actual.id,
        actual.type.to_string(),
        actual.nullable);
    }
  }
  if (input.logical_slots &&
      std::ranges::find(*input.logical_slots, output.slot) == input.logical_slots->end()) {
    throw invalid_input_exception("edge {} has no sender slot {}", input.edge, output.slot);
  }
}

void check_members(exchange_input const& input,
                   resolved_members const& members,
                   stream_key key,
                   worker_t slot,
                   std::optional<worker_t> self_slot)
{
  if (members.inbox != key.inbox()) {
    throw invalid_input_exception(
      "edge {} receiver {} has a mapping for a different inbox", key.edge, key.receiver);
  }
  if (members.senders.size() != input.expected_count) {
    throw invalid_input_exception("edge {} expected {} senders, got {}",
                                  key.edge,
                                  input.expected_count,
                                  members.senders.size());
  }
  std::map<worker_t, worker_t> worker_by_slot;
  std::set<worker_t> workers;
  for (auto const& member : members.senders) {
    if (!worker_by_slot.emplace(member.slot, member.worker).second) {
      throw invalid_input_exception("edge {} has duplicate sender slot {}", key.edge, member.slot);
    }
    if (!workers.insert(member.worker).second) {
      throw invalid_input_exception(
        "edge {} has duplicate sender worker {}", key.edge, member.worker);
    }
  }
  // Both lists have exactly expected_count distinct positions.
  if (input.logical_slots) {
    for (auto expected : *input.logical_slots) {
      if (!worker_by_slot.contains(expected)) {
        throw invalid_input_exception("edge {} has no member for slot {}", key.edge, expected);
      }
    }
  }
  auto check_assignment = [&](worker_t worker, worker_t position) {
    auto const it = worker_by_slot.find(position);
    if (it == worker_by_slot.end() || it->second != worker) {
      throw invalid_input_exception(
        "edge {} sender {} is not assigned to slot {}", key.edge, worker, position);
    }
  };
  check_assignment(key.sender, slot);
  if (self_slot) { check_assignment(key.receiver, *self_slot); }
}

}  // namespace

void validate_fragment_edges(fragment_edges const& fragment)
{
  if (fragment.execution == execution_id{}) {
    throw invalid_input_exception("fragment exchange: reserved execution id {0, 0}");
  }
  std::set<edge_id> edges;
  for (auto const& input : fragment.inputs) {
    if (!edges.insert(input.edge).second) {
      throw invalid_input_exception(
        "duplicate input edge {} on worker {}", input.edge, fragment.worker);
    }
    validate_schema(input.edge, input.schema);
    if (input.ordered) {
      throw invalid_input_exception("edge {} does not support ordered input", input.edge);
    }
    if (input.expected_count == 0) {
      throw invalid_input_exception("edge {} needs at least one sender", input.edge);
    }
    if (input.logical_slots) {
      if (input.logical_slots->size() != input.expected_count) {
        throw invalid_input_exception("edge {} expected {} sender slots, got {}",
                                      input.edge,
                                      input.expected_count,
                                      input.logical_slots->size());
      }
      std::set<worker_t> slots;
      for (auto slot : *input.logical_slots) {
        if (!slots.insert(slot).second) {
          throw invalid_input_exception("edge {} has duplicate logical slot {}", input.edge, slot);
        }
      }
    }
  }
  auto const* out = std::get_if<exchange_output>(&fragment.output);
  if (!out) { return; }
  validate_schema(out->edge, out->schema);
  std::set<worker_t> targets;
  for (auto target : out->targets) {
    if (!targets.insert(target).second) {
      throw invalid_input_exception("edge {} has duplicate target {}", out->edge, target);
    }
  }
  if (out->routing != exchange_routing::gather || out->ordered || out->targets.size() != 1) {
    throw invalid_input_exception("edge {} requires unordered Gather with exactly one target",
                                  out->edge);
  }
  if (out->targets.front() == fragment.worker) {
    auto const input = std::ranges::find(fragment.inputs, out->edge, &exchange_input::edge);
    if (input != fragment.inputs.end()) { check_edge_contract(*input, *out); }
  }
}

std::optional<stream_key> match_fragment_edge(fragment_edges const& producer,
                                              fragment_edges const& consumer,
                                              resolved_members const* members)
{
  validate_fragment_edges(producer);
  validate_fragment_edges(consumer);
  auto const* out = std::get_if<exchange_output>(&producer.output);
  if (!out) { throw invalid_input_exception("worker {} has no Exchange output", producer.worker); }
  if (producer.execution != consumer.execution) {
    throw invalid_input_exception("edge {} crosses execution attempts", out->edge);
  }
  if (out->targets.front() != consumer.worker) {
    throw invalid_input_exception("edge {} targets worker {}, not receiver {}",
                                  out->edge,
                                  out->targets.front(),
                                  consumer.worker);
  }
  auto const input = std::ranges::find(consumer.inputs, out->edge, &exchange_input::edge);
  if (input == consumer.inputs.end()) {
    throw invalid_input_exception("worker {} has no input for edge {}", consumer.worker, out->edge);
  }
  check_edge_contract(*input, *out);
  std::optional<worker_t> self_slot;
  auto const* self = std::get_if<exchange_output>(&consumer.output);
  if (self && self->edge == out->edge && self->targets.front() == consumer.worker) {
    // Two claims for this inbox must agree on both worker and slot or on neither.
    bool const same_worker = producer.worker == consumer.worker;
    bool const same_slot   = out->slot == self->slot;
    if (same_worker != same_slot) {
      throw invalid_input_exception(
        "edge {} sender {} at slot {} conflicts with sender {} at slot {}",
        out->edge,
        producer.worker,
        out->slot,
        consumer.worker,
        self->slot);
    }
    if (!same_worker) {
      if (input->expected_count < 2) {
        throw invalid_input_exception("edge {} expects one sender but has two", out->edge);
      }
      self_slot = self->slot;
    }
  }
  if (!members) { return std::nullopt; }
  stream_key const key{producer.execution, out->edge, producer.worker, consumer.worker};
  check_members(*input, *members, key, out->slot, self_slot);
  return key;
}

}  // namespace sirius::exchange
