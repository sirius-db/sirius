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

#include "exchange/exchange_contract.hpp"

#include "sirius/exception.hpp"

#include <cstddef>
#include <map>
#include <set>
#include <utility>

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

void check_schema(exchange_input const& input, exchange_output const& output)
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
}

void check_execution(execution_id execution)
{
  if (execution == execution_id{}) {
    throw invalid_input_exception("exchange has reserved execution id {0, 0}");
  }
}

// A partial claim can be repeated. A complete roster must list each assignment exactly once.
struct sender_index {
  std::map<worker_t, worker_t> worker_by_slot;
  std::set<worker_t> workers;

  bool insert(edge_id edge, sender_claim claim)
  {
    auto const [it, inserted] = worker_by_slot.emplace(claim.slot, claim.worker);
    if (!inserted) {
      if (it->second == claim.worker) { return false; }
      throw invalid_input_exception(
        "edge {} slot {} claimed by senders {} and {}", edge, claim.slot, it->second, claim.worker);
    }
    if (!workers.insert(claim.worker).second) {
      throw invalid_input_exception("edge {} has duplicate sender worker {}", edge, claim.worker);
    }
    return true;
  }

  void require(edge_id edge, sender_claim claim) const
  {
    auto const it = worker_by_slot.find(claim.slot);
    if (it == worker_by_slot.end() || it->second != claim.worker) {
      throw invalid_input_exception(
        "edge {} sender {} is not assigned to slot {}", edge, claim.worker, claim.slot);
    }
  }
};

std::set<worker_t> check_members(input_port port,
                                 resolved_members const& members,
                                 std::span<sender_claim const> known_claims,
                                 std::optional<sender_claim> producer)
{
  auto const& input = port.contract;
  if (members.inbox != port.inbox()) {
    throw invalid_input_exception(
      "edge {} receiver {} has a mapping for a different inbox", input.edge, port.receiver);
  }
  if (members.senders.size() != input.expected_count) {
    throw invalid_input_exception("edge {} expected {} senders, got {}",
                                  input.edge,
                                  input.expected_count,
                                  members.senders.size());
  }
  sender_index index;
  for (auto const& member : members.senders) {
    if (!index.insert(input.edge, member)) {
      throw invalid_input_exception(
        "edge {} has duplicate sender slot {}", input.edge, member.slot);
    }
  }
  if (input.logical_slots) {
    for (auto expected : *input.logical_slots) {
      if (!index.worker_by_slot.contains(expected)) {
        throw invalid_input_exception("edge {} has no member for slot {}", input.edge, expected);
      }
    }
  }
  // Membership in a complete one-to-one mapping also rules out conflicts between claims.
  if (producer) { index.require(input.edge, *producer); }
  for (auto claim : known_claims) {
    index.require(input.edge, claim);
  }
  return std::move(index.workers);
}

void check_pending_claims(exchange_input const& input,
                          std::set<worker_t> const& legal_slots,
                          sender_claim producer,
                          std::span<sender_claim const> known_claims)
{
  auto check_slot = [&](worker_t slot) {
    if (input.logical_slots && !legal_slots.contains(slot)) {
      throw invalid_input_exception("edge {} has no sender slot {}", input.edge, slot);
    }
  };
  check_slot(producer.slot);
  if (known_claims.empty()) { return; }
  sender_index index;
  index.insert(input.edge, producer);
  for (auto claim : known_claims) {
    check_slot(claim.slot);
    index.insert(input.edge, claim);
  }
  if (index.workers.size() > input.expected_count) {
    throw invalid_input_exception("edge {} expected {} senders, got {}",
                                  input.edge,
                                  input.expected_count,
                                  index.workers.size());
  }
}

std::set<worker_t> check_input(input_port port)
{
  check_execution(port.execution);
  auto const& input = port.contract;
  validate_schema(input.edge, input.schema);
  if (input.ordered) {
    throw invalid_input_exception("edge {} does not support ordered input", input.edge);
  }
  if (input.expected_count == 0) {
    throw invalid_input_exception("edge {} needs at least one sender", input.edge);
  }
  std::set<worker_t> slots;
  if (input.logical_slots) {
    if (input.logical_slots->size() != input.expected_count) {
      throw invalid_input_exception("edge {} expected {} sender slots, got {}",
                                    input.edge,
                                    input.expected_count,
                                    input.logical_slots->size());
    }
    for (auto slot : *input.logical_slots) {
      if (!slots.insert(slot).second) {
        throw invalid_input_exception("edge {} has duplicate logical slot {}", input.edge, slot);
      }
    }
  }
  return slots;
}

}  // namespace

void validate_input(input_port port) { check_input(port); }

void validate_output(output_port port)
{
  check_execution(port.execution);
  auto const& out = port.contract;
  validate_schema(out.edge, out.schema);
  std::set<worker_t> targets;
  for (auto target : out.targets) {
    if (!targets.insert(target).second) {
      throw invalid_input_exception("edge {} has duplicate target {}", out.edge, target);
    }
  }
  if (out.routing != exchange_routing::gather || out.ordered || out.targets.size() != 1) {
    throw invalid_input_exception("edge {} requires unordered Gather with exactly one target",
                                  out.edge);
  }
}

std::set<worker_t> validate_members(input_port input,
                                    resolved_members const& members,
                                    std::span<sender_claim const> known_claims)
{
  validate_input(input);
  return check_members(input, members, known_claims, std::nullopt);
}

std::optional<stream_key> match_exchange(output_port output,
                                         input_port input,
                                         resolved_members const* members,
                                         std::span<sender_claim const> known_claims)
{
  validate_output(output);
  auto const legal_slots = check_input(input);
  auto const& out        = output.contract;
  if (output.execution != input.execution) {
    throw invalid_input_exception("edge {} crosses execution attempts", out.edge);
  }
  if (out.edge != input.contract.edge) {
    throw invalid_input_exception(
      "output edge {} does not match input edge {}", out.edge, input.contract.edge);
  }
  if (out.targets.front() != input.receiver) {
    throw invalid_input_exception(
      "edge {} targets worker {}, not receiver {}", out.edge, out.targets.front(), input.receiver);
  }
  check_schema(input.contract, out);
  sender_claim const producer{out.slot, output.sender};
  if (!members) {
    check_pending_claims(input.contract, legal_slots, producer, known_claims);
    return std::nullopt;
  }
  check_members(input, *members, known_claims, producer);
  return stream_key{input.execution, out.edge, output.sender, input.receiver};
}

}  // namespace sirius::exchange
