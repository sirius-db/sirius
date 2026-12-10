// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "plan/port_contract.hpp"

#include "c_api/plan_internal.hpp"

#include <array>
#include <cstddef>
#include <format>
#include <variant>
#include <vector>

namespace sirius::plan {
namespace {

namespace ir = sirius::c_api::plan;

const char* scheme_name(sirius_partition_scheme scheme)
{
  constexpr std::array names{"HASH", "SINGLE", "BROADCAST"};
  return names[scheme - SIRIUS_PARTITION_HASH];
}

std::string hash_name(sirius_hash_function hash)
{
  if (hash == 0) { return "none"; }
  if (hash == SIRIUS_HASH_MURMUR3) { return "MURMUR3"; }
  return std::to_string(hash);
}

std::string keys_text(const std::vector<std::size_t>& keys)
{
  std::string text = "[";
  for (std::size_t i = 0; i < keys.size(); ++i) {
    text += (i ? ", " : "") + std::to_string(keys[i]);
  }
  return text + "]";
}

/// @p state as a plan description names it: `sum(Float64)`, `count(*)`.
std::string state_text(const ir::aggregate_state& state)
{
  constexpr std::array functions{"count", "sum", "avg", "min", "max", "count"};
  return std::format("{}({})",
                     functions[state.function - SIRIUS_AGGREGATE_COUNT_STAR],
                     state.input ? ir::type_name(state.input) : "*");
}

}  // namespace

std::optional<std::string> port_difference(const sirius_plan_node& sink,
                                           const sirius_plan_node& source)
{
  // A sink keeps the schema of its input, which is what crosses the edge.
  const auto& sent = sink.schema->fields;
  const auto& read = source.schema->fields;
  if (sent.size() != read.size()) {
    return std::format(
      "the sink sends {} columns and the source reads {}", sent.size(), read.size());
  }
  for (std::size_t column = 0; column < sent.size(); ++column) {
    if (sent[column].type != read[column].type) {
      return std::format("column {} is {} at the sink and {} at the source",
                         column,
                         ir::type_name(sent[column].type),
                         ir::type_name(read[column].type));
    }
  }
  const auto& sends = std::get<ir::exchange_sink>(sink.value).port;
  const auto& reads = std::get<ir::exchange_source>(source.value).port;
  if (sends.scheme != reads.scheme) {
    return std::format("the partition scheme is {} at the sink and {} at the source",
                       scheme_name(sends.scheme),
                       scheme_name(reads.scheme));
  }
  if (sends.hash != reads.hash) {
    return std::format("the hash function is {} at the sink and {} at the source",
                       hash_name(sends.hash),
                       hash_name(reads.hash));
  }
  if (sends.keys != reads.keys) {
    return std::format("the key columns are {} at the sink and {} at the source",
                       keys_text(sends.keys),
                       keys_text(reads.keys));
  }
  if (sends.partition_count != reads.partition_count) {
    return std::format("the sink states {} partitions and the source {}",
                       sends.partition_count,
                       reads.partition_count);
  }
  if (sends.sender_count != reads.sender_count) {
    return std::format(
      "the sink states {} senders and the source {}", sends.sender_count, reads.sender_count);
  }
  if (sends.states.size() != reads.states.size()) {
    return std::format("the sink sends {} aggregate states and the source reads {}",
                       sends.states.size(),
                       reads.states.size());
  }
  for (std::size_t state = 0; state < sends.states.size(); ++state) {
    if (sends.states[state] != reads.states[state]) {
      return std::format("aggregate state {} is {} at the sink and {} at the source",
                         state,
                         state_text(sends.states[state]),
                         state_text(reads.states[state]));
    }
  }
  return std::nullopt;
}

}  // namespace sirius::plan
