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

#include "exchange/stream_key.hpp"
#include "helper/logical_type.hpp"

#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <vector>

namespace sirius::exchange {

/// Field ids are unique within an edge. Both plans must agree on their order, logical types
/// (including Decimal precision and scale) and nullability. Only scalar fields are supported.
struct exchange_column {
  std::uint32_t id{};
  logical_type type;
  bool nullable{};

  bool operator==(exchange_column const&) const = default;
};
using exchange_schema = std::vector<exchange_column>;

/// Input contract for one logical inbox. Its receiving worker is supplied by the input port.
struct exchange_input {
  edge_id edge{};
  exchange_schema schema;
  std::uint32_t expected_count{};
  /// Legal positions in a proven layout. A count alone implies no positions or identities.
  std::optional<std::vector<worker_t>> logical_slots{};
  /// Keep an unknown estimate distinct from an explicit zero for planning and admission.
  std::optional<std::uint64_t> estimated_rows{};
  bool ordered = false;
};

enum class exchange_routing { gather, broadcast, hash, range };

/// Only single-target, non-merging Gather is supported. A frontend must reject layouts it
/// cannot represent here, including local slot numbers reused by different producer groups.
struct exchange_output {
  edge_id edge{};
  worker_t slot{};  ///< Position claimed by the sender in this edge's layout.
  exchange_schema schema;
  std::vector<worker_t> targets;  ///< Logical receivers in routing order.
  exchange_routing routing = exchange_routing::gather;
  bool ordered             = false;
};

/// Borrow a contract for validation without copying its schema or its host's identity into it.
/// The contract must outlive the port view.
struct input_port {
  execution_id execution;
  worker_t receiver;
  exchange_input const& contract;

  [[nodiscard]] inbox_key inbox() const noexcept { return {execution, contract.edge, receiver}; }
};

struct output_port {
  execution_id execution;
  worker_t sender;
  exchange_output const& contract;
};

/// A position and logical worker in one inbox's layout. The caller scopes claims to that inbox.
struct sender_claim {
  worker_t slot{};
  worker_t worker{};
};

/// The host verifies instance identities and supplies a complete assignment for this inbox.
/// Preserve individual entries so validation can detect duplicate assignments.
struct resolved_members {
  inbox_key inbox;
  std::vector<sender_claim> senders;
};

/// Each port can be checked independently. Invalid or unsupported contracts throw
/// invalid_input_exception in all validation and matching functions below.
void validate_input(input_port input);
void validate_output(output_port output);

/// Check a trusted roster against this input and all known claims for its inbox. Only after
/// validating the slot assignments, return the logical workers. No producer plan is required.
/// This does not verify peer schemas or bind a consumer.
[[nodiscard]] std::set<worker_t> validate_members(input_port input,
                                                  resolved_members const& members,
                                                  std::span<sender_claim const> known_claims = {});

/// Additional claims must belong to this inbox. Identical claims count once. Reject known
/// conflicts even without a roster. Otherwise return nullopt until a complete mapping is
/// supplied. A stream key confirms only this pair's logical compatibility.
[[nodiscard]] std::optional<stream_key> match_exchange(
  output_port output,
  input_port input,
  resolved_members const* members            = nullptr,
  std::span<sender_claim const> known_claims = {});

}  // namespace sirius::exchange
