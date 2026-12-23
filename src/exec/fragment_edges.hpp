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

#include "exchange/exchange_contract.hpp"

#include <optional>
#include <set>
#include <variant>
#include <vector>

namespace sirius::exec {

/// A stream output handled by the caller's ordinary stream path.
struct ordinary_output {};
/// A result returned to the host.
struct final_result {};

/// One host-supplied attempt and logical worker. Only the root chooses an output role.
/// An internal sink in the same plan leaves that role unchanged.
struct fragment_edges {
  exchange::execution_id execution;
  exchange::worker_t worker{};
  std::vector<exchange::exchange_input> inputs;
  std::variant<ordinary_output, final_result, exchange::exchange_output> output;
};

/// Check the fragment's own contracts, including an output targeting its own inbox.
void validate_fragment_edges(fragment_edges const& fragment);

/// Validate the receiver's roster, including its own sender if present, without a peer plan.
[[nodiscard]] std::set<exchange::worker_t> validate_fragment_members(
  fragment_edges const& consumer, exchange::resolved_members const& members);

/// Match the root output to the corresponding input, including any local sender claim.
/// Return nullopt while membership is unresolved. No endpoint is bound here.
[[nodiscard]] std::optional<exchange::stream_key> match_fragment_edge(
  fragment_edges const& producer,
  fragment_edges const& consumer,
  exchange::resolved_members const* members = nullptr);

}  // namespace sirius::exec
