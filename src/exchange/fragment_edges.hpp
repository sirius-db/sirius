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
#include <variant>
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

/// One inbox, keyed by the fragment's execution, this edge and the fragment's worker.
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

/// A stream output handled by the caller's ordinary stream path.
struct ordinary_output {};
/// A result returned to the host.
struct final_result {};

/// Independent declaration for one host-supplied attempt and logical worker. Only the root
/// chooses an output role. An internal sink in the same plan leaves that role unchanged.
struct fragment_edges {
  execution_id execution;
  worker_t worker{};  ///< Logical worker of this fragment, independent of placement.
  std::vector<exchange_input> inputs;
  std::variant<ordinary_output, final_result, exchange_output> output;
};

/// The host attests the complete slot-to-worker mapping for one inbox. It can supply the layout
/// directly or confirm previously declared slots. The host checks actual instance identities.
/// Keep entries separate until validation so two assignments cannot overwrite each other.
struct resolved_members {
  struct sender {
    worker_t slot{};
    worker_t worker{};
  };
  inbox_key inbox;
  std::vector<sender> senders;
};

/// Check a single declaration without waiting for its peers or resolving any senders.
/// An output targeting the fragment's own inbox must match its schema and any known slots.
/// @throws invalid_input_exception for malformed or unsupported declarations.
void validate_fragment_edges(fragment_edges const& fragment);

/// Check the producer and any sender the consumer declares for this same inbox. The mapping
/// must agree with both claims. Without one, return nullopt after checking all known facts.
/// A key confirms logical compatibility for this pair only. No endpoint is bound and no data
/// is admitted here.
/// @throws invalid_input_exception for any known conflict, including an incomplete mapping.
[[nodiscard]] std::optional<stream_key> match_fragment_edge(
  fragment_edges const& producer,
  fragment_edges const& consumer,
  resolved_members const* members = nullptr);

}  // namespace sirius::exchange
