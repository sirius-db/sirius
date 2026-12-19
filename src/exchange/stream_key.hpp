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

#include "exchange/fabric.hpp"
#include "exchange/transport.hpp"

#include <compare>
#include <cstdint>

namespace sirius::exchange {

/// Which execution of a query a stream belongs to, the same on every worker: supplied by the host,
/// 128 bits as a frontend's query id is. Ordered by (hi, lo).
struct execution_id {
  std::uint64_t hi{0};
  std::uint64_t lo{0};
  friend constexpr auto operator<=>(execution_id const&, execution_id const&) noexcept = default;
};

/// Which exchange of an execution.
using edge_id = std::uint32_t;

/// Where a stream is received: one receiver worker's inbox for one exchange of one execution. Each
/// worker is an index within the worker set its side of the edge names.
struct inbox_key {
  execution_id execution;
  edge_id edge{0};
  worker_t receiver{0};
  friend constexpr auto operator<=>(inbox_key const&, inbox_key const&) noexcept = default;
};

/// One stream: what one sender worker sends one receiver worker on one exchange of one execution.
struct stream_key {
  execution_id execution;
  edge_id edge{0};
  worker_t sender{0};
  worker_t receiver{0};
  friend constexpr auto operator<=>(stream_key const&, stream_key const&) noexcept = default;

  [[nodiscard]] constexpr inbox_key inbox() const noexcept { return {execution, edge, receiver}; }
};

// Distributed Sirius's addressing: a stream id is a query number and a stream number within the
// query, and a worker is a rank. Query q is execution {0, q}, and its stream n is edge n.

/// The execution of distributed query @p query.
[[nodiscard]] execution_id execution_of(distributed_query_id query) noexcept;
/// The distributed query that @p execution is.
/// @throws sirius::invalid_input_exception when it is none: hi is not 0, or lo is not below
/// distributed_query_limit.
[[nodiscard]] distributed_query_id distributed_query_of(execution_id execution);
/// The inbox of @p stream on worker @p receiver.
[[nodiscard]] inbox_key inbox_of(stream_id stream, worker_t receiver) noexcept;
/// @p stream from worker @p sender to worker @p receiver.
[[nodiscard]] stream_key stream_key_of(stream_id stream,
                                       worker_t sender,
                                       worker_t receiver) noexcept;
/// The stream id of edge @p edge of @p execution.
/// @throws sirius::invalid_input_exception when @p execution is no distributed query, or @p edge
/// does not fit below query_stream_bits.
[[nodiscard]] stream_id stream_id_of(execution_id execution, edge_id edge);

}  // namespace sirius::exchange
