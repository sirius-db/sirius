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

#include "exec/streaming_fragment.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>

/// A streaming fragment's edges through the exchange: a host that plans each worker's fragments
/// (see "Host-planned fragments" in docs/super-sirius/distributed-sirius.md) declares them on the
/// fragment's spec, and the fragment lowers them here to EXCHANGE_SOURCE and EXCHANGE_SINK.
///
/// Every fragment of one query, on every worker, carries the host's number for that query, and
/// exchange `n` of it is stream make_stream_id(query, n) everywhere. A worker can run several
/// fragments of a query one after another, so a fragment's end does not retire the query: the
/// query group of its fragments on the worker ends it, with end_query(), and for fragments
/// without a group their host does.
namespace sirius::exchange {

class exchange_service;

/// @throws sirius::invalid_input_exception on an exchange input or output without `edges`, an
///         exchange output together with `outputs` or `partitioning`, edges without a service, or
///         a query number that is 0 or too wide for a stream id.
void validate_fragment_edges(exec::fragment_spec const& spec);

/// What the bind catalog carries for @p input of @p spec's fragment: its stream, or nullopt when
/// the input does not arrive through the exchange.
[[nodiscard]] std::optional<exec::exchange_input_binding> bind_fragment_input(
  exec::fragment_spec const& spec, exec::stream_input_spec const& input);

/// The EXCHANGE_SOURCE that reads input @p id, declared in @p catalog with an exchange binding,
/// recorded there as the input's plan leaf. It attaches to its stream here, so what the senders
/// sent before is replayed into it and nothing later is held.
[[nodiscard]] duckdb::unique_ptr<op::sirius_physical_operator> make_fragment_source(
  duckdb::ClientContext& context,
  exec::stream_bind_catalog& catalog,
  exec::stream_id_t id,
  std::size_t estimated_cardinality);

/// @p subtree under the EXCHANGE_SINK of @p spec's exchange output. A hash routing without cast
/// types gets exec::hash_key_cast_types(), so every sender of the exchange hashes a key alike.
/// @throws sirius::not_implemented_exception on a column the wire cannot carry.
[[nodiscard]] duckdb::unique_ptr<op::sirius_physical_operator> make_fragment_sink(
  exec::fragment_spec const& spec, duckdb::unique_ptr<op::sirius_physical_operator> subtree);

/// A fragment with an exchange output has run, or one whose body holds exchange sinks of its own
/// (@p sinks_in_body, the plans of one process as one fragment): waits (up to a minute) until the
/// exchange holds none of the batches the query sent, as a distributed query's retirement does
/// before its window closes. Nothing to do for another fragment.
void settle_fragment_sends(exec::fragment_spec const& spec, bool sinks_in_body = false);

/// @p spec's fragment failed with @p error: fails the query of its exchange edges on every worker,
/// so no fragment of it waits for this one. With @p here_only, for a fragment its host stopped
/// at a normal end of the query, it fails on this worker alone: the host of each peer ends the
/// query there. Nothing to do for a fragment without edges.
void abort_fragment_query(exec::fragment_spec const& spec,
                          std::exception_ptr const& error,
                          bool here_only = false) noexcept;

/// @p query is over on this worker, whether it succeeded or was aborted: waits (up to a minute)
/// until the exchange holds none of the batches it sent, then forgets it, so what still arrives
/// for it is dropped. Called by the query group of the query's fragments when it ends
/// (exec::query_group_member::uses_exchange()), and by the host of fragments that have no group
/// once they have returned.
void end_query(exchange_service& service, std::uint64_t query);

}  // namespace sirius::exchange
