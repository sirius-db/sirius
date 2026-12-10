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

#include "cudf/cudf_utils.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/wire.hpp"
#include "log/logging.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace sirius::exchange {
namespace {

void wait_sent(exchange_service& service, std::uint64_t query)
{
  if (!service.wait_sent(query, std::chrono::minutes{1})) {
    SIRIUS_LOG_WARN("Exchange query {}: sent batches still held by the exchange after 1 min",
                    query);
  }
}

}  // namespace

void validate_fragment_edges(exec::fragment_spec const& spec)
{
  bool const reads_exchange = std::ranges::any_of(
    spec.inputs, [](auto const& input) { return input.second.exchange.has_value(); });
  if ((reads_exchange || spec.exchange_output) && !spec.edges) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: an exchange input or output needs the fragment's exchange edges");
  }
  if (spec.exchange_output && !spec.outputs.empty()) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: an exchange output excludes output streams; this fragment has {}",
      spec.outputs.size());
  }
  if (spec.exchange_output && spec.partitioning) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: an exchange output routes by its own spec and takes no partition spec");
  }
  if (!spec.edges) { return; }
  if (!spec.edges->service) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: exchange edges need an exchange service");
  }
  // Query 0 never retires, and a stream id keeps only the bits above its stream number: a wider
  // query would share streams with another.
  if (spec.edges->query == 0 || spec.edges->query >> (64 - query_stream_bits) != 0) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: exchange query {} is not between 1 and 2^{} - 1",
      spec.edges->query,
      64 - query_stream_bits);
  }
  // What arrives for a retired query is dropped until a receiver attaches, so a receiver built
  // now would miss the batches and ends that came before it and wait, or return fewer rows.
  if (reads_exchange && spec.edges->service->has_retired(spec.edges->query)) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: exchange query {} has ended on this worker; a query number is used "
      "for one query",
      spec.edges->query);
  }
}

std::optional<exec::exchange_input_binding> bind_fragment_input(
  exec::fragment_spec const& spec, exec::stream_input_spec const& input)
{
  if (!input.exchange) { return std::nullopt; }
  return exec::exchange_input_binding{
    .service      = spec.edges->service,
    .stream       = make_stream_id(spec.edges->query, input.exchange->exchange_id),
    .sender_count = input.exchange->sender_count};
}

duckdb::unique_ptr<op::sirius_physical_operator> make_fragment_source(
  duckdb::ClientContext& context,
  exec::stream_bind_catalog& catalog,
  exec::stream_id_t id,
  std::size_t estimated_cardinality)
{
  auto const& binding = catalog.get(id);
  auto sirius_ctx     = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx) {
    throw sirius::internal_exception(
      "fragment exchange input: no Sirius state on the connection that plans stream {}", id);
  }
  auto source =
    op::sirius_physical_exchange_source::with_sender_count(binding.types,
                                                           estimated_cardinality,
                                                           binding.exchange->service,
                                                           binding.exchange->stream,
                                                           binding.exchange->sender_count,
                                                           false);
  source->set_query_lifecycle(sirius_ctx->get_query_lifecycle_registry());
  source->set_memory_space(
    *sirius_ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0));
  catalog.set_built(id, source.get());
  return duckdb::unique_ptr<op::sirius_physical_operator>(source.release());
}

duckdb::unique_ptr<op::sirius_physical_operator> make_fragment_sink(
  exec::fragment_spec const& spec, duckdb::unique_ptr<op::sirius_physical_operator> subtree)
{
  auto const& types = subtree->types;
  // Refused at build, as distribute_plan() does: the wire would refuse the first batch.
  auto physical = subtree->get_physical_types();
  if (physical.empty()) {
    for (auto const& type : types) {
      if (auto const cudf_type = get_cudf_type(type)) { physical.push_back(*cudf_type); }
    }
  }
  for (auto const& type : physical) {
    if (!sendable(type)) {
      throw sirius::not_implemented_exception(
        "fragment exchange output: a column of cuDF type id {}",
        static_cast<std::int32_t>(type.id()));
    }
  }
  auto routing = spec.exchange_output->routing;
  if (routing.routing == op::exchange_spec::mode::hash && routing.key_cast_types.empty()) {
    routing.key_cast_types      = exec::hash_key_cast_types(routing.key_columns, types);
    routing.normalize_key_casts = true;
  }
  auto sink = duckdb::make_uniq<op::sirius_physical_exchange_sink>(
    types,
    subtree->estimated_cardinality,
    spec.edges->service,
    make_stream_id(spec.edges->query, spec.exchange_output->exchange_id),
    std::move(routing));
  if (subtree->has_physical_overrides()) {
    sink->set_physical_types(subtree->get_physical_types());
  }
  sink->children.push_back(std::move(subtree));
  return sink;
}

void settle_fragment_sends(exec::fragment_spec const& spec, bool sinks_in_body)
{
  if (spec.exchange_output || (sinks_in_body && spec.edges)) {
    wait_sent(*spec.edges->service, spec.edges->query);
  }
}

void abort_fragment_query(exec::fragment_spec const& spec,
                          std::exception_ptr const& error,
                          bool here_only) noexcept
{
  if (!spec.edges) { return; }
  try {
    std::string what = "unknown error";
    try {
      std::rethrow_exception(error);
    } catch (std::exception const& e) {
      what = e.what();
    } catch (...) {
    }
    if (here_only) {
      spec.edges->service->stop(spec.edges->query, what);
      return;
    }
    SIRIUS_LOG_WARN("A fragment of exchange query {} failed; aborting it on every worker: {}",
                    spec.edges->query,
                    what);
    spec.edges->service->abort(spec.edges->query, what);
  } catch (...) {  // best effort: the host's own abort remains
  }
}

void end_query(exchange_service& service, std::uint64_t query)
{
  wait_sent(service, query);
  service.forget(query);
}

}  // namespace sirius::exchange
