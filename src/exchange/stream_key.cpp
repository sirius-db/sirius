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

#include "exchange/stream_key.hpp"

#include "sirius/message_exception.hpp"

namespace sirius::exchange {
namespace {

constexpr stream_id edge_mask = (stream_id{1} << query_stream_bits) - 1;

}  // namespace

stream_id make_stream_id(distributed_query_id query, std::uint64_t n)
{
  if (query >= distributed_query_limit) {
    throw sirius::invalid_input_exception(
      "exchange: distributed query {} is not below {}", query, distributed_query_limit);
  }
  if (n >= (std::uint64_t{1} << query_stream_bits)) {
    throw sirius::invalid_input_exception("exchange: query {} needs more than {} streams",
                                          query,
                                          std::uint64_t{1} << query_stream_bits);
  }
  return (query << query_stream_bits) | n;
}

execution_id execution_of(distributed_query_id query) noexcept { return {0, query}; }

distributed_query_id distributed_query_of(execution_id execution)
{
  if (execution.hi != 0 || execution.lo >= distributed_query_limit) {
    throw sirius::invalid_input_exception(
      "exchange: execution {:016x}{:016x} is no distributed query", execution.hi, execution.lo);
  }
  return execution.lo;
}

inbox_key inbox_of(stream_id stream, worker_t receiver) noexcept
{
  return {execution_of(query_of(stream)), static_cast<edge_id>(stream & edge_mask), receiver};
}

stream_key stream_key_of(stream_id stream, worker_t sender, worker_t receiver) noexcept
{
  return {
    execution_of(query_of(stream)), static_cast<edge_id>(stream & edge_mask), sender, receiver};
}

stream_id stream_id_of(execution_id execution, edge_id edge)
{
  return make_stream_id(distributed_query_of(execution), edge);
}

}  // namespace sirius::exchange
