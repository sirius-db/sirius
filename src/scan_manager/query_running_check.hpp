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

#include "duckdb/common/exception.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "pipeline/completion_handler.hpp"
#include "query_id.hpp"

#include <exception>
#include <functional>

namespace sirius::scan_manager {

/**
 * @brief Throw unless @p query_id may keep preparing scan work.
 *
 * In order: the query's terminal error, whatever @p interrupted throws (the runtime-unavailable
 * error once runtime health has failed), then `InterruptException` for a user interrupt or a
 * quiescing query.
 *
 * The gate is read before the health check. A runtime failure publishes failed health before it
 * quiesces queries, so a query that is quiescing for that reason sees the failure in
 * @p interrupted. Reading health first could miss a failure published in between and report it
 * as a user interrupt, which is never replayed on the CPU.
 */
inline void check_query_running(exec::query_lifecycle_registry const& lifecycle,
                                sirius::query_id_t query_id,
                                pipeline::completion_handler* completion,
                                std::function<bool()> const& interrupted)
{
  if (completion) {
    if (auto error = completion->terminal_error()) { std::rethrow_exception(error); }
  }
  bool const quiescing = lifecycle.state(query_id) == exec::query_lifecycle_state::quiescing;
  if (interrupted && interrupted()) {
    if (completion) {
      completion->report_error(std::make_exception_ptr(duckdb::InterruptException()));
      if (auto error = completion->terminal_error()) { std::rethrow_exception(error); }
    }
    throw duckdb::InterruptException();
  }
  if (quiescing) { throw duckdb::InterruptException(); }
}

}  // namespace sirius::scan_manager
