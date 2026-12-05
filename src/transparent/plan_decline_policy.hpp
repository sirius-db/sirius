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

#include "transparent/plan_source_policy.hpp"

#include <cstdint>
#include <exception>
#include <string>

namespace duckdb {
class ClientContext;
class SiriusContext;
}  // namespace duckdb

namespace sirius::transparent {

/// Where GPU planning declined a statement.
enum class decline_stage : uint8_t {
  /// Planning the statement again from its SQL text.
  replan,
  /// Building and validating the Sirius plan.
  validation,
};

/// Which statement declined. Every statement follows SELECT's rethrow rules; this selects the
/// counter and the log line.
enum class decline_statement : uint8_t {
  select,
  /// Plain EXPLAIN executes nothing: it records no fallback and logs its own line, so a grep for
  /// SELECT's fallback line counts only executed statements.
  explain,
  explain_analyze,
};

/// Decides whether a plan-time decline falls back to DuckDB's CPU plan or fails the statement.
class plan_decline_policy {
 public:
  /// Rethrows @p error, or a replacement for it, unless CPU fallback is allowed. Returns only
  /// when the statement may run DuckDB's CPU plan, after recording and logging the fallback.
  static void apply(std::exception_ptr error,
                    decline_stage stage,
                    decline_statement statement,
                    plan_source_policy const& source_policy,
                    std::string const& sql,
                    duckdb::ClientContext& context,
                    duckdb::SiriusContext& sirius_context);
};

}  // namespace sirius::transparent
