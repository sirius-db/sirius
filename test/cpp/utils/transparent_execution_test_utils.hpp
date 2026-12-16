/*
 * Copyright 2025, Sirius Contributors.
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

#include "catch.hpp"
#include "sirius_context.hpp"
#include "utils/compressed_materialization_recorder.hpp"
#include "utils/scoped_sirius_setting.hpp"

#include <duckdb.hpp>

#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>

namespace sirius::test {

inline duckdb::shared_ptr<duckdb::SiriusContext> get_registered_sirius_context(
  duckdb::Connection& con)
{
  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx != nullptr);
  return sirius_ctx;
}

inline duckdb::SiriusContext::transparent_execution_stats get_transparent_execution_stats(
  duckdb::Connection& con)
{
  return get_registered_sirius_context(con)->get_transparent_execution_stats();
}

/// Keep the observer with this test connection, never in production SiriusContext.
/// The first snapshot subscribes; take it before the operation being measured.
class compressed_materialization_test_state : public duckdb::ClientContextState {
 public:
  explicit compressed_materialization_test_state(event::query_event_publisher& publisher)
    : recorder(publisher)
  {
  }
  compressed_materialization_recorder recorder;
};

inline compressed_materialization_stats get_compressed_materialization_stats(
  duckdb::Connection& con)
{
  auto observer = con.context->registered_state->GetOrCreate<compressed_materialization_test_state>(
    "compressed_materialization_test", get_registered_sirius_context(con)->get_event_publisher());
  return observer->recorder.snapshot();
}

inline void require_transparent_execution_delta(
  const duckdb::SiriusContext::transparent_execution_stats& before,
  const duckdb::SiriusContext::transparent_execution_stats& after,
  uint64_t expected_rebind_delta,
  uint64_t expected_fallback_delta,
  uint64_t expected_execution_delta,
  uint64_t expected_runtime_fallback_delta = 0)
{
  CHECK(after.certificate_mismatches == before.certificate_mismatches);
  CHECK(after.certificate_incompletes == before.certificate_incompletes);
  CHECK(after.checkpoint_revalidation_failures == before.checkpoint_revalidation_failures);
  REQUIRE(after.successful_rebinds == before.successful_rebinds + expected_rebind_delta);
  REQUIRE(after.fallbacks == before.fallbacks + expected_fallback_delta);
  REQUIRE(after.executions == before.executions + expected_execution_delta);
  REQUIRE(after.runtime_fallbacks == before.runtime_fallbacks + expected_runtime_fallback_delta);
  REQUIRE(after.late_failure_no_replay == before.late_failure_no_replay);
  REQUIRE(after.lease_held_at_replay == before.lease_held_at_replay);
}

/// Run a reference query on DuckDB and verify that Sirius never intercepted it.
inline duckdb::unique_ptr<duckdb::QueryResult> run_cpu_query(duckdb::Connection& con,
                                                             const std::string& query)
{
  INFO(query);
  scoped_sirius_setting const cpu{con, "gpu_execution", false};
  auto const before = get_transparent_execution_stats(con);
  auto result       = con.Query(query);
  REQUIRE(result);
  if (result->HasError()) { UNSCOPED_INFO("DuckDB CPU query error: " << result->GetError()); }
  REQUIRE_FALSE(result->HasError());
  require_transparent_execution_delta(before, get_transparent_execution_stats(con), 0, 0, 0);
  return result;
}

/**
 * @brief How Sirius completed one transparently executed query, as the delta of
 * `duckdb::SiriusContext::transparent_execution_stats` across it shows.
 */
enum class execution_path {
  gpu,                 ///< Ran on the GPU without CPU Replay; the rows or error are the GPU's.
  cpu_replay,          ///< Failed on the GPU at runtime; DuckDB re-ran it on the CPU.
  plan_time_fallback,  ///< Sirius declined to plan it; DuckDB ran it on the CPU from the start.
};

[[nodiscard]] constexpr std::string_view to_string(execution_path path) noexcept
{
  switch (path) {
    case execution_path::gpu: return "gpu";
    case execution_path::cpu_replay: return "cpu_replay";
    case execution_path::plan_time_fallback: return "plan_time_fallback";
  }
  return "unknown";
}

inline std::ostream& operator<<(std::ostream& os, execution_path path)
{
  return os << to_string(path);
}

/**
 * @brief Requires that exactly one transparently executed query ran between @p before and @p after,
 * and that it took @p expected.
 */
inline void require_execution_path(const duckdb::SiriusContext::transparent_execution_stats& before,
                                   const duckdb::SiriusContext::transparent_execution_stats& after,
                                   execution_path expected)
{
  INFO("expected execution path: " << expected);
  switch (expected) {
    case execution_path::gpu:
      require_transparent_execution_delta(before, after, 1, 0, 1, 0);
      return;
    case execution_path::cpu_replay:
      require_transparent_execution_delta(before, after, 1, 0, 1, 1);
      return;
    case execution_path::plan_time_fallback:
      require_transparent_execution_delta(before, after, 0, 1, 0, 0);
      return;
  }
  FAIL("unknown execution path");
}

}  // namespace sirius::test
