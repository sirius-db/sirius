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

#include "transparent/plan_decline_policy.hpp"

#include "log/logging.hpp"
#include "sirius_context.hpp"
#include "sirius_sql_rewrite.hpp"
#include "util/duckdb_error_message.hpp"

#include <duckdb/common/error_data.hpp>
#include <duckdb/common/exception.hpp>

#include <string_view>

namespace sirius::transparent {

namespace {

// With enable_duckdb_fallback off, surface a GPU plan-generation failure as a
// normal query error. Sanitize INTERNAL/FATAL (which would invalidate the whole
// database) to ExecutorException; keep other exception types as-is.
[[noreturn]] void rethrow_gpu_error_no_fallback(std::exception& e, const std::string& prefix)
{
  duckdb::ErrorData err(e);
  if (err.Type() == duckdb::ExceptionType::INTERNAL || err.Type() == duckdb::ExceptionType::FATAL) {
    throw duckdb::ExecutorException(prefix + err.RawMessage());
  }
  err.Throw(prefix);
}

void record_fallback(decline_statement statement, duckdb::SiriusContext& sirius_context) noexcept
{
  switch (statement) {
    case decline_statement::select:
    case decline_statement::explain_analyze: sirius_context.record_transparent_fallback(); break;
    case decline_statement::explain: break;
  }
}

/// Logs a decline that falls back to the CPU. @p label is empty for a generic validation failure.
void log_fallback(decline_statement statement, std::string_view label, std::string const& reason)
{
  auto const open  = label.empty() ? "" : " (";
  auto const close = label.empty() ? "" : ")";
  switch (statement) {
    case decline_statement::select:
    case decline_statement::explain_analyze:
      SIRIUS_LOG_INFO("Transparent execution fallback{}{}{}: {}", open, label, close, reason);
      break;
    case decline_statement::explain:
      SIRIUS_LOG_INFO(
        "Sirius EXPLAIN: would fall back to CPU{}{}{}: {}", open, label, close, reason);
      break;
  }
}

}  // namespace

void plan_decline_policy::apply(std::exception_ptr error,
                                decline_stage stage,
                                decline_statement statement,
                                plan_source_policy const& source_policy,
                                std::string const& sql,
                                duckdb::ClientContext& context,
                                duckdb::SiriusContext& sirius_context)
{
  try {
    std::rethrow_exception(error);
  } catch (duckdb::InterruptException&) {
    // Cancellation is never a fallback candidate — propagate as-is.
    throw;
  } catch (duckdb::SiriusRuntimeUnavailableException& e) {
    // Stable typed unavailable error: S3 keeps it as-is (no rewrite); a
    // LOCAL query falls back to the retained CPU plan when allowed.
    if (source_policy.reads_sirius_owned_s3() || sirius::references_sirius_owned_s3_parquet(sql)) {
      throw;
    }
    if (!duckdb::duckdb_fallback_enabled(context)) { throw; }
    require_non_s3_cpu_replay(source_policy, sirius::sanitized_message(e));
    record_fallback(statement, sirius_context);
    log_fallback(statement, "runtime unavailable", sirius::sanitized_message(e));
  } catch (duckdb::NotImplementedException& e) {
    // The retained physical plan also exposes sources hidden behind views.
    require_s3_cpu_replay(source_policy, sql, sirius::sanitized_message(e));
    if (!duckdb::duckdb_fallback_enabled(context)) {
      rethrow_gpu_error_no_fallback(e, "GPU plan generation failed: ");
    }
    require_non_s3_cpu_replay(source_policy, sirius::sanitized_message(e));
    record_fallback(statement, sirius_context);
    auto const message = sirius::sanitized_message(e);
    switch (stage) {
      case decline_stage::replan: log_fallback(statement, "replan unsupported", message); break;
      case decline_stage::validation:
        // gpu_plan_validation logged the read-view comparison failure.
        if (!message.starts_with("read-view mismatch:")) {
          log_fallback(statement, "unsupported", message);
        }
        break;
    }
  } catch (std::exception& e) {
    require_s3_cpu_replay(source_policy, sql, sirius::sanitized_message(e));
    if (!duckdb::duckdb_fallback_enabled(context)) {
      rethrow_gpu_error_no_fallback(e, "GPU plan generation failed: ");
    }
    require_non_s3_cpu_replay(source_policy, sirius::sanitized_message(e));
    record_fallback(statement, sirius_context);
    switch (stage) {
      case decline_stage::replan:
        log_fallback(statement, "replan failed", sirius::sanitized_message(e));
        break;
      case decline_stage::validation:
        log_fallback(statement, "", sirius::sanitized_message(e));
        break;
    }
  }
}

}  // namespace sirius::transparent
