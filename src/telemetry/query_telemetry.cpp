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

#include "telemetry/query_telemetry.hpp"

#include "log/logging.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"
#include "telemetry/telemetry_context.hpp"
#include "telemetry/uuid.hpp"

#include <utility>

namespace sirius::telemetry {

query_telemetry query_telemetry::create(const operator_params& options,
                                        const telemetry_context& context,
                                        const std::optional<std::string>& query_label,
                                        const std::optional<std::string>& session_label)
{
  if (!options.telemetry_query_uuid.empty() || !options.telemetry_query_attempt_uuid.empty()) {
    auto const query   = parse_uuid(options.telemetry_query_uuid);
    auto const attempt = parse_uuid(options.telemetry_query_attempt_uuid);
    if (!query || !attempt) {
      throw invalid_input_exception(
        "Gateway telemetry requires both sirius_telemetry_query_uuid and "
        "sirius_telemetry_query_attempt_uuid to be valid UUIDs");
    }
    return query_telemetry(
      context,
      gateway_led{quent::query::QueryId{*query}, quent::query_attempt::QueryAttemptId{*attempt}});
  }

  auto query = context.context()
                 .query_observer()
                 ->handle()
                 .received({.instance_name  = query_label.value_or("unnamed_query"),
                            .query_group_id = context.query_group_id_for(session_label)})
                 .into_dynamic();

  // Standalone executions have one attempt and no gateway execution number.
  auto attempt =
    context.context()
      .query_attempt_observer()
      ->handle()
      .created({.query_id = query.id(), .execution_number = std::nullopt, .attempt_number = 1})
      .into_dynamic();
  return query_telemetry(context, local{std::move(query), std::move(attempt)});
}

void query_telemetry::planning()
{
  if (auto* owned = std::get_if<local>(&query_info_)) {
    owned->query_handle.running();
    owned->query_attempt_handle.executing();
  }
  worker_query_handle_.planning();
}

void query_telemetry::executing() { worker_query_handle_.executing(); }

// An execution that unwinds before explicit completion failed.
query_telemetry::~query_telemetry() { finished(false); }

void query_telemetry::finished(bool success) noexcept
{
  if (std::exchange(finished_, true)) { return; }

  try {
    worker_query_handle_.finished({.success = success});
    if (auto* owned = std::get_if<local>(&query_info_)) {
      owned->query_attempt_handle.finished({.success = success});
      owned->query_handle.finished({.success = success});
    }
  } catch (...) {
    log::log_noexcept([] { SIRIUS_LOG_ERROR("Failed to finish query telemetry"); });
  }
}

quent::query::QueryId query_telemetry::query_id() const
{
  if (auto const* gateway = std::get_if<gateway_led>(&query_info_)) { return gateway->query_id; }
  return std::get<local>(query_info_).query_handle.id();
}

quent::query_attempt::QueryAttemptId query_telemetry::attempt_id() const
{
  if (auto const* gateway = std::get_if<gateway_led>(&query_info_)) {
    return gateway->query_attempt_id;
  }
  return std::get<local>(query_info_).query_attempt_handle.id();
}

quent::worker_query::WorkerQueryId query_telemetry::worker_query_id() const
{
  return worker_query_handle_.id();
}

query_telemetry::query_telemetry(const telemetry_context& context, query_info info)
  : query_info_(std::move(info)),
    worker_query_handle_(
      context.context()
        .worker_query_observer()
        ->handle()
        .init({.query_attempt_id = attempt_id(), .worker_id = context.worker_id()})
        .into_dynamic())
{
}

}  // namespace sirius::telemetry
