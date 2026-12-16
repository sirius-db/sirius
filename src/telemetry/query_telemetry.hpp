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

#include "telemetry-bridge/gen/quent.hpp"

#include <optional>
#include <string>
#include <variant>

namespace sirius {
struct operator_params;
}

namespace sirius::telemetry {

class telemetry_context;

/// Each engine owns its WorkerQuery. Only standalone executions own the parents.
class query_telemetry {
  struct gateway_led {
    quent::query::QueryId query_id;
    quent::query_attempt::QueryAttemptId query_attempt_id;
  };

  struct local {
    quent::DynamicFsmHandle<quent::Query> query_handle;
    quent::DynamicFsmHandle<quent::QueryAttempt> query_attempt_handle;
  };

  using query_info = std::variant<gateway_led, local>;

 public:
  [[nodiscard]] static query_telemetry create(const operator_params& options,
                                              const telemetry_context& context,
                                              const std::optional<std::string>& query_label,
                                              const std::optional<std::string>& session_label);

  ~query_telemetry();

  void planning();
  void executing();
  void finished(bool success) noexcept;

  [[nodiscard]] quent::query::QueryId query_id() const;
  [[nodiscard]] quent::query_attempt::QueryAttemptId attempt_id() const;
  [[nodiscard]] quent::worker_query::WorkerQueryId worker_query_id() const;

 private:
  query_telemetry(const telemetry_context& context, query_info info);

  query_info query_info_;
  quent::DynamicFsmHandle<quent::WorkerQuery> worker_query_handle_;
  bool finished_ = false;
};

}  // namespace sirius::telemetry
