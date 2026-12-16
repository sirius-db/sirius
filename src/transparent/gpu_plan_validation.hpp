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

#include "op/sirius_physical_operator.hpp"
#include "transparent/read_view_registry.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
class ClientContext;
class LogicalOperator;
class PreparedStatementData;
class SiriusConnectionState;
class SiriusContext;
}  // namespace duckdb

namespace sirius::planner {
struct delim_cte_proofs;
}

namespace sirius::transparent {

struct validated_gpu_plan {
  duckdb::unique_ptr<op::sirius_physical_operator> plan;
  std::vector<op::scan::bound_read_view> physical_original_views;
  std::uint64_t pin_epoch;
  std::uint64_t distributed_query;
};

// The caller holds the planning permit through validation and installation.
validated_gpu_plan validate_gpu_plan(
  duckdb::SiriusContext& sirius_context,
  duckdb::ClientContext& context,
  duckdb::PreparedStatementData const& prepared,
  duckdb::unique_ptr<duckdb::LogicalOperator>&& validation_plan,
  candidate_origin origin,
  op::scan::logical_bound_read_view_capture* logical_original_views,
  std::shared_ptr<planner::delim_cte_proofs const> const& cte_reader_proofs,
  std::string const& current_query_sql,
  duckdb::SiriusConnectionState* conn_state);

}  // namespace sirius::transparent
