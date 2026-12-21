// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/sirius_physical_arrow_result_collector.hpp"

#include <duckdb/common/unique_ptr.hpp>

struct sirius_plan_node;

namespace duckdb {
class SiriusContext;
}

namespace sirius {
struct operator_params;

namespace planner {
struct prepared_output;
struct prepared_aggregate;

// Shared SINGLE pipeline for a bound public node or a fragment-owned child.
duckdb::unique_ptr<op::sirius_physical_operator> lower_single_aggregate(
  const sirius_plan_node& node,
  const prepared_aggregate& aggregate,
  duckdb::unique_ptr<op::sirius_physical_operator> input,
  const operator_params& options,
  duckdb::SiriusContext& runtime);

/// Lower the bound tree without opening files, admitting a query or constructing pipelines.
duckdb::unique_ptr<op::sirius_physical_arrow_result_collector> lower_prepared_plan(
  const prepared_output& root,
  const operator_params& options,
  duckdb::SiriusContext& runtime,
  std::shared_ptr<output::arrow_result_state> result,
  op::arrow_batch_observer observe,
  output::host_buffer_allocator allocate);

}  // namespace planner
}  // namespace sirius
