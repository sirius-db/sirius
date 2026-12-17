// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/sirius_physical_arrow_result_collector.hpp"

#include <duckdb/common/unique_ptr.hpp>

namespace duckdb {
class SiriusContext;
}

namespace sirius {
struct operator_params;

namespace planner {
struct prepared_output;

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
