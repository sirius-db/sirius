// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <duckdb/common/unique_ptr.hpp>

namespace duckdb {
class SiriusContext;
}

namespace sirius {
struct operator_params;
namespace op {
class sirius_physical_operator;
}

namespace planner {
struct prepared_node;

/// Lower the bound tree without opening files, admitting a query or constructing pipelines.
duckdb::unique_ptr<op::sirius_physical_operator> lower_prepared_plan(
  const prepared_node& root, const operator_params& options, duckdb::SiriusContext& runtime);

}  // namespace planner
}  // namespace sirius
