// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "planner/prepared_plan.hpp"

struct sirius_plan;

namespace sirius::planner {
// Bind paths, types, expressions and operator parameters without I/O or a runtime.
// The caller retains the public plan for the lifetime of the returned binding.
// Unsupported expressions and parameters throw not_implemented_exception.
// Bind SINGLE parameters without binding the child, for fragment-owned inputs.
prepared_aggregate bind_single_aggregate(const sirius_plan_node& node);

prepared_output bind_prepared_plan(const sirius_plan& plan, sirius_output_delivery delivery);
}  // namespace sirius::planner
