// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <sirius/context/context.hpp>

// Compile the public context header independently of engine and integration headers.
auto* volatile public_context_factory     = &sirius::Context::create;
auto volatile public_context_prepare      = &sirius::Context::prepare;
auto volatile public_context_prepare_with = &sirius::Context::prepare_with;
auto volatile public_plan_prepare         = &sirius::Plan::prepare;
auto volatile public_plan_prepare_with    = &sirius::Plan::prepare_with;
