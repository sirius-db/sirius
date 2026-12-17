// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/sirius_physical_arrow_result_collector.hpp"

#include <sirius-c/plan/prepare.h>

namespace sirius::c_api {

/// Start through the public execution path, optionally observing batches at the terminal operator.
sirius_status start_observing_batches(sirius_prepared_plan** prepared,
                                      sirius_execution** out_execution,
                                      sirius_batch_reader** out_reader,
                                      sirius_error** error,
                                      op::arrow_batch_observer observe,
                                      output::host_buffer_allocator allocate = {}) noexcept;

}  // namespace sirius::c_api
