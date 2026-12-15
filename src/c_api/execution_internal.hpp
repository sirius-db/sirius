// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "c_api/host_arrow_export.hpp"

#include <cuda/stream_ref>

#include <sirius-c/plan/prepare.h>

#include <functional>
#include <stop_token>

namespace cucascade {
class read_only_data_batch;
}

namespace sirius::c_api {

/// The callback borrows a batch on the producing GPU and stream for the duration of the call.
using batch_observer =
  std::function<void(const cucascade::read_only_data_batch&, ::cuda::stream_ref, std::stop_token)>;

/// Start through the public execution path, optionally observing batches at the terminal operator.
sirius_status start_observing_batches(sirius_prepared_plan** prepared,
                                      sirius_execution** out_execution,
                                      sirius_batch_reader** out_reader,
                                      sirius_error** error,
                                      batch_observer observe,
                                      host_buffer_allocator allocate = {}) noexcept;

}  // namespace sirius::c_api
