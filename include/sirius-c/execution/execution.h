// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Wait for or release a running plan through the C ABI.
 */
#pragma once

#include <sirius-c/arrow.h>
#include <sirius-c/error.h>

#ifdef __cplusplus
extern "C" {
#endif

/** A running plan. The handle retains its engine. It may be transferred between threads and
 * must be used by one thread at a time.
 */
typedef struct sirius_execution sirius_execution;

/** Counts of rows and nonempty batches in the single logical result across admitted GPUs.
 * Counts are available even when the caller skips or drops the host stream.
 */
typedef struct sirius_execution_report {
  uint64_t rows;
  uint64_t batches;
} sirius_execution_report;

/** Consume *execution and block until the query finishes and retires.
 *
 * execution, *execution and out_report are required. After argument validation, *execution
 * becomes NULL even if the query fails. out_report receives counts on success and is zeroed
 * on failure. If out_error is supplied, it receives an owned diagnostic on failure, or NULL.
 */
SIRIUS_EXPORT sirius_status sirius_execution_wait(sirius_execution** execution,
                                                  sirius_execution_report* out_report,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Release the execution, requesting cancellation and waiting for safe retirement if it is
 * still running. A NULL handle is allowed. Releasing the engine's last owner shuts it down;
 * an unrecoverable shutdown failure terminates the process.
 */
SIRIUS_EXPORT void sirius_execution_destroy(sirius_execution* execution) SIRIUS_C_NOEXCEPT;

#ifdef __cplusplus
}
#endif
