// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Wait for or release a running plan through the C ABI.
 */
#pragma once

#include <sirius-c/error.h>

#ifdef __cplusplus
extern "C" {
#endif

/** A running plan. The handle retains its engine. It may be transferred between threads and
 * must be used by one thread at a time.
 */
typedef struct sirius_execution sirius_execution;

/** Reserved for the output reader returned by a future version of start. */
typedef struct sirius_batch_reader sirius_batch_reader;

/** Counts of batches and rows that reached the end of a successful execution. */
typedef struct sirius_execution_report {
  uint64_t rows;
  uint64_t batches;
} sirius_execution_report;

/** Wait for the query to finish and release its execution handle.
 *
 * execution, *execution and out_report are required. If any is NULL, return
 * SIRIUS_INVALID_ARGUMENT without consuming the handle. Otherwise, set *execution to NULL
 * and block until the worker exits, even if the query fails.
 *
 * On SIRIUS_SUCCESS, *out_report contains the query's output row and batch counts.
 * On failure, a supplied report is zeroed and optional out_error receives an owned
 * diagnostic or NULL. Release the diagnostic with sirius_error_destroy(). Failures include:
 * - SIRIUS_SOURCE_MISMATCH if the input changed, cannot be read or does not match the plan;
 * - SIRIUS_ALLOCATION_FAILURE if the query runs out of memory;
 * - SIRIUS_INTERNAL_ERROR for unexpected admission or execution failures.
 *
 * @code{.c}
 * sirius_execution_report report;
 * sirius_error *error = NULL;
 * sirius_status status = sirius_execution_wait(&execution, &report, &error);
 * if (status == SIRIUS_SUCCESS) { printf("%" PRIu64 " rows\n", report.rows); }
 * sirius_error_destroy(error);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_execution_wait(sirius_execution** execution,
                                                  sirius_execution_report* out_report,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Release an execution without collecting a report or diagnostic.
 *
 * If the query is still running, request cancellation and block until the worker exits.
 * Use sirius_execution_wait() to let the query finish and check its status. A NULL handle
 * is allowed. A released handle must not be reused. Releasing the engine's last owner
 * shuts it down. An unrecoverable shutdown failure terminates the process.
 *
 * @code{.c}
 * sirius_execution_destroy(execution);
 * execution = NULL;
 * @endcode
 */
SIRIUS_EXPORT void sirius_execution_destroy(sirius_execution* execution) SIRIUS_C_NOEXCEPT;

#ifdef __cplusplus
}
#endif
