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

/** The single host result of a local execution. A reader may move between threads and must be
 * used by one thread at a time. It can be used independently of the execution handle.
 * The reader combines output from all admitted GPUs without guaranteeing row order.
 */
typedef struct sirius_batch_reader sirius_batch_reader;

/** Export the result schema, available as soon as start succeeds. The caller owns the
 * returned schema and releases it through out_schema->release. Its lifetime is independent
 * of the reader. out_schema must be writable and must not hold an unreleased schema.
 */
SIRIUS_EXPORT sirius_status sirius_batch_reader_get_schema(const sirius_batch_reader* reader,
                                                           struct ArrowSchema* out_schema,
                                                           sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;

/** Read one batch. This version buffers the full result and blocks until retirement.
 * Later versions may return batches while execution is running.
 *
 * On success, a NULL out_array->release marks end of output. Otherwise, the caller owns
 * the batch and releases it through out_array->release. Its host buffers can outlive
 * the reader, execution, and engine. Subsequent reads after end of output return end of
 * output. With materialized delivery, a failed query returns no batches and each read
 * reports the same terminal status as sirius_execution_wait(), including SIRIUS_CANCELLED
 * when cancellation is the terminal cause.
 * out_array must be writable and must not hold an unreleased batch.
 */
SIRIUS_EXPORT sirius_status sirius_batch_reader_next(sirius_batch_reader* reader,
                                                     struct ArrowArray* out_array,
                                                     sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Release the reader, discarding unread batches and stopping further materialization.
 * The execution continues and can still be waited on. A reader retains the engine
 * until it is destroyed, including after end of output. A NULL handle is allowed.
 */
SIRIUS_EXPORT void sirius_batch_reader_destroy(sirius_batch_reader* reader) SIRIUS_C_NOEXCEPT;

/** Counts of rows and nonempty batches produced by a successful execution.
 * Counts are available even when the caller skips or drops the host reader.
 */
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
