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

/** A cursor over one materialized host result. It retains the engine until destroyed,
 * even at end of output. Use the reader from one thread at a time.
 */
typedef struct sirius_batch_reader sirius_batch_reader;

/** Export an owned schema immediately. The schema can outlive the reader and engine.
 * Release it through its ArrowSchema.release callback.
 */
SIRIUS_EXPORT sirius_status sirius_batch_reader_get_schema(const sirius_batch_reader* reader,
                                                           struct ArrowSchema* out_schema,
                                                           sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;

/** Wait for query retirement and return the next owned Arrow array. On success, an empty
 * release callback marks end of output. Failed queries yield no batches. Release each
 * returned array through its ArrowArray.release callback.
 */
SIRIUS_EXPORT sirius_status sirius_batch_reader_next(sirius_batch_reader* reader,
                                                     struct ArrowArray* out_array,
                                                     sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Transfer the reader and its current position to out_stream. Both pointer arguments and
 * *reader must be non-NULL. On success *reader becomes NULL; on failure it retains ownership.
 * Use the stream's release callback to close it. Its callbacks use errno codes
 * (ECANCELED for cancellation, ENOMEM for allocation failure, EIO for source mismatch).
 * get_last_error borrows the diagnostic until another stream operation or release.
 */
SIRIUS_EXPORT sirius_status
sirius_batch_reader_into_arrow_stream(sirius_batch_reader** reader,
                                      struct ArrowArrayStream* out_stream,
                                      sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Drop unread batches and skip future conversions while the execution continues.
 * Passing NULL is harmless.
 */
SIRIUS_EXPORT void sirius_batch_reader_destroy(sirius_batch_reader* reader) SIRIUS_C_NOEXCEPT;

/** Immutable report for a successful execution. Owns its output name and counts. */
typedef struct sirius_execution_report sirius_execution_report;

/** Borrow the terminal name until the report is destroyed, or return NULL for a NULL report. */
SIRIUS_EXPORT const char* sirius_execution_report_output_name(const sirius_execution_report* report)
  SIRIUS_C_NOEXCEPT;

/** Return the number of rows produced by the terminal, including for discard delivery. */
SIRIUS_EXPORT uint64_t sirius_execution_report_rows(const sirius_execution_report* report)
  SIRIUS_C_NOEXCEPT;

/** Return the number of nonempty batches produced by the terminal. */
SIRIUS_EXPORT uint64_t sirius_execution_report_batches(const sirius_execution_report* report)
  SIRIUS_C_NOEXCEPT;

/** Destroy a report. A NULL handle is allowed. */
SIRIUS_EXPORT void sirius_execution_report_destroy(sirius_execution_report* report)
  SIRIUS_C_NOEXCEPT;

/** Wait for the query to finish and release its execution handle.
 *
 * execution, *execution and out_report are required. If any is NULL, return
 * SIRIUS_INVALID_ARGUMENT without consuming the handle. Otherwise, set *execution to NULL
 * and block until the worker exits, even if the query fails.
 *
 * On SIRIUS_SUCCESS, *out_report owns the report. The report can outlive the execution and
 * the engine. On failure, a supplied report slot is cleared and optional out_error receives
 * an owned diagnostic or NULL. Release the diagnostic with sirius_error_destroy().
 * Failures include:
 * - SIRIUS_SOURCE_MISMATCH if the input changed, cannot be read or does not match the plan;
 * - SIRIUS_ALLOCATION_FAILURE if the query runs out of memory;
 * - SIRIUS_CANCELLED if cancellation was the terminal outcome;
 * - SIRIUS_INTERNAL_ERROR for unexpected admission or execution failures.
 *
 * @code{.c}
 * sirius_execution_report *report = NULL;
 * sirius_error *error = NULL;
 * sirius_status status = sirius_execution_wait(&execution, &report, &error);
 * if (status == SIRIUS_SUCCESS) {
 *   printf("%" PRIu64 " rows\n", sirius_execution_report_rows(report));
 * }
 * sirius_execution_report_destroy(report);
 * sirius_error_destroy(error);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_execution_wait(sirius_execution** execution,
                                                  sirius_execution_report** out_report,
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
