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
