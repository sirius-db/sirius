// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Bind and inspect a physical plan through the C ABI.
 *
 * Functions in this header clear required output slots before work. Output slots must not
 * contain unreleased handles. Optional out_error receives an owned diagnostic on failure, or
 * NULL. Missing required pointers return SIRIUS_INVALID_ARGUMENT, and allocation and
 * unexpected failures return SIRIUS_ALLOCATION_FAILURE or SIRIUS_INTERNAL_ERROR. No
 * exceptions cross the ABI.
 */
#pragma once

#include <sirius-c/context/context.h>
#include <sirius-c/execution/execution.h>
#include <sirius-c/plan/plan.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Immutable execution placement for a prepared plan.
 *
 * @par Thread safety
 * Handles may be transferred between threads. Concurrent reads are safe. Destruction must
 * not overlap any use of the handle.
 */
typedef struct sirius_bindings sirius_bindings;
/** Immutable options for one preparation. They change how a plan is checked, never what it
 * computes. They also select how output batches are delivered. Ownership and thread safety are
 * those of sirius_bindings.
 */
typedef struct sirius_prepare_options sirius_prepare_options;
/** A plan bound to an engine. Retains the engine and the plan, so it stays valid after the
 * context handle and the caller's plan reference are released. While it exists, the engine
 * counts as active for the one-engine-per-process rule of sirius_context.
 *
 * @par Thread safety
 * A handle may be transferred between threads but must be used by one thread at a time.
 */
typedef struct sirius_prepared_plan sirius_prepared_plan;

/** When to check a bound Parquet file against the plan's schema. */
typedef uint32_t sirius_source_check;
enum {
  SIRIUS_SOURCE_CHECK_AT_OPEN    = 0, /**< Check each file only when execution opens it. */
  SIRIUS_SOURCE_CHECK_AT_PREPARE = 1  /**< Also check every bound file during preparation. */
};

/** Delivery policy for the plan's local output. */
typedef uint32_t sirius_output_delivery;
enum { SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW = 0, SIRIUS_OUTPUT_DISCARD = 1 };

/** Use the context's local runtime to select GPUs when execution starts.
 * out_bindings must not be NULL. On success, release *out_bindings with
 * sirius_bindings_destroy().
 * @code{.c}
 * sirius_bindings *bindings = NULL;
 * sirius_status status = sirius_bindings_local(&bindings, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_bindings_local(sirius_bindings** out_bindings,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Release bindings. A NULL handle is allowed. A released handle must not be reused.
 * @code{.c}
 * sirius_bindings_destroy(bindings);
 * bindings = NULL;
 * @endcode
 */
SIRIUS_EXPORT void sirius_bindings_destroy(sirius_bindings* bindings) SIRIUS_C_NOEXCEPT;

/** Create options with the given source check. An unknown source_check returns
 * SIRIUS_INVALID_ARGUMENT. out_options must not be NULL. On success, release *out_options
 * with sirius_prepare_options_destroy().
 * @code{.c}
 * sirius_prepare_options *options = NULL;
 * sirius_status status =
 *   sirius_prepare_options_create(SIRIUS_SOURCE_CHECK_AT_PREPARE, &options, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_prepare_options_create(sirius_source_check source_check,
                                                          sirius_prepare_options** out_options,
                                                          sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
/** Create options with the given source check and output delivery policy.
 * Unknown values return SIRIUS_INVALID_ARGUMENT.
 */
SIRIUS_EXPORT sirius_status
sirius_prepare_options_create_with_output_delivery(sirius_source_check source_check,
                                                   sirius_output_delivery delivery,
                                                   sirius_prepare_options** out_options,
                                                   sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Release options. A NULL handle is allowed. A released handle must not be reused.
 * @code{.c}
 * sirius_prepare_options_destroy(options);
 * options = NULL;
 * @endcode
 */
SIRIUS_EXPORT void sirius_prepare_options_destroy(sirius_prepare_options* options)
  SIRIUS_C_NOEXCEPT;

/** Prepare a plan with SIRIUS_SOURCE_CHECK_AT_OPEN. Otherwise identical to
 * sirius_context_prepare_with().
 * @code{.c}
 * sirius_prepared_plan *prepared = NULL;
 * sirius_status status = sirius_context_prepare(context, plan, bindings, &prepared, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_context_prepare(const sirius_context* context,
                                                   const sirius_plan* plan,
                                                   const sirius_bindings* bindings,
                                                   sirius_prepared_plan** out_prepared,
                                                   sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Check that the engine can run a plan and bind its resources.
 *
 * The plan root must be an explicit output terminal. Its input can contain local Parquet scans,
 * filters, projects, SINGLE aggregates, sorts and top-N nodes. Preparation resolves relative scan
 * paths against the working directory and binds expressions and operator parameters. Boolean,
 * Int32, Int64, Float32, Float64, String and Date32 columns are supported. A filter predicate or
 * the combined expressions of one project may expand to at most 100,000 engine expression nodes
 * after duplicating shared operands. Larger expressions are unsupported. Top-N limits above
 * INT32_MAX are unsupported by the engine's row-index representation.
 *
 * SINGLE aggregation computes final results using the engine's local and merge operators.
 * Float32 SUM and AVG accumulate as Float64. Integer SUM accumulates in the engine's wide
 * integer representation and fails at execution if its final value does not fit Int64. Sort
 * and top-N include the merge stages needed to order results across input batches.
 * String results use Arrow UTF-8 with 32-bit offsets; a result batch with more than INT32_MAX
 * bytes of string data fails at execution. Date32 output contains signed days since 1970-01-01.
 * With local bindings, the runtime selects GPUs when execution starts. Preparation never changes
 * the plan, builds operators or admits a query. With SIRIUS_SOURCE_CHECK_AT_PREPARE, it also reads
 * the footer of every bound Parquet file and compares it with the plan's schema. A required field
 * must be REQUIRED in the file.
 * Execution checks each file again when it opens it. Successful preparation establishes support
 * for the plan's node kinds, bound sources and expressions. Start builds and dispatches the
 * operators using those bindings. Admission and file-open failures are reported by wait.
 *
 * All arguments except out_error are required; context, plan, bindings and options are
 * borrowed for the call. out_prepared is cleared before work and must not hold an unreleased
 * handle. On success, release *out_prepared with sirius_prepared_plan_destroy(). Failures
 * return:
 * - SIRIUS_INVALID_ARGUMENT if a required argument is NULL;
 * - SIRIUS_UNSUPPORTED if the plan lacks an output terminal at the root or has a node,
 *   source or expression this engine cannot run;
 * - SIRIUS_BINDING_MISMATCH if a resource cannot be bound;
 * - SIRIUS_SOURCE_MISMATCH if a checked file cannot be read or does not match the plan;
 * - SIRIUS_ALLOCATION_FAILURE if memory runs out;
 * - SIRIUS_INTERNAL_ERROR if the engine has failed and can no longer run plans, or on an
 *   unexpected failure.
 *
 * @code{.c}
 * sirius_prepared_plan *prepared = NULL;
 * sirius_error *error = NULL;
 * sirius_status status =
 *   sirius_context_prepare_with(context, plan, bindings, options, &prepared, &error);
 * if (status == SIRIUS_SUCCESS) { sirius_prepared_plan_destroy(prepared); }
 * sirius_error_destroy(error);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_context_prepare_with(const sirius_context* context,
                                                        const sirius_plan* plan,
                                                        const sirius_bindings* bindings,
                                                        const sirius_prepare_options* options,
                                                        sirius_prepared_plan** out_prepared,
                                                        sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Return a new owning reference to the plan as prepared, or NULL for a NULL handle.
 * Release it with sirius_plan_release().
 * @code{.c}
 * sirius_plan *prepared_plan = sirius_prepared_plan_plan(prepared);
 * @endcode
 */
SIRIUS_EXPORT sirius_plan* sirius_prepared_plan_plan(const sirius_prepared_plan* prepared)
  SIRIUS_C_NOEXCEPT;

/** Build the operators synchronously and dispatch the query to a worker thread.
 *
 * Start returns SIRIUS_INVALID_ARGUMENT for a missing required argument and leaves
 * the plan intact. It returns SIRIUS_ALLOCATION_FAILURE if memory runs out and
 * SIRIUS_INTERNAL_ERROR for other failures building or dispatching the query.
 *
 * @code{.c}
 * sirius_execution *execution = NULL;
 * sirius_batch_reader *reader = NULL;
 * sirius_status status = sirius_prepared_plan_start(&prepared, &execution, &reader, NULL);
 * if (status == SIRIUS_SUCCESS) {
 *   sirius_execution_report *report = NULL;
 *   status = sirius_execution_wait(&execution, &report, NULL);
 *   sirius_execution_report_destroy(report);
 *   sirius_batch_reader_destroy(reader);
 * }
 * @endcode
 *
 * prepared, *prepared and out_execution are required. Materialized host delivery also
 * requires out_reader. Discard delivery clears out_reader if supplied.
 * After argument validation, *prepared becomes NULL even if lowering or dispatch fails.
 * On success *out_execution owns the execution. With materialized delivery,
 * *out_reader owns a batch reader combining the host result across all admitted GPUs
 * without guaranteed row order. Use it from one thread at a time, independently of
 * the execution. The output slot must not contain a live reader. On failure it is cleared.
 *
 * See the batch reader functions for reading, discarding, or transferring the result.
 * sirius_execution_destroy() requests cancellation and waits for retirement.
 */
SIRIUS_EXPORT sirius_status sirius_prepared_plan_start(sirius_prepared_plan** prepared,
                                                       sirius_execution** out_execution,
                                                       sirius_batch_reader** out_reader,
                                                       sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Release a prepared plan and its references to the engine and plan. A NULL handle is
 * allowed. A released handle must not be reused. Releasing the engine's last owner shuts it
 * down as sirius_context_destroy() does, and an unrecoverable failure terminates the process.
 * @code{.c}
 * sirius_prepared_plan_destroy(prepared);
 * prepared = NULL;
 * @endcode
 */
SIRIUS_EXPORT void sirius_prepared_plan_destroy(sirius_prepared_plan* prepared) SIRIUS_C_NOEXCEPT;

#ifdef __cplusplus
}
#endif
