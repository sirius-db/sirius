// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Bind and inspect a physical plan through the C ABI. */
#pragma once

#include <sirius-c/context/context.h>
#include <sirius-c/plan/plan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sirius_bindings sirius_bindings;
typedef struct sirius_prepare_options sirius_prepare_options;
typedef struct sirius_prepared_plan sirius_prepared_plan;

/** Preparation-specific sirius_status values. */
enum {
  SIRIUS_UNSUPPORTED      = 8, /**< The context cannot support the requested plan. */
  SIRIUS_BINDING_MISMATCH = 9, /**< A plan resource could not be bound. */
  SIRIUS_SOURCE_MISMATCH  = 10 /**< A bound source could not be verified against the plan. */
};

/** When to verify a bound Parquet file against the declared schema. */
typedef uint32_t sirius_source_check;
enum {
  SIRIUS_SOURCE_CHECK_AT_OPEN               = 0, /**< Defer file verification to execution. */
  SIRIUS_SOURCE_CHECK_FIRST_FILE_AT_PREPARE = 1, /**< Check the first bound file of each scan. */
  SIRIUS_SOURCE_CHECK_ALL_FILES_AT_PREPARE  = 2  /**< Check all bound files of each scan. */
};

/** A logical worker hosted by this process. The index belongs to the named worker set. */
typedef struct sirius_worker_ref {
  const char* set; /**< NUL-terminated set name borrowed from the prepared plan. */
  uint32_t index;
} sirius_worker_ref;

/** Create an immutable local placement policy. The current plan vocabulary uses local#0.
 * out_bindings is required and cleared before work. Release a successful result with
 * sirius_bindings_destroy(). out_error follows the context diagnostic convention.
 */
SIRIUS_EXPORT sirius_status sirius_bindings_local(sirius_bindings** out_bindings,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;
SIRIUS_EXPORT void sirius_bindings_destroy(sirius_bindings* bindings) SIRIUS_C_NOEXCEPT;

/** Create immutable options with the specified source check.
 * out_options is required and cleared before work. Release a successful result with
 * sirius_prepare_options_destroy(). out_error follows the context diagnostic convention.
 */
SIRIUS_EXPORT sirius_status sirius_prepare_options_create(sirius_source_check source_check,
                                                          sirius_prepare_options** out_options,
                                                          sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
SIRIUS_EXPORT void sirius_prepare_options_destroy(sirius_prepare_options* options)
  SIRIUS_C_NOEXCEPT;

/** Bind a local Parquet scan or filter plan without opening files or admitting a query.
 * Equivalent to sirius_context_prepare_with() with SIRIUS_SOURCE_CHECK_AT_OPEN.
 */
SIRIUS_EXPORT sirius_status sirius_context_prepare(const sirius_context* context,
                                                   const sirius_plan* plan,
                                                   const sirius_bindings* bindings,
                                                   sirius_prepared_plan** out_prepared,
                                                   sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Bind a plan using explicit options.
 *
 * The context, plan, bindings and options must be live and are borrowed for the call.
 * out_prepared is required and cleared first. On success it owns a prepared plan that
 * retains the engine and original plan. out_error is optional and receives an owned
 * diagnostic on failure when available. Output slots must not contain unreleased handles.
 *
 * Preparation preserves plan topology and resolves relative paths against the working
 * directory. Early checks read only footer metadata in bound-file order. A required
 * field in the plan must be REQUIRED in the footer. The file is checked again when
 * opened for execution. Preparation does not build operators or register an execution.
 *
 * SIRIUS_UNSUPPORTED reports unsupported plan features or devices.
 * SIRIUS_BINDING_MISMATCH reports an unresolvable binding.
 * SIRIUS_SOURCE_MISMATCH reports an unreadable or incompatible selected file.
 */
SIRIUS_EXPORT sirius_status sirius_context_prepare_with(const sirius_context* context,
                                                        const sirius_plan* plan,
                                                        const sirius_bindings* bindings,
                                                        const sirius_prepare_options* options,
                                                        sirius_prepared_plan** out_prepared,
                                                        sirius_error** out_error) SIRIUS_C_NOEXCEPT;

/** Return an independently retained plan, or NULL for a NULL prepared handle.
 * Release with sirius_plan_release(). */
SIRIUS_EXPORT sirius_plan* sirius_prepared_plan_plan(const sirius_prepared_plan* prepared)
  SIRIUS_C_NOEXCEPT;

/** Borrow the array of logical workers until prepared is destroyed. out_count is optional.
 * For a NULL prepared handle, returns NULL and reports zero workers. */
SIRIUS_EXPORT const sirius_worker_ref* sirius_prepared_plan_local_workers(
  const sirius_prepared_plan* prepared, size_t* out_count) SIRIUS_C_NOEXCEPT;

/** Release a prepared handle and its references. NULL is allowed. Destruction must not
 * overlap use of the handle or its borrowed worker array. */
SIRIUS_EXPORT void sirius_prepared_plan_destroy(sirius_prepared_plan* prepared) SIRIUS_C_NOEXCEPT;

#ifdef __cplusplus
}
#endif
