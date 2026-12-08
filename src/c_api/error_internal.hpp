// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sirius-c/error.h>

#include <new>
#include <string_view>

namespace sirius::c_api {
sirius_status fail(sirius_status status, std::string_view message, sirius_error** error) noexcept;

// Diagnostics are optional: their allocation must never replace the original status.
template <typename F>
sirius_status with_diagnostic(sirius_status status, sirius_error** error, F&& make) noexcept
{
  if (error) {
    try {
      *error = make();
    } catch (...) {
      *error = nullptr;
    }
  }
  return status;
}

template <typename F>
sirius_status invoke(sirius_error** error,
                     F&& operation,
                     sirius_status exception_status = SIRIUS_INTERNAL_ERROR) noexcept
{
  if (error) { *error = nullptr; }
  try {
    return operation();
  } catch (const std::bad_alloc& e) {
    return fail(SIRIUS_ALLOCATION_FAILURE, e.what(), error);
  } catch (const std::exception& e) {
    return fail(exception_status, e.what(), error);
  } catch (...) {
    return fail(exception_status, "Unknown Sirius failure", error);
  }
}

// invoke() for units whose diagnostics must not carry a caller's values: an exception's text
// never reaches the diagnostic.
template <typename F>
sirius_status invoke_redacted(sirius_error** error, F&& operation) noexcept
{
  if (error) { *error = nullptr; }
  try {
    return operation();
  } catch (const std::bad_alloc&) {
    return fail(SIRIUS_ALLOCATION_FAILURE, "Allocation failed", error);
  } catch (...) {
    return fail(SIRIUS_INTERNAL_ERROR, "Unexpected failure", error);
  }
}
}  // namespace sirius::c_api
