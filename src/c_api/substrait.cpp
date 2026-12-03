// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/error_internal.hpp"

#include <sirius-c/plan/plan.h>

#include <string_view>

extern "C" {
// Passing the diagnostic factory avoids a new Rust-to-native archive dependency.
using report_error = sirius_status (*)(sirius_status, const uint8_t*, size_t, sirius_error**);

__attribute__((visibility("hidden"))) sirius_status sirius_substrait_plan_from_bytes(
  const uint8_t*, size_t, sirius_plan**, sirius_error**, report_error) noexcept;

static sirius_status report(sirius_status status,
                            const uint8_t* message,
                            size_t size,
                            sirius_error** error) noexcept
{
  return sirius::c_api::fail(
    status, std::string_view(reinterpret_cast<const char*>(message), size), error);
}
}

sirius_status sirius_plan_from_substrait(const uint8_t* data,
                                         size_t size,
                                         sirius_plan** out,
                                         sirius_error** error) noexcept
{
  if (out) { *out = nullptr; }
  return sirius::c_api::invoke(error, [&] {
    if (!out || (!data && size)) {
      return sirius::c_api::fail(SIRIUS_INVALID_ARGUMENT, "Required pointer is NULL", error);
    }
    return sirius_substrait_plan_from_bytes(data, size, out, error, report);
  });
}
