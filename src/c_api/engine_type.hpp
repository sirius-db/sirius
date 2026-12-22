// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "helper/logical_type.hpp"
#include "sirius/exception.hpp"

#include <sirius-c/schema.h>

namespace sirius::c_api {

struct plan_type_mapping {
  type_id engine_id;
  const char* arrow_format;
};

inline plan_type_mapping plan_type(sirius_data_type type)
{
  switch (type) {
    case SIRIUS_TYPE_STRING: return {type_id::VARCHAR, "u"};
    case SIRIUS_TYPE_DATE32: return {type_id::DATE, "tdD"};
    case SIRIUS_TYPE_BOOLEAN: return {type_id::BOOLEAN, "b"};
    case SIRIUS_TYPE_INT64: return {type_id::BIGINT, "l"};
    case SIRIUS_TYPE_INT32: return {type_id::INTEGER, "i"};
    case SIRIUS_TYPE_FLOAT32: return {type_id::FLOAT, "f"};
    case SIRIUS_TYPE_FLOAT64: return {type_id::DOUBLE, "g"};
    default: throw not_implemented_exception("Unsupported plan type id {}", type);
  }
}

inline logical_type engine_type(sirius_data_type type)
{
  return logical_type::make(plan_type(type).engine_id);
}

inline const char* arrow_format(sirius_data_type type)
{
  const auto* format = plan_type(type).arrow_format;
  if (!format) throw not_implemented_exception("Unsupported Arrow output type id {}", type);
  return format;
}

}  // namespace sirius::c_api
