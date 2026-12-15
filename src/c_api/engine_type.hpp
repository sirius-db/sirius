// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "helper/logical_type.hpp"
#include "sirius/exception.hpp"

#include <sirius-c/schema.h>

namespace sirius::c_api {

inline logical_type engine_type(sirius_data_type type)
{
  switch (type) {
    case SIRIUS_TYPE_BOOLEAN: return logical_type::make(type_id::BOOLEAN);
    case SIRIUS_TYPE_INT64: return logical_type::make(type_id::BIGINT);
    default: throw not_implemented_exception("Unsupported plan type id {}", type);
  }
}

}  // namespace sirius::c_api
