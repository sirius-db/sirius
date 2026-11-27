/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cudf/utilities/type_dispatcher.hpp>

#include <expression_evaluator/nvrtc/kernel_scalar.hpp>
#include <sirius/exception.hpp>

#include <string>

namespace sirius::nvrtc {

kernel_scalar to_kernel_scalar(cudf::data_type device_type, sirius::value const& payload)
{
  switch (device_type.id()) {
    case cudf::type_id::INT8: return std::get<std::int8_t>(payload);
    case cudf::type_id::INT16: return std::get<std::int16_t>(payload);
    case cudf::type_id::INT32: return std::get<std::int32_t>(payload);
    case cudf::type_id::INT64: return std::get<std::int64_t>(payload);
    case cudf::type_id::UINT8: return std::get<std::uint8_t>(payload);
    case cudf::type_id::UINT16: return std::get<std::uint16_t>(payload);
    case cudf::type_id::UINT32: return std::get<std::uint32_t>(payload);
    case cudf::type_id::UINT64: return std::get<std::uint64_t>(payload);
    case cudf::type_id::FLOAT32: return std::get<float>(payload);
    case cudf::type_id::FLOAT64: return std::get<double>(payload);
    case cudf::type_id::BOOL8: return std::get<bool>(payload);
    case cudf::type_id::TIMESTAMP_DAYS: return std::get<sirius::date_value>(payload).days;
    case cudf::type_id::TIMESTAMP_SECONDS:
      return std::get<sirius::timestamp_sec_value>(payload).value;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return std::get<sirius::timestamp_ms_value>(payload).value;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return std::get<sirius::timestamp_us_value>(payload).value;
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return std::get<sirius::timestamp_ns_value>(payload).value;
    case cudf::type_id::DECIMAL32: return std::get<sirius::decimal32>(payload).value;
    case cudf::type_id::DECIMAL64: return std::get<sirius::decimal64>(payload).value;
    case cudf::type_id::DECIMAL128: return std::get<sirius::decimal128>(payload).value;
    case cudf::type_id::STRING: return std::string_view{std::get<std::string>(payload)};
    default:
      throw not_implemented_exception("[nvrtc] Unsupported constant parameter type: {}",
                                      cudf::type_to_name(device_type));
  }
}

}  // namespace sirius::nvrtc
