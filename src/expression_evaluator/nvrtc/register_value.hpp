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

#pragma once

#include <cudf/types.hpp>

#include <expression/value.hpp>
#include <helper/logical_type.hpp>
#include <sirius/exception.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <variant>

namespace sirius::nvrtc {

/**
 * @brief Returns whether a cuDF data type is a fixed-width type representable in GPU registers.
 */
[[nodiscard]] inline bool is_supported_fixed_width(cudf::data_type type) noexcept
{
  switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT8:
    case cudf::type_id::UINT16:
    case cudf::type_id::UINT32:
    case cudf::type_id::UINT64:
    case cudf::type_id::FLOAT32:
    case cudf::type_id::FLOAT64:
    case cudf::type_id::BOOL8:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::DECIMAL32:
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::DECIMAL128: return true;
    default: return false;
  }
}

/**
 * @brief Returns whether a cuDF data type can be held as a Register Value in GPU registers
 *        (fixed-width types plus non-owning @c str_view slices for STRING).
 *
 * @param type The cuDF data type to check.
 * @return True if the type can be held as a @c register_value, false otherwise.
 */
[[nodiscard]] inline bool is_supported_register_type(cudf::data_type type) noexcept
{
  return is_supported_fixed_width(type) || type.id() == cudf::type_id::STRING;
}

/**
 * @brief Returns whether @p type is an integer or floating-point type (not BOOL8, DECIMAL, or
 *        temporal).
 */
[[nodiscard]] inline bool is_integer_or_float(cudf::data_type type) noexcept
{
  switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT8:
    case cudf::type_id::UINT16:
    case cudf::type_id::UINT32:
    case cudf::type_id::UINT64:
    case cudf::type_id::FLOAT32:
    case cudf::type_id::FLOAT64: return true;
    default: return false;
  }
}

/**
 * @brief Returns whether a reference carries no declared SQL type, so its column's physical type
 *        is its type.
 */
[[nodiscard]] inline bool is_untyped_reference_type(sirius::logical_type const& type) noexcept
{
  return type.id() == sirius::type_id::INVALID || type.id() == sirius::type_id::SQLNULL;
}

/**
 * @brief Returns the CUDA C++ storage type name for a register-supported cuDF data type.
 *
 * @param type The cuDF data type to convert.
 * @return The CUDA C++ storage type name for the type.
 * @throws @c not_implemented_exception if the type is not supported.
 */
[[nodiscard]] inline std::string cuda_type_name(cudf::data_type type)
{
  switch (type.id()) {
    case cudf::type_id::INT8: return "int8_t";
    case cudf::type_id::INT16: return "int16_t";
    case cudf::type_id::INT32: return "int32_t";
    case cudf::type_id::INT64: return "int64_t";
    case cudf::type_id::UINT8: return "uint8_t";
    case cudf::type_id::UINT16: return "uint16_t";
    case cudf::type_id::UINT32: return "uint32_t";
    case cudf::type_id::UINT64: return "uint64_t";
    case cudf::type_id::FLOAT32: return "float";
    case cudf::type_id::FLOAT64: return "double";
    case cudf::type_id::BOOL8: return "bool";
    case cudf::type_id::TIMESTAMP_DAYS: return "int32_t";
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS: return "int64_t";
    case cudf::type_id::DECIMAL32: return "int32_t";
    case cudf::type_id::DECIMAL64: return "int64_t";
    case cudf::type_id::DECIMAL128: return "__int128_t";
    case cudf::type_id::STRING: return "str_view";
    default:
      throw not_implemented_exception("[nvrtc] Unsupported cuDF type for CUDA codegen: {}",
                                      cudf::type_to_name(type));
  }
}

/**
 * @brief The payload a kernel holds for a non-NULL constant: the C++ type that `cuda_type_name`
 *        names for the constant's cuDF type, or the bytes of a string.
 */
using kernel_scalar = std::variant<bool,
                                   std::int8_t,
                                   std::int16_t,
                                   std::int32_t,
                                   std::int64_t,
                                   std::uint8_t,
                                   std::uint16_t,
                                   std::uint32_t,
                                   std::uint64_t,
                                   float,
                                   double,
                                   __int128_t,
                                   std::string_view>;

/**
 * @brief Returns the payload a kernel holds for the non-NULL constant @p payload of cuDF type
 *        @p device_type.
 *
 * `kernel_arguments` stores the result as the constant's `c_N_val` argument and
 * `encode_constant_list` as an element of a Constant List, so both read a constant the same way.
 * A string result borrows @p payload.
 *
 * @throws not_implemented_exception if @p device_type is not a Register Value type
 * @throws std::bad_variant_access if @p payload is not a value of @p device_type
 */
[[nodiscard]] inline kernel_scalar to_kernel_scalar(cudf::data_type device_type,
                                                    sirius::value const& payload)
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

/**
 * @brief Compile-time descriptor of a per-row @c register_value in generated CUDA device code.
 *
 * Each @c register_value corresponds to a local @c reg_val<T> variable holding (val, valid,
 * overflow) in thread-private registers for the current row, together with static guarantees used
 * to elide redundant null masks or overflow checks at the Sink Consumer.
 */
struct register_value {
  std::string var_name;         ///< Identifier of the local @c reg_val<T> variable in CUDA code.
  cudf::data_type device_type;  ///< Physical cuDF type of the register payload.
  bool is_statically_non_null{false};  ///< True if `valid` is guaranteed true for all rows in
                                       ///< batch.
  bool can_overflow{false};            ///< True if `overflow` may become true on any valid row.
};

}  // namespace sirius::nvrtc
