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

#include <cstdint>
#include <string_view>
#include <variant>

namespace sirius::nvrtc {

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
[[nodiscard]] kernel_scalar to_kernel_scalar(cudf::data_type device_type,
                                             sirius::value const& payload);

}  // namespace sirius::nvrtc
