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

#include <cstdint>
#include <string_view>

namespace sirius::nvrtc {

/**
 * @brief Returns the NVRTC device runtime: the CUDA source every generated kernel is compiled
 *        behind (`device_runtime/device_runtime.cuh` and its fragments, embedded at build time).
 */
[[nodiscard]] std::string_view nvrtc_device_runtime_source() noexcept;

/**
 * @brief The device runtime fragments under `device_runtime/optional/`, which only the kernels that
 * use them are compiled behind.
 *
 * Every line of the device runtime costs every kernel compile time, used or not. Code that few
 * kernels need therefore lives in an optional fragment: `translation_context` records the fragments
 * the statements it emits call into, and the `ProjectSink` and `FilterSink` paste those between the
 * device runtime and the kernel. Each enumerator is named like its file.
 */
enum class optional_fragment : std::uint8_t {
  /** @brief The FLOAT or DOUBLE nearest to a DECIMAL that one division cannot convert. */
  decimal_to_float,
  /** @brief The AND of a Filter Set once one of its filters can carry Overflow Poison. */
  filter_set,
  /** @brief FLOAT and DOUBLE casts to DECIMAL and to HUGEINT. */
  float_rounding,
};

/** @brief Returns the CUDA source of @p fragment, embedded at build time. */
[[nodiscard]] std::string_view nvrtc_optional_fragment_source(optional_fragment fragment) noexcept;

}  // namespace sirius::nvrtc
