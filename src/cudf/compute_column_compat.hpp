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

#include "sirius/exception.hpp"

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/transform.hpp>

#include <cuda/memory_resource>

#include <future>
#include <memory>
#include <utility>

namespace sirius::cudf_compat {

/**
 * @brief Returns `evaluate()`, naming a cached cuDF JIT compilation failure.
 *
 * cuDF's JIT cache keeps the entry of a kernel whose compilation threw, and every later caller of
 * that kernel in the process receives std::future_error (broken_promise) instead of the compiler
 * error. Recompiling cannot succeed, so rethrow it as an internal_exception that names the failure.
 */
template <typename Evaluate>
decltype(auto) name_cached_jit_failure(Evaluate&& evaluate)
{
  try {
    return std::forward<Evaluate>(evaluate)();
  } catch (std::future_error const& e) {
    if (e.code() != std::future_errc::broken_promise) { throw; }
    throw sirius::internal_exception(
      "[compute_column_jit] cuDF JIT compilation of the expression failed earlier in this process "
      "and cuDF reports the cached failure as '{}'; set LIBCUDF_JIT_VERBOSE=1 for the compiler log",
      e.what());
  }
}

/** @brief Evaluates `expression` with cuDF's JIT backend; see name_cached_jit_failure. */
template <typename Expression>
std::unique_ptr<cudf::column> compute_column_jit(cudf::table_view const& input,
                                                 Expression const& expression,
                                                 ::cuda::stream_ref stream,
                                                 ::cuda::mr::device_resource_ref mr)
{
  return name_cached_jit_failure(
    [&] { return cudf::compute_column_jit(input, expression, {}, stream, mr); });
}

}  // namespace sirius::cudf_compat
