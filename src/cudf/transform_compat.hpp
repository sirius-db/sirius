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

#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>

#include <cuda/memory_resource>

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

namespace sirius::cudf_compat {

/**
 * @brief Run a CUDA UDF exported as sirius_transform. Assign the output on every success,
 * including nulls. cuDF 27.02 uses compiled fragments and earlier releases take source.
 */
inline std::unique_ptr<cudf::column> transform(std::string const& source,
                                               cudf::null_aware nulls,
                                               std::span<cudf::transform_input const> inputs,
                                               cudf::transform_output const& output,
                                               std::optional<cudf::size_type> rows,
                                               ::cuda::stream_ref stream,
                                               ::cuda::mr::device_resource_ref mr)
{
  std::span const outputs{&output, 1};
#if __has_include(<cudf/udf_includes.hpp>)
  // cuDF 27.02 takes linked device modules. The fragment view borrows the compiled bytes.
  auto const compiled =
    cudf::compile_cuda_to_lto_ir(("#include <cudf/udf_includes.hpp>\n" + source).c_str());
  std::array const fragments{compiled.view()};
  auto result = cudf::transform(cudf::transform_udf{"sirius_transform", fragments, nulls},
                                inputs,
                                outputs,
                                {},
                                rows,
                                stream,
                                mr);
#else
  auto result = cudf::transform(source,
                                cudf::udf_source_type::CUDA,
                                nulls,
                                std::nullopt,
                                inputs,
                                outputs,
                                {},
                                rows,
                                stream,
                                mr);
#endif
  return std::move(result->release().front());
}

}  // namespace sirius::cudf_compat
