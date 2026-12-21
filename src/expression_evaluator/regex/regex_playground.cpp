/*
 * Copyright 2025, Sirius Contributors.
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

#include "expression_evaluator/regex/regex_playground.hpp"

#include <cudf/transform_compat.hpp>

#include <cuda/memory_resource>

namespace sirius {
namespace regex {

std::unique_ptr<cudf::column> regex_playground::jit_transform_clickbench_q28_regex(
  const cudf::column_view& input, ::cuda::stream_ref stream, ::cuda::mr::device_resource_ref mr)
{
  auto udf = R"***(
extern "C" __device__ cudf::errc sirius_transform(cuda::std::optional<cudf::string_view>* out, cuda::std::optional<cudf::string_view> const url_opt) {
    if (!url_opt.has_value()) {
        *out = cuda::std::nullopt;
        return cudf::errc::SUCCESS;
    }
    cudf::string_view url = url_opt.value();

    // For "http"
    if (!(url.length() >= 4 && url[0] == 'h' && url[1] == 't' && url[2] == 't' && url[3] == 'p')) {
        *out = url;
        return cudf::errc::SUCCESS;
    }
    cudf::string_view next = url.substr(4, url.length() - 4);

    // For "s?"
    if (!next.empty() && next[0] == 's') {
        next = next.substr(1, next.length() - 1);
    }

    // For "://"
    if (!(next.length() >= 3 && next[0] == ':' && next[1] == '/' && next[2] == '/')) {
        *out = url;
        return cudf::errc::SUCCESS;
    }
    next = next.substr(3, next.length() - 3);

    // For "(?:www\.)?"
    // Only consume the optional prefix when the required ([^/]+) group will remain non-empty.
    // Otherwise the generic regex engine backtracks and captures "www." as the host.
    if (next.length() > 4 && next[0] == 'w' && next[1] == 'w' && next[2] == 'w' && next[3] == '.' && next[4] != '/') {
        next = next.substr(4, next.length() - 4);
    }

    // For "([^/]+)/"
    if (next.empty() || next[0] == '/') {
        *out = url;
        return cudf::errc::SUCCESS;
    }
    auto pos = next.find('/');
    if (pos == cudf::string_view::npos) {
        *out = url;
        return cudf::errc::SUCCESS;
    }
    *out = next.substr(0, pos);

    // For "/.*$": RE2's . excludes newlines and its $ only matches at the end of the text,
    // so any newline after the host, trailing or not, means the pattern does not match.
    next = next.substr(pos + 1, next.length() - pos - 1);
    if (next.find('\n') != cudf::string_view::npos) {
        *out = url;
        return cudf::errc::SUCCESS;
    }
    return cudf::errc::SUCCESS;
}
)***";

  cudf::transform_input ti = input;
  cudf::transform_output const output{cudf::data_type{cudf::type_id::STRING},
                                      cudf::output_nullability::PRESERVE};
  return cudf_compat::transform(
    udf, cudf::null_aware::YES, std::span(&ti, 1), output, std::nullopt, stream, mr);
}

}  // namespace regex
}  // namespace sirius
