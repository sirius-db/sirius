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

#include <cudf/io/parquet.hpp>

#include <string>
#include <utility>
#include <vector>

namespace sirius::op::scan {

/// Whether a Parquet reader's @p Options name the string columns it returns as DICTIONARY32
/// (NVIDIA/cudf#24798, libcudf 27.02). Such a reader also transcodes a column its row filter does
/// not reference. An older reader returns every flat string column as a dictionary or none, and
/// only transcodes without a row filter.
template <typename Options>
concept names_dictionary_columns = requires(Options& options, std::vector<std::string> names) {
  options.set_dict32_encoded_columns(std::move(names));
};

inline constexpr bool parquet_reader_names_dictionary_columns =
  names_dictionary_columns<cudf::io::parquet_reader_options>;

/// Asks @p options for @p names as DICTIONARY32 columns; an older reader returns every flat string
/// column as one.
template <typename Options>
void request_dictionary_columns(Options& options, std::vector<std::string> names)
{
  if constexpr (names_dictionary_columns<Options>) {
    options.set_dict32_encoded_columns(std::move(names));
  } else {
    options.enable_output_dict_columns(true);
  }
}

}  // namespace sirius::op::scan
