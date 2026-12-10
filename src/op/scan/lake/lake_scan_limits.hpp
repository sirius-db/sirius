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

#include <cstddef>
#include <cstdint>

namespace sirius::op::scan::lake {

struct lake_limits {
  // Structural bounds of grammar version 1. They are fixed for the version; the builder refuses
  // a value beyond one as invalid before it copies or retains it.
  static constexpr std::size_t max_location_bytes      = 8'192;
  static constexpr std::size_t max_name_bytes          = 1'024;  // column name, selector, version
  static constexpr std::size_t max_label_bytes         = 256;
  static constexpr std::size_t max_columns             = 65'535;
  static constexpr std::size_t max_files               = std::size_t{1} << 24;
  static constexpr std::size_t max_delete_files        = std::size_t{1} << 24;
  static constexpr std::size_t max_ranges_per_file     = 65'536;
  static constexpr std::size_t max_references_per_file = 65'536;

  // Capability limits. The defaults are provisional; validation refuses a request or a
  // statement beyond one as unsupported.
  std::uint64_t request_files          = 100'000;
  std::uint64_t request_delete_files   = 100'000;
  std::uint64_t request_ranges         = 1'000'000;
  std::uint64_t request_associations   = 1'000'000;
  std::uint64_t request_columns        = 4'096;
  std::uint64_t statement_files        = 400'000;
  std::uint64_t statement_delete_files = 400'000;
  std::uint64_t statement_ranges       = 4'000'000;
  std::uint64_t statement_associations = 4'000'000;
  std::uint64_t statement_columns      = 16'384;
  std::uint64_t statement_bytes        = std::uint64_t{512} << 20;
};

/// What this build reads. Engine code sets these; a host cannot.
struct lake_capabilities {
  bool iceberg                 = false;
  bool position_deletes        = false;
  bool ranged_position_deletes = false;  // also needs position_deletes
};

}  // namespace sirius::op::scan::lake
