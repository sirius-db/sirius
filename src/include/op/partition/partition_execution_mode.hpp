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

#pragma once

#include <cstdint>
#include <string_view>

namespace sirius::op {

enum class PartitionType;  // opaque decl; defined (underlying int) in
                           // op/sirius_physical_partition.hpp

/// How a sirius_physical_partition executes. Frozen once per operator at partition-layout
/// resolution, before any input claim or execution reservation; never changes afterwards.
enum class partition_execution_mode : uint8_t {
  REGULAR,   ///< today's path: one input batch per task
  COALESCE,  ///< hash routing: claim a bounded group; hash_partition_coalesce; n outputs
};

[[nodiscard]] std::string_view partition_execution_mode_to_string(
  partition_execution_mode mode) noexcept;  // "REGULAR" | "COALESCE"

/// All fields hold FINAL post-resolution values.
struct partition_mode_selection_input {
  bool coalesce_enabled;          ///< ctor-captured operator_params::enable_partition_coalesce
  bool followed_by_concat;        ///< >= 1 next_port_after_sink, and every one is a CONCAT
  bool any_following_concat_all;  ///< any following CONCAT reports is_concat_all() == true
  PartitionType partition_type;   ///< NONE for NLJ
  bool has_partition_keys;        ///< !_partition_keys.empty()
  int num_partitions;             ///< resolved partition count
  bool broadcast;                 ///< resolved broadcast flag
};

/// Pure; first matching rule wins:
///  1. !coalesce_enabled         → REGULAR
///  2. !followed_by_concat       → REGULAR
///  3. any_following_concat_all  → REGULAR
///  4. partition_type == NONE    → REGULAR
///  5. num_partitions < 2        → REGULAR
///  6. broadcast                 → REGULAR (broadcast build / local probe passthrough)
///  7. !has_partition_keys       → REGULAR
///  8. partition_type == HASH    → COALESCE
///  9. otherwise                 → REGULAR
/// Never depends on SQL join type or strategy name.
[[nodiscard]] partition_execution_mode select_partition_execution_mode(
  const partition_mode_selection_input& in) noexcept;

}  // namespace sirius::op
