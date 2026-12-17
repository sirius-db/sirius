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

#include "op/partition/partition_execution_mode.hpp"

#include "op/sirius_physical_partition.hpp"

namespace sirius::op {

std::string_view partition_execution_mode_to_string(partition_execution_mode mode) noexcept
{
  switch (mode) {
    case partition_execution_mode::REGULAR: return "REGULAR";
    case partition_execution_mode::COALESCE: return "COALESCE";
  }
  return "UNKNOWN";
}

partition_execution_mode select_partition_execution_mode(
  const partition_mode_selection_input& in) noexcept
{
  if (!in.coalesce_enabled) { return partition_execution_mode::REGULAR; }         // 1
  if (!in.followed_by_concat) { return partition_execution_mode::REGULAR; }       // 2
  if (in.any_following_concat_all) { return partition_execution_mode::REGULAR; }  // 3
  if (in.partition_type == PartitionType::NONE) {                                 // 4
    return partition_execution_mode::REGULAR;
  }
  if (in.num_partitions < 2) { return partition_execution_mode::REGULAR; }   // 5
  if (in.broadcast) { return partition_execution_mode::REGULAR; }            // 6
  if (!in.has_partition_keys) { return partition_execution_mode::REGULAR; }  // 7
  if (in.partition_type == PartitionType::HASH) {                            // 8
    return partition_execution_mode::COALESCE;
  }
  return partition_execution_mode::REGULAR;  // 9
}

}  // namespace sirius::op
