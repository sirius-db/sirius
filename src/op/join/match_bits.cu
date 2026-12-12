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

#include "op/join/match_bits.hpp"

#include <rmm/exec_policy.hpp>

#include <thrust/for_each.h>

#include <type_traits>

namespace sirius::op::join {

// atomicOr takes an unsigned int, and the words are read back as a cuDF bitmask.
static_assert(std::is_same_v<match_word, unsigned int>);
static_assert(std::is_same_v<match_word, cudf::bitmask_type>);

void mark_row_bits(cudf::device_span<match_word> bits,
                   cudf::device_span<cudf::size_type const> indices,
                   ::cuda::stream_ref stream)
{
  if (indices.empty()) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   indices.begin(),
                   indices.end(),
                   [bits = bits.data()] __device__(cudf::size_type row) {
                     auto const index = static_cast<unsigned int>(row);
                     atomicOr(bits + index / match_word_bits,
                              match_word{1} << (index % match_word_bits));
                   });
}

}  // namespace sirius::op::join
