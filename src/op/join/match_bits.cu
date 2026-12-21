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

#include <cudf/null_mask.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/memory_resource>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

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
                     auto const index = static_cast<std::size_t>(row);
                     atomicOr(bits + match_word_of(index), match_bit_of(index));
                   });
}

rmm::device_uvector<cudf::size_type> unset_row_indices(cudf::device_span<match_word const> bits,
                                                       cudf::size_type rows,
                                                       ::cuda::stream_ref stream,
                                                       ::cuda::mr::device_resource_ref mr)
{
  // cudf::null_count counts the unset bits of a range.
  auto const unset = cudf::null_count(bits.data(), 0, rows, stream);
  rmm::device_uvector<cudf::size_type> indices(static_cast<std::size_t>(unset), stream, mr);
  if (unset > 0) {
    thrust::copy_if(rmm::exec_policy_nosync(stream),
                    thrust::counting_iterator<cudf::size_type>(0),
                    thrust::counting_iterator<cudf::size_type>(rows),
                    indices.begin(),
                    [words = bits.data()] __device__(cudf::size_type row) {
                      auto const index = static_cast<std::size_t>(row);
                      return (words[match_word_of(index)] & match_bit_of(index)) == 0;
                    });
  }
  return indices;
}

}  // namespace sirius::op::join
