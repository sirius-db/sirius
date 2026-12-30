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

#include "op/right_join_build_matches.hpp"

#include <cudf/join/join.hpp>
#include <cudf/utilities/bit.hpp>

#include <rmm/exec_policy.hpp>

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <stdexcept>

namespace sirius::op {

namespace {

struct count_pair {
  unsigned long long* counts;
  cudf::size_type num_rows;
  cudf::size_type const* probe_rows;
  cudf::size_type const* build_rows;
  cudf::bitmask_type const* counted_mask;
  cudf::size_type counted_offset;
  __device__ void operator()(std::size_t i) const
  {
    auto const build = build_rows[i];
    auto const probe = probe_rows[i];
    if (build < 0 || build >= num_rows || probe == cudf::JoinNoMatch) { return; }
    if (counted_mask != nullptr && !cudf::bit_is_set(counted_mask, probe + counted_offset)) {
      return;
    }
    atomicAdd(counts + build, 1ULL);
  }
};

struct add_count {
  unsigned long long* counts;
  std::int64_t const* addend;
  __device__ void operator()(std::size_t i) const
  {
    if (addend[i] != 0) { atomicAdd(counts + i, static_cast<unsigned long long>(addend[i])); }
  }
};

struct fill_zero {
  std::int64_t fill;
  __device__ std::int64_t operator()(std::int64_t count) const { return count == 0 ? fill : count; }
};

}  // namespace

void count_build_matches(rmm::device_uvector<std::int64_t>& counts,
                         cudf::device_span<cudf::size_type const> probe_rows,
                         cudf::device_span<cudf::size_type const> build_rows,
                         cudf::bitmask_type const* counted_mask,
                         cudf::size_type counted_offset,
                         ::cuda::stream_ref stream)
{
  static_assert(sizeof(std::int64_t) == sizeof(unsigned long long));
  thrust::for_each_n(rmm::exec_policy_nosync(stream),
                     thrust::counting_iterator<std::size_t>{0},
                     build_rows.size(),
                     count_pair{reinterpret_cast<unsigned long long*>(counts.data()),
                                static_cast<cudf::size_type>(counts.size()),
                                probe_rows.data(),
                                build_rows.data(),
                                counted_mask,
                                counted_offset});
}

void add_counts(rmm::device_uvector<std::int64_t>& counts,
                rmm::device_uvector<std::int64_t> const& addend,
                ::cuda::stream_ref stream)
{
  if (counts.size() != addend.size()) {
    throw std::logic_error("add_counts: the counts and the addend differ in length");
  }
  thrust::for_each_n(
    rmm::exec_policy_nosync(stream),
    thrust::counting_iterator<std::size_t>{0},
    counts.size(),
    add_count{reinterpret_cast<unsigned long long*>(counts.data()), addend.data()});
}

void fill_unmatched_counts(rmm::device_uvector<std::int64_t>& counts,
                           std::int64_t unmatched_fill,
                           ::cuda::stream_ref stream)
{
  if (unmatched_fill == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(stream),
                    counts.begin(),
                    counts.end(),
                    counts.begin(),
                    fill_zero{unmatched_fill});
}

}  // namespace sirius::op
