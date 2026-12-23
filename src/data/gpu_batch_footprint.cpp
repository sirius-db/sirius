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

#include "data/gpu_batch_footprint.hpp"

#include "memory/size_arithmetic.hpp"
#include "sirius/exception.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace sirius::gpu_handoff {
namespace {

constexpr std::size_t kCudaAllocationAlignment = 256;

[[nodiscard]] std::size_t align_up_cuda(std::size_t bytes) noexcept
{
  if (bytes == 0) { return 0; }
  if (bytes > std::numeric_limits<std::size_t>::max() - (kCudaAllocationAlignment - 1)) {
    return std::numeric_limits<std::size_t>::max();
  }
  return (bytes + kCudaAllocationAlignment - 1) & ~(kCudaAllocationAlignment - 1);
}

// Given a set of device buffers where buffer i has known minimum logical size m_i (aligned up to
// align_up_cuda(m_i) with free slack p_i = align_up_cuda(m_i) - m_i), and total actual allocation
// size total_logical across all buffers, computes the tight worst-case upper bound on
// sum_i align_up_cuda(m_i + r_i) over all r_i >= 0 with sum_i r_i = total_logical - known_logical.
[[nodiscard]] std::size_t compute_conservative_aligned_bytes(std::size_t known_logical,
                                                             std::size_t aligned_known,
                                                             std::vector<std::size_t>& paddings,
                                                             std::size_t total_logical)
{
  auto const total_aligned = align_up_cuda(total_logical);
  if (total_logical <= known_logical) { return std::max(aligned_known, total_aligned); }

  std::size_t const remainder = total_logical - known_logical;
  if (paddings.empty()) {
    return std::max(memory::saturating_add(aligned_known, align_up_cuda(remainder)), total_aligned);
  }

  std::sort(paddings.begin(), paddings.end());
  std::size_t best_extra = 0;
  std::size_t sum_p      = 0;
  for (std::size_t i = 0; i < paddings.size(); ++i) {
    std::size_t const c = i + 1;
    sum_p               = memory::saturating_add(sum_p, paddings[i]);
    // All c spilling buffers need at least p_i + 1 bytes of remainder to cross into a new
    // alignment block.
    if (remainder < sum_p || remainder - sum_p < c) { break; }
    std::size_t const x      = remainder - sum_p;
    std::size_t const blocks = c + (x - c) / kCudaAllocationAlignment;
    std::size_t const extra  = memory::saturating_mul(blocks, kCudaAllocationAlignment);
    if (extra > best_extra) { best_extra = extra; }
  }
  return std::max(memory::saturating_add(aligned_known, best_extra), total_aligned);
}

struct column_buffer_accounting {
  std::size_t known_logical{0};
  std::size_t aligned_known{0};
  std::vector<std::size_t> paddings;
};

void record_column_buffer(column_buffer_accounting& acc, std::size_t min_bytes)
{
  auto const aligned = align_up_cuda(min_bytes);
  acc.known_logical  = memory::saturating_add(acc.known_logical, min_bytes);
  acc.aligned_known  = memory::saturating_add(acc.aligned_known, aligned);
  acc.paddings.push_back(aligned - min_bytes);
}

void accumulate_column_buffers(cudf::column_view const& col, column_buffer_accounting& acc)
{
  if (col.head<void>() != nullptr) {
    if (cudf::is_fixed_width(col.type())) {
      auto const elem_bytes = static_cast<std::size_t>(cudf::size_of(col.type()));
      auto const data_bytes = static_cast<std::size_t>(col.size()) * elem_bytes;
      record_column_buffer(acc, data_bytes);
    } else {
      record_column_buffer(acc, 0);
    }
  }
  if (col.null_mask() != nullptr) {
    auto const mask_bytes = cudf::bitmask_allocation_size_bytes(col.size());
    record_column_buffer(acc, mask_bytes);
  }
  // child(i) is noexcept but copies the child view, which can allocate for nested columns.
  for (auto it = col.child_begin(); it != col.child_end(); ++it) {
    accumulate_column_buffers(*it, acc);
  }
}

}  // namespace

namespace detail {
std::size_t estimate_resident_gpu_bytes_from_repr(cucascade::gpu_table_representation const& repr)
{
  auto const total_logical = repr.get_size_in_bytes();
  auto const view          = repr.get_table_view();
  column_buffer_accounting acc;
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    accumulate_column_buffers(view.column(i), acc);
  }
  return compute_conservative_aligned_bytes(
    acc.known_logical, acc.aligned_known, acc.paddings, total_logical);
}

}  // namespace detail

std::size_t estimate_resident_gpu_bytes(cucascade::read_only_data_batch const& ro)
{
  auto const* rep = ro.get_data();
  if (rep == nullptr || ro.get_current_tier() != cucascade::memory::Tier::GPU) {
    throw sirius::invalid_input_exception(
      "GPU handoff: estimate_resident_gpu_bytes requires a GPU table batch");
  }
  auto const* gpu_repr = dynamic_cast<cucascade::gpu_table_representation const*>(rep);
  if (gpu_repr == nullptr) {
    throw sirius::invalid_input_exception(
      "GPU handoff: batch does not hold a gpu_table_representation");
  }
  if (!gpu_repr->owns_table()) {
    throw sirius::invalid_input_exception(
      "GPU handoff: estimate_resident_gpu_bytes requires an owned GPU table");
  }
  return detail::estimate_resident_gpu_bytes_from_repr(*gpu_repr);
}

std::size_t estimate_resident_gpu_bytes(cucascade::data_batch const& batch)
{
  return estimate_resident_gpu_bytes(batch.to_read_only());
}

}  // namespace sirius::gpu_handoff
