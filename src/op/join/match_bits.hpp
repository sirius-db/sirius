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

#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <cucascade/memory/memory_space.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace sirius::op::join {

/// One bit per row of a batch, in the word layout of a cuDF bitmask.
using match_word = std::uint32_t;

/// Bits of one `match_word`.
inline constexpr std::size_t match_word_bits = 8 * sizeof(match_word);

/// Words that hold one bit for each of @p rows rows.
[[nodiscard]] constexpr std::size_t match_words(std::size_t rows) noexcept
{
  return (rows + match_word_bits - 1) / match_word_bits;
}

/// Index of the word that holds the bit of row @p row.
[[nodiscard]] constexpr std::size_t match_word_of(std::size_t row) noexcept
{
  return row / match_word_bits;
}

/// The bit of row @p row within its word.
[[nodiscard]] constexpr match_word match_bit_of(std::size_t row) noexcept
{
  return match_word{1} << (row % match_word_bits);
}

/**
 * @brief Which rows of one batch a batch of the other join side matched, as bits on the GPU
 *
 * The pair tasks of a batch (see match_tracker) set its bits while they run, at the same time and
 * each on its own stream, so they use an atomic OR. The first of them allocates the words. They
 * outlive every one of those tasks, and the batch's last-step task frees them.
 */
struct match_bits {
  /// Held while `words` is made.
  std::mutex mutex;
  /// Bit `i` is set once row `i` matched; bits at and after `rows` stay zero. Null until the
  /// first pair task of the batch has made it.
  std::unique_ptr<rmm::device_uvector<match_word>> words;
  /// Rows of the batch.
  std::size_t rows = 0;
  /// The GPU space `words` was allocated in.
  cucascade::memory::memory_space* space = nullptr;
  /// A RIGHT join that counts its build matches keeps these instead of `words`: per build row, the
  /// probe rows that matched it. Each pair task counts into an array of its own and adds it here
  /// after its last allocation, so a retried pair is counted once.
  std::unique_ptr<rmm::device_uvector<std::int64_t>> counts;
};

/**
 * @brief Sets bit `i` of @p bits for every row index `i` in @p indices, in place
 *
 * Uses an atomic OR, so calls on other streams may set bits of the same words at the same time.
 * Only ever sets bits, so a call that repeats changes nothing.
 *
 * @param bits One bit per row of a batch.
 * @param indices Row indices, each below the number of rows @p bits covers; a row may repeat.
 * @param stream CUDA stream the kernel runs on.
 */
void mark_row_bits(cudf::device_span<match_word> bits,
                   cudf::device_span<cudf::size_type const> indices,
                   ::cuda::stream_ref stream);

/**
 * @brief The indices of the rows whose bit in @p bits is unset, in ascending order
 *
 * Reads the bits, so no task may be setting them: a batch's last step calls it once every pair
 * task of the batch has returned.
 *
 * @param bits One bit per row of a batch.
 * @param rows Rows the bits cover.
 * @param stream CUDA stream the kernels run on.
 * @param mr Resource the indices are allocated from.
 * @return The row indices, usable as a gather map into the batch.
 */
[[nodiscard]] rmm::device_uvector<cudf::size_type> unset_row_indices(
  cudf::device_span<match_word const> bits,
  cudf::size_type rows,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

/**
 * @brief The indices of the rows whose bit in @p bits is set, in ascending order
 *
 * The counterpart of unset_row_indices, with the same rule: no task may be setting the bits.
 */
[[nodiscard]] rmm::device_uvector<cudf::size_type> set_row_indices(
  cudf::device_span<match_word const> bits,
  cudf::size_type rows,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

}  // namespace sirius::op::join
