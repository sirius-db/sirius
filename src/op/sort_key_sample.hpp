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

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/stream>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace cucascade::memory {
class memory_space;
}  // namespace cucascade::memory

namespace sirius::op {

/**
 * @brief Evenly spaced key rows of the sorted batches of one sort, kept in host memory.
 *
 * Every batch gives the rows at one common stride. The stride is a power of two. It doubles until
 * at most max_key_rows() rows and max_key_bytes() bytes are kept, and the rows taken at a smaller
 * stride are then thinned to it. The rows kept at a stride are among those kept at every smaller
 * stride, so the kept rows depend only on the batches, not on the order they are added in.
 *
 * A batch with rows keeps at least one, however large the stride, so an input never ends up
 * with no key rows. The caps give way to that: more batches than max_key_rows(), or keys wider
 * than their share of max_key_bytes(), keep one row a batch.
 *
 * The kept rows of a batch stand for all its rows, so a kept row stands for about the stride in
 * input rows, and for fewer in a batch shorter than the stride: device_keys::input_rows.
 *
 * Thread safe.
 */
class sort_key_sample {
 public:
  static constexpr std::size_t default_max_key_rows = 1048576;
  //! Reached by wide keys only. The boundary task holds the kept rows on its GPU twice, copied
  //! and merged.
  static constexpr std::size_t default_max_key_bytes = std::size_t{256} << 20;

  //! @throws std::invalid_argument if @p max_key_rows or @p max_key_bytes is zero.
  explicit sort_key_sample(std::size_t max_key_rows  = default_max_key_rows,
                           std::size_t max_key_bytes = default_max_key_bytes);

  //! Position of the first row kept at @p stride, which must be a power of two, from a batch
  //! that reaches it.
  [[nodiscard]] static constexpr std::size_t first_row(std::size_t stride) noexcept
  {
    // Bits 0101...: below 2/3 of the stride, and first_row(2s) is first_row(s) or s more.
    return std::size_t{0x5555555555555555ULL} & (stride - 1);
  }

  //! Position of the first row kept at @p stride from a batch of @p rows rows. A batch that
  //! does not reach first_row(stride) keeps one row: the first row of the largest stride it does
  //! reach, which is among the rows it keeps at every smaller stride.
  [[nodiscard]] static constexpr std::size_t first_kept_row(std::size_t rows,
                                                            std::size_t stride) noexcept
  {
    auto first = first_row(stride);
    while (first >= rows && stride > 1) {
      stride /= 2;
      first = first_row(stride);
    }
    return first;
  }

  //! Rows kept at @p stride from a batch of @p rows rows: at least one if the batch has rows.
  [[nodiscard]] static constexpr std::size_t key_row_count(std::size_t rows,
                                                           std::size_t stride) noexcept
  {
    if (rows == 0) { return 0; }
    auto const first = first_row(stride);
    return rows > first ? 1 + (rows - first - 1) / stride : 1;
  }

  //! Input the kept rows were taken from.
  struct totals {
    std::size_t batches = 0;
    std::size_t rows    = 0;
    std::size_t bytes   = 0;
  };

  /**
   * @brief Keep the key rows of one sorted batch.
   *
   * Adding a batch id again replaces its earlier rows, so a retried task counts once. Rows that
   * alone are over max_key_bytes() are thinned on the GPU, before they are copied to the host:
   * the size of the key columns gives the stride they are first taken at.
   *
   * @param batch_id Names the batch.
   * @param sorted_keys Key columns of the sorted batch, on @p space's GPU.
   * @param batch_bytes Size of the whole batch.
   * @param space Memory space of the batch. When the stride doubles, the rows of earlier batches
   * are thinned in host memory, or on this GPU for keys that are neither fixed-width nor strings.
   * @param stream Stream of the calling task. Synchronized before this returns.
   */
  void add(std::uint64_t batch_id,
           cudf::table_view sorted_keys,
           std::size_t batch_bytes,
           cucascade::memory::memory_space& space,
           ::cuda::stream_ref stream);

  [[nodiscard]] totals seen() const;
  [[nodiscard]] std::size_t stride() const;
  [[nodiscard]] std::size_t max_key_rows() const noexcept { return _max_key_rows; }
  [[nodiscard]] std::size_t max_key_bytes() const noexcept { return _max_key_bytes; }

  //! Key rows held in host memory. While no add() is running: at most max_key_rows(), or one a
  //! batch if that is more.
  [[nodiscard]] std::size_t host_key_rows() const;
  //! Their bytes. While no add() is running: at most max_key_bytes(), or those of one row a batch
  //! if that is more.
  [[nodiscard]] std::size_t host_key_bytes() const;

  //! How often a batch's key rows were thinned in host memory, with no GPU work. Fixed-width and
  //! string keys are; the rows of other keys go to the GPU and back.
  [[nodiscard]] std::size_t pieces_thinned_on_host() const;

  //! Later add() calls keep nothing.
  void close() noexcept { _closed.store(true, std::memory_order_release); }

  //! Drop the kept rows.
  void clear();

 private:
  struct piece;

 public:
  //! The kept rows as sorted tables on one GPU, all at one stride.
  struct device_keys {
    //! One table per batch that has key rows.
    std::vector<cudf::table_view> tables;
    //! Rows of the batch each table was taken from: what its key rows stand for together.
    std::vector<std::size_t> input_rows;
    std::size_t stride   = 1;
    std::size_t key_rows = 0;
    totals input;

    //! What @ref tables point into.
    std::vector<std::shared_ptr<piece const>> pieces;
    std::vector<std::unique_ptr<rmm::device_buffer>> buffers;
    std::vector<std::unique_ptr<cudf::table>> thinned;
    //! Metadata of the tables whose rows were thinned in host memory first.
    std::vector<std::unique_ptr<std::vector<std::uint8_t>>> metadata;
  };

  //! The kept rows, copied to @p space's GPU.
  [[nodiscard]] device_keys on_device(cucascade::memory::memory_space& space,
                                      ::cuda::stream_ref stream) const;

 private:
  //! Rows kept at @p stride from every batch except @p skip_batch_id. Caller holds _mutex.
  [[nodiscard]] std::size_t kept_at(std::size_t stride, std::uint64_t const* skip_batch_id) const;

  //! Put @p with in @p slot of _pieces and keep the running totals. Caller holds _mutex.
  void replace(std::shared_ptr<piece const>& slot, std::shared_ptr<piece const> with);

  //! Change the common stride and count the rows kept at it. Caller holds _mutex.
  void set_stride(std::size_t stride);

  //! Thin the held rows until they fit both caps, or are one a batch: the rows taken at a
  //! smaller stride than the current one, then all of them at a doubled stride while their bytes
  //! do not fit. One caller thins at a time; the others return and leave the rows they added to
  //! it.
  void thin_held_rows(cucascade::memory::memory_space& space, ::cuda::stream_ref stream);

  std::size_t _max_key_rows;
  std::size_t _max_key_bytes;
  mutable std::mutex _mutex;
  std::unordered_map<std::uint64_t, std::shared_ptr<piece const>> _pieces;
  totals _seen;
  std::size_t _stride = 1;      //!< Never below the stride of a piece. Guarded by _mutex.
  bool _thinning      = false;  //!< A caller is in thin_held_rows(). Guarded by _mutex.
  //! Running totals over _pieces, so that add() does not walk them. Guarded by _mutex.
  std::size_t _held_rows         = 0;  //!< Key rows held.
  std::size_t _held_bytes        = 0;  //!< Their bytes.
  std::size_t _rows_at_stride    = 0;  //!< Key rows once every piece is at _stride.
  std::size_t _batches_with_rows = 0;  //!< The least key rows that can be kept: one a batch.
  std::size_t _thinned_on_host   = 0;  //!< Guarded by _mutex.
  std::atomic<bool> _closed{false};
};

}  // namespace sirius::op
