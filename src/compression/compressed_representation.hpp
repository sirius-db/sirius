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

#include "compressed_scan.hpp"
#include "compression/simpatico_compressed_representation.hpp"
#include "cuda/device_copy_batch.hpp"

#include <rmm/device_buffer.hpp>

#include <cuda/stream>

#include <cucascade/data/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace simpatico {
class compressed_table;
}  // namespace simpatico

namespace sirius {

struct compressed_device_blob;  // defined in device_compressed_blob.hpp

/// A Simpatico-compressed chunk resident in pinned host memory.
///
/// The (small) structural header is a flat byte vector; the (large) payload —
/// every compressed leaf buffer, concatenated — lives in a cuCascade pinned
/// multi-block allocation drawn from the host tier's fixed_size_host_memory_resource
/// (the same pool the uncompressed pin path uses, so both share one tracked host
/// budget). Reconstruction re-parses the header (a compact binary node array —
/// cheap) and copies the payload straight back to the GPU.
///
/// Shared (via shared_ptr) among all representations that alias the same chunk
/// (e.g. after select_columns() or clone()); the pinned blocks are returned to
/// the pool when the last owner drops.
struct pinned_compressed_blob {
  std::vector<std::uint8_t> header;
  cucascade::memory::fixed_size_host_memory_resource::fixed_multiple_blocks_allocation payload;
  std::uint64_t payload_bytes = 0;
};

/// Add to @p batch the copies of @p size bytes of @p blob's payload at byte offset @p offset
/// into @p dst_device.
void add_pinned_payload_to_device(cuda::device_copy_batch& batch,
                                  pinned_compressed_blob const& blob,
                                  std::uint64_t offset,
                                  void* dst_device,
                                  std::size_t size);

/// Call @p fn(data, size) for the spans of @p blob's payload in order.
void for_each_pinned_payload_span(
  pinned_compressed_blob const& blob,
  std::function<void(std::byte const* data, std::size_t size)> const& fn);

/// Per-column byte footprints recorded at pin time, one entry per column of the
/// chunk, so a projection can report exact sizes instead of scaling the totals.
struct per_column_byte_sizes {
  std::vector<std::size_t> compressed;
  std::vector<std::size_t> uncompressed;
};

// ── Block-aware copies over a cuCascade multi-block pinned allocation ─────────
//
// A single compressed buffer may straddle fixed-size block boundaries, so copies
// to/from the pinned payload are chunked at those boundaries (mirroring
// cuCascade's own host_data_representation::copy_between_blocks).

/// Copy @p size bytes from device @p src_device into the pinned payload at
/// logical byte offset @p dst_offset, enqueued on @p stream (device→host).
void copy_device_to_pinned_blocks(
  const void* src_device,
  cucascade::memory::fixed_size_host_memory_resource::multiple_blocks_allocation& dst,
  std::uint64_t dst_offset,
  std::size_t size,
  ::cuda::stream_ref stream);

/// Add to @p batch the copies of @p size bytes from @p src_device into the pinned payload
/// @p dst at logical byte offset @p dst_offset, one per block they touch.
void add_device_to_pinned_blocks(
  cuda::device_copy_batch& batch,
  const void* src_device,
  cucascade::memory::fixed_size_host_memory_resource::multiple_blocks_allocation& dst,
  std::uint64_t dst_offset,
  std::size_t size);

/// Zero, from the host, @p size bytes of the pinned payload @p dst at logical byte offset
/// @p dst_offset.
void zero_pinned_blocks(
  cucascade::memory::fixed_size_host_memory_resource::multiple_blocks_allocation& dst,
  std::uint64_t dst_offset,
  std::size_t size);

/// Zero the bytes of @p blocks from @p base to @p base + @p end that none of @p buffers
/// (payload_buffer_refs at offsets from @p base) is copied to: pinned blocks are reused, and a
/// flush writes them whole.
template <typename Buffers>
void zero_pinned_payload_gaps(
  cucascade::memory::fixed_size_host_memory_resource::multiple_blocks_allocation& blocks,
  std::uint64_t base,
  Buffers const& buffers,
  std::uint64_t end)
{
  std::vector<std::pair<std::uint64_t, std::uint64_t>> copied;
  for (auto const& buffer : buffers) {
    if (buffer.size_bytes > 0 && buffer.device_ptr != nullptr) {
      copied.emplace_back(buffer.offset, buffer.offset + buffer.size_bytes);
    }
  }
  std::sort(copied.begin(), copied.end());
  std::uint64_t covered = 0;
  for (auto const& [first, last] : copied) {
    if (first > covered) { zero_pinned_blocks(blocks, base + covered, first - covered); }
    covered = std::max(covered, last);
  }
  if (end > covered) { zero_pinned_blocks(blocks, base + covered, end - covered); }
}

/// Add to @p batch the copies of @p size bytes from the pinned payload @p src at logical byte
/// offset @p src_offset into @p dst_device, one per block they touch.
void add_pinned_blocks_to_device(
  cuda::device_copy_batch& batch,
  const cucascade::memory::fixed_size_host_memory_resource::multiple_blocks_allocation& src,
  std::uint64_t src_offset,
  void* dst_device,
  std::size_t size);

/// Copy @p size bytes from the pinned payload at logical byte offset @p src_offset
/// into device @p dst_device, enqueued on @p stream (host→device).
void copy_pinned_blocks_to_device(
  const cucascade::memory::fixed_size_host_memory_resource::multiple_blocks_allocation& src,
  std::uint64_t src_offset,
  void* dst_device,
  std::size_t size,
  ::cuda::stream_ref stream);

/**
 * @brief HOST-tier idata_representation backed by a pinned Simpatico-compressed chunk.
 *
 * Holds a shared @ref pinned_compressed_blob plus schema metadata and an optional
 * column projection. The converter compressed_host_representation →
 * gpu_table_representation rebuilds the compressed_table from the blob
 * (read_compressed_table_from_memory), projects to the selected columns (if any),
 * then decompresses to a cudf::table. It is registered by
 * register_compression_converters().
 *
 * Multiple compressed_host_representation objects may share the same underlying
 * blob (e.g. after select_columns() or clone()).
 */
class compressed_host_representation : public simpatico_compressed_representation {
 public:
  /**
   * @brief Construct a compressed_host_representation owning a share of @p blob.
   *
   * @param memory_space        Host memory space this data is logically associated with.
   * @param blob                Pinned compressed chunk (header + payload).
   * @param column_names        All column names stored in the chunk, in column order.
   * @param compressed_bytes    Compressed footprint in bytes.
   * @param uncompressed_bytes  Original device footprint of the chunk
   *                            (cudf::table::alloc_size: data + null masks +
   *                            padding + string offsets/chars).
   * @param num_rows            Row count.
   * @param column_sizes        Optional per-column footprints; when present,
   *                            select_columns() sums the selected entries.
   */
  compressed_host_representation(
    cucascade::memory::memory_space& memory_space,
    std::shared_ptr<pinned_compressed_blob> blob,
    std::vector<std::string> column_names,
    std::size_t compressed_bytes,
    std::size_t uncompressed_bytes,
    std::int64_t num_rows,
    std::shared_ptr<const per_column_byte_sizes> column_sizes = nullptr);

  ~compressed_host_representation() override = default;

  // Non-copyable (shared ownership uses shared_ptr)
  compressed_host_representation(const compressed_host_representation&)            = delete;
  compressed_host_representation& operator=(const compressed_host_representation&) = delete;
  compressed_host_representation(compressed_host_representation&&)                 = delete;
  compressed_host_representation& operator=(compressed_host_representation&&)      = delete;

  // ── idata_representation interface ──────────────────────────────────────────

  /// Returns the compressed (payload) size.
  [[nodiscard]] std::size_t get_size_in_bytes() const override { return _compressed_bytes; }

  /// Returns the logical (uncompressed) data size.
  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override
  {
    return _uncompressed_bytes;
  }

  /// Clone shares the same backing blob (increments shared ownership).
  [[nodiscard]] std::unique_ptr<cucascade::idata_representation> clone(
    ::cuda::stream_ref stream) const override;

  // ── Projection ──────────────────────────────────────────────────────────────

  /**
   * @brief Return a projection that exposes only the requested column indices.
   *
   * The returned representation shares the same backing blob. The converter
   * will reconstruct all columns but decompress only the selected subset.
   *
   * @param indices  Indices into column_names() to expose (must be valid).
   */
  [[nodiscard]] std::unique_ptr<compressed_host_representation> select_columns(
    std::span<const std::size_t> indices) const;

  // ── Accessors ───────────────────────────────────────────────────────────────

  /// The structural header bytes (fed to read_compressed_table_from_memory).
  [[nodiscard]] std::span<const std::uint8_t> header() const noexcept { return _blob->header; }

  /// The pinned payload holding every compressed leaf buffer, concatenated, or its first part.
  [[nodiscard]] const cucascade::memory::fixed_size_host_memory_resource::
    multiple_blocks_allocation&
    payload() const noexcept
  {
    return *_blob->payload;
  }

  /// The pinned chunk: its header and payload.
  [[nodiscard]] pinned_compressed_blob const& blob() const noexcept { return *_blob; }

  [[nodiscard]] const std::vector<std::string>& column_names() const noexcept
  {
    return _column_names;
  }
  [[nodiscard]] std::int64_t num_rows() const noexcept override { return _num_rows; }

  /// Column indices to project during decompression (nullopt = all columns).
  [[nodiscard]] const std::optional<std::vector<std::size_t>>& selected_indices() const noexcept
  {
    return _selected_indices;
  }

  /// Attach the scan whose filter this projection decodes under.
  ///
  /// Call only on a freshly projected representation the caller owns outright
  /// (as @ref select_columns returns): the scan's filter is a property of one
  /// query, never of the shared pinned chunk. One carrier for the whole
  /// request, so a clone copies a pointer and nothing can be forgotten.
  void set_pushdown_scan(std::shared_ptr<const decompression_pushdown_scan> scan)
  {
    _pushdown_scan = std::move(scan);
  }

  /// The attached scan, or null when the columns decompress unfiltered.
  [[nodiscard]] std::shared_ptr<const decompression_pushdown_scan> const& pushdown_scan()
    const noexcept
  {
    return _pushdown_scan;
  }

  /// Same freshly-projected-only ownership rule as the pushdown setter above.
  void set_visibility_mask(decode_visibility_mask mask) { _visibility_mask = std::move(mask); }

  [[nodiscard]] const decode_visibility_mask& visibility_mask() const noexcept
  {
    return _visibility_mask;
  }

 private:
  /// Construct a projection sharing the same backing blob.
  compressed_host_representation(cucascade::memory::memory_space& memory_space,
                                 std::shared_ptr<pinned_compressed_blob> blob,
                                 std::vector<std::string> column_names,
                                 std::size_t compressed_bytes,
                                 std::size_t uncompressed_bytes,
                                 std::int64_t num_rows,
                                 std::optional<std::vector<std::size_t>> selected_indices,
                                 std::shared_ptr<const per_column_byte_sizes> column_sizes);

  std::shared_ptr<pinned_compressed_blob> _blob;
  std::vector<std::string> _column_names;
  std::size_t _compressed_bytes;
  std::size_t _uncompressed_bytes;
  std::int64_t _num_rows;
  std::optional<std::vector<std::size_t>> _selected_indices;
  std::shared_ptr<const decompression_pushdown_scan> _pushdown_scan;
  decode_visibility_mask _visibility_mask;
  std::shared_ptr<const per_column_byte_sizes> _column_sizes;
};

/// A Simpatico-compressed chunk resident in GPU (device) memory.
///
/// The device analog of @ref pinned_compressed_blob: the structural header is a
/// flat host byte vector, while the payload — every compressed leaf buffer,
/// concatenated — lives in a single contiguous rmm::device_buffer (device
/// allocations are contiguous, so no multi-block handling is needed). Pinning a
/// table to the GPU tier compressed keeps its device footprint small; the data
/// is decompressed on demand when a query materializes it.
///
/**
 * @brief GPU-tier idata_representation backed by a cached compressed_device_blob.
 *
 * Holds a shared compressed_device_blob: a single contiguous device payload buffer
 * plus a simpatico::compressed_table whose leaf channels_ are non-owning slices of
 * that payload (placed there at pin time via slab_memory_resource, no per-query copy).
 *
 * The converter compressed_device_representation → gpu_table_representation takes one of
 * two routes, and both decode only the selected columns when a projection is set:
 * - To the GPU that holds the chunk, it calls simpatico::decompress() directly on the
 *   cached table.
 * - To any other GPU it cannot use the cached table, whose leaves point into the owner's
 *   memory. It copies the selected columns' compressed buffers to the target GPU, rebuilds
 *   a table there from the header, and decodes that. The chunk itself is only read.
 */
class compressed_device_representation : public simpatico_compressed_representation {
 public:
  compressed_device_representation(
    cucascade::memory::memory_space& memory_space,
    std::shared_ptr<compressed_device_blob> blob,
    std::vector<std::string> column_names,
    std::size_t compressed_bytes,
    std::size_t uncompressed_bytes,
    std::int64_t num_rows,
    std::shared_ptr<const per_column_byte_sizes> column_sizes = nullptr);

  ~compressed_device_representation() override = default;

  compressed_device_representation(const compressed_device_representation&)            = delete;
  compressed_device_representation& operator=(const compressed_device_representation&) = delete;
  compressed_device_representation(compressed_device_representation&&)                 = delete;
  compressed_device_representation& operator=(compressed_device_representation&&)      = delete;

  [[nodiscard]] std::size_t get_size_in_bytes() const override { return _compressed_bytes; }

  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override
  {
    return _uncompressed_bytes;
  }

  /// Clone shares the same cached table (increments shared ownership).
  [[nodiscard]] std::unique_ptr<cucascade::idata_representation> clone(
    ::cuda::stream_ref stream) const override;

  /// Projection sharing the same cached blob; decompress will skip non-selected columns.
  [[nodiscard]] std::unique_ptr<compressed_device_representation> select_columns(
    std::span<const std::size_t> indices) const;

  /// Whether @ref table is readable. A chunk may legitimately carry no blob —
  /// serving paths that need only the row count or a column projection never
  /// touch one — so anything that DOES read the table must ask first.
  [[nodiscard]] bool has_table() const noexcept;
  /// The cached compressed_table (defined in device_compressed_blob.hpp).
  [[nodiscard]] const simpatico::compressed_table& table() const noexcept;
  /// The shared chunk storage (defined in device_compressed_blob.hpp), or null when the chunk
  /// carries none (see @ref has_table).
  [[nodiscard]] const compressed_device_blob* blob() const noexcept { return _blob.get(); }

  [[nodiscard]] const std::vector<std::string>& column_names() const noexcept
  {
    return _column_names;
  }
  [[nodiscard]] std::int64_t num_rows() const noexcept override { return _num_rows; }

  [[nodiscard]] const std::optional<std::vector<std::size_t>>& selected_indices() const noexcept
  {
    return _selected_indices;
  }

  /// Attach the scan whose filter this projection decodes under.
  ///
  /// Call only on a freshly projected representation the caller owns outright
  /// (as @ref select_columns returns): the scan's filter is a property of one
  /// query, never of the shared pinned chunk. One carrier for the whole
  /// request, so a clone copies a pointer and nothing can be forgotten.
  void set_pushdown_scan(std::shared_ptr<const decompression_pushdown_scan> scan)
  {
    _pushdown_scan = std::move(scan);
  }

  /// The attached scan, or null when the columns decompress unfiltered.
  [[nodiscard]] std::shared_ptr<const decompression_pushdown_scan> const& pushdown_scan()
    const noexcept
  {
    return _pushdown_scan;
  }

  /// Same freshly-projected-only ownership rule as the pushdown setter above.
  void set_visibility_mask(decode_visibility_mask mask) { _visibility_mask = std::move(mask); }

  [[nodiscard]] const decode_visibility_mask& visibility_mask() const noexcept
  {
    return _visibility_mask;
  }

 private:
  compressed_device_representation(cucascade::memory::memory_space& memory_space,
                                   std::shared_ptr<compressed_device_blob> blob,
                                   std::vector<std::string> column_names,
                                   std::size_t compressed_bytes,
                                   std::size_t uncompressed_bytes,
                                   std::int64_t num_rows,
                                   std::optional<std::vector<std::size_t>> selected_indices,
                                   std::shared_ptr<const per_column_byte_sizes> column_sizes);

  std::shared_ptr<compressed_device_blob> _blob;
  std::vector<std::string> _column_names;
  std::size_t _compressed_bytes;
  std::size_t _uncompressed_bytes;
  std::int64_t _num_rows;
  std::optional<std::vector<std::size_t>> _selected_indices;
  std::shared_ptr<const decompression_pushdown_scan> _pushdown_scan;
  decode_visibility_mask _visibility_mask;
  std::shared_ptr<const per_column_byte_sizes> _column_sizes;
};

}  // namespace sirius
