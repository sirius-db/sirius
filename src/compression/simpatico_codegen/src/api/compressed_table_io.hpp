// SPDX-License-Identifier: Apache-2.0
#pragma once

// C++-native .hpln writer/reader for compressed_table.
//
// The plan tree is serialized structurally (a node array); the read path
// rebuilds it directly and attaches each rep to its (node, slot). No DSL text
// is stored — render it from the tree on demand with render_plan_tree.
//
// File layout:
//   [Binary header]
//     "HPLN" (4 bytes)
//     version (uint8)                     [17 for all codecs and nvCOMP builds]
//     num_cols (uint16 LE)
//     per column:
//       name_len (uint16 LE) + name bytes   [0 = no name]
//       dtype_tag (uint8)                   [decoded column type]
//       scale (int32 LE)                    [fixed-point scale of the column type; 0 otherwise]
//       num_rows (int64 LE)
//       validity_kind (uint8)               [0=all_valid 1=all_null 2=mask]
//         if kind != all_valid: null_count (int64 LE)
//         if kind == mask:      mask_size_bytes (uint64 LE) + payload_offset (uint64 LE)
//       num_nodes (uint16 LE)
//       per node:
//         op_len (uint16 LE) + op bytes
//         is_bitjoin (uint8); if 1: output_tag (uint8), num_inputs (uint16 LE),
//           per input: src_node (uint32 LE), channel (str16),
//                      has_range (uint8) [+ hi (uint32 LE), lo (uint32 LE)]
//         num_edges (uint16 LE), per edge: channel (str16) + child (uint32 LE)
//         num_outputs (uint16 LE), per output: name (str16)
//       num_leaves (uint16 LE)
//       per leaf:
//         node_index (uint32 LE)
//         slot (int32 LE)                   [-1 = node's own rep, else output port]
//         kind (uint8)                      [OpId]
//         type_tag (uint8)                  [decoded element type]
//         num_rows (uint64 LE)              [the node's own output length]
//         meta_kind (uint8)  0=none 1=alp_rd 2=ans 3=bitcomp 4=cascaded 5=snappy 6=lz4 7=deflate
//                            8=onpair
//         meta bytes (variable per meta_kind; see push_meta)
//           ANS and Cascaded end with payload_format (uint8): 5=pre-v6, 6=v6
//           OnPair: uncompressed size, original type id and decimal scale, code count, code
//           width, plane width, string_aligned
//         num_bufs (uint8)
//         per buffer:
//           name (str16) + buf_type_tag (uint8) + size_bytes (uint64 LE) + payload_offset (uint64
//           LE)
//   [Payload]  — all buffer bytes concatenated in write order, copied D→H

#include "api/simpatico_codegen.hpp"

#include <cudf/utilities/default_stream.hpp>

#include <rmm/mr/per_device_resource.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace simpatico {

/// Write a compressed_table to *path*.
/// Returns an empty string on success; a human-readable error message otherwise.
std::string write_compressed_table(compressed_table const& table,
                                   std::string const& path,
                                   ::cuda::stream_ref stream = cudf::get_default_stream());

/// Read a compressed_table from *path*.
/// On failure writes an error to *error_out (if non-null) and returns an empty
/// compressed_table.
compressed_table read_compressed_table(
  std::string const& path,
  ::cuda::stream_ref stream         = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref(),
  std::string* error_out            = nullptr);

// ─── In-memory (pinned host) serialization ──────────────────────────────────
//
// Splits the .hpln stream into its two natural regions so the caller can keep
// the (large) payload in its own store — e.g. cuCascade pinned host memory —
// while the (small) structural header stays a flat byte vector that can be re-parsed
// quickly during decompression.

/// One payload buffer to be staged out of device memory by the caller.
/// `device_ptr` is borrowed from the source compressed_table and stays valid
/// only until that table is destroyed.
struct payload_buffer_ref {
  std::uint64_t offset     = 0;        ///< byte offset assigned within the payload region
  const void* device_ptr   = nullptr;  ///< source device bytes
  std::uint64_t size_bytes = 0;
  /// Bytes the leaf column occupies once reconstructed (decoded element count times
  /// element width, plus bitpack gather slop and allocator alignment padding) — always
  /// >= size_bytes. A caller placing reconstructed leaves in its own slab must reserve this many
  /// bytes per leaf, not size_bytes: a decode kernel reads/writes the full column,
  /// so a slice sized only to the compressed bytes would run past its end.
  std::uint64_t alloc_bytes = 0;
  /// Index of the table column this buffer belongs to; summing `size_bytes` over
  /// the buffers sharing an index gives that column's compressed footprint.
  std::uint64_t column_index = 0;
};

/// Build the .hpln header for @p table into @p out_header and enumerate every
/// payload buffer (in header order, matching describe()) into @p out_buffers with
/// dense byte offsets; @p out_payload_bytes receives the total payload size. No
/// bytes are copied — the caller stages each buffer from its `device_ptr` into
/// its own payload store, then reconstructs later via
/// read_compressed_table_from_memory. Returns an empty string on success.
std::string build_compressed_table_header(compressed_table const& table,
                                          std::vector<std::uint8_t>& out_header,
                                          std::vector<payload_buffer_ref>& out_buffers,
                                          std::uint64_t& out_payload_bytes,
                                          ::cuda::stream_ref stream = cudf::get_default_stream());

/// One column's record of an .hpln header, built while the column's buffers are alive so that
/// they can be staged out and released before the header is assembled.
struct compressed_column_record {
  std::vector<std::uint8_t> bytes;
  /// Positions in @c bytes of the payload offsets, which count from the column's first buffer.
  std::vector<std::size_t> offset_fields;
  /// The column's payload buffers, at offsets counted from its first; column_index is unset.
  std::vector<payload_buffer_ref> buffers;
  std::uint64_t payload_bytes = 0;
};

/// Whether an .hpln header can record a column of @p type.
[[nodiscard]] bool has_serialization_tag(cudf::data_type type) noexcept;

/// Build @p column's header record into @p out. Returns an empty string on success.
std::string build_compressed_column_record(compressed_column const& column,
                                           compressed_column_record& out,
                                           ::cuda::stream_ref stream = cudf::get_default_stream());

/// The .hpln header of a table whose columns, in order, have @p records, with the columns'
/// payloads laid out one after another: what build_compressed_table_header builds for the
/// table. With @p column_offsets, column i's payload starts at column_offsets[i] instead.
/// @p out_buffers receives every buffer at its offset in that layout, and
/// @p out_payload_bytes the end of the payload's last byte. Reads no device memory.
std::vector<std::uint8_t> assemble_compressed_table_header(
  std::span<compressed_column_record const> records,
  std::vector<payload_buffer_ref>& out_buffers,
  std::uint64_t& out_payload_bytes,
  std::span<std::uint64_t const> column_offsets = {});

/// Copies @p size bytes of the external payload at logical @p offset into the
/// pre-allocated device buffer @p dst_device, enqueued on @p stream.
using payload_fetch_fn = std::function<void(
  std::uint64_t offset, std::size_t size, void* dst_device, ::cuda::stream_ref stream)>;

/// Submits the copies a payload_fetch_fn deferred instead of enqueuing them when called. The
/// reader calls it before any work it enqueues on @p stream reads a fetched buffer, and before
/// it returns.
using payload_flush_fn = std::function<void(::cuda::stream_ref stream)>;

/// The writer starts every payload buffer at a multiple of this, and pads each column's payload
/// to one.
inline constexpr std::size_t payload_buffer_alignment = 16;

/// The whole payload already in device memory, each byte at its logical offset. A reader given
/// one builds every leaf whose bytes it holds over them in place, without allocating or fetching;
/// only the others go through the payload_fetch_fn. The bytes must outlive every leaf of the
/// table read from them, and a leaf may read past its own bytes up to its allocation size.
struct resident_payload {
  void* data       = nullptr;
  std::size_t size = 0;
};

/// Reconstruct a compressed_table from a header produced by
/// build_compressed_table_header plus a payload accessor. Re-parses the plan
/// tree from @p header and pulls each leaf buffer's bytes into device memory via
/// @p fetch. On failure writes an error to @p error_out (if non-null) and returns
/// an empty compressed_table.
/// @p leaf_mr, when set, allocates the enumerated leaf buffers (the columns whose
/// bytes @p fetch fills) — letting the caller place them in a dedicated arena/slab
/// (e.g. one contiguous device buffer per pinned chunk). Codec decode scratch is
/// always allocated from @p mr, so it never disturbs leaf placement. Defaults to
/// @p mr (leaves and scratch share one resource, the original behavior).
compressed_table read_compressed_table_from_memory(
  std::span<const std::uint8_t> header,
  payload_fetch_fn const& fetch,
  ::cuda::stream_ref stream         = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref(),
  std::string* error_out            = nullptr,
  std::optional<rmm::device_async_resource_ref> leaf_mr = std::nullopt,
  payload_flush_fn const& flush                         = {},
  resident_payload resident                             = {});

/// Give every Bitpack rep of @p table that owns its chunk_count and chunk_bits the per-chunk word
/// offsets the encoder computed but the header does not store, so each later decode skips its
/// offsets scan. For a reconstructed table that is decoded many times, such as a pinned chunk;
/// allocates from @p mr. Returns the bytes kept per column, which the caller's size accounting
/// must add to the table's payload.
std::vector<std::size_t> keep_bitpack_word_offsets(
  compressed_table& table,
  ::cuda::stream_ref stream         = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref());

/// Like @ref read_compressed_table_from_memory but reconstructs only the columns
/// in @p selected_columns (indices into the full table's column order, in the
/// order the caller wants them). Only those columns' payload buffers are fetched,
/// so serving a projection of a wide pin does not pull every column to the GPU.
/// Out-of-range indices write an error to @p error_out and return an empty table.
/// @p leaf_mr places the fetched leaf buffers as in @ref read_compressed_table_from_memory.
compressed_table read_compressed_table_subset_from_memory(
  std::span<const std::uint8_t> header,
  payload_fetch_fn const& fetch,
  std::span<const std::size_t> selected_columns,
  ::cuda::stream_ref stream         = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref(),
  std::string* error_out            = nullptr,
  payload_flush_fn const& flush     = {},
  std::optional<rmm::device_async_resource_ref> leaf_mr = std::nullopt);

/// The column records of an .hpln header, parsed once so that a caller decoding its columns
/// one by one, or on threads of their own, does not parse the whole header for each.
class parsed_compressed_columns {
 public:
  parsed_compressed_columns();
  ~parsed_compressed_columns();
  parsed_compressed_columns(parsed_compressed_columns&&) noexcept;
  parsed_compressed_columns& operator=(parsed_compressed_columns&&) noexcept;
  parsed_compressed_columns(parsed_compressed_columns const&)            = delete;
  parsed_compressed_columns& operator=(parsed_compressed_columns const&) = delete;

  [[nodiscard]] std::size_t size() const noexcept;

  struct impl;
  [[nodiscard]] impl& state() noexcept { return *_impl; }

 private:
  std::unique_ptr<impl> _impl;
};

/// Parse @p header's column records. On failure writes an error to @p error_out (if non-null)
/// and returns no columns.
parsed_compressed_columns parse_compressed_columns(std::span<const std::uint8_t> header,
                                                   std::string* error_out = nullptr);

/// Like @ref read_compressed_table_subset_from_memory for the single column @p column of
/// @p parsed, whose record it consumes: each column reads once, but different columns may
/// read concurrently.
compressed_table read_parsed_compressed_column(
  parsed_compressed_columns& parsed,
  std::size_t column,
  payload_fetch_fn const& fetch,
  ::cuda::stream_ref stream         = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref(),
  std::string* error_out            = nullptr,
  payload_flush_fn const& flush     = {},
  std::optional<rmm::device_async_resource_ref> leaf_mr = std::nullopt,
  resident_payload resident                             = {});

}  // namespace simpatico
