// Copyright 2026 Sirius Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cucascade/io/cache/metadata_store.hpp>
#include <cucascade/io/types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::io::s3 {

/// The last bytes of a Parquet object, its whole footer included.
class parquet_footer_bytes final : public cucascade::io::io_object_metadata {
 public:
  parquet_footer_bytes(std::size_t offset, std::vector<std::uint8_t> bytes)
    : _offset(offset), _bytes(std::move(bytes))
  {
  }

  /// Copy the @p size bytes at @p offset of the object to @p dst. False, with nothing copied,
  /// unless all of them are here.
  [[nodiscard]] bool read(std::size_t offset, std::size_t size, std::uint8_t* dst) const noexcept;

  [[nodiscard]] std::size_t offset() const noexcept { return _offset; }
  [[nodiscard]] std::size_t size() const noexcept { return _bytes.size(); }

 private:
  std::size_t _offset;
  std::vector<std::uint8_t> _bytes;
};

/// Reuses the Parquet footer of one opened object across DuckDB binds.
///
/// DuckDB reads the footer of a Parquet file each time it binds it. This keeps the bytes of those
/// reads in the ioctx metadata store, next to the parsed footers of the GPU scan, and serves a
/// later open of the same object from them. The store returns an entry only to an open with the
/// same strong ETag, so an overwritten object is read again. An object without a strong ETag is
/// never kept.
///
/// It issues no read of its own: @ref keep only looks at what DuckDB has read, and takes nothing
/// that does not end in a plaintext Parquet trailer.
class parquet_footer_cache {
 public:
  /// The metadata store profile of the kept bytes; the canonical one holds the parsed footers.
  static constexpr std::string_view profile = "duckdb-footer-bytes";
  /// The most bytes kept of a read that reaches past the start of the footer. DuckDB's first
  /// footer read is at most 256 KiB.
  static constexpr std::size_t max_tail_bytes = std::size_t{512} << 10;
  /// A longer footer is not kept.
  static constexpr std::size_t max_footer_bytes = std::size_t{64} << 20;

  /// @p store and @p object must outlive this; the datasource that opened @p object owns both.
  parquet_footer_cache(cucascade::io::cache::metadata_store& store,
                       cucascade::io::io_object const& object);

  /// Whether @p store keeps the footer of @p path at the version a LIST reported: @p size and
  /// @p etag. A hint for how to open the object, which may have changed since the LIST.
  [[nodiscard]] static bool holds(cucascade::io::cache::metadata_store const& store,
                                  std::string path,
                                  std::size_t size,
                                  std::string etag);

  /// Serve a read from the footer an earlier open kept; false when it does not hold the range.
  [[nodiscard]] bool read(std::size_t offset, std::size_t size, std::uint8_t* dst) const noexcept
  {
    return _kept && _kept->read(offset, size, dst);
  }

  /// Look at a completed read, and publish the footer once all of it has been read. Safe to call
  /// from concurrent reads. A failure to keep the bytes is ignored: the read has succeeded.
  void keep(std::size_t offset, std::size_t size, std::uint8_t const* src) noexcept;

 private:
  bool start(std::size_t offset, std::size_t size, std::uint8_t const* src);
  void fill_gap(std::size_t offset, std::size_t size, std::uint8_t const* src);

  cucascade::io::cache::metadata_store& _store;
  cucascade::io::io_object const& _object;
  std::shared_ptr<parquet_footer_bytes const> _kept;

  std::mutex _mutex;
  bool _done{false};
  /// The bytes from @c _window_offset to the end of the object. A footer longer than DuckDB's
  /// first read leaves a gap before @c _gap_end, which later reads fill.
  std::vector<std::uint8_t> _window;
  std::size_t _window_offset{0};
  std::size_t _gap_end{0};
  std::size_t _gap_bytes{0};
  std::vector<std::pair<std::size_t, std::size_t>> _gap_filled;
};

}  // namespace sirius::io::s3
