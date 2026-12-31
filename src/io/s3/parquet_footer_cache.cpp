// Copyright 2026 Sirius Contributors
// SPDX-License-Identifier: Apache-2.0
#include "io/s3/parquet_footer_cache.hpp"

#include <cucascade/io/rest/rest_reactor.hpp>

#include <algorithm>
#include <cstring>
#include <exception>

namespace sirius::io::s3 {

namespace {

constexpr std::string_view k_magic = "PAR1";
/// The little-endian footer length and the magic.
constexpr std::size_t k_trailer_bytes = 8;

}  // namespace

bool parquet_footer_bytes::read(std::size_t offset,
                                std::size_t size,
                                std::uint8_t* dst) const noexcept
{
  if (offset < _offset || offset - _offset > _bytes.size() ||
      size > _bytes.size() - (offset - _offset)) {
    return false;
  }
  std::memcpy(dst, _bytes.data() + (offset - _offset), size);
  return true;
}

parquet_footer_cache::parquet_footer_cache(cucascade::io::cache::metadata_store& store,
                                           cucascade::io::io_object const& object)
  : _store(store), _object(object)
{
  // Without a strong ETag the identity is this open's own: nothing could reuse the entry.
  if (object.identity().kind == cucascade::io::identity_kind::opened_handle) {
    _done = true;
    return;
  }
  _kept =
    std::dynamic_pointer_cast<parquet_footer_bytes const>(store.get_metadata(object, profile));
  _done = _kept != nullptr;
}

bool parquet_footer_cache::holds(cucascade::io::cache::metadata_store const& store,
                                 std::string path,
                                 std::size_t size,
                                 std::string etag)
{
  // Only the path, size and ETag make up the identity; nothing is read through this object.
  cucascade::io::rest::rest_io_object listed(std::move(path), {}, {}, size, std::move(etag));
  store.stamp(listed);
  return listed.identity().kind != cucascade::io::identity_kind::opened_handle &&
         store.get_metadata(listed, profile) != nullptr;
}

void parquet_footer_cache::keep(std::size_t offset,
                                std::size_t size,
                                std::uint8_t const* src) noexcept
{
  try {
    std::lock_guard lock{_mutex};
    if (_done) { return; }
    if (_window.empty()) {
      if (!start(offset, size, src)) { return; }
    } else {
      fill_gap(offset, size, src);
    }
    if (_gap_bytes != 0) { return; }
    _done = true;
    _store.register_metadata(
      _object, std::make_shared<parquet_footer_bytes>(_window_offset, std::move(_window)), profile);
  } catch (std::exception const&) {
    _done   = true;
    _window = {};
  }
}

bool parquet_footer_cache::start(std::size_t offset, std::size_t size, std::uint8_t const* src)
{
  auto const object_size = _object.size();
  if (size < k_trailer_bytes || offset + size != object_size) { return false; }
  auto const* trailer = src + size - k_trailer_bytes;
  if (std::memcmp(trailer + 4, k_magic.data(), k_magic.size()) != 0) { return false; }
  std::size_t footer_bytes = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    footer_bytes |= std::size_t{trailer[i]} << (8 * i);
  }
  // The file starts with the magic too.
  if (footer_bytes > max_footer_bytes ||
      footer_bytes + k_trailer_bytes + k_magic.size() > object_size) {
    return false;
  }
  auto const footer_offset = object_size - k_trailer_bytes - footer_bytes;
  auto const tail_offset   = std::max(offset, object_size - std::min(object_size, max_tail_bytes));
  _window_offset           = std::min(footer_offset, tail_offset);
  _gap_end                 = std::max(offset, _window_offset);
  _gap_bytes               = _gap_end - _window_offset;
  _window.resize(object_size - _window_offset);
  std::memcpy(_window.data() + _gap_bytes, src + (_gap_end - offset), object_size - _gap_end);
  return true;
}

void parquet_footer_cache::fill_gap(std::size_t offset, std::size_t size, std::uint8_t const* src)
{
  auto const begin = std::max(offset, _window_offset);
  auto const end   = std::min(offset + size, _gap_end);
  if (begin >= end) { return; }
  for (auto const& [filled_begin, filled_end] : _gap_filled) {
    // DuckDB splits a long footer into disjoint reads. Skip any other shape instead of counting
    // bytes twice.
    if (begin < filled_end && filled_begin < end) { return; }
  }
  std::memcpy(_window.data() + (begin - _window_offset), src + (begin - offset), end - begin);
  _gap_filled.emplace_back(begin, end);
  _gap_bytes -= end - begin;
}

}  // namespace sirius::io::s3
