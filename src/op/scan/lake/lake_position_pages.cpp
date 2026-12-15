/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */

#include "op/scan/lake/lake_position_compact.hpp"
#include "op/scan/lake/lake_position_reader.hpp"

#include <rmm/detail/error.hpp>

#include <cuda_runtime_api.h>

#include <brotli/decode.h>
#include <lz4/lz4.hpp>
#include <parquet_types.h>
#include <snappy/snappy.h>
#include <zlib.h>
#include <zstd/include/zstd.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace sirius::op::scan::lake::position_reader {
namespace {
using codec     = duckdb_parquet::CompressionCodec;
using encoding  = duckdb_parquet::Encoding;
using page_type = duckdb_parquet::PageType;
using compact::cursor;
using compact::record;
namespace zstd   = duckdb_zstd;
namespace brotli = duckdb_brotli;

[[noreturn]] void exhausted()
{
  throw lake_scan_error(reason::lake_reservation_denied,
                        phase::preparation,
                        "position delete page exceeded its reservation");
}

void check_stop(std::stop_token const& stop)
{
  if (stop.stop_requested())
    throw lake_scan_error(reason::lake_cancelled, phase::preparation, "position reader stopped");
}

std::size_t codec_bytes(int kind)
{
  switch (kind) {
    case codec::UNCOMPRESSED:
    case codec::SNAPPY:
    case codec::LZ4_RAW: return 0;
    case codec::ZSTD: return zstd::ZSTD_estimateDCtxSize();
    case codec::GZIP: return 64U << 10;
    case codec::BROTLI: return 32U << 20;
    default: unsupported_encoding();
  }
}

// One page per allocator. These are hard caps: neither codec can fall back to malloc.
struct codec_arena {
  buffer storage;
  bool denied = false;

  static void* allocate(void* context, std::size_t size) noexcept
  {
    auto& self = *static_cast<codec_arena*>(context);
    auto room  = self.storage.size();
    void* dst  = self.storage.data();
    if (!std::align(alignof(std::max_align_t), size, dst, room)) {
      self.denied = true;
      return nullptr;
    }
    self.storage = self.storage.last(room - size);
    return dst;
  }
  static void discard(void*, void*) noexcept {}
};

void decompress(int kind, bytes input, buffer output, buffer memory)
{
  auto const* src = reinterpret_cast<char const*>(input.data());
  auto* dst       = reinterpret_cast<char*>(output.data());
  codec_arena arena{memory};
  switch (kind) {
    case codec::UNCOMPRESSED:
      if (input.size() != output.size()) corrupt();
      std::memcpy(dst, src, input.size());
      return;
    case codec::SNAPPY: {
      std::size_t length;
      if (!duckdb_snappy::GetUncompressedLength(src, input.size(), &length) ||
          length != output.size() || !duckdb_snappy::RawUncompress(src, input.size(), dst))
        corrupt();
      return;
    }
    case codec::LZ4_RAW:
      if (duckdb_lz4::LZ4_decompress_safe(
            src, dst, static_cast<int>(input.size()), static_cast<int>(output.size())) !=
          static_cast<int>(output.size()))
        corrupt();
      return;
    case codec::ZSTD: {
      auto* context = zstd::ZSTD_initStaticDCtx(memory.data(), memory.size());
      if (!context) exhausted();
      auto const result = zstd::ZSTD_decompressDCtx(context, dst, output.size(), src, input.size());
      if (zstd::ZSTD_isError(result) || result != output.size()) corrupt();
      return;
    }
    case codec::GZIP: {
      z_stream stream{};
      stream.opaque = &arena;
      stream.zalloc = [](void* context, unsigned count, unsigned size) {
        return codec_arena::allocate(context, std::size_t{count} * size);
      };
      stream.zfree     = codec_arena::discard;
      stream.next_in   = const_cast<Bytef*>(input.data());
      stream.avail_in  = static_cast<unsigned>(input.size());
      stream.next_out  = output.data();
      stream.avail_out = static_cast<unsigned>(output.size());
      if (inflateInit2(&stream, 16 + MAX_WBITS) != Z_OK) exhausted();
      auto const status = inflate(&stream, Z_FINISH);
      inflateEnd(&stream);
      if (arena.denied) exhausted();
      if (status != Z_STREAM_END || stream.avail_in || stream.avail_out) corrupt();
      return;
    }
    case codec::BROTLI: {
      auto* decoder =
        brotli::BrotliDecoderCreateInstance(codec_arena::allocate, codec_arena::discard, &arena);
      if (!decoder) exhausted();
      auto in = input.size(), out = output.size();
      auto* from = input.data();
      auto* to   = output.data();
      auto const status =
        brotli::BrotliDecoderDecompressStream(decoder, &in, &from, &out, &to, nullptr);
      brotli::BrotliDecoderDestroyInstance(decoder);
      if (arena.denied) exhausted();
      if (status != brotli::BROTLI_DECODER_RESULT_SUCCESS || in || out) corrupt();
      return;
    }
    default: unsupported_encoding();
  }
}

// A path may borrow dictionary bytes, or a prefix of its immediate predecessor.
struct path_value {
  bytes suffix;
  std::uint32_t prefix;
};

struct layout {
  buffer memory;
  std::size_t size = 0;

  template <typename T>
  std::span<T> take(std::size_t count)
  {
    constexpr auto bound = std::numeric_limits<std::size_t>::max();
    auto const pad       = -size % alignof(T);
    if (pad > bound - size || count > (bound - size - pad) / sizeof(T))
      throw lake_scan_error(reason::lake_position_budget, phase::preparation);
    auto const start = size + pad;
    size             = start + count * sizeof(T);
    if (memory.empty()) return {};
    if (size > memory.size()) exhausted();
    static_assert(std::is_trivially_destructible_v<T>);
    auto* data = reinterpret_cast<T*>(memory.data() + start);
    std::uninitialized_default_construct_n(data, count);
    return {data, count};
  }
};

// Use the same layout for admission and decode. The two columns reuse the input,
// page and codec regions. All views of path pages expire before the position read.
struct scratch {
  buffer codec, encoded, plain;
  std::span<std::uint32_t> dictionary;
  std::span<path_value> paths;
  std::span<std::int32_t> offsets;
  std::span<std::int64_t> positions;

  scratch(row_group const& group, layout& arena)
    : codec(arena.take<std::uint8_t>(
        std::max(codec_bytes(group.path.codec), codec_bytes(group.position.codec)))),
      encoded(arena.take<std::uint8_t>(std::max(group.path.encoded, group.position.encoded))),
      plain(
        arena.take<std::uint8_t>(std::max(group.path.uncompressed, group.position.uncompressed))),
      dictionary(arena.take<std::uint32_t>(
        group.path.start == group.path.data ? 0 : group.path.uncompressed / 4)),
      paths(arena.take<path_value>(group.rows)),
      offsets(arena.take<std::int32_t>(group.rows + 1)),
      positions(arena.take<std::int64_t>(group.rows))
  {
  }
};

template <typename T>
T little_endian(cursor& input)
{
  static_assert(std::endian::native == std::endian::little);
  T value;
  std::memcpy(&value, input.take(sizeof(T)).data(), sizeof(T));
  return value;
}

bytes string_value(cursor& input) { return input.take(little_endian<std::uint32_t>(input)); }

// Parquet's hybrid and delta encodings both pack low bits first in groups of eight.
std::uint64_t packed(bytes data, std::uint64_t index, unsigned width)
{
  std::uint64_t result = 0;
  auto bit             = index * width;
  for (unsigned done = 0; done < width;) {
    auto const offset = static_cast<unsigned>(bit % 8);
    auto const bits   = std::min(width - done, 8 - offset);
    result |= static_cast<std::uint64_t>((data[bit / 8] >> offset) & ((1U << bits) - 1)) << done;
    done += bits;
    bit += bits;
  }
  return result;
}

template <class Emit>
void hybrid(cursor& input, unsigned width, std::uint32_t count, Emit emit)
{
  if (width > 32) corrupt();
  std::uint32_t i = 0;
  while (i < count) {
    auto const header = input.length();
    auto const n      = header >> 1;
    if (!n) corrupt();
    if (header & 1) {
      // DuckDB pads the final packed run to a full 256-value block. Consume
      // the wire bytes, but never interpret padding as levels or dictionary ids.
      auto const bits   = input.take(std::uint64_t{n} * width);
      auto const values = std::min<std::uint64_t>(8ULL * n, count - i);
      for (std::uint32_t j = 0; j < values; ++j)
        emit(i++, static_cast<std::uint32_t>(packed(bits, j, width)));
    } else {
      if (n > count - i) corrupt();
      std::uint32_t value = 0;
      for (unsigned shift = 0; shift < width; shift += 8)
        value |= std::uint32_t{input.octet()} << shift;
      if (width < 32 && value >= (1U << width)) corrupt();
      for (std::uint32_t j = 0; j < n; ++j)
        emit(i++, value);
    }
  }
  if (!input.input.empty()) corrupt();
}

template <class Emit>
void deltas(cursor& input, std::uint32_t count, unsigned width, Emit emit)
{
  auto const block = input.length();
  auto const parts = input.length();
  if (!block || block % 128 || !parts || block % parts || (block / parts) % 32 ||
      input.length() != count || !count)
    corrupt();
  auto const per_part = block / parts;
  auto previous       = static_cast<std::uint64_t>(input.integer());
  emit(0, static_cast<std::int64_t>(previous));
  std::uint32_t i = 1;
  while (i < count) {
    auto const minimum = static_cast<std::uint64_t>(input.integer());
    auto const widths  = input.take(parts);
    for (auto const bits : widths) {
      if (i == count) break;
      if (bits > width) corrupt();
      auto const data   = input.take(std::uint64_t{per_part / 8} * bits);
      auto const values = std::min(count - i, per_part);
      for (std::uint32_t j = 0; j < values; ++j) {
        previous += minimum + packed(data, j, bits);
        emit(i++, static_cast<std::int64_t>(previous));
      }
    }
  }
}

void definitions(cursor& levels, int format, std::uint32_t count, bool path)
{
  auto const check = [path](std::uint32_t, std::uint32_t value) {
    if (!value)
      throw lake_scan_error(path ? reason::lake_position_null_path : reason::lake_position_null_pos,
                            phase::preparation);
  };
  if (format == encoding::RLE) {
    hybrid(levels, 1, count, check);
  } else if (format == encoding::BIT_PACKED) {
    auto const bits = levels.take((count + 7U) / 8);
    for (std::uint32_t i = 0; i < count; ++i)
      check(i, (bits[i / 8] >> (7 - i % 8)) & 1);
  } else {
    unsupported_encoding();
  }
}

struct column_decoder {
  scratch& work;
  bool path;
  bytes dictionary{};
  std::uint32_t entries = 0, rows = 0;

  void set_dictionary(record const& header, cursor values)
  {
    auto const kind = header.number(2);
    if (kind != encoding::PLAIN && kind != encoding::PLAIN_DICTIONARY) unsupported_encoding();
    entries    = header.natural(1);
    dictionary = values.input;
    if (!path) {
      if (dictionary.size() != std::uint64_t{entries} * 8) corrupt();
      return;
    }
    if (entries > work.dictionary.size()) corrupt();
    for (std::uint32_t i = 0; i < entries; ++i) {
      work.dictionary[i] = static_cast<std::uint32_t>(dictionary.size() - values.input.size());
      string_value(values);
    }
    if (!values.input.empty()) corrupt();
  }

  void plain(cursor& values, std::uint32_t index)
  {
    if (path)
      work.paths[index] = {string_value(values), 0};
    else
      work.positions[index] = little_endian<std::int64_t>(values);
  }

  void data(int kind, std::uint32_t count, cursor values)
  {
    if (!count || count > work.positions.size() - rows) corrupt();
    if (kind == encoding::PLAIN) {
      for (std::uint32_t i = 0; i < count; ++i)
        plain(values, rows + i);
    } else if (kind == encoding::PLAIN_DICTIONARY || kind == encoding::RLE_DICTIONARY) {
      auto const width = values.octet();
      hybrid(values, width, count, [&](std::uint32_t i, std::uint32_t entry) {
        if (entry >= entries) corrupt();
        cursor from{dictionary.subspan(path ? work.dictionary[entry] : std::uint64_t{entry} * 8)};
        plain(from, rows + i);
      });
    } else if (!path && kind == encoding::DELTA_BINARY_PACKED) {
      deltas(values, count, 64, [&](auto i, auto v) { work.positions[rows + i] = v; });
    } else if (!path && kind == encoding::BYTE_STREAM_SPLIT) {
      auto const lanes = values.take(std::uint64_t{count} * 8);
      for (std::uint32_t i = 0; i < count; ++i) {
        std::uint64_t value = 0;
        for (unsigned lane = 0; lane < 8; ++lane)
          value |= std::uint64_t{lanes[std::size_t{lane} * count + i]} << (lane * 8);
        work.positions[rows + i] = static_cast<std::int64_t>(value);
      }
    } else if (path &&
               (kind == encoding::DELTA_LENGTH_BYTE_ARRAY || kind == encoding::DELTA_BYTE_ARRAY)) {
      auto const paths = work.paths.subspan(rows, count);
      std::fill(paths.begin(), paths.end(), path_value{});
      if (kind == encoding::DELTA_BYTE_ARRAY) {
        deltas(values, count, 32, [&](auto i, auto v) {
          if (v < 0 || v > std::numeric_limits<std::int32_t>::max() || (!i && v)) corrupt();
          paths[i].prefix = static_cast<std::uint32_t>(v);
        });
      }
      // Positions are decoded second, so their slots can hold the suffix lengths.
      deltas(values, count, 32, [&](auto i, auto v) {
        if (v < 0 || v > std::numeric_limits<std::int32_t>::max()) corrupt();
        work.positions[i] = v;
      });
      for (std::uint32_t i = 0; i < count; ++i)
        paths[i].suffix = values.take(work.positions[i]);
    } else {
      unsupported_encoding();
    }
    if (!values.input.empty()) corrupt();
    rows += count;
  }

  void pages(column_chunk const& column, std::stop_token const& stop)
  {
    cursor input{work.encoded.first(column.encoded)};
    auto output = work.plain.first(column.uncompressed);
    bool first  = true;
    while (!input.input.empty()) {
      check_stop(stop);
      auto const before = input.input.size();
      auto const offset = column.start + (column.encoded - before);
      record const page(input);
      auto const header = before - input.input.size();
      auto const size   = page.natural(2);
      if (header > output.size() || size > output.size() - header) corrupt();
      auto const encoded = input.take(page.natural(3));
      if (page.has(4) && static_cast<std::uint32_t>(page.number(4)) !=
                           crc32(0, encoded.data(), static_cast<unsigned>(encoded.size())))
        corrupt();
      auto const kind = page.number(1);
      auto const dict = kind == page_type::DICTIONARY_PAGE;
      auto const v2   = kind == page_type::DATA_PAGE_V2;
      if (kind == page_type::INDEX_PAGE) unsupported_encoding();
      if (!dict && !v2 && kind != page_type::DATA_PAGE) corrupt();
      if (dict ? (!first || offset == column.data) : (!rows && offset != column.data)) corrupt();
      first              = false;
      auto const details = page.child(dict ? 7 : v2 ? 8 : 5);
      auto const count   = details.natural(1);
      if (!dict && !v2 && (!details.has(3) || !details.has(4))) corrupt();
      if (!dict && count > work.positions.size() - rows) corrupt();
      auto const levels_size = v2 ? details.natural(5) : 0;
      if (v2 && (details.natural(3) != count || details.natural(6) != 0 || levels_size > size ||
                 levels_size > encoded.size() || (!column.optional && levels_size)))
        corrupt();
      auto const compressed = !v2 || !details.has(7) || details.boolean(7);
      auto const decoded    = output.first(size - levels_size);
      decompress(compressed ? column.codec : codec::UNCOMPRESSED,
                 encoded.subspan(levels_size),
                 decoded,
                 work.codec);
      output = output.subspan(header + size);
      cursor values{decoded};
      if (dict) {
        set_dictionary(details, values);
        continue;
      }
      if (column.optional) {
        auto const format = v2 ? encoding::RLE : details.number(3);
        auto const length = v2                        ? levels_size
                            : format == encoding::RLE ? little_endian<std::uint32_t>(values)
                                                      : (count + 7U) / 8;
        cursor levels{v2 ? encoded.first(length) : values.take(length)};
        definitions(levels, format, count, path);
      }
      if (v2 && details.natural(2)) corrupt();
      data(details.number(v2 ? 4 : 2), count, values);
    }
    if (!output.empty() || rows != work.positions.size()) corrupt();
  }
};

rmm::device_buffer expand(scratch& work,
                          workspace& memory,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr)
{
  std::uint64_t total = 0, previous = 0;
  work.offsets[0] = 0;
  for (std::size_t i = 0; i < work.paths.size(); ++i) {
    auto const& value = work.paths[i];
    if (value.prefix > previous) corrupt();
    previous = value.prefix + value.suffix.size();
    total += previous;
    if (total > std::numeric_limits<std::int32_t>::max()) exhausted();
    work.offsets[i + 1] = static_cast<std::int32_t>(total);
  }
  // A repeated dictionary entry can expand far beyond either size in the footer.
  // The stream resource must admit the actual column before staging its characters.
  rmm::device_buffer device(total, stream, mr);
  if (!total) return device;
  auto const chars = memory.expanded(total);
  for (std::size_t i = 0; i < work.paths.size(); ++i) {
    auto const& value = work.paths[i];
    auto const start  = work.offsets[i];
    if (value.prefix)
      std::memcpy(chars.data() + start, chars.data() + work.offsets[i - 1], value.prefix);
    if (!value.suffix.empty())
      std::memcpy(chars.data() + start + value.prefix, value.suffix.data(), value.suffix.size());
  }
  RMM_CUDA_TRY(
    cudaMemcpyAsync(device.data(), chars.data(), total, cudaMemcpyHostToDevice, stream.get()));
  return device;
}
}  // namespace

std::size_t row_group::workspace_bytes() const
{
  layout arena{};
  scratch const required(*this, arena);
  return arena.size;
}

batch decode(cucascade::io::datasource& source,
             row_group const& group,
             workspace& memory,
             std::stop_token const& stop,
             ::cuda::stream_ref stream,
             rmm::device_async_resource_ref mr)
{
  layout arena{memory.scratch(group.workspace_bytes())};
  scratch work(group, arena);
  auto const decode_column = [&](column_chunk const& column, bool path) {
    check_stop(stop);
    memory.read_payload(source, column.start, work.encoded.first(column.encoded));
    column_decoder{work, path}.pages(column, stop);
  };
  decode_column(group.path, true);
  auto chars = expand(work, memory, stream, mr);
  decode_column(group.position, false);
  for (auto value : work.positions)
    if (value < 0)
      throw lake_scan_error(reason::lake_position_negative,
                            phase::preparation,
                            "a row of a sidecar has a negative position");
  return {work.offsets, std::move(chars), work.positions};
}
}  // namespace sirius::op::scan::lake::position_reader
